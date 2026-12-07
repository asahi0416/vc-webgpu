/**
 * AudioWorkletProcessor for Seed-VC microphone capture.
 * Avoids iOS Safari's deprecated ScriptProcessorNode silent-input bug and
 * continuously resamples native hardware rate (e.g. 48kHz) to 44.1kHz.
 */

const TARGET_SR = 44100;
const BLOCK_OUT_SAMPLES = 1024;

class SeedVcMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.hwSr = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : TARGET_SR;
    this.needResample = this.hwSr !== TARGET_SR;
    this.rsStep = this.hwSr / TARGET_SR;
    this.rsPos = 0.0;
    this.rsPrev = 0.0;
    this.buf = new Float32Array(BLOCK_OUT_SAMPLES);
    this.writePos = 0;
  }

  _pushSample(v) {
    this.buf[this.writePos++] = v;
    if (this.writePos >= BLOCK_OUT_SAMPLES) {
      let sumSq = 0.0;
      let peak = 0.0;
      for (let i = 0; i < BLOCK_OUT_SAMPLES; i++) {
        const s = this.buf[i];
        sumSq += s * s;
        const a = s < 0 ? -s : s;
        if (a > peak) peak = a;
      }
      const rms = Math.sqrt(sumSq / BLOCK_OUT_SAMPLES);
      const copy = new Float32Array(this.buf);
      this.port.postMessage({ type: "mic_block", samples: copy, rms, peak }, [copy.buffer]);
      this.writePos = 0;
    }
  }

  process(inputs, outputs) {
    const inputChannels = inputs[0];
    const hasInput = inputChannels && inputChannels.length > 0 && inputChannels[0].length > 0;
    if (hasInput) {
      const raw = inputChannels[0];
      const rawLen = raw.length;
      if (!this.needResample) {
        for (let i = 0; i < rawLen; i++) {
          this._pushSample(raw[i]);
        }
      } else {
        while (this.rsPos < rawLen) {
          const i0 = Math.floor(this.rsPos);
          const frac = this.rsPos - i0;
          const s0 = i0 === 0 ? this.rsPrev : raw[i0 - 1];
          const s1 = raw[i0];
          this._pushSample(s0 + (s1 - s0) * frac);
          this.rsPos += this.rsStep;
        }
        this.rsPos -= rawLen;
        this.rsPrev = raw[rawLen - 1];
      }
    }
    // Keep output silent (conversion playback is scheduled separately on AudioContext)
    const outChannels = outputs[0];
    if (outChannels) {
      for (let ch = 0; ch < outChannels.length; ch++) {
        outChannels[ch].fill(0);
      }
    }
    return true;
  }
}

registerProcessor("seedvc-mic-processor", SeedVcMicProcessor);
