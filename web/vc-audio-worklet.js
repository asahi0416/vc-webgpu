/**
 * AudioWorkletProcessor for 24kHz / 40ms (960-sample) causal streaming VC.
 * Accumulates 128-sample WebAudio quanta into 960-sample chunks and reads
 * converted chunks back from a jitter ring buffer.
 */

const TARGET_SR = 24000;
const CHUNK_SAMPLES = 960; // 40ms @ 24kHz
const RING_BUFFER_SIZE = 9600; // 400ms jitter ring buffer
const PREROLL_SAMPLES = 960; // Wait for 1 full converted chunk before playback
const MAX_QUEUED_SAMPLES = 3840; // Cap latency drift (~160ms)

class VCStreamProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inBuffer = new Float32Array(CHUNK_SAMPLES);
    this.inWritePos = 0;

    this.outRing = new Float32Array(RING_BUFFER_SIZE);
    this.outReadPos = 0;
    this.outWritePos = 0;
    this.outAvailable = 0;
    this.primed = false;
    this.bypass = false;

    // Continuous resampler state when hardware AudioContext runs at native rate (e.g. iOS 48kHz -> 24kHz)
    this.hwSr = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : TARGET_SR;
    this.needResample = this.hwSr !== TARGET_SR;
    this.inStep = this.hwSr / TARGET_SR;
    this.inPos = 0.0;
    this.inPrev = 0.0;
    this.outStep = TARGET_SR / this.hwSr;
    this.outFrac = 0.0;
    this.outCur = 0.0;
    this.outNext = 0.0;
    this.outHasPair = false;

    this.port.onmessage = (event) => {
      const data = event.data;
      if (!data) return;

      if (data.type === "output_chunk" && data.chunk) {
        this._pushOutputChunk(data.chunk);
      } else if (data.type === "reset") {
        this._resetBuffers();
      } else if (data.type === "set_bypass") {
        this.bypass = Boolean(data.value);
      }
    };
  }

  _resetBuffers() {
    this.inBuffer.fill(0);
    this.inWritePos = 0;
    this.outRing.fill(0);
    this.outReadPos = 0;
    this.outWritePos = 0;
    this.outAvailable = 0;
    this.primed = false;
    this.inPos = 0.0;
    this.inPrev = 0.0;
    this.outFrac = 0.0;
    this.outCur = 0.0;
    this.outNext = 0.0;
    this.outHasPair = false;
  }

  _pushInSample(s) {
    this.inBuffer[this.inWritePos++] = s;
    if (this.inWritePos >= CHUNK_SAMPLES) {
      let sumSq = 0.0;
      for (let j = 0; j < CHUNK_SAMPLES; j++) {
        const v = this.inBuffer[j];
        sumSq += v * v;
      }
      const inputRms = Math.sqrt(sumSq / CHUNK_SAMPLES);
      const chunkCopy = new Float32Array(this.inBuffer);
      this.port.postMessage(
        { type: "input_chunk", chunk: chunkCopy, inputRms },
        [chunkCopy.buffer]
      );
      this.inWritePos = 0;
    }
  }

  _popOutSample() {
    if (this.outAvailable <= 0) return 0;
    const v = this.outRing[this.outReadPos];
    this.outReadPos = (this.outReadPos + 1) % RING_BUFFER_SIZE;
    this.outAvailable -= 1;
    return v;
  }

  _pushOutputChunk(chunk) {
    const len = chunk.length;
    // Prevent excessive latency buildup if inference falls behind momentarily
    if (this.outAvailable + len > MAX_QUEUED_SAMPLES) {
      const drop = this.outAvailable + len - CHUNK_SAMPLES * 2;
      if (drop > 0) {
        this.outReadPos = (this.outReadPos + drop) % RING_BUFFER_SIZE;
        this.outAvailable = Math.max(0, this.outAvailable - drop);
      }
    }

    for (let i = 0; i < len; i++) {
      this.outRing[this.outWritePos] = chunk[i];
      this.outWritePos = (this.outWritePos + 1) % RING_BUFFER_SIZE;
    }
    this.outAvailable = Math.min(RING_BUFFER_SIZE, this.outAvailable + len);

    if (!this.primed && this.outAvailable >= PREROLL_SAMPLES) {
      this.primed = true;
    }
  }

  process(inputs, outputs) {
    const inputChannels = inputs[0];
    const outputChannels = outputs[0];
    const hasInput = inputChannels && inputChannels.length > 0 && inputChannels[0].length > 0;
    const outPrimary = outputChannels && outputChannels.length > 0 ? outputChannels[0] : null;
    const frameCount = outPrimary ? outPrimary.length : (hasInput ? inputChannels[0].length : 128);

    if (hasInput) {
      const inData = inputChannels[0];
      if (!this.needResample) {
        for (let i = 0; i < inData.length; i++) {
          this._pushInSample(inData[i]);
        }
      } else {
        const rawLen = inData.length;
        while (this.inPos < rawLen) {
          const i0 = Math.floor(this.inPos);
          const frac = this.inPos - i0;
          const s0 = i0 === 0 ? this.inPrev : inData[i0 - 1];
          const s1 = inData[i0];
          this._pushInSample(s0 + (s1 - s0) * frac);
          this.inPos += this.inStep;
        }
        this.inPos -= rawLen;
        this.inPrev = inData[rawLen - 1];
      }

      if (this.bypass && outPrimary) {
        outPrimary.set(inData);
        for (let ch = 1; ch < outputChannels.length; ch++) {
          outputChannels[ch].set(inData);
        }
        return true;
      }
    }

    if (outPrimary) {
      if (!this.needResample) {
        if (this.primed && this.outAvailable >= frameCount) {
          for (let i = 0; i < frameCount; i++) {
            outPrimary[i] = this._popOutSample();
          }
        } else {
          outPrimary.fill(0);
          if (this.primed && this.outAvailable === 0) {
            this.primed = false;
          }
        }
      } else {
        const neededSrc = Math.ceil(frameCount * this.outStep) + 2;
        if (this.primed && this.outAvailable >= neededSrc) {
          if (!this.outHasPair) {
            this.outCur = this._popOutSample();
            this.outNext = this._popOutSample();
            this.outFrac = 0.0;
            this.outHasPair = true;
          }
          for (let i = 0; i < frameCount; i++) {
            outPrimary[i] = this.outCur + (this.outNext - this.outCur) * this.outFrac;
            this.outFrac += this.outStep;
            while (this.outFrac >= 1.0) {
              this.outFrac -= 1.0;
              this.outCur = this.outNext;
              this.outNext = this._popOutSample();
            }
          }
        } else {
          outPrimary.fill(0);
          if (this.primed && this.outAvailable === 0) {
            this.primed = false;
            this.outHasPair = false;
          }
        }
      }

      for (let ch = 1; ch < outputChannels.length; ch++) {
        outputChannels[ch].set(outPrimary);
      }
    }

    return true;
  }
}

registerProcessor("vc-stream-processor", VCStreamProcessor);
