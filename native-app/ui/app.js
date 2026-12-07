(function () {
  "use strict";

  const tauri = window.__TAURI__;
  const invoke = tauri && tauri.core ? tauri.core.invoke : null;
  const listen = tauri && tauri.event ? tauri.event.listen : null;
  const dialog = tauri && tauri.dialog ? tauri.dialog : null;

  const el = {
    dotBackend: document.getElementById("dot-backend"),
    statusBackend: document.getElementById("status-backend"),
    dotModel: document.getElementById("dot-model"),
    statusModel: document.getElementById("status-model"),
    btnPickRef: document.getElementById("btn-pick-ref"),
    btnRecordRef: document.getElementById("btn-record-ref"),
    btnTestRef: document.getElementById("btn-test-ref"),
    refStatus: document.getElementById("ref-status"),
    refTime: document.getElementById("ref-time"),
    refFrames: document.getElementById("ref-frames"),
    canvasSpk: document.getElementById("canvas-spk"),
    selectInput: document.getElementById("select-input"),
    selectOutput: document.getElementById("select-output"),
    pitchSlider: document.getElementById("pitch-slider"),
    pitchValue: document.getElementById("pitch-value"),
    pitchPresets: document.querySelectorAll(".pitch-preset"),
    btnToggleVc: document.getElementById("btn-toggle-vc"),
    btnBypass: document.getElementById("btn-bypass"),
    btnConvertFile: document.getElementById("btn-convert-file"),
    meterIn: document.getElementById("meter-in"),
    meterOut: document.getElementById("meter-out"),
    canvasWave: document.getElementById("canvas-wave"),
    btnBench: document.getElementById("btn-bench"),
    benchStatus: document.getElementById("bench-status"),
    perfMs: document.getElementById("perf-ms"),
    perfRtf: document.getElementById("perf-rtf"),
    perfChunks: document.getElementById("perf-chunks"),
    appLog: document.getElementById("app-log"),
  };

  let isStreaming = false;
  let bypass = false;
  let pollTimer = null;

  function log(msg) {
    const ts = new Date().toLocaleTimeString("ja-JP", { hour12: false });
    el.appLog.textContent += `[${ts}] ${msg}\n`;
    el.appLog.scrollTop = el.appLog.scrollHeight;
  }

  function setEnabled(ok) {
    el.btnPickRef.disabled = !ok;
    el.btnRecordRef.disabled = !ok;
    el.btnTestRef.disabled = !ok;
    el.btnToggleVc.disabled = !ok;
    el.btnBypass.disabled = !ok;
    el.btnConvertFile.disabled = !ok;
    el.btnBench.disabled = !ok;
  }

  function drawEmbedding(vec) {
    if (!vec || !vec.length) return;
    const ctx = el.canvasSpk.getContext("2d");
    const w = el.canvasSpk.width;
    const h = el.canvasSpk.height;
    ctx.clearRect(0, 0, w, h);
    let maxAbs = 0.05;
    for (const v of vec) maxAbs = Math.max(maxAbs, Math.abs(v));
    const barW = w / vec.length;
    for (let i = 0; i < vec.length; i++) {
      const val = vec[i] / maxAbs;
      const bh = Math.abs(val) * (h * 0.44);
      ctx.fillStyle = val >= 0 ? "#38bdf8" : "#818cf8";
      ctx.fillRect(i * barW, val >= 0 ? h / 2 - bh : h / 2, Math.max(1, barW - 0.5), bh);
    }
  }

  function drawWaves(inW, outW) {
    const ctx = el.canvasWave.getContext("2d");
    const w = el.canvasWave.width;
    const h = el.canvasWave.height;
    ctx.clearRect(0, 0, w, h);
    const plot = (arr, color, cy) => {
      if (!arr || !arr.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / Math.max(1, arr.length - 1)) * w;
        const y = cy - Math.max(-1, Math.min(1, arr[i])) * (h * 0.22);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    plot(inW, "#38bdf8", h * 0.30);
    plot(outW, "#10b981", h * 0.72);
  }

  function applyRefSummary(res, suffix = "") {
    if (!res) return;
    el.refStatus.textContent = `${res.label} (${res.seconds.toFixed(1)}秒${suffix})`;
    el.refTime.textContent = res.build_ms > 0 ? `${res.build_ms.toFixed(0)} ms` : "キャッシュ復元";
    el.refFrames.textContent = `${res.frames} fr`;
    drawEmbedding(res.embedding);
  }

  async function refreshDevices() {
    if (!invoke) return;
    try {
      const devs = await invoke("get_audio_devices");
      const fill = (sel, items, def, label) => {
        sel.innerHTML = `<option value="">${label}${def ? ` (${def})` : ""}</option>`;
        for (const name of items) {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          sel.appendChild(opt);
        }
      };
      fill(el.selectInput, devs.inputs || [], devs.default_input, "デフォルト入力");
      fill(el.selectOutput, devs.outputs || [], devs.default_output, "デフォルト出力");
    } catch (err) {
      log(`デバイス取得エラー: ${err}`);
    }
  }

  function startMetricsPoll() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      if (!isStreaming || !invoke) return;
      try {
        const m = await invoke("get_realtime_metrics");
        el.meterIn.style.width = `${Math.min(100, m.input_rms * 350)}%`;
        el.meterOut.style.width = `${Math.min(100, m.output_rms * 350)}%`;
        el.perfChunks.textContent = String(m.total_chunks);
        if (m.last_infer_ms > 0) {
          el.perfMs.textContent = `${m.last_infer_ms.toFixed(0)} ms`;
          el.perfRtf.textContent = m.last_rtf.toFixed(3);
        }
        drawWaves(m.input_wave, m.output_wave);
        if (m.last_error) log(`ライブ変換エラー: ${m.last_error}`);
      } catch (_) {}
    }, 80);
  }

  async function boot() {
    if (!invoke) {
      el.statusBackend.textContent = "Tauri 環境外";
      log("Tauri ネイティブシェルから起動してください。");
      return;
    }
    if (listen) {
      await listen("vc-progress", (ev) => {
        el.statusModel.textContent = String(ev.payload || "");
        log(String(ev.payload || ""));
      });
    }
    await refreshDevices();
    try {
      const res = await invoke("init_engine");
      el.dotBackend.className = "dot ok";
      el.dotModel.className = "dot ok";
      el.statusBackend.textContent = res.backend;
      el.statusModel.textContent = "Seed-VC 44.1kHz 準備完了";
      el.benchStatus.textContent = `${res.backend} でベンチマーク実行可能です`;
      log(`ネイティブ初期化完了: ${res.backend} (${res.model_dir})`);
      if (res.restored_ref) {
        applyRefSummary(res.restored_ref, "・復元");
        log(`前回の参照音声を自動復元しました [${res.restored_ref.label}]`);
      }
      setEnabled(true);
    } catch (err) {
      el.dotBackend.className = "dot err";
      el.dotModel.className = "dot err";
      el.statusBackend.textContent = "初期化エラー";
      el.statusModel.textContent = "読込失敗";
      log(`初期化エラー: ${err}`);
    }
  }

  el.btnPickRef.addEventListener("click", async () => {
    try {
      const selected = dialog
        ? await dialog.open({
            multiple: false,
            filters: [{ name: "Audio", extensions: ["wav", "mp3", "m4a", "flac", "ogg"] }],
          })
        : null;
      if (!selected) return;
      el.refStatus.textContent = "参照抽出中...";
      const res = await invoke("set_reference_file", { path: String(selected) });
      applyRefSummary(res);
      log(`参照抽出完了 [${res.label}]: ${res.frames}fr (${res.build_ms.toFixed(0)}ms)`);
    } catch (err) {
      el.refStatus.textContent = `エラー: ${err}`;
      log(`参照抽出エラー: ${err}`);
    }
  });

  el.btnTestRef.addEventListener("click", async () => {
    try {
      el.refStatus.textContent = "テスト参照抽出中...";
      const res = await invoke("set_test_reference");
      applyRefSummary(res);
      log(`テスト参照抽出完了: ${res.frames}fr (${res.build_ms.toFixed(0)}ms)`);
    } catch (err) {
      el.refStatus.textContent = `エラー: ${err}`;
      log(`テスト参照抽出エラー: ${err}`);
    }
  });

  el.btnRecordRef.addEventListener("click", async () => {
    el.btnRecordRef.disabled = true;
    el.btnRecordRef.textContent = "🔴 録音中 (3秒)...";
    try {
      const res = await invoke("record_reference_3s", {
        inputDevice: el.selectInput.value || null,
      });
      applyRefSummary(res);
      log(`マイク3秒参照抽出完了: ${res.frames}fr (${res.build_ms.toFixed(0)}ms)`);
    } catch (err) {
      el.refStatus.textContent = `録音エラー: ${err}`;
      log(`録音エラー: ${err}`);
    } finally {
      el.btnRecordRef.disabled = false;
      el.btnRecordRef.textContent = "🎙️ 3秒マイク録音";
    }
  });

  function updatePitch(val) {
    const p = parseFloat(val);
    el.pitchSlider.value = String(p);
    el.pitchValue.textContent = `${p >= 0 ? "+" : ""}${p.toFixed(1)} st`;
    el.pitchPresets.forEach((b) => b.classList.toggle("active", parseFloat(b.dataset.pitch) === p));
    if (invoke) invoke("set_pitch_shift", { pitch: p }).catch(() => {});
  }
  el.pitchSlider.addEventListener("input", (ev) => updatePitch(ev.target.value));
  el.pitchPresets.forEach((b) => b.addEventListener("click", () => updatePitch(b.dataset.pitch)));

  el.btnToggleVc.addEventListener("click", async () => {
    try {
      if (!isStreaming) {
        await invoke("start_realtime_vc", {
          inputDevice: el.selectInput.value || null,
          outputDevice: el.selectOutput.value || null,
        });
        isStreaming = true;
        el.btnToggleVc.textContent = "⏹️ リアルタイム変換停止";
        el.btnToggleVc.classList.add("active-stop");
        log("ネイティブ リアルタイムVC 開始");
        startMetricsPoll();
      } else {
        await invoke("stop_realtime_vc");
        isStreaming = false;
        if (pollTimer) clearInterval(pollTimer);
        el.btnToggleVc.textContent = "▶️ リアルタイム変換開始";
        el.btnToggleVc.classList.remove("active-stop");
        el.meterIn.style.width = "0%";
        el.meterOut.style.width = "0%";
        log("ネイティブ リアルタイムVC 停止");
      }
    } catch (err) {
      log(`リアルタイムVC エラー: ${err}`);
    }
  });

  el.btnBypass.addEventListener("click", async () => {
    bypass = !bypass;
    el.btnBypass.textContent = `🔀 バイパス: ${bypass ? "ON" : "OFF"}`;
    if (invoke) await invoke("set_bypass", { bypass }).catch(() => {});
  });

  el.btnConvertFile.addEventListener("click", async () => {
    try {
      if (!dialog) return;
      const inp = await dialog.open({
        multiple: false,
        filters: [{ name: "Audio", extensions: ["wav", "mp3", "m4a", "flac", "ogg"] }],
      });
      if (!inp) return;
      const out = await dialog.save({
        defaultPath: "converted_seedvc.wav",
        filters: [{ name: "WAV", extensions: ["wav"] }],
      });
      if (!out) return;
      log(`ファイル一括変換開始: ${inp}`);
      const res = await invoke("convert_audio_file", {
        inputPath: String(inp),
        outputPath: String(out),
      });
      log(
        `ファイル変換完了: ${res.duration_sec.toFixed(2)}s -> ${(res.elapsed_ms / 1000).toFixed(2)}s (rms=${res.rms.toFixed(3)}, pk=${res.peak.toFixed(3)}) -> ${res.output_path}`
      );
    } catch (err) {
      log(`ファイル変換エラー: ${err}`);
    }
  });

  el.btnBench.addEventListener("click", async () => {
    el.btnBench.disabled = true;
    el.benchStatus.textContent = "ネイティブ 1.0秒ベンチマーク実行中...";
    try {
      const r = await invoke("run_benchmark");
      el.perfMs.textContent = `${r.elapsed_ms.toFixed(0)} ms`;
      el.perfRtf.textContent = r.rtf.toFixed(3);
      const tm = `[W:${r.timings.whisper_ms.toFixed(0)}ms Y:${r.timings.f0_ms.toFixed(0)}ms D:${r.timings.dit_ms.toFixed(0)}ms BV:${r.timings.bigvgan_ms.toFixed(0)}ms]`;
      el.benchStatus.textContent = `完了: ${r.elapsed_ms.toFixed(0)}ms (RTF ${r.rtf.toFixed(3)}, rms=${r.rms.toFixed(3)}, pk=${r.peak.toFixed(3)}) ${tm}`;
      log(`ベンチマーク完了: ${el.benchStatus.textContent}`);
    } catch (err) {
      el.benchStatus.textContent = `エラー: ${err}`;
      log(`ベンチマークエラー: ${err}`);
    } finally {
      el.btnBench.disabled = false;
    }
  });

  boot();
})();
