(() => {
  const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

  function midiToNote(midi) {
    const r = Math.round(midi);
    const name = NOTE_NAMES[((r % 12) + 12) % 12];
    const oct = Math.floor(r / 12) - 1;
    return `${name}${oct}`;
  }

  const state = {
    meta: null,
    regMap: {},
    sessionId: null,
    filename: null,
    analysis: null,
    featureMode: "axes",
    cursorTime: 0,
    hoverTime: null,
    isPlaying: false,
    rafId: null,
    reclassifyTimer: null,
    recording: false,
    recContext: null,
    recStream: null,
    recProcessor: null,
    recChunks: [],
    recSampleRate: 44100,
  };

  // DOM references
  const fileInput = document.getElementById("fileInput");
  const recordBtn = document.getElementById("recordBtn");
  const demoBtn = document.getElementById("demoBtn");
  const exportBtn = document.getElementById("exportBtn");
  const playBtn = document.getElementById("playBtn");
  const statusBar = document.getElementById("statusBar");
  const audioEl = document.getElementById("audioPlayer");
  const currentTimeEl = document.getElementById("currentTime");
  const totalTimeEl = document.getElementById("totalTime");
  const fileNameLabel = document.getElementById("fileNameLabel");
  const EDGE_LEVEL_META = {
    L1: { zh: "L1 全声带厚振", color: "#ef4444", desc: "全声带厚重振动（胸声主导，声带质量厚）" },
    L2: { zh: "L2 轻度边缘化", color: "#f97316", desc: "声带开始去重，但仍保留明显胸声厚实感（强混）" },
    L3: { zh: "L3 中度边缘化", color: "#eab308", desc: "声带适度拉长变薄且闭合均衡（平衡混）" },
    L4: { zh: "L4 高度边缘化", color: "#14b8a6", desc: "声带轻薄边缘清晰闭合，无明显漏气（弱混/轻混）" },
    L5: { zh: "L5 极致边缘化", color: "#06b6d4", desc: "高纯净度声带边缘振动，声芯集中（头声/轻机能）" },
    AIRY: { zh: "⚠ 漏气未闭", color: "#a855f7", desc: "声带虽薄但声门漏气较多，属于假声/气声，非有效边缘化" },
  };

  const liveRegisterBadge = document.getElementById("liveRegisterBadge");
  const livePitchEl = document.getElementById("livePitch");
  const liveEdgeBadge = document.getElementById("liveEdgeBadge");
  const liveProbBarsEl = document.getElementById("liveProbBars");
  const registerLegendEl = document.getElementById("registerLegend");
  const distBarEl = document.getElementById("distributionBar");
  const distLabelsEl = document.getElementById("distributionLabels");
  const segBodyEl = document.getElementById("segmentTableBody");
  const dropZone = document.getElementById("dropZone");

  const pitchCanvas = document.getElementById("pitchCanvas");
  const featureCanvas = document.getElementById("featureCanvas");
  const xyCanvas = document.getElementById("xyCanvas");
  const featureTabHint = document.getElementById("featureTabHint");

  const sliders = {
    passaggio_1_midi: document.getElementById("p1Slider"),
    passaggio_2_midi: document.getElementById("p2Slider"),
    h1_h2_chest_db: document.getElementById("h1h2ChestSlider"),
    h1_h2_falsetto_db: document.getElementById("h1h2FalSlider"),
    hnr_breathy_db: document.getElementById("hnrBreathySlider"),
    hnr_clean_db: document.getElementById("hnrCleanSlider"),
    weight_bias: document.getElementById("weightBiasSlider"),
    breathiness_bias: document.getElementById("breathBiasSlider"),
    smoothing_ms: document.getElementById("smoothSlider"),
    min_segment_ms: document.getElementById("minSegSlider"),
  };

  function setStatus(msg, isError = false) {
    if (!msg) {
      statusBar.classList.add("hidden");
      return;
    }
    statusBar.textContent = msg;
    statusBar.classList.toggle("error", isError);
    statusBar.classList.remove("hidden");
  }

  function getCurrentParams() {
    const p1 = parseFloat(sliders.passaggio_1_midi.value);
    const p2 = Math.max(p1 + 3, parseFloat(sliders.passaggio_2_midi.value));
    const h1c = parseFloat(sliders.h1_h2_chest_db.value);
    const h1f = Math.max(h1c + 4, parseFloat(sliders.h1_h2_falsetto_db.value));
    const hnrB = parseFloat(sliders.hnr_breathy_db.value);
    const hnrC = Math.max(hnrB + 4, parseFloat(sliders.hnr_clean_db.value));
    return {
      passaggio_1_midi: p1,
      passaggio_2_midi: p2,
      h1_h2_chest_db: h1c,
      h1_h2_falsetto_db: h1f,
      hnr_breathy_db: hnrB,
      hnr_clean_db: hnrC,
      cpp_breathy_db: 8.0,
      cpp_clean_db: 18.0,
      weight_bias: parseFloat(sliders.weight_bias.value),
      breathiness_bias: parseFloat(sliders.breathiness_bias.value),
      smoothing_ms: parseFloat(sliders.smoothing_ms.value),
      min_segment_ms: parseFloat(sliders.min_segment_ms.value),
    };
  }

  function updateSliderLabels() {
    const p1 = parseFloat(sliders.passaggio_1_midi.value);
    const p2 = parseFloat(sliders.passaggio_2_midi.value);
    document.getElementById("p1Val").textContent = `${midiToNote(p1)} (${p1.toFixed(1)})`;
    document.getElementById("p2Val").textContent = `${midiToNote(p2)} (${p2.toFixed(1)})`;
    document.getElementById("h1h2ChestVal").textContent = parseFloat(sliders.h1_h2_chest_db.value).toFixed(1);
    document.getElementById("h1h2FalVal").textContent = parseFloat(sliders.h1_h2_falsetto_db.value).toFixed(1);
    document.getElementById("hnrBreathyVal").textContent = parseFloat(sliders.hnr_breathy_db.value).toFixed(1);
    document.getElementById("hnrCleanVal").textContent = parseFloat(sliders.hnr_clean_db.value).toFixed(1);
    document.getElementById("weightBiasVal").textContent = parseFloat(sliders.weight_bias.value).toFixed(2);
    document.getElementById("breathBiasVal").textContent = parseFloat(sliders.breathiness_bias.value).toFixed(2);
    document.getElementById("smoothVal").textContent = sliders.smoothing_ms.value;
    document.getElementById("minSegVal").textContent = sliders.min_segment_ms.value;
  }

  function applyParamsToSliders(params) {
    Object.entries(sliders).forEach(([key, input]) => {
      if (params[key] !== undefined) {
        input.value = String(params[key]);
      }
    });
    updateSliderLabels();
  }

  async function initMeta() {
    const res = await fetch("/api/meta");
    state.meta = await res.json();
    state.regMap = {};
    registerLegendEl.innerHTML = "";
    liveProbBarsEl.innerHTML = "";

    state.meta.registers.forEach((reg) => {
      state.regMap[reg.id] = reg;
      const item = document.createElement("span");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-swatch" style="background:${reg.color}"></span>${reg.zh_name}`;
      registerLegendEl.appendChild(item);

      const prob = document.createElement("div");
      prob.className = "prob-item";
      prob.innerHTML = `
        <div class="prob-item-top">
          <span>${reg.zh_name}</span>
          <span id="prob-val-${reg.id}">0%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill" id="prob-fill-${reg.id}" style="width:0%;background:${reg.color}"></div>
        </div>
      `;
      liveProbBarsEl.appendChild(prob);
    });

    applyParamsToSliders(state.meta.default_params);
  }

  function applySessionPayload(payload) {
    state.sessionId = payload.session_id;
    state.filename = payload.filename;
    state.analysis = payload.analysis;
    state.cursorTime = 0;
    state.hoverTime = null;

    fileNameLabel.textContent = payload.filename;
    totalTimeEl.textContent = `${payload.analysis.duration_s.toFixed(2)}s`;
    currentTimeEl.textContent = "0.00s";
    playBtn.disabled = false;
    exportBtn.disabled = false;

    if (audioEl.getAttribute("data-url") !== payload.audio_url) {
      audioEl.src = payload.audio_url;
      audioEl.setAttribute("data-url", payload.audio_url);
      audioEl.load();
    }

    renderDistribution();
    renderSegmentTable();
    updateEdgeAverage();
    renderAllCanvases();
    updateInspectorAtTime(0);
  }

  function updateEdgeAverage() {
    const lbl = document.getElementById("edgeAvgLabel");
    if (!state.analysis) {
      lbl.textContent = "平均 —";
      return;
    }
    const vals = state.analysis.predictions
      .filter((p) => p.voiced && p.edge_degree !== null)
      .map((p) => p.edge_degree);
    if (!vals.length) {
      lbl.textContent = "平均 —";
      return;
    }
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    lbl.textContent = `全段均值 ${Math.round(avg * 100)}%`;
  }

  async function loadDemo() {
    setStatus("正在生成并分析 6 声区测试音...");
    try {
      const res = await fetch("/api/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(getCurrentParams()),
      });
      if (!res.ok) throw new Error(await res.text());
      const payload = await res.json();
      applySessionPayload(payload);
      setStatus("已加载 6 声区测试音（胸声 → 强混 → 平衡混 → 弱混 → 头声 → 假声）。点击时间轴或按空格键播放。");
    } catch (err) {
      setStatus(`加载测试音失败: ${err.message}`, true);
    }
  }

  async function uploadAudioFile(fileOrBlob, filename) {
    setStatus(`正在提取声学特征并分析 ${filename}...`);
    const form = new FormData();
    form.append("file", fileOrBlob, filename);
    form.append("params_json", JSON.stringify(getCurrentParams()));

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "分析失败");
      applySessionPayload(data);
      setStatus(`分析完成：${filename}（时长 ${data.analysis.duration_s.toFixed(2)}s，识别到 ${data.analysis.segments.length} 个声区段落）`);
    } catch (err) {
      setStatus(`分析出错: ${err.message}`, true);
    }
  }

  function scheduleReclassify() {
    updateSliderLabels();
    if (!state.sessionId) return;
    clearTimeout(state.reclassifyTimer);
    state.reclassifyTimer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/sessions/${state.sessionId}/reclassify`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(getCurrentParams()),
        });
        if (!res.ok) return;
        const payload = await res.json();
        state.analysis = payload.analysis;
        renderDistribution();
        renderSegmentTable();
        updateEdgeAverage();
        renderAllCanvases();
        updateInspectorAtTime(state.hoverTime ?? state.cursorTime);
      } catch (err) {
        console.error(err);
      }
    }, 80);
  }

  function findFrameIndexAtTime(t) {
    const frames = state.analysis?.frames;
    if (!frames || frames.length === 0) return -1;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].time_s < t) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(frames[lo - 1].time_s - t) < Math.abs(frames[lo].time_s - t)) {
      return lo - 1;
    }
    return lo;
  }

  function updateInspectorAtTime(t) {
    if (!state.analysis) return;
    const idx = findFrameIndexAtTime(t);
    if (idx < 0) return;
    const frame = state.analysis.frames[idx];
    const pred = state.analysis.predictions[idx];

    document.getElementById("inspectorTime").textContent = `@ ${frame.time_s.toFixed(2)}s`;
    document.getElementById("vF0").textContent = frame.voiced ? `${frame.f0_hz} Hz (${frame.note})` : "无声/气声";
    document.getElementById("vRms").textContent = `${frame.rms_db} dB`;
    document.getElementById("vH1H2").textContent = frame.h1_h2_db !== null ? `${frame.h1_h2_db} dB` : "—";
    document.getElementById("vH1A3").textContent = frame.h1_a3_db !== null ? `${frame.h1_a3_db} dB` : "—";
    document.getElementById("vSlope").textContent = frame.spectral_slope_db_oct !== null ? `${frame.spectral_slope_db_oct} dB/oct` : "—";
    document.getElementById("vHnr").textContent = frame.hnr_db !== null ? `${frame.hnr_db} dB` : "—";
    document.getElementById("vCpp").textContent = frame.cpp_db !== null ? `${frame.cpp_db} dB` : "—";
    document.getElementById("vAper").textContent = `${frame.yin_aperiodicity}`;
    document.getElementById("vWeight").textContent = pred.weight !== null ? `${Math.round(pred.weight * 100)}%` : "—";
    document.getElementById("vBreath").textContent = pred.breathiness !== null ? `${Math.round(pred.breathiness * 100)}%` : "—";
    document.getElementById("vEdge").textContent = pred.edge_degree !== null ? `${Math.round(pred.edge_degree * 100)}% (${pred.edge_level})` : "—";
    document.getElementById("vCoreDb").textContent = `${frame.edge_core_db} dB`;

    // Update Edge Scale Meter card & top badge
    const edgePctEl = document.getElementById("edgePctValue");
    const edgePillEl = document.getElementById("edgeLevelPill");
    const edgeNeedleEl = document.getElementById("edgeNeedle");
    const edgeDescEl = document.getElementById("edgeDesc");

    if (pred.voiced && pred.edge_degree !== null && pred.edge_level) {
      const pct = Math.round(pred.edge_degree * 100);
      const em = EDGE_LEVEL_META[pred.edge_level] || EDGE_LEVEL_META.L3;
      edgePctEl.textContent = `${pct}%`;
      edgePctEl.style.color = em.color;
      edgePillEl.textContent = em.zh;
      edgePillEl.style.background = em.color;
      edgePillEl.classList.remove("muted-badge");
      edgeNeedleEl.style.left = `${pct}%`;
      edgeNeedleEl.classList.remove("hidden");
      edgeDescEl.textContent = em.desc;

      liveEdgeBadge.textContent = `${em.zh} · ${pct}%`;
      liveEdgeBadge.style.background = em.color;
      liveEdgeBadge.classList.remove("muted-badge");

      const thinPct = Math.round((pred.thinness || 0) * 100);
      const closePct = Math.round((pred.closure || 0) * 100);
      const corePct = Math.round((pred.core_focus || 0) * 100);
      document.getElementById("edgeThinFill").style.width = `${thinPct}%`;
      document.getElementById("edgeThinVal").textContent = `${thinPct}%`;
      document.getElementById("edgeCloseFill").style.width = `${closePct}%`;
      document.getElementById("edgeCloseVal").textContent = `${closePct}%`;
      document.getElementById("edgeCoreFill").style.width = `${corePct}%`;
      document.getElementById("edgeCoreVal").textContent = `${corePct}%`;
    } else {
      edgePctEl.textContent = "—";
      edgePctEl.style.color = "#64748b";
      edgePillEl.textContent = "无声 / 气口";
      edgePillEl.style.background = "";
      edgePillEl.classList.add("muted-badge");
      edgeNeedleEl.classList.add("hidden");
      liveEdgeBadge.textContent = "—";
      liveEdgeBadge.style.background = "";
      liveEdgeBadge.classList.add("muted-badge");
      ["edgeThin", "edgeClose", "edgeCore"].forEach((k) => {
        document.getElementById(`${k}Fill`).style.width = "0%";
        document.getElementById(`${k}Val`).textContent = "—";
      });
    }

    if (pred.voiced && pred.register && state.regMap[pred.register]) {
      const reg = state.regMap[pred.register];
      liveRegisterBadge.textContent = `${reg.zh_name} · ${Math.round(pred.confidence * 100)}%`;
      liveRegisterBadge.style.background = reg.color;
      liveRegisterBadge.classList.remove("muted-badge");
      livePitchEl.textContent = `${frame.note} · ${frame.f0_hz.toFixed(1)} Hz`;
    } else {
      liveRegisterBadge.textContent = "无声 / 气口";
      liveRegisterBadge.style.background = "";
      liveRegisterBadge.classList.add("muted-badge");
      livePitchEl.textContent = "—";
    }

    state.meta.registers.forEach((reg) => {
      const pct = Math.round((pred.probs[reg.id] || 0) * 100);
      const valEl = document.getElementById(`prob-val-${reg.id}`);
      const fillEl = document.getElementById(`prob-fill-${reg.id}`);
      if (valEl) valEl.textContent = `${pct}%`;
      if (fillEl) fillEl.style.width = `${pct}%`;
    });
  }

  function renderDistribution() {
    distBarEl.innerHTML = "";
    distLabelsEl.innerHTML = "";
    if (!state.analysis) return;
    const dist = state.analysis.distribution_pct;

    state.meta.registers.forEach((reg) => {
      const pct = dist[reg.id] || 0;
      if (pct <= 0) return;
      const seg = document.createElement("div");
      seg.style.width = `${pct}%`;
      seg.style.background = reg.color;
      seg.title = `${reg.zh_name}: ${pct}%`;
      distBarEl.appendChild(seg);

      const lbl = document.createElement("span");
      lbl.innerHTML = `<strong style="color:${reg.color}">${reg.zh_name}</strong> ${pct}%`;
      distLabelsEl.appendChild(lbl);
    });
  }

  function renderSegmentTable() {
    segBodyEl.innerHTML = "";
    if (!state.analysis || state.analysis.segments.length === 0) {
      segBodyEl.innerHTML = `<tr><td colspan="9" class="empty-cell">未检测到有效发声片段。</td></tr>`;
      return;
    }

    state.analysis.segments.forEach((seg, i) => {
      const reg = state.regMap[seg.register];
      const em = EDGE_LEVEL_META[seg.edge_level] || EDGE_LEVEL_META.L3;
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${i + 1}</td>
        <td>${seg.start_s.toFixed(2)}s – ${seg.end_s.toFixed(2)}s</td>
        <td>${seg.duration_s.toFixed(2)}s</td>
        <td><span class="pill" style="background:${reg.color}">${reg.zh_name}</span></td>
        <td>${Math.round(seg.confidence * 100)}%</td>
        <td>${seg.avg_note} (${seg.avg_f0_hz} Hz)</td>
        <td>${Math.round(seg.avg_weight * 100)}%</td>
        <td>${Math.round(seg.avg_breathiness * 100)}%</td>
        <td><span class="pill" style="background:${em.color}">${Math.round(seg.avg_edge_degree * 100)}% · ${seg.edge_level}</span></td>
      `;
      tr.addEventListener("click", () => {
        seekTo(seg.start_s, true);
      });
      segBodyEl.appendChild(tr);
    });
  }

  function prepCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = parseInt(canvas.getAttribute("height"), 10) || 200;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawPitchCanvas() {
    const { ctx, w, h } = prepCanvas(pitchCanvas);
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, w, h);

    if (!state.analysis) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("拖入音频文件到这里，或点击右上角「加载 6 声区测试音」", w / 2, h / 2);
      return;
    }

    const padL = 46;
    const padR = 14;
    const padT = 22;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const dur = Math.max(state.analysis.duration_s, 0.1);
    const frames = state.analysis.frames;
    const preds = state.analysis.predictions;
    const params = state.analysis.params;

    const voicedMidis = frames.filter((f) => f.voiced && f.midi !== null).map((f) => f.midi);
    const minMidi = Math.min(44, ...(voicedMidis.length ? voicedMidis : [48]), params.passaggio_1_midi - 8) - 2;
    const maxMidi = Math.max(76, ...(voicedMidis.length ? voicedMidis : [74]), params.passaggio_2_midi + 6) + 2;

    const xOf = (t) => padL + (t / dur) * plotW;
    const yOf = (m) => padT + (1 - (m - minMidi) / (maxMidi - minMidi)) * plotH;

    // 1. Segment background color bands
    state.analysis.segments.forEach((seg) => {
      const reg = state.regMap[seg.register];
      const x1 = xOf(seg.start_s);
      const x2 = xOf(seg.end_s);
      ctx.fillStyle = `${reg.color}24`;
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
      ctx.fillStyle = reg.color;
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), 3);

      if (x2 - x1 > 34) {
        ctx.fillStyle = reg.color;
        ctx.font = "600 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(reg.zh_name, (x1 + x2) / 2, padT + 15);
      }
    });

    // 2. Horizontal pitch grid (C / G lines)
    ctx.lineWidth = 1;
    for (let m = Math.ceil(minMidi); m <= Math.floor(maxMidi); m++) {
      if (m % 12 === 0 || m % 12 === 7) {
        const y = yOf(m);
        ctx.strokeStyle = "#1c2230";
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();

        ctx.fillStyle = "#64748b";
        ctx.font = "10.5px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(midiToNote(m), padL - 6, y + 3.5);
      }
    }

    // 3. Passaggio P1 & P2 reference lines
    [
      { midi: params.passaggio_1_midi, label: `P1 ${midiToNote(params.passaggio_1_midi)}`, color: "#f59e0b" },
      { midi: params.passaggio_2_midi, label: `P2 ${midiToNote(params.passaggio_2_midi)}`, color: "#38bdf8" },
    ].forEach((line) => {
      const y = yOf(line.midi);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = `${line.color}aa`;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = line.color;
      ctx.font = "600 10.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(line.label, w - padR - 4, y - 4);
    });

    // 4. Pitch curve colored by predicted register
    ctx.lineWidth = 2.8;
    for (let i = 1; i < frames.length; i++) {
      const prev = frames[i - 1];
      const curr = frames[i];
      const pred = preds[i];
      if (!prev.voiced || !curr.voiced || prev.midi === null || curr.midi === null) continue;
      if (curr.time_s - prev.time_s > 0.08 || Math.abs(curr.midi - prev.midi) > 9) continue;
      const reg = state.regMap[pred.register];
      ctx.strokeStyle = reg ? reg.color : "#94a3b8";
      ctx.beginPath();
      ctx.moveTo(xOf(prev.time_s), yOf(prev.midi));
      ctx.lineTo(xOf(curr.time_s), yOf(curr.midi));
      ctx.stroke();
    }

    // Time axis ticks
    const step = dur <= 5 ? 0.5 : dur <= 15 ? 1 : dur <= 40 ? 2 : 5;
    ctx.fillStyle = "#64748b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    for (let t = 0; t <= dur + 0.001; t += step) {
      const x = xOf(t);
      ctx.fillText(`${t.toFixed(step < 1 ? 1 : 0)}s`, x, h - 6);
    }

    drawPlayhead(ctx, xOf, padT, plotH);
  }

  function drawFeatureCanvas() {
    const { ctx, w, h } = prepCanvas(featureCanvas);
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, w, h);
    if (!state.analysis) return;

    const padL = 46;
    const padR = 14;
    const padT = 14;
    const padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const dur = Math.max(state.analysis.duration_s, 0.1);
    const xOf = (t) => padL + (t / dur) * plotW;

    // Background waveform envelope
    const peaks = state.analysis.waveform_peaks || [];
    if (peaks.length > 0) {
      const midY = padT + plotH / 2;
      ctx.fillStyle = "rgba(148, 163, 184, 0.16)";
      const barW = Math.max(1, plotW / peaks.length);
      peaks.forEach((p, idx) => {
        const bh = p * plotH * 0.85;
        ctx.fillRect(padL + (idx / peaks.length) * plotW, midY - bh / 2, barW, bh);
      });
    }

    const frames = state.analysis.frames;
    const preds = state.analysis.predictions;

    function drawSeries(values, minV, maxV, color) {
      const yOf = (v) => padT + (1 - (Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * plotH;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v === null || v === undefined) {
          started = false;
          continue;
        }
        const x = xOf(frames[i].time_s);
        const y = yOf(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    function drawYLabels(minLabel, midLabel, maxLabel) {
      ctx.fillStyle = "#64748b";
      ctx.font = "10.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(maxLabel, padL - 6, padT + 8);
      ctx.fillText(midLabel, padL - 6, padT + plotH / 2 + 3);
      ctx.fillText(minLabel, padL - 6, padT + plotH);

      ctx.strokeStyle = "#1c2230";
      ctx.lineWidth = 1;
      [padT, padT + plotH / 2, padT + plotH].forEach((y) => {
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
      });
    }

    if (state.featureMode === "axes") {
      drawYLabels("0%", "50%", "100%");
      drawSeries(preds.map((p) => p.weight), 0, 1, "#22c55e");
      drawSeries(preds.map((p) => p.breathiness), 0, 1, "#a855f7");
      drawSeries(preds.map((p) => p.edge_degree), 0, 1, "#06b6d4");
    } else if (state.featureMode === "edge") {
      // Draw L1..L5 horizontal band zones
      const zones = [
        { lo: 0.0, hi: 0.25, label: "L1 全声带", color: "#ef4444" },
        { lo: 0.25, hi: 0.45, label: "L2 轻边缘", color: "#f97316" },
        { lo: 0.45, hi: 0.65, label: "L3 中边缘", color: "#eab308" },
        { lo: 0.65, hi: 0.82, label: "L4 高边缘", color: "#14b8a6" },
        { lo: 0.82, hi: 1.0, label: "L5 极致边缘", color: "#06b6d4" },
      ];
      zones.forEach((z) => {
        const yTop = padT + (1 - z.hi) * plotH;
        const yBot = padT + (1 - z.lo) * plotH;
        ctx.fillStyle = `${z.color}16`;
        ctx.fillRect(padL, yTop, plotW, yBot - yTop);
        ctx.strokeStyle = `${z.color}44`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, yTop);
        ctx.lineTo(w - padR, yTop);
        ctx.stroke();

        ctx.fillStyle = `${z.color}cc`;
        ctx.font = "600 10px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(z.label, w - padR - 4, (yTop + yBot) / 2 + 3.5);
      });
      drawYLabels("0%", "50%", "100%");
      drawSeries(preds.map((p) => p.breathiness), 0, 1, "rgba(168,85,247,0.55)");
      drawSeries(preds.map((p) => p.edge_degree), 0, 1, "#22d3ee");
    } else if (state.featureMode === "tilt") {
      drawYLabels("-10", "15", "40 dB");
      drawSeries(frames.map((f) => f.h1_h2_db), -10, 40, "#f97316");
      drawSeries(frames.map((f) => f.h1_a3_db), -10, 40, "#38bdf8");
      drawSeries(frames.map((f) => (f.spectral_slope_db_oct !== null ? -f.spectral_slope_db_oct : null)), -10, 40, "#eab308");
    } else {
      drawYLabels("0", "15", "30 dB");
      drawSeries(frames.map((f) => f.hnr_db), 0, 30, "#38bdf8");
      drawSeries(frames.map((f) => f.cpp_db), 0, 30, "#f43f5e");
    }

    drawPlayhead(ctx, xOf, padT, plotH);
  }

  function drawPlayhead(ctx, xOf, padT, plotH) {
    if (state.hoverTime !== null) {
      const hx = xOf(state.hoverTime);
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();
    }

    const cx = xOf(state.cursorTime);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();
  }

  function drawXYCanvas() {
    const { ctx, w, h } = prepCanvas(xyCanvas);
    ctx.fillStyle = "#0b0d12";
    ctx.fillRect(0, 0, w, h);

    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 28;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const xOf = (breath) => padL + breath * plotW;
    const yOf = (weight) => padT + (1 - weight) * plotH;

    // Subtle quadrant grid & labels
    ctx.strokeStyle = "#1f2636";
    ctx.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      const x = xOf(v);
      const y = yOf(v);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
    });

    ctx.fillStyle = "#475569";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("胸声 / 强混", padL + 6, padT + 14);
    ctx.fillText("头声 / 弱混", padL + 6, padT + plotH - 6);
    ctx.textAlign = "right";
    ctx.fillText("假声 (气声高)", padL + plotW - 6, padT + plotH - 6);

    // Axis titles
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText("气声度 Breathiness →", padL + plotW / 2, h - 7);
    ctx.save();
    ctx.translate(12, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("闭合/厚重度 Weight →", 0, 0);
    ctx.restore();

    if (!state.analysis) return;

    // Scatter voiced frames
    state.analysis.predictions.forEach((p) => {
      if (!p.voiced || p.weight === null || p.breathiness === null) return;
      const reg = state.regMap[p.register];
      ctx.fillStyle = reg ? `${reg.color}88` : "#94a3b888";
      ctx.beginPath();
      ctx.arc(xOf(p.breathiness), yOf(p.weight), 3, 0, Math.PI * 2);
      ctx.fill();
    });

    // Current cursor frame highlight
    const activeT = state.hoverTime ?? state.cursorTime;
    const idx = findFrameIndexAtTime(activeT);
    if (idx >= 0) {
      const p = state.analysis.predictions[idx];
      if (p.voiced && p.weight !== null && p.breathiness !== null) {
        const cx = xOf(p.breathiness);
        const cy = yOf(p.weight);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 7, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  function renderAllCanvases() {
    drawPitchCanvas();
    drawFeatureCanvas();
    drawXYCanvas();
  }

  function seekTo(timeS, autoPlay = false) {
    if (!state.analysis) return;
    const clamped = Math.max(0, Math.min(state.analysis.duration_s, timeS));
    state.cursorTime = clamped;
    audioEl.currentTime = clamped;
    currentTimeEl.textContent = `${clamped.toFixed(2)}s`;
    updateInspectorAtTime(clamped);
    renderAllCanvases();
    if (autoPlay) {
      audioEl.play().catch(() => {});
    }
  }

  function bindTimelineCanvas(canvas) {
    let dragging = false;
    const timeFromEvent = (ev) => {
      if (!state.analysis) return 0;
      const rect = canvas.getBoundingClientRect();
      const padL = 46;
      const padR = 14;
      const frac = (ev.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR);
      return Math.max(0, Math.min(state.analysis.duration_s, frac * state.analysis.duration_s));
    };

    canvas.addEventListener("mousedown", (ev) => {
      if (!state.analysis) return;
      dragging = true;
      seekTo(timeFromEvent(ev), false);
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
    });
    canvas.addEventListener("mousemove", (ev) => {
      if (!state.analysis) return;
      const t = timeFromEvent(ev);
      if (dragging) {
        seekTo(t, false);
      } else {
        state.hoverTime = t;
        updateInspectorAtTime(t);
        renderAllCanvases();
      }
    });
    canvas.addEventListener("mouseleave", () => {
      state.hoverTime = null;
      if (state.analysis) {
        updateInspectorAtTime(state.cursorTime);
        renderAllCanvases();
      }
    });
  }

  function animationLoop() {
    if (!state.isPlaying) return;
    state.cursorTime = audioEl.currentTime;
    currentTimeEl.textContent = `${state.cursorTime.toFixed(2)}s`;
    if (state.hoverTime === null) {
      updateInspectorAtTime(state.cursorTime);
    }
    renderAllCanvases();
    state.rafId = requestAnimationFrame(animationLoop);
  }

  audioEl.addEventListener("play", () => {
    state.isPlaying = true;
    playBtn.textContent = "❚❚ 暂停";
    state.rafId = requestAnimationFrame(animationLoop);
  });

  audioEl.addEventListener("pause", () => {
    state.isPlaying = false;
    playBtn.textContent = "▶ 播放";
    if (state.rafId) cancelAnimationFrame(state.rafId);
  });

  audioEl.addEventListener("ended", () => {
    state.isPlaying = false;
    playBtn.textContent = "▶ 播放";
    if (state.rafId) cancelAnimationFrame(state.rafId);
  });

  playBtn.addEventListener("click", () => {
    if (!state.analysis) return;
    if (audioEl.paused) audioEl.play().catch(() => {});
    else audioEl.pause();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.code === "Space" && ev.target.tagName !== "INPUT" && ev.target.tagName !== "BUTTON") {
      ev.preventDefault();
      if (!playBtn.disabled) playBtn.click();
    }
  });

  // Feature tabs
  const TAB_HINTS = {
    axes: "青线: 边缘化 · 绿线: 厚重/闭合 · 紫线: 气声 · 浅灰: 波形",
    edge: "亮青线: 边缘化程度 (L1–L5 分区) · 淡紫线: 气声度（气声过高会压低有效边缘化）",
    tilt: "橙线: H1-H2 · 蓝线: H1-A3 · 黄线: -Slope (dB/oct)（越低越厚重/胸声）",
    noise: "蓝线: HNR (dB) · 红线: CPP (dB)（越低越漏气/偏假声）",
  };

  document.querySelectorAll("#featureTabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#featureTabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.featureMode = btn.dataset.mode;
      featureTabHint.textContent = TAB_HINTS[state.featureMode];
      drawFeatureCanvas();
    });
  });

  // Voice preset buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const preset = state.meta.presets[btn.dataset.preset];
      if (!preset) return;
      sliders.passaggio_1_midi.value = String(preset.passaggio_1_midi);
      sliders.passaggio_2_midi.value = String(preset.passaggio_2_midi);
      scheduleReclassify();
    });
  });

  // Sliders
  Object.values(sliders).forEach((el) => {
    el.addEventListener("input", scheduleReclassify);
  });

  document.getElementById("resetParamsBtn").addEventListener("click", () => {
    if (!state.meta) return;
    applyParamsToSliders(state.meta.default_params);
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === "male");
    });
    scheduleReclassify();
  });

  // File upload & drag/drop
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) uploadAudioFile(file, file.name);
    fileInput.value = "";
  });

  dropZone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = ev.dataTransfer?.files?.[0];
    if (file) uploadAudioFile(file, file.name);
  });

  // Demo & Export
  demoBtn.addEventListener("click", loadDemo);
  exportBtn.addEventListener("click", () => {
    if (!state.analysis) return;
    const blob = new Blob([JSON.stringify(state.analysis, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(state.filename || "vocal").replace(/\.[^.]+$/, "")}_analysis.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Pure-JS PCM16 WAV Microphone Recorder (zero ffmpeg dependency)
  function encodeWav(chunks, sampleRate) {
    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    const buffer = new ArrayBuffer(44 + totalLen * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + totalLen * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, totalLen * 2, true);

    let offset = 44;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  async function toggleRecording() {
    if (!state.recording) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const source = ctx.createMediaStreamSource(stream);
        const processor = ctx.createScriptProcessor(4096, 1, 1);
        state.recChunks = [];
        state.recSampleRate = ctx.sampleRate;
        processor.onaudioprocess = (ev) => {
          state.recChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
        };
        source.connect(processor);
        processor.connect(ctx.destination);

        state.recContext = ctx;
        state.recStream = stream;
        state.recProcessor = processor;
        state.recording = true;
        recordBtn.textContent = "■ 停止并分析";
        recordBtn.classList.add("recording");
        setStatus("正在录音... 唱完后点击「停止并分析」。");
      } catch (err) {
        setStatus(`无法访问麦克风: ${err.message}`, true);
      }
    } else {
      state.recording = false;
      recordBtn.textContent = "● 麦克风录音";
      recordBtn.classList.remove("recording");
      state.recProcessor?.disconnect();
      state.recStream?.getTracks().forEach((t) => t.stop());
      await state.recContext?.close();

      const wavBlob = encodeWav(state.recChunks, state.recSampleRate);
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      await uploadAudioFile(wavBlob, `mic_${stamp}.wav`);
    }
  }

  recordBtn.addEventListener("click", toggleRecording);

  bindTimelineCanvas(pitchCanvas);
  bindTimelineCanvas(featureCanvas);
  window.addEventListener("resize", renderAllCanvases);

  initMeta().then(() => {
    renderAllCanvases();
  });
})();
