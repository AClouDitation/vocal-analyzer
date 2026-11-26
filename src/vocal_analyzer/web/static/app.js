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
    audioUrlProcessed: null,
    audioUrlVocals: null,
    audioUrlRaw: null,
    audioMode: "processed",
    analysis: null,
    lastReportMarkdown: "",
    lastDiagContext: null,
    lastDebugPrompt: null,
    debugEnabled: false,
    featureMode: "axes",
    cursorTime: 0,
    hoverTime: null,
    playStopAt: null,
    playingSegIndex: null,
    lastInspectorIdx: -1,
    isPlaying: false,
    rafId: null,
    resizeTimer: null,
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
  const abProcBtn = document.getElementById("abProcBtn");
  const abVocalsBtn = document.getElementById("abVocalsBtn");
  const abRawBtn = document.getElementById("abRawBtn");
  const statusBar = document.getElementById("statusBar");
  const progressBarWrap = document.getElementById("progressBarWrap");
  const progressStageEl = document.getElementById("progressStage");
  const progressMetaEl = document.getElementById("progressMeta");
  const progressFillEl = document.getElementById("progressFill");
  const audioEl = document.getElementById("audioPlayer");
  const autoCalToggle = document.getElementById("autoCalToggle");
  const applyCalBtn = document.getElementById("applyCalBtn");
  const calSummaryEl = document.getElementById("calSummary");
  const diagModelSelect = document.getElementById("diagModelSelect");
  const diagApiKeyInput = document.getElementById("diagApiKeyInput");
  const diagNotesInput = document.getElementById("diagNotesInput");
  const diagRunBtn = document.getElementById("diagRunBtn");
  const diagCtxBtn = document.getElementById("diagCtxBtn");
  const diagExportBtn = document.getElementById("diagExportBtn");
  const diagKeyStatusEl = document.getElementById("diagKeyStatus");
  const diagStatusEl = document.getElementById("diagStatus");
  const diagContextDetails = document.getElementById("diagContextDetails");
  const diagContextPre = document.getElementById("diagContextPre");
  const diagCopyCtxBtn = document.getElementById("diagCopyCtxBtn");
  const diagCtxStatsEl = document.getElementById("diagCtxStats");
  const diagReportOutput = document.getElementById("diagReportOutput");
  const debugModeBadge = document.getElementById("debugModeBadge");
  const diagPromptDebugDetails = document.getElementById("diagPromptDebugDetails");
  const diagCopyFullPromptBtn = document.getElementById("diagCopyFullPromptBtn");
  const diagRefreshPromptBtn = document.getElementById("diagRefreshPromptBtn");
  const diagPromptMetaEl = document.getElementById("diagPromptMeta");
  const diagSystemPromptPre = document.getElementById("diagSystemPromptPre");
  const diagUserPromptPre = document.getElementById("diagUserPromptPre");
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

  const LARYNX_META = {
    LOW: { zh: "低喉位", short: "低", color: "#38bdf8" },
    NEUTRAL: { zh: "中立喉位", short: "中", color: "#22c55e" },
    HIGH: { zh: "高喉位", short: "高", color: "#f97316" },
  };

  const TWANG_META = {
    NONE: { zh: "无/极弱", color: "#64748b" },
    LIGHT: { zh: "轻度咽音", color: "#eab308" },
    MODERATE: { zh: "中度咽音", color: "#f59e0b" },
    STRONG: { zh: "强Twang", color: "#f97316" },
  };

  const TENSION_META = {
    RELAXED: { zh: "松弛", color: "#38bdf8" },
    BALANCED: { zh: "适中张力", color: "#22c55e" },
    FIRM: { zh: "较强张力", color: "#eab308" },
    PRESSED: { zh: "紧绷预警", color: "#ef4444" },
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
  const featureLegendEl = document.getElementById("featureLegend");

  // Offscreen static chart caches so 60fps playback only blits & draws playhead (O(1))
  const layers = {
    pitch: { canvas: document.createElement("canvas"), w: 0, h: 0, dpr: 1 },
    feature: { canvas: document.createElement("canvas"), w: 0, h: 0, dpr: 1 },
    xy: { canvas: document.createElement("canvas"), w: 0, h: 0, dpr: 1 },
  };

  // Cached inspector DOM elements (avoid repeated getElementById during playback)
  const dom = {
    inspectorTime: document.getElementById("inspectorTime"),
    vF0: document.getElementById("vF0"),
    vRms: document.getElementById("vRms"),
    vH1H2: document.getElementById("vH1H2"),
    vH1A3: document.getElementById("vH1A3"),
    vSlope: document.getElementById("vSlope"),
    vHnr: document.getElementById("vHnr"),
    vCpp: document.getElementById("vCpp"),
    vAper: document.getElementById("vAper"),
    vWeight: document.getElementById("vWeight"),
    vBreath: document.getElementById("vBreath"),
    vEdge: document.getElementById("vEdge"),
    vCoreDb: document.getElementById("vCoreDb"),
    vTwangDb: document.getElementById("vTwangDb"),
    vF3: document.getElementById("vF3"),
    formantSummary: document.getElementById("formantSummary"),
    larynxPill: document.getElementById("larynxPill"),
    larynxNeedle: document.getElementById("larynxNeedle"),
    twangPill: document.getElementById("twangPill"),
    twangFill: document.getElementById("twangFill"),
    tensionPill: document.getElementById("tensionPill"),
    tensionNeedle: document.getElementById("tensionNeedle"),
    edgePctValue: document.getElementById("edgePctValue"),
    edgeLevelPill: document.getElementById("edgeLevelPill"),
    edgeNeedle: document.getElementById("edgeNeedle"),
    edgeDesc: document.getElementById("edgeDesc"),
    edgeThinFill: document.getElementById("edgeThinFill"),
    edgeThinVal: document.getElementById("edgeThinVal"),
    edgeCloseFill: document.getElementById("edgeCloseFill"),
    edgeCloseVal: document.getElementById("edgeCloseVal"),
    edgeCoreFill: document.getElementById("edgeCoreFill"),
    edgeCoreVal: document.getElementById("edgeCoreVal"),
    probVals: {},
    probFills: {},
  };

  const sliders = {
    passaggio_1_midi: document.getElementById("p1Slider"),
    passaggio_2_midi: document.getElementById("p2Slider"),
    larynx_neutral_f3_hz: document.getElementById("larynxF3Slider"),
    h1_h2_chest_db: document.getElementById("h1h2ChestSlider"),
    h1_h2_falsetto_db: document.getElementById("h1h2FalSlider"),
    hnr_breathy_db: document.getElementById("hnrBreathySlider"),
    hnr_clean_db: document.getElementById("hnrCleanSlider"),
    weight_bias: document.getElementById("weightBiasSlider"),
    breathiness_bias: document.getElementById("breathBiasSlider"),
    smoothing_ms: document.getElementById("smoothSlider"),
    min_segment_ms: document.getElementById("minSegSlider"),
  };

  const sepEnabledToggle = document.getElementById("sepEnabledToggle");
  const sepModelSelect = document.getElementById("sepModelSelect");
  const sepModelDesc = document.getElementById("sepModelDesc");
  const sepDeviceBadge = document.getElementById("sepDeviceBadge");
  const sepStatsBox = document.getElementById("sepStatsBox");
  const applySepBtn = document.getElementById("applySepBtn");

  const dnEnabledToggle = document.getElementById("dnEnabledToggle");
  const dnGateToggle = document.getElementById("dnGateToggle");
  const denoiseStatsBox = document.getElementById("denoiseStatsBox");
  const applyDenoiseBtn = document.getElementById("applyDenoiseBtn");
  const resetDenoiseBtn = document.getElementById("resetDenoiseBtn");
  const dnSliders = {
    highpass_hz: document.getElementById("dnHpfSlider"),
    denoise_strength: document.getElementById("dnStrengthSlider"),
    gate_threshold_db: document.getElementById("dnThreshSlider"),
    gate_hysteresis_db: document.getElementById("dnHystSlider"),
    gate_attack_ms: document.getElementById("dnAttackSlider"),
    gate_hold_ms: document.getElementById("dnHoldSlider"),
    gate_release_ms: document.getElementById("dnReleaseSlider"),
    gate_range_db: document.getElementById("dnRangeSlider"),
  };

  function getCurrentSeparationConfig() {
    return {
      enabled: sepEnabledToggle.checked,
      model: sepModelSelect.value || "bs_roformer_1297",
      use_autocast: true,
    };
  }

  function updateSeparationModelDesc() {
    const models = state.meta?.separation?.models || [];
    const found = models.find((m) => m.id === sepModelSelect.value);
    if (found) {
      const cacheTag = found.cached ? "✓ 已缓存本地" : "⬇ 首次使用将自动下载";
      sepModelDesc.textContent = `${found.description}（${found.arch} · ${cacheTag}）`;
    }
  }

  function applySeparationConfigToUi(cfg) {
    if (!cfg) return;
    if (cfg.enabled !== undefined) sepEnabledToggle.checked = Boolean(cfg.enabled);
    if (cfg.model && Array.from(sepModelSelect.options).some((o) => o.value === cfg.model)) {
      sepModelSelect.value = cfg.model;
    }
    updateSeparationModelDesc();
  }

  function renderSeparationStats(stats) {
    if (!stats) {
      sepStatsBox.textContent = "上传音频后将自动先分离出纯人声轨，再进行降噪与声区分析。";
      return;
    }
    if (!stats.enabled) {
      sepStatsBox.textContent = `人声分离已关闭（直接分析原音频 · 声道 ${stats.input_channels}ch @ ${stats.sample_rate} Hz）`;
      return;
    }
    sepStatsBox.textContent =
      `✓ ${stats.model_label} · ${stats.device} · 耗时 ${stats.elapsed_s}s · ` +
      `已剥离 ${stats.removed_energy_pct}% 伴奏/非人声能量（人声均方根 ${stats.vocal_rms_db} dBFS）`;
  }

  function getCurrentDenoiseConfig() {
    return {
      enabled: dnEnabledToggle.checked,
      highpass_hz: parseFloat(dnSliders.highpass_hz.value),
      denoise_strength: parseFloat(dnSliders.denoise_strength.value),
      spectral_floor_db: -22.0,
      gate_enabled: dnGateToggle.checked,
      gate_threshold_db: parseFloat(dnSliders.gate_threshold_db.value),
      gate_hysteresis_db: parseFloat(dnSliders.gate_hysteresis_db.value),
      gate_attack_ms: parseFloat(dnSliders.gate_attack_ms.value),
      gate_hold_ms: parseFloat(dnSliders.gate_hold_ms.value),
      gate_release_ms: parseFloat(dnSliders.gate_release_ms.value),
      gate_range_db: parseFloat(dnSliders.gate_range_db.value),
    };
  }

  function updateDenoiseLabels() {
    const hpf = parseFloat(dnSliders.highpass_hz.value);
    document.getElementById("dnHpfVal").textContent = hpf > 0 ? `${hpf} Hz` : "关闭";
    document.getElementById("dnStrengthVal").textContent = `${Math.round(parseFloat(dnSliders.denoise_strength.value) * 100)}%`;
    document.getElementById("dnThreshVal").textContent = `${parseFloat(dnSliders.gate_threshold_db.value).toFixed(1)} dB`;
    document.getElementById("dnHystVal").textContent = `${parseFloat(dnSliders.gate_hysteresis_db.value).toFixed(1)} dB`;
    document.getElementById("dnAttackVal").textContent = `${dnSliders.gate_attack_ms.value} ms`;
    document.getElementById("dnHoldVal").textContent = `${dnSliders.gate_hold_ms.value} ms`;
    document.getElementById("dnReleaseVal").textContent = `${dnSliders.gate_release_ms.value} ms`;
    document.getElementById("dnRangeVal").textContent = `${dnSliders.gate_range_db.value} dB`;
  }

  function applyDenoiseConfigToUi(cfg) {
    if (!cfg) return;
    if (cfg.enabled !== undefined) dnEnabledToggle.checked = Boolean(cfg.enabled);
    if (cfg.gate_enabled !== undefined) dnGateToggle.checked = Boolean(cfg.gate_enabled);
    Object.entries(dnSliders).forEach(([key, input]) => {
      if (cfg[key] !== undefined) input.value = String(cfg[key]);
    });
    updateDenoiseLabels();
  }

  function renderDenoiseStats(stats) {
    if (!stats) {
      denoiseStatsBox.textContent = "上传或录音后自动执行 HPF + 频谱降噪 + A/H/R 门限。";
      return;
    }
    if (!stats.enabled) {
      denoiseStatsBox.textContent = `预处理降噪已关闭（当前底噪 ${stats.noise_floor_before_db} dBFS，峰值 ${stats.peak_before_db} dBFS）`;
      return;
    }
    denoiseStatsBox.textContent =
      `底噪 ${stats.noise_floor_before_db} → ${stats.noise_floor_after_db} dBFS` +
      `（降噪 -${stats.noise_reduction_db} dB）· 门限关闭占比 ${stats.gate_closed_pct}%`;
  }

  function setStatus(msg, isError = false) {
    if (!msg) {
      statusBar.classList.add("hidden");
      return;
    }
    statusBar.textContent = msg;
    statusBar.classList.toggle("error", isError);
    statusBar.classList.remove("hidden");
  }

  function setBusy(busy) {
    fileInput.disabled = busy;
    demoBtn.disabled = busy;
    recordBtn.disabled = busy && !state.recording;
    applyDenoiseBtn.disabled = busy || !state.sessionId;
    applySepBtn.disabled = busy || !state.sessionId;
  }

  function showProgress(pct, stage, startMs) {
    const clamped = Math.max(0, Math.min(100, pct));
    const elapsed = ((performance.now() - startMs) / 1000).toFixed(1);
    progressBarWrap.classList.remove("hidden");
    progressStageEl.textContent = stage;
    progressMetaEl.textContent = `${Math.round(clamped)}% · ${elapsed}s`;
    progressFillEl.style.width = `${clamped}%`;
  }

  function hideProgress() {
    progressBarWrap.classList.add("hidden");
  }

  async function pollJobUntilDone(jobId, startMs, basePct = 10) {
    const span = 100 - basePct;
    while (true) {
      const res = await fetch(`/api/jobs/${jobId}`);
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "查询预处理进度失败");
      }
      if (data.status === "error") {
        throw new Error(data.error || "预处理失败");
      }
      const mappedPct = basePct + (data.progress / 100) * span;
      showProgress(mappedPct, data.stage || "处理中...", startMs);
      if (data.status === "done") {
        return data.result;
      }
      await new Promise((resolve) => setTimeout(resolve, 120));
    }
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
      larynx_neutral_f3_hz: parseFloat(sliders.larynx_neutral_f3_hz.value),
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
    document.getElementById("larynxF3Val").textContent = sliders.larynx_neutral_f3_hz.value;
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
      dom.probVals[reg.id] = prob.querySelector(`#prob-val-${reg.id}`);
      dom.probFills[reg.id] = prob.querySelector(`#prob-fill-${reg.id}`);
    });

    applyParamsToSliders(state.meta.default_params);
    if (state.meta.separation) {
      const sepMeta = state.meta.separation;
      sepModelSelect.innerHTML = "";
      (sepMeta.models || []).forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.cached ? `${m.label} [已缓存]` : m.label;
        sepModelSelect.appendChild(opt);
      });
      sepDeviceBadge.textContent = sepMeta.device || "CPU";
      sepDeviceBadge.classList.toggle("gpu", Boolean(sepMeta.cuda_available));
      if (!sepMeta.available) {
        sepEnabledToggle.checked = false;
        sepEnabledToggle.disabled = true;
        sepStatsBox.textContent = "未检测到 audio-separator 依赖，已禁用 AI 人声分离。";
      } else if (state.meta.default_separation) {
        applySeparationConfigToUi(state.meta.default_separation);
      }
      updateSeparationModelDesc();
    }
    if (state.meta.default_denoise) {
      applyDenoiseConfigToUi(state.meta.default_denoise);
    }

    state.debugEnabled = Boolean(state.meta.debug);
    debugModeBadge.classList.toggle("hidden", !state.debugEnabled);
    diagPromptDebugDetails.classList.toggle("hidden", !state.debugEnabled);

    // Populate Gemini model dropdown & key indicator
    if (state.meta.gemini) {
      diagModelSelect.innerHTML = "";
      (state.meta.gemini.models || []).forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.label || m.id;
        diagModelSelect.appendChild(opt);
      });
      if (state.meta.gemini.default_model) {
        diagModelSelect.value = state.meta.gemini.default_model;
      }
      diagKeyStatusEl.textContent = state.meta.gemini.has_server_api_key
        ? "✓ 服务端已配置 GEMINI_API_KEY"
        : "未检测到环境变量 GEMINI_API_KEY（可在下方直接填写）";
    }
    const savedKey = localStorage.getItem("vocal_analyzer_gemini_key");
    if (savedKey) diagApiKeyInput.value = savedKey;
  }

  function applySessionPayload(payload) {
    state.sessionId = payload.session_id;
    state.filename = payload.filename;
    state.audioUrlProcessed = payload.audio_url;
    state.audioUrlVocals = payload.vocals_audio_url || payload.audio_url;
    state.audioUrlRaw = payload.raw_audio_url || payload.audio_url;
    state.analysis = payload.analysis;
    state.cursorTime = 0;
    state.hoverTime = null;
    state.lastInspectorIdx = -1;

    fileNameLabel.textContent = payload.filename;
    totalTimeEl.textContent = `${payload.analysis.duration_s.toFixed(2)}s`;
    currentTimeEl.textContent = "0.00s";
    playBtn.disabled = false;
    abProcBtn.disabled = false;
    abVocalsBtn.disabled = false;
    abRawBtn.disabled = false;
    applyDenoiseBtn.disabled = false;
    applySepBtn.disabled = false;
    exportBtn.disabled = false;
    diagRunBtn.disabled = false;
    diagCtxBtn.disabled = false;
    state.lastReportMarkdown = "";
    state.lastDiagContext = null;
    state.lastDebugPrompt = null;
    diagExportBtn.disabled = true;
    diagContextDetails.classList.add("hidden");
    diagStatusEl.classList.add("hidden");
    if (state.debugEnabled) {
      diagPromptDebugDetails.open = false;
      diagSystemPromptPre.textContent = "点击「预览当前 Prompt」或「生成 AI 诊断报告」查看完整发送内容。";
      diagUserPromptPre.textContent = "尚未加载";
      diagPromptMetaEl.textContent = "";
    }
    diagReportOutput.classList.add("empty-report");
    diagReportOutput.textContent =
      `已就绪（共 ${payload.analysis.segments.length} 个分段）。点击「✨ 生成 AI 诊断报告」调用 ${diagModelSelect.value || "gemini-3.5-flash-lite"} 生成详细诊断。`;

    // Sync sliders to the actual params used (including auto-calibrated P1/P2/F3)
    if (payload.analysis.params) {
      applyParamsToSliders(payload.analysis.params);
      if (autoCalToggle.checked) {
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      }
    }
    if (payload.analysis.separation_config) {
      applySeparationConfigToUi(payload.analysis.separation_config);
    }
    renderSeparationStats(payload.analysis.separation_stats);
    if (payload.analysis.denoise_config) {
      applyDenoiseConfigToUi(payload.analysis.denoise_config);
    }
    renderDenoiseStats(payload.analysis.denoise_stats);
    renderCalibrationSummary(payload.analysis.calibration);

    const targetAudioUrl =
      state.audioMode === "raw"
        ? state.audioUrlRaw
        : state.audioMode === "vocals"
          ? state.audioUrlVocals
          : state.audioUrlProcessed;
    if (audioEl.getAttribute("data-url") !== targetAudioUrl) {
      audioEl.src = targetAudioUrl;
      audioEl.setAttribute("data-url", targetAudioUrl);
      audioEl.load();
    }

    renderDistribution();
    renderSegmentTable();
    updateEdgeAverage();
    rebuildAllLayers();
    updateInspectorAtTime(0, true);
  }

  function renderCalibrationSummary(cal) {
    if (!cal) {
      calSummaryEl.textContent = "上传或录音后将自动估算你的换声点与基准共振峰。";
      applyCalBtn.classList.add("hidden");
      return;
    }
    const confPct = Math.round((cal.confidence || 0) * 100);
    const modeTag = cal.method === "transition" ? "声学过渡检测" : cal.method === "tessitura_formant" ? "音域+F3估算" : "默认回退";
    calSummaryEl.innerHTML =
      `<strong>P1 ${cal.passaggio_1_note}</strong> (${cal.passaggio_1_midi.toFixed(1)}) · ` +
      `<strong>P2 ${cal.passaggio_2_note}</strong> (${cal.passaggio_2_midi.toFixed(1)}) · ` +
      `<strong>F3 ${Math.round(cal.larynx_neutral_f3_hz)} Hz</strong> · ` +
      `置信度 <strong>${confPct}%</strong> (${modeTag})<br/>${cal.reason}`;
    applyCalBtn.classList.toggle("hidden", cal.confidence <= 0);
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
    const startMs = performance.now();
    setStatus("");
    setBusy(true);
    showProgress(2, "启动 6 声区测试音任务...", startMs);
    try {
      const autoCal = autoCalToggle.checked ? "true" : "false";
      const res = await fetch(`/api/jobs/demo?auto_calibrate=${autoCal}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(getCurrentParams()),
      });
      if (!res.ok) throw new Error(await res.text());
      const { job_id } = await res.json();
      const payload = await pollJobUntilDone(job_id, startMs, 5);
      showProgress(100, "渲染图表...", startMs);
      applySessionPayload(payload);
      const totalSec = ((performance.now() - startMs) / 1000).toFixed(1);
      setStatus(`已加载 6 声区测试音（耗时 ${totalSec}s）。点击时间轴或按空格键播放。`);
    } catch (err) {
      setStatus(`加载测试音失败: ${err.message}`, true);
    } finally {
      setBusy(false);
      hideProgress();
    }
  }

  function postFormWithUploadProgress(url, formData, onUploadFrac) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0) {
          onUploadFrac(ev.loaded / ev.total);
        }
      };
      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText);
          if (xhr.status >= 200 && xhr.status < 300) resolve(data);
          else reject(new Error(data.detail || `请求失败 (${xhr.status})`));
        } catch {
          reject(new Error(`服务器返回异常 (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("网络连接失败"));
      xhr.send(formData);
    });
  }

  async function uploadAudioFile(fileOrBlob, filename) {
    const startMs = performance.now();
    setStatus("");
    setBusy(true);
    showProgress(1, `上传音频 ${filename}...`, startMs);

    const form = new FormData();
    form.append("file", fileOrBlob, filename);
    form.append("params_json", JSON.stringify(getCurrentParams()));
    form.append("separation_json", JSON.stringify(getCurrentSeparationConfig()));
    form.append("denoise_json", JSON.stringify(getCurrentDenoiseConfig()));
    form.append("auto_calibrate", autoCalToggle.checked ? "true" : "false");

    try {
      const { job_id } = await postFormWithUploadProgress("/api/jobs/analyze", form, (frac) => {
        showProgress(1 + frac * 11, `上传音频 ${filename}...`, startMs);
      });
      const data = await pollJobUntilDone(job_id, startMs, 12);
      showProgress(100, "渲染图表...", startMs);
      applySessionPayload(data);
      const totalSec = ((performance.now() - startMs) / 1000).toFixed(1);
      setStatus(
        `分析完成：${filename}（时长 ${data.analysis.duration_s.toFixed(2)}s，识别到 ${data.analysis.segments.length} 个声区段落，预处理耗时 ${totalSec}s）`
      );
    } catch (err) {
      setStatus(`分析出错: ${err.message}`, true);
    } finally {
      setBusy(false);
      hideProgress();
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
        state.lastInspectorIdx = -1;
        renderDistribution();
        renderSegmentTable();
        updateEdgeAverage();
        rebuildAllLayers();
        updateInspectorAtTime(state.hoverTime ?? state.cursorTime, true);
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

  function updateInspectorAtTime(t, force = false) {
    if (!state.analysis) return;
    const idx = findFrameIndexAtTime(t);
    if (idx < 0) return;
    if (!force && idx === state.lastInspectorIdx) return;
    state.lastInspectorIdx = idx;

    const frame = state.analysis.frames[idx];
    const pred = state.analysis.predictions[idx];

    dom.inspectorTime.textContent = `@ ${frame.time_s.toFixed(2)}s`;
    dom.vF0.textContent = frame.voiced ? `${frame.f0_hz} Hz (${frame.note})` : "无声/气声";
    dom.vRms.textContent = `${frame.rms_db} dB`;
    dom.vH1H2.textContent = frame.h1_h2_db !== null ? `${frame.h1_h2_db} dB` : "—";
    dom.vH1A3.textContent = frame.h1_a3_db !== null ? `${frame.h1_a3_db} dB` : "—";
    dom.vSlope.textContent = frame.spectral_slope_db_oct !== null ? `${frame.spectral_slope_db_oct} dB/oct` : "—";
    dom.vHnr.textContent = frame.hnr_db !== null ? `${frame.hnr_db} dB` : "—";
    dom.vCpp.textContent = frame.cpp_db !== null ? `${frame.cpp_db} dB` : "—";
    dom.vAper.textContent = `${frame.yin_aperiodicity}`;
    dom.vWeight.textContent = pred.weight !== null ? `${Math.round(pred.weight * 100)}%` : "—";
    dom.vBreath.textContent = pred.breathiness !== null ? `${Math.round(pred.breathiness * 100)}%` : "—";
    dom.vEdge.textContent = pred.edge_degree !== null ? `${Math.round(pred.edge_degree * 100)}% (${pred.edge_level})` : "—";
    dom.vCoreDb.textContent = `${frame.edge_core_db} dB`;
    dom.vTwangDb.textContent = `${frame.twang_prominence_db} dB`;
    dom.vF3.textContent = frame.f3_hz !== null ? `${Math.round(frame.f3_hz)} Hz` : "—";

    // Update Physiology Meters (Larynx Height, Twang, Vocal Tension)
    if (pred.voiced && pred.larynx_height !== null) {
      const f1 = frame.f1_hz !== null ? Math.round(frame.f1_hz) : "—";
      const f2 = frame.f2_hz !== null ? Math.round(frame.f2_hz) : "—";
      const f3 = frame.f3_hz !== null ? Math.round(frame.f3_hz) : "—";
      dom.formantSummary.textContent = `F1/F2/F3: ${f1} / ${f2} / ${f3} Hz`;

      const lm = LARYNX_META[pred.larynx_level] || LARYNX_META.NEUTRAL;
      const lPct = Math.round(pred.larynx_height * 100);
      dom.larynxPill.textContent = `${lm.zh} (${lPct >= 0 ? "+" : ""}${lPct}%)`;
      dom.larynxPill.style.background = lm.color;
      dom.larynxPill.classList.remove("muted-badge");
      dom.larynxNeedle.style.left = `${Math.max(0, Math.min(100, (pred.larynx_height + 1) * 50))}%`;
      dom.larynxNeedle.classList.remove("hidden");

      const tm = TWANG_META[pred.twang_level] || TWANG_META.NONE;
      const tPct = Math.round((pred.twang_degree || 0) * 100);
      dom.twangPill.textContent = `${tm.zh} · ${tPct}%`;
      dom.twangPill.style.background = tm.color;
      dom.twangPill.classList.remove("muted-badge");
      dom.twangFill.style.width = `${tPct}%`;

      const sm = TENSION_META[pred.tension_level] || TENSION_META.BALANCED;
      const sPct = Math.round((pred.tension_degree || 0) * 100);
      dom.tensionPill.textContent = `${sm.zh} · ${sPct}%`;
      dom.tensionPill.style.background = sm.color;
      dom.tensionPill.classList.remove("muted-badge");
      dom.tensionNeedle.style.left = `${sPct}%`;
      dom.tensionNeedle.classList.remove("hidden");
    } else {
      dom.formantSummary.textContent = "F1/F2/F3 —";
      [dom.larynxPill, dom.twangPill, dom.tensionPill].forEach((el) => {
        el.textContent = "—";
        el.style.background = "";
        el.classList.add("muted-badge");
      });
      dom.larynxNeedle.classList.add("hidden");
      dom.tensionNeedle.classList.add("hidden");
      dom.twangFill.style.width = "0%";
    }

    // Update Edge Scale Meter card & top badge
    if (pred.voiced && pred.edge_degree !== null && pred.edge_level) {
      const pct = Math.round(pred.edge_degree * 100);
      const em = EDGE_LEVEL_META[pred.edge_level] || EDGE_LEVEL_META.L3;
      dom.edgePctValue.textContent = `${pct}%`;
      dom.edgePctValue.style.color = em.color;
      dom.edgeLevelPill.textContent = em.zh;
      dom.edgeLevelPill.style.background = em.color;
      dom.edgeLevelPill.classList.remove("muted-badge");
      dom.edgeNeedle.style.left = `${pct}%`;
      dom.edgeNeedle.classList.remove("hidden");
      dom.edgeDesc.textContent = em.desc;

      liveEdgeBadge.textContent = `${em.zh} · ${pct}%`;
      liveEdgeBadge.style.background = em.color;
      liveEdgeBadge.classList.remove("muted-badge");

      const thinPct = Math.round((pred.thinness || 0) * 100);
      const closePct = Math.round((pred.closure || 0) * 100);
      const corePct = Math.round((pred.core_focus || 0) * 100);
      dom.edgeThinFill.style.width = `${thinPct}%`;
      dom.edgeThinVal.textContent = `${thinPct}%`;
      dom.edgeCloseFill.style.width = `${closePct}%`;
      dom.edgeCloseVal.textContent = `${closePct}%`;
      dom.edgeCoreFill.style.width = `${corePct}%`;
      dom.edgeCoreVal.textContent = `${corePct}%`;
    } else {
      dom.edgePctValue.textContent = "—";
      dom.edgePctValue.style.color = "#64748b";
      dom.edgeLevelPill.textContent = "无声 / 气口";
      dom.edgeLevelPill.style.background = "";
      dom.edgeLevelPill.classList.add("muted-badge");
      dom.edgeNeedle.classList.add("hidden");
      liveEdgeBadge.textContent = "—";
      liveEdgeBadge.style.background = "";
      liveEdgeBadge.classList.add("muted-badge");
      dom.edgeThinFill.style.width = "0%";
      dom.edgeThinVal.textContent = "—";
      dom.edgeCloseFill.style.width = "0%";
      dom.edgeCloseVal.textContent = "—";
      dom.edgeCoreFill.style.width = "0%";
      dom.edgeCoreVal.textContent = "—";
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

    const regs = state.meta.registers;
    for (let i = 0; i < regs.length; i++) {
      const id = regs[i].id;
      const pct = Math.round((pred.probs[id] || 0) * 100);
      if (dom.probVals[id]) dom.probVals[id].textContent = `${pct}%`;
      if (dom.probFills[id]) dom.probFills[id].style.width = `${pct}%`;
    }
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
      segBodyEl.innerHTML = `<tr><td colspan="12" class="empty-cell">未检测到有效发声片段。</td></tr>`;
      return;
    }

    const frag = document.createDocumentFragment();
    state.analysis.segments.forEach((seg, i) => {
      const reg = state.regMap[seg.register];
      const em = EDGE_LEVEL_META[seg.edge_level] || EDGE_LEVEL_META.L3;
      const lm = LARYNX_META[seg.larynx_level] || LARYNX_META.NEUTRAL;
      const tm = TWANG_META[seg.twang_level] || TWANG_META.NONE;
      const sm = TENSION_META[seg.tension_level] || TENSION_META.BALANCED;
      const lPct = Math.round(seg.avg_larynx_height * 100);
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
        <td><span class="pill" style="background:${em.color}">${Math.round(seg.avg_edge_degree * 100)}% ${seg.edge_level}</span></td>
        <td><span class="pill" style="background:${lm.color}">${lm.short} ${lPct >= 0 ? "+" : ""}${lPct}%</span></td>
        <td><span class="pill" style="background:${tm.color}">${Math.round(seg.avg_twang_degree * 100)}%</span></td>
        <td><span class="pill" style="background:${sm.color}">${Math.round(seg.avg_tension_degree * 100)}%</span></td>
      `;
      tr.addEventListener("click", () => {
        seekTo(seg.start_s, true);
      });
      frag.appendChild(tr);
    });
    segBodyEl.appendChild(frag);
  }

  function syncLayerSize(displayCanvas, layer) {
    const dpr = window.devicePixelRatio || 1;
    const rect = displayCanvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = parseInt(displayCanvas.getAttribute("height"), 10) || 200;
    const pw = Math.floor(w * dpr);
    const ph = Math.floor(h * dpr);

    if (displayCanvas.width !== pw || displayCanvas.height !== ph) {
      displayCanvas.width = pw;
      displayCanvas.height = ph;
    }
    if (layer.canvas.width !== pw || layer.canvas.height !== ph) {
      layer.canvas.width = pw;
      layer.canvas.height = ph;
    }
    layer.w = w;
    layer.h = h;
    layer.dpr = dpr;

    const ctx = layer.canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function rebuildPitchLayer() {
    const { ctx, w, h } = syncLayerSize(pitchCanvas, layers.pitch);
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

    // Stack-safe min/max scan (handles arbitrarily long audio)
    let loMidi = Math.min(44, params.passaggio_1_midi - 8);
    let hiMidi = Math.max(76, params.passaggio_2_midi + 6);
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (f.voiced && f.midi !== null) {
        if (f.midi < loMidi) loMidi = f.midi;
        if (f.midi > hiMidi) hiMidi = f.midi;
      }
    }
    const minMidi = loMidi - 2;
    const maxMidi = hiMidi + 2;

    const xOf = (t) => padL + (t / dur) * plotW;
    const yOf = (m) => padT + (1 - (m - minMidi) / (maxMidi - minMidi)) * plotH;

    // 1. Segment background color bands
    const segs = state.analysis.segments;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      const reg = state.regMap[seg.register];
      const x1 = xOf(seg.start_s);
      const x2 = xOf(seg.end_s);
      ctx.fillStyle = `${reg.color}24`;
      ctx.fillRect(x1, padT, Math.max(1.5, x2 - x1), plotH);
      ctx.fillStyle = reg.color;
      ctx.fillRect(x1, padT, Math.max(1.5, x2 - x1), 3);

      if (x2 - x1 > 34) {
        ctx.fillStyle = reg.color;
        ctx.font = "600 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(reg.zh_name, (x1 + x2) / 2, padT + 15);
      }
    }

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

    // 4. Pitch curve batched by color and decimated to <= ~2 pts/px
    const stride = Math.max(1, Math.floor(frames.length / Math.max(400, plotW * 2)));
    const maxGap = Math.max(0.08, stride * 0.025 * 2);
    ctx.lineWidth = 2.6;
    let activeColor = null;
    let pathOpen = false;
    let lastDrawn = null;

    for (let i = 0; i < frames.length; i += stride) {
      const curr = frames[i];
      const pred = preds[i];
      if (!curr.voiced || curr.midi === null) {
        lastDrawn = null;
        continue;
      }
      const reg = state.regMap[pred.register];
      const color = reg ? reg.color : "#94a3b8";
      const connected =
        lastDrawn !== null &&
        curr.time_s - lastDrawn.time_s <= maxGap &&
        Math.abs(curr.midi - lastDrawn.midi) <= 9;

      if (color !== activeColor) {
        if (pathOpen) ctx.stroke();
        ctx.beginPath();
        ctx.strokeStyle = color;
        activeColor = color;
        pathOpen = true;
        if (connected) {
          ctx.moveTo(xOf(lastDrawn.time_s), yOf(lastDrawn.midi));
          ctx.lineTo(xOf(curr.time_s), yOf(curr.midi));
        } else {
          ctx.moveTo(xOf(curr.time_s), yOf(curr.midi));
        }
      } else if (connected) {
        ctx.lineTo(xOf(curr.time_s), yOf(curr.midi));
      } else {
        ctx.moveTo(xOf(curr.time_s), yOf(curr.midi));
      }
      lastDrawn = curr;
    }
    if (pathOpen) ctx.stroke();

    // Time axis ticks scaled cleanly for short or multi-minute songs
    const step =
      dur <= 5 ? 0.5 : dur <= 15 ? 1 : dur <= 40 ? 2 : dur <= 120 ? 5 : dur <= 300 ? 15 : dur <= 900 ? 30 : 60;
    ctx.fillStyle = "#64748b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    for (let t = 0; t <= dur + 0.001; t += step) {
      const x = xOf(t);
      ctx.fillText(`${t.toFixed(step < 1 ? 1 : 0)}s`, x, h - 6);
    }
  }

  function rebuildFeatureLayer() {
    const { ctx, w, h } = syncLayerSize(featureCanvas, layers.feature);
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
      for (let idx = 0; idx < peaks.length; idx++) {
        const bh = peaks[idx] * plotH * 0.85;
        ctx.fillRect(padL + (idx / peaks.length) * plotW, midY - bh / 2, barW, bh);
      }
    }

    const frames = state.analysis.frames;
    const preds = state.analysis.predictions;
    const stride = Math.max(1, Math.floor(frames.length / Math.max(400, plotW * 2)));

    function drawSeries(getter, minV, maxV, color) {
      const span = maxV - minV;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < frames.length; i += stride) {
        const v = getter(i);
        if (v === null || v === undefined) {
          started = false;
          continue;
        }
        const clamped = v < minV ? minV : v > maxV ? maxV : v;
        const x = xOf(frames[i].time_s);
        const y = padT + (1 - (clamped - minV) / span) * plotH;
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
      drawSeries((i) => preds[i].weight, 0, 1, "#22c55e");
      drawSeries((i) => preds[i].breathiness, 0, 1, "#a855f7");
      drawSeries((i) => preds[i].edge_degree, 0, 1, "#06b6d4");
    } else if (state.featureMode === "edge") {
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
      drawSeries((i) => preds[i].breathiness, 0, 1, "rgba(168,85,247,0.55)");
      drawSeries((i) => preds[i].edge_degree, 0, 1, "#22d3ee");
    } else if (state.featureMode === "phys") {
      const midY = padT + plotH / 2;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(56,189,248,0.4)";
      ctx.beginPath();
      ctx.moveTo(padL, midY);
      ctx.lineTo(w - padR, midY);
      ctx.stroke();
      ctx.restore();
      drawYLabels("0%/低", "50%/中", "100%/高");
      drawSeries((i) => (preds[i].larynx_height !== null ? (preds[i].larynx_height + 1) / 2 : null), 0, 1, "#38bdf8");
      drawSeries((i) => preds[i].twang_degree, 0, 1, "#f59e0b");
      drawSeries((i) => preds[i].tension_degree, 0, 1, "#ef4444");
    } else if (state.featureMode === "gate") {
      // Draw RMS dBFS (-70..0 dB), threshold & close threshold dashed lines, and Gate Gain (0..100%)
      const dnCfg = state.analysis.denoise_config || getCurrentDenoiseConfig();
      const threshDb = dnCfg.gate_threshold_db ?? -40;
      const closeDb = threshDb - (dnCfg.gate_hysteresis_db ?? 4);
      const yDb = (db) => padT + (1 - (Math.max(-70, Math.min(0, db)) + 70) / 70) * plotH;

      [
        { db: threshDb, label: `Open ${threshDb} dB`, color: "#f59e0b" },
        { db: closeDb, label: `Close ${closeDb} dB`, color: "#f97316" },
      ].forEach((ln) => {
        const y = yDb(ln.db);
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = `${ln.color}bb`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = ln.color;
        ctx.font = "600 10px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(ln.label, w - padR - 4, y - 3);
      });

      drawYLabels("-70dB", "-35dB", "0dB / 100%");
      drawSeries((i) => frames[i].rms_db, -70, 0, "#38bdf8");

      // Gate Gain envelope curve (0..1 -> full plot height)
      const gateEnv = state.analysis.gate_envelope || [];
      if (gateEnv.length > 1) {
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < gateEnv.length; i++) {
          const x = padL + (i / (gateEnv.length - 1)) * plotW;
          const y = padT + (1 - Math.max(0, Math.min(1, gateEnv[i]))) * plotH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    } else if (state.featureMode === "tilt") {
      drawYLabels("-10", "15", "40 dB");
      drawSeries((i) => frames[i].h1_h2_db, -10, 40, "#f97316");
      drawSeries((i) => frames[i].h1_a3_db, -10, 40, "#38bdf8");
      drawSeries((i) => (frames[i].spectral_slope_db_oct !== null ? -frames[i].spectral_slope_db_oct : null), -10, 40, "#eab308");
    } else {
      drawYLabels("0", "15", "30 dB");
      drawSeries((i) => frames[i].hnr_db, 0, 30, "#38bdf8");
      drawSeries((i) => frames[i].cpp_db, 0, 30, "#f43f5e");
    }
  }

  function rebuildXYLayer() {
    const { ctx, w, h } = syncLayerSize(xyCanvas, layers.xy);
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

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText("气声度 Breathiness →", padL + plotW / 2, h - 7);
    ctx.save();
    ctx.translate(12, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("闭合/厚重度 Weight →", 0, 0);
    ctx.restore();

    if (!state.analysis) return;

    // Decimate scatter dots on long recordings (cap at ~2500 points for crisp speed)
    const preds = state.analysis.predictions;
    const stride = Math.max(1, Math.floor(preds.length / 2500));
    for (let i = 0; i < preds.length; i += stride) {
      const p = preds[i];
      if (!p.voiced || p.weight === null || p.breathiness === null) continue;
      const reg = state.regMap[p.register];
      ctx.fillStyle = reg ? `${reg.color}88` : "#94a3b888";
      ctx.fillRect(xOf(p.breathiness) - 2, yOf(p.weight) - 2, 4, 4);
    }
  }

  function blitTimelineOverlay(displayCanvas, layer, padT, padB) {
    if (!layer.w || !layer.h) return;
    const ctx = displayCanvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(layer.canvas, 0, 0);
    if (!state.analysis) return;

    ctx.setTransform(layer.dpr, 0, 0, layer.dpr, 0, 0);
    const padL = 46;
    const padR = 14;
    const plotW = layer.w - padL - padR;
    const plotH = layer.h - padT - padB;
    const dur = Math.max(state.analysis.duration_s, 0.1);
    const xOf = (t) => padL + (t / dur) * plotW;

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

  function blitXYOverlay() {
    const layer = layers.xy;
    if (!layer.w || !layer.h) return;
    const ctx = xyCanvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(layer.canvas, 0, 0);
    if (!state.analysis) return;

    const activeT = state.hoverTime ?? state.cursorTime;
    const idx = findFrameIndexAtTime(activeT);
    if (idx < 0) return;
    const p = state.analysis.predictions[idx];
    if (!p.voiced || p.weight === null || p.breathiness === null) return;

    ctx.setTransform(layer.dpr, 0, 0, layer.dpr, 0, 0);
    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 28;
    const plotW = layer.w - padL - padR;
    const plotH = layer.h - padT - padB;
    const cx = padL + p.breathiness * plotW;
    const cy = padT + (1 - p.weight) * plotH;

    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.stroke();
  }

  function renderOverlays() {
    blitTimelineOverlay(pitchCanvas, layers.pitch, 22, 24);
    blitTimelineOverlay(featureCanvas, layers.feature, 14, 20);
    blitXYOverlay();
  }

  function rebuildAllLayers() {
    rebuildPitchLayer();
    rebuildFeatureLayer();
    rebuildXYLayer();
    renderOverlays();
  }

  function clearSegmentPlaybackHighlight() {
    state.playStopAt = null;
    state.playingSegIndex = null;
    diagReportOutput.querySelectorAll(".seg-link.playing").forEach((el) => el.classList.remove("playing"));
  }

  function playSegmentByIndex(segIndex1Based) {
    const segs = state.analysis?.segments;
    if (!segs || segIndex1Based < 1 || segIndex1Based > segs.length) return;
    const seg = segs[segIndex1Based - 1];
    clearSegmentPlaybackHighlight();
    state.playStopAt = seg.end_s;
    state.playingSegIndex = segIndex1Based;
    diagReportOutput
      .querySelectorAll(`.seg-link[data-seg-idx="${segIndex1Based}"]`)
      .forEach((el) => el.classList.add("playing"));
    seekTo(seg.start_s, true, true);
  }

  function seekTo(timeS, autoPlay = false, keepSegmentStop = false) {
    if (!state.analysis) return;
    if (!keepSegmentStop) {
      clearSegmentPlaybackHighlight();
    }
    const clamped = Math.max(0, Math.min(state.analysis.duration_s, timeS));
    state.cursorTime = clamped;
    audioEl.currentTime = clamped;
    currentTimeEl.textContent = `${clamped.toFixed(2)}s`;
    updateInspectorAtTime(clamped);
    renderOverlays();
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
        renderOverlays();
      }
    });
    canvas.addEventListener("mouseleave", () => {
      state.hoverTime = null;
      if (state.analysis) {
        updateInspectorAtTime(state.cursorTime);
        renderOverlays();
      }
    });
  }

  function animationLoop() {
    if (!state.isPlaying) return;
    state.cursorTime = audioEl.currentTime;
    if (state.playStopAt !== null && state.cursorTime >= state.playStopAt) {
      audioEl.pause();
      state.cursorTime = state.playStopAt;
      clearSegmentPlaybackHighlight();
      currentTimeEl.textContent = `${state.cursorTime.toFixed(2)}s`;
      updateInspectorAtTime(state.cursorTime);
      renderOverlays();
      return;
    }
    currentTimeEl.textContent = `${state.cursorTime.toFixed(2)}s`;
    if (state.hoverTime === null) {
      updateInspectorAtTime(state.cursorTime);
    }
    renderOverlays();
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
    clearSegmentPlaybackHighlight();
    if (state.rafId) cancelAnimationFrame(state.rafId);
  });

  playBtn.addEventListener("click", () => {
    if (!state.analysis) return;
    clearSegmentPlaybackHighlight();
    if (audioEl.paused) audioEl.play().catch(() => {});
    else audioEl.pause();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.code === "Space" && ev.target.tagName !== "INPUT" && ev.target.tagName !== "BUTTON") {
      ev.preventDefault();
      if (!playBtn.disabled) playBtn.click();
    }
  });

  // Feature tabs with color-swatch legends
  const TAB_LEGENDS = {
    axes: [
      { color: "#22c55e", label: "闭合/厚重度 (Weight)" },
      { color: "#a855f7", label: "气声度 (Breathiness)" },
      { color: "#06b6d4", label: "边缘化程度 (Edge)" },
      { color: "rgba(148,163,184,0.45)", label: "波形包络" },
    ],
    edge: [
      { color: "#22d3ee", label: "边缘化曲线" },
      { color: "rgba(168,85,247,0.7)", label: "气声参考" },
      { color: "#ef4444", label: "L1" },
      { color: "#f97316", label: "L2" },
      { color: "#eab308", label: "L3" },
      { color: "#14b8a6", label: "L4" },
      { color: "#06b6d4", label: "L5" },
    ],
    phys: [
      { color: "#38bdf8", label: "喉位高低 (虚线=中立)" },
      { color: "#f59e0b", label: "咽音 Twang" },
      { color: "#ef4444", label: "声带张力" },
    ],
    gate: [
      { color: "#10b981", label: "门限增益包络 (Gate A/H/R)" },
      { color: "#38bdf8", label: "信号电平 RMS (dBFS)" },
      { color: "#f59e0b", label: "开/关门限阈值" },
    ],
    tilt: [
      { color: "#f97316", label: "H1–H2 (dB)" },
      { color: "#38bdf8", label: "H1–A3 (dB)" },
      { color: "#eab308", label: "-Slope (dB/oct)" },
    ],
    noise: [
      { color: "#38bdf8", label: "HNR (dB)" },
      { color: "#f43f5e", label: "CPP (dB)" },
    ],
  };

  function renderFeatureLegend(mode) {
    const items = TAB_LEGENDS[mode] || [];
    featureLegendEl.innerHTML = items
      .map(
        (it) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${it.color}"></span>${it.label}</span>`
      )
      .join("");
  }

  document.querySelectorAll("#featureTabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#featureTabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.featureMode = btn.dataset.mode;
      renderFeatureLegend(state.featureMode);
      rebuildFeatureLayer();
      blitTimelineOverlay(featureCanvas, layers.feature, 14, 20);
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
      if (preset.larynx_neutral_f3_hz !== undefined) {
        sliders.larynx_neutral_f3_hz.value = String(preset.larynx_neutral_f3_hz);
      }
      scheduleReclassify();
    });
  });

  // Vocal Separation, Denoise & Gate sliders, 3-way A/B/C switch, and Reprocess trigger
  function switchAudioMode(mode) {
    if (!state.sessionId || state.audioMode === mode) return;
    state.audioMode = mode;
    abProcBtn.classList.toggle("active", mode === "processed");
    abVocalsBtn.classList.toggle("active", mode === "vocals");
    abRawBtn.classList.toggle("active", mode === "raw");

    const wasPlaying = !audioEl.paused;
    const savedTime = audioEl.currentTime || state.cursorTime || 0;
    const nextUrl =
      mode === "raw"
        ? state.audioUrlRaw
        : mode === "vocals"
          ? state.audioUrlVocals
          : state.audioUrlProcessed;
    if (!nextUrl) return;
    audioEl.src = nextUrl;
    audioEl.setAttribute("data-url", nextUrl);
    audioEl.load();
    audioEl.addEventListener(
      "loadedmetadata",
      () => {
        audioEl.currentTime = Math.min(savedTime, audioEl.duration || savedTime);
        if (wasPlaying) audioEl.play().catch(() => {});
      },
      { once: true }
    );
  }

  abProcBtn.addEventListener("click", () => switchAudioMode("processed"));
  abVocalsBtn.addEventListener("click", () => switchAudioMode("vocals"));
  abRawBtn.addEventListener("click", () => switchAudioMode("raw"));

  sepModelSelect.addEventListener("change", updateSeparationModelDesc);

  Object.values(dnSliders).forEach((el) => el.addEventListener("input", updateDenoiseLabels));
  dnEnabledToggle.addEventListener("change", updateDenoiseLabels);
  dnGateToggle.addEventListener("change", updateDenoiseLabels);

  resetDenoiseBtn.addEventListener("click", () => {
    if (state.meta?.default_denoise) {
      applyDenoiseConfigToUi(state.meta.default_denoise);
    }
  });

  async function runReprocess(stageText, doneText) {
    if (!state.sessionId) return;
    const startMs = performance.now();
    setStatus("");
    setBusy(true);
    showProgress(3, stageText, startMs);
    try {
      const res = await fetch(`/api/sessions/${state.sessionId}/reprocess`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          separation: getCurrentSeparationConfig(),
          denoise: getCurrentDenoiseConfig(),
          params: getCurrentParams(),
          auto_calibrate: autoCalToggle.checked,
        }),
      });
      const startData = await res.json();
      if (!res.ok) throw new Error(startData.detail || "重新处理失败");
      const payload = await pollJobUntilDone(startData.job_id, startMs, 5);
      showProgress(100, "更新图表与音频...", startMs);
      applySessionPayload(payload);
      const sec = ((performance.now() - startMs) / 1000).toFixed(1);
      setStatus(`${doneText}（耗时 ${sec}s），可点击播放栏「最终处理 / 分离人声 / 原曲」对比听感。`);
    } catch (err) {
      setStatus(`重新处理出错: ${err.message}`, true);
    } finally {
      setBusy(false);
      hideProgress();
    }
  }

  applySepBtn.addEventListener("click", () =>
    runReprocess("正在执行 AI 人声分离并重新分析...", "AI 人声分离与声区分析已完成")
  );

  applyDenoiseBtn.addEventListener("click", () =>
    runReprocess("应用新的降噪与 A/H/R 门限参数...", "降噪/门限已重新应用")
  );

  // Sliders
  Object.values(sliders).forEach((el) => {
    el.addEventListener("input", scheduleReclassify);
  });

  applyCalBtn.addEventListener("click", () => {
    const cal = state.analysis?.calibration;
    if (!cal) return;
    sliders.passaggio_1_midi.value = String(cal.passaggio_1_midi);
    sliders.passaggio_2_midi.value = String(cal.passaggio_2_midi);
    sliders.larynx_neutral_f3_hz.value = String(cal.larynx_neutral_f3_hz);
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    scheduleReclassify();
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

  // ---- AI Vocal Diagnosis Report (Gemini) ----
  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInlineLatex(expr) {
    let cleaned = expr
      .replace(/\\ge\b/g, "≥")
      .replace(/\\le\b/g, "≤")
      .replace(/\\approx\b/g, "≈")
      .replace(/\\pm\b/g, "±")
      .replace(/\\times\b/g, "×")
      .replace(/\\to\b|\\rightarrow\b/g, "→")
      .replace(/\\left|\\right/g, "")
      .replace(/\\text\{([^}]+)\}/g, "$1")
      .replace(/\\mathrm\{([^}]+)\}/g, "$1")
      .replace(/\\%/g, "%")
      .replace(/\\#/g, "#")
      .replace(/([A-Za-z#]+)_\{([^}]+)\}/g, "$1<sub>$2</sub>")
      .replace(/([A-Za-z#]+)_([A-Za-z0-9#]+)/g, "$1<sub>$2</sub>")
      .replace(/([A-Za-z0-9]+)\^\{([^}]+)\}/g, "$1<sup>$2</sup>")
      .replace(/([A-Za-z0-9]+)\^([A-Za-z0-9+\-]+)/g, "$1<sup>$2</sup>")
      .replace(/[{}]/g, "")
      .trim();
    return `<span class="math-inline">${cleaned}</span>`;
  }

  function makeSegmentButtonHtml(segNumStr) {
    const idx = parseInt(segNumStr, 10);
    const segs = state.analysis?.segments || [];
    if (!Number.isFinite(idx) || idx < 1 || idx > segs.length) {
      return `<code>[Seg #${segNumStr}]</code>`;
    }
    const seg = segs[idx - 1];
    const reg = state.regMap[seg.register];
    const color = reg ? reg.color : "#3b82f6";
    const regName = reg ? reg.zh_name : seg.register;
    const range = `${seg.start_s.toFixed(2)}s–${seg.end_s.toFixed(2)}s`;
    return (
      `<button type="button" class="seg-link" data-seg-idx="${idx}" ` +
      `style="--seg-color:${color}" ` +
      `title="点击播放第 ${idx} 段 (${range} · ${regName} · ${seg.avg_note})">` +
      `▶ Seg #${idx} · ${regName} (${seg.avg_note})</button>`
    );
  }

  function renderMarkdownWithTimestamps(md) {
    const lines = md.split(/\r?\n/);
    const out = [];
    let inList = false;
    let inTable = false;

    const closeOpen = () => {
      if (inList) { out.push("</ul>"); inList = false; }
      if (inTable) { out.push("</tbody></table>"); inTable = false; }
    };

    const formatInline = (text) => {
      let html = escapeHtml(text);

      // Protect generated HTML & code spans from overlapping regex passes
      const placeholders = [];
      const hold = (snippet) => {
        const key = `\u0000PH${placeholders.length}\u0000`;
        placeholders.push(snippet);
        return key;
      };

      // 1. Canonical [Seg #N] (also tolerate backtick-wrapped `[Seg #N]`, `Seg #N`, or 第N段)
      html = html.replace(/`?\[(?:Seg|Segment)\s*#?(\d+)\]`?/gi, (_, n) =>
        hold(makeSegmentButtonHtml(n))
      );
      html = html.replace(/\b(?:Seg|Segment)\s*#(\d+)\b/gi, (_, n) =>
        hold(makeSegmentButtonHtml(n))
      );
      html = html.replace(/第\s*(\d+)\s*段/g, (_, n) => hold(makeSegmentButtonHtml(n)));

      // 2. Inline code spans
      html = html.replace(/`([^`]+)`/g, (_, code) => hold(`<code>${code}</code>`));

      // 3. Inline LaTeX $...$ (e.g. $F4$, $F_4$, $D_3 - C_5$, $H_1 - H_2$)
      html = html.replace(/\$\$([^$]+)\$\$/g, (_, expr) => hold(formatInlineLatex(expr)));
      html = html.replace(/\$([^$\n]+?)\$/g, (_, expr) => hold(formatInlineLatex(expr)));

      // 4. Bold & italic
      html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

      // 5. Timestamps like 150.20s or 12.5s -> clickable seek buttons
      html = html.replace(
        /(^|[^\w.])(\d{1,4}(?:\.\d{1,2})?)s\b/g,
        '$1<button type="button" class="ts-link" data-seek="$2">$2s</button>'
      );

      // Restore placeholders
      return html.replace(/\u0000PH(\d+)\u0000/g, (_, i) => placeholders[Number(i)]);
    };

    for (let li = 0; li < lines.length; li++) {
      const line = lines[li].trimEnd();
      const trimmed = line.trim();

      if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        const cells = trimmed
          .slice(1, -1)
          .split("|")
          .map((c) => c.trim());
        const isSeparator = cells.every((c) => /^:?-{2,}:?$/.test(c));
        if (isSeparator) continue;
        if (!inTable) {
          if (inList) { out.push("</ul>"); inList = false; }
          const nextTrim = (lines[li + 1] || "").trim();
          const hasSepNext =
            nextTrim.startsWith("|") &&
            nextTrim
              .slice(1, -1)
              .split("|")
              .every((c) => /^:?-{2,}:?$/.test(c.trim()));
          out.push("<table>");
          if (hasSepNext) {
            out.push(`<thead><tr>${cells.map((c) => `<th>${formatInline(c)}</th>`).join("")}</tr></thead><tbody>`);
          } else {
            out.push(`<tbody><tr>${cells.map((c) => `<td>${formatInline(c)}</td>`).join("")}</tr>`);
          }
          inTable = true;
        } else {
          out.push(`<tr>${cells.map((c) => `<td>${formatInline(c)}</td>`).join("")}</tr>`);
        }
        continue;
      }

      if (inTable) {
        out.push("</tbody></table>");
        inTable = false;
      }

      if (/^-{3,}$/.test(trimmed) || /^\*{3,}$/.test(trimmed)) {
        closeOpen();
        out.push("<hr />");
      } else if (/^###\s+/.test(line)) {
        closeOpen();
        out.push(`<h3>${formatInline(line.replace(/^###\s+/, ""))}</h3>`);
      } else if (/^##\s+/.test(line)) {
        closeOpen();
        out.push(`<h2>${formatInline(line.replace(/^##\s+/, ""))}</h2>`);
      } else if (/^#\s+/.test(line)) {
        closeOpen();
        out.push(`<h1>${formatInline(line.replace(/^#\s+/, ""))}</h1>`);
      } else if (/^\s*[-*]\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${formatInline(line.replace(/^\s*[-*]\s+/, ""))}</li>`);
      } else if (/^\s*\d+\.\s+/.test(line)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${formatInline(line.replace(/^\s*\d+\.\s+/, ""))}</li>`);
      } else if (trimmed === "") {
        closeOpen();
      } else {
        closeOpen();
        out.push(`<p>${formatInline(line)}</p>`);
      }
    }
    closeOpen();
    return out.join("\n");
  }

  function setDiagStatus(msg, isError = false) {
    if (!msg) {
      diagStatusEl.classList.add("hidden");
      return;
    }
    diagStatusEl.textContent = msg;
    diagStatusEl.classList.toggle("error", isError);
    diagStatusEl.classList.remove("hidden");
  }

  diagApiKeyInput.addEventListener("change", () => {
    const val = diagApiKeyInput.value.trim();
    if (val) localStorage.setItem("vocal_analyzer_gemini_key", val);
    else localStorage.removeItem("vocal_analyzer_gemini_key");
  });

  diagReportOutput.addEventListener("click", (ev) => {
    const segBtn = ev.target.closest(".seg-link");
    if (segBtn) {
      const segIdx = parseInt(segBtn.dataset.segIdx, 10);
      if (!Number.isNaN(segIdx)) {
        playSegmentByIndex(segIdx);
      }
      return;
    }
    const tsBtn = ev.target.closest(".ts-link");
    if (tsBtn) {
      const sec = parseFloat(tsBtn.dataset.seek);
      if (!Number.isNaN(sec)) {
        seekTo(sec, true);
      }
    }
  });

  function renderDebugPrompt(debugPrompt) {
    if (!state.debugEnabled || !debugPrompt) return;
    state.lastDebugPrompt = debugPrompt;
    const sys = debugPrompt.system_instruction || "";
    const inp = debugPrompt.input || "";
    const totalChars = sys.length + inp.length;
    diagSystemPromptPre.textContent = sys;
    diagUserPromptPre.textContent = inp;
    diagPromptMetaEl.textContent =
      `model=${debugPrompt.model} · temp=${debugPrompt.temperature} · store=${debugPrompt.store} · 共 ${totalChars.toLocaleString()} 字符`;
    diagPromptDebugDetails.classList.remove("hidden");
  }

  async function fetchContextAndDebugPrompt(openContext = true, openDebugPrompt = false) {
    if (!state.sessionId) return;
    const notes = encodeURIComponent(diagNotesInput.value.trim());
    const model = encodeURIComponent(diagModelSelect.value || "gemini-3.5-flash-lite");
    const res = await fetch(
      `/api/sessions/${state.sessionId}/diagnosis-context?user_notes=${notes}&model=${model}`
    );
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "获取上下文失败");
    state.lastDiagContext = data.context;
    const pretty = JSON.stringify(data.context, null, 2);
    diagContextPre.textContent = pretty;
    diagCtxStatsEl.textContent = `${data.context.segments.length} 个分段 · ${(pretty.length / 1024).toFixed(1)} KB JSON`;
    if (openContext) {
      diagContextDetails.classList.remove("hidden");
      diagContextDetails.open = true;
    }
    if (data.debug_prompt) {
      renderDebugPrompt(data.debug_prompt);
      if (openDebugPrompt) diagPromptDebugDetails.open = true;
    }
  }

  diagCtxBtn.addEventListener("click", async () => {
    try {
      await fetchContextAndDebugPrompt(true, false);
    } catch (err) {
      setDiagStatus(`加载分段上下文失败: ${err.message}`, true);
    }
  });

  diagRefreshPromptBtn.addEventListener("click", async () => {
    try {
      await fetchContextAndDebugPrompt(false, true);
    } catch (err) {
      setDiagStatus(`预览 Prompt 失败: ${err.message}`, true);
    }
  });

  diagPromptDebugDetails.addEventListener("toggle", async () => {
    if (diagPromptDebugDetails.open && state.sessionId && !state.lastDebugPrompt) {
      try {
        await fetchContextAndDebugPrompt(false, true);
      } catch (err) {
        setDiagStatus(`加载 Prompt 失败: ${err.message}`, true);
      }
    }
  });

  diagCopyFullPromptBtn.addEventListener("click", async () => {
    if (!state.lastDebugPrompt) return;
    const fullText =
      `=== SYSTEM INSTRUCTION ===\n${state.lastDebugPrompt.system_instruction}\n\n` +
      `=== USER INPUT ===\n${state.lastDebugPrompt.input}`;
    try {
      await navigator.clipboard.writeText(fullText);
      setDiagStatus("已复制完整 Prompt（System + User）到剪贴板。");
    } catch {
      setDiagStatus("复制失败，请手动选中复制。", true);
    }
  });

  diagCopyCtxBtn.addEventListener("click", async () => {
    if (!state.lastDiagContext) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(state.lastDiagContext, null, 2));
      setDiagStatus("已复制完整分段上下文 JSON 到剪贴板。");
    } catch {
      setDiagStatus("复制失败，请手动选中上方 JSON 复制。", true);
    }
  });

  diagRunBtn.addEventListener("click", async () => {
    if (!state.sessionId) return;
    const model = diagModelSelect.value || "gemini-3.5-flash-lite";
    const apiKey = diagApiKeyInput.value.trim() || null;
    const userNotes = diagNotesInput.value.trim();

    const startMs = performance.now();
    diagRunBtn.disabled = true;
    diagRunBtn.textContent = "⏳ 正在调用 Gemini 诊断...";
    setDiagStatus(`正在将 ${state.analysis.segments.length} 个分段的详细声学与机能数据发送给 ${model}...`);

    try {
      const res = await fetch(`/api/sessions/${state.sessionId}/diagnose`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, api_key: apiKey, user_notes: userNotes }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "诊断生成失败");

      state.lastReportMarkdown = data.report_markdown;
      state.lastDiagContext = data.context;
      diagReportOutput.classList.remove("empty-report");
      diagReportOutput.innerHTML = renderMarkdownWithTimestamps(data.report_markdown);
      diagExportBtn.disabled = false;

      const pretty = JSON.stringify(data.context, null, 2);
      diagContextPre.textContent = pretty;
      diagCtxStatsEl.textContent = `${data.segment_count} 个分段 · ${(pretty.length / 1024).toFixed(1)} KB JSON`;
      diagContextDetails.classList.remove("hidden");
      if (data.debug_prompt) {
        renderDebugPrompt(data.debug_prompt);
      }

      const sec = ((performance.now() - startMs) / 1000).toFixed(1);
      setDiagStatus(`✓ 诊断完成（模型：${data.model}，分析 ${data.segment_count} 个分段，耗时 ${sec}s）。点击报告中的蓝色时间戳可直接跳转试听！`);
    } catch (err) {
      setDiagStatus(`生成诊断失败：${err.message}`, true);
    } finally {
      diagRunBtn.disabled = false;
      diagRunBtn.textContent = "✨ 生成 AI 诊断报告";
    }
  });

  diagExportBtn.addEventListener("click", () => {
    if (!state.lastReportMarkdown) return;
    const blob = new Blob([state.lastReportMarkdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(state.filename || "vocal").replace(/\.[^.]+$/, "")}_diagnosis.md`;
    a.click();
    URL.revokeObjectURL(url);
  });

  bindTimelineCanvas(pitchCanvas);
  bindTimelineCanvas(featureCanvas);
  window.addEventListener("resize", () => {
    clearTimeout(state.resizeTimer);
    state.resizeTimer = setTimeout(rebuildAllLayers, 100);
  });

  initMeta().then(() => {
    renderFeatureLegend(state.featureMode);
    rebuildAllLayers();
  });
})();
