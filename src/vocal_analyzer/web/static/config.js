(() => {
  const STORAGE_KEY = "vocal_analyzer_api_base";

  function normalizeBase(raw) {
    if (!raw || typeof raw !== "string") return "";
    const trimmed = raw.trim();
    if (!trimmed || trimmed.toLowerCase() === "local" || trimmed === "/") return "";
    return trimmed.replace(/\/+$/, "");
  }

  // Allow overriding backend URL via ?api=https://your-space.hf.space (or ?api=local to reset)
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.has("api")) {
      const val = normalizeBase(params.get("api") || "");
      if (val) {
        localStorage.setItem(STORAGE_KEY, val);
      } else {
        localStorage.removeItem(STORAGE_KEY);
      }
    }
  } catch {
    // ignore URL or storage access errors
  }

  function getApiBase() {
    try {
      const saved = normalizeBase(localStorage.getItem(STORAGE_KEY) || "");
      if (saved) return saved;
    } catch {
      // ignore storage errors
    }
    return normalizeBase(window.__VOCAL_ANALYZER_DEFAULT_API_BASE__ || "");
  }

  function setApiBase(raw) {
    const cleaned = normalizeBase(raw);
    try {
      if (cleaned) localStorage.setItem(STORAGE_KEY, cleaned);
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
    return cleaned;
  }

  function apiUrl(path) {
    if (!path) return "";
    if (/^https?:\/\//i.test(path)) return path;
    const base = getApiBase();
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    return base ? `${base}${normalizedPath}` : normalizedPath;
  }

  window.VocalConfig = {
    getApiBase,
    setApiBase,
    apiUrl,
  };
})();
