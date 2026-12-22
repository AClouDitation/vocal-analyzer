(() => {
  const STORAGE_KEY = "vocal_analyzer_locale";
  const DEFAULT_LOCALE = "en-US";

  const cache = {};
  const listeners = new Set();
  let currentLocale = DEFAULT_LOCALE;
  let supportedLocales = [
    { code: "en-US", label: "English (US)", short: "EN" },
    { code: "zh-CN", label: "简体中文", short: "中文" },
  ];

  function normalizeLocale(raw) {
    if (!raw || typeof raw !== "string") return DEFAULT_LOCALE;
    const cleaned = raw.trim().replace("_", "-").toLowerCase();
    if (cleaned.startsWith("zh")) return "zh-CN";
    if (cleaned.startsWith("en")) return "en-US";
    return DEFAULT_LOCALE;
  }

  function detectPreferredLocale() {
    try {
      const params = new URLSearchParams(window.location.search);
      const urlLang = params.get("lang");
      if (urlLang) return normalizeLocale(urlLang);
    } catch {
      // ignore URL parsing errors
    }
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) return normalizeLocale(saved);
    } catch {
      // ignore storage errors
    }
    return DEFAULT_LOCALE;
  }

  function applyBundle(bundle) {
    if (!bundle || !bundle.locale || !bundle.messages) return;
    currentLocale = normalizeLocale(bundle.locale);
    cache[currentLocale] = bundle.messages;
    if (Array.isArray(bundle.supported_locales) && bundle.supported_locales.length > 0) {
      supportedLocales = bundle.supported_locales;
    }
    document.documentElement.lang = currentLocale;
  }

  function t(key, params = null) {
    const msgs = cache[currentLocale] || cache[DEFAULT_LOCALE] || {};
    let text = msgs[key];
    if (text === undefined) {
      const fallbackMsgs = cache[DEFAULT_LOCALE] || {};
      text = fallbackMsgs[key] !== undefined ? fallbackMsgs[key] : key;
    }
    if (!params) return text;
    return String(text).replace(/\{(\w+)\}/g, (match, name) =>
      Object.prototype.hasOwnProperty.call(params, name) ? String(params[name]) : match
    );
  }

  function applyDom(root = document) {
    document.documentElement.lang = currentLocale;
    const titleVal = t("app.title");
    if (titleVal && titleVal !== "app.title") {
      document.title = titleVal;
    }

    root.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) el.setAttribute("placeholder", t(key));
    });
    root.querySelectorAll("[data-i18n-title]").forEach((el) => {
      const key = el.getAttribute("data-i18n-title");
      if (key) el.setAttribute("title", t(key));
    });
  }

  async function setLocale(locale, persist = true) {
    const target = normalizeLocale(locale);
    if (!cache[target]) {
      const apiUrl = (path) => (window.VocalConfig ? window.VocalConfig.apiUrl(path) : path);
      const res = await fetch(apiUrl(`/api/i18n/${encodeURIComponent(target)}`));
      if (!res.ok) throw new Error(`Failed to load locale: ${target}`);
      const bundle = await res.json();
      applyBundle(bundle);
    } else {
      currentLocale = target;
      document.documentElement.lang = currentLocale;
    }
    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEY, currentLocale);
      } catch {
        // ignore storage errors
      }
    }
    applyDom(document);
    listeners.forEach((fn) => {
      try {
        fn(currentLocale);
      } catch (err) {
        console.error("[i18n] listener error:", err);
      }
    });
    return currentLocale;
  }

  function init(initialBundle) {
    applyBundle(initialBundle);
    applyDom(document);
  }

  function onChange(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  window.VocalI18n = {
    DEFAULT_LOCALE,
    normalizeLocale,
    detectPreferredLocale,
    init,
    setLocale,
    applyDom,
    t,
    onChange,
    getLocale: () => currentLocale,
    getSupportedLocales: () => supportedLocales.slice(),
  };
})();
