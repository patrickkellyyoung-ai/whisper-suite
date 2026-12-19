(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperThemes = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const THEMES = {
    dark: {
      name: "dark",
      "--bg": "#0f111a",
      "--panel": "#161926",
      "--border": "#262b3d",
      "--text": "#e2e8f0",
      "--muted": "#8b95b0",
      "--accent": "#7c3aed",
      "--ok": "#10b981",
      "--err": "#ef4444",
    },
    light: {
      name: "light",
      "--bg": "#f8fafc",
      "--panel": "#ffffff",
      "--border": "#cbd5e1",
      "--text": "#0f172a",
      "--muted": "#64748b",
      "--accent": "#6d28d9",
      "--ok": "#059669",
      "--err": "#dc2626",
    },
  };

  function getTheme(name = "dark", overrides = {}) {
    const base = THEMES[name] || THEMES.dark;
    return { ...base, ...overrides };
  }

  function applyTheme(target, name = "dark", overrides = {}) {
    const tokens = getTheme(name, overrides);
    if (target && target.style && typeof target.style.setProperty === "function") {
      for (const [key, value] of Object.entries(tokens)) {
        if (key.startsWith("--")) {
          target.style.setProperty(key, value);
        }
      }
    }
    return tokens;
  }

  return { THEMES, getTheme, applyTheme };
});
