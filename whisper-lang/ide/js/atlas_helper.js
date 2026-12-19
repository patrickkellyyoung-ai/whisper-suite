(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperAtlasHelper = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const ERROR_MAP = {
    E0001: "Extra closing brace or parenthesis.",
    E0002: "Unclosed brace or parenthesis before end of file.",
    E0003: "Wrong number of arguments passed to a function.",
    E0004: "Undefined name — check spelling or declare with `let`.",
  };

  class AtlasIdeHelper {
    explainError(code, rawMessage) {
      const friendly = ERROR_MAP[code] || "Check syntax around this line.";
      return `${friendly} (${rawMessage})`;
    }

    async askAtlas(prompt, bridgeFetch) {
      if (typeof bridgeFetch !== "function") {
        return { ok: false, offline: true, text: "ATLAS offline; using local error guide." };
      }
      try {
        const res = await bridgeFetch("/api/atlas/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        const data = await res.json();
        return { ok: true, offline: false, text: data.text || "" };
      } catch (err) {
        return { ok: false, offline: true, text: `ATLAS unavailable: ${err.message}` };
      }
    }
  }

  return { AtlasIdeHelper, ERROR_MAP };
});
