(function (root) {
  "use strict";

  const structural = new Set(["INDENT", "DEDENT", "NEWLINE", "EOF"]);
  const categories = {KEYWORD: "keyword", IDENT: "identifier", NUMBER: "number",
    INT: "number", FLOAT: "number", STRING: "string", BOOL: "keyword"};
  const punctuation = new Set(["(", ")", "[", "]", "{", "}", ",", ":", ";", "."]);
  const css = ".wh-highlight{white-space:pre;tab-size:4}" +
    ".wh-token-keyword{color:var(--wh-syntax-keyword,#c678dd)}" +
    ".wh-token-string{color:var(--wh-syntax-string,#98c379)}" +
    ".wh-token-number{color:var(--wh-syntax-number,#d19a66)}" +
    ".wh-token-comment{color:var(--wh-syntax-comment,#7f848e)}" +
    ".wh-token-operator{color:var(--wh-syntax-operator,#56b6c2)}";

  function escape(text) {
    return text.replace(/[&<>"'\r]/g, char => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;", "\r": "&#13;"
    })[char]);
  }

  function span(category, text) {
    return "<span class=\"wh-token-" + category + "\">" + escape(text) + "</span>";
  }

  function trivia(text) {
    return text.split(/(\n)/).map(line => {
      if (line === "\n") return line;
      const hash = line.indexOf("#");
      const prefix = hash < 0 ? line : line.slice(0, hash);
      if (!/^[ \t\r]*$/.test(prefix)) {
        throw new Error("Compiler token stream is incomplete or stale.");
      }
      return escape(prefix) + (hash < 0 ? "" : span("comment", line.slice(hash)));
    }).join("");
  }

  function render(source, tokens) {
    if (typeof source !== "string" || !Array.isArray(tokens)) {
      throw new Error("Highlighting requires source text and tokens from the standalone compiler.");
    }
    // The Python compiler reports code-point offsets; DOM strings use UTF-16.
    const offsets = [0];
    let utf16 = 0;
    for (const char of source) {
      if (char.length === 1 && char.charCodeAt(0) >= 0xd800 && char.charCodeAt(0) <= 0xdfff) {
        throw new Error("Source contains an unpaired UTF-16 surrogate.");
      }
      utf16 += char.length;
      offsets.push(utf16);
    }
    let cursor = 0;
    let html = "";
    for (const token of tokens) {
      if (!token || typeof token.kind !== "string" || typeof token.lexeme !== "string" || !token.span ||
          !Number.isSafeInteger(token.span.start) || !Number.isSafeInteger(token.span.end) ||
          token.span.start < 0 || token.span.end < token.span.start || token.span.end >= offsets.length) {
        throw new Error("Invalid standalone compiler token range.");
      }
      if (structural.has(token.kind)) continue;
      const start = offsets[token.span.start], end = offsets[token.span.end];
      if (start < cursor || start === end || source.slice(start, end) !== token.lexeme) {
        throw new Error("Compiler tokens overlap or do not match the source revision.");
      }
      html += trivia(source.slice(cursor, start));
      const category = categories[token.kind] ||
        (punctuation.has(token.kind) ? "punctuation" : token.kind === token.lexeme ? "operator" : "token");
      html += span(category, token.lexeme);
      cursor = end;
    }
    return html + trivia(source.slice(cursor));
  }

  async function fetchHighlight(url, source) {
    if (typeof source !== "string") throw new Error("Source must be text.");
    const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source}), cache: "no-store"});
    if (!response.ok) throw new Error("Standalone compiler highlighting failed: HTTP " + response.status);
    const payload = await response.json();
    if (payload.source !== source) throw new Error("Standalone compiler returned a stale source revision.");
    return render(source, payload.tokens);
  }

  function mount(container, source, tokens) {
    const html = render(source, tokens);
    const doc = container.ownerDocument;
    const style = doc.createElement("style");
    style.textContent = css;
    const pre = doc.createElement("pre");
    pre.className = "wh-highlight";
    pre.setAttribute("aria-label", "Whisper source");
    pre.innerHTML = html;
    container.replaceChildren(style, pre);
    return pre;
  }

  const api = {render, fetchHighlight, mount, css};
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    if (require.main === module) {
      if (process.argv[2] === "--json") {
        const payload = JSON.parse(process.argv[3]);
        console.log(JSON.stringify({html: render(payload.source, payload.tokens)}));
      } else if (process.argv[2] === "--fetch-json") {
        fetchHighlight(process.argv[3], JSON.parse(process.argv[4]))
          .then(html => console.log(JSON.stringify({html})))
          .catch(error => { console.error(error.message); process.exitCode = 1; });
      } else {
        const path = require("node:path");
        const child = require("node:child_process").spawnSync("python",
          [path.resolve(__dirname, "..", "..", "tests", "test_whisp_122_highlight.py")],
          {stdio: "inherit"});
        if (child.error) throw child.error;
        process.exitCode = child.status === null ? 1 : child.status;
      }
    }
  } else {
    root.WhisperHighlight = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
