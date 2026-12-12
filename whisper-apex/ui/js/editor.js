/**
 * Whisper APEX Syntax-Highlighted Code Editor.
 */

const KEYWORDS = new Set([
  "def", "class", "return", "import", "from", "if", "else", "elif", "for", "while",
  "try", "except", "with", "as", "pass", "raise", "assert", "yield", "async", "await",
  "const", "let", "var", "function", "export", "default", "true", "false", "null", "None",
]);

export function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

export function highlightCode(code, language = "python") {
  const src = String(code || "");
  const tokenRe = /(#.*$|\/\/.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/gm;

  let out = "";
  let lastIdx = 0;
  for (const match of src.matchAll(tokenRe)) {
    const idx = match.index ?? 0;
    if (idx > lastIdx) {
      out += escapeHtml(src.slice(lastIdx, idx));
    }
    const tok = match[0];
    if (tok.startsWith("#") || tok.startsWith("//")) {
      out += `<span class="tok-comment">${escapeHtml(tok)}</span>`;
    } else if (tok.startsWith('"') || tok.startsWith("'")) {
      out += `<span class="tok-string">${escapeHtml(tok)}</span>`;
    } else if (/^\d/.test(tok)) {
      out += `<span class="tok-number">${escapeHtml(tok)}</span>`;
    } else if (KEYWORDS.has(tok)) {
      out += `<span class="tok-keyword">${escapeHtml(tok)}</span>`;
    } else {
      out += escapeHtml(tok);
    }
    lastIdx = idx + tok.length;
  }
  if (lastIdx < src.length) {
    out += escapeHtml(src.slice(lastIdx));
  }
  return out;
}

export function renderCodeEditorHTML({ filename = "untitled.py", code = "", language = "python" } = {}) {
  const lines = String(code).split(/\r?\n/);
  const gutter = lines.map((_, i) => `<span class="line-no">${i + 1}</span>`).join("\n");
  const highlighted = highlightCode(code, language);
  return `
    <div class="code-editor" data-lang="${escapeHtml(language)}" data-file="${escapeHtml(filename)}">
      <div class="editor-header">${escapeHtml(filename)}</div>
      <div class="editor-body">
        <div class="editor-gutter">${gutter}</div>
        <pre class="editor-highlight"><code>${highlighted}</code></pre>
      </div>
    </div>
  `.trim();
}
