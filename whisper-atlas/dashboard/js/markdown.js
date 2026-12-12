/**
 * ATLAS-259: Markdown + syntax-highlighted code rendering in chat.
 * Renders headings, tables, and copyable code blocks cleanly, and handles
 * streaming partial (unclosed) code fences without flicker.
 */

export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function renderMarkdown(markdownText) {
  const lines = String(markdownText || "").split(/\r?\n/);
  const out = [];
  let inCode = false;
  let codeLang = "";
  let codeLines = [];

  const flushCode = (closed) => {
    const langAttr = codeLang ? ` data-lang="${escapeHtml(codeLang)}"` : "";
    const copyBtn = `<button class="copy-code-btn" type="button">Copy</button>`;
    const stateCls = closed ? "code-block" : "code-block streaming";
    out.push(
      `<div class="${stateCls}"${langAttr}>${copyBtn}<pre><code>${escapeHtml(
        codeLines.join("\n")
      )}</code></pre></div>`
    );
    inCode = false;
    codeLang = "";
    codeLines = [];
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^```(.*)$/);
    if (fence) {
      if (!inCode) {
        inCode = true;
        codeLang = fence[1].trim();
        codeLines = [];
      } else {
        flushCode(true);
      }
      i += 1;
      continue;
    }

    if (inCode) {
      codeLines.push(line);
      i += 1;
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = heading[1].length;
      out.push(`<h${level}>${escapeHtml(heading[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
      const headers = line.split("|").map((s) => s.trim()).filter(Boolean);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|")) {
        rows.push(lines[i].split("|").map((s) => s.trim()).filter(Boolean));
        i += 1;
      }
      const ths = headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("");
      const trs = rows
        .map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`)
        .join("");
      out.push(`<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`);
      continue;
    }

    if (line.trim() === "") {
      i += 1;
      continue;
    }

    const inline = escapeHtml(line).replace(/`([^`]+)`/g, "<code>$1</code>");
    out.push(`<p>${inline}</p>`);
    i += 1;
  }

  if (inCode) {
    flushCode(false);
  }

  return out.join("\n");
}
