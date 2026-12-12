/*
 * APEX-133: live unified diff viewer.
 *
 * Parses unified diffs (---/+++ file headers, @@ hunks, context/add/del
 * lines, "\ No newline at end of file" markers), renders them to
 * XSS-safe HTML with old/new line numbers, and can *produce* unified
 * diffs from two text revisions via an LCS dynamic program (with a
 * whole-file replacement fallback for very large inputs so the viewer
 * never hangs the UI thread).
 *
 * UMD: works as a classic browser script (window.ApexDiffViewer) and
 * under Node (module.exports) for tests.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  root.ApexDiffViewer = api;
})(typeof self !== 'undefined' ? self : globalThis, function () {
  'use strict';

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // ---------------------------------------------------------------------
  // Parsing
  // ---------------------------------------------------------------------
  const HUNK_RE = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$/;

  function parseUnifiedDiff(text) {
    const files = [];
    let current = null;
    let hunk = null;
    let oldNo = 0;
    let newNo = 0;

    function ensureFile() {
      if (!current) {
        current = { oldPath: null, newPath: null, hunks: [], additions: 0, deletions: 0 };
        files.push(current);
      }
      return current;
    }

    const rawLines = String(text).split('\n');
    // A trailing newline yields a final '' split artifact - not a line.
    if (rawLines.length && rawLines[rawLines.length - 1] === '') rawLines.pop();
    for (const rawLine of rawLines) {
      const line = rawLine;
      if (line.startsWith('--- ')) {
        current = { oldPath: line.slice(4).trim(), newPath: null, hunks: [], additions: 0, deletions: 0 };
        files.push(current);
        hunk = null;
        continue;
      }
      if (line.startsWith('+++ ')) {
        ensureFile().newPath = line.slice(4).trim();
        continue;
      }
      const hm = HUNK_RE.exec(line);
      if (hm) {
        const file = ensureFile();
        hunk = {
          header: line,
          oldStart: parseInt(hm[1], 10),
          oldLines: hm[2] === undefined ? 1 : parseInt(hm[2], 10),
          newStart: parseInt(hm[3], 10),
          newLines: hm[4] === undefined ? 1 : parseInt(hm[4], 10),
          trailing: (hm[5] || '').trim(),
          lines: [],
        };
        oldNo = hunk.oldStart;
        newNo = hunk.newStart;
        file.hunks.push(hunk);
        continue;
      }
      if (!hunk) continue;
      if (line.startsWith('\\')) {
        hunk.lines.push({ type: 'meta', content: line, oldNo: null, newNo: null });
        continue;
      }
      const marker = line.charAt(0);
      if (marker === '+') {
        hunk.lines.push({ type: 'add', content: line.slice(1), oldNo: null, newNo: newNo++ });
        current.additions += 1;
      } else if (marker === '-') {
        hunk.lines.push({ type: 'del', content: line.slice(1), oldNo: oldNo++, newNo: null });
        current.deletions += 1;
      } else if (marker === ' ' || line === '') {
        hunk.lines.push({ type: 'context', content: line.slice(1), oldNo: oldNo++, newNo: newNo++ });
      }
      // Anything else inside a hunk is ignored (robust to noise).
    }
    return files;
  }

  function diffStats(parsed) {
    let additions = 0;
    let deletions = 0;
    let filesChanged = 0;
    for (const f of parsed) {
      if (f.hunks.length) filesChanged += 1;
      additions += f.additions;
      deletions += f.deletions;
    }
    return { filesChanged, additions, deletions, net: additions - deletions };
  }

  // ---------------------------------------------------------------------
  // Inline (word-level) change highlighting for paired del/add lines
  // ---------------------------------------------------------------------
  function inlineChangeHtml(oldLine, newLine) {
    const a = String(oldLine);
    const b = String(newLine);
    let prefix = 0;
    while (prefix < Math.min(a.length, b.length) && a[prefix] === b[prefix]) prefix += 1;
    let suffix = 0;
    while (
      suffix < Math.min(a.length, b.length) - prefix &&
      a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
    ) suffix += 1;
    const oldMid = a.slice(prefix, a.length - suffix);
    const newMid = b.slice(prefix, b.length - suffix);
    return {
      oldHtml: escapeHtml(a.slice(0, prefix)) +
        (oldMid ? '<mark class="diff-inline-del">' + escapeHtml(oldMid) + '</mark>' : '') +
        escapeHtml(a.slice(a.length - suffix)),
      newHtml: escapeHtml(b.slice(0, prefix)) +
        (newMid ? '<mark class="diff-inline-add">' + escapeHtml(newMid) + '</mark>' : '') +
        escapeHtml(b.slice(b.length - suffix)),
    };
  }

  // ---------------------------------------------------------------------
  // Rendering
  // ---------------------------------------------------------------------
  function renderFileHtml(file) {
    const title = (file.oldPath || '(unknown)') + ' → ' + (file.newPath || '(unknown)');
    let html = '<section class="diff-file" data-old-path="' + escapeHtml(file.oldPath || '') +
      '" data-new-path="' + escapeHtml(file.newPath || '') + '">';
    html += '<header class="diff-file-header">' + escapeHtml(title) +
      ' <span class="diff-stats">+' + file.additions + ' −' + file.deletions + '</span></header>';
    for (const hunk of file.hunks) {
      html += '<div class="diff-hunk" data-old-start="' + hunk.oldStart +
        '" data-new-start="' + hunk.newStart + '">';
      html += '<div class="diff-hunk-header">' + escapeHtml(hunk.header) + '</div>';
      html += '<table class="diff-table"><tbody>';
      // Pair consecutive del/add runs for inline highlighting.
      let i = 0;
      while (i < hunk.lines.length) {
        const line = hunk.lines[i];
        if (line.type === 'del' && i + 1 < hunk.lines.length && hunk.lines[i + 1].type === 'add') {
          const paired = inlineChangeHtml(line.content, hunk.lines[i + 1].content);
          html += rowHtml('del', line.oldNo, null, paired.oldHtml);
          html += rowHtml('add', null, hunk.lines[i + 1].newNo, paired.newHtml);
          i += 2;
          continue;
        }
        if (line.type === 'meta') {
          html += '<tr class="diff-meta"><td colspan="3">' + escapeHtml(line.content) + '</td></tr>';
        } else {
          const sign = line.type === 'add' ? '+' : line.type === 'del' ? '-' : ' ';
          html += rowHtml(line.type, line.oldNo, line.newNo, sign + escapeHtml(line.content));
        }
        i += 1;
      }
      html += '</tbody></table></div>';
    }
    html += '</section>';
    return html;
  }

  function rowHtml(kind, oldNo, newNo, contentHtml) {
    return '<tr class="diff-' + kind + '">' +
      '<td class="diff-lineno">' + (oldNo === null || oldNo === undefined ? '' : oldNo) + '</td>' +
      '<td class="diff-lineno">' + (newNo === null || newNo === undefined ? '' : newNo) + '</td>' +
      '<td class="diff-content"><code>' + contentHtml + '</code></td></tr>';
  }

  function renderDiffHtml(diffText) {
    const parsed = parseUnifiedDiff(diffText);
    const stats = diffStats(parsed);
    let html = '<div class="diff-viewer" data-files="' + stats.filesChanged +
      '" data-additions="' + stats.additions + '" data-deletions="' + stats.deletions + '">';
    for (const f of parsed) html += renderFileHtml(f);
    html += '</div>';
    return html;
  }

  // ---------------------------------------------------------------------
  // Diff generation (LCS dynamic program, capped input size)
  // ---------------------------------------------------------------------
  function computeOps(oldLines, newLines) {
    const n = oldLines.length;
    const m = newLines.length;
    if (n * m > 4000000) {
      // Whole-file replacement fallback: still a valid unified diff.
      const ops = [];
      for (const l of oldLines) ops.push({ type: 'del', content: l });
      for (const l of newLines) ops.push({ type: 'add', content: l });
      return ops;
    }
    const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i -= 1) {
      for (let j = m - 1; j >= 0; j -= 1) {
        dp[i][j] = oldLines[i] === newLines[j]
          ? dp[i + 1][j + 1] + 1
          : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const ops = [];
    let i = 0; let j = 0;
    while (i < n && j < m) {
      if (oldLines[i] === newLines[j]) { ops.push({ type: 'context', content: oldLines[i] }); i += 1; j += 1; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { ops.push({ type: 'del', content: oldLines[i] }); i += 1; }
      else { ops.push({ type: 'add', content: newLines[j] }); j += 1; }
    }
    while (i < n) { ops.push({ type: 'del', content: oldLines[i] }); i += 1; }
    while (j < m) { ops.push({ type: 'add', content: newLines[j] }); j += 1; }
    return ops;
  }

  function makeUnifiedDiff(oldText, newText, oldName, newName, context = 3) {
    const oldLines = String(oldText).split('\n');
    const newLines = String(newText).split('\n');
    // Drop the phantom final empty line produced by a trailing '\n'.
    if (oldLines.length && oldLines[oldLines.length - 1] === '') oldLines.pop();
    if (newLines.length && newLines[newLines.length - 1] === '') newLines.pop();
    const ops = computeOps(oldLines, newLines);

    // Group ops into hunks with `context` lines of surrounding context.
    const changeIdx = ops.map((op, i) => (op.type === 'context' ? -1 : i)).filter((i) => i >= 0);
    if (!changeIdx.length) return '';
    const groups = [];
    let start = Math.max(0, changeIdx[0] - context);
    let prev = changeIdx[0];
    for (let c = 1; c < changeIdx.length; c += 1) {
      const idx = changeIdx[c];
      if (idx - prev - 1 > context * 2) {
        groups.push([start, prev + context + 1]);
        start = Math.max(0, idx - context);
      }
      prev = idx;
    }
    groups.push([start, Math.min(ops.length, prev + context + 1)]);

    const out = [`--- ${oldName || 'a'}`, `+++ ${newName || 'b'}`];
    let oldPos = 0; let newPos = 0; let opIdx = 0;
    // Precompute old/new position before each op index.
    const oldBefore = [0]; const newBefore = [0];
    for (const op of ops) {
      oldBefore.push(oldBefore[oldBefore.length - 1] + (op.type === 'add' ? 0 : 1));
      newBefore.push(newBefore[newBefore.length - 1] + (op.type === 'del' ? 0 : 1));
    }
    for (const [gs, ge] of groups) {
      const chunk = ops.slice(gs, ge);
      const oldCount = chunk.filter((o) => o.type !== 'add').length;
      const newCount = chunk.filter((o) => o.type !== 'del').length;
      const oldStart = oldBefore[gs] + 1;
      const newStart = newBefore[gs] + 1;
      out.push(`@@ -${oldStart},${oldCount} +${newStart},${newCount} @@`);
      for (const op of chunk) {
        out.push((op.type === 'add' ? '+' : op.type === 'del' ? '-' : ' ') + op.content);
      }
      opIdx = ge; // eslint-disable-line no-unused-vars
      oldPos = oldBefore[ge]; newPos = newBefore[ge];
    }
    void oldPos; void newPos;
    return out.join('\n') + '\n';
  }

  // ---------------------------------------------------------------------
  // Live viewer component (browser; no-op-safe under Node without DOM)
  // ---------------------------------------------------------------------
  function DiffViewer(container) {
    this.container = container || null;
    this.currentText = '';
  }
  DiffViewer.prototype.setDiff = function (diffText) {
    this.currentText = String(diffText);
    if (this.container && typeof this.container === 'object') {
      this.container.innerHTML = renderDiffHtml(this.currentText);
    }
    return this;
  };
  DiffViewer.prototype.setTexts = function (oldText, newText, oldName, newName) {
    return this.setDiff(makeUnifiedDiff(oldText, newText, oldName, newName));
  };
  DiffViewer.prototype.stats = function () {
    return diffStats(parseUnifiedDiff(this.currentText));
  };

  return {
    escapeHtml,
    parseUnifiedDiff,
    diffStats,
    inlineChangeHtml,
    renderDiffHtml,
    renderFileHtml,
    makeUnifiedDiff,
    computeOps,
    DiffViewer,
  };
});
