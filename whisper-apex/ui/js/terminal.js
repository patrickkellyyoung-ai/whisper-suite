/**
 * Whisper APEX Controlled Terminal Output Panel (APEX-134).
 *
 * Terminal output is untrusted input: a build tool can emit gigabytes, embed
 * ANSI escapes, carriage-return progress bars, or literal HTML. This module
 * turns that stream into a bounded, safe, renderable buffer.
 *
 * Everything here is DOM-free so it can run in the browser, in a worker, or
 * under Node for tests. `attachTerminal` is the only function that touches a
 * document.
 */

const CSI = /\u001b\[[0-9;?]*[ -/]*[@-~]/g;
const OSC = /\u001b\][^\u0007\u001b]*(?:\u0007|\u001b\\)/g;
const SIMPLE_ESC = /\u001b[@-Z\\-_]/g;
// Control characters we handle explicitly (\n, \r, \t, \b); anything else is
// dropped so a binary leak cannot corrupt the panel.
const CONTROL = /[\u0000-\u0007\u000b\u000c\u000e-\u001f\u007f]/g;

/** Remove ANSI escape sequences (SGR colour, cursor moves, OSC titles). */
export function stripAnsi(text) {
  return String(text ?? "")
    .replace(OSC, "")
    .replace(CSI, "")
    .replace(SIMPLE_ESC, "");
}

/** Escape text for safe insertion into HTML. */
export function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function positiveInt(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 1 ? Math.floor(n) : fallback;
}

/**
 * Bounded scrollback buffer.
 *
 * - `maxLines` keeps memory flat no matter how long a process runs; evicted
 *   lines are counted in `dropped` instead of silently vanishing.
 * - `maxChunkBytes` caps a single write so one runaway flush cannot pin the
 *   tab; the overflow is counted in `truncatedBytes`.
 * - Partial lines are held until their newline arrives, and `\r` overwrites
 *   the current line so progress bars render as one line, not thousands.
 */
export class TerminalBuffer {
  constructor({ maxLines = 2000, maxChunkBytes = 64 * 1024, tabWidth = 4 } = {}) {
    this.maxLines = positiveInt(maxLines, 2000);
    this.maxChunkBytes = positiveInt(maxChunkBytes, 64 * 1024);
    this.tabWidth = positiveInt(tabWidth, 4);
    this.lines = [];
    this.pending = "";
    this.pendingStream = "stdout";
    this.dropped = 0;
    this.truncatedBytes = 0;
    this.follow = true;
    this.bytesIn = 0;
  }

  /** Feed a chunk of terminal output. `stream` is "stdout" or "stderr". */
  write(chunk, stream = "stdout") {
    let text = stripAnsi(chunk);
    const size = new TextEncoder().encode(text).length;
    this.bytesIn += size;

    if (this.maxChunkBytes > 0 && size > this.maxChunkBytes) {
      // Cut on a character boundary; TextEncoder above measured the full chunk.
      const keep = Math.max(1, Math.floor((this.maxChunkBytes / size) * text.length));
      this.truncatedBytes += new TextEncoder().encode(text.slice(keep)).length;
      text = text.slice(0, keep);
    }

    text = text.replace(CONTROL, "").replace(/\t/g, " ".repeat(this.tabWidth));
    text = text.replace(/\r\n/g, "\n");

    if (text) {
      this.pendingStream = stream === "stderr" ? "stderr" : "stdout";
    }

    for (const char of text) {
      if (char === "\n") {
        this._commit(this.pending, this.pendingStream);
        this.pending = "";
      } else if (char === "\r") {
        this.pending = ""; // progress redraw replaces the current line
      } else if (char === "\b") {
        this.pending = this.pending.slice(0, -1);
      } else {
        this.pending += char;
      }
    }
    return this;
  }

  /** Flush a final partial line, e.g. when the process exits without newline. */
  flush(stream = this.pendingStream) {
    if (this.pending.length > 0) {
      this._commit(this.pending, stream);
      this.pending = "";
    }
    return this;
  }

  _commit(text, stream) {
    this.lines.push({ text, stream });
    if (this.lines.length > this.maxLines) {
      const overflow = this.lines.length - this.maxLines;
      this.lines.splice(0, overflow);
      this.dropped += overflow;
    }
  }

  clear() {
    this.lines = [];
    this.pending = "";
    this.dropped = 0;
    this.truncatedBytes = 0;
    this.bytesIn = 0;
    return this;
  }

  /** Plain text of the buffer, including the not-yet-terminated line. */
  toText() {
    const rows = this.lines.map((line) => line.text);
    if (this.pending.length > 0) rows.push(this.pending);
    return rows.join("\n");
  }

  setFollow(follow) {
    this.follow = Boolean(follow);
    return this;
  }

  /** True when the newest line can actually be seen (buffer is under its cap). */
  get atEnd() {
    return this.follow && this.pending.length === 0;
  }

  get lineCount() {
    return this.lines.length + (this.pending.length > 0 ? 1 : 0);
  }
}

/**
 * Render the buffer as HTML for a `<pre>` panel.
 *
 * Every line is escaped, so output such as `<img onerror=...>` stays text.
 * Scrollback overflow and per-chunk truncation are surfaced as a banner rather
 * than hidden, because silently dropping terminal output is how bugs get lost.
 */
export function renderTerminalHTML(buffer, { maxLines = null } = {}) {
  const rows = [...buffer.lines];
  if (buffer.pending.length > 0) {
    rows.push({ text: buffer.pending, stream: buffer.pendingStream });
  }
  const shown = maxLines ? rows.slice(-maxLines) : rows;

  const notices = [];
  if (buffer.dropped > 0) {
    notices.push(`${buffer.dropped} earlier line(s) dropped from scrollback`);
  }
  if (buffer.truncatedBytes > 0) {
    notices.push(`${buffer.truncatedBytes} byte(s) truncated by the output cap`);
  }

  const banner = notices.length
    ? `<div class="terminal-notice" role="status">${escapeHtml(notices.join(" · "))}</div>`
    : "";

  const body = shown
    .map(
      (line) =>
        `<span class="terminal-line stream-${line.stream}">${escapeHtml(line.text) || " "}</span>`
    )
    .join("\n");

  return [
    `<section class="terminal-panel" data-lines="${rows.length}" data-follow="${buffer.follow}" data-dropped="${buffer.dropped}">`,
    banner,
    `<pre class="terminal-output" aria-live="polite" aria-atomic="false">${body}</pre>`,
    `</section>`,
  ]
    .filter(Boolean)
    .join("\n");
}

/**
 * Minimal panel object: owns the buffer and (optionally) mirrors it into a DOM
 * node. Safe to construct without a document, which is what the tests do.
 */
export function createTerminal({ maxLines = 2000, maxChunkBytes = 64 * 1024, container = null } = {}) {
  const buffer = new TerminalBuffer({ maxLines, maxChunkBytes });

  const panel = {
    buffer,
    get html() {
      return renderTerminalHTML(buffer);
    },
    write(chunk, stream = "stdout") {
      buffer.write(chunk, stream);
      panel.render();
      return panel;
    },
    clear() {
      buffer.clear();
      panel.render();
      return panel;
    },
    setFollow(follow) {
      buffer.setFollow(follow);
      panel.render();
      return panel;
    },
    render() {
      if (container && typeof container === "object" && "innerHTML" in container) {
        container.innerHTML = panel.html;
        if (buffer.follow && typeof container.scrollTop === "number") {
          container.scrollTop = container.scrollHeight ?? 0;
        }
      }
      return panel;
    },
  };
  return panel;
}

/** Attach a terminal panel to a live element and return the panel. */
export function attachTerminal(element, options = {}) {
  const container = element;
  const panel = createTerminal({ ...options, container });
  panel.render();
  return panel;
}

/** Default export keeps `import terminal from "./terminal.js"` working too. */
export default {
  stripAnsi,
  escapeHtml,
  TerminalBuffer,
  renderTerminalHTML,
  createTerminal,
  attachTerminal,
};
