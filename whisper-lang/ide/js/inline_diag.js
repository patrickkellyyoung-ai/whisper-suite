/* Presentation of external compiler/LSP diagnostics; no private compiler. */
function integer(value, name) {
  if (!Number.isInteger(value) || value < 0) throw new RangeError(`${name} must be a nonnegative integer`);
}

export function rangeToOffsets(text, range) {
  if (typeof text !== "string" || !range?.start || !range?.end) throw new TypeError("text and diagnostic range required");
  const lines = [];
  const breaks = /\r\n|\r|\n/g;
  let start = 0;
  for (const match of text.matchAll(breaks)) {
    lines.push({start, length: match.index - start});
    start = match.index + match[0].length;
  }
  lines.push({start, length: text.length - start});
  function offset(position) {
    integer(position.line, "line");
    integer(position.character, "character");
    const line = lines[position.line];
    if (!line || position.character > line.length) throw new RangeError("diagnostic position is outside source");
    return line.start + position.character;
  }
  const first = offset(range.start), last = offset(range.end);
  if (last < first) throw new RangeError("diagnostic range is reversed");
  return {start: first, end: last};
}

export function diagnosticsFromCheck(errors) {
  if (!Array.isArray(errors) || errors.some(error => typeof error !== "string")) throw new TypeError("compiler errors must be strings");
  return errors.map(error => {
    const match = /^line ([0-9]+):\s*(.*)$/s.exec(error);
    const line = match ? Math.max(0, Number(match[1]) - 1) : 0;
    return {range: {start: {line, character: 0}, end: {line, character: 1}},
      severity: 1, source: "whisper", message: match ? match[2] || error : error};
  });
}

export class InlineDiagnostics {
  constructor(textarea, {uri, version = 0} = {}) {
    if (!textarea || textarea.tagName !== "TEXTAREA") throw new TypeError("a textarea is required");
    this.textarea = textarea;
    this.document = textarea.ownerDocument;
    this.view = this.document.defaultView;
    this.wrapper = this.document.createElement("div");
    this.wrapper.className = "wh-inline-editor";
    this.wrapper.style.cssText = "position:relative;min-height:0;min-width:0;width:100%;height:100%;";
    textarea.replaceWith(this.wrapper);
    this.wrapper.append(textarea);
    this.overlay = this.document.createElement("div");
    this.overlay.className = "wh-inline-overlay";
    this.overlay.setAttribute("aria-hidden", "true");
    this.overlay.style.cssText = "position:absolute;inset:0;overflow:hidden;pointer-events:none;z-index:1;";
    this.mirror = this.document.createElement("div");
    this.mirror.className = "wh-inline-mirror";
    this.mirror.style.color = "transparent";
    this.overlay.append(this.mirror);
    this.wrapper.append(this.overlay);
    this.onInput = () => {
      this.version += 1;
      this.clear();
      this.status("edited");
    };
    this.onScroll = () => this.syncLayout();
    textarea.addEventListener("input", this.onInput);
    textarea.addEventListener("scroll", this.onScroll);
    this.resize = new this.view.ResizeObserver(() => this.syncLayout());
    this.resize.observe(textarea);
    this.setDocument(uri, textarea.value, version);
  }

  status(reason) {
    this.textarea.dispatchEvent(new this.view.CustomEvent("whisper:diagnostics-status",
      {bubbles: true, detail: {reason, uri: this.uri, version: this.version}}));
  }

  setDocument(uri, text = this.textarea.value, version = 0) {
    if (typeof uri !== "string" || !uri || typeof text !== "string") throw new TypeError("document URI and text required");
    integer(version, "version");
    this.uri = uri;
    this.version = version;
    this.textarea.value = text;
    this.clear();
  }

  clear() {
    this.mirror.replaceChildren(this.document.createTextNode(this.textarea.value));
    this.syncLayout();
  }

  syncLayout() {
    const style = this.view.getComputedStyle(this.textarea);
    for (const property of ["fontFamily", "fontSize", "fontWeight", "fontStyle", "letterSpacing",
      "lineHeight", "tabSize", "paddingTop", "paddingRight", "paddingBottom", "paddingLeft",
      "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "boxSizing"]) {
      this.mirror.style[property] = style[property];
    }
    this.mirror.style.borderStyle = "solid";
    this.mirror.style.borderColor = "transparent";
    this.mirror.style.whiteSpace = this.textarea.wrap === "off" ? "pre" : "pre-wrap";
    this.mirror.style.overflowWrap = this.textarea.wrap === "off" ? "normal" : "break-word";
    this.mirror.style.width = `${this.textarea.clientWidth + parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth)}px`;
    this.mirror.style.minHeight = `${this.textarea.clientHeight}px`;
    this.mirror.style.transform = `translate(${-this.textarea.scrollLeft}px, ${-this.textarea.scrollTop}px)`;
  }

  applyDiagnostics({uri, version, diagnostics}) {
    integer(version, "version");
    if (!Array.isArray(diagnostics)) throw new TypeError("diagnostics must be an array");
    if (uri !== this.uri || version !== this.version) {
      const reason = uri !== this.uri ? "different-document" : "stale-version";
      this.status(reason);
      return {applied: false, reason};
    }
    const text = this.textarea.value;
    const ranges = diagnostics.map(diagnostic => {
      if (!diagnostic || typeof diagnostic.message !== "string") throw new TypeError("diagnostic message required");
      const severity = diagnostic.severity ?? 1;
      if (![1, 2, 3, 4].includes(severity)) throw new RangeError("invalid diagnostic severity");
      return {...rangeToOffsets(text, diagnostic.range), diagnostic, severity};
    });
    const boundaries = [...new Set([0, text.length, ...ranges.flatMap(range => [range.start, range.end])])].sort((a, b) => a - b);
    const fragment = this.document.createDocumentFragment();
    const mark = (start, end, active) => {
      const element = this.document.createElement("span");
      element.className = "wh-inline-diagnostic";
      element.dataset.start = String(start);
      element.dataset.end = String(end);
      element.title = active.map(range => range.diagnostic.message).join("\n");
      const severity = Math.min(...active.map(range => range.severity));
      element.style.textDecorationLine = "underline";
      element.style.textDecorationStyle = "wavy";
      element.style.textDecorationColor = severity === 1 ? "var(--err, #ef4444)" : "var(--warn, #eab308)";
      element.style.textDecorationThickness = "1px";
      element.style.textUnderlineOffset = "2px";
      element.style.color = "transparent";
      element.textContent = text.slice(start, end);
      if (start === end) {
        element.style.display = "inline-block";
        element.style.width = "0";
        element.style.position = "relative";
        const caret = this.document.createElement("span");
        caret.style.cssText = "position:absolute;bottom:0;width:.7ch;border-bottom:2px solid var(--err, #ef4444);";
        element.append(caret);
      }
      return element;
    };
    boundaries.forEach((start, index) => {
      const empty = ranges.filter(range => range.start === start && range.end === start);
      if (empty.length) fragment.append(mark(start, start, empty));
      const end = boundaries[index + 1];
      if (end === undefined || end === start) return;
      const active = ranges.filter(range => range.start <= start && range.end >= end && range.start !== range.end);
      fragment.append(active.length ? mark(start, end, active) : this.document.createTextNode(text.slice(start, end)));
    });
    this.mirror.replaceChildren(fragment);
    this.syncLayout();
    this.status("applied");
    return {applied: true, count: ranges.length};
  }

  dispose() {
    this.resize.disconnect();
    this.textarea.removeEventListener("input", this.onInput);
    this.textarea.removeEventListener("scroll", this.onScroll);
    this.wrapper.replaceWith(this.textarea);
  }
}
