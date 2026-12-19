(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperDesignerCodegen = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // ------------------------------------------------------------------------
  // Canvas model
  // ------------------------------------------------------------------------
  // Node: { type, props, children }
  //   types: col, row, grid, card, split, text, markdown, button, input,
  //          textarea
  //   props by type:
  //     col/row : gap (number), align (string), justify (string), wrap (bool, row)
  //     grid    : columns (int), gap (number|string)
  //     card    : title (string), subtitle (string), elevation (0..3)
  //     split   : ratio ([number, number]), orientation ("horizontal"|"vertical")
  //     text/markdown: text (string);  button: label, onClick (handler name)
  //     input   : name, placeholder, value
  //     textarea: name, value, rows
  const NODE_TYPES = new Set([
    "col", "row", "grid", "card", "split",
    "text", "markdown", "button", "input", "textarea",
  ]);
  const CONTAINERS = new Set(["col", "row", "grid", "card", "split"]);

  function createNode(type, props = {}, children = []) {
    if (!NODE_TYPES.has(type)) {
      throw new Error(`Unknown canvas node type: ${type}`);
    }
    return { type, props: { ...props }, children: [...children] };
  }

  function validateModel(node) {
    if (!node || typeof node !== "object" || !NODE_TYPES.has(node.type)) {
      throw new Error(`Invalid canvas node: ${JSON.stringify(node && node.type)}`);
    }
    if (node.type === "split" && (!Array.isArray(node.children) || node.children.length !== 2)) {
      throw new Error("split node requires exactly 2 children");
    }
    for (const child of node.children || []) validateModel(child);
    return true;
  }

  // ------------------------------------------------------------------------
  // Model -> .wh code
  // ------------------------------------------------------------------------
  function strLit(value) {
    return JSON.stringify(String(value));
  }

  function numLit(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(`Expected a finite number, got ${value}`);
    }
    return String(value);
  }

  function kwargLines(pairs, indent) {
    const pad = " ".repeat(indent);
    return pairs.map(([k, v]) => `${pad}${k}=${v}`);
  }

  function genExpr(node, indent) {
    validateModel(node);
    const pad = " ".repeat(indent);
    const childPad = indent + 4;
    const kids = node.children || [];
    switch (node.type) {
      case "text":
        return `ui.text(${strLit(node.props.text ?? "")})`;
      case "markdown":
        return `ui.markdown(${strLit(node.props.text ?? "")})`;
      case "button": {
        const parts = [strLit(node.props.label ?? "")];
        if (node.props.onClick) parts.push(`on_click=${strLit(node.props.onClick)}`);
        return `ui.button(${parts.join(", ")})`;
      }
      case "input": {
        const parts = [strLit(node.props.name ?? "")];
        if (node.props.placeholder) parts.push(`placeholder=${strLit(node.props.placeholder)}`);
        if (node.props.value) parts.push(`value=${strLit(node.props.value)}`);
        if (node.props.onChange) parts.push(`on_change=${strLit(node.props.onChange)}`);
        return `ui.text_input(${parts.join(", ")})`;
      }
      case "textarea": {
        const parts = [strLit(node.props.name ?? "")];
        if (node.props.value) parts.push(`value=${strLit(node.props.value)}`);
        if (node.props.rows) parts.push(`rows=${numLit(node.props.rows)}`);
        if (node.props.onChange) parts.push(`on_change=${strLit(node.props.onChange)}`);
        return `ui.textarea(${parts.join(", ")})`;
      }
      case "split": {
        const ratio = node.props.ratio || [1, 1];
        const extra = [`ratio=[${ratio.map(numLit).join(", ")}]`];
        if (node.props.orientation === "vertical") {
          extra.push(`orientation="vertical"`);
        }
        return containerCall("ui.split", kids, extra, indent);
      }
      case "card": {
        const extra = [];
        if (node.props.title) extra.push(`title=${strLit(node.props.title)}`);
        if (node.props.subtitle) extra.push(`subtitle=${strLit(node.props.subtitle)}`);
        if (node.props.elevation !== undefined) extra.push(`elevation=${numLit(node.props.elevation)}`);
        return containerCall("ui.card", kids, extra, indent);
      }
      case "grid": {
        const extra = [];
        if (node.props.columns !== undefined) extra.push(`columns=${numLit(node.props.columns)}`);
        if (node.props.gap !== undefined) extra.push(`gap=${numLit(node.props.gap)}`);
        return containerCall("ui.grid", kids, extra, indent);
      }
      case "col":
      case "row": {
        const extra = [];
        if (node.props.gap !== undefined) extra.push(`gap=${numLit(node.props.gap)}`);
        if (node.props.align) extra.push(`align=${strLit(node.props.align)}`);
        if (node.props.justify) extra.push(`justify=${strLit(node.props.justify)}`);
        if (node.type === "row" && node.props.wrap) extra.push(`wrap=true`);
        return containerCall(`ui.${node.type}`, kids, extra, indent);
      }
      default:
        throw new Error(`Cannot generate code for node type: ${node.type}`);
    }
  }

  function containerCall(callee, kids, extraArgs, indent) {
    const pad = " ".repeat(indent);
    const childPad = indent + 4;
    if (kids.length === 0) {
      const tail = extraArgs.length ? `, ${extraArgs.join(", ")}` : "";
      return `${callee}([]${tail})`;
    }
    const lines = [`${callee}([`];
    for (const kid of kids) {
      lines.push(`${" ".repeat(childPad)}${genExpr(kid, childPad)},`);
    }
    const closing = `${pad}]${extraArgs.length ? `, ${extraArgs.join(", ")}` : ""})`;
    lines.push(closing);
    return lines.join("\n");
  }

  function generate(node, options = {}) {
    const title = options.title ?? "My App";
    const expr = genExpr(node, 8);
    return [
      "import std.ui",
      "",
      "fn main() -> i64 {",
      `    ui.window(${strLit(title)}, fn() {`,
      `        return ${expr}`,
      "    })",
      "    return 0",
      "}",
      "",
    ].join("\n");
  }

  // ------------------------------------------------------------------------
  // .wh code -> canvas model (subset parser for the generated dialect)
  // ------------------------------------------------------------------------
  class CodegenSyntaxError extends SyntaxError {
    constructor(message, line, col) {
      super(`${message} (line ${line}, col ${col})`);
      this.line = line;
      this.col = col;
    }
  }

  function tokenize(source) {
    const tokens = [];
    let i = 0, line = 1, lineStart = 0;
    const isIdentStart = (c) => /[A-Za-z_]/.test(c);
    const isIdentPart = (c) => /[A-Za-z0-9_]/.test(c);
    while (i < source.length) {
      const ch = source[i];
      const col = i - lineStart + 1;
      if (ch === "\n") { line += 1; i += 1; lineStart = i; continue; }
      if (ch === " " || ch === "\t" || ch === "\r") { i += 1; continue; }
      if (ch === "/" && source[i + 1] === "/") {
        while (i < source.length && source[i] !== "\n") i += 1;
        continue;
      }
      if (ch === '"') {
        let j = i + 1, text = "";
        let closed = false;
        while (j < source.length) {
          const c = source[j];
          if (c === "\\" && j + 1 < source.length) {
            const esc = source[j + 1];
            const map = { n: "\n", t: "\t", r: "\r", "\\": "\\", '"': '"', "0": "\0" };
            text += map[esc] !== undefined ? map[esc] : esc;
            j += 2;
            continue;
          }
          if (c === '"') { closed = true; j += 1; break; }
          if (c === "\n") break;
          text += c; j += 1;
        }
        if (!closed) throw new CodegenSyntaxError("unterminated string literal", line, col);
        tokens.push({ kind: "string", value: text, line, col });
        i = j;
        continue;
      }
      if (/[0-9]/.test(ch)) {
        let j = i;
        while (j < source.length && /[0-9.]/.test(source[j])) j += 1;
        tokens.push({ kind: "number", value: Number(source.slice(i, j)), line, col });
        i = j;
        continue;
      }
      if (isIdentStart(ch)) {
        let j = i;
        while (j < source.length && isIdentPart(source[j])) j += 1;
        tokens.push({ kind: "ident", value: source.slice(i, j), line, col });
        i = j;
        continue;
      }
      if ("()[]{},=.:{}->".includes(ch)) {
        tokens.push({ kind: ch, value: ch, line, col });
        i += 1;
        continue;
      }
      if (ch === "-" && /[0-9]/.test(source[i + 1] || "")) {
        let j = i + 1;
        while (j < source.length && /[0-9.]/.test(source[j])) j += 1;
        tokens.push({ kind: "number", value: -Number(source.slice(i + 1, j)), line, col });
        i = j;
        continue;
      }
      throw new CodegenSyntaxError(`unexpected character ${JSON.stringify(ch)}`, line, col);
    }
    tokens.push({ kind: "eof", value: "", line, col: source.length - lineStart + 1 });
    return tokens;
  }

  const CALL_TO_TYPE = {
    col: "col", row: "row", grid: "grid", card: "card", split: "split",
    text: "text", markdown: "markdown", button: "button",
    text_input: "input", textarea: "textarea",
  };

  class Parser {
    constructor(tokens) { this.tokens = tokens; this.pos = 0; }
    peek(ahead = 0) { return this.tokens[Math.min(this.pos + ahead, this.tokens.length - 1)]; }
    next() { return this.tokens[this.pos++]; }
    expect(kind) {
      const t = this.next();
      if (t.kind !== kind) {
        throw new CodegenSyntaxError(`expected ${JSON.stringify(kind)}, found ${JSON.stringify(t.value)}`, t.line, t.col);
      }
      return t;
    }
    atIdent(v) { const t = this.peek(); return t.kind === "ident" && t.value === v; }

    parseProgram() {
      // find ui.window( ... ) anywhere; everything before is boilerplate
      while (!(this.atIdent("ui") && this.peek(1).kind === "." &&
               this.peek(2).kind === "ident" && this.peek(2).value === "window")) {
        if (this.peek().kind === "eof") {
          throw new CodegenSyntaxError("no ui.window(...) call found", this.peek().line, this.peek().col);
        }
        this.next();
      }
      this.next(); this.next(); this.next(); // ui . window
      this.expect("(");
      const titleTok = this.next();
      if (titleTok.kind !== "string") {
        throw new CodegenSyntaxError("ui.window title must be a string literal", titleTok.line, titleTok.col);
      }
      this.expect(",");
      if (!this.atIdent("fn")) {
        throw new CodegenSyntaxError("ui.window expects a fn() body", this.peek().line, this.peek().col);
      }
      this.next(); this.expect("("); this.expect(")"); this.expect("{");
      if (this.atIdent("return")) this.next();
      const model = this.parseExpr();
      this.expect("}");
      this.expect(")");
      return { title: titleTok.value, model };
    }

    parseExpr() {
      const t = this.peek();
      if (t.kind === "string") { this.next(); return { __lit: t.value }; }
      if (t.kind === "number") { this.next(); return { __lit: t.value }; }
      if (t.kind === "ident" && (t.value === "true" || t.value === "false")) {
        this.next(); return { __lit: t.value === "true" };
      }
      if (t.kind === "[") {
        this.next();
        const items = [];
        while (this.peek().kind !== "]") {
          items.push(this.parseExpr());
          if (this.peek().kind === ",") this.next(); else break;
        }
        this.expect("]");
        return { __list: items };
      }
      if (t.kind === "ident") {
        // dotted callee path, e.g. ui.col
        const parts = [this.next().value];
        while (this.peek().kind === ".") {
          this.next();
          parts.push(this.expect("ident").value);
        }
        if (this.peek().kind !== "(") {
          throw new CodegenSyntaxError(`bare name ${parts.join(".")} is not a component call`, t.line, t.col);
        }
        this.next(); // (
        const args = [], kwargs = {};
        while (this.peek().kind !== ")") {
          if (this.peek().kind === "ident" && this.peek(1).kind === "=") {
            const key = this.next().value;
            this.next(); // =
            kwargs[key] = this.parseExpr();
          } else {
            args.push(this.parseExpr());
          }
          if (this.peek().kind === ",") { this.next(); continue; }
          break;
        }
        this.expect(")");
        return { __call: parts.join("."), args, kwargs };
      }
      throw new CodegenSyntaxError(`unexpected token ${JSON.stringify(t.value)}`, t.line, t.col);
    }
  }

  function litOf(valueNode) {
    if (valueNode && typeof valueNode === "object" && "__lit" in valueNode) return valueNode.__lit;
    if (valueNode && typeof valueNode === "object" && "__list" in valueNode) {
      return valueNode.__list.map(litOf);
    }
    throw new CodegenSyntaxError("expected a literal value", 1, 1);
  }

  function callToModel(call) {
    const last = call.__call.split(".").pop();
    const type = CALL_TO_TYPE[last];
    if (!type) {
      throw new CodegenSyntaxError(`unsupported ui call: ${call.__call}`, 1, 1);
    }
    const kw = {};
    for (const [k, v] of Object.entries(call.kwargs)) kw[k] = litOf(v);
    switch (type) {
      case "text":
      case "markdown":
        return createNode(type, { text: String(litOf(call.args[0] ?? "")) });
      case "button": {
        const props = { label: String(litOf(call.args[0] ?? "")) };
        if (kw.on_click) props.onClick = kw.on_click;
        if (kw.on_submit) props.onClick = kw.on_submit;
        return createNode("button", props);
      }
      case "input": {
        const props = { name: String(litOf(call.args[0] ?? "")) };
        if (kw.placeholder) props.placeholder = kw.placeholder;
        if (kw.value) props.value = kw.value;
        if (kw.on_change) props.onChange = kw.on_change;
        if (kw.on_input) props.onChange = kw.on_input;
        return createNode("input", props);
      }
      case "textarea": {
        const props = { name: String(litOf(call.args[0] ?? "")) };
        if (kw.value) props.value = kw.value;
        if (kw.rows) props.rows = kw.rows;
        if (kw.on_change) props.onChange = kw.on_change;
        if (kw.on_input) props.onChange = kw.on_input;
        return createNode("textarea", props);
      }
      case "split": {
        const children = (call.args[0].__list || []).map(callToModel);
        const props = {};
        if (kw.ratio) props.ratio = kw.ratio;
        if (kw.orientation) props.orientation = kw.orientation;
        return createNode("split", props, children);
      }
      default: {
        const listArg = call.args[0];
        const children = (listArg && listArg.__list) ? listArg.__list.map(callToModel) : [];
        const props = { ...kw };
        return createNode(type, props, children);
      }
    }
  }

  function parseWhisper(source) {
    const parser = new Parser(tokenize(String(source)));
    const { title, model } = parser.parseProgram();
    return { title, model: callToModel(model) };
  }

  // ------------------------------------------------------------------------
  // bidirectional sync
  // ------------------------------------------------------------------------
  class DesignerSync {
    constructor(model, options = {}) {
      validateModel(model);
      this.model = model;
      this.title = options.title ?? "My App";
      this.code = generate(model, { title: this.title });
      this._subscribers = new Set();
    }

    onChange(fn) {
      this._subscribers.add(fn);
      return () => this._subscribers.delete(fn);
    }

    _emit(source) {
      for (const fn of [...this._subscribers]) fn({ source, model: this.model, code: this.code });
    }

    /** Canvas edit: model -> code. Returns the generated code. */
    setModel(model) {
      validateModel(model);
      this.model = model;
      this.code = generate(model, { title: this.title });
      this._emit("model");
      return this.code;
    }

    /** Code edit: .wh text -> model. Throws CodegenSyntaxError on bad code
     *  (model/code left untouched). Returns the parsed model. */
    setCode(source) {
      const parsed = parseWhisper(source);   // throws before any mutation
      this.model = parsed.model;
      this.title = parsed.title;
      this.code = generate(this.model, { title: this.title });
      this._emit("code");
      return this.model;
    }

    getCode() { return this.code; }
    getModel() { return this.model; }
  }

  function deepEqual(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  return {
    createNode, validateModel, generate, parseWhisper, tokenize,
    DesignerSync, CodegenSyntaxError, NODE_TYPES, deepEqual,
  };
});
