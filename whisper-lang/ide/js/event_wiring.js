(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperEventWiring = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const EVENT_PROP = { click: "onClick", submit: "onSubmit", change: "onChange", input: "onChange" };
  const EVENT_KWARG = { click: "on_click", submit: "on_submit", change: "on_change", input: "on_change" };

  function sanitizeIdent(name) {
    let out = String(name == null ? "" : name).replace(/[^A-Za-z0-9_]/g, "_");
    out = out.replace(/_+/g, "_").replace(/^_+|_+$/g, "");
    if (!out) out = "handler";
    if (/^[0-9]/.test(out)) out = "h_" + out;
    return out;
  }

  function clone(model) {
    return JSON.parse(JSON.stringify(model));
  }

  function nodeAtPath(model, path) {
    let cur = model;
    for (const idx of path) {
      if (!cur || !Array.isArray(cur.children) || cur.children[idx] === undefined) {
        return null;
      }
      cur = cur.children[idx];
    }
    return cur;
  }

  function pathOfNode(model, target) {
    if (model === target) return [];
    for (let i = 0; i < (model.children || []).length; i++) {
      const hit = pathOfNode(model.children[i], target);
      if (hit) return [i, ...hit];
    }
    return null;
  }

  function walk(model, path = [], fn) {
    fn(model, path);
    (model.children || []).forEach((c, i) => walk(c, [...path, i], fn));
  }

  function explicitHandler(node, event) {
    const prop = EVENT_PROP[event];
    if (prop && typeof node.props?.[prop] === "string" && node.props[prop]) {
      return sanitizeIdent(node.props[prop]);
    }
    if (Array.isArray(node.props?.events)) {
      const hit = node.props.events.find((e) => e && e.event === event && e.handler);
      if (hit) return sanitizeIdent(hit.handler);
    }
    if (node.props?.handlers && typeof node.props.handlers === "object") {
      const h = node.props.handlers[event];
      if (typeof h === "string" && h) return sanitizeIdent(h);
    }
    return null;
  }

  function conventionName(model, node, event) {
    const base = `${node.type}_${event}`;
    const taken = new Set();
    walk(model, [], (n) => {
      const h = explicitHandler(n, event);
      if (h) taken.add(h);
    });
    if (!taken.has(base)) return base;
    let i = 2;
    while (taken.has(`${base}_${i}`)) i += 1;
    return `${base}_${i}`;
  }

  function handlerNameFor(model, node, event = "click") {
    return explicitHandler(node, event) || conventionName(model, node, event);
  }

  function collectHandlers(model) {
    const out = [];
    walk(model, [], (node, path) => {
      for (const event of ["click", "submit", "change"]) {
        const prop = EVENT_PROP[event];
        let handler = null;
        if (typeof node.props?.[prop] === "string" && node.props[prop]) {
          handler = sanitizeIdent(node.props[prop]);
        } else if (Array.isArray(node.props?.events)) {
          const hit = node.props.events.find((e) => e && e.event === event && e.handler);
          if (hit) handler = sanitizeIdent(hit.handler);
        }
        if (handler) out.push({ path, nodeType: node.type, event, handler });
      }
    });
    return out;
  }

  function existingHandlerNames(code) {
    const names = new Set();
    const re = /(?:^|\n)\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
    let m;
    while ((m = re.exec(String(code || ""))) !== null) names.add(m[1]);
    return names;
  }

  function findHandlerLocation(code, handlerName) {
    const lines = String(code || "").split("\n");
    const re = new RegExp(`^\\s*fn\\s+${handlerName}\\s*\\(`);
    for (let i = 0; i < lines.length; i++) {
      const m = re.exec(lines[i]);
      if (m) {
        return { line: i + 1, col: lines[i].indexOf("fn") + 1, name: handlerName };
      }
    }
    return null;
  }

  function handlerStub(handlerName, nodeType, event, path) {
    const pathText = path && path.length ? path.join("/") : "root";
    return [
      `fn ${handlerName}() {`,
      `    // wire me: ${nodeType} ${event} handler (canvas path ${pathText})`,
      `    print("${handlerName}")`,
      "}",
      "",
    ].join("\n");
  }

  function resolveTarget(model, target) {
    if (Array.isArray(target)) {
      const node = nodeAtPath(model, target);
      if (!node) throw new Error(`no canvas node at path [${target.join(", ")}]`);
      return { node, path: target };
    }
    if (target && typeof target === "object") {
      const path = pathOfNode(model, target);
      if (!path) throw new Error("node is not part of this canvas model");
      return { node: target, path };
    }
    throw new TypeError("target must be a node object or a child-index path array");
  }

  /**
   * Double-click behaviour: find (or generate) the Whisper handler for
   * `event` on the target node, append a stub if missing, and return
   * the location to jump to: { handlerName, code, location, created }.
   */
  function doubleClick(model, target, options = {}) {
    const event = options.event || "click";
    if (!EVENT_PROP[event]) {
      throw new Error(`unsupported event ${JSON.stringify(event)}; use one of ${Object.keys(EVENT_PROP).join(", ")}`);
    }
    const { node, path } = resolveTarget(model, target);
    const handlerName = handlerNameFor(model, node, event);
    let code = String(options.code || "");
    const existing = findHandlerLocation(code, handlerName);
    if (existing) {
      return { handlerName, code, location: existing, created: false, path, event, nodeType: node.type };
    }
    const stub = handlerStub(handlerName, node.type, event, path);
    if (code && !code.endsWith("\n")) code += "\n";
    if (code && !code.endsWith("\n\n")) code += "\n";
    code += stub;
    return {
      handlerName, code, created: true, path, event, nodeType: node.type,
      location: findHandlerLocation(code, handlerName),
    };
  }

  /** Return a cloned model with `handlerName` wired on the node at `path`. */
  function setHandler(model, path, event, handlerName) {
    const prop = EVENT_PROP[event];
    if (!prop) throw new Error(`unsupported event ${JSON.stringify(event)}`);
    const next = clone(model);
    const node = nodeAtPath(next, path);
    if (!node) throw new Error(`no canvas node at path [${path.join(", ")}]`);
    node.props = { ...(node.props || {}), [prop]: sanitizeIdent(handlerName) };
    return next;
  }

  /** Generate handler stubs for every wired handler missing from `code`. */
  function generateMissingHandlers(model, code = "") {
    let out = String(code || "");
    const created = [];
    for (const hit of collectHandlers(model)) {
      if (!findHandlerLocation(out, hit.handler)) {
        if (out && !out.endsWith("\n")) out += "\n";
        if (out && !out.endsWith("\n\n")) out += "\n";
        out += handlerStub(hit.handler, hit.nodeType, hit.event, hit.path);
        created.push(hit.handler);
      }
    }
    return { code: out, created };
  }

  return {
    sanitizeIdent, collectHandlers, handlerNameFor, explicitHandler,
    existingHandlerNames, findHandlerLocation, handlerStub,
    doubleClick, setHandler, generateMissingHandlers,
    nodeAtPath, pathOfNode, EVENT_PROP, EVENT_KWARG, clone,
  };
});
