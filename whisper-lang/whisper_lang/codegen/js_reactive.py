"""WHISP-528: browser-side reactive mini-component runtime for `--js` builds.

A dependency-free ES2022 runtime (signals, tracked effects, computed
values, ``h`` hyperscript, ``mount``, ``bindText``, ``on``) emitted as
a single JS payload that compiled Whisper programs can include.
Reactivity is push-based with dependency tracking: reading a signal
inside an ``effect`` subscribes that effect, and writes re-run
subscribers synchronously — enough for the mini-components F3-B
builds target, with ``textContent``-only text insertion throughout
(``h`` never parses HTML strings).

Python API: :func:`reactive_runtime_js` returns the runtime source;
:func:`with_runtime` prepends it to compiled JS exactly once.
"""
from __future__ import annotations

RUNTIME_MARKER = "__WHISPER_REACTIVE_RUNTIME__"

RUNTIME_JS = r"""// __WHISPER_REACTIVE_RUNTIME__ — Whisper reactive runtime (WHISP-528).
const WhisperReactive = (() => {
  let activeEffect = null;

  function signal(initial) {
    let value = initial;
    const subs = new Set();
    const sig = {
      get() {
        if (activeEffect && !activeEffect.deps.has(sig)) {
          const eff = activeEffect;
          eff.deps.add(sig);
          subs.add(eff._rerun);
          eff._unsubs.push(() => subs.delete(eff._rerun));
        }
        return value;
      },
      set(next) {
        if (Object.is(value, next)) return;
        value = next;
        for (const fn of [...subs]) fn(value);
      },
      update(fn) { sig.set(fn(sig.get())); },
      subscribe(fn) {
        subs.add(fn);
        return () => subs.delete(fn);
      },
      _subs: subs,
    };
    return sig;
  }

  function effect(fn) {
    const eff = {
      deps: new Set(),
      _unsubs: [],
      _rerun() { eff.run(); },
      disposed: false,
      run() {
        if (eff.disposed) return;
        for (const u of eff._unsubs) u();
        eff._unsubs = [];
        eff.deps.clear();
        const prev = activeEffect;
        activeEffect = eff;
        try { fn(); } finally { activeEffect = prev; }
      },
      dispose() {
        if (eff.disposed) return;
        eff.disposed = true;
        for (const u of eff._unsubs) u();
        eff._unsubs = [];
        eff.deps.clear();
      },
    };
    eff.run();
    return () => eff.dispose();
  }

  function computed(fn) {
    const out = signal(undefined);
    let first = true;
    effect(() => {
      const next = fn();
      if (first) { first = false; out.set(next); }
      else out.set(next);
    });
    return { get: () => out.get(), subscribe: (f) => out.subscribe(f) };
  }

  function h(tag, props, ...children) {
    const el = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (key === "className") el.className = value;
        else if (key === "textContent") el.textContent = value;
        else if (key.startsWith("on") && typeof value === "function"
                 && el.addEventListener) {
          el.addEventListener(key.slice(2).toLowerCase(), value);
        } else if (value !== null && value !== undefined) {
          el.setAttribute(key, String(value));
        }
      }
    }
    const append = (child) => {
      if (child === null || child === undefined || child === false) return;
      if (Array.isArray(child)) { child.forEach(append); return; }
      if (typeof child === "string" || typeof child === "number") {
        el.appendChild(document.createTextNode(String(child)));
      } else {
        el.appendChild(child);
      }
    };
    children.forEach(append);
    return el;
  }

  function mount(rootEl, componentFn) {
    return effect(() => {
      rootEl.textContent = "";
      const node = componentFn();
      if (node !== null && node !== undefined) rootEl.appendChild(node);
    });
  }

  function bindText(el, sig) {
    return effect(() => { el.textContent = String(sig.get()); });
  }

  function on(el, event, handler) {
    el.addEventListener(event, handler);
    return () => el.removeEventListener(event, handler);
  }

  return { signal, effect, computed, h, mount, bindText, on };
})();
// Flat globals for classic-script --js builds.
const signal = WhisperReactive.signal;
const effect = WhisperReactive.effect;
const computed = WhisperReactive.computed;
const h = WhisperReactive.h;
const mount = WhisperReactive.mount;
const bindText = WhisperReactive.bindText;
const on = WhisperReactive.on;
"""


class ReactiveError(ValueError):
    pass


def reactive_runtime_js() -> str:
    """The ES2022 reactive runtime source (signals/effects/h/mount)."""
    return RUNTIME_JS


def with_runtime(compiled_js: str) -> str:
    """Prepend the runtime to compiled JS exactly once (idempotent)."""
    if not isinstance(compiled_js, str):
        raise ReactiveError(
            f"compiled JS must be str, got {type(compiled_js).__name__}")
    if RUNTIME_MARKER in compiled_js:
        return compiled_js
    return RUNTIME_JS + "\n" + compiled_js


__all__ = [
    "ReactiveError", "RUNTIME_MARKER", "RUNTIME_JS",
    "reactive_runtime_js", "with_runtime",
]
