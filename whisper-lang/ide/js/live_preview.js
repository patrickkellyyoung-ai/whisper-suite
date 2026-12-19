/* WHISP-616: Whisper IDE v2 live preview split pane.
 * Editor source is posted to `whisper serve` (std.ui render endpoint); the result
 * is shown in a preview pane. Updates are debounced, and responses that arrive
 * after a newer edit are discarded so the pane never shows stale output.
 * Dependency-injected (timers, fetch, DOM element) so it runs in Node and browsers. */

export function serveUrl(base, path = "/render") {
  if (typeof base !== "string" || !/^https?:\/\/[^\s]+$/.test(base)) throw new TypeError("serve base must be an http(s) URL");
  if (typeof path !== "string" || !path.startsWith("/")) throw new TypeError("serve path must start with /");
  return base.replace(/\/+$/, "") + path;
}

export function splitLayout(totalWidth, ratio = 0.5, minPane = 200) {
  if (!Number.isFinite(totalWidth) || totalWidth <= 0) throw new RangeError("totalWidth must be a positive number");
  if (!Number.isFinite(ratio) || ratio <= 0 || ratio >= 1) throw new RangeError("ratio must be between 0 and 1");
  if (2 * minPane > totalWidth) return {editorWidth: Math.floor(totalWidth / 2), previewWidth: Math.ceil(totalWidth / 2)};
  let editorWidth = Math.round(totalWidth * ratio);
  editorWidth = Math.min(Math.max(editorWidth, minPane), totalWidth - minPane);
  return {editorWidth, previewWidth: totalWidth - editorWidth};
}

export function createLivePreview({
  base,
  render,
  debounceMs = 250,
  setTimer = (fn, ms) => setTimeout(fn, ms),
  clearTimer = (id) => clearTimeout(id),
  onState = () => {},
} = {}) {
  if (typeof render !== "function") throw new TypeError("render(url, source) must be a function");
  const endpoint = serveUrl(base);
  let timer = null;
  let seq = 0;
  let latestApplied = 0;
  let disposed = false;
  const state = {status: "idle", html: "", error: null, pending: 0};

  function set(patch) {
    Object.assign(state, patch);
    onState({...state});
  }

  async function run(source, mySeq) {
    set({status: "rendering", pending: state.pending + 1});
    try {
      const html = await render(endpoint, source);
      if (disposed || mySeq < latestApplied) return;  // a newer edit already applied
      latestApplied = mySeq;
      set({status: "ok", html: String(html), error: null});
    } catch (err) {
      if (disposed || mySeq < latestApplied) return;
      latestApplied = mySeq;
      set({status: "error", error: err instanceof Error ? err.message : String(err)});
    } finally {
      set({pending: Math.max(0, state.pending - 1)});
    }
  }

  return {
    endpoint,
    get state() { return {...state}; },
    update(source) {
      if (disposed) throw new Error("preview is disposed");
      if (typeof source !== "string") throw new TypeError("source must be a string");
      const mySeq = ++seq;
      if (timer !== null) clearTimer(timer);
      timer = setTimer(() => { timer = null; run(source, mySeq); }, debounceMs);
      return mySeq;
    },
    flush(source) {
      if (disposed) throw new Error("preview is disposed");
      if (timer !== null) { clearTimer(timer); timer = null; }
      const mySeq = ++seq;
      return run(source, mySeq);
    },
    dispose() {
      disposed = true;
      if (timer !== null) { clearTimer(timer); timer = null; }
    },
  };
}
