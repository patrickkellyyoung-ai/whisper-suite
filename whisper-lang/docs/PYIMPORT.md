# Whisper `pyimport` Cookbook & Migration Guide

## 1. Basic `pyimport`
Import any installed Python module directly from `.wh`:
```whisper
pyimport json
pyimport math

fn main() -> i64 {
    let s = json.dumps({"ok": true})
    return 0
}
```

## 2. Safe Exception Handling with `py_try`
Use `whisper_lang.runtime.py_bridge_safe.py_try` to convert Python exceptions into Whisper `Result` dictionaries (`{"ok": True/False, "value": ..., "error": ...}`).

## 3. Async & Threadpool Bridging with `py_async`
Use `whisper_lang.runtime.py_async_bridge.py_async` to await both Python coroutines and blocking functions via `asyncio.to_thread`.

## 4. Migrating from Pure Python
1. Replace dynamic `try/except` blocks around Python calls with `py_try(...)`.
2. Add explicit `.wh` types (`i64`, `f64`, `str`, `List<T>`) at module boundaries.
3. Use `whisper check` and `whisper test` to verify static safety.
