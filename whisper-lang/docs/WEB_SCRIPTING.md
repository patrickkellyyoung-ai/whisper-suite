# Whisper Browser JS & Userscript Cookbook

## 1. Compiling `.wh` to Browser JS
Use `whisper build --js app.wh` to emit standalone browser JavaScript with `async`/`await` and `fetch` support.

## 2. Userscripts (`==UserScript==`)
Use `whisper build --userscript enhance.wh` to emit a `.user.js` file compatible with Tampermonkey/Violentmonkey.

## 3. Bookmarklets
Use `whisper build --bookmarklet tool.wh` to emit a `javascript:...` URL.

## 4. Chrome/Edge MV3 Extensions
Use `whisper build --ext ext.wh` to emit a `manifest.json` (Manifest V3) bundle.

## 5. DOM Observers
Use `dom.on_appear(selector, fn)` (`whisper_lang/stdlib/dom_observer.py`) to react to dynamically inserted DOM elements via `MutationObserver`.
