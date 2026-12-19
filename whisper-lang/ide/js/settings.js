(function (root) {
  "use strict";

  const defaults = Object.freeze({theme: "dark", fontSize: 14, tabSize: 4,
    wordWrap: false, toolchainPath: "whisper"});
  const storageKey = "whisper.ide.settings.v1";

  function validate(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      throw new Error("IDE settings must be an object.");
    }
    for (const key of Object.keys(value)) {
      if (!Object.hasOwn(defaults, key)) throw new Error("Unknown IDE setting: " + key);
    }
    const settings = {...defaults, ...value};
    if (!["dark", "light", "system"].includes(settings.theme)) throw new Error("Invalid IDE theme.");
    if (!Number.isSafeInteger(settings.fontSize) || settings.fontSize < 8 || settings.fontSize > 48) {
      throw new Error("Font size must be an integer from 8 through 48.");
    }
    if (!Number.isSafeInteger(settings.tabSize) || settings.tabSize < 1 || settings.tabSize > 8) {
      throw new Error("Tab size must be an integer from 1 through 8.");
    }
    if (typeof settings.wordWrap !== "boolean") throw new Error("Word wrap must be boolean.");
    if (typeof settings.toolchainPath !== "string" || !settings.toolchainPath.trim() ||
        /[\0\r\n]/.test(settings.toolchainPath)) {
      throw new Error("External toolchain path must be a non-empty single-line executable path.");
    }
    return settings;
  }

  class SettingsStore {
    constructor(storage = root.localStorage) {
      if (!storage || typeof storage.getItem !== "function" || typeof storage.setItem !== "function") {
        throw new Error("Persistent settings storage is required.");
      }
      this.storage = storage;
    }

    load() {
      const encoded = this.storage.getItem(storageKey);
      if (encoded === null) return {...defaults};
      let record;
      try {
        record = JSON.parse(encoded);
      } catch (error) {
        if (!(error instanceof SyntaxError)) throw error;
        throw new Error("Stored IDE settings contain invalid JSON.", {cause: error});
      }
      if (!record || record.version !== 1 || !record.settings) {
        throw new Error("Unsupported or malformed IDE settings schema.");
      }
      return validate(record.settings);
    }

    save(changes) {
      validate(changes);
      const settings = validate({...this.load(), ...changes});
      this.storage.setItem(storageKey, JSON.stringify({version: 1, settings}));
      return settings;
    }

    reset() {
      const settings = {...defaults};
      this.storage.setItem(storageKey, JSON.stringify({version: 1, settings}));
      return settings;
    }

    toolchainArgv(argumentsList) {
      if (!Array.isArray(argumentsList) || argumentsList.some(arg =>
        typeof arg !== "string" || arg.includes("\0"))) {
        throw new Error("Toolchain arguments must be explicit strings without NUL.");
      }
      return [this.load().toolchainPath, ...argumentsList];
    }
  }

  function mount(container, store) {
    const settings = store.load();
    const doc = container.ownerDocument;
    const form = doc.createElement("form");
    form.setAttribute("aria-label", "Persistent IDE settings");
    const fields = {};
    for (const [name, label] of [["theme", "Theme"], ["fontSize", "Font size"],
      ["tabSize", "Tab size"], ["wordWrap", "Word wrap"], ["toolchainPath", "External Whisper executable"]]) {
      const wrapper = doc.createElement("label");
      wrapper.textContent = label;
      const input = doc.createElement(name === "theme" ? "select" : "input");
      if (name === "theme") {
        for (const theme of ["dark", "light", "system"]) {
          const option = doc.createElement("option");
          option.value = theme;
          option.textContent = theme;
          input.appendChild(option);
        }
      } else if (name === "wordWrap") {
        input.type = "checkbox";
        input.checked = settings[name];
      } else {
        input.type = name === "toolchainPath" ? "text" : "number";
        if (name === "fontSize") { input.min = "8"; input.max = "48"; input.step = "1"; }
        if (name === "tabSize") { input.min = "1"; input.max = "8"; input.step = "1"; }
      }
      input.name = name;
      if (name !== "wordWrap") input.value = String(settings[name]);
      fields[name] = input;
      wrapper.appendChild(input);
      form.appendChild(wrapper);
    }
    const status = doc.createElement("p");
    status.setAttribute("role", "status");
    const save = doc.createElement("button");
    save.type = "submit";
    save.textContent = "Save settings";
    form.append(save, status);
    form.addEventListener("submit", event => {
      event.preventDefault();
      try {
        store.save({theme: fields.theme.value, fontSize: fields.fontSize.valueAsNumber,
          tabSize: fields.tabSize.valueAsNumber, wordWrap: fields.wordWrap.checked,
          toolchainPath: fields.toolchainPath.value});
        status.textContent = "Settings saved. The external toolchain executes as a literal argv path.";
      } catch (error) {
        status.textContent = "Settings not saved: " + error.message;
      }
    });
    container.replaceChildren(form);
    return {form, fields};
  }

  const api = {defaults, storageKey, validate, SettingsStore, mount};
  if (typeof module !== "undefined" && module.exports) {
    const fs = require("node:fs");
    const path = require("node:path");
    class FileStorage {
      constructor(filename) { this.filename = path.resolve(filename); }
      read() {
        if (!fs.existsSync(this.filename)) return {};
        const values = JSON.parse(fs.readFileSync(this.filename, "utf8"));
        if (!values || typeof values !== "object" || Array.isArray(values) ||
            Object.values(values).some(value => typeof value !== "string")) {
          throw new Error("Settings backing storage must contain string values.");
        }
        return values;
      }
      getItem(key) {
        const values = this.read();
        return Object.hasOwn(values, key) ? values[key] : null;
      }
      setItem(key, value) {
        const values = this.read();
        values[key] = String(value);
        fs.mkdirSync(path.dirname(this.filename), {recursive: true});
        const temporary = this.filename + ".tmp-" + require("node:crypto").randomUUID();
        try {
          fs.writeFileSync(temporary, JSON.stringify(values), {flag: "wx", encoding: "utf8"});
          fs.renameSync(temporary, this.filename);
        } finally {
          if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
        }
      }
    }
    api.FileStorage = FileStorage;
    module.exports = api;
    if (require.main === module) {
      if (process.argv[2] === "--file") {
        const store = new SettingsStore(new FileStorage(process.argv[3]));
        const action = process.argv[4];
        let result;
        if (action === "load") result = store.load();
        else if (action === "save") result = store.save(JSON.parse(process.argv[5]));
        else if (action === "reset") result = store.reset();
        else if (action === "argv") result = store.toolchainArgv(JSON.parse(process.argv[5]));
        else throw new Error("Unknown settings action: " + action);
        console.log(JSON.stringify(result));
      } else {
        const child = require("node:child_process").spawnSync("python",
          [path.resolve(__dirname, "..", "..", "tests", "test_whisp_120_settings.py")],
          {stdio: "inherit"});
        if (child.error) throw child.error;
        process.exitCode = child.status === null ? 1 : child.status;
      }
    }
  } else {
    root.WhisperSettings = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
