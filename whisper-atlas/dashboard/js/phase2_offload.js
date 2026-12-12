(function (root) {
  "use strict";

  function integer(value, name) {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new Error(name + " must be a non-negative integer.");
    }
    return value;
  }

  function generate(state) {
    const total = integer(state.totalLayers, "Model layers");
    const gpu0 = integer(state.gpu0Layers, "GPU0 layers");
    const gpu1 = integer(state.gpu1Layers, "GPU1 layers");
    const cache = integer(state.expertCacheMb, "Expert cache MiB");
    const gpuLayers = integer(gpu0 + gpu1, "Total GPU layers");
    if (gpuLayers > total) throw new Error("GPU layer counts exceed the model's layer count.");
    const available = state.availableDevices === undefined ? [] : state.availableDevices;
    if (!Array.isArray(available) || available.some(device =>
      typeof device !== "string" || !/^cuda:(0|[1-9]\d*)$/.test(device)) ||
      new Set(available).size !== available.length) {
      throw new Error("Available GPUs must be unique explicit cuda:N IDs.");
    }
    const devices = [], split = [];
    for (const [device, layers] of [["cuda:0", gpu0], ["cuda:1", gpu1]]) {
      if (layers) {
        if (!available.includes(device)) throw new Error("Selected GPU is unavailable: " + device);
        devices.push(device);
        split.push(layers);
      }
    }
    if (state.maxExpertCacheMb !== undefined &&
        cache > integer(state.maxExpertCacheMb, "Maximum expert cache MiB")) {
      throw new Error("Expert cache exceeds the configured budget.");
    }
    const name = state.name === undefined ? "offload" : state.name;
    if (typeof name !== "string" || !name.trim()) throw new Error("Profile name cannot be empty.");
    const cacheBytes = integer(cache * 1024 * 1024, "Expert cache bytes");
    return {
      profile: {name, device_policy: gpuLayers ? "auto" : "cpu", gpu_layers: gpuLayers,
        gpu_devices: gpuLayers ? devices : null, gpu_split: gpuLayers ? split : null,
        expert_cache_mb: cache},
      preview: {gpu0Layers: gpu0, gpu1Layers: gpu1, cpuLayers: total - gpuLayers,
        scope: "Requested placement; validate live memory budgets before loading."},
      expertCacheBytes: cacheBytes
    };
  }

  function mount(container, options) {
    if (!container || !options || typeof options.onApply !== "function") {
      throw new Error("Offload controls require a container and a model-load/profile callback.");
    }
    const total = integer(options.totalLayers, "Model layers");
    const cacheMax = integer(options.maxExpertCacheMb, "Maximum expert cache MiB");
    const doc = container.ownerDocument;
    const form = doc.createElement("form");
    form.setAttribute("aria-label", "Hybrid offload controls");
    const heading = doc.createElement("h2");
    heading.textContent = "GPU0 / GPU1 / CPU offload";
    form.appendChild(heading);
    const inputs = {};
    for (const [key, label, max] of [["gpu0Layers", "GPU0 layers", total],
      ["gpu1Layers", "GPU1 layers", total], ["expertCacheMb", "Expert cache (MiB)", cacheMax]]) {
      const wrapper = doc.createElement("label");
      wrapper.textContent = label;
      const input = doc.createElement("input");
      input.type = "range";
      input.name = key;
      input.min = "0";
      input.max = String(max);
      input.step = "1";
      input.value = "0";
      inputs[key] = input;
      wrapper.appendChild(input);
      form.appendChild(wrapper);
    }
    const preview = doc.createElement("output");
    preview.setAttribute("aria-live", "polite");
    const status = doc.createElement("p");
    status.setAttribute("role", "status");
    const submit = doc.createElement("button");
    submit.type = "submit";
    submit.textContent = "Apply before loading";
    form.append(preview, status, submit);
    let pending = false;
    function payload() {
      return generate({totalLayers: total, name: options.name, availableDevices: options.availableDevices,
        maxExpertCacheMb: cacheMax, gpu0Layers: inputs.gpu0Layers.valueAsNumber,
        gpu1Layers: inputs.gpu1Layers.valueAsNumber, expertCacheMb: inputs.expertCacheMb.valueAsNumber});
    }
    function update() {
      try {
        const result = payload();
        preview.textContent = "GPU0: " + result.preview.gpu0Layers + " layers; GPU1: " +
          result.preview.gpu1Layers + " layers; CPU: " + result.preview.cpuLayers +
          " layers; expert cache: " + result.profile.expert_cache_mb + " MiB. " + result.preview.scope;
        submit.disabled = pending;
        status.textContent = pending ? "Applying profile..." : "";
      } catch (error) {
        preview.textContent = "Invalid offload request: " + error.message;
        submit.disabled = true;
      }
    }
    for (const input of Object.values(inputs)) input.addEventListener("input", update);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (pending) return;
      try {
        const result = payload();
        pending = true;
        update();
        await options.onApply(result.profile, result.preview);
        pending = false;
        update();
        status.textContent = "Profile applied. Live memory planning is still required before loading.";
      } catch (error) {
        pending = false;
        update();
        status.textContent = "Apply failed: " + error.message;
      }
    });
    container.replaceChildren(form);
    update();
    return {form, inputs, payload};
  }

  const api = {generate, mount};
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    if (require.main === module) {
      if (process.argv[2] === "--json") {
        console.log(JSON.stringify(generate(JSON.parse(process.argv[3]))));
      } else {
        const path = require("node:path");
        const child = require("node:child_process").spawnSync("python",
          [path.resolve(__dirname, "..", "..", "tests", "test_dashboard_phase2_offload.py")],
          {stdio: "inherit"});
        if (child.error) throw child.error;
        process.exitCode = child.status === null ? 1 : child.status;
      }
    }
  } else {
    root.AtlasPhase2Offload = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
