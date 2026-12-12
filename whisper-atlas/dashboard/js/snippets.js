(function (root) {
  "use strict";

  function psQuote(value) {
    return "'" + String(value).replace(/'/g, "''") + "'";
  }

  function generate(options) {
    const model = options.model;
    if (typeof model !== "string" || !model.trim()) {
      throw new Error("Select a registered model first.");
    }
    const endpoint = new URL(options.baseUrl || "http://127.0.0.1:11435");
    if (!["http:", "https:"].includes(endpoint.protocol) ||
        !["127.0.0.1", "localhost", "[::1]"].includes(endpoint.hostname) ||
        endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
      throw new Error("ATLAS snippets require a loopback HTTP endpoint without credentials.");
    }
    const base = endpoint.href.replace(/\/+$/, "").replace(/\/v1$/, "");
    const prompt = options.prompt === undefined ? "Hello!" : options.prompt;
    if (typeof prompt !== "string") throw new Error("Prompt must be a string.");
    const maxTokens = options.maxTokens === undefined ? 64 : options.maxTokens;
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) {
      throw new Error("maxTokens must be a positive integer.");
    }
    const payload = {model, messages: [{role: "user", content: prompt}],
      max_tokens: maxTokens, temperature: 0, stream: false};
    const body = JSON.stringify(payload);
    return {
      curl: "@'\n" + body + "\n'@ | curl.exe --fail-with-body --silent --show-error " +
        "--header 'Content-Type: application/json' --data-binary '@-' " +
        psQuote(base + "/v1/chat/completions"),
      python: "from openai import OpenAI\n\nclient = OpenAI(base_url=" +
        JSON.stringify(base + "/v1") + ', api_key="local-not-required")\n' +
        "response = client.chat.completions.create(\n    model=" + JSON.stringify(model) +
        ",\n    messages=" + JSON.stringify(payload.messages) +
        ",\n    max_tokens=" + maxTokens + ", temperature=0, stream=False,\n)\n" +
        "print(response.choices[0].message.content)\n",
      whispercli: "whispercli --fresh --model " +
        psQuote("local:" + base + "/v1#" + encodeURIComponent(model)) +
        " --prompt " + psQuote(prompt),
      shell: "PowerShell",
      note: "WhisperCLI uses the explicit local: model route. No hosted provider keys are sent.",
    };
  }

  function mount(container, options) {
    const doc = container.ownerDocument;
    const panel = doc.createElement("section");
    panel.setAttribute("aria-label", "API integration snippets");
    const title = doc.createElement("h2");
    title.textContent = "Integrations";
    panel.appendChild(title);
    const status = doc.createElement("p");
    status.setAttribute("role", "status");
    const snippets = generate(options);
    for (const [key, label] of [["curl", "curl (PowerShell)"],
      ["python", "Python OpenAI SDK"], ["whispercli", "WhisperCLI (PowerShell)"]]) {
      const heading = doc.createElement("h3");
      heading.textContent = label;
      const pre = doc.createElement("pre");
      pre.textContent = snippets[key];
      const copy = doc.createElement("button");
      copy.type = "button";
      copy.textContent = "Copy " + label;
      copy.addEventListener("click", async () => {
        try {
          await doc.defaultView.navigator.clipboard.writeText(snippets[key]);
          status.textContent = label + " copied.";
        } catch (error) {
          status.textContent = "Copy failed: " + error.message + ". Select and copy the text manually.";
        }
      });
      panel.append(heading, pre, copy);
    }
    panel.appendChild(status);
    container.replaceChildren(panel);
    return panel;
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
          [path.resolve(__dirname, "..", "..", "tests", "test_integration_snippets.py")],
          {stdio: "inherit"});
        if (child.error) throw child.error;
        process.exitCode = child.status === null ? 1 : child.status;
      }
    }
  } else {
    root.AtlasSnippets = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
