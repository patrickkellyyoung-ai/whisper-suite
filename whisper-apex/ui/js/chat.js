/**
 * APEX-127: Streaming Chat & Multi-Provider Model Selector UI (ui/js/chat.js)
 *
 * Connects the Whisper APEX chat composer & timeline to configured providers
 * (Whisper ATLAS primary, Ollama, llama.cpp, and OpenAI-compatible cloud APIs),
 * supporting SSE incremental streaming, attachments, abort/cancel, and live
 * provider/model switching without restart.
 */

export class ApexChatController {
  constructor(options = {}) {
    this.apiBase = (options.apiBase || "").replace(/\/$/, "");
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    this.models = [];
    this.selectedProvider = options.provider || "atlas";
    this.selectedModel = options.model || "";
    this.messages = [];
    this.attachments = [];
    this.abortController = null;
    this.streaming = false;
    this.onUpdate = typeof options.onUpdate === "function" ? options.onUpdate : () => {};
    this.onError = typeof options.onError === "function" ? options.onError : () => {};
  }

  async loadModels() {
    if (!this.fetchImpl) throw new Error("fetch implementation unavailable");
    const res = await this.fetchImpl(`${this.apiBase}/v1/models`);
    if (!res.ok) throw new Error(`Failed to load models: HTTP ${res.status}`);
    const payload = await res.json();
    const list = Array.isArray(payload.data)
      ? payload.data
      : Array.isArray(payload.models)
      ? payload.models
      : [];
    this.models = list.map((m) => ({
      id: m.id || m.alias || m.name || "",
      provider: m.provider || m.owned_by || this.selectedProvider,
      loaded: Boolean(m.loaded),
    })).filter((m) => m.id);
    if (!this.selectedModel && this.models.length > 0) {
      this.selectedModel = this.models[0].id;
      this.selectedProvider = this.models[0].provider;
    }
    this.onUpdate({ type: "models", models: this.models, selectedModel: this.selectedModel });
    return this.models;
  }

  selectModel(modelId, provider = null) {
    const match = this.models.find((m) => m.id === modelId);
    this.selectedModel = modelId;
    this.selectedProvider = provider || (match ? match.provider : this.selectedProvider);
    this.onUpdate({ type: "selection", model: this.selectedModel, provider: this.selectedProvider });
  }

  addAttachment(name, content, mimeType = "text/plain") {
    if (!name) throw new Error("Attachment name is required");
    const item = { name, content: String(content || ""), mimeType, bytes: String(content || "").length };
    this.attachments.push(item);
    this.onUpdate({ type: "attachments", attachments: [...this.attachments] });
    return item;
  }

  clearAttachments() {
    this.attachments = [];
    this.onUpdate({ type: "attachments", attachments: [] });
  }

  cancel() {
    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
      this.streaming = false;
      this.onUpdate({ type: "cancelled" });
    }
  }

  buildPayload(userText, opts = {}) {
    let fullContent = String(userText || "").trim();
    if (this.attachments.length > 0) {
      const blocks = this.attachments.map(
        (a) => `\n\n[Attachment: ${a.name} (${a.mimeType})]\n${a.content}`
      );
      fullContent += blocks.join("");
    }
    const nextMessages = [...this.messages, { role: "user", content: fullContent }];
    return {
      model: opts.model || this.selectedModel,
      provider: opts.provider || this.selectedProvider,
      messages: nextMessages,
      stream: opts.stream !== false,
      temperature: typeof opts.temperature === "number" ? opts.temperature : 0.3,
      max_tokens: typeof opts.maxTokens === "number" ? opts.maxTokens : 1024,
    };
  }

  static parseSseLine(line) {
    const trimmed = String(line || "").trim();
    if (!trimmed.startsWith("data:")) return null;
    const data = trimmed.slice(5).trim();
    if (!data) return null;
    if (data === "[DONE]") return { done: true, delta: "" };
    try {
      const evt = JSON.parse(data);
      const choice = Array.isArray(evt.choices) ? evt.choices[0] : null;
      const deltaObj = choice && choice.delta ? choice.delta : {};
      const delta = deltaObj.content || deltaObj.reasoning_content || "";
      return { done: Boolean(choice && choice.finish_reason), delta, raw: evt };
    } catch {
      return null;
    }
  }

  async sendMessage(userText, opts = {}) {
    if (!this.fetchImpl) throw new Error("fetch implementation unavailable");
    const payload = this.buildPayload(userText, opts);
    if (!payload.model) throw new Error("No model selected");
    if (!payload.messages[payload.messages.length - 1].content) {
      throw new Error("Message content cannot be empty");
    }

    this.messages = payload.messages;
    this.clearAttachments();
    const assistantMsg = { role: "assistant", content: "", model: payload.model, provider: payload.provider };
    this.messages.push(assistantMsg);
    this.streaming = true;
    this.abortController = typeof AbortController !== "undefined" ? new AbortController() : null;
    this.onUpdate({ type: "start", message: assistantMsg });

    try {
      const res = await this.fetchImpl(`${this.apiBase}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: this.abortController ? this.abortController.signal : undefined,
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`HTTP ${res.status}: ${errText}`);
      }

      if (payload.stream && res.body && typeof res.body.getReader === "function") {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            const parsed = ApexChatController.parseSseLine(line);
            if (!parsed) continue;
            if (parsed.delta) {
              assistantMsg.content += parsed.delta;
              this.onUpdate({ type: "delta", delta: parsed.delta, message: assistantMsg });
            }
          }
        }
      } else {
        const data = await res.json();
        const text = data?.choices?.[0]?.message?.content || "";
        assistantMsg.content = text;
        this.onUpdate({ type: "delta", delta: text, message: assistantMsg });
      }
      this.onUpdate({ type: "done", message: assistantMsg });
      return assistantMsg;
    } catch (err) {
      this.onError(err);
      throw err;
    } finally {
      this.streaming = false;
      this.abortController = null;
    }
  }
}

export function mountChatUI(rootEl, options = {}) {
  const controller = new ApexChatController(options);
  if (!rootEl) return controller;
  const selectEl = rootEl.querySelector("#apex-model-select");
  const timelineEl = rootEl.querySelector("#apex-timeline");
  const inputEl = rootEl.querySelector("#apex-composer textarea");
  const sendBtn = rootEl.querySelector("#apex-composer button");

  controller.onUpdate = (evt) => {
    if (evt.type === "models" && selectEl) {
      selectEl.innerHTML = evt.models
        .map((m) => `<option value="${m.id}">${m.id} (${m.provider})</option>`)
        .join("");
      if (evt.selectedModel) selectEl.value = evt.selectedModel;
    }
    if ((evt.type === "start" || evt.type === "delta" || evt.type === "done") && timelineEl) {
      timelineEl.innerHTML = controller.messages
        .map((m) => `<div class="chat-msg ${m.role}"><strong>${m.role}:</strong> ${m.content}</div>`)
        .join("");
    }
  };

  if (selectEl) {
    selectEl.addEventListener("change", () => controller.selectModel(selectEl.value));
  }
  if (sendBtn && inputEl) {
    sendBtn.addEventListener("click", async () => {
      const text = inputEl.value.trim();
      if (!text) return;
      inputEl.value = "";
      await controller.sendMessage(text);
    });
  }
  controller.loadModels().catch(() => {});
  return controller;
}
