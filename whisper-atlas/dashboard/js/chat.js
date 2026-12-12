/**
 * WhisperAI ATLAS Interactive Streaming Chat Playground.
 */

export function buildChatPayload(opts = {}) {
  const messages = [];
  if (opts.systemPrompt && String(opts.systemPrompt).trim()) {
    messages.push({ role: "system", content: String(opts.systemPrompt).trim() });
  }
  if (Array.isArray(opts.messages)) {
    for (const m of opts.messages) {
      messages.push({ role: m.role || "user", content: String(m.content || "") });
    }
  }
  return {
    model: String(opts.model || "default"),
    messages,
    temperature: Number(opts.temperature ?? 0.7),
    top_p: Number(opts.topP ?? 0.9),
    top_k: Number(opts.topK ?? 40),
    max_tokens: Number(opts.maxTokens ?? 256),
    stream: opts.stream !== false,
  };
}

export async function streamChatCompletion(apiBase, payload, callbacks = {}) {
  const { onToken, onDone, onError, signal } = callbacks;
  let fullText = "";
  try {
    const res = await fetch(`${apiBase}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (data === "[DONE]") {
          if (onDone) onDone(fullText);
          return fullText;
        }
        try {
          const parsed = JSON.parse(data);
          const delta = parsed?.choices?.[0]?.delta?.content ?? "";
          if (delta) {
            fullText += delta;
            if (onToken) onToken(delta, fullText);
          }
        } catch {
          // Ignore malformed partial SSE frames
        }
      }
    }
    if (onDone) onDone(fullText);
    return fullText;
  } catch (err) {
    if (onError) onError(err);
    throw err;
  }
}

/* ------------------------------------------------------------------ *
 * ATLAS-271: conversation export (JSON / Markdown)
 *
 * Everything below is pure and DOM-free so it can be exercised in node;
 * only `downloadConversation` touches the browser, and it takes the
 * document as a parameter so tests never need a real page.
 * ------------------------------------------------------------------ */

const ROLE_LABELS = {
  system: "System",
  user: "User",
  assistant: "Assistant",
  tool: "Tool",
};

/** Normalise whitespace/trailing spaces without touching interior newlines. */
function normaliseContent(content) {
  return String(content ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/** Longest run of backticks anywhere in the text; a fence must be longer. */
function longestBacktickRun(text) {
  let longest = 0;
  for (const match of String(text).matchAll(/`+/g)) {
    longest = Math.max(longest, match[0].length);
  }
  return longest;
}

/**
 * Wrap content in a fence that cannot be closed early by the content itself.
 * A message containing ``` therefore gets a ````-fence instead of breaking
 * the document.
 */
function fencedBlock(content, lang = "") {
  const fence = "`".repeat(Math.max(3, longestBacktickRun(content) + 1));
  return `${fence}${lang}\n${content}\n${fence}`;
}

function normaliseMessages(messages) {
  if (!Array.isArray(messages)) return [];
  return messages
    .filter((m) => m && typeof m === "object")
    .map((m) => ({
      role: String(m.role || "user").toLowerCase(),
      content: normaliseContent(m.content),
    }));
}

function defaultExportedAt(now) {
  const value = now instanceof Date ? now : new Date(now ?? Date.now());
  return Number.isNaN(value.getTime()) ? new Date() : value;
}

/**
 * Build a clean Markdown transcript of the conversation.
 *
 * The result is self-describing (model, export time, message count), uses one
 * `## Role` section per turn separated by rules, and preserves message bodies
 * verbatim inside auto-lengthened fences so embedded markdown or code can
 * never corrupt the document structure.
 *
 * @param {Array<{role: string, content: string}>} messages
 * @param {{model?: string, title?: string, exportedAt?: Date|number|string, systemPrompt?: string}} [meta]
 * @returns {string}
 */
export function toMarkdownTranscript(messages, meta = {}) {
  const turns = normaliseMessages(messages);
  const exportedAt = defaultExportedAt(meta.exportedAt);
  const pendingSystem = normaliseContent(meta.systemPrompt);
  const lines = [];

  lines.push(`# ${meta.title ? String(meta.title) : "Whisper ATLAS Conversation"}`);
  lines.push("");
  lines.push(`- **Model:** ${meta.model ? String(meta.model) : "default"}`);
  lines.push(`- **Exported:** ${exportedAt.toISOString()}`);
  lines.push(`- **Messages:** ${turns.length}`);
  lines.push("");

  if (!turns.length && !pendingSystem) {
    lines.push("_No messages were exchanged._");
    return lines.join("\n") + "\n";
  }

  if (pendingSystem) {
    lines.push("---", "");
    lines.push("## System (prompt)", "");
    lines.push(fencedBlock(pendingSystem, "text"), "");
  }

  for (const turn of turns) {
    lines.push("---", "");
    const label = ROLE_LABELS[turn.role] || turn.role.replace(/\b\w/g, (c) => c.toUpperCase());
    lines.push(`## ${label}`, "");
    if (turn.content) {
      lines.push(fencedBlock(turn.content, ""), "");
    } else {
      lines.push("_(empty message)_", "");
    }
  }

  return lines.join("\n").replace(/\n{3,}/g, "\n\n");
}

/**
 * Build a machine-readable transcript.  Plain JSON data only - no HTML.
 *
 * @param {Array<{role: string, content: string}>} messages
 * @param {object} [meta]
 * @returns {object}
 */
export function toJSONTranscript(messages, meta = {}) {
  const turns = normaliseMessages(messages);
  return {
    format: "atlas-conversation",
    version: 1,
    title: meta.title ? String(meta.title) : "Whisper ATLAS Conversation",
    model: meta.model ? String(meta.model) : "default",
    exported_at: defaultExportedAt(meta.exportedAt).toISOString(),
    system_prompt: meta.systemPrompt ? normaliseContent(meta.systemPrompt) : null,
    message_count: turns.length,
    messages: turns,
  };
}

/** Filesystem-safe timestamp, e.g. `20261211-235700`. */
function fileStamp(date) {
  const pad = (n) => String(n).padStart(2, "0");
  return (
    `${date.getUTCFullYear()}${pad(date.getUTCMonth() + 1)}${pad(date.getUTCDate())}` +
    `-${pad(date.getUTCHours())}${pad(date.getUTCMinutes())}${pad(date.getUTCSeconds())}`
  );
}

/**
 * Produce the downloadable artefact for a chat history.
 *
 * @param {Array} messages
 * @param {"json"|"markdown"|"md"} format
 * @param {object} [meta]
 * @returns {{filename: string, mimeType: string, content: string, bytes: number}}
 */
export function buildConversationExport(messages, format = "markdown", meta = {}) {
  const kind = String(format || "markdown").toLowerCase();
  const exportedAt = defaultExportedAt(meta.exportedAt);
  const stamp = fileStamp(exportedAt);
  if (kind === "json") {
    const content = JSON.stringify(toJSONTranscript(messages, { ...meta, exportedAt }), null, 2) + "\n";
    return {
      filename: `atlas-conversation-${stamp}.json`,
      mimeType: "application/json",
      content,
      bytes: new TextEncoder().encode(content).length,
    };
  }
  if (kind !== "markdown" && kind !== "md" && kind !== "txt") {
    throw new Error(`Unsupported export format: ${format}`);
  }
  const content = toMarkdownTranscript(messages, { ...meta, exportedAt });
  return {
    filename: `atlas-conversation-${stamp}.md`,
    mimeType: "text/markdown;charset=utf-8",
    content,
    bytes: new TextEncoder().encode(content).length,
  };
}

/**
 * Save the export to disk via a temporary blob link.  Local-only: the blob
 * never leaves the browser, and the object URL is revoked immediately.
 *
 * @param {Array} messages
 * @param {"json"|"markdown"} format
 * @param {object} [meta]
 * @param {{document?: Document, URL?: typeof URL}} [env]
 * @returns {{filename: string, mimeType: string, content: string, bytes: number}}
 */
export function downloadConversation(messages, format = "markdown", meta = {}, env = {}) {
  const artifact = buildConversationExport(messages, format, meta);
  const doc = env.document || (typeof document !== "undefined" ? document : null);
  const urlApi = env.URL || (typeof URL !== "undefined" ? URL : null);
  if (!doc || !urlApi || typeof doc.createElement !== "function") {
    throw new Error("downloadConversation requires a DOM (use buildConversationExport in tests)");
  }
  const blob = new Blob([artifact.content], { type: artifact.mimeType });
  const href = urlApi.createObjectURL(blob);
  const anchor = doc.createElement("a");
  anchor.href = href;
  anchor.download = artifact.filename;
  anchor.rel = "noopener";
  anchor.style.display = "none";
  doc.body.appendChild(anchor);
  anchor.click();
  doc.body.removeChild(anchor);
  urlApi.revokeObjectURL(href);
  return artifact;
}

export function renderChatPlaygroundHTML(models = []) {
  const options = models
    .map((m) => `<option value="${String(m.id || m)}">${String(m.name || m.id || m)}</option>`)
    .join("");
  return `
    <section class="chat-playground">
      <div class="chat-controls">
        <select id="chat-model">${options}</select>
        <textarea id="chat-system" placeholder="System prompt..."></textarea>
        <label>Temperature <input id="chat-temp" type="range" min="0" max="2" step="0.05" value="0.7" /></label>
        <label>Top-P <input id="chat-top-p" type="range" min="0" max="1" step="0.05" value="0.9" /></label>
        <label>Top-K <input id="chat-top-k" type="range" min="1" max="100" step="1" value="40" /></label>
        <label>Max Tokens <input id="chat-max-tokens" type="range" min="16" max="4096" step="16" value="256" /></label>
      </div>
      <div id="chat-messages" class="chat-messages"></div>
      <div class="chat-input-row">
        <textarea id="chat-input" placeholder="Ask ATLAS..."></textarea>
        <button id="chat-send">Send</button>
        <button id="chat-stop">Stop</button>
        <button id="chat-export-md" type="button" title="Download this conversation as Markdown">Export .md</button>
        <button id="chat-export-json" type="button" title="Download this conversation as JSON">Export .json</button>
      </div>
    </section>
  `.trim();
}
