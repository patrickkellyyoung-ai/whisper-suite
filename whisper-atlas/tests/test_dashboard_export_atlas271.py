"""ATLAS-271: acceptance test for conversation export in dashboard/js/chat.js.

Drives the real module through node (no reimplementation, no mocks) and checks
that the Markdown transcript is clean and unambiguous, that JSON round-trips,
and that embedded code fences cannot corrupt the document.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAT_JS = ROOT / "dashboard" / "js" / "chat.js"

NODE_SCRIPT = r"""
import {
  toMarkdownTranscript,
  toJSONTranscript,
  buildConversationExport,
  renderChatPlaygroundHTML,
} from __MODULE_URI__;

let checks = 0;
const ok = (label, cond, detail) => {
  if (!cond) throw new Error("FAILED: " + label + (detail ? " -> " + detail : ""));
  checks += 1;
};

const at = new Date("2026-12-11T23:57:00Z");
const convo = [
  { role: "user", content: "What does ATLAS stand for?" },
  { role: "assistant", content: "Atlas makes local inference legible.\nSecond line." },
  { role: "user", content: "Show me:\n\n```python\nprint('hi')\n```" },
  { role: "assistant", content: "Use `GGUF` files." },
];

// -- 1. Markdown transcript shape -------------------------------------------
const md = toMarkdownTranscript(convo, { model: "whisper-atlas-8b", exportedAt: at });
ok("md is a string", typeof md === "string");
ok("h1 title", md.startsWith("# Whisper ATLAS Conversation"));
ok("model recorded", md.includes("- **Model:** whisper-atlas-8b"));
ok("export time iso", md.includes("- **Exported:** 2026-12-11T23:57:00.000Z"));
ok("message count", md.includes("- **Messages:** 4"));
ok("user section", md.includes("## User"));
ok("assistant section", md.includes("## Assistant"));
ok("user count matches", (md.match(/^## User$/gm) || []).length === 2);
ok("assistant count matches", (md.match(/^## Assistant$/gm) || []).length === 2);
ok("body preserved", md.includes("Atlas makes local inference legible.\nSecond line."));
ok("inline code preserved", md.includes("`GGUF`"));
ok("ends with newline", md.endsWith("\n"));
ok("no triple blank lines", !/\n{3,}/.test(md));

// -- 2. Nested fences cannot break the structure ----------------------------
ok("nested fence lengthened to 4+", /^`{4,}$/m.test(md), md);
ok("inner triple fence kept intact", md.includes("```python\nprint('hi')\n```"));
// Structural invariant: every `## Role` section body opens and closes with the
// same backtick fence, so no message can bleed into the next section.
function sectionsWellFenced(doc) {
  const sections = doc.split(/\n---\n\n/).slice(1);
  if (!sections.length) return false;
  return sections.every((section) => {
    const body = section.split("\n").filter((line) => line.trim() !== "" && !line.startsWith("## "));
    if (body.length < 2) return false;
    const open = body[0].match(/^`{3,}/);
    return Boolean(open) && body[body.length - 1] === open[0];
  });
}
ok("every section body is fenced", sectionsWellFenced(md), md);
const longFences = md.match(/^`{4,}$/gm) || [];
ok("one auto-lengthened fence pair", longFences.length === 2, String(longFences.length));

// -- 3. Ordering is preserved ----------------------------------------------
const firstUser = md.indexOf("What does ATLAS stand for?");
const firstAsst = md.indexOf("Atlas makes local inference legible.");
ok("turn order preserved", firstUser > -1 && firstAsst > firstUser);
ok("second user after first assistant", md.indexOf("Show me:") > firstAsst);

// -- 4. Empty + typeless conversations -------------------------------------
const empty = toMarkdownTranscript([], { exportedAt: at });
ok("empty transcript still has header", empty.includes("# Whisper ATLAS Conversation"));
ok("empty transcript says so", empty.includes("_No messages were exchanged._"));
ok("empty count zero", empty.includes("- **Messages:** 0"));

const withSystem = toMarkdownTranscript([], { systemPrompt: "Be terse.", exportedAt: at });
ok("system prompt rendered", withSystem.includes("## System (prompt)") && withSystem.includes("Be terse."));

// -- 5. Whitespace / CRLF normalisation ------------------------------------
const messy = toMarkdownTranscript(
  [{ role: "user", content: "a\r\n\r\n\r\n\r\nb   \n" }],
  { exportedAt: at }
);
ok("CRLF normalised", !messy.includes("\r"));
ok("collapsed blank runs", !/\n{3,}/.test(messy));
ok("trailing spaces stripped", !/[ \t]+\n/.test(messy));

// -- 6. JSON transcript ----------------------------------------------------
const doc = toJSONTranscript(convo, { model: "whisper-atlas-8b", exportedAt: at, systemPrompt: "Be terse." });
ok("json format tag", doc.format === "atlas-conversation");
ok("json version", doc.version === 1);
ok("json count", doc.message_count === 4);
ok("json messages preserved", doc.messages.length === 4 && doc.messages[0].content === convo[0].content);
ok("json system prompt", doc.system_prompt === "Be terse.");
const reparsed = JSON.parse(JSON.stringify(doc));
ok("json round-trips", JSON.stringify(reparsed) === JSON.stringify(doc));
ok("json has no html", !JSON.stringify(doc).includes("<script"));

// -- 7. Export artefacts ---------------------------------------------------
const mdExport = buildConversationExport(convo, "markdown", { model: "whisper-atlas-8b", exportedAt: at });
ok("md filename", mdExport.filename === "atlas-conversation-20261211-235700.md", mdExport.filename);
ok("md mime", mdExport.mimeType.startsWith("text/markdown"));
ok("md content matches helper", mdExport.content === md);
ok("md byte count", mdExport.bytes === new TextEncoder().encode(mdExport.content).length);

const jsonExport = buildConversationExport(convo, "json", { exportedAt: at });
ok("json filename", jsonExport.filename === "atlas-conversation-20261211-235700.json");
ok("json mime", jsonExport.mimeType === "application/json");
ok("json export parses", JSON.parse(jsonExport.content).message_count === 4);
ok("json export indented", jsonExport.content.includes('\n  "format"'));

let threw = false;
try { buildConversationExport(convo, "exe", { exportedAt: at }); } catch { threw = true; }
ok("unknown format rejected", threw);

// -- 8. Playground exposes the export controls -----------------------------
const html = renderChatPlaygroundHTML([{ id: "m1", name: "Model One" }]);
ok("export md button", html.includes('id="chat-export-md"'));
ok("export json button", html.includes('id="chat-export-json"'));
ok("existing controls intact", html.includes('id="chat-send"') && html.includes('id="chat-input"'));

console.log("ATLAS-271 PASS: " + checks + " checks - clean Markdown transcript, JSON round-trip, fence-safe export.");
console.log("CHAT_EXPORT_OK");
"""


def main() -> int:
    if not CHAT_JS.exists():
        print(f"Missing {CHAT_JS}", file=sys.stderr)
        return 2
    script = NODE_SCRIPT.replace("__MODULE_URI__", repr(CHAT_JS.as_uri()))
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True,
    )
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return result.returncode or 1
    if "CHAT_EXPORT_OK" not in result.stdout:
        print("Missing pass token", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
