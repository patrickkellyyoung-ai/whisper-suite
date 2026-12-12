"""Tests for APEX-127: Streaming chat & model selector UI (ui/js/chat.js)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

CHAT_JS = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_apex\ui\js\chat.js")


def test_chat_js_exists_and_exports_controller_and_mount():
    assert CHAT_JS.is_file()
    src = CHAT_JS.read_text(encoding="utf-8")
    assert "export class ApexChatController" in src
    assert "export function mountChatUI" in src
    assert "/v1/models" in src
    assert "/v1/chat/completions" in src
    assert "parseSseLine" in src


def test_chat_js_runtime_behavior_in_node():
    node = shutil.which("node")
    assert node is not None, "node is required to execute ui/js/chat.js runtime tests"
    script = f"""
import {{ ApexChatController }} from {CHAT_JS.as_uri()!r};

const modelsPayload = {{
  data: [
    {{ id: "qwen2.5-0.5b", owned_by: "atlas", loaded: true }},
    {{ id: "gemma-4-26B-A4B", owned_by: "atlas", loaded: false }}
  ]
}};

const sseChunks = [
  'data: {{"choices":[{{"delta":{{"content":"Hello "}}}}]}}\\n\\n',
  'data: {{"choices":[{{"delta":{{"content":"APEX!"}}}}]}}\\n\\n',
  'data: [DONE]\\n\\n'
];

const mockFetch = async (url, init) => {{
  if (url.endsWith("/v1/models")) {{
    return {{ ok: true, status: 200, json: async () => modelsPayload }};
  }}
  if (url.endsWith("/v1/chat/completions")) {{
    const body = JSON.parse(init.body);
    if (body.model !== "gemma-4-26B-A4B") throw new Error("wrong model: " + body.model);
    if (!body.messages[0].content.includes("[Attachment: notes.txt")) throw new Error("missing attachment");
    let idx = 0;
    const enc = new TextEncoder();
    return {{
      ok: true,
      status: 200,
      body: {{
        getReader: () => ({{
          read: async () => idx < sseChunks.length
            ? {{ value: enc.encode(sseChunks[idx++]), done: false }}
            : {{ value: undefined, done: true }}
        }})
      }}
    }};
  }}
  return {{ ok: false, status: 404, text: async () => "not found" }};
}};

const events = [];
const ctrl = new ApexChatController({{ apiBase: "http://127.0.0.1:11435", fetchImpl: mockFetch, onUpdate: (e) => events.push(e.type) }});
const ms = await ctrl.loadModels();
if (ms.length !== 2) throw new Error("expected 2 models");
ctrl.selectModel("gemma-4-26B-A4B");
ctrl.addAttachment("notes.txt", "hello world");
const reply = await ctrl.sendMessage("Test streaming");
if (reply.content !== "Hello APEX!") throw new Error("bad reply: " + reply.content);
if (!events.includes("delta") || !events.includes("done")) throw new Error("missing stream events");
console.log("APEX_127_CHAT_OK");
"""
    r = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "APEX_127_CHAT_OK" in r.stdout
