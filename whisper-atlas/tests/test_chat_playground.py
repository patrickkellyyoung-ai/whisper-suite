"""Executable test for ATLAS-258 (dashboard/js/chat.js)."""

import http.server
import json
import subprocess
import sys
import threading


class _SSEHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for tok in ["Hello", " from", " ATLAS", "!"]:
            chunk = json.dumps({"choices": [{"delta": {"content": tok}}]})
            self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        node_script = f"""
import {{ buildChatPayload, streamChatCompletion, renderChatPlaygroundHTML }} from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/chat.js";
import assert from "node:assert/strict";

const payload = buildChatPayload({{
  model: "qwen2-0.5b",
  systemPrompt: "Be concise.",
  messages: [{{ role: "user", content: "Hi" }}],
  temperature: 0.5,
  topP: 0.95,
  topK: 32,
  maxTokens: 128,
}});
assert.equal(payload.model, "qwen2-0.5b");
assert.equal(payload.messages.length, 2);
assert.equal(payload.stream, true);

const tokens = [];
const full = await streamChatCompletion("http://127.0.0.1:{port}", payload, {{
  onToken: (tok) => tokens.push(tok),
}});
assert.equal(full, "Hello from ATLAS!");
assert.deepEqual(tokens, ["Hello", " from", " ATLAS", "!"]);

const html = renderChatPlaygroundHTML([{{ id: "qwen2-0.5b", name: "Qwen2 0.5B" }}]);
assert.ok(html.includes("chat-stop"));
assert.ok(html.includes("chat-temp"));
console.log("ATLAS-258 PASS: chat.js streamed real SSE tokens and rendered controls");
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
        )
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
