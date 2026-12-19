"""WHISP-521: execute generated JSON and streaming SSE helpers under Node."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_fetch import (
    JS_FETCH_RUNTIME, emit_js_fetch_json, emit_js_sse_consumer,
    emit_js_sse_stream, emit_js_fetch_runtime,
)

PASS_TOKEN = "WHISP-521 PASS"


def test_codegen_builds_valid_checked_fetch_and_sse_expressions() -> None:
    json_call = emit_js_fetch_json('"/api/items"', method="post", body_expr="payload")
    assert json_call == 'whisperFetchJson("/api/items", { ...({}), method: "POST", body: payload })'
    assert "whisperFetchSse" in emit_js_sse_stream('"/api/events"')
    consumer = emit_js_sse_consumer('"/api/events"', "onEvent", function_name="readEvents")
    assert "async function readEvents()" in consumer and "for await" in consumer
    with pytest.raises(ValueError, match="method"):
        emit_js_fetch_json('"/x"', method="GET /evil")
    with pytest.raises(ValueError, match="identifier"):
        emit_js_sse_consumer('"/x"', "fn", function_name="bad-name")


def test_fetch_json_and_sse_parse_split_utf8_multiline_and_errors() -> None:
    node = shutil.which("node")
    assert node is not None, "Node.js is required for the JS runtime acceptance test"
    consumer = emit_js_sse_consumer(
        '"/events"', "async event => { collected.push(event); }", function_name="readEvents"
    )
    script = r'''
const assert = require("node:assert/strict");
let observedOptions;
let released = false;
const collected = [];
global.fetch = async (url, options = {}) => {
  if (url === "/json") return new Response(JSON.stringify({ok:true, count:3}), {
    headers: {"content-type":"application/json"}
  });
  if (url === "/echo") {
    observedOptions = options;
    return new Response(JSON.stringify(JSON.parse(options.body)), {
      headers: {"content-type":"application/json"}
    });
  }
  if (url === "/bad-json") return new Response("{bad", {headers:{"content-type":"application/json"}});
  if (url === "/failure") return new Response("quota exceeded", {status:429});
  if (url === "/wrong-type") return new Response("no events", {headers:{"content-type":"text/plain"}});
  if (url === "/events") {
    const bytes = new TextEncoder().encode(
      "data: {\"text\":\"hé\"}\r\nid: 7\r\n\r\nevent: update\r\ndata: line 1\r\ndata: line 2\r\nretry: 2500\r\n\r\n: heartbeat\r\n\r\ndata: tail"
    );
    const marker = bytes.indexOf(0xc3) + 1; // split the UTF-8 encoding of é
    return new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(bytes.slice(0, marker));
        controller.enqueue(bytes.slice(marker, marker + 2)); // split CRLF as well
        controller.enqueue(bytes.slice(marker + 2));
        controller.close();
      },
      cancel() { released = true; }
    }), {headers:{"content-type":"text/event-stream; charset=utf-8"}});
  }
  throw new Error(`unexpected URL ${url}`);
};

(async () => {
  const json = await whisperFetchJson("/json");
  assert.deepEqual(json, {ok:true, count:3});
  const echoed = await whisperFetchJson("/echo", {method:"POST", body:{value:42}});
  assert.deepEqual(echoed, {value:42});
  assert.equal(observedOptions.headers.get("content-type"), "application/json");
  assert.equal(observedOptions.method, "POST");

  await readEvents();
  assert.equal(collected.length, 3);
  assert.deepEqual(collected[0], {data:"{\"text\":\"hé\"}", event:"message", id:"7"});
  assert.deepEqual(collected[1], {data:"line 1\nline 2", event:"update", id:"7", retry:2500});
  assert.deepEqual(collected[2], {data:"tail", event:"message", id:"7"});

  await assert.rejects(whisperFetchJson("/failure"), e =>
    e instanceof WhisperFetchError && e.code === "HTTP_ERROR" && e.status === 429 && e.body === "quota exceeded");
  await assert.rejects(whisperFetchJson("/bad-json"), e => e.code === "INVALID_JSON");
  await assert.rejects(async () => {
    for await (const _event of whisperFetchSse("/wrong-type")) {}
  }, e => e.code === "INVALID_CONTENT_TYPE");
  console.log("NODE_WHISP_FETCH_OK");
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
    proc = subprocess.run([node, "-e", emit_js_fetch_runtime() + "\n" + consumer + "\n" + script],
                          capture_output=True, text=True, encoding="utf-8", timeout=10)
    assert proc.returncode == 0, proc.stderr
    assert "NODE_WHISP_FETCH_OK" in proc.stdout


def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != 0:
        raise SystemExit(int(result))
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
