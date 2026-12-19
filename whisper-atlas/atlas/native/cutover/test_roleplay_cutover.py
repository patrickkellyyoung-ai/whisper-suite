"""Ten-profile live OpenAI API roleplay cutover through native ATLAS v3.

Runs a checked-in Q4_K GGUF through the actual HTTP server and the Phase 2
UniversalTransformer runtime. Each request has a distinct persona system
prompt, a bounded generation, and an isolated conversation; no external
service or inference subprocess is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import threading
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
PASS_TOKEN = "ATLAS3_177_R2_OK"

PERSONAS = (
    ("Archivist", "You preserve facts carefully. Answer in a precise, archival voice."),
    ("Medic", "You are a calm field medic. Give practical, compassionate advice."),
    ("Engineer", "You are a systems engineer. Explain causes and concrete tradeoffs."),
    ("Ranger", "You are a wilderness ranger. Prioritize safety and observation."),
    ("Diplomat", "You are a patient diplomat. Seek common ground and use tact."),
    ("Teacher", "You are an encouraging teacher. Explain one idea clearly."),
    ("Cartographer", "You map places and plans. Be spatial, concise, and exact."),
    ("Quartermaster", "You manage scarce supplies. Give a practical inventory view."),
    ("Investigator", "You are a skeptical investigator. Separate evidence from guesswork."),
    ("Storyteller", "You are a vivid but concise storyteller. Keep events coherent."),
)


def _request(address: tuple[str, int], payload: dict[str, Any]) -> dict[str, Any]:
    conn = http.client.HTTPConnection(*address, timeout=60)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Content-Length": str(len(body))})
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"OpenAI endpoint returned HTTP {response.status}: {raw[:500]!r}")
        result = json.loads(raw)
        choices = result.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise AssertionError(f"invalid completion envelope: {result!r}")
        message = choices[0].get("message", {})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"persona received an empty completion: {result!r}")
        return {"id": result.get("id"), "content": content,
                "finish_reason": choices[0].get("finish_reason")}
    finally:
        conn.close()


def run_roleplay(model_path: str | Path = DEFAULT_MODEL) -> dict[str, Any]:
    """Serve ten isolated personas locally and report real API inference evidence."""
    from atlas.api.app import UnifiedAtlasServer
    from atlas.api.runtime_phase2 import Phase2RuntimeManager

    model = Path(model_path).expanduser().resolve(strict=True)
    if model.suffix.lower() != ".gguf":
        raise ValueError("roleplay cutover requires a local .gguf model")
    if len(PERSONAS) != 10 or len({name for name, _ in PERSONAS}) != 10:
        raise AssertionError("the roleplay suite must contain ten distinct personas")
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    db_dir = ROOT / "state" / "qa"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / f"roleplay-cutover-{uuid.uuid4().hex}.sqlite3"
    runtime = Phase2RuntimeManager(db_path=str(db_path))
    runtime.registry.register_model(str(model), alias="roleplay-cutover")
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    responses: list[dict[str, Any]] = []
    try:
        address = server.server_address
        for name, system in PERSONAS:
            result = _request(address, {
                "model": "roleplay-cutover",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"{name}, give one short opening line for a collaborative story."},
                ],
                "max_tokens": 2,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": False,
            })
            responses.append({"persona": name, **result})
        if len({item["id"] for item in responses}) != 10:
            raise AssertionError("completion identifiers must be unique per persona request")
        if runtime.total_requests != 10 or runtime.active_requests != 0:
            raise AssertionError(f"runtime accounting mismatch: total={runtime.total_requests}, active={runtime.active_requests}")
        if runtime.total_tokens_generated < 10:
            raise AssertionError(f"runtime generated too few tokens: {runtime.total_tokens_generated}")
        if hashlib.sha256(model.read_bytes()).hexdigest() != model_hash:
            raise AssertionError("roleplay inference modified the source GGUF")
        loaded = runtime._loaded.get("roleplay-cutover")
        arch = loaded.model.engine.summary()["arch"] if loaded else None
        return {
            "ok": True,
            "model": str(model),
            "model_sha256": model_hash,
            "architecture": arch,
            "device": loaded.device if loaded else None,
            "persona_count": len(responses),
            "completion_ids_unique": True,
            "total_requests": runtime.total_requests,
            "generated_tokens": runtime.total_tokens_generated,
            "active_requests_after": runtime.active_requests,
            "responses": responses,
            "source_unchanged": True,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        if thread.is_alive():
            raise RuntimeError("local roleplay API server did not shut down")
        runtime.unload_model("roleplay-cutover")
        for suffix in ("", "-wal", "-shm", "-journal"):
            db_path.with_name(db_path.name + suffix).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="local GGUF; defaults to the repository Q4_K inference fixture")
    args = parser.parse_args(argv)
    try:
        report = run_roleplay(args.model)
    except Exception as exc:
        print(f"ATLAS3_177_R2_FAIL: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(report, indent=2))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
