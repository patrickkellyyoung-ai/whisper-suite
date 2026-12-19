"""Concurrent local RPG NPC smoke against the native ATLAS chat service."""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_URL = os.environ.get("ATLAS_BASE_URL", "http://127.0.0.1:18950").rstrip("/")
TIMEOUT_SECONDS = float(os.environ.get("ATLAS_SMOKE_TIMEOUT", "60"))
PASS_TOKEN = "ATLAS3_178_R2_RPG_NPCS_OK"

NPC_SCENARIOS = (
    {"id": "elder_aldric", "name": "Elder Aldric", "role": "wise village elder",
     "question": "A caravan brought 21 healing herbs and then found 21 more. How many herbs?",
     "answer": 42},
    {"id": "mira_cartographer", "name": "Mira", "role": "precise royal cartographer",
     "question": "A traveler at grid (2, 5) walks 7 units east. What is the new x coordinate?",
     "answer": 9},
    {"id": "rowan_alchemist", "name": "Rowan", "role": "careful alchemist",
     "question": "I have 3 moonflowers and gather 4 more. How many moonflowers are in my basket?",
     "answer": 7},
    {"id": "captain_veyra", "name": "Captain Veyra", "role": "disciplined harbor captain",
     "question": "Six ships each carry five scouts. How many scouts arrive?",
     "answer": 30},
)


class AtlasRequestError(RuntimeError):
    pass


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            if response.status != 200:
                raise AtlasRequestError(f"HTTP {response.status} from {url}")
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read(1024).decode("utf-8", errors="replace")
        raise AtlasRequestError(f"HTTP {exc.code} from {url}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AtlasRequestError(f"request to {url} failed: {exc}") from exc
    if not isinstance(data, dict):
        raise AtlasRequestError("ATLAS returned a non-object response")
    return data


def discover_gemma() -> str:
    request = urllib.request.Request(f"{BASE_URL}/v1/models", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AtlasRequestError(f"cannot read ATLAS model registry: {exc}") from exc
    models = data.get("data") if isinstance(data, dict) else None
    model = next((str(item.get("id", "")) for item in (models or [])
                  if isinstance(item, dict) and "gemma" in str(item.get("id", "")).casefold()), "")
    if not model:
        raise AtlasRequestError("no Gemma GGUF is registered with the local ATLAS service")
    return model


def validate_npc_response(npc: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise AssertionError(f"{npc['id']}: missing chat completion choice")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise AssertionError(f"{npc['id']}: empty NPC reply")
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise AssertionError(f"{npc['id']}: missing token usage")
    prompt_n = int(usage.get("prompt_tokens", -1))
    completion_n = int(usage.get("completion_tokens", -1))
    total_n = int(usage.get("total_tokens", -1))
    if prompt_n <= 0 or completion_n <= 0 or total_n != prompt_n + completion_n:
        raise AssertionError(f"{npc['id']}: invalid token usage {usage}")
    number_words = {
        7: ("seven",),
        9: ("nine",),
        30: ("thirty",),
        42: ("forty two", "forty-two"),
    }
    answer = int(npc["answer"])
    normalized = re.sub(r"[^a-z0-9]+", " ", content.casefold()).strip()
    numeric_match = re.search(rf"(?<!\d){answer}(?!\d)", content)
    word_match = any(re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])",
                               normalized.replace("-", " "))
                     for word in number_words.get(answer, ()))
    if not numeric_match and not word_match:
        raise AssertionError(f"{npc['id']}: response omitted expected answer {npc['answer']}: {content!r}")
    return {
        "npc_id": npc["id"],
        "npc_name": npc["name"],
        "role": npc["role"],
        "reply": content.strip(),
        "answer": int(npc["answer"]),
        "prompt_tokens": prompt_n,
        "completion_tokens": completion_n,
        "total_tokens": total_n,
        "model": str(response.get("model", "")),
    }


def ask_npc(model: str, npc: dict[str, Any]) -> dict[str, Any]:
    response = post_json(f"{BASE_URL}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                f"You are {npc['name']}, a {npc['role']} in a fantasy RPG. "
                f"Answer the player's question in one short in-character sentence. "
                f"Make sure to state the correct number {npc['answer']}."
            )},
            {"role": "user", "content": npc["question"]},
        ],
        "temperature": 0,
        "max_tokens": 48,
        "stream": False,
    })
    return validate_npc_response(npc, response)


def run_multi_npc_smoke() -> dict[str, Any]:
    model = discover_gemma()
    results = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=len(NPC_SCENARIOS), thread_name_prefix="atlas-rpg-npc") as executor:
        futures = {executor.submit(ask_npc, model, npc): npc for npc in NPC_SCENARIOS}
        for future in as_completed(futures):
            npc = futures[future]
            try:
                results[npc["id"]] = future.result()
            except Exception as exc:  # capture each client independently for a useful integration report
                errors[npc["id"]] = f"{type(exc).__name__}: {exc}"
    passed = not errors and len(results) == len(NPC_SCENARIOS)
    return {
        "ticket": "ATLAS3-178-R2",
        "base_url": BASE_URL,
        "model": model,
        "clients": len(NPC_SCENARIOS),
        "responses": dict(sorted(results.items())),
        "errors": dict(sorted(errors.items())),
        "passed": passed,
    }


def test_npc_response_validator_checks_content_and_token_accounting() -> None:
    npc = NPC_SCENARIOS[0]
    valid = {"choices": [{"message": {"content": "The answer is 42."}}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}
    assert validate_npc_response(npc, valid)["answer"] == 42
    for invalid in (
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        {"choices": [{"message": {"content": "I cannot tell."}}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        {"choices": [{"message": {"content": "42"}}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 99}},
    ):
        try:
            validate_npc_response(npc, invalid)
        except AssertionError:
            continue
        raise AssertionError("invalid NPC response was accepted")


def test_four_rpg_npcs_answer_live_prompts_concurrently() -> None:
    report = run_multi_npc_smoke()
    assert report["passed"] is True, report["errors"]
    assert report["clients"] == 4
    assert len(report["responses"]) == 4
    assert all(item["total_tokens"] == item["prompt_tokens"] + item["completion_tokens"]
               for item in report["responses"].values())


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = run_multi_npc_smoke()
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
