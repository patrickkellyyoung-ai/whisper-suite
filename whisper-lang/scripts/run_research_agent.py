"""Standalone host for the actual Whisper research-agent example and local AI transport.

No-argument execution runs hermetic acceptance tests, not fabricated inference.
Live use requires --database, --endpoint and --question. The endpoint must be
loopback; no external provider, hidden API key or offline inference fallback is
used. Tests explicitly use the existing scripted MockProvider or a local HTTP
fixture. Decorator declarations are applied here, not falsely attributed to the
core frontend. The Whisper functions themselves perform the persistent writes.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.agent_dsl import AgentTurn, WhisperAgent
from whisper_lang.ai.ask_runtime import AskRuntime
from whisper_lang.ai.tool_decorator import tool
from whisper_lang.ai.tool_schema import FunctionSignature, parse_signatures, validate_arguments
from whisper_lang.frontend.parser import parse_program
from whisper_lang.stdlib.kv_lib import KVStore
from whisper_lang.vm.interpreter import WhisperInterpreter

EXAMPLE = ROOT / "examples" / "research_agent.wh"
_DECLARATION = re.compile(r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_POLICY = (
    "You are a local research-note assistant. Use remember_note to persist notes and "
    "recall_note to retrieve them. All keys must start with research: and have a suffix. "
    "Return exactly one JSON object: {\"tool\":\"name\",\"args\":{...}} or "
    "{\"final\":\"nonempty answer\"}. Report actual tool results; do not invent stored notes."
)


class ResearchAgentError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _load_source() -> tuple[WhisperInterpreter, dict[str, FunctionSignature]]:
    source = EXAMPLE.read_text(encoding="utf-8")
    cleaned, decorated = [], set()
    pending = False
    for line in source.splitlines():
        text = line.strip()
        if text == "@tool":
            if pending or line != text:
                raise ResearchAgentError("INVALID_DECORATOR", "@tool must precede one top-level function")
            pending = True
            cleaned.append("")
            continue
        if pending and text and not text.startswith("#"):
            match = _DECLARATION.match(text)
            if match is None:
                raise ResearchAgentError("INVALID_DECORATOR", "@tool must precede a function declaration")
            decorated.add(match.group(1))
            pending = False
        cleaned.append(line)
    if pending or decorated != {"remember_note", "recall_note"}:
        raise ResearchAgentError("INVALID_DECORATOR", "example must declare both research-note tools")
    module = parse_program("\n".join(cleaned))
    names = [function.name for function in module.functions]
    if len(set(names)) != len(names):
        raise ResearchAgentError("INVALID_SOURCE", "duplicate Whisper function declarations")
    signatures = {signature.name: signature for signature in parse_signatures(source)
                  if signature.name in decorated}
    if set(signatures) != decorated:
        raise ResearchAgentError("INVALID_SOURCE", "decorated tool signatures could not be parsed")
    return WhisperInterpreter(module), signatures


def _expose(interpreter: WhisperInterpreter, signature: FunctionSignature):
    def invoke(**arguments):
        problems = validate_arguments(signature, arguments)
        if problems:
            raise ResearchAgentError("INVALID_ARGUMENTS", "; ".join(problems))
        key = arguments["key"]
        if not key.startswith("research:") or len(key) == len("research:"):
            raise ResearchAgentError("INVALID_NAMESPACE", "note keys must use research: plus a suffix")
        values = [arguments.get(parameter.name, parameter.default) for parameter in signature.params]
        result = interpreter.call(signature.name, values)
        if not isinstance(result, str):
            raise ResearchAgentError("MISSING_NOTE", "tool did not return a string; the note may not exist")
        return result

    types = {"string": str, "integer": int, "number": float, "boolean": bool}
    parameters = []
    for parameter in signature.params:
        kind = parameter.schema().get("type")
        if kind not in types:
            raise ResearchAgentError("INVALID_SOURCE", "example tools require scalar parameter schemas")
        parameters.append(inspect.Parameter(
            parameter.name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=types[kind],
            default=inspect.Parameter.empty if parameter.required else parameter.default))
    setattr(invoke, "__signature__", inspect.Signature(parameters))
    setattr(invoke, "__name__", signature.name)
    return tool(name=signature.name, description=signature.description)(invoke)


def run_research(database: Path | str, question: str, runtime: AskRuntime, *, max_steps: int = 8) -> str:
    if not isinstance(question, str) or not question.strip() or len(question) > 4096:
        raise ResearchAgentError("INVALID_INPUT", "question must contain 1-4096 nonblank characters")
    if type(max_steps) is not int or not 1 <= max_steps <= 32:
        raise ResearchAgentError("INVALID_INPUT", "max_steps must be from 1 to 32")
    interpreter, signatures = _load_source()
    path = Path(database).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with KVStore(path) as memory:
        interpreter.globals["memory"] = memory
        tools = {name: _expose(interpreter, signature) for name, signature in signatures.items()}
        schemas = [getattr(function, "__whisper_tool__") for function in tools.values()]

        def model(history: list[AgentTurn]) -> dict:
            prompt = json.dumps({"policy": _POLICY, "tools": schemas,
                                 "history": [{"role": turn.role, "content": turn.content,
                                              "tool_name": turn.tool_name} for turn in history]},
                                ensure_ascii=False, allow_nan=False)
            response = runtime.ask(prompt, max_tokens=512)
            if not response.ok:
                raise ResearchAgentError("MODEL_FAILED", response.error or "AI provider reported failure")
            if len(response.text) > 262144:
                raise ResearchAgentError("INVALID_MODEL_RESPONSE", "model response exceeds 262144 characters")
            try:
                step = json.loads(response.text)
            except json.JSONDecodeError as error:
                raise ResearchAgentError("INVALID_MODEL_RESPONSE", "model must return one JSON object") from error
            if not isinstance(step, dict):
                raise ResearchAgentError("INVALID_MODEL_RESPONSE", "model must return one JSON object")
            if set(step) == {"final"} and isinstance(step["final"], str) and step["final"].strip():
                return step
            if (set(step) == {"tool", "args"} and isinstance(step["tool"], str)
                    and isinstance(step["args"], dict)):
                if step["tool"] not in tools:
                    raise ResearchAgentError("UNKNOWN_TOOL", "model requested an unregistered tool")
                return step
            raise ResearchAgentError("INVALID_MODEL_RESPONSE", "invalid final/tool-call schema")

        agent = WhisperAgent("ResearchNotes", _POLICY, model, max_steps=max_steps)
        for name, function in tools.items():
            agent.register_tool(name, function)
        return interpreter.call("main", [agent, question])


def local_endpoint(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username is not None or parsed.password is not None or parsed.fragment):
        raise ResearchAgentError("INVALID_ENDPOINT", "use a loopback HTTP(S) endpoint without credentials/fragment")
    return value


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise ResearchAgentError("REDIRECT_REFUSED", "local AI redirects are refused")


def local_runtime(endpoint: str, model: str = "whisper-default") -> AskRuntime:
    endpoint = local_endpoint(endpoint)
    opener = build_opener(ProxyHandler({}), _NoRedirects())

    def handler(prompt, options):
        payload = json.dumps({"prompt": prompt, "model": model, **options},
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(endpoint, payload, {"Content-Type": "application/json"}, method="POST")
        with opener.open(request, timeout=10) as response:
            raw = response.read(262145)
        if len(raw) > 262144:
            raise ResearchAgentError("MODEL_RESPONSE_TOO_LARGE", "local response exceeds 256 KiB")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise ResearchAgentError("INVALID_MODEL_RESPONSE", "local response must contain string text")
        return data["text"]

    return AskRuntime(handler=handler, model=model)


def smoke() -> int:
    import pytest

    before = hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    result = pytest.main([str(ROOT / "tests" / "v03" / "test_whisp_469_research_agent.py"), "-q", "-s"])
    after = hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()
    if before != after:
        raise ResearchAgentError("SOURCE_CHANGED", "Whisper source changed during acceptance execution")
    if result == 0:
        print(f"TESTED_SOURCE path={EXAMPLE} sha256={after}")
        print("WHISP_469_OK")
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--database")
    parser.add_argument("--endpoint")
    parser.add_argument("--question")
    parser.add_argument("--model", default="whisper-default")
    parser.add_argument("--max-steps", type=int, default=8)
    options = parser.parse_args(argv)
    if options.smoke or not argv:
        return smoke()
    if not all((options.database, options.endpoint, options.question)):
        parser.error("live use requires --database, --endpoint and --question")
    runtime = local_runtime(options.endpoint, model=options.model)
    answer = run_research(options.database, options.question, runtime, max_steps=options.max_steps)
    print(json.dumps({"answer": answer, "provider": "local", "model": options.model}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
