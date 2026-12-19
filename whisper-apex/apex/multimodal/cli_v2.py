"""APEX v2.0 command line interface: chat, run, mcp, doctor (APEX2-109-R2).

Usage:
    apex chat "hello" --model qwen2.5-7b --system "be brief"
    apex run "summarise README.md" --max-steps 8 --json
    apex mcp --list
    apex mcp --call read_file --args '{"path": "README.md"}'
    apex doctor --port 18950 --model C:/models/qwen.gguf --json

All server access goes through a ``Transport`` with ``get(path)`` and
``post(path, payload)``. The default ``HttpTransport`` talks to the local
ATLAS server over HTTP; tests inject a fake transport. Exit codes:
0 success, 1 command ran but the server/diagnostic reported a problem,
2 usage or transport error.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, TextIO

DEFAULT_PORT = 18950
DEFAULT_MODEL = "atlas-local"
CLIENT_NAME = "apex-cli/2.0"
HEALTHY_STATUSES = frozenset({"ok", "healthy", "ready"})

CHAT_PATH = "/v1/chat/completions"
RUN_PATH = "/v1/apex/run"
MCP_TOOLS_PATH = "/v1/mcp/tools"
MCP_CALL_PATH = "/v1/mcp/call"
HEALTH_PATH = "/v1/atlas/health"


class CliError(Exception):
    """Usage or input error detected after argument parsing."""


class TransportError(Exception):
    """The ATLAS server could not be reached or returned an invalid body."""


class HttpTransport:
    """Minimal JSON-over-HTTP transport for the local ATLAS server."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def base_url(self) -> str:
        return self._base

    def _request(self, method: str, path: str, payload: Optional[Mapping[str, Any]] = None) -> Any:
        url = self._base + path
        data = None
        headers = {"Accept": "application/json", "User-Agent": CLIENT_NAME}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise TransportError(f"HTTP {exc.code} from {path}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise TransportError(f"cannot reach ATLAS server at {self._base}: {exc}") from exc
        if not body.strip():
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise TransportError(f"server returned non-JSON body from {path}") from exc

    def get(self, path: str) -> Any:
        return self._request("GET", path)

    def post(self, path: str, payload: Mapping[str, Any]) -> Any:
        return self._request("POST", path, payload)


def build_chat_payload(prompt: str, model: str = DEFAULT_MODEL,
                       system: Optional[str] = None) -> dict:
    """Build the chat-completions body sent to ATLAS."""
    if not prompt.strip():
        raise CliError("prompt must not be empty")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return {"model": model, "messages": messages, "stream": False}


def extract_text(response: Any) -> str:
    """Pull assistant text out of either a simple or OpenAI-shaped reply."""
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        content = response.get("content")
        if isinstance(content, str):
            return content
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            message = choices[0].get("message")
            if isinstance(message, Mapping) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(choices[0].get("text"), str):
                return choices[0]["text"]
    raise CliError("unexpected chat response shape from server")


def default_port() -> int:
    raw = os.environ.get("WHISPER_ATLAS_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
        except ValueError:
            return DEFAULT_PORT
        if 1 <= port <= 65535:
            return port
    return DEFAULT_PORT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apex",
        description="Whisper APEX v2.0 Studio command line interface",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_chat = sub.add_parser("chat", help="send a prompt to the active model")
    p_chat.add_argument("prompt", nargs="+", help="user prompt text")
    p_chat.add_argument("--model", default=DEFAULT_MODEL, help="model id")
    p_chat.add_argument("--system", default=None, help="optional system prompt")
    p_chat.add_argument("--port", type=int, default=default_port(), help="ATLAS server port")
    p_chat.add_argument("--json", action="store_true", help="print the raw JSON response")

    p_run = sub.add_parser("run", help="run an agent task through APEX")
    p_run.add_argument("task", nargs="+", help="task description")
    p_run.add_argument("--model", default=DEFAULT_MODEL, help="model id")
    p_run.add_argument("--max-steps", type=int, default=8, help="maximum agent steps")
    p_run.add_argument("--port", type=int, default=default_port(), help="ATLAS server port")
    p_run.add_argument("--json", action="store_true", help="print the raw JSON response")

    p_mcp = sub.add_parser("mcp", help="list or call MCP tools")
    group = p_mcp.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list available tools (default)")
    group.add_argument("--call", metavar="TOOL", default=None, help="call a tool by name")
    p_mcp.add_argument("--args", dest="tool_args", default="{}", help="JSON object of tool arguments")
    p_mcp.add_argument("--port", type=int, default=default_port(), help="ATLAS server port")
    p_mcp.add_argument("--json", action="store_true", help="print the raw JSON response")

    p_doc = sub.add_parser("doctor", help="check the local ATLAS setup")
    p_doc.add_argument("--port", type=int, default=default_port(), help="ATLAS server port")
    p_doc.add_argument("--model", default=None, help="optional GGUF model path to verify")
    p_doc.add_argument("--json", action="store_true", help="print diagnostics as JSON")

    for p in (p_chat, p_run, p_mcp, p_doc):
        p.add_argument("--host", default="127.0.0.1", help=argparse.SUPPRESS)
    return parser


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise CliError(f"port must be in [1, 65535], got {port!r}")
    return port


class ApexCLI:
    """Executes parsed subcommands against an injected transport."""

    def __init__(self, transport_factory: Callable[[str], Any], out: TextIO, err: TextIO) -> None:
        self._factory = transport_factory
        self.out = out
        self.err = err

    def _transport(self, args: argparse.Namespace) -> Any:
        port = _validate_port(args.port)
        return self._factory(f"http://{args.host}:{port}")

    def dispatch(self, args: argparse.Namespace) -> int:
        handlers = {
            "chat": self.cmd_chat,
            "run": self.cmd_run,
            "mcp": self.cmd_mcp,
            "doctor": self.cmd_doctor,
        }
        try:
            return handlers[args.command](args)
        except CliError as exc:
            print(f"apex: error: {exc}", file=self.err)
            return 2
        except TransportError as exc:
            print(f"apex: error: {exc}", file=self.err)
            return 2

    # ---- chat -----------------------------------------------------------

    def cmd_chat(self, args: argparse.Namespace) -> int:
        payload = build_chat_payload(" ".join(args.prompt), args.model, args.system)
        response = self._transport(args).post(CHAT_PATH, payload)
        if args.json:
            print(json.dumps(response, ensure_ascii=False, indent=2), file=self.out)
            return 0
        print(extract_text(response), file=self.out)
        return 0

    # ---- run ------------------------------------------------------------

    def cmd_run(self, args: argparse.Namespace) -> int:
        task = " ".join(args.task).strip()
        if not task:
            raise CliError("task must not be empty")
        if args.max_steps < 1:
            raise CliError("max_steps must be >= 1")
        payload = {"task": task, "model": args.model, "max_steps": args.max_steps}
        response = self._transport(args).post(RUN_PATH, payload)
        if not isinstance(response, Mapping):
            raise CliError("unexpected run response shape from server")
        if args.json:
            print(json.dumps(response, ensure_ascii=False, indent=2), file=self.out)
            return 0 if response.get("ok", True) is not False else 1
        if response.get("ok") is False:
            print(f"apex: run failed: {response.get('error', 'unknown error')}", file=self.err)
            return 1
        steps = response.get("steps")
        if isinstance(steps, list):
            for i, step in enumerate(steps, 1):
                print(f"[{i}] {step}", file=self.out)
        result = response.get("result", "")
        print(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False), file=self.out)
        return 0

    # ---- mcp ------------------------------------------------------------

    def cmd_mcp(self, args: argparse.Namespace) -> int:
        transport = self._transport(args)
        if args.call is None:
            response = transport.get(MCP_TOOLS_PATH)
            tools = response.get("tools") if isinstance(response, Mapping) else response
            if not isinstance(tools, list):
                raise CliError("unexpected MCP tools response shape from server")
            if args.json:
                print(json.dumps(response, ensure_ascii=False, indent=2), file=self.out)
                return 0
            if not tools:
                print("no MCP tools available", file=self.out)
                return 0
            for tool in tools:
                if isinstance(tool, Mapping):
                    name = str(tool.get("name", ""))
                    desc = str(tool.get("description", ""))
                    print(f"{name}: {desc}" if desc else name, file=self.out)
                else:
                    print(str(tool), file=self.out)
            return 0

        tool = args.call.strip()
        if not tool:
            raise CliError("tool name must not be empty")
        try:
            call_args = json.loads(args.tool_args)
        except json.JSONDecodeError as exc:
            raise CliError(f"--args must be valid JSON: {exc}") from exc
        if not isinstance(call_args, dict):
            raise CliError("--args must be a JSON object")
        response = transport.post(MCP_CALL_PATH, {"tool": tool, "arguments": call_args})
        if args.json:
            print(json.dumps(response, ensure_ascii=False, indent=2), file=self.out)
        elif isinstance(response, Mapping) and (response.get("ok") is False or response.get("error")):
            print(f"apex: mcp call failed: {response.get('error', 'unknown error')}", file=self.err)
            return 1
        elif isinstance(response, Mapping) and "result" in response:
            result = response["result"]
            print(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False), file=self.out)
        else:
            print(json.dumps(response, ensure_ascii=False), file=self.out)
        failed = isinstance(response, Mapping) and (response.get("ok") is False or bool(response.get("error")))
        return 1 if failed else 0

    # ---- doctor ---------------------------------------------------------

    def _doctor_checks(self, transport: Any, model_path: Optional[str]) -> list:
        checks = []
        py_ok = sys.version_info >= (3, 10)
        checks.append({
            "name": "python",
            "status": "ok" if py_ok else "fail",
            "detail": f"{platform.python_version()} (need >= 3.10)",
        })
        try:
            body = transport.get(HEALTH_PATH)
            if isinstance(body, Mapping) and str(body.get("status", "")).lower() in HEALTHY_STATUSES:
                detail = f"status={body.get('status')}"
                if body.get("model"):
                    detail += f" model={body['model']}"
                if body.get("port"):
                    detail += f" port={body['port']}"
                checks.append({"name": "atlas_health", "status": "ok", "detail": detail})
            else:
                checks.append({
                    "name": "atlas_health",
                    "status": "warn",
                    "detail": f"unexpected payload: {body!r}"[:160],
                })
        except TransportError as exc:
            checks.append({"name": "atlas_health", "status": "fail", "detail": str(exc)})

        if model_path:
            p = Path(model_path)
            if p.is_file() and p.stat().st_size > 0:
                checks.append({
                    "name": "model_file",
                    "status": "ok",
                    "detail": f"{p.name} ({p.stat().st_size} bytes)",
                })
            else:
                checks.append({
                    "name": "model_file",
                    "status": "fail",
                    "detail": f"missing or empty: {model_path}",
                })
        return checks

    def cmd_doctor(self, args: argparse.Namespace) -> int:
        transport = self._transport(args)
        checks = self._doctor_checks(transport, args.model)
        ok = all(c["status"] != "fail" for c in checks)
        if args.json:
            print(json.dumps({"ok": ok, "checks": checks}, ensure_ascii=False, indent=2), file=self.out)
            return 0 if ok else 1
        labels = {"ok": "OK", "warn": "WARN", "fail": "FAIL"}
        for c in checks:
            print(f"[{labels.get(c['status'], c['status'].upper())}] {c['name']}: {c['detail']}", file=self.out)
        print("doctor: all checks passed" if ok else "doctor: one or more checks failed", file=self.out)
        return 0 if ok else 1


def run_cli(
    argv: Optional[Sequence[str]] = None,
    transport_factory: Optional[Callable[[str], Any]] = None,
    out: Optional[TextIO] = None,
    err: Optional[TextIO] = None,
) -> int:
    """Parse ``argv`` and execute it. Returns an exit code instead of raising."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    factory = transport_factory or (lambda base: HttpTransport(base))
    return ApexCLI(factory, out, err).dispatch(args)


def main() -> int:
    """Run the APEX2-109-R2 suite and print the pass token only on success."""
    import subprocess

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_109_cli_v2.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("APEX2_109_R2_CLI_V2_OK: chat, run, mcp, doctor subcommands verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
