"""JSON-RPC 2.0 stdio MCP transport with async framing and timeouts.

Speaks newline-delimited JSON-RPC 2.0 over the stdin/stdout of a child process
(the MCP stdio transport). Responsibilities:

* framing: one JSON object per line, UTF-8, '\n' terminated; partial lines are
  buffered by the asyncio StreamReader until the newline arrives.
* request/response correlation by integer id, with per-request timeouts.
* notifications (no id) and server->client requests are surfaced to a handler
  callback instead of being dropped.
* malformed frames are reported as errors without killing the reader loop.

Deliverable: whisper_apex/apex/mcp_client/stdio_transport.py
"""
from __future__ import annotations

import asyncio
import itertools
import json
import sys
from typing import Any, Awaitable, Callable, Optional

JSONRPC_VERSION = "2.0"
MAX_FRAME_BYTES = 8 * 1024 * 1024


class TransportError(Exception):
    """Base error for stdio transport failures."""


class RpcError(TransportError):
    """Server returned a JSON-RPC error object."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"JSON-RPC error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class RequestTimeout(TransportError):
    """No response arrived within the timeout."""


class TransportClosed(TransportError):
    """The child process exited or the transport was closed."""


def encode_frame(message: dict) -> bytes:
    """Serialize one JSON-RPC message as a single newline-terminated frame."""
    if message.get("jsonrpc") != JSONRPC_VERSION:
        raise ValueError("message must carry jsonrpc == '2.0'")
    body = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
    if "\n" in body:
        raise ValueError("encoded JSON must not contain raw newlines")
    data = (body + "\n").encode("utf-8")
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError("frame exceeds MAX_FRAME_BYTES")
    return data


def decode_frame(line: bytes) -> dict:
    """Parse one frame. Raises TransportError on malformed input."""
    if len(line) > MAX_FRAME_BYTES:
        raise TransportError("frame exceeds MAX_FRAME_BYTES")
    try:
        msg = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransportError(f"malformed frame: {exc}") from exc
    if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC_VERSION:
        raise TransportError("frame is not a JSON-RPC 2.0 object")
    return msg


NotificationHandler = Callable[[dict], Awaitable[None]]


class StdioTransport:
    """Async JSON-RPC client over a child process's stdio."""

    def __init__(
        self,
        command: list[str],
        *,
        env: Optional[dict] = None,
        cwd: Optional[str] = None,
        on_message: Optional[NotificationHandler] = None,
        default_timeout: float = 30.0,
    ):
        if not command:
            raise ValueError("command must be a non-empty argv list")
        self._command = list(command)
        self._env = env
        self._cwd = cwd
        self._on_message = on_message
        self.default_timeout = default_timeout
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._pending: dict[int, asyncio.Future] = {}
        self._ids = itertools.count(1)
        self._reader_task: Optional[asyncio.Task] = None
        self._closed = False
        self.malformed_frames = 0

    async def start(self) -> None:
        if self._proc is not None:
            raise TransportError("transport already started")
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=self._env,
            cwd=self._cwd,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                try:
                    line = await self._proc.stdout.readuntil(b"\n")
                except asyncio.IncompleteReadError:
                    break
                except asyncio.LimitOverrunError:
                    break
                try:
                    msg = decode_frame(line.rstrip(b"\r\n"))
                except TransportError:
                    self.malformed_frames += 1
                    continue
                await self._dispatch(msg)
        finally:
            self._fail_pending(TransportClosed("child stdout closed"))

    async def _dispatch(self, msg: dict) -> None:
        msg_id = msg.get("id")
        has_result = "result" in msg or "error" in msg
        if msg_id is not None and has_result and msg_id in self._pending:
            fut = self._pending.pop(msg_id)
            if fut.done():
                return
            if "error" in msg:
                err = msg["error"] or {}
                fut.set_exception(
                    RpcError(int(err.get("code", -32000)), str(err.get("message", "")), err.get("data"))
                )
            else:
                fut.set_result(msg.get("result"))
            return
        if self._on_message is not None:
            await self._on_message(msg)

    def _fail_pending(self, exc: Exception) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def _write(self, message: dict) -> None:
        if self._closed or self._proc is None or self._proc.stdin is None:
            raise TransportClosed("transport is not open")
        self._proc.stdin.write(encode_frame(message))
        await self._proc.stdin.drain()

    async def request(self, method: str, params: Any = None, timeout: Optional[float] = None) -> Any:
        """Send a request and await its result, raising RequestTimeout on expiry."""
        req_id = next(self._ids)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[req_id] = fut
        msg: dict = {"jsonrpc": JSONRPC_VERSION, "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._write(msg)
        except Exception:
            self._pending.pop(req_id, None)
            raise
        limit = self.default_timeout if timeout is None else timeout
        try:
            return await asyncio.wait_for(fut, timeout=limit)
        except asyncio.TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise RequestTimeout(f"{method} timed out after {limit}s") from exc

    async def notify(self, method: str, params: Any = None) -> None:
        msg: dict = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            msg["params"] = params
        await self._write(msg)

    async def close(self, grace: float = 2.0) -> int:
        """Close stdin, wait for the child to exit, then kill it if needed."""
        if self._closed or self._proc is None:
            return self._proc.returncode if self._proc and self._proc.returncode is not None else 0
        self._closed = True
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=grace)
        except asyncio.TimeoutError:
            self._proc.kill()
            await self._proc.wait()
        if self._reader_task is not None:
            await asyncio.gather(self._reader_task, return_exceptions=True)
        self._fail_pending(TransportClosed("transport closed"))
        return self._proc.returncode

    async def __aenter__(self) -> "StdioTransport":
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()


async def _demo() -> int:
    """Round-trip against the bundled echo peer; used by main()."""
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    peer = os.path.join(here, "_echo_peer.py")
    async with StdioTransport([sys.executable, "-I", peer], default_timeout=5.0) as t:
        result = await t.request("echo", {"value": 42})
        assert result == {"echo": {"value": 42}}, result
    return 0


def main() -> int:
    rc = asyncio.run(_demo())
    if rc == 0:
        print("STDIO_TRANSPORT_SELFTEST: PASS")
    return rc


if __name__ == "__main__":
    sys.exit(main())
