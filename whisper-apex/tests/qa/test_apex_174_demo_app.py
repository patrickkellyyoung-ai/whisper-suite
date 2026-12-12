"""Autonomous browser task-manager demo (APEX-174).

Serves a local HTML board and a JSON API. An autonomous runner walks every
task from pending to in_progress to completed. The pytest checks the HTTP
responses and the rendered board. Nothing is left listening after the test.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html import escape
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BoardError(ValueError):
    pass


class TaskBoard:
    def __init__(self) -> None:
        self._tasks: list[dict] = []
        self._next = 1
        self._lock = threading.Lock()

    def add(self, title: str) -> dict:
        clean = str(title or "").strip()
        if not clean:
            raise BoardError("title is required")
        with self._lock:
            task = {"id": self._next, "title": clean, "status": "pending"}
            self._next += 1
            self._tasks.append(task)
            return dict(task)

    def list_tasks(self) -> list[dict]:
        with self._lock:
            return [dict(task) for task in self._tasks]

    def advance(self, task_id: int) -> dict:
        with self._lock:
            for task in self._tasks:
                if task["id"] != int(task_id):
                    continue
                if task["status"] == "pending":
                    task["status"] = "in_progress"
                elif task["status"] == "in_progress":
                    task["status"] = "completed"
                elif task["status"] == "completed":
                    raise BoardError(f"task {task_id} is already completed")
                return dict(task)
        raise BoardError(f"task {task_id} was not found")

    def render_html(self) -> str:
        tasks = self.list_tasks()
        done = sum(1 for task in tasks if task["status"] == "completed")
        rows = []
        for task in tasks:
            rows.append(
                f'<li class="task-item status-{escape(task["status"])}" '
                f'data-id="{task["id"]}">'
                f'<span class="task-title">{escape(task["title"])}</span>'
                f'<span class="task-status">{escape(task["status"])}</span></li>'
            )
        body = "\n".join(rows)
        return (
            "<!DOCTYPE html><html><head><title>APEX task manager</title></head><body>"
            '<section class="task-queue-panel">'
            f"<p>Progress: {done}/{len(tasks)}</p>"
            f'<ul class="task-list">{body}</ul>'
            "</section></body></html>"
        )


def _handler(board: TaskBoard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                page = board.render_html().encode("utf-8")
                self._send(200, page, "text/html; charset=utf-8")
                return
            if self.path == "/api/tasks":
                payload = json.dumps(board.list_tasks()).encode("utf-8")
                self._send(200, payload, "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send(400, b'{"error":"invalid json"}', "application/json")
                return
            try:
                if self.path == "/api/tasks":
                    task = board.add(str(data.get("title") or ""))
                elif self.path.startswith("/api/tasks/") and self.path.endswith("/advance"):
                    task_id = int(self.path.split("/")[3])
                    task = board.advance(task_id)
                else:
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
            except BoardError as exc:
                payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send(400, payload, "application/json")
                return
            self._send(200, json.dumps(task).encode("utf-8"), "application/json")

    return Handler


def serve(board: TaskBoard) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(board))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _request(method: str, url: str, payload: dict | None = None) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=5) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def autonomous_complete(base: str) -> list[dict]:
    """Advance every task until the board is fully completed. Two steps each."""
    for _ in range(100):
        status, body = _request("GET", f"{base}/api/tasks")
        if status != 200:
            raise BoardError(f"task list failed: {status}")
        tasks = json.loads(body.decode("utf-8"))
        pending = [task for task in tasks if task["status"] != "completed"]
        if not pending:
            return tasks
        code, raw = _request("POST", f"{base}/api/tasks/{pending[0]['id']}/advance", {})
        if code != 200:
            raise BoardError(raw.decode("utf-8"))
    raise BoardError("autonomous runner did not finish")


def run_demo() -> None:
    board = TaskBoard()
    server, base = serve(board)
    try:
        titles = ["Open the inbox", "Draft the reply", "File the receipt"]
        for title in titles:
            code, _ = _request("POST", f"{base}/api/tasks", {"title": title})
            assert code == 200, code
        blank, _ = _request("POST", f"{base}/api/tasks", {"title": "  "})
        assert blank == 400
        finished = autonomous_complete(base)
        assert [task["title"] for task in finished] == titles
        assert [task["status"] for task in finished] == ["completed", "completed", "completed"]
        page_status, page = _request("GET", base + "/")
        html = page.decode("utf-8")
        assert page_status == 200
        assert "Progress: 3/3" in html
        for title in titles:
            assert title in html
        assert html.count("status-completed") == 3
        missing, _ = _request("POST", f"{base}/api/tasks/99/advance", {})
        assert missing == 400
    finally:
        server.shutdown()
        server.server_close()
    print("APEX_174_OK")


def test_autonomous_browser_task_manager_completes_the_board():
    run_demo()


def main() -> int:
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
