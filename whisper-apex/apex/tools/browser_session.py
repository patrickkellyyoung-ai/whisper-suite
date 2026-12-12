"""Isolated headless browser session manager (Chrome/Edge CDP) for Whisper APEX."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def find_browser_executable(explicit_path: Optional[str] = None) -> str:
    """Locate a Chromium-based browser executable (Chrome or Edge)."""
    if explicit_path:
        if os.path.isfile(explicit_path):
            return explicit_path
        raise FileNotFoundError(f"Browser executable not found: {explicit_path}")

    for name in ("chrome", "google-chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found

    for candidate in DEFAULT_BROWSER_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError("No supported Chromium/Edge browser executable found.")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class BrowserSessionInfo:
    session_id: str
    executable: str
    debug_port: int
    user_data_dir: str
    pid: int


class BrowserSession:
    """Manages an isolated headless Chrome/Edge session with CDP and clean teardown."""

    def __init__(
        self,
        executable: Optional[str] = None,
        startup_timeout_s: float = 10.0,
    ) -> None:
        self.executable = find_browser_executable(executable)
        self.startup_timeout_s = startup_timeout_s
        self.debug_port = _find_free_port()
        self.user_data_dir = tempfile.mkdtemp(prefix="apex_browser_")
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self.info: Optional[BrowserSessionInfo] = None

    @property
    def cdp_base_url(self) -> str:
        return f"http://127.0.0.1:{self.debug_port}"

    def start(self) -> BrowserSessionInfo:
        if self._proc is not None and self._proc.poll() is None:
            assert self.info is not None
            return self.info

        args = [
            self.executable,
            "--headless=new",
            f"--remote-debugging-port={self.debug_port}",
            f"--user-data-dir={self.user_data_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-extensions",
            "about:blank",
        ]
        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.monotonic() + self.startup_timeout_s
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"Browser exited prematurely with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.cdp_base_url}/json/version", timeout=1.0) as resp:
                    if resp.status == 200:
                        self.info = BrowserSessionInfo(
                            session_id=f"cdp-{self.debug_port}-{self._proc.pid}",
                            executable=self.executable,
                            debug_port=self.debug_port,
                            user_data_dir=self.user_data_dir,
                            pid=self._proc.pid,
                        )
                        return self.info
            except Exception as exc:
                last_err = exc
                time.sleep(0.1)

        self.close()
        raise TimeoutError(f"Timed out waiting for CDP on port {self.debug_port}: {last_err}")

    def list_targets(self) -> List[Dict[str, Any]]:
        with urllib.request.urlopen(f"{self.cdp_base_url}/json/list", timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def navigate(self, url: str) -> Dict[str, Any]:
        """Open/navigate to `url` in a new isolated tab via CDP `/json/new`."""
        encoded = urllib.parse.quote(url, safe=":/?&=#")
        req = urllib.request.Request(
            f"{self.cdp_base_url}/json/new?{encoded}",
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
            self._proc = None

        if os.path.isdir(self.user_data_dir):
            shutil.rmtree(self.user_data_dir, ignore_errors=True)

    def __enter__(self) -> "BrowserSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
