"""Backend mode switcher: Native Silicon, Legacy, or Cloud API (APEX2-070-R2).

BackendSwitcher chooses which inference backend ATLAS uses. Three modes are
supported:

- native: on-device runtime, preferred when its probe says it is available.
- legacy: the older on-device runtime, kept as the fallback.
- cloud:  remote API. It is refused unless the caller has explicitly enabled
          cloud (privacy default: nothing leaves the machine unless opted in).

Each backend has a probe that returns (ok, reason). A switch to an
unavailable or disallowed backend is refused with a stable error code and the
current mode stays in place. fallback() moves to the first available backend
in a priority order when the active one is down. Every decision is logged.
"""

from __future__ import annotations

import platform
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

MODE_NATIVE = "native"
MODE_LEGACY = "legacy"
MODE_CLOUD = "cloud"
MODES = (MODE_NATIVE, MODE_LEGACY, MODE_CLOUD)
FALLBACK_ORDER = (MODE_NATIVE, MODE_LEGACY, MODE_CLOUD)

ERR_UNKNOWN_MODE = "unknown_mode"
ERR_UNAVAILABLE = "backend_unavailable"
ERR_CLOUD_NOT_ENABLED = "cloud_not_enabled"
ERR_NO_FALLBACK = "no_fallback_available"

Probe = Callable[[], Tuple[bool, str]]


class BackendError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def native_silicon_probe() -> Tuple[bool, str]:
    """Native is available on 64-bit ARM or Apple silicon hosts."""
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return True, f"arm host ({machine})"
    return False, f"not an ARM host (machine={machine or 'unknown'})"


def legacy_probe() -> Tuple[bool, str]:
    """Legacy runs on any host with a 64-bit Python."""
    import struct
    bits = struct.calcsize("P") * 8
    if bits == 64:
        return True, "64-bit host"
    return False, f"{bits}-bit host"


@dataclass(frozen=True)
class SwitchEvent:
    from_mode: Optional[str]
    to_mode: str
    outcome: str
    reason: str


class BackendSwitcher:
    def __init__(
        self,
        probes: Optional[Dict[str, Probe]] = None,
        cloud_enabled: bool = False,
        initial: Optional[str] = None,
    ):
        self._probes: Dict[str, Probe] = probes or {
            MODE_NATIVE: native_silicon_probe,
            MODE_LEGACY: legacy_probe,
            MODE_CLOUD: lambda: (True, "remote API reachable (assumed)"),
        }
        for mode in MODES:
            if mode not in self._probes:
                raise BackendError(ERR_UNKNOWN_MODE, f"no probe for {mode}")
        self._cloud_enabled = cloud_enabled
        self._lock = threading.Lock()
        self._mode: Optional[str] = None
        self._log: List[SwitchEvent] = []
        if initial is not None:
            self.switch(initial)

    @property
    def mode(self) -> Optional[str]:
        with self._lock:
            return self._mode

    @property
    def log(self) -> List[SwitchEvent]:
        with self._lock:
            return list(self._log)

    def enable_cloud(self, enabled: bool) -> None:
        with self._lock:
            self._cloud_enabled = bool(enabled)

    def status(self) -> Dict[str, Tuple[bool, str]]:
        """Probe every backend. Cloud reports as not allowed when not enabled."""
        out = {}
        for mode in MODES:
            ok, reason = self._probes[mode]()
            if mode == MODE_CLOUD and not self._cloud_enabled:
                ok, reason = False, "cloud disabled by policy"
            out[mode] = (ok, reason)
        return out

    def _check(self, mode: str) -> Tuple[bool, str]:
        if mode not in MODES:
            raise BackendError(ERR_UNKNOWN_MODE, f"unknown mode {mode!r}")
        if mode == MODE_CLOUD and not self._cloud_enabled:
            return False, ERR_CLOUD_NOT_ENABLED
        ok, reason = self._probes[mode]()
        return ok, reason

    def switch(self, mode: str) -> str:
        """Switch to a specific backend. Raises BackendError and keeps the current mode if refused."""
        with self._lock:
            ok, reason = self._check(mode)
            if not ok:
                code = ERR_CLOUD_NOT_ENABLED if reason == ERR_CLOUD_NOT_ENABLED else ERR_UNAVAILABLE
                self._log.append(SwitchEvent(self._mode, mode, "refused", reason))
                raise BackendError(code, f"{mode}: {reason}")
            previous = self._mode
            self._mode = mode
            self._log.append(SwitchEvent(previous, mode, "switched", reason))
            return mode

    def fallback(self, avoid: Optional[str] = None) -> str:
        """Pick the first available backend in priority order, skipping `avoid`."""
        with self._lock:
            for candidate in FALLBACK_ORDER:
                if candidate == avoid:
                    continue
                ok, reason = self._check(candidate)
                if ok:
                    previous = self._mode
                    self._mode = candidate
                    self._log.append(SwitchEvent(previous, candidate, "fallback", reason))
                    return candidate
            self._log.append(SwitchEvent(self._mode, "none", "refused", "no backend available"))
            raise BackendError(ERR_NO_FALLBACK, "no backend is available")


def main() -> int:
    """Run the APEX2-070-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_070_backend_switcher.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-070-R2 PASS: backend mode switcher (native/legacy/cloud) verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
