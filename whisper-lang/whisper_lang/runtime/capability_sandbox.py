"""WHISP-665: Deno-style capability sandbox (--allow-fs/--allow-net/...).

Programs get NO ambient authority: filesystem reads/writes, network
destinations, subprocesses and environment variables are denied
unless explicitly granted by flags::

    --allow-fs[=path,...]        --allow-read[=path,...]
    --allow-write[=path,...]     --allow-net[=host[:port],...]
    --allow-run[=cmd,...]        --allow-env[=NAME,...]
    --deny-fs[=...]              (and --deny-read/write/net/run/env)

A flag with no ``=value`` grants everything in that category; with a
value it grants only the listed paths/hosts/commands/names (net
supports ``*.example.com`` wildcards and ``host:port``
pairs; deny lists always win over allow lists).  Every check is
recorded in an audit log, and :class:`SandboxedRuntime` wraps real
file/env/subprocess operations behind the checks:

>>> sandbox = Sandbox.from_flags(["--allow-read=/tmp/data", "--allow-env=HOME"])
... runtime = SandboxedRuntime(sandbox)
... runtime.read_text("/tmp/data/x.txt")     # allowed
... runtime.env_get("HOME")                  # allowed
... runtime.env_get("AWS_SECRET")            # PermissionDenied
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

__all__ = [
    "Sandbox", "SandboxedRuntime", "Decision", "CapabilityError",
    "PermissionDenied",
]

Grant = Union[None, bool, tuple]   # None = deny all, True = allow all


class CapabilityError(ValueError):
    pass


class PermissionDenied(PermissionError):
    def __init__(self, kind: str, detail: str, reason: str):
        super().__init__(f"{kind} denied for {detail!r}: {reason}")
        self.kind = kind
        self.detail = detail
        self.reason = reason


@dataclass(frozen=True)
class Decision:
    kind: str
    detail: str
    allowed: bool
    reason: str


def _norm_path(p: str) -> Path:
    return Path(p).expanduser().resolve()


def _path_allowed(target: Path, grant) -> Optional[str]:
    """None if allowed, else the denial reason."""
    if grant is None:
        return "capability not granted"
    if grant is True:
        return None
    for root in grant:
        allowed = _norm_path(root)
        if target == allowed or allowed in target.parents:
            return None
    return f"{target} is outside the granted roots {list(grant)}"


def _host_matches(pattern: str, host: str, port: Optional[int]) -> bool:
    pattern = pattern.strip().lower()
    host = host.strip().lower()
    if pattern == "*":
        return True
    phost, pport = pattern, None
    if ":" in pattern:
        phost, _, pport_s = pattern.rpartition(":")
        try:
            pport = int(pport_s)
        except ValueError:
            phost, pport = pattern, None
    if pport is not None and (port is None or int(port) != pport):
        return False  # fail closed: a port-scoped grant needs the actual port
    # localhost spellings are equivalent
    aliases = {"localhost": "127.0.0.1", "127.0.0.1": "localhost"}
    if phost.startswith("*."):
        suffix = phost[1:]  # ".example.com"
        return host.endswith(suffix) and host != suffix.lstrip(".")
    if host == phost:
        return True
    return aliases.get(phost) == host


@dataclass
class Sandbox:
    fs_read: Grant = None
    fs_write: Grant = None
    net: Grant = None
    run: Grant = None
    env: Grant = None
    deny_fs: tuple = ()
    deny_read: tuple = ()
    deny_write: tuple = ()
    deny_net: tuple = ()
    deny_run: tuple = ()
    deny_env: tuple = ()
    _audit: list = field(default_factory=list, repr=False)

    # -- flag parsing --
    _FLAG_TARGETS = {
        "--allow-fs": ("fs_read", "fs_write"),
        "--allow-read": ("fs_read",),
        "--allow-write": ("fs_write",),
        "--allow-net": ("net",),
        "--allow-run": ("run",),
        "--allow-env": ("env",),
        "--deny-fs": ("deny_fs", "deny_read", "deny_write"),
        "--deny-read": ("deny_read",),
        "--deny-write": ("deny_write",),
        "--deny-net": ("deny_net",),
        "--deny-run": ("deny_run",),
        "--deny-env": ("deny_env",),
    }

    @classmethod
    def from_flags(cls, flags) -> "Sandbox":
        sandbox = cls()
        for raw in flags:
            flag, eq, value = str(raw).partition("=")
            if flag not in cls._FLAG_TARGETS:
                raise CapabilityError(
                    f"unknown capability flag {flag!r}; known: "
                    + ", ".join(sorted(cls._FLAG_TARGETS)))
            if eq and value.startswith("="):
                raise CapabilityError(f"malformed flag {raw!r}: doubled '='")
            grant: Grant = True if not eq else tuple(
                v.strip() for v in value.split(",") if v.strip())
            if eq and not grant:
                raise CapabilityError(f"flag {flag} has an empty value list")
            for attr in cls._FLAG_TARGETS[flag]:
                current = getattr(sandbox, attr)
                if grant is True and attr.startswith("deny"):
                    setattr(sandbox, attr, ("*",))
                elif grant is True:
                    setattr(sandbox, attr, True)
                elif current is True:
                    pass  # explicit list after a blanket grant: keep blanket
                elif current is None:
                    setattr(sandbox, attr, grant)
                else:
                    merged = tuple(dict.fromkeys((*current, *grant)))
                    setattr(sandbox, attr, merged)
        return sandbox

    def to_flags(self) -> list:
        out = []
        pairs = [("--allow-read", self.fs_read), ("--allow-write", self.fs_write),
                 ("--allow-net", self.net), ("--allow-run", self.run),
                 ("--allow-env", self.env),
                 ("--deny-read", self.deny_read or None),
                 ("--deny-write", self.deny_write or None),
                 ("--deny-net", self.deny_net or None),
                 ("--deny-run", self.deny_run or None),
                 ("--deny-env", self.deny_env or None)]
        # fs_read/fs_write equal tuples collapse to --allow-fs for brevity
        if self.fs_read is not None and self.fs_read == self.fs_write:
            pairs = [("--allow-fs", self.fs_read)] + pairs[2:]
        for flag, grant in pairs:
            if grant is None:
                continue
            if grant is True and flag.startswith("--allow"):
                out.append(flag)
            elif grant is True:
                out.append(flag)
            elif grant:
                out.append(f"{flag}={','.join(grant)}")
        return out

    # -- audit --
    def _record(self, kind, detail, allowed, reason):
        self._audit.append(Decision(kind, detail, allowed, reason))

    def audit_log(self) -> list:
        return list(self._audit)

    def denied_attempts(self) -> list:
        return [d for d in self._audit if not d.allowed]

    def _deny(self, kind, detail, reason):
        self._record(kind, detail, False, reason)
        raise PermissionDenied(kind, detail, reason)

    def _allow(self, kind, detail, reason="granted"):
        self._record(kind, detail, True, reason)

    # -- checks --
    def check_fs_read(self, path: Union[str, Path]) -> Path:
        target = _norm_path(str(path))
        if "*" in self.deny_fs or "*" in self.deny_read:
            self._deny("fs.read", str(target), "denied by blanket deny flag")
        for denied in (*self.deny_fs, *self.deny_read):
            root = _norm_path(denied)
            if target == root or root in target.parents:
                self._deny("fs.read", str(target), f"denied by {denied}")
        reason = _path_allowed(target, self.fs_read)
        if reason:
            self._deny("fs.read", str(target), reason)
        self._allow("fs.read", str(target))
        return target

    def check_fs_write(self, path: Union[str, Path]) -> Path:
        target = _norm_path(str(path))
        if "*" in self.deny_fs or "*" in self.deny_write:
            self._deny("fs.write", str(target), "denied by blanket deny flag")
        for denied in (*self.deny_fs, *self.deny_write):
            root = _norm_path(denied)
            if target == root or root in target.parents:
                self._deny("fs.write", str(target), f"denied by {denied}")
        reason = _path_allowed(target, self.fs_write)
        if reason:
            self._deny("fs.write", str(target), reason)
        self._allow("fs.write", str(target))
        return target

    def check_net(self, host: str, port: Optional[int] = None) -> None:
        detail = f"{host}:{port}" if port is not None else str(host)
        for pattern in self.deny_net:
            if _host_matches(pattern, str(host), port):
                self._deny("net", detail, f"denied by {pattern}")
        if self.net is None:
            self._deny("net", detail, "capability not granted")
        if self.net is not True and not any(
                _host_matches(p, str(host), port) for p in self.net):
            self._deny("net", detail, f"host not in allow list {list(self.net)}")
        self._allow("net", detail)

    def check_run(self, argv) -> list:
        argv = [str(a) for a in argv]
        if not argv:
            raise CapabilityError("cannot run an empty argv")
        cmd = argv[0]
        base = Path(cmd).name
        def _cmd_matches(pattern):
            if pattern == "*":
                return True
            if "/" in pattern or "\\" in pattern:
                return cmd == pattern  # path grants are exact-match only
            # bare-name grants match only bare command names, never
            # ./name or /path/name (a cwd trojan named like the tool)
            return "/" not in cmd and "\\" not in cmd and cmd == pattern

        for pattern in self.deny_run:
            if _cmd_matches(pattern):
                self._deny("run", cmd, f"denied by {pattern}")
        if self.run is None:
            self._deny("run", cmd, "capability not granted")
        if self.run is not True and not any(_cmd_matches(p) for p in self.run):
            self._deny("run", cmd, f"command not in allow list {list(self.run)}")
        self._allow("run", cmd)
        return argv

    def check_env(self, name: str) -> None:
        if name in self.deny_env or "*" in self.deny_env:
            self._deny("env", name, "denied by deny list")
        if self.env is None:
            self._deny("env", name, "capability not granted")
        if self.env is not True and name not in self.env:
            self._deny("env", name, f"variable not in allow list {list(self.env)}")
        self._allow("env", name)


class SandboxedRuntime:
    """Real operations gated by a Sandbox (denied => PermissionDenied)."""

    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox

    def read_text(self, path) -> str:
        return self.sandbox.check_fs_read(path).read_text(encoding="utf-8")

    def read_bytes(self, path) -> bytes:
        return self.sandbox.check_fs_read(path).read_bytes()

    def write_text(self, path, data: str) -> Path:
        target = self.sandbox.check_fs_write(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(data), encoding="utf-8")
        return target

    def env_get(self, name: str, default=None):
        self.sandbox.check_env(name)
        import os
        return os.environ.get(name, default)

    def run(self, argv, **kwargs):
        checked = self.sandbox.check_run(argv)
        kwargs.setdefault("capture_output", True)
        kwargs.setdefault("text", True)
        return subprocess.run(checked, **kwargs)

    def check_net(self, host: str, port: Optional[int] = None) -> None:
        return self.sandbox.check_net(host, port)
