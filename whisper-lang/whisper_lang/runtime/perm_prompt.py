"""Explicit session-only grants for the existing capability sandbox.

Denies always win; there is no automatic approval or persistent permission file.
Only operations that consult this sandbox are covered, not arbitrary Python code.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import ipaddress
import json
from pathlib import Path
import re
import sys
import threading
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from whisper_lang.runtime.capability_sandbox import CapabilityError, PermissionDenied, Sandbox


@dataclass(frozen=True)
class AccessRequest:
    kind: str
    detail: str


class ApprovalError(PermissionError):
    pass


def terminal_prompt(request: AccessRequest) -> bool:
    if not sys.stdin.isatty():
        raise ApprovalError("permission approval requires an interactive terminal")
    display = json.dumps(request.detail, ensure_ascii=True)
    print(f"Request {request.kind} access to {display} for this session.", file=sys.stderr)
    print("Type allow to approve exactly this scope; anything else denies: ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline()
    if not answer:
        raise ApprovalError("permission input ended")
    return answer.strip().lower() == "allow"


def _value(value: str, *, wildcard: bool = False):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise CapabilityError("permission scope must be nonempty text without control characters")
    if "*" in value and not wildcard:
        raise CapabilityError("interactive grants cannot request wildcard scope")


class PermissionPrompter:
    def __init__(self, sandbox: Sandbox, approve: Callable[[AccessRequest], bool] = terminal_prompt):
        if not isinstance(sandbox, Sandbox) or not callable(approve):
            raise TypeError("prompter requires a Sandbox and approval callable")
        self.sandbox, self.approve = sandbox, approve
        self._lock = threading.RLock()

    def _require(self, attr: str, check, scope: str, request: AccessRequest):
        with self._lock:
            try:
                return check(self.sandbox)
            except PermissionDenied:
                pass
            # Use the existing policy engine to distinguish missing authority
            # from a deny rule. Do not inspect error prose or override denials.
            trial = replace(self.sandbox, _audit=[])
            current = getattr(trial, attr)
            candidate = True if current is True else tuple(dict.fromkeys((*(current or ()), scope)))
            setattr(trial, attr, candidate)
            check(trial)
            decision = self.approve(request)
            if type(decision) is not bool:
                raise ApprovalError("approver must return an actual boolean")
            if not decision:
                raise ApprovalError(f"{request.kind} access was not approved")
            # A deny may have been added while the prompt was open.
            trial = replace(self.sandbox, _audit=[])
            current = getattr(trial, attr)
            candidate = True if current is True else tuple(dict.fromkeys((*(current or ()), scope)))
            setattr(trial, attr, candidate)
            check(trial)
            setattr(self.sandbox, attr, candidate)
            return check(self.sandbox)

    def require_read(self, path: str | Path) -> Path:
        _value(str(path))
        scope = str(Path(path).expanduser().resolve())
        return self._require("fs_read", lambda policy: policy.check_fs_read(scope), scope,
                             AccessRequest("fs.read", scope))

    def require_write(self, path: str | Path) -> Path:
        _value(str(path))
        scope = str(Path(path).expanduser().resolve())
        return self._require("fs_write", lambda policy: policy.check_fs_write(scope), scope,
                             AccessRequest("fs.write", scope))

    def require_env(self, name: str):
        _value(name)
        if not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", name):
            raise CapabilityError("environment scope must be one variable name")
        return self._require("env", lambda policy: policy.check_env(name), name,
                             AccessRequest("env", name))

    def require_run(self, argv):
        if isinstance(argv, (str, bytes)) or not argv:
            raise CapabilityError("run permission requires explicit argv")
        args = list(argv)
        _value(args[0])
        for arg in args[1:]:
            _value(arg, wildcard=True)
        return self._require("run", lambda policy: policy.check_run(args), args[0],
                             AccessRequest("run", json.dumps(args, ensure_ascii=True)))

    def require_net(self, host: str, port: int):
        _value(host)
        if type(port) is not int or not 1 <= port <= 65535:
            raise CapabilityError("network scope requires one port from 1..65535")
        host = host.lower().rstrip(".")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch("[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host):
                raise CapabilityError("network scope must be a hostname or literal IP")
        scope = f"{host}:{port}"
        return self._require("net", lambda policy: policy.check_net(host, port), scope,
                             AccessRequest("net", scope))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("read", "write", "env", "run", "net"))
    parser.add_argument("target")
    parser.add_argument("--port", type=int)
    args = parser.parse_args(argv)
    prompter = PermissionPrompter(Sandbox())
    try:
        if args.kind == "net":
            prompter.require_net(args.target, args.port)
        elif args.kind == "run":
            prompter.require_run([args.target])
        else:
            getattr(prompter, "require_" + args.kind)(args.target)
    except (PermissionError, CapabilityError) as exc:
        print(f"permission: {exc}", file=sys.stderr)
        return 1
    print("Permission granted for this process only; no operation was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
