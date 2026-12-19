"""WHISP-414: allowlist/blocklist security policy for `pyimport`.

``ImportPolicy`` decides whether a ``pyimport`` (or any guarded import)
may proceed, by top-level module with ``.sub`` prefix and ``.*``
wildcard patterns. Modes: ``allowlist`` (only listed modules pass),
``blocklist`` (listed modules refused, rest pass), ``disabled``
(``--no-pyimport``: everything refused) and ``permissive``. An explicit
deny always wins over an allow. ``enforce`` raises
:class:`ImportBlockedError` (a ``PermissionError``); ``policy_guard``
installs a temporary ``sys.meta_path`` finder so plain ``import``
statements honour the policy too; ``parse_policy_args`` maps the CLI
flags (``--no-pyimport``, ``--py-allow``, ``--py-deny``) onto a policy.
"""
from __future__ import annotations

import contextlib
import fnmatch
import importlib.abc
import os
import sys
from dataclasses import dataclass, field

#: Modules refused by the default blocklist preset: process execution,
#: dynamic loading, and direct OS control surfaces.
DEFAULT_BLOCKED = (
    "os", "sys", "subprocess", "shutil", "ctypes", "ctypes.*",
    "importlib", "importlib.*", "pkgutil", "runpy", "codeop",
    "multiprocessing", "pty", "asyncio.subprocess",
)

#: A conservative allowlist preset of pure-computation stdlib modules.
SAFE_STDLIB = (
    "math", "json", "re", "collections", "itertools", "functools",
    "datetime", "decimal", "fractions", "statistics", "string",
    "textwrap", "unicodedata", "heapq", "bisect", "random",
    "hashlib", "hmac", "base64", "binascii", "struct", "uuid",
)


class ImportBlockedError(PermissionError):
    def __init__(self, module_name: str, decision: "Decision"):
        self.module_name = module_name
        self.decision = decision
        super().__init__(
            f"pyimport blocked: {module_name!r} denied by {decision.mode} policy "
            f"(matched {decision.pattern!r}: {decision.reason})")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    mode: str
    pattern: str | None
    reason: str


def _matches(pattern: str, module_name: str) -> bool:
    pattern = pattern.strip()
    if not pattern:
        return False
    if pattern == "*":
        return True
    if pattern.endswith(".*"):
        base = pattern[:-2]
        return module_name == base or module_name.startswith(base + ".")
    if "*" in pattern or "?" in pattern:
        return fnmatch.fnmatch(module_name, pattern)
    return module_name == pattern or module_name.startswith(pattern + ".")


@dataclass
class ImportPolicy:
    mode: str = "permissive"  # allowlist | blocklist | disabled | permissive
    allow: tuple = ()
    deny: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if self.mode not in ("allowlist", "blocklist", "disabled", "permissive"):
            raise ValueError(f"unknown policy mode {self.mode!r}")
        self.allow = tuple(self.allow)
        self.deny = tuple(self.deny)

    # -- presets ------------------------------------------------------------------
    @classmethod
    def disabled(cls) -> "ImportPolicy":
        return cls(mode="disabled")

    @classmethod
    def permissive(cls) -> "ImportPolicy":
        return cls(mode="permissive")

    @classmethod
    def blocklist(cls, *extra_deny) -> "ImportPolicy":
        return cls(mode="blocklist", deny=tuple(DEFAULT_BLOCKED) + tuple(extra_deny))

    @classmethod
    def allowlist(cls, *modules) -> "ImportPolicy":
        return cls(mode="allowlist", allow=tuple(modules))

    @classmethod
    def safe_stdlib(cls) -> "ImportPolicy":
        return cls(mode="allowlist", allow=SAFE_STDLIB)

    # -- decision -------------------------------------------------------------------
    def check(self, module_name: str) -> Decision:
        if not isinstance(module_name, str) or not module_name.strip():
            raise ValueError(f"module name must be a non-empty string, got {module_name!r}")
        name = module_name.strip()
        for pattern in self.deny:
            if _matches(pattern, name):
                return Decision(False, self.mode, pattern,
                                "explicit deny wins over any allow")
        if self.mode == "disabled":
            return Decision(False, self.mode, None,
                            "pyimport is disabled (--no-pyimport)")
        if self.mode == "allowlist":
            for pattern in self.allow:
                if _matches(pattern, name):
                    return Decision(True, self.mode, pattern, "matches allowlist")
            return Decision(False, self.mode, None, "not on the allowlist")
        if self.mode == "blocklist":
            return Decision(True, self.mode, None, "not on the blocklist")
        return Decision(True, self.mode, None, "permissive policy")

    def is_allowed(self, module_name: str) -> bool:
        return self.check(module_name).allowed

    def enforce(self, module_name: str) -> Decision:
        decision = self.check(module_name)
        if not decision.allowed:
            raise ImportBlockedError(module_name, decision)
        return decision


# -- CLI / environment ----------------------------------------------------------------

def parse_policy_args(argv) -> tuple[ImportPolicy, list[str]]:
    """Strip pyimport policy flags from argv.

    ``--no-pyimport`` disables all imports; ``--py-allow a,b`` and
    ``--py-deny x,y`` build lists (repeatable, comma-separated). When
    any allow entries exist the mode becomes allowlist (unless explicitly
    denied), otherwise blocklist if denies exist, else permissive.
    Returns (policy, remaining_args).
    """
    allow: list[str] = []
    deny: list[str] = []
    remaining: list[str] = []
    disabled = False
    args = list(argv)
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--no-pyimport":
            disabled = True
        elif tok in ("--py-allow", "--py-deny") and i + 1 < len(args):
            i += 1
            target = allow if tok == "--py-allow" else deny
            target.extend(p.strip() for p in args[i].split(",") if p.strip())
        elif tok.startswith("--py-allow="):
            allow.extend(p.strip() for p in tok.split("=", 1)[1].split(",") if p.strip())
        elif tok.startswith("--py-deny="):
            deny.extend(p.strip() for p in tok.split("=", 1)[1].split(",") if p.strip())
        else:
            remaining.append(tok)
        i += 1
    if disabled:
        return ImportPolicy.disabled(), remaining
    if allow:
        return ImportPolicy(mode="allowlist", allow=tuple(allow), deny=tuple(deny)), remaining
    if deny:
        return ImportPolicy(mode="blocklist", deny=tuple(deny)), remaining
    return ImportPolicy.permissive(), remaining


def policy_from_env(environ=None) -> ImportPolicy:
    env = os.environ if environ is None else environ
    if env.get("WHISPER_NO_PYIMPORT"):
        return ImportPolicy.disabled()
    allow = tuple(p.strip() for p in env.get("WHISPER_PYIMPORT_ALLOW", "").split(",") if p.strip())
    deny = tuple(p.strip() for p in env.get("WHISPER_PYIMPORT_DENY", "").split(",") if p.strip())
    if allow:
        return ImportPolicy(mode="allowlist", allow=allow, deny=deny)
    if deny:
        return ImportPolicy(mode="blocklist", deny=deny)
    return ImportPolicy.permissive()


# -- import hook guard ------------------------------------------------------------------

class _PolicyFinder(importlib.abc.MetaPathFinder):
    def __init__(self, policy: ImportPolicy):
        self._policy = policy

    def find_spec(self, fullname, path=None, target=None):
        # Delegate everything this finder does not need to decide.
        decision = self._policy.check(fullname)
        if not decision.allowed:
            raise ImportBlockedError(fullname, decision)
        return None


@contextlib.contextmanager
def policy_guard(policy: ImportPolicy):
    """Temporarily enforce ``policy`` on all imports in this thread."""
    finder = _PolicyFinder(policy)
    sys.meta_path.insert(0, finder)
    try:
        yield policy
    finally:
        try:
            sys.meta_path.remove(finder)
        except ValueError:
            pass


def guarded_import(module_name: str, policy: ImportPolicy):
    policy.enforce(module_name)
    return __import__(module_name,
                      fromlist=[module_name.split(".")[0]])


__all__ = [
    "ImportBlockedError", "Decision", "ImportPolicy", "DEFAULT_BLOCKED",
    "SAFE_STDLIB", "parse_policy_args", "policy_from_env", "policy_guard",
    "guarded_import",
]
