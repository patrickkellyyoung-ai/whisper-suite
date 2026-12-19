"""Per-persona tool permission profiles for Whisper APEX v2.0 Studio.

Each persona in a multi-persona Studio room can hold its own tool permission
profile. Profiles are tiered by capability:

* ``read_only`` - read/inspection tools only (fs_read, fs_dir, grep, ...)
* ``write``     - read tools plus file-mutating tools (fs_write, fs_edit, ...)
* ``shell``     - read, write, and shell/process execution tools
                  (terminal_runner, process_mgr, mcp_exec, ...)

On top of the tier, a profile may carry explicit ``allow`` and ``deny`` tool
name patterns (fnmatch globs, case-insensitive). ``deny`` always wins over
everything else; ``allow`` can grant an extra specific tool to a lower tier
(e.g. let a read-only researcher call ``terminal_runner`` for one command).

Unknown tools are denied by default (``unknown_tool_policy="deny"``) so new
tools never silently inherit access. The manager is thread-safe, records every
decision in a bounded audit log, and offers ``check``/``require``/``guard``/
``wrap`` helpers so callers can enforce the policy at tool invocation points.

No third-party dependencies; deterministic and self-testing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import fnmatch
import functools
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

__all__ = [
    "PermissionLevel",
    "PermissionProfile",
    "PermissionDecision",
    "PermissionDenied",
    "PersonaPerms",
    "classify_tool",
    "parse_level",
    "READ_ONLY",
    "WRITE",
    "SHELL",
    "TOKEN",
]

TOKEN = "APEX2_007_PERSONA_PERMS_OK"

CAPABILITY_READ = "read"
CAPABILITY_WRITE = "write"
CAPABILITY_SHELL = "shell"


class PermissionLevel(str, Enum):
    """Tiered tool permission levels for a persona."""

    READ_ONLY = "read_only"
    WRITE = "write"
    SHELL = "shell"


READ_ONLY = PermissionLevel.READ_ONLY
WRITE = PermissionLevel.WRITE
SHELL = PermissionLevel.SHELL

_LEVEL_CAPABILITIES: Dict[PermissionLevel, frozenset] = {
    READ_ONLY: frozenset({CAPABILITY_READ}),
    WRITE: frozenset({CAPABILITY_READ, CAPABILITY_WRITE}),
    SHELL: frozenset({CAPABILITY_READ, CAPABILITY_WRITE, CAPABILITY_SHELL}),
}

_LEVEL_ALIASES: Dict[str, PermissionLevel] = {
    "read_only": READ_ONLY,
    "readonly": READ_ONLY,
    "read": READ_ONLY,
    "ro": READ_ONLY,
    "r": READ_ONLY,
    "read_only_tools": READ_ONLY,
    "write": WRITE,
    "read_write": WRITE,
    "readwrite": WRITE,
    "rw": WRITE,
    "w": WRITE,
    "edit": WRITE,
    "shell": SHELL,
    "sh": SHELL,
    "full": SHELL,
    "admin": SHELL,
    "execute": SHELL,
    "s": SHELL,
}

READ_TOOLS: Set[str] = {
    "fs_read", "fs_dir", "fs_list", "fs_glob", "fs_grep", "fs_stat", "fs_tree",
    "read_file", "read", "list_dir", "list_files", "list", "dir", "ls", "tree",
    "grep", "glob", "find", "search", "stat", "cat", "head", "tail", "view",
    "wc", "compare", "diff", "mcp_read", "mcp_search",
}

WRITE_TOOLS: Set[str] = {
    "fs_write", "fs_edit", "fs_delete", "fs_move", "fs_copy", "fs_mkdir",
    "fs_rollback", "fs_truncate", "write_file", "edit_file", "delete_file",
    "move_file", "copy_file", "create_file", "patch_file", "apply_patch",
    "write", "edit", "delete", "move", "copy", "rename", "mkdir", "rm",
    "rmdir", "touch", "chmod", "truncate", "patch", "mcp_write", "mcp_edit",
}

SHELL_TOOLS: Set[str] = {
    "terminal_runner", "terminal_run", "terminal_shell", "terminal_exec",
    "terminal_audit", "shell", "bash", "sh", "zsh", "cmd", "powershell",
    "pwsh", "run_command", "run_shell", "command", "exec", "execute",
    "subprocess", "process_mgr", "process_start", "process_kill", "process_list",
    "spawn", "mcp_exec", "mcp_shell",
}

_SHELL_PREFIXES = ("terminal_", "shell_", "process_", "exec_", "cmd_")
_WRITE_PREFIXES = (
    "fs_write", "fs_edit", "fs_delete", "fs_move", "fs_copy", "fs_mkdir",
    "fs_rollback", "write_", "edit_", "delete_", "create_", "patch_", "rename_",
    "move_", "copy_", "mkdir_", "rm_", "touch_", "chmod_", "truncate_",
    "apply_patch", "mcp_write", "mcp_edit",
)
_READ_PREFIXES = (
    "fs_read", "fs_dir", "fs_list", "fs_glob", "fs_grep", "fs_stat", "fs_tree",
    "read_", "list_", "grep_", "search_", "find_", "stat_", "view_", "show_",
    "inspect_", "mcp_read",
)
_READ_SUFFIXES = ("_read", "_list", "_search", "_stat", "_view")
_SHELL_SUFFIXES = ("_shell", "_terminal", "_exec")


def parse_level(value: Union[str, PermissionLevel]) -> PermissionLevel:
    """Normalize a level name/alias into a :class:`PermissionLevel`."""
    if isinstance(value, PermissionLevel):
        return value
    if not isinstance(value, str):
        raise ValueError(f"permission level must be a string or PermissionLevel, got {type(value).__name__}")
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _LEVEL_ALIASES:
        return _LEVEL_ALIASES[key]
    raise ValueError(f"unknown permission level: {value!r} (expected read_only, write, or shell)")


def classify_tool(tool: str) -> Optional[str]:
    """Return the capability tier for a tool name, or ``None`` if unknown.

    Matching is case-insensitive and understands namespaced tool names such as
    ``mcp__fs_read`` or ``core.fs_write`` by checking the trailing component.
    """
    if not isinstance(tool, str):
        raise TypeError("tool must be a string")
    name = tool.strip().lower()
    if not name:
        raise ValueError("tool must not be empty")

    candidates: List[str] = [name]
    for sep in ("__", ".", ":", "/"):
        if sep in name:
            tail = name.split(sep)[-1].strip()
            if tail and tail not in candidates:
                candidates.append(tail)

    for candidate in candidates:
        if candidate in SHELL_TOOLS:
            return CAPABILITY_SHELL
        if candidate in WRITE_TOOLS:
            return CAPABILITY_WRITE
        if candidate in READ_TOOLS:
            return CAPABILITY_READ

    # Heuristic fallback for tool names not present in the explicit sets.
    for candidate in candidates:
        if candidate.startswith(_SHELL_PREFIXES) or candidate.endswith(_SHELL_SUFFIXES):
            return CAPABILITY_SHELL
    for candidate in candidates:
        if candidate.startswith(_WRITE_PREFIXES):
            return CAPABILITY_WRITE
    for candidate in candidates:
        if candidate.startswith(_READ_PREFIXES) or candidate.endswith(_READ_SUFFIXES):
            return CAPABILITY_READ
    return None


def _normalize_patterns(patterns: Optional[Iterable[str]], field_name: str) -> Tuple[str, ...]:
    if patterns is None:
        return ()
    if isinstance(patterns, str):
        patterns = (patterns,)
    if isinstance(patterns, (bytes, bytearray)) or not isinstance(patterns, Iterable):
        raise TypeError(f"{field_name} must be an iterable of tool name patterns")
    cleaned: List[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"{field_name} patterns must be strings, got {type(pattern).__name__}")
        text = pattern.strip().lower()
        if not text:
            raise ValueError(f"{field_name} patterns must not be empty")
        if text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


@dataclass(frozen=True)
class PermissionProfile:
    """Immutable permission profile for one persona."""

    level: PermissionLevel = READ_ONLY
    allow: Tuple[str, ...] = field(default_factory=tuple)
    deny: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", parse_level(self.level))
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    @property
    def capabilities(self) -> frozenset:
        """Capabilities granted by the tier (read, write, shell)."""
        return _LEVEL_CAPABILITIES[self.level]


@dataclass(frozen=True)
class PermissionDecision:
    """Result of a permission check."""

    allowed: bool
    persona_id: str
    tool: str
    capability: Optional[str]
    reason: str
    profile_level: str = READ_ONLY.value
    matched_rule: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "persona_id": self.persona_id,
            "tool": self.tool,
            "capability": self.capability,
            "reason": self.reason,
            "profile_level": self.profile_level,
            "matched_rule": self.matched_rule,
        }


class PermissionDenied(Exception):
    """Raised by :meth:`PersonaPerms.require` when a tool call is not allowed."""

    def __init__(self, decision: PermissionDecision) -> None:
        self.decision = decision
        rule = f" rule={decision.matched_rule!r}" if decision.matched_rule else ""
        super().__init__(
            f"persona {decision.persona_id!r} is not permitted to use tool "
            f"{decision.tool!r}: {decision.reason}{rule} "
            f"(profile={decision.profile_level})"
        )


def _pattern_matches(pattern: str, tool_name: str) -> bool:
    return fnmatch.fnmatchcase(tool_name, pattern)


class PersonaPerms:
    """Thread-safe registry and enforcement point for persona tool permissions.

    Parameters
    ----------
    default_level:
        Tier used for personas without an explicit profile (default read_only).
    unknown_tool_policy:
        ``"deny"`` (default) or ``"allow"`` for tool names that cannot be
        classified into read/write/shell. Explicit allow/deny rules still apply.
    max_audit:
        Maximum number of audit entries kept in memory (0 disables the log).
    """

    def __init__(
        self,
        default_level: Union[str, PermissionLevel] = READ_ONLY,
        unknown_tool_policy: str = "deny",
        max_audit: int = 500,
    ) -> None:
        self._default_level = parse_level(default_level)
        if unknown_tool_policy not in ("deny", "allow"):
            raise ValueError("unknown_tool_policy must be 'deny' or 'allow'")
        if isinstance(max_audit, bool) or not isinstance(max_audit, int) or max_audit < 0:
            raise ValueError("max_audit must be a non-negative integer")
        self._unknown_tool_policy = unknown_tool_policy
        self._lock = threading.RLock()
        self._profiles: Dict[str, PermissionProfile] = {}
        self._audit: Deque[Dict[str, Any]] = deque(maxlen=max_audit if max_audit > 0 else 0)
        self._seq = 0
        self._checks = 0
        self._denials = 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _clean_persona(persona_id: str) -> str:
        if not isinstance(persona_id, str):
            raise ValueError("persona_id must be a non-empty string")
        cleaned = persona_id.strip()
        if not cleaned:
            raise ValueError("persona_id must be a non-empty string")
        return cleaned

    @staticmethod
    def _clean_tool(tool: str) -> str:
        if not isinstance(tool, str):
            raise ValueError("tool must be a non-empty string")
        cleaned = tool.strip()
        if not cleaned:
            raise ValueError("tool must be a non-empty string")
        return cleaned

    @property
    def default_level(self) -> PermissionLevel:
        return self._default_level

    @property
    def unknown_tool_policy(self) -> str:
        return self._unknown_tool_policy

    # ---------------------------------------------------------------- profiles
    def set_level(self, persona_id: str, level: Union[str, PermissionLevel]) -> PermissionProfile:
        """Assign a tiered profile to a persona, clearing extra rules."""
        return self.set_profile(persona_id, level)

    def set_profile(
        self,
        persona_id: str,
        level: Union[str, PermissionLevel] = READ_ONLY,
        allow: Optional[Iterable[str]] = None,
        deny: Optional[Iterable[str]] = None,
    ) -> PermissionProfile:
        """Create or replace a persona's profile. Returns the stored profile."""
        pid = self._clean_persona(persona_id)
        profile = PermissionProfile(level=parse_level(level), allow=allow or (), deny=deny or ())
        with self._lock:
            self._profiles[pid] = profile
        return profile

    def set_profile_object(self, persona_id: str, profile: PermissionProfile) -> PermissionProfile:
        """Store an existing :class:`PermissionProfile` for a persona."""
        pid = self._clean_persona(persona_id)
        if not isinstance(profile, PermissionProfile):
            raise TypeError("profile must be a PermissionProfile")
        with self._lock:
            self._profiles[pid] = profile
        return profile

    def load_profiles(self, profiles: Mapping[str, Any]) -> int:
        """Bulk-load profiles from a mapping.

        Values may be a level name/alias, a :class:`PermissionProfile`, or a
        dict with ``level``, ``allow`` and ``deny`` keys.
        """
        if not isinstance(profiles, Mapping):
            raise TypeError("profiles must be a mapping of persona_id -> profile")
        loaded = 0
        for pid, spec in profiles.items():
            if isinstance(spec, PermissionProfile):
                self.set_profile_object(pid, spec)
            elif isinstance(spec, Mapping):
                unknown = set(spec) - {"level", "allow", "deny"}
                if unknown:
                    raise ValueError(f"unknown profile keys for {pid!r}: {sorted(unknown)}")
                self.set_profile(
                    pid,
                    spec.get("level", READ_ONLY),
                    allow=spec.get("allow", ()),
                    deny=spec.get("deny", ()),
                )
            elif isinstance(spec, (str, PermissionLevel)):
                self.set_profile(pid, spec)
            else:
                raise TypeError(f"invalid profile spec for {pid!r}: {type(spec).__name__}")
            loaded += 1
        return loaded

    def remove_profile(self, persona_id: str) -> bool:
        """Remove an explicit profile; the persona reverts to the default level."""
        pid = self._clean_persona(persona_id)
        with self._lock:
            return self._profiles.pop(pid, None) is not None

    def clear_profiles(self) -> int:
        """Remove every explicit profile. Returns how many were removed."""
        with self._lock:
            count = len(self._profiles)
            self._profiles.clear()
            return count

    def has_profile(self, persona_id: str) -> bool:
        pid = self._clean_persona(persona_id)
        with self._lock:
            return pid in self._profiles

    def get_profile(self, persona_id: str) -> PermissionProfile:
        """Return the persona's explicit profile or the default profile."""
        pid = self._clean_persona(persona_id)
        with self._lock:
            return self._profiles.get(pid, PermissionProfile(level=self._default_level))

    def profiles(self) -> Dict[str, PermissionProfile]:
        """Return a copy of all explicit profiles."""
        with self._lock:
            return dict(self._profiles)

    # ------------------------------------------------------------- enforcement
    def check(self, persona_id: str, tool: str) -> PermissionDecision:
        """Decide whether ``persona_id`` may use ``tool`` and record the decision."""
        pid = self._clean_persona(persona_id)
        tool_name = self._clean_tool(tool)
        norm_tool = tool_name.lower()

        with self._lock:
            profile = self._profiles.get(pid, PermissionProfile(level=self._default_level))
            decision = self._evaluate(pid, tool_name, norm_tool, profile)
            self._checks += 1
            if not decision.allowed:
                self._denials += 1
            if self._audit.maxlen:
                self._seq += 1
                entry = {
                    "seq": self._seq,
                    "timestamp": time.time(),
                    "persona_id": pid,
                    "tool": tool_name,
                    "capability": decision.capability,
                    "allowed": decision.allowed,
                    "reason": decision.reason,
                    "matched_rule": decision.matched_rule,
                    "profile_level": decision.profile_level,
                }
                self._audit.append(entry)
        return decision

    def _evaluate(
        self,
        persona_id: str,
        tool_name: str,
        norm_tool: str,
        profile: PermissionProfile,
    ) -> PermissionDecision:
        capability = classify_tool(norm_tool)

        def make(allowed: bool, reason: str, matched_rule: Optional[str] = None) -> PermissionDecision:
            return PermissionDecision(
                allowed=allowed,
                persona_id=persona_id,
                tool=tool_name,
                capability=capability,
                reason=reason,
                profile_level=profile.level.value,
                matched_rule=matched_rule,
            )

        # Explicit deny rules always win over everything else.
        for pattern in profile.deny:
            if _pattern_matches(pattern, norm_tool):
                return make(False, "denied_by_rule", pattern)

        # Explicit allow rules can grant a specific tool below the tier.
        for pattern in profile.allow:
            if _pattern_matches(pattern, norm_tool):
                return make(True, "allowed_by_rule", pattern)

        if capability is None:
            if self._unknown_tool_policy == "allow":
                return make(True, "unknown_tool_allowed")
            return make(False, "unknown_tool")

        if capability in profile.capabilities:
            return make(True, "capability_granted")
        return make(False, "capability_not_granted")

    def is_allowed(self, persona_id: str, tool: str) -> bool:
        """Boolean convenience wrapper around :meth:`check`."""
        return self.check(persona_id, tool).allowed

    def require(self, persona_id: str, tool: str) -> PermissionDecision:
        """Return the decision if allowed, otherwise raise :class:`PermissionDenied`."""
        decision = self.check(persona_id, tool)
        if not decision.allowed:
            raise PermissionDenied(decision)
        return decision

    def guard(
        self,
        persona_id: str,
        tool: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Call ``fn(*args, **kwargs)`` only if the persona may use ``tool``."""
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.require(persona_id, tool)
        return fn(*args, **kwargs)

    def wrap(self, persona_id: str, tool: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that enforces the permission before each wrapped call."""
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            if not callable(fn):
                raise TypeError("wrapped object must be callable")

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                self.require(persona_id, tool)
                return fn(*args, **kwargs)

            return wrapper

        return decorator

    # -------------------------------------------------------------------- audit
    def audit_log(self, limit: Optional[int] = None, persona_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return audit entries (oldest first), optionally filtered/limited."""
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        pid_filter = self._clean_persona(persona_id) if persona_id is not None else None
        with self._lock:
            entries = [dict(entry) for entry in self._audit]
        if pid_filter is not None:
            entries = [entry for entry in entries if entry["persona_id"] == pid_filter]
        if limit is not None:
            entries = entries[-limit:] if limit else []
        return entries

    def clear_audit(self) -> None:
        with self._lock:
            self._audit.clear()

    @property
    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "checks": self._checks,
                "allowed": self._checks - self._denials,
                "denials": self._denials,
                "audit_entries": len(self._audit),
                "profiles": len(self._profiles),
            }

    def snapshot(self) -> Dict[str, Any]:
        """Serialize configuration and counters (without the audit log)."""
        with self._lock:
            return {
                "default_level": self._default_level.value,
                "unknown_tool_policy": self._unknown_tool_policy,
                "max_audit": self._audit.maxlen or 0,
                "profiles": {
                    pid: {
                        "level": profile.level.value,
                        "allow": list(profile.allow),
                        "deny": list(profile.deny),
                    }
                    for pid, profile in self._profiles.items()
                },
                "stats": {
                    "checks": self._checks,
                    "allowed": self._checks - self._denials,
                    "denials": self._denials,
                },
            }


def _self_test() -> int:
    checks = 0

    def expect(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    perms = PersonaPerms(default_level="read_only")
    perms.set_profile("researcher", "read_only")
    perms.set_profile("coder", "write")
    perms.set_profile("operator", "shell")

    expect(perms.check("researcher", "fs_read").allowed, "read-only should allow fs_read")
    expect(not perms.check("researcher", "fs_write").allowed, "read-only must deny fs_write")
    expect(not perms.check("researcher", "terminal_runner").allowed, "read-only must deny shell")
    expect(perms.check("coder", "fs_edit").allowed, "write should allow fs_edit")
    expect(not perms.check("coder", "terminal_runner").allowed, "write must deny shell")
    expect(perms.check("operator", "terminal_runner").allowed, "shell should allow terminal_runner")
    expect(perms.check("operator", "fs_read").allowed, "shell implies read")
    expect(perms.check("operator", "fs_write").allowed, "shell implies write")
    expect(perms.check("stranger", "fs_read").allowed, "default read-only allows reads")
    expect(not perms.is_allowed("researcher", "totally_unknown_tool"), "unknown tools denied by default")

    perms.set_profile("researcher", "read_only", allow=("terminal_run*",), deny=("terminal_runner",))
    expect(not perms.check("researcher", "terminal_runner").allowed, "deny beats allow")
    expect(perms.check("researcher", "terminal_run").allowed, "allow pattern grants a tool")

    raised = False
    try:
        perms.require("coder", "bash")
    except PermissionDenied as exc:
        raised = exc.decision.reason == "capability_not_granted"
    expect(raised, "require must raise PermissionDenied")

    called = {"count": 0}

    def destructive() -> str:
        called["count"] += 1
        return "ran"

    try:
        perms.guard("coder", "terminal_runner", destructive)
    except PermissionDenied:
        pass
    expect(called["count"] == 0, "guard must not invoke fn when denied")
    expect(perms.guard("operator", "terminal_runner", destructive) == "ran", "guard invokes allowed fn")

    wrapped = perms.wrap("coder", "fs_write")(lambda text: text.upper())
    expect(wrapped("ok") == "OK", "wrap should delegate when allowed")

    expect(classify_tool("fs_read") == CAPABILITY_READ, "fs_read classification")
    expect(classify_tool("fs_write") == CAPABILITY_WRITE, "fs_write classification")
    expect(classify_tool("terminal_runner") == CAPABILITY_SHELL, "terminal classification")
    expect(classify_tool("mcp__fs_read") == CAPABILITY_READ, "namespaced classification")
    expect(classify_tool("mystery_tool") is None, "unknown classification")

    log = perms.audit_log(persona_id="researcher")
    expect(len(log) >= 3 and all(entry["persona_id"] == "researcher" for entry in log), "audit filter")
    snap = perms.snapshot()
    expect(snap["profiles"]["operator"]["level"] == "shell", "snapshot captures profiles")

    print(f"APEX2-007 self-test PASS ({checks} checks)")
    print(TOKEN)
    return 0


def main() -> int:
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())
