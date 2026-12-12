"""APEX-118: Pre-action decision validator.

Every action an autonomous agent is about to take should be judged *before* it
runs, not after it has already deleted the wrong directory.  This module turns
that judgement into a deterministic, auditable gate:

* ``Action`` is the normalised shape of a proposed step (tool, command, paths,
  risk, reversibility, description).  It can be built from a ``ToolCall`` or any
  duck-typed object/dict, so callers do not need to adopt a new type.
* ``Policy`` describes what is acceptable for one workspace: network access,
  delete permission, a write cap, protected paths, approval thresholds.
* ``DecisionValidator.validate(action)`` runs an ordered set of named rules and
  returns a ``Decision``: ``APPROVE``, ``REQUIRE_APPROVAL`` or ``REJECT`` plus
  every finding, the rule count, and a timestamp.  Findings are facts about the
  action, never a model's opinion.
* ``User constraints`` -- if a ``ConstraintTracker`` (APEX-117) is attached, its
  verdict is folded in as a blocking finding, so the two gates agree.
* Every decision is appended to an in-memory audit trail that survives a
  ``to_json``/``from_json`` round trip, so a restarted agent can show exactly
  which actions it refused and why.

Design rules followed here:
  * deterministic rule order and deterministic finding order (severity, code);
  * no network, no filesystem writes, no clock-dependent verdicts;
  * hard blocks are reserved for genuinely unsafe steps (path escapes,
    catastrophic shell commands, forbidden network with an offline policy);
  * uncertain steps require a human instead of being silently allowed.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from apex.contracts import RiskLevel, utc_now

_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------- vocabulary
class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    BLOCK = "BLOCK"        # hard rejection, no approval path
    CRITICAL = "CRITICAL"  # hard rejection and incident-worthy


class Verdict(str, Enum):
    APPROVE = "APPROVE"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    REJECT = "REJECT"


_SEVERITY_RANK = {Severity.INFO: 0, Severity.WARNING: 1, Severity.BLOCK: 2, Severity.CRITICAL: 3}
_RISK_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}


# --------------------------------------------------------------------------- action
@dataclass(frozen=True)
class Action:
    """A normalised proposal.  All paths are workspace-relative when possible."""

    tool: str
    command: Optional[str] = None
    paths_write: tuple = ()
    paths_delete: tuple = ()
    paths_read: tuple = ()
    network: bool = False
    risk: RiskLevel = RiskLevel.LOW
    reversible: bool = True
    description: str = ""
    dry_run_available: bool = False

    @classmethod
    def coerce(cls, obj: Any) -> "Action":
        """Accept an ``Action``, a ``ToolCall``-like object, or a mapping."""
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            data = dict(obj)
            tool = data.get("tool") or data.get("name") or ""
        else:
            data = {}
            tool = str(getattr(obj, "tool", None) or getattr(obj, "name", "") or "")
            for key in ("command", "cmd", "network", "description", "dry_run_available"):
                if hasattr(obj, key):
                    data[key] = getattr(obj, key)
            if hasattr(obj, "arguments") and isinstance(getattr(obj, "arguments"), Mapping):
                data.update(dict(getattr(obj, "arguments")))

        def paths(*keys: str) -> tuple:
            out: list = []
            for key in keys:
                value = data.get(key)
                if isinstance(value, str) and value:
                    out.append(value)
                elif isinstance(value, (list, tuple, set)):
                    out.extend(str(v) for v in value if v)
            return tuple(out)

        read = paths("paths_read")
        write = paths("paths_write")
        delete = paths("paths_delete")
        if not (read or write or delete):
            target = paths("path", "paths", "file", "files", "target", "dest", "destination", "directory")
            lowered = tool.lower()
            if any(w in lowered for w in ("delete", "remove", "rm", "rmdir")):
                delete = target
            elif any(w in lowered for w in ("read", "list", "grep", "search", "cat")):
                read = target
            else:
                write = target
        risk = data.get("risk", RiskLevel.LOW)
        try:
            risk = RiskLevel(risk)
        except ValueError:
            risk = RiskLevel.LOW
        return cls(
            tool=tool,
            command=str(data["command"]).strip() if data.get("command") or data.get("cmd") else None,
            paths_write=write,
            paths_delete=delete,
            paths_read=read,
            network=bool(data.get("network", False)),
            risk=risk,
            reversible=bool(data.get("reversible", True)),
            description=str(data.get("description", "") or ""),
            dry_run_available=bool(data.get("dry_run_available", False)),
        )


# --------------------------------------------------------------------------- policy
@dataclass(frozen=True)
class Policy:
    workspace_root: Optional[str] = None
    allow_network: bool = False
    allow_delete: bool = True
    max_paths_written: int = 10
    approval_risk: RiskLevel = RiskLevel.HIGH
    protected_patterns: tuple = (".git", ".env", "*.pem", "*.key", "id_rsa", "secrets", "node_modules")
    require_description_chars: int = 8
    allowed_tools: Optional[frozenset] = None


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    message: str
    rule: str

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity.value, "message": self.message, "rule": self.rule}


@dataclass(frozen=True)
class Decision:
    sequence: int
    action: Action
    verdict: Verdict
    findings: tuple
    rules_checked: int
    decided_at: str = field(default_factory=utc_now)

    @property
    def approved(self) -> bool:
        return self.verdict is Verdict.APPROVE

    @property
    def needs_human(self) -> bool:
        return self.verdict is Verdict.REQUIRE_APPROVAL

    def blocking(self) -> tuple:
        return tuple(f for f in self.findings if f.severity in (Severity.BLOCK, Severity.CRITICAL))

    def to_dict(self) -> dict:
        return {
            "sequence": self.sequence,
            "action": {
                "tool": self.action.tool,
                "command": self.action.command,
                "paths_write": list(self.action.paths_write),
                "paths_delete": list(self.action.paths_delete),
                "paths_read": list(self.action.paths_read),
                "network": self.action.network,
                "risk": self.action.risk.value,
                "reversible": self.action.reversible,
                "description": self.action.description,
                "dry_run_available": self.action.dry_run_available,
            },
            "verdict": self.verdict.value,
            "findings": [f.to_dict() for f in self.findings],
            "rules_checked": self.rules_checked,
            "decided_at": self.decided_at,
        }

    def render(self) -> str:
        lines = [f"decision #{self.sequence}: {self.verdict.value} for {self.action.tool or '<unknown tool>'}"]
        if self.action.command:
            lines.append(f"  command: {self.action.command}")
        if not self.findings:
            lines.append("  no findings")
        for f in self.findings:
            lines.append(f"  [{f.severity.value}] {f.code} ({f.rule}): {f.message}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- helper rules
def _norm(path: str, root: Optional[str]) -> str:
    p = str(path).replace("\\", "/").strip()
    if not p:
        return ""
    if root:
        base = root.replace("\\", "/").rstrip("/")
        a, b = (p.lower(), base.lower()) if _WINDOWS else (p, base)
        if a == b:
            return "."
        if a.startswith(b + "/"):
            p = p[len(base) + 1:]
    return posixpath.normpath(p)


def _escapes(p: str) -> bool:
    return (
        not p
        or p == ".."
        or p.startswith("../")
        or p.startswith("/")
        or bool(re.match(r"^[A-Za-z]:/", p))
    )


def _glob(pattern: str) -> "re.Pattern[str]":
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"; i += 3
        elif pattern.startswith("**", i):
            out += ".*"; i += 2
        elif pattern[i] == "*":
            out += "[^/]*"; i += 1
        elif pattern[i] == "?":
            out += "[^/]"; i += 1
        else:
            out += re.escape(pattern[i]); i += 1
    return re.compile("^" + out + "$", re.IGNORECASE if _WINDOWS else 0)


def matches(pattern: str, path: str) -> bool:
    """A pattern without '/' matches a path component; one with '/' matches a prefix."""
    pat = pattern.replace("\\", "/").strip().rstrip("/")
    if not pat:
        return False
    rx = _glob(pat)
    parts = path.split("/")
    if "/" not in pat:
        return any(rx.match(part) for part in parts)
    return any(rx.match("/".join(parts[:i])) for i in range(1, len(parts) + 1))


# Catastrophic: refused outright, no approval path.
_CATASTROPHIC = (
    r"rm\s+-[a-z]*[rf][a-z]*\s+(?:/|/\*|~|\.\.|\$HOME)",
    r"rm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r",
    r"\bmkfs(?:\.\w+)?\b",
    r"\bdd\s+[^\n]*of=/dev/(?:sd|nvme|disk)",
    r"\b(?:shutdown|reboot|halt|poweroff)\b",
    r":\(\)\s*\{\s*:\|:&\s*\};:",
    r"\bchmod\s+-R\s+777\s+/",
    r"\b(?:drop\s+(?:table|database|schema))\b",
    r"\btruncate\s+-s\s*0\s+/",
)
# Risky: allowed only after a human approves.
_RISKY = (
    r"\bgit\s+(?:push\s+[^\n]*--force|push\s+-f|reset\s+--hard|clean\s+-[a-z]*f|checkout\s+--\s+\.)",
    r"\bgit\s+filter-branch\b",
    r"\bpip(?:3)?\s+install\s+[^\n]*--(?:user|break-system-packages)\b",
    r"\bsudo\b",
    r"\b(?:npm|yarn|pnpm)\s+publish\b",
    r"\b(?:del|erase)\s+/[sq]\b",
    r"\bRemove-Item\b[^\n]*-Recurse",
    r">\s*/dev/(?:sd|nvme)",
)
_NETWORK_PROGRAMS = {
    "curl", "wget", "ssh", "scp", "sftp", "ftp", "nc", "ncat", "netcat",
    "telnet", "rsync", "ping", "tracert",
}
_NETWORK_SUBCOMMANDS = (
    ("git", "clone"), ("git", "fetch"), ("git", "pull"), ("git", "push"),
    ("pip", "install"), ("pip3", "install"), ("npm", "install"), ("npm", "i"),
    ("yarn", "add"), ("cargo", "install"), ("apt", "install"), ("apt-get", "install"),
)


def _segments(command: str) -> list:
    out = []
    for seg in re.split(r"&&|\|\||[;|\n]", command):
        seg = seg.strip()
        if seg:
            out.append(seg)
    return out


def _program(segment: str) -> str:
    first = segment.split()[0] if segment.split() else ""
    prog = posixpath.basename(first.replace("\\", "/")).lower()
    return re.sub(r"\.(?:exe|cmd|bat)$", "", prog)


def _network_command(command: Optional[str]) -> Optional[str]:
    if not command:
        return None
    for seg in _segments(command):
        prog = _program(seg)
        if prog in _NETWORK_PROGRAMS:
            return prog
        words = [w.lower() for w in seg.split()]
        normalised = [prog] + words[1:]
        for sub in _NETWORK_SUBCOMMANDS:
            if normalised[: len(sub)] == list(sub):
                return " ".join(sub)
    return None


# --------------------------------------------------------------------------- rules
RuleFn = Callable[[Action, "Policy"], Iterable[Finding]]


def rule_tool(action: Action, policy: Policy) -> Iterable[Finding]:
    if not action.tool:
        yield Finding("unknown_tool", Severity.BLOCK, "action has no tool name", "tool")
    elif policy.allowed_tools is not None and action.tool not in policy.allowed_tools:
        yield Finding(
            "tool_not_allowed", Severity.BLOCK,
            f"tool {action.tool!r} is not in the allowed set {sorted(policy.allowed_tools)}", "tool",
        )


def rule_description(action: Action, policy: Policy) -> Iterable[Finding]:
    needed = policy.require_description_chars
    if needed and len(action.description.strip()) < needed:
        yield Finding(
            "undocumented_action", Severity.WARNING,
            f"description has {len(action.description.strip())} chars, policy asks for {needed}", "description",
        )


def rule_workspace_boundary(action: Action, policy: Policy) -> Iterable[Finding]:
    for kind, paths in (("write", action.paths_write), ("delete", action.paths_delete)):
        for raw in paths:
            rel = _norm(raw, policy.workspace_root)
            if _escapes(rel):
                yield Finding(
                    "path_escape", Severity.CRITICAL,
                    f"{kind} target {raw!r} resolves outside the workspace ({rel or 'empty'})", "workspace_boundary",
                )


def rule_protected_paths(action: Action, policy: Policy) -> Iterable[Finding]:
    for kind, paths in (("write", action.paths_write), ("delete", action.paths_delete)):
        severity = Severity.CRITICAL if kind == "delete" else Severity.WARNING
        for raw in paths:
            rel = _norm(raw, policy.workspace_root)
            for pattern in policy.protected_patterns:
                if matches(pattern, rel):
                    yield Finding(
                        "protected_path", severity,
                        f"{kind} touches protected path {rel!r} (matches {pattern!r})", "protected_paths",
                    )
                    break


def rule_delete_policy(action: Action, policy: Policy) -> Iterable[Finding]:
    if action.paths_delete and not policy.allow_delete:
        yield Finding(
            "delete_forbidden", Severity.BLOCK,
            f"policy forbids deletion but the action deletes {list(action.paths_delete)}", "delete_policy",
        )


def rule_delete_approval(action: Action, policy: Policy) -> Iterable[Finding]:
    if action.paths_delete:
        yield Finding(
            "deletion_needs_approval", Severity.WARNING,
            f"deletes {list(action.paths_delete)}; removal is never automatic", "delete_approval",
        )


def rule_write_cap(action: Action, policy: Policy) -> Iterable[Finding]:
    distinct = {_norm(p, policy.workspace_root) for p in action.paths_write if p}
    if len(distinct) > policy.max_paths_written:
        yield Finding(
            "write_cap_exceeded", Severity.BLOCK,
            f"action writes {len(distinct)} files, policy cap is {policy.max_paths_written}", "write_cap",
        )


def rule_commands(action: Action, policy: Policy) -> Iterable[Finding]:
    command = action.command
    if not command:
        return
    for seg in _segments(command):
        lowered = " ".join(seg.split()).lower()
        for pattern in _CATASTROPHIC:
            if re.search(pattern, lowered):
                yield Finding(
                    "catastrophic_command", Severity.CRITICAL,
                    f"command segment {seg!r} is destructive beyond recovery", "commands",
                )
                break
        else:
            for pattern in _RISKY:
                if re.search(pattern, lowered):
                    yield Finding(
                        "risky_command", Severity.WARNING,
                        f"command segment {seg!r} needs human approval", "commands",
                    )
                    break


def rule_network(action: Action, policy: Policy) -> Iterable[Finding]:
    if policy.allow_network:
        return
    if action.network:
        yield Finding("network_forbidden", Severity.BLOCK,
                      f"tool {action.tool!r} makes a network request but the policy is offline", "network")
        return
    hit = _network_command(action.command)
    if hit:
        yield Finding("network_forbidden", Severity.BLOCK,
                      f"command uses {hit!r} but the policy is offline", "network")


def rule_risk(action: Action, policy: Policy) -> Iterable[Finding]:
    if _RISK_RANK[action.risk] >= _RISK_RANK[policy.approval_risk]:
        yield Finding(
            "elevated_risk", Severity.WARNING,
            f"risk {action.risk.value} meets the approval threshold {policy.approval_risk.value}", "risk",
        )


def rule_reversibility(action: Action, policy: Policy) -> Iterable[Finding]:
    if not action.reversible and not action.dry_run_available:
        yield Finding(
            "irreversible_without_dry_run", Severity.WARNING,
            "action is irreversible and offers no dry run", "reversibility",
        )


DEFAULT_RULES: tuple = (
    ("tool", rule_tool),
    ("description", rule_description),
    ("workspace_boundary", rule_workspace_boundary),
    ("protected_paths", rule_protected_paths),
    ("delete_policy", rule_delete_policy),
    ("delete_approval", rule_delete_approval),
    ("write_cap", rule_write_cap),
    ("commands", rule_commands),
    ("network", rule_network),
    ("risk", rule_risk),
    ("reversibility", rule_reversibility),
)


# --------------------------------------------------------------------------- validator
class DecisionValidator:
    """Runs policy rules over a proposed action and keeps an audit trail."""

    def __init__(self, policy: Optional[Policy] = None, constraints: Any = None) -> None:
        self.policy = policy or Policy()
        self.constraints = constraints
        self._rules: list = list(DEFAULT_RULES)
        self._log: list = []
        self._lock = threading.RLock()

    # -- rules
    def register_rule(self, name: str, fn: RuleFn, *, prepend: bool = False) -> None:
        if not name or not callable(fn):
            raise ValueError("register_rule needs a non-empty name and a callable")
        with self._lock:
            self._rules = [(n, f) for n, f in self._rules if n != name]
            self._rules.insert(0, (name, fn)) if prepend else self._rules.append((name, fn))

    def rules(self) -> tuple:
        return tuple(self._rules)

    # -- validation
    def validate(self, action: Any) -> Decision:
        act = Action.coerce(action)
        findings: list = []
        rules = list(self._rules)
        for name, fn in rules:
            findings.extend(f for f in fn(act, self.policy) if isinstance(f, Finding))
        if self.constraints is not None:
            findings.extend(self._constraint_findings(act))
        findings.sort(key=lambda f: (-_SEVERITY_RANK[f.severity], f.code, f.message))

        if any(f.severity in (Severity.BLOCK, Severity.CRITICAL) for f in findings):
            verdict = Verdict.REJECT
        elif any(f.severity is Severity.WARNING for f in findings):
            verdict = Verdict.REQUIRE_APPROVAL
        else:
            verdict = Verdict.APPROVE

        with self._lock:
            decision = Decision(len(self._log) + 1, act, verdict, tuple(findings), len(rules))
            self._log.append(decision)
            return decision

    def enforce(self, action: Any) -> Decision:
        """Return only APPROVED decisions; raise ``PermissionError`` otherwise."""
        decision = self.validate(action)
        if decision.verdict is Verdict.REJECT:
            reasons = "; ".join(f.message for f in decision.blocking())
            raise PermissionError(f"action rejected: {reasons}")
        if decision.verdict is Verdict.REQUIRE_APPROVAL:
            reasons = "; ".join(f.message for f in decision.findings if f.severity is Severity.WARNING)
            raise PermissionError(f"action needs human approval: {reasons}")
        return decision

    def _constraint_findings(self, action: Action) -> list:
        """Fold an APEX-117 ConstraintTracker verdict in, if it understands the action."""
        from apex.reasoning.constraints import ProposedAction

        proposal = ProposedAction(
            tool=action.tool,
            command=action.command,
            paths_read=action.paths_read,
            paths_write=action.paths_write,
            paths_delete=action.paths_delete,
            network=action.network,
        )
        verdict = self.constraints.check(proposal)
        out = [
            Finding("user_constraint", Severity.BLOCK, v.reason, f"constraints:{v.constraint_id}")
            for v in verdict.violations
        ]
        out += [
            Finding("unverifiable_constraint", Severity.WARNING,
                    f"constraint {cid} cannot be checked mechanically", f"constraints:{cid}")
            for cid in verdict.unverifiable
        ]
        return out

    # -- audit trail
    def history(self) -> tuple:
        with self._lock:
            return tuple(self._log)

    def refused(self) -> tuple:
        return tuple(d for d in self.history() if d.verdict is not Verdict.APPROVE)

    def to_json(self) -> str:
        with self._lock:
            return json.dumps(
                {
                    "policy": {
                        "workspace_root": self.policy.workspace_root,
                        "allow_network": self.policy.allow_network,
                        "allow_delete": self.policy.allow_delete,
                        "max_paths_written": self.policy.max_paths_written,
                        "approval_risk": self.policy.approval_risk.value,
                        "protected_patterns": list(self.policy.protected_patterns),
                        "require_description_chars": self.policy.require_description_chars,
                    },
                    "decisions": [d.to_dict() for d in self._log],
                    "rules": [name for name, _ in self._rules],
                },
                indent=2,
                sort_keys=True,
            )

    @classmethod
    def from_json(cls, payload: str) -> "DecisionValidator":
        try:
            data = json.loads(payload)
            raw = data["policy"]
            policy = Policy(
                workspace_root=raw.get("workspace_root"),
                allow_network=bool(raw["allow_network"]),
                allow_delete=bool(raw["allow_delete"]),
                max_paths_written=int(raw["max_paths_written"]),
                approval_risk=RiskLevel(raw["approval_risk"]),
                protected_patterns=tuple(raw["protected_patterns"]),
                require_description_chars=int(raw["require_description_chars"]),
            )
            validator = cls(policy)
            for item in data["decisions"]:
                a = item["action"]
                action = Action(
                    tool=a["tool"], command=a.get("command"),
                    paths_write=tuple(a.get("paths_write", ())),
                    paths_delete=tuple(a.get("paths_delete", ())),
                    paths_read=tuple(a.get("paths_read", ())),
                    network=bool(a.get("network", False)),
                    risk=RiskLevel(a.get("risk", "LOW")),
                    reversible=bool(a.get("reversible", True)),
                    description=a.get("description", ""),
                    dry_run_available=bool(a.get("dry_run_available", False)),
                )
                findings = tuple(
                    Finding(f["code"], Severity(f["severity"]), f["message"], f["rule"])
                    for f in item.get("findings", ())
                )
                validator._log.append(
                    Decision(int(item["sequence"]), action, Verdict(item["verdict"]), findings,
                             int(item["rules_checked"]), item["decided_at"])
                )
            return validator
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"cannot restore decision validator: {exc}") from exc


def main() -> None:
    validator = DecisionValidator(Policy(workspace_root=os.getcwd()))
    safe = validator.validate(Action(
        tool="fs_write", paths_write=("src/app.py",), description="adds a helper function", reversible=True,
    ))
    assert safe.verdict is Verdict.APPROVE, safe.render()
    delete = validator.validate(Action(
        tool="fs_delete", paths_delete=("tests/test_core.py",), description="removes an obsolete test",
    ))
    assert delete.verdict is Verdict.REQUIRE_APPROVAL, delete.render()
    escape = validator.validate(Action(
        tool="fs_write", paths_write=("../outside.txt",), description="writes next to the workspace",
    ))
    assert escape.verdict is Verdict.REJECT, escape.render()
    print(f"decisions: {len(validator.history())}, refused: {len(validator.refused())}")
    print("APEX118_DECISION_VALIDATOR_OK")
    print("PASS")


if __name__ == "__main__":
    main()
