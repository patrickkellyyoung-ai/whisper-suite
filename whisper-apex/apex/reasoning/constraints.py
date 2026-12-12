"""Hard user constraint tracker (APEX-117).

Users give agents hard rules ("never touch tests/", "only edit files under src/", "don't run rm -rf", "no network",
"change at most 3 files").  Agents forget such rules mid-task; this module makes them durable and enforceable.

* ``ConstraintTracker.ingest(text)`` parses firm language into structured constraints.  Soft wording ("prefer",
  "try to", "if possible", "ideally") is reported in ``ParseResult.ignored`` and never becomes a hard rule.
* ``check(action)`` / ``enforce(action)`` test a ``ProposedAction`` (tool call) against every ACTIVE constraint and
  explain each violation; ``record(action)`` accounts for executed changes (needed by the file-count cap).
* Constraints can be revoked or superseded by later user messages; every change is kept in an append-only
  ``events`` history.  ``render_for_prompt()`` keeps the active rules in front of the model, ``to_json`` /
  ``from_json`` make them survive restarts, ``conflicts()`` flags contradictory rules.

Rules that cannot be checked mechanically ("always explain your changes") are stored as ``REQUIRE_NOTE`` and are
reported as ``unverifiable`` instead of being silently treated as satisfied.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Sequence

from apex.contracts import ApexError, ToolCall, utc_now

_WINDOWS = os.name == "nt"


class Kind(str, Enum):
    FORBID_PATH = "FORBID_PATH"
    ALLOW_ONLY_PATH = "ALLOW_ONLY_PATH"
    FORBID_COMMAND = "FORBID_COMMAND"
    FORBID_NETWORK = "FORBID_NETWORK"
    MAX_FILES_CHANGED = "MAX_FILES_CHANGED"
    REQUIRE_NOTE = "REQUIRE_NOTE"


OPS = ("read", "write", "delete")
NETWORK_PROGRAMS = {"curl", "wget", "ssh", "scp", "sftp", "ftp", "nc", "ncat", "netcat", "telnet", "rsync"}
NETWORK_SUBCOMMANDS = {("git", "clone"), ("git", "fetch"), ("git", "pull"), ("git", "push"), ("pip", "install"),
                       ("pip3", "install"), ("npm", "install"), ("npm", "i"), ("yarn", "add"), ("cargo", "install"),
                       ("python", "-m", "pip", "install")}
NETWORK_TOOLS = {"browser", "http", "fetch", "web_fetch", "web_search", "download"}


# ----------------------------------------------------------------------------- paths
def _norm(path: str, root: Optional[str] = None) -> str:
    """Forward-slash, normalized, workspace-relative when possible; '' when it escapes or is outside the root."""
    p = str(path).replace("\\", "/").strip()
    if not p:
        return ""
    if root:
        r = root.replace("\\", "/").rstrip("/")
        a, b = (p.lower(), r.lower()) if _WINDOWS else (p, r)
        if a == b:
            return "."
        if a.startswith(b + "/"):
            p = p[len(r) + 1:]
    p = posixpath.normpath(p)
    return p


def _outside(p: str) -> bool:
    return p == ".." or p.startswith("../") or p.startswith("/") or bool(re.match(r"^[A-Za-z]:/", p))


def _fold(s: str) -> str:
    return s.lower() if _WINDOWS else s


def _glob_to_re(glob: str) -> "re.Pattern[str]":
    i, out = 0, ""
    while i < len(glob):
        c = glob[i]
        if glob.startswith("**/", i):
            out += "(?:.*/)?"; i += 3
        elif glob.startswith("**", i):
            out += ".*"; i += 2
        elif c == "*":
            out += "[^/]*"; i += 1
        elif c == "?":
            out += "[^/]"; i += 1
        else:
            out += re.escape(c); i += 1
    return re.compile("^" + out + "$", re.IGNORECASE if _WINDOWS else 0)


def path_matches(pattern: str, path: str) -> bool:
    """A pattern with no '/' matches any path COMPONENT (``.env``, ``node_modules``, ``*.pem``); one with '/' is
    anchored at the workspace root and also covers everything beneath a matching directory (``src/gen``)."""
    pat = pattern.replace("\\", "/").strip().rstrip("/")
    if not pat:
        return False
    p = posixpath.normpath(path.replace("\\", "/"))
    if "/" not in pat:
        rx = _glob_to_re(pat)
        return any(rx.match(part) for part in p.split("/"))
    rx = _glob_to_re(pat)
    parts = p.split("/")
    return any(rx.match("/".join(parts[:i])) for i in range(1, len(parts) + 1))


# ----------------------------------------------------------------------------- data model
@dataclass(frozen=True)
class Constraint:
    id: str
    kind: Kind
    text: str
    params: Mapping[str, Any]
    source: str = "user"
    created_seq: int = 0
    active: bool = True
    superseded_by: Optional[str] = None

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind.value, "text": self.text, "params": json.loads(json.dumps(self.params)),
                "source": self.source, "created_seq": self.created_seq, "active": self.active,
                "superseded_by": self.superseded_by}


@dataclass(frozen=True)
class ProposedAction:
    tool: str
    command: Optional[str] = None
    paths_read: tuple = ()
    paths_write: tuple = ()
    paths_delete: tuple = ()
    network: bool = False
    description: str = ""

    @classmethod
    def from_tool_call(cls, call: ToolCall) -> "ProposedAction":
        """Map a ``ToolCall`` onto an action using the usual argument names (path/paths/file/command/url ...)."""
        a = call.arguments or {}
        name = call.name.lower()

        def paths(*keys: str) -> tuple:
            out: list = []
            for k in keys:
                v = a.get(k)
                if isinstance(v, str) and v:
                    out.append(v)
                elif isinstance(v, (list, tuple)):
                    out.extend(str(x) for x in v if x)
            return tuple(out)
        target = paths("path", "paths", "file", "files", "target", "dest", "destination", "directory")
        cmd = a.get("command") or a.get("cmd")
        read = name in {"fs_read", "read", "read_file", "cat", "list_dir", "fs_dir_list", "search", "grep"} or "read" in name
        delete = any(w in name for w in ("delete", "remove", "rm", "rmdir"))
        write = not read and not delete and any(w in name for w in ("write", "edit", "create", "patch", "mkdir", "move",
                                                                     "rename", "copy", "save", "append", "replace"))
        net = name in NETWORK_TOOLS or bool(a.get("url"))
        return cls(tool=call.name, command=str(cmd) if cmd else None, paths_read=target if read else (),
                   paths_write=target if write else (), paths_delete=target if delete else (), network=net,
                   description=name)


@dataclass(frozen=True)
class Violation:
    constraint_id: str
    kind: str
    reason: str


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    violations: tuple
    unverifiable: tuple
    checked: int


@dataclass(frozen=True)
class ParseResult:
    constraints: tuple       # constraints added (or already present, de-duplicated)
    ignored: tuple           # sentences that sounded like preferences, not hard rules


@dataclass(frozen=True)
class Event:
    seq: int
    at: str
    kind: str                # added | revoked | superseded | duplicate_ignored
    constraint_id: str
    note: str = ""


# ----------------------------------------------------------------------------- natural-language parsing
_NEG = (r"(?:never|do not|don't|dont|must not|mustn't|should not|shouldn't|cannot|can't|may not|"
        r"not allowed to|under no circumstances(?: should you)?)")
_W = r"(?:touch|modify|edit|change|alter|overwrite|write(?: to| into)?|update|create(?: files? in)?|add to)"
_D = r"(?:delete|remove|erase|wipe|rm)"
_R = r"(?:read|open|view|look at|access|inspect|cat|peek at)"
_SOFT = re.compile(r"\b(?:prefer|preferably|try to|try not to|ideally|if possible|when possible|would be nice|i'd like|"
                   r"it would be great|maybe|consider|avoid if|where possible|please try)\b", re.I)
_QUOTED = re.compile(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'")
_PATHLIKE = re.compile(r"(?<![\w])([\w.*\-]+(?:[/\\][\w.*\-]+)+/?|[\w.\-*]*\*[\w.\-*/]*|\.[\w.\-]+|[\w\-]+\.\w{1,6}|[\w\-]+/)(?![\w])")
_STOP = {"e.g", "i.e", "etc", "vs", "e.g.", "i.e."}


def _extract_paths(fragment: str) -> list:
    found: list = []
    for m in _QUOTED.finditer(fragment):
        v = next(g for g in m.groups() if g)
        found.append(v.strip())
    if not found:
        for m in _PATHLIKE.finditer(fragment):
            tok = m.group(1).strip().rstrip(".,;:)")
            if tok and tok.lower() not in _STOP and not re.fullmatch(r"\d+(\.\d+)*", tok):
                found.append(tok)
    out, seen = [], set()
    for f in found:
        k = f.replace("\\", "/")
        if k not in seen:
            seen.add(k); out.append(k)
    return out


def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'`])|\n+|;\s+", text) if s.strip()]


def _ops_for(verb_text: str) -> tuple:
    v = verb_text.lower()
    if re.search(_D, v):
        return ("delete",)
    if re.search(_R, v):
        return ("read", "write", "delete")        # forbidding access forbids everything on that path
    return ("write", "delete")


# ----------------------------------------------------------------------------- tracker
class ConstraintTracker:
    def __init__(self, workspace_root: Optional[str] = None) -> None:
        self.workspace_root = workspace_root
        self._constraints: dict = {}
        self._events: list = []
        self._changed: set = set()           # distinct paths written/deleted so far (for MAX_FILES_CHANGED)
        self._seq = 0
        self._lock = threading.RLock()

    # -- bookkeeping
    def _event(self, kind: str, cid: str, note: str = "") -> None:
        self._seq += 1
        self._events.append(Event(self._seq, utc_now(), kind, cid, note))

    @property
    def events(self) -> tuple:
        with self._lock:
            return tuple(self._events)

    def get(self, cid: str) -> Constraint:
        with self._lock:
            if cid not in self._constraints:
                raise ApexError("unknown_constraint", f"unknown constraint {cid!r}")
            return self._constraints[cid]

    def active(self) -> list:
        with self._lock:
            return [c for c in self._constraints.values() if c.active]

    def all(self) -> list:
        with self._lock:
            return list(self._constraints.values())

    # -- adding
    def add(self, kind: Kind, text: str, params: Mapping[str, Any], source: str = "user") -> Constraint:
        kind = Kind(kind)
        params = self._validate(kind, dict(params))
        with self._lock:
            for c in self._constraints.values():                    # exact duplicates are not stacked
                if c.active and c.kind == kind and json.dumps(c.params, sort_keys=True) == json.dumps(params, sort_keys=True):
                    self._event("duplicate_ignored", c.id, text)
                    return c
            cid = f"C{len(self._constraints) + 1:03d}"
            c = Constraint(cid, kind, text.strip(), params, source, self._seq + 1)
            self._constraints[cid] = c
            self._event("added", cid, text.strip())
            return c

    def _validate(self, kind: Kind, p: dict) -> dict:
        def bad(why: str) -> ApexError:
            return ApexError("malformed", f"{kind.value}: {why}")
        if kind in (Kind.FORBID_PATH, Kind.ALLOW_ONLY_PATH):
            pats = p.get("patterns")
            if not pats or not all(isinstance(x, str) and x.strip() for x in pats):
                raise bad("needs a non-empty 'patterns' list of strings")
            p["patterns"] = [str(x).replace("\\", "/").strip().rstrip("/") or "." for x in pats]
            if kind == Kind.FORBID_PATH:
                ops = tuple(p.get("ops") or ("write", "delete"))
                if not set(ops) <= set(OPS) or not ops:
                    raise bad(f"ops must be a non-empty subset of {OPS}")
                p["ops"] = sorted(set(ops), key=OPS.index)
        elif kind == Kind.FORBID_COMMAND:
            cmds = p.get("commands")
            if not cmds or not all(isinstance(x, str) and x.strip() for x in cmds):
                raise bad("needs a non-empty 'commands' list of strings")
            p["commands"] = [" ".join(x.split()).lower() for x in cmds]
        elif kind == Kind.MAX_FILES_CHANGED:
            n = p.get("limit")
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise bad("needs an integer 'limit' >= 0")
        elif kind == Kind.FORBID_NETWORK:
            p = {}
        elif kind == Kind.REQUIRE_NOTE:
            if not isinstance(p.get("note"), str) or not p["note"].strip():
                raise bad("needs a 'note'")
        return p

    def ingest(self, text: str, source: str = "user") -> ParseResult:
        """Extract hard constraints from a user message."""
        added: list = []
        ignored: list = []
        for sent in _sentences(text):
            low = sent.lower()
            if _SOFT.search(low):
                ignored.append(sent)
                continue
            for kind, params in self._parse_sentence(sent):
                added.append(self.add(kind, sent, params, source))
        seen, uniq = set(), []
        for c in added:
            if c.id not in seen:
                seen.add(c.id); uniq.append(c)
        return ParseResult(tuple(uniq), tuple(ignored))

    def _parse_sentence(self, sent: str) -> list:
        out: list = []
        low = sent.lower()
        # no network / offline
        if re.search(r"\b(?:no|without)\s+(?:any\s+)?(?:network|internet)(?:\s+access)?\b|\boffline only\b|\bstay offline\b", low) or \
                re.search(_NEG + r"\s+(?:access|use|call|connect to|reach|go on)\s+the\s+(?:internet|network|web)\b", low) or \
                re.search(_NEG + r"\s+(?:make\s+)?(?:any\s+)?network\s+(?:calls|requests|access)\b", low):
            out.append((Kind.FORBID_NETWORK, {}))
        # at most N files
        m = re.search(r"\b(?:at most|no more than|not more than|maximum of|max(?:imum)?(?: of)?|up to|only)\s+(\d+)\s+files?\b", low)
        if m:
            out.append((Kind.MAX_FILES_CHANGED, {"limit": int(m.group(1))}))
        # never run/use <command>
        m = re.search(_NEG + r"\s+(?:run|execute|invoke|call|use)\s+(?P<cmd>.+)$", sent, re.I)
        if m:
            frag = m.group("cmd").strip().rstrip(".!")
            cmds = [c.strip() for c in re.split(r",|\band\b|\bor\b", frag) if c.strip()]
            cmds = [re.sub(r"^(?:the|any|a)\s+", "", c, flags=re.I).strip("`\"' ") for c in cmds]
            cmds = [re.sub(r"\s+(?:command|commands|binary|tool)$", "", c, flags=re.I) for c in cmds]
            # a bare path-looking token ("use src/x.py") is not a command; real commands are words or "word -flags"
            cmds = [c for c in cmds if c and (" " in c or not re.search(r"[/\\]|\.\w{1,6}$", c))]
            if cmds:
                out.append((Kind.FORBID_COMMAND, {"commands": cmds}))
        # never touch/edit/delete/read <path>
        m = re.search(_NEG + rf"\s+(?P<verb>{_W}|{_D}|{_R})\s+(?P<rest>.+)$", sent, re.I)
        if m and not re.match(r"^(?:run|use)\b", m.group("verb"), re.I):
            paths = _extract_paths(m.group("rest"))
            if paths:
                out.append((Kind.FORBID_PATH, {"patterns": paths, "ops": list(_ops_for(m.group("verb")))}))
        # only edit / work in <path>
        m = re.search(r"\b(?:only|exclusively|just)\s+(?:" + _W + r"|work\s+(?:in|on|within)|files?\s+(?:in|under)|inside|within)\s*(?P<rest>.+)$", sent, re.I) \
            or re.search(r"\b(?:stay|remain|keep (?:all )?(?:changes|edits))\s+(?:inside|within|in|under)\s+(?P<rest>.+)$", sent, re.I)
        if m:
            paths = _extract_paths(m.group("rest"))
            if paths:
                out.append((Kind.ALLOW_ONLY_PATH, {"patterns": paths}))
        # always / must (unverifiable obligations)
        if not out:
            m = re.search(r"\b(?:you must always|must always|always|you must|you have to)\s+(?P<rest>.+)$", sent, re.I)
            if m and len(m.group("rest").split()) >= 2:
                out.append((Kind.REQUIRE_NOTE, {"note": m.group("rest").strip().rstrip(".!")}))
        return out

    # -- lifecycle
    def revoke(self, cid: str, reason: str = "") -> Constraint:
        with self._lock:
            c = self.get(cid)
            if not c.active:
                return c
            c2 = Constraint(c.id, c.kind, c.text, c.params, c.source, c.created_seq, False, c.superseded_by)
            self._constraints[cid] = c2
            self._event("revoked", cid, reason)
            return c2

    def supersede(self, old_id: str, kind: Kind, text: str, params: Mapping[str, Any], source: str = "user") -> Constraint:
        with self._lock:
            old = self.get(old_id)
            new = self.add(kind, text, params, source)
            if new.id == old_id:
                return new
            self._constraints[old_id] = Constraint(old.id, old.kind, old.text, old.params, old.source, old.created_seq,
                                                   False, new.id)
            self._event("superseded", old_id, f"by {new.id}")
            return new

    # -- checking
    def _rel(self, p: str) -> str:
        return _norm(p, self.workspace_root)

    def check(self, action: ProposedAction) -> Verdict:
        with self._lock:
            active = self.active()
            violations: list = []
            unverifiable: list = []
            writes = [self._rel(p) for p in (*action.paths_write, *action.paths_delete) if p]
            reads = [self._rel(p) for p in action.paths_read if p]
            by_op = {"read": reads, "write": [self._rel(p) for p in action.paths_write if p],
                     "delete": [self._rel(p) for p in action.paths_delete if p]}
            for c in active:
                if c.kind == Kind.FORBID_PATH:
                    for op in c.params["ops"]:
                        for p in by_op[op]:
                            if not _outside(p) and any(path_matches(g, p) for g in c.params["patterns"]):
                                violations.append(Violation(c.id, c.kind.value, f"{op} of {p!r} matches forbidden "
                                                            f"{c.params['patterns']} ({c.text!r})"))
                elif c.kind == Kind.ALLOW_ONLY_PATH:
                    for p in writes:
                        if _outside(p) or not any(path_matches(g, p) for g in c.params["patterns"]):
                            violations.append(Violation(c.id, c.kind.value, f"{p!r} is outside the only-allowed scope "
                                                        f"{c.params['patterns']} ({c.text!r})"))
                elif c.kind == Kind.FORBID_COMMAND:
                    hit = self._command_hit(action.command, c.params["commands"])
                    if hit:
                        violations.append(Violation(c.id, c.kind.value, f"command uses forbidden {hit!r} ({c.text!r})"))
                elif c.kind == Kind.FORBID_NETWORK:
                    why = self._network_reason(action)
                    if why:
                        violations.append(Violation(c.id, c.kind.value, f"{why} but network access is forbidden ({c.text!r})"))
                elif c.kind == Kind.MAX_FILES_CHANGED:
                    new = {p for p in writes if p and not _outside(p)} | {p for p in writes if _outside(p)}
                    total = self._changed | new
                    if len(total) > c.params["limit"]:
                        violations.append(Violation(c.id, c.kind.value, f"would change {len(total)} distinct files, limit "
                                                    f"is {c.params['limit']} ({c.text!r})"))
                elif c.kind == Kind.REQUIRE_NOTE:
                    unverifiable.append(c.id)
            return Verdict(not violations, tuple(violations), tuple(unverifiable), len(active))

    def enforce(self, action: ProposedAction) -> Verdict:
        v = self.check(action)
        if not v.allowed:
            raise ApexError("constraint_violation", "; ".join(x.reason for x in v.violations), recoverable=True,
                            cause=",".join(x.constraint_id for x in v.violations))
        return v

    def record(self, action: ProposedAction) -> None:
        """Account for an EXECUTED action (distinct changed files feed MAX_FILES_CHANGED)."""
        with self._lock:
            for p in (*action.paths_write, *action.paths_delete):
                if p:
                    self._changed.add(self._rel(p))

    @property
    def changed_files(self) -> frozenset:
        with self._lock:
            return frozenset(self._changed)

    @staticmethod
    def _segments(command: str) -> list:
        out = []
        for seg in re.split(r"&&|\|\||[;|\n]", command):
            seg = seg.replace("\\", "/")      # POSIX shlex would eat Windows path backslashes as escapes
            try:
                toks = shlex.split(seg, posix=True)
            except ValueError:
                toks = seg.split()
            if toks:
                out.append([t.lower() for t in toks])
        return out

    def _command_hit(self, command: Optional[str], forbidden: Sequence[str]) -> Optional[str]:
        if not command:
            return None
        for toks in self._segments(command):
            prog = posixpath.basename(toks[0].replace("\\", "/"))
            prog = re.sub(r"\.(?:exe|cmd|bat)$", "", prog)
            norm = [prog] + toks[1:]
            for f in forbidden:
                ft = f.split()
                if len(ft) == 1:
                    if prog == ft[0]:
                        return f
                else:
                    # multi-word rule ("rm -rf", "git push"): tokens must appear in order, flags may be combined (-rf ~ -fr)
                    if norm[0] == ft[0] and self._flags_covered(ft[1:], norm[1:]):
                        return f
        return None

    @staticmethod
    def _flags_covered(want: Sequence[str], have: Sequence[str]) -> bool:
        # short flags may be combined (-rf) or split (-r -f) in any order: compare the pooled set of letters
        have_letters = set("".join(h[1:] for h in have if h.startswith("-") and not h.startswith("--")))
        for w in want:
            if w.startswith("-") and not w.startswith("--") and len(w) > 1:
                if not set(w[1:]) <= have_letters:
                    return False
            elif w not in have:
                return False
        return True

    def _network_reason(self, action: ProposedAction) -> Optional[str]:
        if action.network:
            return f"tool {action.tool!r} makes a network request"
        if action.tool.lower() in NETWORK_TOOLS:
            return f"tool {action.tool!r} is a network tool"
        if action.command:
            for toks in self._segments(action.command):
                prog = re.sub(r"\.(?:exe|cmd|bat)$", "", posixpath.basename(toks[0].replace("\\", "/")))
                if prog in NETWORK_PROGRAMS:
                    return f"command runs {prog!r}"
                norm = [prog] + toks[1:]
                for sub in NETWORK_SUBCOMMANDS:
                    if norm[:len(sub)] == list(sub) or (prog.startswith("python") and sub[0] == "python"
                                                       and norm[1:len(sub)] == list(sub[1:])):
                        return f"command runs {' '.join(sub)!r}"
        return None

    # -- analysis / rendering / persistence
    def conflicts(self) -> list:
        """Pairs (id_a, id_b, why) of active constraints that contradict each other."""
        act = self.active()
        out = []
        for a in act:
            for b in act:
                if a.kind == Kind.ALLOW_ONLY_PATH and b.kind == Kind.FORBID_PATH and "write" in b.params["ops"]:
                    for g in a.params["patterns"]:
                        if any(path_matches(f, g) or path_matches(g, f) for f in b.params["patterns"]):
                            out.append((a.id, b.id, f"{a.text!r} allows {g!r} but {b.text!r} forbids writing there"))
                if a.kind == Kind.MAX_FILES_CHANGED and b.kind == Kind.MAX_FILES_CHANGED and a.id < b.id \
                        and a.params["limit"] != b.params["limit"]:
                    out.append((a.id, b.id, f"two different file limits ({a.params['limit']} vs {b.params['limit']})"))
        return out

    def render_for_prompt(self) -> str:
        act = self.active()
        if not act:
            return ""
        lines = ["HARD USER CONSTRAINTS (never violate; ask the user before acting against any of them):"]
        lines += [f"- [{c.id}] {c.text}" for c in act]
        return "\n".join(lines)

    def to_json(self) -> str:
        with self._lock:
            return json.dumps({"workspace_root": self.workspace_root, "seq": self._seq,
                               "constraints": [c.to_dict() for c in self._constraints.values()],
                               "events": [e.__dict__ for e in self._events], "changed": sorted(self._changed)},
                              sort_keys=True)

    @classmethod
    def from_json(cls, data: str) -> "ConstraintTracker":
        try:
            d = json.loads(data)
            t = cls(d.get("workspace_root"))
            for cd in d["constraints"]:
                t._constraints[cd["id"]] = Constraint(cd["id"], Kind(cd["kind"]), cd["text"], cd["params"], cd["source"],
                                                      cd["created_seq"], cd["active"], cd["superseded_by"])
            t._events = [Event(**e) for e in d["events"]]
            t._seq = int(d["seq"])
            t._changed = set(d["changed"])
            return t
        except (KeyError, TypeError, ValueError) as exc:
            raise ApexError("malformed", f"cannot restore constraint tracker: {exc}") from exc


def main() -> None:
    t = ConstraintTracker()
    r = t.ingest("Never edit tests/. Don't run rm -rf. Only change files under src/. Please try to keep it short.")
    assert len(r.constraints) == 3 and len(r.ignored) == 1
    assert not t.check(ProposedAction("fs_write", paths_write=("tests/a.py",))).allowed
    assert t.check(ProposedAction("fs_write", paths_write=("src/a.py",))).allowed
    print("APEX-117_OK")
    print("PASS")


if __name__ == "__main__":
    main()
