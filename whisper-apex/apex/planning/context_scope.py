"""Scoped task context builder (APEX-088).

A worker agent must see exactly what its task needs and nothing else.  ``ScopedContextBuilder`` assembles the
context for one task from the task graph and the stores of results/secrets, with strict isolation rules:

* **Dependencies only** - the outputs of the task's declared ``depends_on`` tasks (and, with
  ``include_transitive=True``, their ancestors).  Sibling tasks, unrelated tasks and downstream tasks never appear:
  not their outputs, their goals, their inputs, their private notes, their file scopes or their secrets.
* **Secrets never travel as values** - the context carries ``secret://name`` references for the secrets the task is
  granted; every known secret VALUE (granted or not) is scrubbed from all text, and references to secrets the task is
  not granted are scrubbed too.  Granted values can only be fetched at use time through ``resolve_secret``, which
  refuses anything outside the grant.  Secret-looking keys (``password``, ``token`` ...) are redacted.
* **Immutable and detached** - the context is deep-frozen and copied out of the builder's stores: mutating it, or the
  stores afterwards, changes nothing.
* **Bounded** - output text is truncated deterministically (with explicit markers) to ``max_chars``.
* **Path scope** - ``is_path_allowed`` checks a path against the task's ``allowed_paths`` with traversal rejected.

``to_messages()`` renders the context as provider ``ChatMessage``s.
"""
from __future__ import annotations

import json
import posixpath
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from apex.contracts import ApexError, ChatMessage
from apex.planning.dag import TaskDag
from apex.providers.secrets import REDACTED, SECRET_REF_PREFIX, redact_text, secret_ref

DEFAULT_MAX_CHARS = 20_000
_SENSITIVE_KEY_MARKERS = ("api_key", "apikey", "token", "secret", "password", "credential")
_MIN_LEAF = 80


def _malformed(msg: str) -> ApexError:
    return ApexError("malformed", msg)


def _freeze(obj: Any) -> Any:
    """Deep-copy JSON-like data into immutable containers (mapping proxies / tuples)."""
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    raise _malformed(f"unsupported value type in task context: {type(obj).__name__}")


def _thaw(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_thaw(v) for v in obj]
    return obj


def normalize_scope_path(path: str) -> str:
    """Normalized, forward-slash path; raises on traversal out of its root."""
    if not isinstance(path, str) or not path.strip():
        raise _malformed("path must be a non-empty string")
    p = posixpath.normpath(path.replace("\\", "/"))
    if p == ".." or p.startswith("../") or "/../" in p:
        raise ApexError("scope_violation", f"path escapes its root: {path!r}")
    return p


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    goal: str
    depends_on: tuple = ()
    inputs: Mapping = field(default_factory=dict)
    allowed_paths: tuple = ()
    secrets: tuple = ()            # names of secrets this task may resolve
    private_notes: tuple = ()      # visible to this task only

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id:
            raise _malformed("task_id must be a non-empty string")
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise _malformed(f"{self.task_id}: goal must be a non-empty string")
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "secrets", tuple(self.secrets))
        object.__setattr__(self, "private_notes", tuple(self.private_notes))
        object.__setattr__(self, "allowed_paths", tuple(normalize_scope_path(p) for p in self.allowed_paths))


@dataclass(frozen=True)
class ContextManifest:
    included_tasks: tuple
    redactions: int
    truncated: bool
    chars: int


@dataclass(frozen=True)
class ScopedContext:
    task_id: str
    goal: str
    inputs: Mapping
    dependency_outputs: Mapping           # {dependency task id: {output name: content}}
    allowed_paths: tuple
    secret_refs: tuple                    # "secret://name" - references only, never values
    private_notes: tuple
    manifest: ContextManifest
    _vault: Optional[Callable[[str], str]] = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """JSON-safe view (the secret vault is deliberately not part of it)."""
        return {"task_id": self.task_id, "goal": self.goal, "inputs": _thaw(self.inputs),
                "dependency_outputs": _thaw(self.dependency_outputs), "allowed_paths": list(self.allowed_paths),
                "secret_refs": list(self.secret_refs), "private_notes": list(self.private_notes),
                "manifest": {"included_tasks": list(self.manifest.included_tasks), "redactions": self.manifest.redactions,
                             "truncated": self.manifest.truncated, "chars": self.manifest.chars}}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    def resolve_secret(self, name: str) -> str:
        """Fetch a GRANTED secret's value at use time; anything outside the grant is a scope violation."""
        if secret_ref(name) not in self.secret_refs or self._vault is None:
            raise ApexError("scope_violation", f"task {self.task_id!r} is not granted secret {name!r}")
        return self._vault(name)

    def is_path_allowed(self, path: str) -> bool:
        try:
            p = normalize_scope_path(path)
        except ApexError:
            return False
        return any(p == scope or p.startswith(scope.rstrip("/") + "/") for scope in self.allowed_paths)

    def to_messages(self) -> list:
        sys_text = (f"You are a worker for task {self.task_id}. You may use only the information below; "
                    "secrets are referenced as secret://name and are resolved by the runtime, never written out.")
        parts = [f"Goal: {self.goal}"]
        if self.inputs:
            parts.append("Inputs:\n" + json.dumps(_thaw(self.inputs), indent=2, sort_keys=True))
        if self.dependency_outputs:
            parts.append("Results of the tasks you depend on:\n" + json.dumps(_thaw(self.dependency_outputs), indent=2, sort_keys=True))
        if self.private_notes:
            parts.append("Notes:\n" + "\n".join(f"- {n}" for n in self.private_notes))
        if self.allowed_paths:
            parts.append("Files you may touch: " + ", ".join(self.allowed_paths))
        if self.secret_refs:
            parts.append("Secrets you may use: " + ", ".join(self.secret_refs))
        return [ChatMessage(role="system", content=sys_text), ChatMessage(role="user", content="\n\n".join(parts))]


def find_leaks(text: str, forbidden: Iterable[str]) -> list:
    """Every forbidden marker that appears in ``text`` (used by tests and audits)."""
    return [f for f in forbidden if f and f in text]


class ScopedContextBuilder:
    def __init__(self, tasks: Iterable[TaskSpec], *, secrets: Optional[Mapping[str, str]] = None,
                 max_chars: int = DEFAULT_MAX_CHARS) -> None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 200:
            raise _malformed("max_chars must be an int >= 200")
        self.max_chars = max_chars
        self._tasks: dict = {}
        for t in tasks:
            if not isinstance(t, TaskSpec):
                raise _malformed("tasks must be TaskSpec instances")
            if t.task_id in self._tasks:
                raise _malformed(f"duplicate task id {t.task_id!r}")
            self._tasks[t.task_id] = t
        self._dag = TaskDag()
        for t in self._tasks.values():
            self._dag.add_task(t.task_id)
        for t in self._tasks.values():
            for dep in t.depends_on:
                if dep not in self._tasks:
                    raise _malformed(f"{t.task_id} depends on unknown task {dep!r}")
                self._dag.add_dependency(dep, t.task_id)      # raises CycleError on cycles
        self._secrets = {str(k): str(v) for k, v in (secrets or {}).items()}
        for t in self._tasks.values():
            for name in t.secrets:
                if name not in self._secrets:
                    raise _malformed(f"{t.task_id} is granted unknown secret {name!r}")
        self._results: dict = {}
        self._lock = threading.RLock()

    # -- results -----------------------------------------------------------------
    def add_result(self, task_id: str, name: str, content: Any) -> None:
        if task_id not in self._tasks:
            raise ApexError("unknown_task", f"unknown task {task_id!r}")
        if not isinstance(name, str) or not name:
            raise _malformed("result name must be a non-empty string")
        frozen = _freeze(content)    # validates and detaches from the caller's object
        with self._lock:
            self._results.setdefault(task_id, {})[name] = frozen

    # -- graph helpers -----------------------------------------------------------
    def ancestors(self, task_id: str) -> set:
        seen: set = set()
        stack = list(self._spec(task_id).depends_on)
        while stack:
            t = stack.pop()
            if t not in seen:
                seen.add(t)
                stack.extend(self._tasks[t].depends_on)
        return seen

    def _spec(self, task_id: str) -> TaskSpec:
        if task_id not in self._tasks:
            raise ApexError("unknown_task", f"unknown task {task_id!r}")
        return self._tasks[task_id]

    def isolation_report(self, task_id: str, *, include_transitive: bool = False) -> dict:
        """Audit view for the orchestrator (NOT for the worker): which tasks are in and out of the scope."""
        spec = self._spec(task_id)
        inc = self.ancestors(task_id) if include_transitive else set(spec.depends_on)
        out = sorted(set(self._tasks) - inc - {task_id})
        return {"included": sorted(inc), "excluded": out}

    # -- build ---------------------------------------------------------------------
    def build(self, task_id: str, *, include_transitive: bool = False) -> ScopedContext:
        spec = self._spec(task_id)
        counter = {"n": 0}
        secret_values = [v for v in self._secrets.values() if v]
        granted = {secret_ref(n) for n in spec.secrets}

        def scrub_text(s: str) -> str:
            before = s
            out = redact_text(s, secret_values)
            for ref_name in self._secrets:                 # references to secrets this task is not granted
                ref = secret_ref(ref_name)
                if ref in out and ref not in granted:
                    out = out.replace(ref, REDACTED)
            if out != before:
                counter["n"] += 1
            return out

        def scrub(node: Any, key: Optional[str] = None) -> Any:
            if isinstance(node, Mapping):
                return {scrub_text(str(k)): scrub(v, str(k)) for k, v in node.items()}
            if isinstance(node, (list, tuple)):
                return [scrub(v) for v in node]
            if isinstance(node, str):
                if key is not None and node and any(m in key.lower() for m in _SENSITIVE_KEY_MARKERS):
                    counter["n"] += 1
                    return REDACTED
                return scrub_text(node)
            return node

        deps = self.ancestors(task_id) if include_transitive else set(spec.depends_on)
        with self._lock:
            dep_out = {d: scrub({k: v for k, v in self._results.get(d, {}).items()}) for d in sorted(deps)}
        body = {"goal": scrub_text(spec.goal), "inputs": scrub(dict(spec.inputs)),
                "dependency_outputs": dep_out, "private_notes": [scrub_text(n) for n in spec.private_notes]}
        truncated = self._fit(body)
        text_len = len(json.dumps(body, sort_keys=True, ensure_ascii=False))
        vault_secrets = {n: self._secrets[n] for n in spec.secrets}
        manifest = ContextManifest(tuple(sorted(deps | {task_id})), counter["n"], truncated, text_len)
        return ScopedContext(task_id=task_id, goal=body["goal"], inputs=_freeze(body["inputs"]),
                             dependency_outputs=_freeze(body["dependency_outputs"]), allowed_paths=spec.allowed_paths,
                             secret_refs=tuple(sorted(granted)), private_notes=tuple(body["private_notes"]),
                             manifest=manifest, _vault=lambda name, _v=vault_secrets: _v[name])

    def _fit(self, body: dict) -> bool:
        """Truncate the longest dependency-output strings (deterministically) until the context fits."""
        def size() -> int:
            return len(json.dumps(body, sort_keys=True, ensure_ascii=False))
        if size() <= self.max_chars:
            return False

        def leaves(node: Any, path: tuple = ()):
            if isinstance(node, dict):
                for k in sorted(node):
                    yield from leaves(node[k], path + (k,))
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    yield from leaves(v, path + (i,))
            elif isinstance(node, str):
                yield path, node

        def put(path: tuple, value: str) -> None:
            cur = body["dependency_outputs"]
            for p in path[:-1]:
                cur = cur[p]
            cur[path[-1]] = value

        guard = 10_000
        while size() > self.max_chars and guard:
            guard -= 1
            # only leaves long enough that cutting to `keep` plus the ~35-char marker still makes them shorter
            cands = [(len(s), path, s) for path, s in leaves(body["dependency_outputs"]) if len(s) > _MIN_LEAF + 40]
            if not cands:
                break
            cands.sort(key=lambda c: (-c[0], c[1]))
            _, path, s = cands[0]
            keep = max(_MIN_LEAF, len(s) // 2)
            put(path, s[:keep].split("[... truncated")[0] + f"[... truncated {len(s) - keep} chars]")
        if size() > self.max_chars:
            raise ApexError("context_too_large", f"task context cannot fit in {self.max_chars} chars without dropping required fields")
        return True


def main() -> None:
    tasks = [TaskSpec("fetch", "download the page", secrets=("api",)),
             TaskSpec("parse", "parse the page", depends_on=("fetch",)),
             TaskSpec("other", "unrelated sibling work", private_notes=("sibling-only note",))]
    b = ScopedContextBuilder(tasks, secrets={"api": "sk-live-abc123"})
    b.add_result("fetch", "html", "<html>token sk-live-abc123</html>")
    b.add_result("other", "out", "sibling output")
    ctx = b.build("parse")
    dump = ctx.to_json()
    assert "sk-live-abc123" not in dump and "sibling" not in dump and "fetch" in ctx.dependency_outputs
    print("APEX-088_OK")
    print("PASS")


if __name__ == "__main__":
    main()
