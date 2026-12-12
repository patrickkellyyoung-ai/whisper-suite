"""APEX-088 acceptance tests: scoped task context builder enforces strict context isolation.

Acceptance: "pytest tests/test_apex_088_context_scope.py enforces strict context isolation."
The core guarantee is checked three ways: hand-built scenarios, an exhaustive per-task canary check over a random
30-task graph, and a negative control (a naive "dump everything" builder must FAIL the same leak checker).
"""
import json
import random
import threading

import pytest

from apex.contracts import ApexError, ChatMessage
from apex.planning.context_scope import (
    ScopedContext, ScopedContextBuilder, TaskSpec, find_leaks, normalize_scope_path)
from apex.planning.dag import CycleError
from apex.providers.secrets import REDACTED

DB = "pw-Zx9!hunter2-DB"
API = "sk-live-ABCDEF123456"
OTHER = "tok_sibling_only_9988"


def graph():
    """root -> (A, B) ; A -> C ; C -> D ; E unrelated."""
    return [
        TaskSpec("root", "plan the work", inputs={"repo": "demo"}),
        TaskSpec("A", "fetch data", depends_on=("root",), secrets=("db",), allowed_paths=("data/a",),
                 private_notes=("A-private-note",), inputs={"url": "http://x"}),
        TaskSpec("B", "scrape sibling", depends_on=("root",), secrets=("other",), allowed_paths=("data/b",),
                 private_notes=("B-private-note",), inputs={"B-input": 1}),
        TaskSpec("C", "analyse A", depends_on=("A",), allowed_paths=("work/c",)),
        TaskSpec("D", "report", depends_on=("C",)),
        TaskSpec("E", "unrelated", private_notes=("E-private-note",)),
    ]


def builder(**kw):
    b = ScopedContextBuilder(graph(), secrets={"db": DB, "api": API, "other": OTHER}, **kw)
    for t in ("root", "A", "B", "C", "D", "E"):
        b.add_result(t, "out", f"output-of-{t}")
    return b


# ---------------------------------------------------------------- dependency & sibling isolation
def test_context_contains_only_declared_dependencies():
    ctx = builder().build("C")
    assert set(ctx.dependency_outputs) == {"A"}
    assert ctx.dependency_outputs["A"]["out"] == "output-of-A"
    dump = ctx.to_json()
    for foreign in ("output-of-B", "output-of-D", "output-of-E", "output-of-root", "B-private-note", "scrape sibling",
                    "E-private-note", "data/b"):
        assert foreign not in dump, foreign


def test_siblings_never_see_each_other():
    b = builder()
    a, bb = b.build("A").to_json(), b.build("B").to_json()
    assert "B-private-note" not in a and "scrape sibling" not in a and "B-input" not in a and "data/b" not in a
    assert "A-private-note" not in bb and "fetch data" not in bb and "http://x" not in bb and "data/a" not in bb
    assert "output-of-B" not in a and "output-of-A" not in bb


def test_downstream_and_unrelated_tasks_are_invisible():
    ctx = builder().build("A")
    dump = ctx.to_json()
    assert "analyse A" not in dump and "output-of-C" not in dump and "output-of-D" not in dump
    assert "output-of-E" not in dump and "E-private-note" not in dump
    assert set(ctx.dependency_outputs) == {"root"}


def test_transitive_ancestors_only_when_asked():
    b = builder()
    strict, wide = b.build("D"), b.build("D", include_transitive=True)
    assert set(strict.dependency_outputs) == {"C"}
    assert set(wide.dependency_outputs) == {"A", "C", "root"}
    assert "output-of-B" not in wide.to_json()
    rep = b.isolation_report("D")
    assert rep["included"] == ["C"] and set(rep["excluded"]) == {"A", "B", "E", "root"}


def test_task_with_no_dependencies_gets_an_empty_dependency_section():
    ctx = builder().build("E")
    assert dict(ctx.dependency_outputs) == {} and ctx.private_notes == ("E-private-note",)


# ---------------------------------------------------------------- secrets
def test_no_secret_value_ever_appears_in_any_context():
    b = builder()
    b.add_result("root", "leaky", f"db password is {DB} and key {API} and {OTHER}")
    for t in ("root", "A", "B", "C", "D", "E"):
        ctx = b.build(t, include_transitive=True)
        dump = ctx.to_json() + "\n".join(m.content for m in ctx.to_messages()) + repr(ctx)
        assert find_leaks(dump, [DB, API, OTHER]) == [], t


def test_granted_secret_is_a_reference_and_resolves_only_for_the_grant():
    b = builder()
    a = b.build("A")
    assert a.secret_refs == ("secret://db",)
    assert a.resolve_secret("db") == DB
    for denied in ("api", "other", "nope"):
        with pytest.raises(ApexError) as ei:
            a.resolve_secret(denied)
        assert ei.value.code == "scope_violation"
    with pytest.raises(ApexError):
        b.build("C").resolve_secret("db")           # a dependent of A inherits no grant
    assert b.build("B").resolve_secret("other") == OTHER


def test_references_to_ungranted_secrets_are_scrubbed_and_secret_keys_redacted():
    b = ScopedContextBuilder([TaskSpec("t", "use secret://api and secret://db",
                                       inputs={"api_key": "plain-looking", "nested": {"my_password": "hunter2", "ok": "fine"}},
                                       secrets=("db",))], secrets={"db": DB, "api": API})
    ctx = b.build("t")
    assert "secret://db" in ctx.goal and "secret://api" not in ctx.goal and REDACTED in ctx.goal
    assert ctx.inputs["api_key"] == REDACTED
    assert ctx.inputs["nested"]["my_password"] == REDACTED and ctx.inputs["nested"]["ok"] == "fine"


def test_secret_values_inside_nested_results_and_keys_are_scrubbed():
    b = builder()
    b.add_result("root", "blob", {"rows": [{"note": f"x{DB}y"}, {"tuple": (API, "z")}], f"key-{OTHER}": 1})
    dump = b.build("A").to_json()
    assert find_leaks(dump, [DB, API, OTHER]) == []
    assert dump.count(REDACTED) >= 3 and b.build("A").manifest.redactions >= 3


def test_vault_is_not_part_of_serialisation():
    ctx = builder().build("A")
    assert DB not in ctx.to_json() and DB not in repr(ctx) and "_vault" not in ctx.to_json()


# ---------------------------------------------------------------- immutability / detachment
def test_context_is_deeply_immutable():
    ctx = builder().build("C")
    with pytest.raises(TypeError):
        ctx.dependency_outputs["x"] = 1
    with pytest.raises(TypeError):
        ctx.dependency_outputs["A"]["out"] = "tampered"
    with pytest.raises(TypeError):
        ctx.inputs["new"] = 1
    with pytest.raises(Exception):
        ctx.goal = "other"                         # frozen dataclass


def test_context_is_detached_from_the_builders_stores():
    b = builder()
    payload = {"list": ["a", "b"]}
    b.add_result("A", "mut", payload)
    ctx = b.build("C")
    snapshot = ctx.to_json()
    payload["list"].append("evil")                 # caller mutates its object afterwards
    b.add_result("A", "later", "added-after-build")
    assert ctx.to_json() == snapshot and "added-after-build" not in ctx.to_json()
    assert "evil" not in b.build("C").to_json()   # the store copied at add time too


# ---------------------------------------------------------------- bounds
def test_oversized_outputs_are_truncated_deterministically_and_still_scrubbed():
    b = builder(max_chars=2000)
    b.add_result("A", "huge", ("line " + DB + " ") * 5000)
    ctx, again = b.build("C"), b.build("C")
    assert ctx.manifest.truncated and ctx.manifest.chars <= 2000
    assert "truncated" in ctx.to_json() and DB not in ctx.to_json()
    assert ctx.to_json() == again.to_json()


def test_context_that_cannot_fit_is_an_error_not_a_silent_drop():
    b = ScopedContextBuilder([TaskSpec("t", "g" * 600)], max_chars=300)
    with pytest.raises(ApexError) as ei:
        b.build("t")
    assert ei.value.code == "context_too_large"


# ---------------------------------------------------------------- paths
def test_path_scope_allows_inside_and_rejects_traversal_and_siblings():
    a = builder().build("A")
    assert a.is_path_allowed("data/a") and a.is_path_allowed("data/a/x/y.txt") and a.is_path_allowed("data\\a\\f.txt")
    for bad in ("data/b/x", "data/ab", "../data/a", "data/a/../b/x", "/etc/passwd", "", "data"):
        assert not a.is_path_allowed(bad), bad
    with pytest.raises(ApexError):
        TaskSpec("t", "goal", allowed_paths=("../escape",))
    assert normalize_scope_path("a//b/./c") == "a/b/c"


# ---------------------------------------------------------------- messages
def test_messages_carry_goal_and_dependency_results_only():
    msgs = builder().build("C").to_messages()
    assert [m.role for m in msgs] == ["system", "user"] and all(isinstance(m, ChatMessage) for m in msgs)
    text = msgs[1].content
    assert "analyse A" in text and "output-of-A" in text and "work/c" in text
    assert find_leaks(text, ["output-of-B", "B-private-note", DB, API, OTHER]) == []


# ---------------------------------------------------------------- validation
def test_construction_errors():
    with pytest.raises(ApexError):
        ScopedContextBuilder([TaskSpec("a", "g"), TaskSpec("a", "g")])
    with pytest.raises(ApexError):
        ScopedContextBuilder([TaskSpec("a", "g", depends_on=("ghost",))])
    with pytest.raises(CycleError):
        ScopedContextBuilder([TaskSpec("a", "g", depends_on=("b",)), TaskSpec("b", "g", depends_on=("a",))])
    with pytest.raises(CycleError):
        ScopedContextBuilder([TaskSpec("a", "g", depends_on=("a",))])
    with pytest.raises(ApexError):
        ScopedContextBuilder([TaskSpec("a", "g", secrets=("missing",))], secrets={})
    with pytest.raises(ApexError):
        ScopedContextBuilder([], max_chars=10)
    with pytest.raises(ApexError):
        TaskSpec("", "goal")
    with pytest.raises(ApexError):
        TaskSpec("t", "   ")


def test_unknown_task_and_bad_results():
    b = builder()
    for call in (lambda: b.build("ghost"), lambda: b.add_result("ghost", "x", 1), lambda: b.isolation_report("ghost")):
        with pytest.raises(ApexError) as ei:
            call()
        assert ei.value.code == "unknown_task"
    with pytest.raises(ApexError):
        b.add_result("A", "", "x")
    with pytest.raises(ApexError):
        b.add_result("A", "obj", object())


# ---------------------------------------------------------------- exhaustive canary check + negative control
def canary_graph(seed=88, n=30):
    r = random.Random(seed)
    ids = [f"t{i:02d}" for i in range(n)]
    specs, canaries = [], {}
    for i, tid in enumerate(ids):
        deps = tuple(sorted(r.sample(ids[:i], k=min(i, r.randint(0, 3))))) if i else ()
        canaries[tid] = {"goal": f"GOAL<{tid}>", "out": f"OUT<{tid}>", "note": f"NOTE<{tid}>", "path": f"scope/{tid}",
                         "secret": f"SECRETVALUE<{tid}>"}
        specs.append(TaskSpec(tid, canaries[tid]["goal"], depends_on=deps, private_notes=(canaries[tid]["note"],),
                              allowed_paths=(canaries[tid]["path"],), secrets=(f"s_{tid}",)))
    return specs, canaries


def test_exhaustive_canaries_every_context_holds_only_its_own_and_its_dependencies_data():
    specs, can = canary_graph()
    b = ScopedContextBuilder(specs, secrets={f"s_{t}": c["secret"] for t, c in can.items()})
    for t, c in can.items():
        b.add_result(t, "out", c["out"])
    deps_of = {s.task_id: set(s.depends_on) for s in specs}
    checked = 0
    for s in specs:
        dump = b.build(s.task_id).to_json()
        own, deps = s.task_id, deps_of[s.task_id]
        for other, c in can.items():
            if other == own:
                assert c["goal"] in dump and c["note"] in dump and c["path"] in dump
            elif other in deps:
                assert c["out"] in dump                       # declared dependency output is delivered
                assert c["goal"] not in dump and c["note"] not in dump and c["path"] not in dump
            else:
                assert find_leaks(dump, [c["goal"], c["out"], c["note"], c["path"]]) == [], (own, other)
            assert c["secret"] not in dump                    # no secret value for anyone, ever
            checked += 1
    assert checked == 30 * 30


class NaiveBuilder:
    """Negative control: hands every worker EVERYTHING (the bug this ticket exists to prevent)."""
    def __init__(self, specs, results, secrets):
        self.specs, self.results, self.secrets = specs, results, secrets

    def build(self, task_id):
        return json.dumps({"task": task_id, "all_goals": [s.goal for s in self.specs], "results": self.results,
                           "notes": [n for s in self.specs for n in s.private_notes], "secrets": self.secrets})


def test_negative_control_the_leak_checker_catches_a_naive_builder():
    specs, can = canary_graph(n=8)
    naive = NaiveBuilder(specs, {t: c["out"] for t, c in can.items()}, {t: c["secret"] for t, c in can.items()})
    dump = naive.build("t00")
    leaks = find_leaks(dump, [can["t05"]["out"], can["t05"]["note"], can["t05"]["secret"]])
    assert len(leaks) == 3, "the checker must flag a builder that leaks"


# ---------------------------------------------------------------- concurrency
def test_concurrent_builds_are_consistent():
    b = builder()
    expected = {t: b.build(t).to_json() for t in ("A", "B", "C", "D")}
    bad, lock = [], threading.Lock()

    def work(t):
        for _ in range(40):
            if b.build(t).to_json() != expected[t]:
                with lock:
                    bad.append(t)
    ts = [threading.Thread(target=work, args=(t,)) for t in ("A", "B", "C", "D") * 2]
    [t.start() for t in ts]; [t.join(30) for t in ts]
    assert bad == []


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("APEX-088 PASS: scoped context isolation enforced (dependencies only, no secrets, no sibling data)")
    raise SystemExit(rc)
