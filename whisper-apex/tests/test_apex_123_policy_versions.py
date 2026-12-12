"""APEX-123: prompt & policy version registry.

Acceptance: ``pytest tests/test_apex_123_policy_versions.py`` -- real SQLite files, real threads and real
subprocesses; tampering is attempted through a raw second connection so the registry cannot vouch for itself.

Run:  python tests/test_apex_123_policy_versions.py     (or pytest)
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.eval import policy_versions as pv  # noqa: E402
from apex.eval.policy_versions import PolicyRegistry, PolicyRegistryError  # noqa: E402


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "registry.db"


@pytest.fixture
def reg(db_path):
    r = PolicyRegistry(db_path)
    yield r
    r.close()


def raw(db_path: Path):
    return contextlib.closing(sqlite3.connect(str(db_path)))


def code(exc_info) -> str:
    return exc_info.value.code


# ================================================================================ registering / versioning
def test_first_version_is_1_with_digest_chain_and_metadata(reg):
    v = reg.register("prompt", "planner", "You plan.", author="cherry", note="first")
    assert (v.kind, v.name, v.version, v.parent_version) == ("prompt", "planner", 1, None)
    assert v.digest == pv.digest_of("You plan.") and len(v.digest) == 64
    assert v.chain == pv.chain_of("prompt", "planner", 1, v.digest, "")
    assert (v.author, v.note) == ("cherry", "first") and v.created_at.endswith("Z")
    assert v.ref == "prompt:planner@1" and v.value == "You plan."


def test_changes_create_incrementing_versions_with_parent_links(reg):
    vs = [reg.register("prompt", "p", f"text {i}") for i in range(5)]
    assert [v.version for v in vs] == [1, 2, 3, 4, 5]
    assert [v.parent_version for v in vs] == [None, 1, 2, 3, 4]
    assert vs[1].chain == pv.chain_of("prompt", "p", 2, vs[1].digest, vs[0].chain)


def test_identical_content_is_a_noop_returning_the_existing_version(reg):
    a = reg.register("prompt", "p", "same", author="x")
    b = reg.register("prompt", "p", "same", author="someone else", note="ignored")
    assert b == a and len(reg.history("prompt", "p")) == 1


def test_reverting_to_older_content_makes_a_new_version_not_a_rewrite(reg):
    reg.register("prompt", "p", "A")
    reg.register("prompt", "p", "B")
    c = reg.register("prompt", "p", "A")
    assert c.version == 3 and c.parent_version == 2
    assert reg.get("prompt", "p", 1).digest == c.digest


def test_policy_key_order_and_whitespace_never_create_versions(reg):
    a = reg.register("policy", "budget", {"max_tokens": 4000, "retries": 2, "nested": {"b": 1, "a": 2}})
    b = reg.register("policy", "budget", json.dumps({"nested": {"a": 2, "b": 1}, "retries": 2, "max_tokens": 4000}, indent=4))
    assert a == b and a.version == 1
    assert a.content == '{"max_tokens":4000,"nested":{"a":2,"b":1},"retries":2}'
    assert a.value == {"max_tokens": 4000, "nested": {"a": 2, "b": 1}, "retries": 2}


def test_policy_value_changes_do_create_versions(reg):
    reg.register("policy", "budget", {"retries": 2})
    assert reg.register("policy", "budget", {"retries": 3}).version == 2
    assert reg.register("policy", "budget", {"retries": 3, "extra": [1, 2]}).version == 3
    assert reg.register("policy", "budget", {"retries": 3, "extra": [2, 1]}).version == 4  # list order matters


def test_prompt_line_endings_are_normalised_so_platforms_agree(reg):
    a = reg.register("prompt", "p", "line one\r\nline two\rline three")
    b = reg.register("prompt", "p", "line one\nline two\nline three")
    assert a.version == b.version == 1 and "\r" not in a.content


def test_unicode_and_large_content_round_trip(reg):
    text = "héllo 日本語 🙂\n" * 2000
    v = reg.register("prompt", "uni", text)
    assert reg.get("prompt", "uni").content == text and v.digest == pv.digest_of(text)
    pol = reg.register("policy", "uni", {"名前": "値", "emoji": "🙂"})
    assert reg.get("policy", "uni").value == {"名前": "値", "emoji": "🙂"} and pol.version == 1


def test_same_name_in_both_kinds_is_independent(reg):
    reg.register("prompt", "x", "p")
    reg.register("policy", "x", {"k": 1})
    assert reg.history("prompt", "x")[0].version == 1 and reg.history("policy", "x")[0].version == 1
    assert reg.names("prompt") == ["x"] and reg.names("policy") == ["x"]


# ================================================================================ validation
@pytest.mark.parametrize("kind", ["", "Prompt", "other", None, 5])
def test_bad_kind(reg, kind):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register(kind, "n", "x")
    assert code(e) == "POLICY_BAD_KIND"


@pytest.mark.parametrize("name", ["", " ", "Upper", "-lead", "a b", "a\nb", "x" * 129, "../etc", None, 7, "a;b"])
def test_bad_name(reg, name):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register("prompt", name, "x")
    assert code(e) == "POLICY_BAD_NAME"


@pytest.mark.parametrize("name", ["a", "planner/system", "team.v2/prompt-1_x".replace("_", "-"), "0abc", "a" * 128])
def test_good_names(reg, name):
    assert reg.register("prompt", name, "x").version == 1


@pytest.mark.parametrize("content", ["", "   \n\t ", "bad\x00nul", None, 3, ["x"], {"a": 1}])
def test_bad_prompt_content(reg, content):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register("prompt", "p", content)
    assert code(e) == "POLICY_BAD_CONTENT"


@pytest.mark.parametrize("content", [{}, [], [1], "x", 5, None, {"a": float("nan")}, {"a": float("inf")},
                                     {"nested": {"x": [1, float("-inf")]}}, {1: "non-string key"}, {"a": {1, 2}}])
def test_bad_policy_content(reg, content):
    with pytest.raises((PolicyRegistryError, json.JSONDecodeError)) as e:
        reg.register("policy", "p", content)
    if isinstance(e.value, PolicyRegistryError):
        assert code(e) == "POLICY_BAD_CONTENT"


def test_oversized_content_is_rejected_and_nothing_is_stored(reg):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register("prompt", "big", "x" * (pv.MAX_CONTENT_BYTES + 1))
    assert code(e) == "POLICY_BAD_CONTENT"
    assert reg.register("prompt", "big", "x" * pv.MAX_CONTENT_BYTES).version == 1
    assert reg.history("prompt", "big")[0].version == 1


@pytest.mark.parametrize("author", ["", "  ", "a\x00b", None, 3])
def test_bad_author(reg, author):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register("prompt", "p", "x", author=author)
    assert code(e) == "POLICY_BAD_AUTHOR"


def test_bad_note(reg):
    with pytest.raises(PolicyRegistryError) as e:
        reg.register("prompt", "p", "x", note="a\x00b")
    assert code(e) == "POLICY_BAD_NOTE"


def test_rejected_registrations_leave_no_trace(reg, db_path):
    for bad in ("", "bad\x00"):
        with pytest.raises(PolicyRegistryError):
            reg.register("prompt", "p", bad)
    with raw(db_path) as c:
        assert c.execute("SELECT COUNT(*) FROM versions").fetchone()[0] == 0


# ================================================================================ reading
def test_get_latest_specific_and_missing(reg):
    reg.register("prompt", "p", "one")
    reg.register("prompt", "p", "two")
    assert reg.get("prompt", "p").content == "two"
    assert reg.get("prompt", "p", 1).content == "one"
    for bad in ((("prompt", "ghost")), ("prompt", "p", 3)):
        with pytest.raises(PolicyRegistryError) as e:
            reg.get(*bad)
        assert code(e) == "POLICY_NOT_FOUND"
    for v in (0, -1, True, "1", 1.5):
        with pytest.raises(PolicyRegistryError) as e:
            reg.get("prompt", "p", v)
        assert code(e) == "POLICY_BAD_VERSION"


def test_history_and_names_are_ordered(reg):
    for n in ("zeta", "alpha", "mid"):
        reg.register("prompt", n, "x")
    reg.register("prompt", "alpha", "y")
    assert reg.names("prompt") == ["alpha", "mid", "zeta"] and reg.names("policy") == []
    assert [v.version for v in reg.history("prompt", "alpha")] == [1, 2]
    assert reg.history("prompt", "nothing") == []


def test_get_by_digest_prefix(reg):
    a = reg.register("prompt", "p", "alpha text")
    b = reg.register("prompt", "q", "beta text")
    assert reg.get_by_digest(a.digest).ref == a.ref
    assert reg.get_by_digest(b.digest[:12]).ref == b.ref
    with pytest.raises(PolicyRegistryError) as e:
        reg.get_by_digest("deadbeef")
    assert code(e) == "POLICY_NOT_FOUND"
    for bad in ("abc", "", "XYZXYZXYZ", "ABCDEF12", None, "g" * 10):
        with pytest.raises(PolicyRegistryError) as e:
            reg.get_by_digest(bad)
        assert code(e) == "POLICY_BAD_DIGEST"


def test_digest_shared_by_two_names_resolves_deterministically(reg):
    a = reg.register("prompt", "a-name", "shared body")
    reg.register("prompt", "b-name", "shared body")
    assert reg.get_by_digest(a.digest[:10]).name == "a-name"


def test_ambiguous_prefix_between_different_contents(reg, monkeypatch):
    reg.register("prompt", "p", "first")
    reg.register("prompt", "q", "second")
    with reg._lock:
        d = reg._db()
        d.execute("DROP TRIGGER versions_no_update")
        d.execute("UPDATE versions SET digest = 'abcdef12' || substr(digest, 9) WHERE name = 'p'")
        d.execute("UPDATE versions SET digest = 'abcdef12' || substr('1' || digest, 2, 56) WHERE name = 'q'")
    with pytest.raises(PolicyRegistryError) as e:
        reg.get_by_digest("abcdef12")
    assert code(e) == "POLICY_AMBIGUOUS"


# ================================================================================ activation / rollback
def test_nothing_active_until_activated(reg):
    reg.register("prompt", "p", "x")
    assert reg.active("prompt", "p") is None and reg.activation_log("prompt", "p") == []


def test_activate_switch_and_log(reg):
    reg.register("prompt", "p", "one")
    reg.register("prompt", "p", "two")
    a1 = reg.activate("prompt", "p", 1, actor="cherry", reason="baseline")
    reg.activate("prompt", "p", 2, actor="bot", reason="experiment 7")
    assert reg.active("prompt", "p").version == 2
    log = reg.activation_log("prompt", "p")
    assert [(a.version, a.actor, a.reason) for a in log] == [(1, "cherry", "baseline"), (2, "bot", "experiment 7")]
    assert a1.created_at.endswith("Z")


def test_activating_unknown_version_or_without_actor_fails(reg):
    reg.register("prompt", "p", "x")
    with pytest.raises(PolicyRegistryError) as e:
        reg.activate("prompt", "p", 9, actor="a")
    assert code(e) == "POLICY_NOT_FOUND"
    for actor in ("", "  ", None, 3):
        with pytest.raises(PolicyRegistryError) as e:
            reg.activate("prompt", "p", 1, actor=actor)
        assert code(e) == "POLICY_BAD_ACTOR"
    assert reg.activation_log("prompt", "p") == []


def test_rollback_returns_to_previous_and_is_itself_logged(reg):
    for t in ("a", "b", "c"):
        reg.register("prompt", "p", t)
    for v in (1, 2, 3):
        reg.activate("prompt", "p", v, actor="x")
    back = reg.rollback("prompt", "p", actor="oncall", reason="regression")
    assert back.version == 2 and reg.active("prompt", "p").version == 2
    log = reg.activation_log("prompt", "p")
    assert [a.version for a in log] == [1, 2, 3, 2] and log[-1].reason == "regression" and log[-1].actor == "oncall"
    assert reg.rollback("prompt", "p", actor="x").version == 3  # rolling back again returns to the one before: 3


def test_rollback_skips_repeated_activations_of_the_same_version(reg):
    reg.register("prompt", "p", "a")
    reg.register("prompt", "p", "b")
    for v in (1, 2, 2, 2):
        reg.activate("prompt", "p", v, actor="x")
    assert reg.rollback("prompt", "p", actor="x").version == 1


def test_rollback_errors(reg):
    reg.register("prompt", "p", "a")
    with pytest.raises(PolicyRegistryError) as e:
        reg.rollback("prompt", "p", actor="x")
    assert code(e) == "POLICY_NOTHING_ACTIVE"
    reg.activate("prompt", "p", 1, actor="x")
    with pytest.raises(PolicyRegistryError) as e:
        reg.rollback("prompt", "p", actor="x")
    assert code(e) == "POLICY_NO_PREVIOUS"


def test_activation_is_per_kind_and_name(reg):
    reg.register("prompt", "p", "a")
    reg.register("policy", "p", {"k": 1})
    reg.activate("prompt", "p", 1, actor="x")
    assert reg.active("policy", "p") is None


# ================================================================================ immutability
@pytest.mark.parametrize("sql", [
    "UPDATE versions SET content = 'hacked'",
    "UPDATE versions SET version = 99",
    "DELETE FROM versions",
    "UPDATE activations SET version = 1",
    "DELETE FROM activations",
    "UPDATE bindings SET version = 1",
    "DELETE FROM bindings",
])
def test_history_cannot_be_rewritten_or_deleted_even_with_raw_sql(reg, db_path, sql):
    v = reg.register("prompt", "p", "original")
    reg.activate("prompt", "p", 1, actor="x")
    reg.bind_task("T-1", [v])
    with raw(db_path) as c, pytest.raises(sqlite3.DatabaseError) as e:
        c.execute(sql)
    assert "immutable" in str(e.value)
    assert reg.get("prompt", "p").content == "original" and reg.verify().ok


def test_kind_constraint_rejects_unknown_kinds_in_raw_inserts(reg, db_path):
    with raw(db_path) as c, pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO versions (kind,name,version,digest,content,author,note,created_at,chain) "
                  "VALUES ('weird','n',1,'d','c','a','','t','ch')")


def test_duplicate_version_numbers_are_impossible(reg, db_path):
    reg.register("prompt", "p", "a")
    with raw(db_path) as c, pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO versions (kind,name,version,digest,content,author,note,created_at,chain) "
                  "VALUES ('prompt','p',1,'d','c','a','','t','ch')")


# ================================================================================ tamper detection (verify)
def tamper(db_path: Path, trigger: str, sql: str, *args):
    with raw(db_path) as c:
        c.execute(f"DROP TRIGGER {trigger}")
        c.execute(sql, args)
        c.commit()


def test_verify_passes_on_honest_history(reg):
    for i in range(6):
        reg.register("prompt", "p", f"v{i}")
        reg.register("policy", "q", {"i": i})
    rep = reg.verify()
    assert rep.ok and rep.checked == 12 and rep.problems == []


def test_verify_on_empty_registry(reg):
    rep = reg.verify()
    assert rep.ok and rep.checked == 0


def test_verify_names_the_version_whose_content_was_edited(reg, db_path):
    for i in range(3):
        reg.register("prompt", "p", f"v{i}")
    tamper(db_path, "versions_no_update", "UPDATE versions SET content = ? WHERE name='p' AND version=2", "EVIL PROMPT")
    rep = reg.verify()
    assert not rep.ok
    assert any("prompt:p@2" in p and "digest" in p for p in rep.problems)
    assert not any("prompt:p@1" in p for p in rep.problems)


def test_verify_catches_a_rewritten_digest_via_the_chain(reg, db_path):
    for i in range(3):
        reg.register("prompt", "p", f"v{i}")
    new_text = "forged"
    tamper(db_path, "versions_no_update",
           "UPDATE versions SET content=?, digest=? WHERE name='p' AND version=2", new_text, pv.digest_of(new_text))
    rep = reg.verify()
    assert not rep.ok and any("prompt:p@2" in p and "chain" in p for p in rep.problems)


def test_verify_catches_deleted_middle_version(reg, db_path):
    for i in range(4):
        reg.register("prompt", "p", f"v{i}")
    tamper(db_path, "versions_no_delete", "DELETE FROM versions WHERE name='p' AND version=2")
    rep = reg.verify()
    assert not rep.ok and any("gap" in p for p in rep.problems)
    assert any("prompt:p@3" in p for p in rep.problems)


def test_verify_catches_a_forged_tail_that_skips_the_chain(reg, db_path):
    reg.register("prompt", "p", "v0")
    d = pv.digest_of("sneaky")
    with raw(db_path) as c:
        c.execute("INSERT INTO versions (kind,name,version,digest,content,parent_version,author,note,created_at,chain) "
                  "VALUES ('prompt','p',2,?,?,1,'evil','','t','not-the-real-chain')", (d, "sneaky"))
        c.commit()
    rep = reg.verify()
    assert not rep.ok and any("prompt:p@2" in p and "chain" in p for p in rep.problems)


def test_verify_reports_every_problem_not_just_the_first(reg, db_path):
    reg.register("prompt", "a", "x")
    reg.register("prompt", "b", "y")
    tamper(db_path, "versions_no_update", "UPDATE versions SET content = 'z'")
    rep = reg.verify()
    assert sum("digest" in p for p in rep.problems) == 2


# ================================================================================ task binding
def test_bind_and_read_back_exact_versions(reg):
    p1 = reg.register("prompt", "planner", "one")
    p2 = reg.register("prompt", "planner", "two")
    pol = reg.register("policy", "budget", {"retries": 1})
    assert reg.bind_task("T-9", [p1, pol]) == ["prompt:planner@1", "policy:budget@1"]
    assert [v.ref for v in reg.bindings("T-9")] == ["policy:budget@1", "prompt:planner@1"]
    reg.bind_task("T-10", [p2])
    assert reg.tasks_for("prompt", "planner", 1) == ["T-9"] and reg.tasks_for("prompt", "planner", 2) == ["T-10"]
    assert reg.bindings("T-none") == []


def test_binding_is_idempotent_but_conflicting_rebind_is_refused(reg):
    p1 = reg.register("prompt", "p", "one")
    p2 = reg.register("prompt", "p", "two")
    reg.bind_task("T", [p1])
    assert reg.bind_task("T", [p1]) == ["prompt:p@1"]
    with pytest.raises(PolicyRegistryError) as e:
        reg.bind_task("T", [p2])
    assert code(e) == "POLICY_CONFLICT" and [v.ref for v in reg.bindings("T")] == ["prompt:p@1"]


def test_bind_is_atomic_one_bad_version_binds_nothing(reg):
    good = reg.register("prompt", "p", "one")
    forged = pv.PolicyVersion("prompt", "ghost", 1, "d" * 64, "x", None, "a", "", "t", "c")
    with pytest.raises(PolicyRegistryError) as e:
        reg.bind_task("T", [good, forged])
    assert code(e) == "POLICY_NOT_FOUND" and reg.bindings("T") == []


def test_bind_rejects_a_version_object_with_a_mismatched_digest(reg):
    good = reg.register("prompt", "p", "one")
    lie = pv.PolicyVersion(good.kind, good.name, good.version, "0" * 64, good.content, None, "a", "", "t", "c")
    with pytest.raises(PolicyRegistryError):
        reg.bind_task("T", [lie])


@pytest.mark.parametrize("task", ["", "  ", None, 5, "a\x00b"])
def test_bad_task_ids(reg, task):
    v = reg.register("prompt", "p", "x")
    with pytest.raises(PolicyRegistryError) as e:
        reg.bind_task(task, [v])
    assert code(e) == "POLICY_BAD_TASK"


def test_tasks_for_unknown_version_errors(reg):
    with pytest.raises(PolicyRegistryError):
        reg.tasks_for("prompt", "nope", 1)


# ================================================================================ diff
def test_prompt_diff(reg):
    reg.register("prompt", "p", "keep\nold line\nend")
    reg.register("prompt", "p", "keep\nnew line\nextra\nend")
    d = reg.diff("prompt", "p", 1, 2)
    assert d["added_lines"] == 2 and d["removed_lines"] == 1 and not d["identical"]
    assert "-old line" in d["unified"] and "+new line" in d["unified"] and "p@1" in d["unified"]
    assert reg.diff("prompt", "p", 1, 1)["identical"] is True


def test_policy_diff_is_key_level_and_nested(reg):
    reg.register("policy", "b", {"a": 1, "keep": True, "n": {"x": 1, "y": 2}, "gone": "z"})
    reg.register("policy", "b", {"a": 2, "keep": True, "n": {"x": 1, "y": 3, "w": 9}, "new": [1]})
    d = reg.diff("policy", "b", 1, 2)
    assert d["added"] == {"n.w": 9, "new": [1]}
    assert d["removed"] == {"gone": "z"}
    assert d["changed"] == {"a": {"from": 1, "to": 2}, "n.y": {"from": 2, "to": 3}}


# ================================================================================ persistence / lifecycle
def test_everything_persists_across_reopen(db_path):
    with PolicyRegistry(db_path) as r:
        v = r.register("prompt", "p", "one")
        r.register("prompt", "p", "two")
        r.activate("prompt", "p", 1, actor="x")
        r.bind_task("T", [v])
    with PolicyRegistry(db_path) as r2:
        assert r2.get("prompt", "p").version == 2 and r2.active("prompt", "p").version == 1
        assert [x.ref for x in r2.bindings("T")] == ["prompt:p@1"] and r2.verify().ok
        assert r2.register("prompt", "p", "three").version == 3


def test_use_after_close_is_a_clean_error_and_close_is_idempotent(db_path):
    r = PolicyRegistry(db_path)
    r.close()
    r.close()
    with pytest.raises(PolicyRegistryError) as e:
        r.register("prompt", "p", "x")
    assert code(e) == "POLICY_CLOSED"


def test_in_memory_registry_works(tmp_path):
    with PolicyRegistry() as r:
        assert r.register("prompt", "p", "x").version == 1 and r.verify().ok


def test_two_registry_objects_on_one_file_see_each_others_writes(db_path):
    with PolicyRegistry(db_path) as a, PolicyRegistry(db_path) as b:
        a.register("prompt", "p", "from a")
        assert b.register("prompt", "p", "from b").version == 2
        assert [v.content for v in a.history("prompt", "p")] == ["from a", "from b"]


# ================================================================================ concurrency
def test_threads_get_distinct_contiguous_versions(db_path):
    errors, results = [], []

    def worker(i):
        try:
            with PolicyRegistry(db_path) as r:
                for j in range(5):
                    results.append(r.register("prompt", "hot", f"writer {i} item {j}").version)
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert errors == []
    assert sorted(results) == list(range(1, 41))
    with PolicyRegistry(db_path) as r:
        assert [v.version for v in r.history("prompt", "hot")] == list(range(1, 41)) and r.verify().ok


def test_separate_processes_get_distinct_contiguous_versions(db_path):
    script = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from apex.eval.policy_versions import PolicyRegistry\n"
        "with PolicyRegistry(sys.argv[2]) as r:\n"
        "    for j in range(5): r.register('prompt', 'shared', f'proc {sys.argv[3]} item {j}')\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", script, str(ROOT), str(db_path), str(i)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for i in range(4)]
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err.decode()[-800:]
    with PolicyRegistry(db_path) as r:
        hist = r.history("prompt", "shared")
        assert [v.version for v in hist] == list(range(1, 21))
        assert len({v.digest for v in hist}) == 20 and r.verify().ok


def test_concurrent_identical_registration_creates_exactly_one_version(db_path):
    barrier = threading.Barrier(6)
    out = []

    def worker():
        with PolicyRegistry(db_path) as r:
            barrier.wait()
            out.append(r.register("prompt", "same", "identical content").version)

    ts = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert out == [1] * 6
    with PolicyRegistry(db_path) as r:
        assert len(r.history("prompt", "same")) == 1


# ================================================================================ self-demo
def test_self_demo_prints_the_pass_token(capsys):
    assert pv.main([]) == 0
    assert pv.PASS_TOKEN in capsys.readouterr().out


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("APEX-123 PASS: prompt & policy version registry - immutable, hash-chained, race-safe (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
