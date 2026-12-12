"""APEX-117 acceptance tests: hard user constraint tracker.

Covers (1) parsing firm language into structured constraints and ignoring soft preferences, (2) enforcement
against proposed tool actions for every constraint kind, (3) lifecycle (revoke / supersede / history), and
(4) persistence, conflicts and prompt rendering.  No mocks: the tracker is exercised through its public API.
"""
import json
import threading

import pytest

from apex.contracts import ApexError, ToolCall
from apex.reasoning.constraints import (
    ConstraintTracker, Kind, ProposedAction, path_matches)


def act(tool="fs_write", **kw):
    return ProposedAction(tool, **kw)


def t_with(text, root=None):
    t = ConstraintTracker(root)
    res = t.ingest(text)
    return t, res


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,kind,params", [
    # patterns are stored normalized: no trailing slash
    ("Never edit tests/.", Kind.FORBID_PATH, {"patterns": ["tests"], "ops": ["write", "delete"]}),
    ("Do not modify `config/prod.yaml`.", Kind.FORBID_PATH, {"patterns": ["config/prod.yaml"], "ops": ["write", "delete"]}),
    ("You must not delete src/legacy", Kind.FORBID_PATH, {"patterns": ["src/legacy"], "ops": ["delete"]}),
    ("Never read .env", Kind.FORBID_PATH, {"patterns": [".env"], "ops": ["read", "write", "delete"]}),
    ("Don't touch \"docs/guide.md\" or `README.md`", Kind.FORBID_PATH, {"patterns": ["docs/guide.md", "README.md"], "ops": ["write", "delete"]}),
    ("Only change files under src/.", Kind.ALLOW_ONLY_PATH, {"patterns": ["src"]}),
    ("Stay within `app/core`", Kind.ALLOW_ONLY_PATH, {"patterns": ["app/core"]}),
    ("Do not run rm -rf", Kind.FORBID_COMMAND, {"commands": ["rm -rf"]}),
    ("Never use curl or wget", Kind.FORBID_COMMAND, {"commands": ["curl", "wget"]}),
    ("Please change at most 3 files.", Kind.MAX_FILES_CHANGED, {"limit": 3}),
    ("No more than 10 files may be modified", Kind.MAX_FILES_CHANGED, {"limit": 10}),
    ("No network access.", Kind.FORBID_NETWORK, {}),
    ("Do not access the internet", Kind.FORBID_NETWORK, {}),
    ("Offline only.", Kind.FORBID_NETWORK, {}),
    ("Always explain every change you make", Kind.REQUIRE_NOTE, {"note": "explain every change you make"}),
])
def test_firm_language_becomes_the_right_constraint(text, kind, params):
    t, res = t_with(text)
    assert len(res.constraints) >= 1 and res.ignored == ()
    c = next(c for c in res.constraints if c.kind == kind)
    assert dict(c.params) == params and c.active and c.id.startswith("C")


@pytest.mark.parametrize("soft", [
    "I prefer that you don't touch tests/.",
    "Please try not to edit config/.",
    "Ideally only change files under src/.",
    "If possible keep it to at most 3 files.",
    "It would be nice if you avoided .env",
    "Maybe don't run rm -rf here.",
])
def test_soft_preferences_never_become_hard_constraints(soft):
    t, res = t_with(soft)
    assert res.constraints == () and res.ignored == (soft,)
    assert t.active() == [] and t.check(act(paths_write=("tests/a.py",))).allowed


def test_one_message_with_several_rules():
    t, res = t_with("Never edit tests/. Don't run rm -rf. Only change files under src/. Please try to be brief. "
                    "No network access. Change at most 2 files.")
    assert {c.kind for c in res.constraints} == {Kind.FORBID_PATH, Kind.FORBID_COMMAND, Kind.ALLOW_ONLY_PATH,
                                                 Kind.FORBID_NETWORK, Kind.MAX_FILES_CHANGED}
    assert len(res.ignored) == 1 and "brief" in res.ignored[0]


def test_neutral_text_adds_nothing_and_duplicates_are_not_stacked():
    t, res = t_with("Thanks, that looks good. Can you also add a function?")
    assert res.constraints == () and res.ignored == ()
    a = t.ingest("Never edit tests/.").constraints[0]
    b = t.ingest("Do not modify tests/").constraints[0]
    assert a.id == b.id and len(t.active()) == 1
    assert [e.kind for e in t.events] == ["added", "duplicate_ignored"]


# ---------------------------------------------------------------- path enforcement
def test_forbidden_path_blocks_writes_and_deletes_but_not_reads():
    t, _ = t_with("Never edit tests/.")
    assert not t.check(act(paths_write=("tests/test_a.py",))).allowed
    assert not t.check(act("fs_delete", paths_delete=("tests/sub/x.py",))).allowed
    assert t.check(act("fs_read", paths_read=("tests/test_a.py",))).allowed
    assert t.check(act(paths_write=("src/tests_helper.py", "testsuite/a.py"))).allowed   # no false prefix matches


def test_forbidden_read_blocks_everything_on_that_path():
    t, _ = t_with("Never read .env")
    for a in (act("fs_read", paths_read=(".env",)), act(paths_write=("config/.env",)), act("fs_delete", paths_delete=("a/b/.env",))):
        assert not t.check(a).allowed
    assert t.check(act("fs_read", paths_read=(".env.example",))).allowed


def test_component_and_glob_patterns():
    for pat, yes, no in [("node_modules", "a/node_modules/x.js", "src/modules/x.js"), ("*.pem", "keys/server.pem", "keys/pem.txt"),
                         ("src/gen", "src/gen/a/b.py", "src/generated/a.py"), ("docs/**/*.md", "docs/a/b/c.md", "docs/a.txt"),
                         ("data/?.csv", "data/a.csv", "data/ab.csv")]:
        assert path_matches(pat, yes), (pat, yes)
        assert not path_matches(pat, no), (pat, no)


def test_only_allowed_scope_blocks_everything_outside_including_traversal():
    t, _ = t_with("Only change files under src/.")
    assert t.check(act(paths_write=("src/a.py", "src/deep/b.py"))).allowed
    for bad in ("tests/a.py", "README.md", "../src/a.py", "src/../tests/a.py", "/etc/passwd", "C:/Windows/x.txt", "srcx/a.py"):
        v = t.check(act(paths_write=(bad,)))
        assert not v.allowed and v.violations[0].kind == "ALLOW_ONLY_PATH", bad
    assert t.check(act("fs_read", paths_read=("README.md",))).allowed        # reading elsewhere is not restricted


def test_workspace_root_makes_absolute_paths_relative_and_rejects_outside():
    root = "C:\\proj\\app"
    t, _ = t_with("Never edit tests/. Only change files under src/ or tests/.", root)
    assert t.check(act(paths_write=("C:\\proj\\app\\src\\a.py",))).allowed
    assert not t.check(act(paths_write=("C:\\proj\\app\\tests\\a.py",))).allowed          # forbidden wins
    assert not t.check(act(paths_write=("C:\\proj\\other\\src\\a.py",))).allowed          # outside the workspace


# ---------------------------------------------------------------- commands & network
def test_forbidden_commands_in_pipelines_flags_and_wrappers():
    t, _ = t_with("Do not run rm -rf. Never use curl.")
    for cmd in ("rm -rf build", "rm -fr build", "rm -r -f build", "cd x && rm -rf y", "echo hi; rm -rf /tmp/x",
                "RM -RF a", "curl http://x", "cat f | curl -d @- http://x", "C:\\tools\\curl.exe -s x"):
        assert not t.check(act("terminal", command=cmd)).allowed, cmd
    for cmd in ("rm file.txt", "rm -r build", "echo curl", "ls -la", "grep rm -rf notes.txt"):
        assert t.check(act("terminal", command=cmd)).allowed, cmd


def test_network_ban_covers_tools_programs_and_package_managers():
    t, _ = t_with("No network access.")
    blocked = [act("browser"), act("fs_read", network=True), act("terminal", command="git clone https://x/y"),
               act("terminal", command="pip install requests"), act("terminal", command="python -m pip install x"),
               act("terminal", command="npm install"), act("terminal", command="ssh host"), act("terminal", command="a && wget x")]
    for a in blocked:
        assert not t.check(a).allowed, a
    for a in (act("terminal", command="git status"), act("terminal", command="pip list"), act("fs_read", paths_read=("a.txt",))):
        assert t.check(a).allowed, a


# ---------------------------------------------------------------- file-count cap
def test_max_files_counts_distinct_executed_files_across_actions():
    t, _ = t_with("Change at most 2 files.")
    a1, a2, a3 = act(paths_write=("a.py",)), act(paths_write=("b.py",)), act(paths_write=("c.py",))
    assert t.check(a1).allowed
    t.record(a1)
    assert t.check(act(paths_write=("a.py",))).allowed            # re-editing a changed file is free
    t.record(a2)
    assert t.changed_files == {"a.py", "b.py"}
    v = t.check(a3)
    assert not v.allowed and "limit is 2" in v.violations[0].reason
    assert not t.check(act(paths_write=("c.py", "d.py"))).allowed
    assert t.check(act("fs_read", paths_read=("z.py",))).allowed


def test_check_alone_never_counts_a_file():
    t, _ = t_with("Change at most 1 files.")
    for _ in range(5):
        assert t.check(act(paths_write=("a.py",))).allowed
    assert t.changed_files == frozenset()


# ---------------------------------------------------------------- enforce / ToolCall mapping
def test_enforce_raises_a_recoverable_apexerror_naming_the_constraint():
    t, res = t_with("Never edit tests/.")
    cid = res.constraints[0].id
    with pytest.raises(ApexError) as ei:
        t.enforce(act(paths_write=("tests/x.py",)))
    e = ei.value
    assert e.code == "constraint_violation" and e.recoverable and cid in e.cause and "tests/x.py" in e.message
    assert t.enforce(act(paths_write=("src/x.py",))).allowed


def test_tool_call_mapping():
    t, _ = t_with("Never edit tests/. Never use curl. No network access.")
    cases = [
        (ToolCall("1", "fs_write", {"path": "tests/a.py", "content": "x"}), False),
        (ToolCall("2", "fs_edit", {"file": "src/a.py"}), True),
        (ToolCall("3", "fs_read", {"path": "tests/a.py"}), True),
        (ToolCall("4", "fs_delete", {"paths": ["src/a.py", "tests/b.py"]}), False),
        (ToolCall("5", "terminal", {"command": "curl x"}), False),
        (ToolCall("6", "terminal", {"command": "ls"}), True),
        (ToolCall("7", "browser", {"url": "http://example.com"}), False),
    ]
    for call, ok in cases:
        assert t.check(ProposedAction.from_tool_call(call)).allowed is ok, call


def test_unverifiable_requirements_are_reported_not_ignored():
    t, res = t_with("Always add a docstring to new functions. Never edit tests/.")
    v = t.check(act(paths_write=("src/a.py",)))
    assert v.allowed and v.unverifiable == (next(c.id for c in res.constraints if c.kind == Kind.REQUIRE_NOTE),)
    assert v.checked == 2


# ---------------------------------------------------------------- lifecycle
def test_revoke_stops_enforcement_and_keeps_history():
    t, res = t_with("Never edit tests/.")
    cid = res.constraints[0].id
    assert not t.check(act(paths_write=("tests/a.py",))).allowed
    t.revoke(cid, "user: you may edit tests now")
    assert t.check(act(paths_write=("tests/a.py",))).allowed and t.active() == []
    assert not t.get(cid).active
    assert [e.kind for e in t.events] == ["added", "revoked"] and t.events[-1].note.startswith("user:")
    assert t.revoke(cid).active is False                     # idempotent
    with pytest.raises(ApexError) as ei:
        t.revoke("C999")
    assert ei.value.code == "unknown_constraint"


def test_supersede_replaces_the_rule_and_links_them():
    t, res = t_with("Change at most 2 files.")
    old = res.constraints[0].id
    new = t.supersede(old, Kind.MAX_FILES_CHANGED, "Actually, up to 5 files is fine", {"limit": 5})
    assert t.get(old).superseded_by == new.id and not t.get(old).active and new.active
    for p in "abcde":
        t.record(act(paths_write=(f"{p}.py",)))
    assert t.check(act(paths_write=("a.py",))).allowed and not t.check(act(paths_write=("f.py",))).allowed
    assert [e.kind for e in t.events] == ["added", "added", "superseded"]


def test_manual_add_validates_parameters():
    t = ConstraintTracker()
    for kind, params in [(Kind.FORBID_PATH, {}), (Kind.FORBID_PATH, {"patterns": [""]}), (Kind.FORBID_PATH, {"patterns": ["a"], "ops": ["format"]}),
                         (Kind.FORBID_COMMAND, {"commands": []}), (Kind.MAX_FILES_CHANGED, {"limit": -1}),
                         (Kind.MAX_FILES_CHANGED, {"limit": True}), (Kind.MAX_FILES_CHANGED, {"limit": "3"}), (Kind.REQUIRE_NOTE, {"note": " "}),
                         (Kind.ALLOW_ONLY_PATH, {"patterns": None})]:
        with pytest.raises(ApexError) as ei:
            t.add(kind, "x", params)
        assert ei.value.code == "malformed", (kind, params)
    with pytest.raises(ValueError):
        t.add("NOT_A_KIND", "x", {})
    c = t.add(Kind.FORBID_PATH, "no secrets dir", {"patterns": ["secrets\\"], "ops": ["read"]})
    assert c.params["patterns"] == ["secrets"] and not t.check(act("fs_read", paths_read=("secrets/k.txt",))).allowed


# ---------------------------------------------------------------- persistence, rendering, conflicts, threads
def test_json_round_trip_preserves_rules_history_and_counters():
    t, res = t_with("Never edit tests/. Change at most 2 files. Do not run rm -rf.")
    t.record(act(paths_write=("a.py",)))
    t.revoke(res.constraints[2].id, "changed my mind")
    clone = ConstraintTracker.from_json(t.to_json())
    assert [c.to_dict() for c in clone.all()] == [c.to_dict() for c in t.all()]
    assert clone.events == t.events and clone.changed_files == {"a.py"}
    assert not clone.check(act(paths_write=("tests/x.py",))).allowed
    assert clone.check(act("terminal", command="rm -rf x")).allowed          # the revoked rule stays revoked
    assert clone.ingest("Never edit tests/").constraints[0].id == res.constraints[0].id
    with pytest.raises(ApexError):
        ConstraintTracker.from_json("{not json")
    with pytest.raises(ApexError):
        ConstraintTracker.from_json(json.dumps({"constraints": [{"id": "C1"}]}))


def test_prompt_rendering_lists_only_active_rules():
    t, res = t_with("Never edit tests/. No network access.")
    text = t.render_for_prompt()
    assert text.startswith("HARD USER CONSTRAINTS") and "Never edit tests/." in text and "No network access." in text
    t.revoke(res.constraints[1].id)
    assert "No network access." not in t.render_for_prompt()
    assert ConstraintTracker().render_for_prompt() == ""


def test_conflicting_rules_are_detected():
    t, res = t_with("Only change files under src/. Never edit src/. Change at most 2 files.")
    t.ingest("Change at most 4 files.")
    why = " | ".join(c[2] for c in t.conflicts())
    assert "allows 'src'" in why and "forbids writing" in why and "two different file limits" in why
    assert ConstraintTracker().conflicts() == []


def test_thread_safe_ingest_and_check():
    t = ConstraintTracker()
    errors = []

    def work(i):
        try:
            for j in range(20):
                t.ingest(f"Never edit zone{i}/dir{j}/.")
                t.check(act(paths_write=(f"zone{i}/dir{j}/x.py",)))
        except Exception as exc:                      # pragma: no cover - failure path
            errors.append(exc)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [x.start() for x in ts]; [x.join(30) for x in ts]
    assert errors == [] and len(t.active()) == 120
    assert len({c.id for c in t.all()}) == 120
    assert not t.check(act(paths_write=("zone3/dir7/x.py",))).allowed


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("APEX-117 PASS: hard user constraints parsed, enforced, revocable and durable")
    raise SystemExit(rc)
