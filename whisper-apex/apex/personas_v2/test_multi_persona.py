"""APEX2-026: multi-persona isolation suite (12 personas, zero bleed).

Exercises the real PersonaMemoryStore (SQLite) and PersonaPerms modules in this
package. Every test builds 12 personas and checks that memory writes, memory
reads, deletes, and permission grants for one persona never leak into another.

Run:  python apex/personas_v2/test_multi_persona.py
Pass token: MULTI-PERSONA ZERO-BLEED PASS
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.memory_store import PersonaMemoryStore  # noqa: E402
from apex.personas_v2.persona_perms import PersonaPerms  # noqa: E402

PERSONAS = [f"persona_{i:02d}" for i in range(12)]
PASS_TOKEN = "MULTI-PERSONA ZERO-BLEED PASS"


def _store(tmp: Path) -> PersonaMemoryStore:
    return PersonaMemoryStore(tmp / "personas.db")


def _seed(store: PersonaMemoryStore) -> None:
    for pid in PERSONAS:
        for n in range(3):
            store.add_memory(pid, f"{pid} secret note {n}", importance=0.1 * (n + 1), tags=[pid])


def test_each_persona_reads_only_its_own_memories(tmp: Path) -> None:
    store = _store(tmp)
    _seed(store)
    for pid in PERSONAS:
        rows = store.query_memories(pid, limit=100)
        assert len(rows) == 3, (pid, len(rows))
        assert all(r["persona_id"] == pid for r in rows), pid
        assert all(r["content"].startswith(pid) for r in rows), pid
        assert all(r["tags"] == [pid] for r in rows), pid


def test_search_never_crosses_persona_boundary(tmp: Path) -> None:
    store = _store(tmp)
    _seed(store)
    # every persona's rows contain "secret"; a search must still stay in-persona
    for pid in PERSONAS:
        hits = store.query_memories(pid, search="secret", limit=100)
        assert len(hits) == 3, (pid, len(hits))
        assert all(h["persona_id"] == pid for h in hits), pid
    # a term that exists only in another persona's text returns nothing here
    assert store.query_memories("persona_00", search="persona_07") == []


def test_delete_one_persona_leaves_the_other_eleven_intact(tmp: Path) -> None:
    store = _store(tmp)
    _seed(store)
    removed = store.delete_persona_memories("persona_05")
    assert removed == 3, removed
    assert store.query_memories("persona_05") == []
    for pid in PERSONAS:
        if pid == "persona_05":
            continue
        assert len(store.query_memories(pid, limit=100)) == 3, pid


def test_unknown_persona_sees_nothing(tmp: Path) -> None:
    store = _store(tmp)
    _seed(store)
    assert store.query_memories("persona_99") == []
    assert store.delete_persona_memories("persona_99") == 0


def test_persisted_memory_survives_reopen_without_bleed(tmp: Path) -> None:
    store = _store(tmp)
    _seed(store)
    reopened = PersonaMemoryStore(tmp / "personas.db")
    assert reopened.get_schema_version() == PersonaMemoryStore.SCHEMA_VERSION
    for pid in PERSONAS:
        rows = reopened.query_memories(pid, limit=100)
        assert len(rows) == 3 and all(r["persona_id"] == pid for r in rows), pid


def test_permission_grant_is_per_persona(tmp: Path) -> None:
    perms = PersonaPerms(default_level="read_only")
    for i, pid in enumerate(PERSONAS):
        perms.set_level(pid, "write" if i % 2 == 0 else "read_only")
    for i, pid in enumerate(PERSONAS):
        decision = perms.check(pid, "write_file")
        assert decision.persona_id == pid, pid
        assert decision.allowed == (i % 2 == 0), (pid, decision.reason)
    # removing one profile falls back to the default level for that persona only
    perms.remove_profile("persona_00")
    assert perms.check("persona_00", "write_file").allowed is False
    assert perms.check("persona_02", "write_file").allowed is True


def test_deny_rule_on_one_persona_does_not_affect_another(tmp: Path) -> None:
    perms = PersonaPerms(default_level="read_only")
    perms.set_profile("persona_00", "write", deny=["write_file"])
    perms.set_profile("persona_01", "write")
    assert perms.check("persona_00", "write_file").allowed is False
    assert perms.check("persona_01", "write_file").allowed is True


def test_audit_log_attributes_each_decision_to_its_persona(tmp: Path) -> None:
    perms = PersonaPerms(default_level="read_only")
    for pid in PERSONAS:
        perms.set_level(pid, "read_only")
        perms.check(pid, "read_file")
    log = perms.audit_log(limit=None)
    seen = {entry["persona_id"] for entry in log}
    assert seen == set(PERSONAS), seen
    for pid in PERSONAS:
        assert len(perms.audit_log(persona_id=pid)) == 1, pid


def main() -> int:
    tests = [
        test_each_persona_reads_only_its_own_memories,
        test_search_never_crosses_persona_boundary,
        test_delete_one_persona_leaves_the_other_eleven_intact,
        test_unknown_persona_sees_nothing,
        test_persisted_memory_survives_reopen_without_bleed,
        test_permission_grant_is_per_persona,
        test_deny_rule_on_one_persona_does_not_affect_another,
        test_audit_log_attributes_each_decision_to_its_persona,
    ]
    failures = 0
    for fn in tests:
        with tempfile.TemporaryDirectory() as d:
            try:
                fn(Path(d))
                print(f"ok   {fn.__name__}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {fn.__name__}: {exc}")
    if failures:
        print(f"{failures} test(s) failed")
        return 1
    print(f"{len(tests)} tests, {len(PERSONAS)} personas")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
