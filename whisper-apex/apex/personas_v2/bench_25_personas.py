"""High-cast 25-persona stress and memory-isolation benchmark (APEX2-029-R2).

Stress-tests PersonaMemoryStore with a 25-persona cast in one database. Every
persona writes its own memories, and every memory includes one keyword that all
personas share, so a search for that keyword is the case most likely to leak
between personas. The benchmark checks:

  * every persona reads back exactly the memories it wrote,
  * no memory from another persona ever appears in a read, including keyword search,
  * searching for another persona's private marker returns nothing,
  * deleting one persona leaves every other persona's memories untouched,
  * write and read throughput, reported (not asserted, since the host varies).

``run_benchmark(db_path, personas, per_persona)`` returns a ``BenchReport``.
"""

from __future__ import annotations

import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.personas_v2.memory_store import PersonaMemoryStore  # noqa: E402

SHARED_KEYWORD = "cast-roundtable"
PERSONA_COUNT = 25
PER_PERSONA = 40


@dataclass
class BenchReport:
    personas: int
    memories_written: int
    leaks: int = 0
    shared_search_hits: int = 0
    shared_search_leaks: int = 0
    foreign_marker_hits: int = 0
    counts_ok: bool = False
    delete_isolated: bool = False
    write_per_s: float = 0.0
    read_per_s: float = 0.0
    failures: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures and self.leaks == 0 and self.counts_ok and self.delete_isolated


def persona_id(i: int) -> str:
    return f"p{i:02d}"


def memory_text(pid: str, j: int) -> str:
    # Each memory carries the persona's private marker and the shared keyword.
    return f"[{pid}] note {j:03d} private-{pid}-{j:03d} {SHARED_KEYWORD}"


def run_benchmark(db_path: str, personas: int = PERSONA_COUNT, per_persona: int = PER_PERSONA) -> BenchReport:
    if personas < 2 or per_persona < 1:
        raise ValueError("need at least 2 personas and 1 memory each")
    store = PersonaMemoryStore(db_path)
    ids = [persona_id(i) for i in range(personas)]
    report = BenchReport(personas=personas, memories_written=0)

    start = time.perf_counter()
    for pid in ids:
        for j in range(per_persona):
            store.add_memory(pid, memory_text(pid, j), importance=(j % 10) / 10.0)
            report.memories_written += 1
    write_s = max(time.perf_counter() - start, 1e-9)
    report.write_per_s = report.memories_written / write_s

    start = time.perf_counter()
    all_reads = 0
    counts_ok = True
    for pid in ids:
        rows = store.query_memories(pid, limit=per_persona + 10)
        all_reads += len(rows)
        if len(rows) != per_persona:
            counts_ok = False
            report.failures.append(f"{pid} read {len(rows)} memories, expected {per_persona}")
        for row in rows:
            if row["persona_id"] != pid or f"[{pid}]" not in row["content"]:
                report.leaks += 1
                report.failures.append(f"{pid} received a foreign memory: {row['content']!r}")
    read_s = max(time.perf_counter() - start, 1e-9)
    report.read_per_s = all_reads / read_s
    report.counts_ok = counts_ok

    # Shared keyword search: every persona matches its own memories only.
    for pid in ids:
        hits = store.query_memories(pid, search=SHARED_KEYWORD, limit=per_persona + 10)
        report.shared_search_hits += len(hits)
        for row in hits:
            if row["persona_id"] != pid or f"[{pid}]" not in row["content"]:
                report.shared_search_leaks += 1
                report.leaks += 1

    # A private marker from one persona, searched under another persona, must not match.
    first, second = ids[0], ids[1]
    foreign = store.query_memories(second, search=f"private-{first}-", limit=5)
    report.foreign_marker_hits = len(foreign)
    if foreign:
        report.leaks += len(foreign)
        report.failures.append(f"{second} found {first}'s private marker")

    # Deleting one persona must not touch the others.
    before = {pid: len(store.query_memories(pid, limit=per_persona + 10)) for pid in ids[2:]}
    removed = store.delete_persona_memories(first)
    after = {pid: len(store.query_memories(pid, limit=per_persona + 10)) for pid in ids[2:]}
    report.delete_isolated = (removed == per_persona
                              and len(store.query_memories(first, limit=5)) == 0
                              and before == after)
    if not report.delete_isolated:
        report.failures.append(f"delete of {first} affected other personas or removed {removed}")
    return report


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rep = run_benchmark(str(Path(tmp) / "cast.db"))
    print(f"personas={rep.personas} memories={rep.memories_written} leaks={rep.leaks} "
          f"write/s={rep.write_per_s:.0f} read/s={rep.read_per_s:.0f}")
    if not rep.passed:
        for f in rep.failures:
            print("FAIL:", f)
        return 1
    print("bench_25_personas self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
