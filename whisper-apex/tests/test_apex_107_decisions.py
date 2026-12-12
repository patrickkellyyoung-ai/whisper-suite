"""APEX-107: Test Architecture decision records (ADRs) store."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.decisions import AdrStore


def test_adr_store_lifecycle() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        store = AdrStore(Path(tmpdir) / "adrs.db")
        a1 = store.record_adr(
            "ADR-001",
            "Use SQLite WAL",
            "Need concurrent reads",
            "Enable WAL mode",
            "Zero lock errors",
        )
        assert a1.status == "accepted"

        a2 = store.record_adr(
            "ADR-002",
            "Use Paged KV",
            "Long context",
            "16-token pages",
            "Bounded VRAM",
        )
        sup = store.supersede_adr("ADR-001", "ADR-002")
        assert sup.status == "superseded" and sup.superseded_by == "ADR-002"
        assert len(store.list_adrs(status="accepted")) == 1


if __name__ == "__main__":
    test_adr_store_lifecycle()
    print("APEX-107 PASS: AdrStore lifecycle & supersession verified.")
