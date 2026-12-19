"""Instant non-blocking Whisper Lang ticket status check (active Frenzy + overall)."""
from __future__ import annotations

import sqlite3

DB_URI = "file:C:/Users/Kelly/Desktop/Projects/swarm_agora/agora.db?mode=ro&immutable=1"


def main() -> None:
    conn = sqlite3.connect(DB_URI, uri=True)
    cur = conn.cursor()

    tracks = cur.execute(
        "SELECT track, status, COUNT(*) FROM bounties "
        "WHERE id GLOB 'WHISP-[0-9][0-9][0-9]' AND CAST(SUBSTR(id, 7) AS INT) >= 201 "
        "GROUP BY track, status ORDER BY track, status"
    ).fetchall()
    active = cur.execute(
        "SELECT id, status, claimed_by, title FROM bounties "
        "WHERE id GLOB 'WHISP-[0-9][0-9][0-9]' AND CAST(SUBSTR(id, 7) AS INT) >= 201 "
        "AND status NOT IN ('OPEN', 'COMPLETED') ORDER BY id"
    ).fetchall()
    done = cur.execute(
        "SELECT id, claimed_by, title FROM bounties "
        "WHERE id GLOB 'WHISP-[0-9][0-9][0-9]' AND CAST(SUBSTR(id, 7) AS INT) >= 201 "
        "AND status = 'COMPLETED' ORDER BY rowid DESC LIMIT 12"
    ).fetchall()
    conn.close()

    total = sum(n for _, _, n in tracks)
    print(f"=== WHISPER LANG v1.0 EXPANSION ({total} tickets on board) ===")
    for tr, st, n in tracks:
        print(f"  [{tr}] {st:12s}: {n}")

    print(f"\n--- IN FLIGHT ({len(active)}) ---")
    for tid, st, owner, title in active:
        print(f"  {tid} [{st}] ({owner}) — {title}")

    print(f"\n--- RECENTLY COMPLETED ({len(done)} shown) ---")
    for tid, owner, title in reversed(done):
        print(f"  {tid} ({owner}) — {title}")


if __name__ == "__main__":
    main()
