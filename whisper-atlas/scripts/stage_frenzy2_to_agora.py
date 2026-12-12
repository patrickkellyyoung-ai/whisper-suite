"""Keep Agora locked and stage all 120 Whisper ATLAS Frenzy 2 tickets (ATLAS-183..ATLAS-302) as OPEN unassigned."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

PLAN_JSON = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\plans\frenzy2_tickets.json")
REPO_ROOT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"


def main() -> None:
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper ATLAS Frenzy 2 staged for launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper ATLAS Frenzy 2 staged for launch.")

    data = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    tickets = data["tickets"]

    conn = L.get_db()
    try:
        inserted = 0
        updated = 0
        for t in tickets:
            tid = t["id"]
            full_path = f"{REPO_ROOT}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: Whisper ATLAS Frenzy 2 (Native Rust/CUDA + Multi-GPU Offload + Batching + Web Dashboard)\n"
                f"Epic: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: Real working code only. Zero stubs, zero fake outputs, zero duplicate model weight files. "
                f"Must pass real executable tests and carry a sealed TEST RECEIPT via runner_cli.py."
            )
            exists = conn.execute("SELECT id FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                conn.execute(
                    """
                    UPDATE bounties
                    SET track = ?, title = ?, description = ?, points = ?,
                        status = 'OPEN', assigned_lead = NULL, eligible_members = NULL,
                        claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    ("Whisper ATLAS Frenzy 2", title, desc, int(t["points"]), tid),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO bounties
                    (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                    VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))
                    """,
                    (tid, "Whisper ATLAS Frenzy 2", title, desc, int(t["points"])),
                )
                inserted += 1
        conn.commit()

        f2_cnt, f2_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track = 'Whisper ATLAS Frenzy 2' AND status = 'OPEN' AND claimed_by IS NULL"
        ).fetchone()
        f1_done = conn.execute(
            "SELECT COUNT(*) FROM bounties WHERE track = 'Whisper ATLAS Frenzy 1' AND status = 'COMPLETED'"
        ).fetchone()[0]
    finally:
        conn.close()

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "frenzy1_completed_untouched": f1_done,
        "frenzy2_inserted": inserted,
        "frenzy2_updated": updated,
        "frenzy2_staged_open_unassigned": f2_cnt,
        "frenzy2_total_points": f2_pts,
        "id_range": f"{tickets[0]['id']}..{tickets[-1]['id']}",
    }, indent=2))


if __name__ == "__main__":
    main()
