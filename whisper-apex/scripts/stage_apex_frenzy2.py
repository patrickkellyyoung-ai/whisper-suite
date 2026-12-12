"""Lock Agora and stage all 80 Whisper APEX Wave 2 tickets (APEX-096..APEX-175) as OPEN unassigned."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_apex")
PLAN_F2 = REPO_ROOT / "plans" / "apex_frenzy2_tickets.json"


def main() -> None:
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper APEX Wave 2 (80 tickets) stocked and awaiting launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper APEX Wave 2 (80 tickets) stocked and awaiting launch.")

    data = json.loads(PLAN_F2.read_text(encoding="utf-8"))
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
                f"Project: Whisper APEX — Universal Autonomous AI Agent (Wave 2: Durable Resume, Memory/RAG, Eval, IDE UI & Release QA)\n"
                f"Group: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Shared Contracts: C:\\Users\\Kelly\\Desktop\\Projects\\whisper_apex\\apex\\contracts.py\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: Real working code only. Zero stubs, zero fake tool outputs, zero dummy assertions. "
                f"Must pass real executable pytest tests and carry a sealed Ed25519 TEST RECEIPT via runner_cli.py."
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
                    ("Whisper APEX Frenzy 2", title, desc, int(t["points"]), tid),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO bounties
                    (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                    VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))
                    """,
                    (tid, "Whisper APEX Frenzy 2", title, desc, int(t["points"])),
                )
                inserted += 1
        conn.commit()
        f1_done = conn.execute(
            "SELECT COUNT(*) FROM bounties WHERE track = 'Whisper APEX Frenzy 1' AND status = 'COMPLETED'"
        ).fetchone()[0]
        f2_cnt, f2_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track = 'Whisper APEX Frenzy 2' AND status = 'OPEN'"
        ).fetchone()
    finally:
        conn.close()

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "wave1_completed": f1_done,
        "wave2_inserted": inserted,
        "wave2_updated": updated,
        "wave2_staged_open": f2_cnt,
        "wave2_points": f2_pts,
        "id_range": f"{tickets[0]['id']}..{tickets[-1]['id']}",
    }, indent=2))


if __name__ == "__main__":
    main()
