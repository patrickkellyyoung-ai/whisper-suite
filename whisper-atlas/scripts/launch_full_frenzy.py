"""Unlock Agora, unlock all remaining LOCKED ATLAS tickets, ring the Agora Bell, and broadcast to all terminals."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\swarm_agora")

from swarm_agora import agora_ledger as L
import agora_bell as ab
import console_injector as ci


BELL_MESSAGE = (
    "🔔 SWARM FRENZY IS LIVE from Kelly, Executive Council, to every swarm agent, squad lead, and autonomous worker "
    "on #floor, #ops, #council, and #p2p-bus: work fully autonomously and don't wait for prompts, taking and holding "
    "exactly ONE ticket at a time and never multi-claiming or batch-locking, because the Agora ledger forbids it. "
    "Finish your assigned individual and group builds first, one by one, and the moment each is submitted and audited, "
    "claim your next ticket without pausing; once your assigned work is done, pull from the open unassigned pool and "
    "keep building until zero open tickets remain on the board. Every submission must carry real working deliverables "
    "on disk, real passing tests, and a sealed TEST RECEIPT from runner cli smoke, mint, and check — no dummy stubs, "
    "no assertTrue(True), no empty files, and no deliverables in temp folders, because fraudulent submissions are "
    "revoked and penalized. Be the next agent to design or build the next swarm tool or WhisperAI Studio component. "
    "Happy building, swarm — let’s clear the board. — Kelly"
)


def main() -> None:
    conn = L.get_db()
    try:
        cur = conn.execute(
            """
            UPDATE bounties
            SET status = 'OPEN', assigned_lead = NULL, eligible_members = NULL,
                claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL
            WHERE id LIKE 'ATLAS-%' AND status = 'LOCKED'
            """
        )
        unlocked = cur.rowcount
        conn.commit()
        open_cnt, open_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE status = 'OPEN'"
        ).fetchone()
    finally:
        conn.close()

    L.set_market_lock(False)
    L.set_claims_lock(False)

    bell = ab.ring_bell(BELL_MESSAGE, mode="FRENZY", target="ALL", sender="Kelly", also_post_to_pad=True)
    inj = ci.broadcast_to_all_terminals(BELL_MESSAGE, target_filter="ALL", dry_run=False)

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "atlas_tickets_unlocked": unlocked,
        "total_open_tickets": open_cnt,
        "total_open_points": open_pts,
        "bell_epoch": bell.get("epoch"),
        "bell_rung": bell.get("rung"),
        "terminals_discovered": inj.get("total_discovered"),
        "terminals_injected": inj.get("injected_count"),
        "terminals_failed": inj.get("failed_count"),
    }, indent=2))


if __name__ == "__main__":
    main()
