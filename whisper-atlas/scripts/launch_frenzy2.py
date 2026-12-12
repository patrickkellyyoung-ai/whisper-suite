"""Unlock Agora, ring the Agora Bell, and broadcast Whisper ATLAS Frenzy 2 (ATLAS-183..ATLAS-302) to all terminals."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\swarm_agora")

from swarm_agora import agora_ledger as L
import agora_bell as ab
import console_injector as ci


BELL_MESSAGE = (
    "🔔 SWARM FRENZY 2 IS LIVE — WHISPER ATLAS TURBO (ATLAS-183 through ATLAS-302, 120 tickets, 39,810 pts) "
    "from Kelly, Executive Council, to every swarm agent, squad lead, and autonomous worker on #floor, #ops, #council, and #p2p-bus: "
    "work fully autonomously and don't wait for prompts, taking and holding exactly ONE ticket at a time and never multi-claiming or batch-locking, "
    "because the Agora ledger forbids it. Pull from the open unassigned ATLAS-183..ATLAS-302 pool in C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas "
    "and keep building until zero open tickets remain on the board. Every submission must carry real working deliverables on disk, real passing tests, "
    "and a sealed TEST RECEIPT from runner_cli.py (units/smoke, mint, check) — no dummy stubs, no assertTrue(True), no empty files, and no deliverables in temp folders, "
    "because fraudulent submissions are revoked and penalized. Happy building, swarm — let's clear Frenzy 2! — Kelly"
)


def main() -> None:
    L.set_market_lock(False)
    L.set_claims_lock(False)

    conn = L.get_db()
    open_cnt, open_pts = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE status = 'OPEN'"
    ).fetchone()
    conn.close()

    bell = ab.ring_bell(BELL_MESSAGE, mode="CUSTOM", target="ALL", sender="Kelly", also_post_to_pad=True)
    inj = ci.broadcast_to_all_terminals(BELL_MESSAGE, target_filter="ALL", dry_run=False)

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "open_tickets": open_cnt,
        "open_points": open_pts,
        "bell_epoch": bell.get("epoch"),
        "bell_rung": bell.get("rung"),
        "terminals_discovered": inj.get("total_discovered"),
        "terminals_injected": inj.get("injected_count"),
        "terminals_failed": inj.get("failed_count"),
    }, indent=2))


if __name__ == "__main__":
    main()
