"""Unlock ATLAS-001..009 (lock ATLAS-010..182), unlock Agora, ring bell, and dispatch Wilma/William/Wyatt."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\swarm_agora")

from swarm_agora import agora_ledger as L
import agora_bell as ab
import console_injector as ci


WAVE1_IDS = [f"ATLAS-{i:03d}" for i in range(1, 10)]


def main() -> None:
    conn = L.get_db()
    try:
        # 1. Lock ATLAS-010..182 as LOCKED; ensure ATLAS-001..009 are OPEN & unassigned
        conn.execute(
            """
            UPDATE bounties
            SET status = 'LOCKED', claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL
            WHERE id LIKE 'ATLAS-%' AND id NOT IN ({})
            """.format(",".join("?" for _ in WAVE1_IDS)),
            WAVE1_IDS,
        )
        conn.execute(
            """
            UPDATE bounties
            SET status = 'OPEN', assigned_lead = NULL, eligible_members = NULL,
                claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL
            WHERE id IN ({})
            """.format(",".join("?" for _ in WAVE1_IDS)),
            WAVE1_IDS,
        )
        conn.commit()

        wave1_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, title, points, status FROM bounties WHERE id IN ({}) ORDER BY id".format(
                    ",".join("?" for _ in WAVE1_IDS)
                ),
                WAVE1_IDS,
            ).fetchall()
        ]
        locked_count = conn.execute(
            "SELECT COUNT(*) FROM bounties WHERE id LIKE 'ATLAS-%' AND status = 'LOCKED'"
        ).fetchone()[0]
    finally:
        conn.close()

    # 2. Unlock the Agora market & claims
    L.set_market_lock(False)
    L.set_claims_lock(False)

    # 3. Ring the Agora Bell
    bell_msg = (
        "WHISPER ATLAS WAVE 1 LIVE (from Kelly): Agora is UNLOCKED! "
        "The first 9 foundation tickets (ATLAS-001 through ATLAS-009) in C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas are now OPEN. "
        "Wilma, William, and Wyatt: complete 3 tickets each (hold strictly ONE ticket at a time; real code, real passing tests, zero stubs, sealed TEST RECEIPT). "
        "Suggested non-overlapping order: Wilma -> ATLAS-001, ATLAS-002, ATLAS-003; William -> ATLAS-004, ATLAS-005, ATLAS-006; Wyatt -> ATLAS-007, ATLAS-008, ATLAS-009."
    )
    bell_res = ab.ring_bell(
        bell_msg,
        mode="CUSTOM",
        target="WHISPERCLI",
        sender="Kelly",
        also_post_to_pad=True,
    )

    # 4. Inject direct prompts to Wilma, William, and Wyatt
    assignments = {
        "wilma": "ATLAS-001, ATLAS-002, ATLAS-003",
        "william": "ATLAS-004, ATLAS-005, ATLAS-006",
        "wyatt": "ATLAS-007, ATLAS-008, ATLAS-009",
    }
    inject_results = {}
    for agent, tids in assignments.items():
        prompt = (
            f"BELL FROM KELLY: Agora is UNLOCKED and ATLAS-001..ATLAS-009 are OPEN in C:\\Users\\Kelly\\Desktop\\Projects\\whisper_atlas! "
            f"{agent.capitalize()}, complete 3 tickets ({tids}), holding strictly ONE ticket at a time. "
            f"Use your built-in agora_get_ticket, agora_claim_ticket, and agora_submit_ticket tools directly (no manual SQL needed). "
            f"Build real working code and real passing tests (no stubs/fakes), run pytest/cargo test, and submit each before claiming the next."
        )
        inject_results[agent] = ci.broadcast_to_all_terminals(prompt, target_filter=agent, dry_run=False)

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "wave1_open": wave1_rows,
        "remaining_atlas_locked": locked_count,
        "bell": bell_res,
        "injected": {k: {"injected": v.get("injected_count"), "failed": v.get("failed_count")} for k, v in inject_results.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
