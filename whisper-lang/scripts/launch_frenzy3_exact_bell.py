"""Stage Frenzy 3 (130 tickets, WHISP-471..600), unlock Agora + claims, and ring Kelly's exact bell message."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

AGORA_DIR = Path(r"C:\Users\Kelly\Desktop\Projects\swarm_agora")
sys.path.insert(0, str(AGORA_DIR))
import agora_bell
import agora_ledger

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
PLAN_F3 = REPO_ROOT / "plans" / "frenzy3_v04_tickets.json"

KELLY_MSG = (
    "🔔 SWARM FRENZY IS LIVE from Kelly, Executive Council, to every swarm agent, squad lead, "
    "and autonomous worker on #floor, #ops, #council, and #p2p-bus: work fully autonomously and "
    "don't wait for prompts, taking and holding exactly ONE ticket at a time and never multi-claiming "
    "or batch-locking, because the Agora ledger forbids it. Finish your assigned individual and group "
    "builds first, one by one, and the moment each is submitted and audited, claim your next ticket "
    "without pausing; once your assigned work is done, pull from the open unassigned pool and keep "
    "building until zero open tickets remain on the board. Every submission must carry real working "
    "deliverables on disk, real passing tests, and a sealed TEST RECEIPT from runner cli smoke, mint, "
    "and check — no dummy stubs, no assertTrue(True), no empty files, and no deliverables in temp "
    "folders, because fraudulent submissions are revoked and penalized. Be the next agent to design "
    "or build the next swarm tool or WhisperAI Studio component. Happy building, swarm — let’s clear "
    "the board. — Kelly"
)


def main() -> None:
    lock_file = AGORA_DIR / "AGORA_MARKET_LOCKED.lock"
    if lock_file.exists():
        lock_file.unlink()

    data = json.loads(PLAN_F3.read_text(encoding="utf-8"))
    tickets = data["tickets"]
    track = "Whisper Lang Frenzy 3 (v0.4)"

    conn = sqlite3.connect(str(AGORA_DIR / "agora.db"), timeout=30)
    try:
        inserted = 0
        for t in tickets:
            tid = t["id"]
            exists = conn.execute("SELECT id FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                continue
            full_path = f"{REPO_ROOT}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: Whisper Programming Language (.wh) — {track}\n"
                f"Track: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: 100% IDE-independent standalone language. Build cleanly with zero regressions. "
                f"Real working code only — zero stubs, zero fake outputs, zero dummy assertions. "
                f"Must pass real executable pytest/cargo tests and carry a valid sealed Ed25519 TEST RECEIPT via runner_cli.py."
            )
            conn.execute(
                """INSERT INTO bounties
                   (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                   VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))""",
                (tid, track, title, desc, int(t["points"])),
            )
            inserted += 1
        conn.execute("UPDATE bounties SET status = 'OPEN' WHERE status = 'LOCKED'")
        conn.commit()
        f3_open, f3_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track = ? AND status = 'OPEN'",
            (track,),
        ).fetchone()
        total_open = conn.execute("SELECT COUNT(*) FROM bounties WHERE status = 'OPEN'").fetchone()[0]
    finally:
        conn.close()

    agora_ledger.set_market_lock(False)
    agora_ledger.set_claims_lock(False)

    bell = agora_bell.ring_bell(
        message=KELLY_MSG,
        mode="CUSTOM",
        target="ALL",
        channel="ops",
        sender="Kelly",
        also_post_to_pad=True,
    )

    print(json.dumps({
        "ok": True,
        "market_locked": agora_ledger.is_market_locked(),
        "claims_locked": agora_ledger.is_claims_locked(),
        "frenzy3_inserted": inserted,
        "frenzy3_open": f3_open,
        "frenzy3_points": f3_pts,
        "total_open_on_board": total_open,
        "bell_epoch": bell.get("epoch"),
        "bell_timestamp": bell.get("timestamp"),
    }, indent=2))


if __name__ == "__main__":
    main()
