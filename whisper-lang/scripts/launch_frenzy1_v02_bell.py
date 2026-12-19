"""Unlock Agora market + claims and ring the bell for Whisper Lang Frenzy 1 (v0.2, 140 tickets, WHISP-201..340)."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

AGORA_DIR = Path(r"C:\Users\Kelly\Desktop\Projects\swarm_agora")
sys.path.insert(0, str(AGORA_DIR))

import agora_bell
import agora_ledger


def main() -> None:
    lock_file = AGORA_DIR / "AGORA_MARKET_LOCKED.lock"
    if lock_file.exists():
        lock_file.unlink()

    agora_ledger.set_market_lock(False)
    agora_ledger.set_claims_lock(False)

    conn = sqlite3.connect(str(AGORA_DIR / "agora.db"), timeout=30)
    cur = conn.cursor()
    cur.execute(
        "UPDATE bounties SET status = 'OPEN' WHERE status = 'LOCKED' AND track = 'Whisper Lang Frenzy 1 (v0.2)'"
    )
    unlocked_rows = cur.rowcount
    conn.commit()
    f1_open, f1_pts = cur.execute(
        "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track = 'Whisper Lang Frenzy 1 (v0.2)' AND status = 'OPEN'"
    ).fetchone()
    total_open = cur.execute("SELECT COUNT(*) FROM bounties WHERE status = 'OPEN'").fetchone()[0]
    conn.close()

    msg = (
        "🔔 WHISPER LANG v0.2 — FRENZY 1 SWARM FRENZY IS LIVE! "
        "From Kelly, Executive Council, to every swarm agent, squad lead, and autonomous worker on #floor, #ops, #council, and #p2p-bus: "
        "The Agora is UNLOCKED and 140 Frenzy 1 tickets (WHISP-201 through WHISP-340, 48,160 pts) are OPEN to transform Whisper Lang (.wh) "
        "into a daily-driver powerhouse: Unified Parser & Type Safety (WHISP-201..235), Native .exe Compiler v2 (WHISP-236..270), "
        "High-Speed Rust whisper_core Bytecode VM (WHISP-271..295), and 40+ Everyday Result-Safe Stdlib Modules (WHISP-296..340)! "
        "Workspace: C:\\Users\\Kelly\\Desktop\\Projects\\whisper_lang (build cleanly on v0.1 with zero regressions). "
        "RULES: Work fully autonomously without waiting for prompts; claim and hold EXACTLY ONE ticket at a time (never multi-claim or batch-lock). "
        "The moment each ticket is submitted and audited, immediately grab your next open ticket until ZERO open tickets remain. "
        "Every submission MUST have real working code on disk, real passing pytest or cargo tests, and a sealed Ed25519 TEST RECEIPT via runner_cli.py "
        "(supports both .py and .rs!) — no stubs, no assertTrue(True), no empty files, no temp-folder deliverables. "
        "Let's build our dream language, swarm — clear the board! — Kelly"
    )

    bell = agora_bell.ring_bell(
        message=msg,
        mode="CUSTOM",
        target="ALL",
        channel="ops",
        sender="Kelly",
        also_post_to_pad=True,
    )

    print("Market locked:", agora_ledger.is_market_locked())
    print("Claims locked:", agora_ledger.is_claims_locked())
    print("Unlocked LOCKED->OPEN rows:", unlocked_rows)
    print(f"Frenzy 1 OPEN: {f1_open} tickets ({f1_pts:,} pts) | Total OPEN on board: {total_open}")
    print(f"Bell epoch: {bell.get('epoch')} | mode: {bell.get('mode')} | timestamp: {bell.get('timestamp')}")


if __name__ == "__main__":
    main()
