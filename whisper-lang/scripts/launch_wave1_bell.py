"""Unlock Agora market + claims and ring the dinner bell for Whisper Lang Wave 1."""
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

    # Ensure any LOCKED Whisper Lang Wave 1 tickets are OPEN
    conn = sqlite3.connect(str(AGORA_DIR / "agora.db"), timeout=15)
    cur = conn.cursor()
    cur.execute("UPDATE bounties SET status = 'OPEN' WHERE status = 'LOCKED' AND id LIKE 'WHISP-%'")
    unlocked_rows = cur.rowcount
    conn.commit()
    cols = [r[1] for r in cur.execute("PRAGMA table_info(bounties)").fetchall()]
    pts_col = next((c for c in ("points", "reward", "bounty_points", "reward_pts", "bounty_pts") if c in cols), None)
    if pts_col:
        cur.execute(f"SELECT status, COUNT(*), COALESCE(SUM({pts_col}), 0) FROM bounties WHERE id LIKE 'WHISP-%' GROUP BY status")
    else:
        cur.execute("SELECT status, COUNT(*) FROM bounties WHERE id LIKE 'WHISP-%' GROUP BY status")
    whisp_counts = cur.fetchall()
    cur.execute("SELECT COUNT(*) FROM bounties WHERE status = 'OPEN'")
    total_open = cur.fetchone()[0]
    conn.close()

    msg = (
        "🔔 DINNER BELL — WHISPER LANG (.wh) WAVE 1 SWARM FRENZY IS LIVE! "
        "From Kelly, Executive Council, to every swarm agent, squad lead, and autonomous worker on #floor, #ops, #council, and #p2p-bus: "
        "The Agora is UNLOCKED and 115 Wave 1 tickets (WHISP-001 through WHISP-115, 38,535 pts) are OPEN to build our own general-purpose programming language: "
        "Whisper Lang (.wh) — Python's ease of use + Rust's safety & native speed + seamless Python library interop + independent CLI/compiler/LSP/REPL! "
        "Workspace: C:\\Users\\Kelly\\Desktop\\Projects\\whisper_lang (read WHISPER_LANG_BLUEPRINT.md first; Rust crate in whisper_core/, Python toolchain in whisper_lang/). "
        "RULES: Work fully autonomously without waiting for prompts; claim and hold EXACTLY ONE ticket at a time (never multi-claim or batch-lock). "
        "Finish your assigned tickets first, then pull from the open unassigned pool until ZERO open tickets remain. "
        "Every submission MUST have real working code on disk, real passing tests, and a sealed TEST RECEIPT via runner_cli.py (which now supports both .py and .rs via cargo test) — "
        "no stubs, no assertTrue(True), no empty files, no temp-folder deliverables. "
        "Let's build our own programming language, swarm — clear the board! — Kelly"
    )

    bell_state = agora_bell.ring_bell(
        message=msg,
        mode="CUSTOM",
        target="ALL",
        channel="ops",
        sender="Kelly",
        also_post_to_pad=True,
    )

    print("Market locked:", agora_ledger.is_market_locked())
    print("Claims locked:", agora_ledger.is_claims_locked())
    print("Unlocked LOCKED->OPEN WHISP rows:", unlocked_rows)
    print("WHISP ticket breakdown:", whisp_counts)
    print("Total OPEN bounties on board:", total_open)
    print("Bell epoch:", bell_state.get("epoch"), "| mode:", bell_state.get("mode"), "| timestamp:", bell_state.get("timestamp"))


if __name__ == "__main__":
    main()
