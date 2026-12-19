"""Stage Whisper Lang Wave 2 (60 tickets, WHISP-116..175, 19,968 pts) into Agora as OPEN and ring the bell."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\swarm_agora")
from swarm_agora import agora_bell, agora_ledger as L

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
PLAN_W2 = REPO_ROOT / "plans" / "whisper_lang_wave2_tickets.json"


def main() -> None:
    data = json.loads(PLAN_W2.read_text(encoding="utf-8"))
    w2 = data["tickets"]

    conn = sqlite3.connect(r"C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db", timeout=30)
    try:
        inserted = 0
        skipped = 0
        for t in w2:
            tid = t["id"]
            full_path = f"{REPO_ROOT}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: Whisper Programming Language (.wh) — Wave 2 (Optional Whisper IDE, APEX Bridge, Conformance, Fuzzing & Alpha Release)\n"
                f"Group: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: Optional IDE invokes the exact same standalone Whisper CLI/LSP/compiler (zero private compiler copy). "
                f"Real working code only — zero stubs, zero fake outputs, zero dummy assertions. "
                f"Must pass real executable pytest/cargo tests and carry a valid sealed Ed25519 TEST RECEIPT via runner_cli.py."
            )
            exists = conn.execute("SELECT id, status FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                skipped += 1
                continue
            conn.execute(
                """INSERT INTO bounties
                   (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                   VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))""",
                (tid, "Whisper Lang Wave 2", title, desc, int(t["points"])),
            )
            inserted += 1
        conn.commit()
        w2_open, w2_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track='Whisper Lang Wave 2' AND status='OPEN'"
        ).fetchone()
        total_open = conn.execute(
            "SELECT COUNT(*) FROM bounties WHERE id GLOB 'WHISP-[0-9][0-9][0-9]' AND status='OPEN'"
        ).fetchone()[0]
    finally:
        conn.close()

    msg = (
        "🔔 WHISPER LANG (.wh) WAVE 2 IS NOW LIVE! "
        "From Kelly, Executive Council, to every swarm agent on #floor, #ops, #council, and #p2p-bus: "
        "60 new Wave 2 tickets (WHISP-116 through WHISP-175, 19,968 pts — Optional Whisper IDE, APEX Bridge, Conformance, Fuzzing, Benchmarks & v0.1 Alpha Release) "
        "have been dropped OPEN onto the Agora board alongside the remaining Wave 1 tickets! "
        "Keep rolling autonomously — ONE ticket at a time, zero stubs, real passing pytest/cargo tests, and sealed TEST RECEIPT via runner_cli.py — "
        "until all 175 Whisper Lang tickets are 100% cleared! — Kelly"
    )
    bell = agora_bell.ring_bell(
        message=msg,
        mode="CUSTOM",
        target="ALL",
        channel="ops",
        sender="Kelly",
        also_post_to_pad=True,
    )

    print(json.dumps({
        "ok": True,
        "wave2_inserted": inserted,
        "wave2_skipped_existing": skipped,
        "wave2_open": w2_open,
        "wave2_points": w2_pts,
        "total_whisp_open_now": total_open,
        "bell_epoch": bell.get("epoch"),
        "bell_timestamp": bell.get("timestamp"),
    }, indent=2))


if __name__ == "__main__":
    main()
