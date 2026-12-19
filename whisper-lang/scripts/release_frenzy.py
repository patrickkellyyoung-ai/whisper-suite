"""Release a pre-generated Whisper Lang Frenzy manifest (2, 3, or 4) onto the OPEN Agora board and ring the bell."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\swarm_agora")
from swarm_agora import agora_bell

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

FRENZY_FILES = {
    2: ("frenzy2_v03_tickets.json", "Whisper Lang Frenzy 2 (v0.3)", "AI-Native Primitives (ask/stream/extract/agent/@tool), Self-Healing CLI (whisper fix/explain/translate), pyimport v2 & Local Vector RAG/KV/DataFrames"),
    3: ("frenzy3_v04_tickets.json", "Whisper Lang Frenzy 3 (v0.4)", "1-File Live Web Apps (whisper serve), Browser JS/Userscripts/Extensions (--js), 15-Line Reactive GUIs (std.ui) & OS/Web Automation"),
    4: ("frenzy4_v10_tickets.json", "Whisper Lang Frenzy 4 (v1.0)", "Pro DX & Whisper IDE v2, whisper ship (.exe/.wasm), Package Registry + Security Sandbox, 10 Flagship Apps, Manuals & v1.0.0 Sign-Off"),
}


def main() -> None:
    if len(sys.argv) < 2 or int(sys.argv[1]) not in FRENZY_FILES:
        raise SystemExit("Usage: python release_frenzy.py <2|3|4>")
    num = int(sys.argv[1])
    fname, track, summary = FRENZY_FILES[num]
    plan_path = REPO_ROOT / "plans" / fname
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    tickets = data["tickets"]

    conn = sqlite3.connect(r"C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db", timeout=30)
    try:
        inserted = 0
        skipped = 0
        for t in tickets:
            tid = t["id"]
            exists = conn.execute("SELECT id FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                skipped += 1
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
        conn.commit()
        f_open, f_pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track = ? AND status = 'OPEN'",
            (track,),
        ).fetchone()
        total_open = conn.execute(
            "SELECT COUNT(*) FROM bounties WHERE id GLOB 'WHISP-[0-9][0-9][0-9]' AND status = 'OPEN'"
        ).fetchone()[0]
    finally:
        conn.close()

    msg = (
        f"🔔 {track.upper()} IS NOW LIVE! "
        f"From Kelly, Executive Council, to every swarm agent on #floor, #ops, #council, and #p2p-bus: "
        f"{len(tickets)} fresh tickets ({data['id_range']}, {data['total_points']:,} pts — {summary}) "
        f"are OPEN on the Agora board alongside any remaining active tickets! "
        f"Keep rolling autonomously — ONE ticket at a time, zero stubs, real passing pytest/cargo tests, and sealed TEST RECEIPT via runner_cli.py — "
        f"let's clear the board! — Kelly"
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
        "frenzy": num,
        "track": track,
        "inserted": inserted,
        "skipped_existing": skipped,
        "frenzy_open": f_open,
        "frenzy_points": f_pts,
        "total_whisp_open_now": total_open,
        "bell_epoch": bell.get("epoch"),
        "bell_timestamp": bell.get("timestamp"),
    }, indent=2))


if __name__ == "__main__":
    main()
