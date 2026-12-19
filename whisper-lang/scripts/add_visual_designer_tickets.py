"""Append 6 Visual Studio-style Drag-and-Drop UI Designer tickets (WHISP-721..726) to Frenzy 4."""
from __future__ import annotations

import json
from pathlib import Path

PLAN = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\plans\frenzy4_v10_tickets.json")

EXTRA = [
    ("WHISP-721", "M", 360, "Visual Studio-style Drag-and-Drop UI Canvas & Layout Grid", "ide/js/visual_designer.js",
     "Interactive drag-and-drop visual form canvas supporting snap-to-grid, reorder, nesting, selection handles & undo/redo."),
    ("WHISP-722", "M", 350, "Visual Designer Component Toolbox (Button, Input, Table, Chart, AI Chat)", "ide/js/toolbox.js",
     "Searchable Toolbox palette for dragging std.ui widgets onto the visual canvas with category filters."),
    ("WHISP-723", "M", 350, "Live Properties Inspector (text, colors, spacing, size, bindings)", "ide/js/properties_panel.js",
     "Right-hand Visual Studio-style Properties grid updating selected canvas components live."),
    ("WHISP-724", "L", 370, "Bi-Directional Visual Canvas <-> Clean Whisper (.wh) std.ui Code Generator", "ide/js/designer_codegen.js",
     "Live-generate clean, formatted, runnable .wh std.ui code from the visual canvas and sync edits back."),
    ("WHISP-725", "M", 350, "Visual Event Wiring (on_click / on_submit -> auto-generated .wh handlers)", "ide/js/event_wiring.js",
     "Double-click any widget on canvas to generate and jump straight to its Whisper event handler function."),
    ("WHISP-726", "M", 355, "Visual Form Designer E2E QA (Canvas -> Generated .wh -> Live Run)", "tests/v10/test_whisp_726_visual_designer.py",
     "Verify dragging components produces valid .wh std.ui code that executes cleanly via whisper run."),
]


def main() -> None:
    d = json.loads(PLAN.read_text(encoding="utf-8"))
    existing = {t["id"] for t in d["tickets"]}
    added = 0
    for tid, tier, pts, title, rel_file, deliv in EXTRA:
        if tid in existing:
            continue
        d["tickets"].append({
            "id": tid,
            "epic": "F4-E: Visual Studio-Style Drag-and-Drop UI Designer",
            "tier": tier,
            "points": pts,
            "title": title,
            "file": rel_file,
            "deliverable": deliv,
            "acceptance": f"Executable pytest test passes for {tid} with sealed TEST RECEIPT.",
        })
        added += 1
    d["ticket_count"] = len(d["tickets"])
    d["total_points"] = sum(t["points"] for t in d["tickets"])
    d["id_range"] = f"{d['tickets'][0]['id']}..{d['tickets'][-1]['id']}"
    PLAN.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"Added: {added} | Frenzy 4 total: {d['ticket_count']} tickets | {d['total_points']:,} pts | {d['id_range']}")


if __name__ == "__main__":
    main()
