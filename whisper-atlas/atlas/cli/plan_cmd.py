"""Placement planner CLI preview (`atlas plan <model>`) for Whisper ATLAS.

Displays a visual layer-by-layer device map and VRAM bar before loading,
supporting both Rich table output and machine-readable JSON output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.memory.topology import MultiGPUTopology, probe_topology


def build_layer_plan(
    model_name: str,
    num_layers: int = 32,
    layer_vram_mb: float = 160.0,
    topology: Optional[MultiGPUTopology] = None,
) -> Dict[str, Any]:
    """Compute a greedy layer-by-layer placement plan across GPUs and CPU."""
    topo = topology or probe_topology()
    devices = [
        {
            "device": f"cuda:{d.index}",
            "name": d.name,
            "usable_mb": d.usable_vram_bytes / (1024 * 1024),
            "used_mb": 0.0,
            "layers": [],
        }
        for d in topo.devices
    ]
    cpu_bucket: Dict[str, Any] = {
        "device": "cpu",
        "name": "System RAM",
        "usable_mb": float("inf"),
        "used_mb": 0.0,
        "layers": [],
    }

    layer_map: List[Dict[str, Any]] = []
    for layer_idx in range(num_layers):
        placed = False
        for dev in devices:
            if dev["used_mb"] + layer_vram_mb <= dev["usable_mb"]:
                dev["used_mb"] += layer_vram_mb
                dev["layers"].append(layer_idx)
                layer_map.append(
                    {
                        "layer": layer_idx,
                        "device": dev["device"],
                        "size_mb": round(layer_vram_mb, 2),
                    }
                )
                placed = True
                break
        if not placed:
            cpu_bucket["used_mb"] += layer_vram_mb
            cpu_bucket["layers"].append(layer_idx)
            layer_map.append(
                {
                    "layer": layer_idx,
                    "device": "cpu",
                    "size_mb": round(layer_vram_mb, 2),
                }
            )

    summary = []
    for dev in devices:
        usable = dev["usable_mb"]
        pct = (dev["used_mb"] / usable * 100.0) if usable > 0 else 0.0
        summary.append(
            {
                "device": dev["device"],
                "name": dev["name"],
                "layers_count": len(dev["layers"]),
                "used_mb": round(dev["used_mb"], 2),
                "usable_mb": round(usable, 2),
                "utilization_pct": round(pct, 1),
            }
        )
    if cpu_bucket["layers"]:
        summary.append(
            {
                "device": "cpu",
                "name": "System RAM",
                "layers_count": len(cpu_bucket["layers"]),
                "used_mb": round(cpu_bucket["used_mb"], 2),
                "usable_mb": None,
                "utilization_pct": None,
            }
        )

    return {
        "model": model_name,
        "num_layers": num_layers,
        "layer_vram_mb": layer_vram_mb,
        "device_summary": summary,
        "layer_map": layer_map,
    }


def _vram_bar(pct: Optional[float], width: int = 20) -> str:
    if pct is None:
        return "[CPU offload]"
    filled = max(0, min(width, int(round(width * pct / 100.0))))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {pct:5.1f}%"


def render_plan_table(plan: Dict[str, Any]) -> str:
    """Render the placement plan using Rich if available, else plain text."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console(record=True, width=100)
        table = Table(title=f"ATLAS Placement Plan: {plan['model']} ({plan['num_layers']} layers)")
        table.add_column("Device", style="cyan")
        table.add_column("Name", style="white")
        table.add_column("Layers", justify="right")
        table.add_column("Used / Usable (MiB)", justify="right")
        table.add_column("VRAM Bar", style="green")

        for row in plan["device_summary"]:
            usable = f"{row['usable_mb']:.0f}" if row["usable_mb"] is not None else "inf"
            table.add_row(
                row["device"],
                row["name"],
                str(row["layers_count"]),
                f"{row['used_mb']:.0f} / {usable}",
                _vram_bar(row["utilization_pct"]),
            )
        console.print(table)
        return console.export_text()
    except ImportError:
        lines = [f"ATLAS Placement Plan: {plan['model']} ({plan['num_layers']} layers)"]
        for row in plan["device_summary"]:
            usable = f"{row['usable_mb']:.0f}" if row["usable_mb"] is not None else "inf"
            lines.append(
                f"  {row['device']:8s} | layers={row['layers_count']:3d} | "
                f"{row['used_mb']:6.0f}/{usable:>6s} MiB | {_vram_bar(row['utilization_pct'])}"
            )
        return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Preview ATLAS multi-GPU layer placement.")
    parser.add_argument("model", nargs="?", default="llama-3-8b-q4", help="Model name")
    parser.add_argument("--layers", type=int, default=32, help="Number of transformer layers")
    parser.add_argument("--layer-mb", type=float, default=160.0, help="VRAM per layer in MiB")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")
    args = parser.parse_args(argv)

    plan = build_layer_plan(args.model, num_layers=args.layers, layer_vram_mb=args.layer_mb)
    if args.as_json:
        print(json.dumps(plan, indent=2))
        return 0

    # Self-test mode when invoked without explicit --json: verify both JSON & Rich table
    json_payload = json.dumps(plan)
    parsed = json.loads(json_payload)
    assert parsed["num_layers"] == args.layers
    assert len(parsed["layer_map"]) == args.layers
    table_text = render_plan_table(plan)
    assert plan["model"] in table_text
    print(table_text)
    print("ATLAS-221 PLAN CLI PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
