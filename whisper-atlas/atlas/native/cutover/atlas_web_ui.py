"""Live ATLAS runtime dashboard snapshot and executable asset check."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DASHBOARD = ROOT / "dashboard"
ASSETS = (DASHBOARD / "ui.html", DASHBOARD / "js" / "atlas_live_ui.js",
          DASHBOARD / "css" / "atlas_live_ui.css")
PASS_TOKEN = "ATLAS3_182_R2_OK"


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) and result >= 0 else default


def telemetry_snapshot(runtime: Any) -> dict[str, Any]:
    """Combine actual runtime rate, accelerator readings, and live KV tensors."""
    hardware = runtime.hardware_snapshot()
    models = []
    for loaded in list(getattr(runtime, "_loaded", {}).values()):
        model = loaded.model
        reader = getattr(model, "kv_cache_snapshot", None)
        if callable(reader):
            cache = dict(reader())
            cache["model"] = str(loaded.alias)
            models.append(cache)
        else:
            models.append({"model": str(loaded.alias), "status": "not_instrumented",
                           "active_requests": 0, "allocated_bytes": 0,
                           "sequence_tokens": 0, "context_limit": 0})
    if not models:
        cache_state = "no_model_loaded"
    elif any(row["status"] == "active" for row in models):
        cache_state = "active"
    elif all(row["status"] in ("idle", "inactive") for row in models):
        cache_state = "idle"
    else:
        cache_state = "not_instrumented"
    kv = {
        "status": cache_state,
        "active_requests": sum(int(row.get("active_requests", 0)) for row in models),
        "allocated_bytes": sum(int(row.get("allocated_bytes", 0)) for row in models),
        "sequence_tokens": max((int(row.get("sequence_tokens", 0)) for row in models), default=0),
        "models": models,
    }
    return {
        "sampled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_backend": str(hardware.get("selected_backend", "unknown")),
        "tok_s": _number(hardware.get("last_tokens_per_sec")),
        "active_requests": int(_number(hardware.get("active_requests"))),
        "total_requests": int(_number(hardware.get("total_requests"))),
        "generated_tokens": int(_number(hardware.get("total_tokens_generated"))),
        "uptime_s": _number(hardware.get("uptime_s")),
        "kv_cache": kv,
        "gpus": hardware.get("gpus", []) if isinstance(hardware.get("gpus", []), list) else [],
        "cpu_count": int(_number(hardware.get("cpu_count"), 1)),
    }


def main() -> int:
    missing = [str(path) for path in ASSETS if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise SystemExit("dashboard assets missing or empty: " + ", ".join(missing))
    print(json.dumps({"dashboard": "/ui", "telemetry": "/ui/telemetry",
                      "assets": [str(path.relative_to(DASHBOARD)) for path in ASSETS],
                      "live_metrics": ["tok_s", "kv_cache", "gpus", "active_requests"]}, indent=2))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
