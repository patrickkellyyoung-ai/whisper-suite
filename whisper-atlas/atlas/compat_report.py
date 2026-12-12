"""Honest compatibility-ladder report formatter (ATLAS-017).

Renders the 6-stage ladder DISCOVERED -> PARSED -> ARCHITECTURE_RECOGNIZED ->
TENSORS_SUPPORTED -> BACKEND_SUPPORTED -> INFERENCE_VERIFIED to JSON and to a
fixed-width CLI table.

Honesty rule: ``supported`` is True ONLY when every stage up to and including
INFERENCE_VERIFIED has been reached. A model that is merely recognized (or even
backend-supported but never verified by a real inference) is never reported as
supported, regardless of what the input report claims.
"""
from __future__ import annotations

import json
from typing import Any

from atlas.interfaces import CompatibilityLevel, CompatibilityReport

LADDER: tuple[CompatibilityLevel, ...] = (
    CompatibilityLevel.DISCOVERED,
    CompatibilityLevel.PARSED,
    CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
    CompatibilityLevel.TENSORS_SUPPORTED,
    CompatibilityLevel.BACKEND_SUPPORTED,
    CompatibilityLevel.INFERENCE_VERIFIED,
)

PASS = "PASS"
FAIL = "FAIL"
NOT_REACHED = "NOT_REACHED"


def _coerce_level(level: Any) -> CompatibilityLevel:
    if isinstance(level, CompatibilityLevel):
        return level
    try:
        return CompatibilityLevel(str(level))
    except ValueError as exc:
        raise ValueError(f"unknown compatibility level: {level!r}") from exc


def is_honestly_supported(report: CompatibilityReport) -> bool:
    """True only if the ladder was climbed all the way to INFERENCE_VERIFIED."""
    return _coerce_level(report.level) is CompatibilityLevel.INFERENCE_VERIFIED


def build_ladder(report: CompatibilityReport) -> list[dict[str, Any]]:
    """Return one row per stage: stage, status (PASS/FAIL/NOT_REACHED), reason.

    Stages at or below ``report.level`` PASS. The first stage above it is the
    blocking stage and FAILs carrying the report's reasons. Later stages are
    NOT_REACHED.
    """
    reached = LADDER.index(_coerce_level(report.level))
    rows: list[dict[str, Any]] = []
    for idx, stage in enumerate(LADDER):
        if idx <= reached:
            rows.append({"stage": stage.value, "status": PASS, "reason": ""})
        elif idx == reached + 1:
            reason = "; ".join(report.reasons) if report.reasons else "stage not satisfied"
            rows.append({"stage": stage.value, "status": FAIL, "reason": reason})
        else:
            rows.append({"stage": stage.value, "status": NOT_REACHED, "reason": ""})
    return rows


def report_to_dict(report: CompatibilityReport) -> dict[str, Any]:
    level = _coerce_level(report.level)
    supported = is_honestly_supported(report)
    return {
        "format_name": report.format_name,
        "architecture": report.architecture,
        "level": level.value,
        "supported": supported,
        "claimed_supported": bool(report.supported),
        "reasons": list(report.reasons),
        "ladder": build_ladder(report),
    }


def render_json(report: CompatibilityReport, indent: int | None = 2) -> str:
    return json.dumps(report_to_dict(report), indent=indent, sort_keys=True)


def render_table(report: CompatibilityReport) -> str:
    data = report_to_dict(report)
    stage_w = max(len(r["stage"]) for r in data["ladder"])
    status_w = len(NOT_REACHED)
    lines = [
        f"format: {data['format_name']}  arch: {data['architecture'] or '-'}  "
        f"level: {data['level']}  supported: {data['supported']}",
        f"{'#':<2} {'STAGE':<{stage_w}} {'STATUS':<{status_w}} REASON",
        f"{'-' * 2} {'-' * stage_w} {'-' * status_w} {'-' * 6}",
    ]
    for i, row in enumerate(data["ladder"], 1):
        lines.append(f"{i:<2} {row['stage']:<{stage_w}} {row['status']:<{status_w}} {row['reason']}".rstrip())
    return "\n".join(lines)


def main() -> int:
    demo = CompatibilityReport(
        format_name="gguf",
        architecture="llama",
        level=CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
        supported=True,
        reasons=["tensor dtype Q2_K not supported"],
    )
    print(render_table(demo))
    print(render_json(demo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
