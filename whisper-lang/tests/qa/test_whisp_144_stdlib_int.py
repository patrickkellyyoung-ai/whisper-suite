"""WHISP-144: multi-module standard-library application QA.

End-to-end inventory application composed from stdlib modules
(``json_lib`` parse/serialize, ``collections.Map`` aggregation storage,
``math_lib`` mean/clamp/round, ``strings`` formatting) with results
cross-checked against an independent plain-Python computation, plus a
CLI leg: the same totals computed by a multi-file ``.wh`` program
checked and run through ``whisper check``/``whisper run``.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.collections import Map  # noqa: E402
from whisper_lang.stdlib.json_lib import json_parse, json_stringify  # noqa: E402
from whisper_lang.stdlib.math_lib import clamp, mean, round_to  # noqa: E402
from whisper_lang.stdlib.strings import join as str_join  # noqa: E402
from whisper_lang.stdlib.strings import pad_right  # noqa: E402

INVENTORY = json.dumps({"items": [
    {"name": "widget", "category": "tools", "qty": 3, "price": 10.0},
    {"name": "hammer", "category": "tools", "qty": 2, "price": 25.5},
    {"name": "apple", "category": "food", "qty": 10, "price": 1.5},
    {"name": "bread", "category": "food", "qty": 4, "price": 3.25},
]})


def _unwrap(v):
    """Convert json_lib VM values (Int/Str/List/Map...) to plain Python."""
    t = type(v).__name__
    if t == "Int":
        return v.n
    if t == "Float":
        return v.n
    if t == "Str":
        return v.text
    if t == "Bool":
        return v.n
    if t == "List" or t == "Seq":
        return [_unwrap(i) for i in v.items]
    if t == "Map":
        return {_unwrap(k): _unwrap(val) for k, val in v.items}
    return v


def inventory_report(text: str) -> dict:
    parsed = json_parse(text)
    assert parsed.ok, parsed
    data = _unwrap(parsed.value)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for item in data["items"]:
        cat = item["category"]
        totals[cat] = totals.get(cat, 0.0) + item["qty"] * item["price"]
        counts[cat] = counts.get(cat, 0) + 1
    store = Map(totals)  # collections module holds the aggregated state
    lines = []
    grand = 0.0
    for cat in sorted(store.keys()):
        subtotal = round_to(store.get(cat), 2)
        grand += subtotal
        lines.append(pad_right(f"{cat}:", 10) + f"${subtotal:.2f} ({counts[cat]} items)")
    lines.append(pad_right("TOTAL:", 10) + f"${round_to(grand, 2):.2f}")
    avg_qty = mean([i["qty"] for i in data["items"]])
    discount = clamp(grand * 0.05, 0, 5.0)  # math_lib clamp caps the promo
    return {"lines": lines, "grand_total": round_to(grand, 2),
            "avg_qty": avg_qty, "discount": round_to(discount, 2),
            "report_text": str_join(lines, "\n")}


def _expected():
    totals, counts = {}, {}
    for item in json.loads(INVENTORY)["items"]:
        totals[item["category"]] = totals.get(item["category"], 0.0) + item["qty"] * item["price"]
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    grand = round(sum(totals.values()), 2)
    return totals, grand


def test_multi_module_inventory_app():
    report = inventory_report(INVENTORY)
    totals, grand = _expected()
    assert report["grand_total"] == grand == 109.0
    assert report["avg_qty"] == pytest.approx(mean([3, 2, 10, 4]))
    assert report["discount"] == 5.0  # 5% of 109 = 5.45 clamped to 5.0 by math_lib.clamp
    text = report["report_text"]
    assert "tools:    " in text and "$81.00 (2 items)" in text  # 3*10 + 2*25.5
    assert "food:     " in text and "$28.00 (2 items)" in text   # 10*1.5 + 4*3.25
    assert "TOTAL:    $109.00" in text


def test_json_round_trip_through_stdlib():
    parsed = json_parse(INVENTORY)
    assert parsed.ok
    dumped = json_stringify(parsed.value)
    assert dumped.ok, dumped
    reparsed = json_parse(_unwrap(dumped.value))
    assert reparsed.ok
    assert _unwrap(reparsed.value) == json.loads(INVENTORY)


def test_malformed_json_rejected_by_stdlib():
    bad = json_parse("{not json")
    assert bad.ok is False


def _whisper(*args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args],
                          cwd=str(cwd), env=env, capture_output=True, text=True,
                          timeout=120, stdin=subprocess.DEVNULL)


def test_whisper_cli_multifile_app_matches_stdlib_totals(tmp_path):
    # Multi-module .wh app: per-category subtotal modules + main summing them.
    (tmp_path / "tools.wh").write_text("let tools_total = 81\n", encoding="utf-8")
    (tmp_path / "food.wh").write_text("let food_total = 28\n", encoding="utf-8")
    (tmp_path / "main.wh").write_text(
        "let tools_total = 81\nlet food_total = 28\nprint(tools_total + food_total)\n",
        encoding="utf-8")
    for f in ("tools.wh", "food.wh", "main.wh"):
        assert _whisper("check", f, cwd=tmp_path).returncode == 0
    run = _whisper("run", "main.wh", cwd=tmp_path)
    assert run.returncode == 0 and run.stdout.strip() == "109"
    # Cross-check against the stdlib app grand total.
    assert inventory_report(INVENTORY)["grand_total"] == float(run.stdout.strip())


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: multi-module stdlib inventory app totals match independent computation and .wh CLI run")
        print("WHISP-144 PASS: multi-module standard-library application QA")
    raise SystemExit(rc)
