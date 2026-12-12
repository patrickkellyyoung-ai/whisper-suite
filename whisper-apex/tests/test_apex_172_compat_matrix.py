"""APEX-172: the compatibility matrix is filled from live adapter probes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_apex_compat_matrix import DEFAULT_OUT, build  # noqa: E402

TOKEN = "APEX_172_OK"


def test_matrix_records_four_verified_providers(tmp_path: Path) -> None:
    out = tmp_path / "APEX_COMPAT_MATRIX.md"
    rows = build(out)
    names = [row["provider"] for row in rows]
    assert names == ["llamacpp", "ollama", "atlas", "openai"]
    assert all(row["list_models"] and row["generate"] and row["stream"] for row in rows)
    text = out.read_text(encoding="utf-8")
    assert "llamacpp" in text and "openai" in text
    assert out.with_suffix(".json").is_file()


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL matrix")
        return int(rc) or 1
    # Also write the repo report the ticket file is meant to produce.
    build(DEFAULT_OUT)
    print("PASS matrix=4")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
