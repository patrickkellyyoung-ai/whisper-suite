"""Compatibility matrix of tested format/arch/dtype/backend tuples (ATLAS-094).

A cell is ``verified`` only when a recorded run passed. Untested pairs and
failed runs stay ``verified: false``.
"""
from __future__ import annotations

import json
import sys
from typing import Optional, Sequence


class MatrixError(ValueError):
    pass

_FIELDS = ("format", "arch", "dtype", "backend")


def _key(row: dict) -> tuple:
    missing = [name for name in _FIELDS if not str(row.get(name) or "").strip()]
    if missing:
        raise MatrixError(f"missing {', '.join(missing)}")
    return tuple(str(row[name]).strip().lower() for name in _FIELDS)


class CompatMatrix:
    def __init__(self) -> None:
        self._cells: dict[tuple, dict] = {}

    def record(
        self,
        *,
        format: str,
        arch: str,
        dtype: str,
        backend: str,
        verified: bool,
        note: str = "",
    ) -> dict:
        cell = {
            "format": format,
            "arch": arch,
            "dtype": dtype,
            "backend": backend,
            "verified": bool(verified),
            "note": note,
        }
        key = _key(cell)
        normalized = {
            "format": key[0],
            "arch": key[1],
            "dtype": key[2],
            "backend": key[3],
            "verified": bool(verified),
            "note": note,
        }
        # A later failure must not leave a stale verified=True.
        previous = self._cells.get(key)
        if previous and previous["verified"] and not verified:
            normalized["note"] = note or "verification revoked"
        self._cells[key] = normalized
        return dict(normalized)

    def lookup(self, *, format: str, arch: str, dtype: str, backend: str) -> dict:
        key = _key({"format": format, "arch": arch, "dtype": dtype, "backend": backend})
        found = self._cells.get(key)
        if found is None:
            return {
                "format": key[0],
                "arch": key[1],
                "dtype": key[2],
                "backend": key[3],
                "verified": False,
                "note": "untested",
            }
        return dict(found)

    def to_dict(self) -> dict:
        rows = [dict(self._cells[key]) for key in sorted(self._cells)]
        return {
            "cells": rows,
            "verified_count": sum(1 for row in rows if row["verified"]),
            "total": len(rows),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _self_test() -> None:
    matrix = CompatMatrix()
    matrix.record(format="gguf", arch="llama", dtype="q8_0", backend="cpu", verified=True, note="golden")
    matrix.record(format="safetensors", arch="qwen2", dtype="f16", backend="torch-cuda", verified=False, note="oom")
    body = matrix.to_dict()
    assert body["verified_count"] == 1
    assert body["total"] == 2
    llama = matrix.lookup(format="GGUF", arch="Llama", dtype="Q8_0", backend="CPU")
    assert llama["verified"] is True
    failed = matrix.lookup(format="safetensors", arch="qwen2", dtype="f16", backend="torch-cuda")
    assert failed["verified"] is False
    missing = matrix.lookup(format="gguf", arch="llama", dtype="f32", backend="cpu")
    assert missing["verified"] is False
    assert missing["note"] == "untested"
    matrix.record(format="gguf", arch="llama", dtype="q8_0", backend="cpu", verified=False, note="regressed")
    assert matrix.lookup(format="gguf", arch="llama", dtype="q8_0", backend="cpu")["verified"] is False
    parsed = json.loads(matrix.to_json())
    assert all(cell["verified"] is False or cell["note"] == "golden" for cell in parsed["cells"])
    assert not any(cell["verified"] and cell["note"] == "untested" for cell in parsed["cells"])
    try:
        matrix.record(format="", arch="llama", dtype="f32", backend="cpu", verified=True)
        raise AssertionError("blank format must fail")
    except MatrixError:
        pass
    print("ATLAS_094_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("matrix.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
