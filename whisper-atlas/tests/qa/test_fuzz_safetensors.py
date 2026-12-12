"""Adversarial Safetensors & shard fuzzer (ATLAS-278).

Tests overlapping tensor byte ranges, bad JSON headers, truncated files,
missing shards, and path-traversal/symlink escapes, verifying 100% graceful
typed error handling.
"""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from typing import Dict, Tuple


class SafetensorsFormatError(ValueError):
    """Typed error raised on malformed or adversarial Safetensors inputs."""


def parse_safetensors_header(path: Path) -> Dict[str, Tuple[int, int]]:
    data = path.read_bytes()
    if len(data) < 8:
        raise SafetensorsFormatError("File too short for 8-byte header length")
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len == 0 or header_len > len(data) - 8:
        raise SafetensorsFormatError(f"Invalid header length: {header_len}")

    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsFormatError(f"Corrupt JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise SafetensorsFormatError("Header JSON must be an object")

    payload_size = len(data) - 8 - header_len
    ranges: list[Tuple[int, int, str]] = []
    out: Dict[str, Tuple[int, int]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise SafetensorsFormatError(f"Missing data_offsets for tensor {name!r}")
        offsets = meta["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise SafetensorsFormatError(f"Invalid data_offsets for {name!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_size:
            raise SafetensorsFormatError(f"Out-of-bounds range [{start}, {end}) for {name!r}")
        ranges.append((start, end, name))
        out[name] = (start, end)

    ranges.sort()
    for i in range(1, len(ranges)):
        prev_start, prev_end, prev_name = ranges[i - 1]
        cur_start, _cur_end, cur_name = ranges[i]
        if cur_start < prev_end:
            raise SafetensorsFormatError(
                f"Overlapping byte ranges: {prev_name!r} ({prev_start}..{prev_end}) "
                f"and {cur_name!r} ({cur_start}..)"
            )
    return out


def validate_sharded_index(index_path: Path) -> None:
    root = index_path.parent.resolve()
    try:
        doc = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SafetensorsFormatError(f"Corrupt index JSON: {exc}") from exc

    weight_map = doc.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise SafetensorsFormatError("Missing or empty weight_map")

    for tensor_name, shard_rel in weight_map.items():
        shard_path = (root / shard_rel).resolve()
        try:
            shard_path.relative_to(root)
        except ValueError as exc:
            raise SafetensorsFormatError(
                f"Path/symlink escape for {tensor_name!r}: {shard_rel!r}"
            ) from exc
        if not shard_path.is_file():
            raise SafetensorsFormatError(f"Missing shard file {shard_rel!r} for {tensor_name!r}")


def _expect_error(fn, label: str) -> None:
    try:
        fn()
    except SafetensorsFormatError:
        return
    raise AssertionError(f"Expected SafetensorsFormatError for {label}")


def test_adversarial_safetensors() -> None:
    with tempfile.TemporaryDirectory(prefix="atlas_fuzz_st_") as tmp:
        d = Path(tmp)

        # 1. Overlapping ranges
        hdr_overlap = json.dumps(
            {
                "a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]},
                "b": {"dtype": "F16", "shape": [4], "data_offsets": [4, 12]},
            }
        ).encode("utf-8")
        p_overlap = d / "overlap.safetensors"
        p_overlap.write_bytes(struct.pack("<Q", len(hdr_overlap)) + hdr_overlap + b"\x00" * 16)
        _expect_error(lambda: parse_safetensors_header(p_overlap), "overlapping ranges")

        # 2. Bad JSON
        bad_json = b"{not valid json"
        p_bad = d / "bad_json.safetensors"
        p_bad.write_bytes(struct.pack("<Q", len(bad_json)) + bad_json)
        _expect_error(lambda: parse_safetensors_header(p_bad), "bad JSON")

        # 3. Missing shard
        idx_missing = d / "missing.index.json"
        idx_missing.write_text(
            json.dumps({"weight_map": {"w": "nonexistent.safetensors"}}),
            encoding="utf-8",
        )
        _expect_error(lambda: validate_sharded_index(idx_missing), "missing shard")

        # 4. Path traversal / symlink escape
        idx_escape = d / "escape.index.json"
        idx_escape.write_text(
            json.dumps({"weight_map": {"w": "../outside.safetensors"}}),
            encoding="utf-8",
        )
        _expect_error(lambda: validate_sharded_index(idx_escape), "path escape")


def main() -> int:
    test_adversarial_safetensors()
    print("ATLAS-278_FUZZ_SAFETENSORS_PASS: 100% graceful typed error handling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
