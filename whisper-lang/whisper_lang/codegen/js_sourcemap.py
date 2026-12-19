"""WHISP-513: JS source-map v3 generator mapping `.js` back to `.wh` lines.

A source map is a grounding claim: *this* generated column came from
*that* original line and column. This module encodes those claims in the
Source Map v3 wire format exactly as specified:

  * Segments are base64-VLQ delta-encoded. Generated column deltas reset
    per line; source index, original line/column and name deltas carry
    across lines. Lines are separated by ``;``, segments by ``,``.
  * A segment is ``[gen_col, source_idx, orig_line, orig_col(, name_idx)]``
    with every field a delta from the previous segment's same field.
  * VLQ signed encoding: zig-zag to unsigned (``v >= 0 -> 2v``,
    ``v < 0 -> -2v + 1``), then 5-bit chunks little-endian with the
    continuation bit (0x20) set on all but the last chunk.

The builder sorts segments, rejects duplicate generated positions, and
deduplicates sources/names in first-seen order, so the same mapping set
always builds the same map. ``decode_mappings`` is the inverse operation
(used by the lookup resolver and to verify builds), and ``lookup`` answers
"which original position produced this generated position" by greatest
segment not greater than the query column, per the spec's resolution rule.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SOURCE_MAP_VERSION = 3
_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_B64_INDEX = {ch: i for i, ch in enumerate(_B64)}


def encode_vlq(value: int) -> str:
    """Encode one signed integer as base64 VLQ."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"VLQ value must be an int, got {type(value).__name__}")
    zigzag = (value << 1) if value >= 0 else (((-value) << 1) | 1)
    out = []
    while True:
        chunk = zigzag & 0x1F
        zigzag >>= 5
        if zigzag:
            out.append(_B64[chunk | 0x20])
        else:
            out.append(_B64[chunk])
            break
    return "".join(out)


def decode_vlq(text: str, pos: int = 0) -> Tuple[int, int]:
    """Decode one base64 VLQ at ``pos``; returns (value, new_pos)."""
    result = 0
    shift = 0
    while True:
        if pos >= len(text):
            raise ValueError("truncated VLQ sequence")
        digit = _B64_INDEX.get(text[pos])
        if digit is None:
            raise ValueError(f"invalid base64 VLQ character: {text[pos]!r}")
        pos += 1
        result |= (digit & 0x1F) << shift
        shift += 5
        if not (digit & 0x20):
            break
    negative = result & 1
    magnitude = result >> 1
    return (-magnitude if negative else magnitude), pos


@dataclass(frozen=True)
class Segment:
    gen_line: int
    gen_col: int
    source: str
    orig_line: int
    orig_col: int
    name: Optional[str] = None


@dataclass
class SourceMapBuilder:
    file: str = ""
    source_root: str = ""
    _segments: List[Segment] = field(default_factory=list)

    def add_mapping(
        self,
        gen_line: int,
        gen_col: int,
        source: str,
        orig_line: int,
        orig_col: int,
        name: Optional[str] = None,
    ) -> "SourceMapBuilder":
        for label, value in (
            ("gen_line", gen_line), ("gen_col", gen_col),
            ("orig_line", orig_line), ("orig_col", orig_col),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative int, got {value!r}")
        if not source:
            raise ValueError("source must be non-empty")
        self._segments.append(Segment(gen_line, gen_col, source, orig_line, orig_col, name))
        return self

    def build(self, sources_content: Optional[Dict[str, Optional[str]]] = None) -> Dict:
        """Encode all mappings into a Source Map v3 dict."""
        sources: List[str] = []
        names: List[str] = []
        source_index: Dict[str, int] = {}
        name_index: Dict[str, int] = {}

        def intern(value: str, table: List[str], index: Dict[str, int]) -> int:
            if value not in index:
                index[value] = len(table)
                table.append(value)
            return index[value]

        by_line: Dict[int, List[Segment]] = {}
        seen_positions = set()
        for segment in self._segments:
            position = (segment.gen_line, segment.gen_col)
            if position in seen_positions:
                raise ValueError(f"duplicate generated segment at {position}")
            seen_positions.add(position)
            by_line.setdefault(segment.gen_line, []).append(segment)
            intern(segment.source, sources, source_index)
            if segment.name is not None:
                intern(segment.name, names, name_index)

        lines: List[str] = []
        prev_source = prev_orig_line = prev_orig_col = prev_name = 0
        max_line = max(by_line, default=-1)
        for line_no in range(max_line + 1):
            segments = sorted(by_line.get(line_no, []), key=lambda s: s.gen_col)
            encoded_segments = []
            prev_gen_col = 0
            for segment in segments:
                src_idx = source_index[segment.source]
                parts = [
                    encode_vlq(segment.gen_col - prev_gen_col),
                    encode_vlq(src_idx - prev_source),
                    encode_vlq(segment.orig_line - prev_orig_line),
                    encode_vlq(segment.orig_col - prev_orig_col),
                ]
                prev_gen_col = segment.gen_col
                prev_source, prev_orig_line, prev_orig_col = src_idx, segment.orig_line, segment.orig_col
                if segment.name is not None:
                    name_idx = name_index[segment.name]
                    parts.append(encode_vlq(name_idx - prev_name))
                    prev_name = name_idx
                encoded_segments.append("".join(parts))
            lines.append(",".join(encoded_segments))

        result: Dict = {
            "version": SOURCE_MAP_VERSION,
            "file": self.file,
            "sources": sources,
            "names": names,
            "mappings": ";".join(lines),
        }
        if self.source_root:
            result["sourceRoot"] = self.source_root
        if sources_content is not None:
            result["sourcesContent"] = [sources_content.get(s) for s in sources]
        return result


def decode_mappings(mappings: str) -> List[List[Tuple[int, ...]]]:
    """Decode a mappings string to absolute per-line segment tuples."""
    lines: List[List[Tuple[int, ...]]] = []
    source = orig_line = orig_col = name = 0
    for line_text in mappings.split(";"):
        segments: List[Tuple[int, ...]] = []
        gen_col = 0
        if line_text:
            for segment_text in line_text.split(","):
                if not segment_text:
                    continue
                values = []
                pos = 0
                while pos < len(segment_text):
                    delta, pos = decode_vlq(segment_text, pos)
                    values.append(delta)
                if len(values) not in (1, 4, 5):
                    raise ValueError(f"invalid segment field count {len(values)} in {segment_text!r}")
                gen_col += values[0]
                if len(values) >= 4:
                    source += values[1]
                    orig_line += values[2]
                    orig_col += values[3]
                    absolute = [gen_col, source, orig_line, orig_col]
                    if len(values) == 5:
                        name += values[4]
                        absolute.append(name)
                    segments.append(tuple(absolute))
                else:
                    segments.append((gen_col,))
        lines.append(segments)
    return lines


def lookup(source_map: Dict, gen_line: int, gen_col: int) -> Optional[Dict]:
    """Resolve a generated position to its original source position.

    Greatest segment at or before ``gen_col`` on ``gen_line`` wins (the
    spec's resolution rule). Returns None when the line has no mapped
    segment at or before the column. Segment-only (unmapped) entries
    resolve to None fields.
    """
    lines = decode_mappings(str(source_map.get("mappings", "")))
    if gen_line < 0 or gen_line >= len(lines):
        return None
    best: Optional[Tuple[int, ...]] = None
    for segment in lines[gen_line]:
        if segment[0] <= gen_col and (best is None or segment[0] >= best[0]):
            best = segment
    if best is None or len(best) < 4:
        return None
    sources = source_map.get("sources", [])
    names = source_map.get("names", [])
    return {
        "source": sources[best[1]] if 0 <= best[1] < len(sources) else None,
        "line": best[2],
        "column": best[3],
        "name": names[best[4]] if len(best) > 4 and 0 <= best[4] < len(names) else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    check("VLQ known vectors encode", encode_vlq(0) == "A" and encode_vlq(1) == "C" and encode_vlq(-1) == "D")
    check("VLQ multi-chunk known vectors", encode_vlq(16) == "gB" and encode_vlq(-16) == "hB")
    roundtrip_ok = all(decode_vlq(encode_vlq(v))[0] == v for v in (0, 1, -1, 15, -16, 255, -4096, 123456))
    check("VLQ round-trips signed extremes", roundtrip_ok)

    builder = SourceMapBuilder(file="out.js")
    builder.add_mapping(0, 0, "main.wh", 0, 0)
    builder.add_mapping(0, 10, "main.wh", 0, 5)
    builder.add_mapping(1, 0, "main.wh", 1, 0)
    built = builder.build()
    # Hand-computed: L0 "AAAA" + seg[10,0,0,5]="UAAK"; L1 seg deltas
    # gen0->A, src0->A, line+1->C, col 0-5=-5->L (zigzag 11).
    check("mappings match hand-computed VLQ", built["mappings"] == "AAAA,UAAK;AACL")
    check("sources/names tables", built["sources"] == ["main.wh"] and built["names"] == [])
    hit = lookup(built, 0, 12)
    check("lookup resolves past-the-segment column to segment", hit == {"source": "main.wh", "line": 0, "column": 5, "name": None})
    hit2 = lookup(built, 1, 0)
    check("lookup second line carries deltas correctly", hit2 is not None and hit2["line"] == 1 and hit2["column"] == 0)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP513_SOURCEMAP_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP513_SOURCEMAP_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
