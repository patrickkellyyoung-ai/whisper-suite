"""Measure physical binary bytes, with bounded Windows PE section analysis."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import struct


class BinaryFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Section:
    name: str
    offset: int
    bytes: int
    virtual_bytes: int


@dataclass(frozen=True)
class SizeReport:
    path: str
    bytes: int
    format: str
    architecture: str | None
    sections: tuple[Section, ...]
    non_section_bytes: int


def _read(stream, offset: int, length: int, total: int) -> bytes:
    if offset < 0 or length < 0 or offset + length > total:
        raise BinaryFormatError("binary metadata points outside the file")
    stream.seek(offset)
    data = stream.read(length)
    if len(data) != length:
        raise BinaryFormatError("binary changed or was truncated during analysis")
    return data


def size_report(path: str | Path) -> SizeReport:
    """Unknown formats get only a measured total, never invented section data."""
    artifact = Path(path)
    with artifact.open("rb") as stream:
        total = os.fstat(stream.fileno()).st_size
        magic = _read(stream, 0, min(total, 4), total)
        sections: list[Section] = []
        architecture = None
        kind = "opaque"
        if magic.startswith(b"MZ"):
            dos = _read(stream, 0, 64, total)
            pe_offset = struct.unpack_from("<I", dos, 60)[0]
            if pe_offset < 64:
                raise BinaryFormatError("PE header overlaps DOS header")
            header = _read(stream, pe_offset, 24, total)
            if header[:4] != b"PE\0\0":
                raise BinaryFormatError("invalid PE signature")
            machine, count = struct.unpack_from("<HH", header, 4)
            optional_size = struct.unpack_from("<H", header, 20)[0]
            if not 1 <= count <= 4096 or optional_size < 2:
                raise BinaryFormatError("unsupported PE section count or missing optional header")
            optional = _read(stream, pe_offset + 24, optional_size, total)
            optional_magic = struct.unpack_from("<H", optional)[0]
            if optional_magic not in (0x10B, 0x20B):
                raise BinaryFormatError("unsupported PE optional header")
            kind = "PE32" if optional_magic == 0x10B else "PE32+"
            architecture = {0x14C: "x86", 0x8664: "x86_64", 0xAA64: "arm64", 0x1C4: "arm"}.get(machine, f"machine-0x{machine:04x}")
            table_offset = pe_offset + 24 + optional_size
            table_end = table_offset + count * 40
            table = _read(stream, table_offset, count * 40, total)
            for index in range(count):
                header = table[index * 40:(index + 1) * 40]
                name_bytes = header[:8].split(b"\0", 1)[0]
                try:
                    name = name_bytes.decode("ascii")
                except UnicodeDecodeError:
                    name = "hex:" + name_bytes.hex()
                virtual_size, _, raw_size, raw_offset = struct.unpack_from("<IIII", header, 8)
                if raw_size and (raw_offset < table_end or raw_offset + raw_size > total):
                    raise BinaryFormatError("PE section overlaps headers or extends beyond file")
                sections.append(Section(name, raw_offset, raw_size, virtual_size))
            end = table_end
            for section in sorted((s for s in sections if s.bytes), key=lambda s: s.offset):
                if section.offset < end:
                    raise BinaryFormatError("overlapping physical PE sections")
                end = section.offset + section.bytes
        elif magic == b"\x7fELF":
            kind = "ELF (total only)"
        elif magic == b"\0asm":
            kind = "WASM (total only)"
        if os.fstat(stream.fileno()).st_size != total:
            raise BinaryFormatError("binary size changed during analysis")
    sections.sort(key=lambda section: (-section.bytes, section.name))
    return SizeReport(str(artifact.resolve()), total, kind, architecture, tuple(sections),
                      total - sum(section.bytes for section in sections))


def render_report(report: SizeReport) -> str:
    lines = [f"{report.path}: {report.bytes:,} bytes ({report.format})"]
    for section in report.sections:
        fraction = section.bytes * 100 / report.bytes if report.bytes else 0
        lines.append(f"  {section.name}: {section.bytes:,} physical bytes ({fraction:.2f}%)")
    if report.sections:
        lines.append(f"  headers/padding/overlay: {report.non_section_bytes:,} bytes")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = size_report(args.binary)
    print(json.dumps(asdict(report), ensure_ascii=True) if args.json else render_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
