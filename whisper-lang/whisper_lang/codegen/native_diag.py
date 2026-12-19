"""Source-mapped .wh diagnostics for rustc errors (WHISP-254).

Embeds `// @wh-line: <file>:<line>` markers in generated Rust code and
translates `rustc` compiler errors back to `.wh` file & line locations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_MARKER_RE = re.compile(r"^\s*//\s*@wh-line:\s*(.+?):(\d+)\s*$")
_RUSTC_HEADER_RE = re.compile(r"^(error|warning)(?:\[(E\d+)\])?:\s*(.+)$")
_RUSTC_LOC_RE = re.compile(r"^\s*-->\s*(.+?):(\d+):(\d+)\s*$")


@dataclass
class MappedDiagnostic:
    """A rustc diagnostic translated back to its Whisper (.wh) source location."""

    level: str
    code: Optional[str]
    message: str
    wh_file: Optional[str]
    wh_line: Optional[int]
    rust_file: str
    rust_line: int
    rust_col: int

    def format(self) -> str:
        code_part = f"[{self.code}]" if self.code else ""
        if self.wh_file is not None and self.wh_line is not None:
            loc = f"{self.wh_file}:{self.wh_line}"
        else:
            loc = f"{self.rust_file}:{self.rust_line}:{self.rust_col}"
        return f"{self.level}{code_part} at {loc}: {self.message}"


def emit_line_marker(wh_file: str, wh_line: int) -> str:
    """Emit a source-map comment marker for generated Rust code."""
    return f"// @wh-line: {wh_file}:{int(wh_line)}"


def parse_line_map(rust_source: str) -> Dict[int, Tuple[str, int]]:
    """Map 1-based Rust line numbers to `(wh_file, wh_line)`."""
    mapping: Dict[int, Tuple[str, int]] = {}
    current: Optional[Tuple[str, int]] = None
    for idx, line in enumerate(rust_source.splitlines(), start=1):
        m = _MARKER_RE.match(line)
        if m:
            current = (m.group(1).strip(), int(m.group(2)))
        elif current is not None:
            mapping[idx] = current
    return mapping


def translate_rustc_errors(rustc_stderr: str, rust_source: str) -> List[MappedDiagnostic]:
    """Parse rustc stderr and map error locations back to `.wh` files & lines."""
    line_map = parse_line_map(rust_source)
    diagnostics: List[MappedDiagnostic] = []

    pending_level: Optional[str] = None
    pending_code: Optional[str] = None
    pending_msg: Optional[str] = None

    for raw_line in rustc_stderr.splitlines():
        hdr = _RUSTC_HEADER_RE.match(raw_line)
        if hdr:
            pending_level = hdr.group(1)
            pending_code = hdr.group(2)
            pending_msg = hdr.group(3).strip()
            continue

        loc = _RUSTC_LOC_RE.match(raw_line)
        if loc and pending_level is not None and pending_msg is not None:
            rust_file = loc.group(1).strip()
            rust_line = int(loc.group(2))
            rust_col = int(loc.group(3))
            wh_loc = line_map.get(rust_line)
            diagnostics.append(
                MappedDiagnostic(
                    level=pending_level,
                    code=pending_code,
                    message=pending_msg,
                    wh_file=wh_loc[0] if wh_loc else None,
                    wh_line=wh_loc[1] if wh_loc else None,
                    rust_file=rust_file,
                    rust_line=rust_line,
                    rust_col=rust_col,
                )
            )
            pending_level = None
            pending_code = None
            pending_msg = None

    return diagnostics


def main() -> int:
    rust_src = "\n".join(
        [
            "fn main() {",
            emit_line_marker("app/main.wh", 14),
            "    let x: i64 = \"bad\";",
            "}",
        ]
    )
    stderr = (
        "error[E0308]: mismatched types\n"
        " --> build/main.rs:3:18\n"
        "  |\n"
        "3 |     let x: i64 = \"bad\";\n"
        "  |                  ^^^^^ expected `i64`, found `&str`\n"
    )
    diags = translate_rustc_errors(stderr, rust_src)
    assert len(diags) == 1
    assert diags[0].wh_file == "app/main.wh"
    assert diags[0].wh_line == 14
    assert "app/main.wh:14" in diags[0].format()
    print(diags[0].format())
    print("WHISP-254 NATIVE DIAG PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
