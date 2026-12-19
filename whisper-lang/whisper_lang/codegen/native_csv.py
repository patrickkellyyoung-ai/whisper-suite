"""WHISP-253: Native .exe CSV reader/writer runtime."""

from __future__ import annotations

from typing import List


RUST_CSV_HELPER = r"""
pub fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == ',' && !in_quotes {
            fields.push(cur.clone());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

pub fn format_csv_row(fields: &[String]) -> String {
    fields
        .iter()
        .map(|f| {
            if f.contains(',') || f.contains('"') || f.contains('\n') {
                format!("\"{}\"", f.replace('"', "\"\""))
            } else {
                f.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}
""".lstrip()


def emit_csv_helper() -> str:
    return RUST_CSV_HELPER


def emit_csv_parse_call(line_expr: str) -> str:
    return f"parse_csv_line({line_expr})"


def emit_csv_format_call(fields_expr: str) -> str:
    return f"format_csv_row(&{fields_expr})"


def parse_csv_line_py(line: str) -> List[str]:
    """Reference RFC-4180 single-line parser matching the emitted Rust helper."""
    fields: List[str] = []
    cur: List[str] = []
    in_quotes = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"':
            if in_quotes and i + 1 < len(line) and line[i + 1] == '"':
                cur.append('"')
                i += 1
            else:
                in_quotes = not in_quotes
        elif c == "," and not in_quotes:
            fields.append("".join(cur))
            cur.clear()
        else:
            cur.append(c)
        i += 1
    fields.append("".join(cur))
    return fields


def format_csv_row_py(fields: List[str]) -> str:
    """Reference RFC-4180 row formatter matching the emitted Rust helper."""
    out: List[str] = []
    for f in fields:
        if "," in f or '"' in f or "\n" in f:
            escaped = f.replace('"', '""')
            out.append(f'"{escaped}"')
        else:
            out.append(f)
    return ",".join(out)
