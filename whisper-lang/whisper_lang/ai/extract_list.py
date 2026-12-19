"""WHISP-366: Structured extraction from tables, CSVs & Markdown via `ai.extract_list`."""

from __future__ import annotations

import csv
import io
import re
from typing import Dict, List


def extract_from_markdown_table(md: str) -> List[Dict[str, str]]:
    lines = [ln.strip() for ln in md.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return []
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows: List[Dict[str, str]] = []
    for ln in lines[1:]:
        if re.match(r"^\|[\s\-:|]+\|$", ln):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) == len(headers):
            rows.append(dict(zip(headers, cells)))
    return rows


def extract_from_csv(csv_text: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    return [dict(row) for row in reader]


def extract_list(text: str) -> List[Dict[str, str]]:
    if "|" in text and "---" in text:
        return extract_from_markdown_table(text)
    if "," in text:
        return extract_from_csv(text)
    return [{"item": ln.strip("-* ").strip()} for ln in text.splitlines() if ln.strip()]
