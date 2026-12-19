"""WHISP-234: Language edition & deprecation warning system."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


SUPPORTED_EDITIONS = ("2025", "2026")


@dataclass(frozen=True)
class DeprecationWarningItem:
    edition: str
    symbol: str
    replacement: str
    message: str


def parse_edition(toml_text: str) -> str:
    m = re.search(r'^\s*edition\s*=\s*"([^"]+)"', toml_text, re.MULTILINE)
    edition = m.group(1) if m else "2026"
    if edition not in SUPPORTED_EDITIONS:
        raise ValueError(f"Unsupported Whisper edition: {edition!r}")
    return edition


class EditionChecker:
    """Emits structured non-fatal deprecation warnings for edition transitions."""

    def __init__(self, edition: str = "2026") -> None:
        if edition not in SUPPORTED_EDITIONS:
            raise ValueError(f"Unsupported Whisper edition: {edition!r}")
        self.edition = edition
        self._deprecations = {
            "2026": {
                "old_print": ("print", "Use `print(...)` instead of `old_print(...)` in edition 2026"),
            }
        }

    def check_source(self, source: str) -> List[DeprecationWarningItem]:
        warnings_out: List[DeprecationWarningItem] = []
        rules = self._deprecations.get(self.edition, {})
        for symbol, (replacement, msg) in rules.items():
            if re.search(rf"\b{re.escape(symbol)}\b", source):
                warnings_out.append(
                    DeprecationWarningItem(
                        edition=self.edition,
                        symbol=symbol,
                        replacement=replacement,
                        message=msg,
                    )
                )
        return warnings_out
