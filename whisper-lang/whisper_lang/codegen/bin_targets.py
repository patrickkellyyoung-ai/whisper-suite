"""WHISP-267: Native `.exe` `whisper.toml` binary target manifest (`[[bin]]`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class BinTarget:
    name: str
    path: str


def parse_bin_targets(toml_text: str) -> List[BinTarget]:
    targets: List[BinTarget] = []
    blocks = re.split(r"^\s*\[\[bin\]\]\s*$", toml_text, flags=re.MULTILINE)
    for block in blocks[1:]:
        # Stop at next section header if any
        section = re.split(r"^\s*\[", block, maxsplit=1, flags=re.MULTILINE)[0]
        name_m = re.search(r'^\s*name\s*=\s*"([^"]+)"', section, re.MULTILINE)
        path_m = re.search(r'^\s*path\s*=\s*"([^"]+)"', section, re.MULTILINE)
        if name_m and path_m:
            targets.append(BinTarget(name=name_m.group(1), path=path_m.group(1)))
    return targets
