"""Unified line diffs and deep JSON object diffs."""

from __future__ import annotations

import sys

if sys.path and sys.path[0].replace("\\", "/").endswith("stdlib"):
    sys.path.pop(0)

import json
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass(frozen=True)
class JsonChange:
    path: str
    kind: str
    left: object
    right: object

    def format(self) -> str:
        return f"{self.kind} {self.path}"


def unified(before: str, after: str, name: str = "file") -> str:
    left = before.splitlines()
    right = after.splitlines()
    # Myers-free LCS so equal lines stay as context.
    rows = len(left) + 1
    cols = len(right) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows - 2, -1, -1):
        for j in range(cols - 2, -1, -1):
            if left[i] == right[j]:
                table[i][j] = table[i + 1][j + 1] + 1
            else:
                table[i][j] = max(table[i + 1][j], table[i][j + 1])
    out = [f"--- {name}", f"+++ {name}"]
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            out.append(" " + left[i])
            i += 1
            j += 1
        elif table[i + 1][j] >= table[i][j + 1]:
            out.append("-" + left[i])
            i += 1
        else:
            out.append("+" + right[j])
            j += 1
    while i < len(left):
        out.append("-" + left[i])
        i += 1
    while j < len(right):
        out.append("+" + right[j])
        j += 1
    return "\n".join(out) + "\n"


def json_diff(left, right, path: str = "$") -> list[JsonChange]:
    if type(left) is not type(right):
        return [JsonChange(path, "replace", left, right)]
    if isinstance(left, dict):
        changes = []
        for key in sorted(set(left) | set(right), key=str):
            child = f"{path}.{key}"
            if key not in left:
                changes.append(JsonChange(child, "add", None, right[key]))
            elif key not in right:
                changes.append(JsonChange(child, "remove", left[key], None))
            else:
                changes.extend(json_diff(left[key], right[key], child))
        return changes
    if isinstance(left, list):
        changes = []
        for index in range(max(len(left), len(right))):
            child = f"{path}[{index}]"
            if index >= len(left):
                changes.append(JsonChange(child, "add", None, right[index]))
            elif index >= len(right):
                changes.append(JsonChange(child, "remove", left[index], None))
            else:
                changes.extend(json_diff(left[index], right[index], child))
        return changes
    if left != right:
        return [JsonChange(path, "replace", left, right)]
    return []


def json_diff_text(left_text: str, right_text: str) -> list[JsonChange]:
    return json_diff(json.loads(left_text), json.loads(right_text))


def main() -> None:
    text = unified("alpha\nbeta\n", "alpha\ngamma\n")
    if "-beta" not in text or "+gamma" not in text or " alpha" not in text:
        raise SystemExit(text)
    changes = json_diff({"n": 1, "ok": True}, {"n": 2, "extra": 3})
    kinds = {change.path: change.kind for change in changes}
    if kinds != {"$.n": "replace", "$.ok": "remove", "$.extra": "add"}:
        raise SystemExit(kinds)
    print("line=-beta json_paths=3")
    print("WHISP-317_OK")
    print("PASS")


if __name__ == "__main__":
    main()
