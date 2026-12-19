"""WHISP-215: Tests for operator overloading via standard traits (`Add`, `Sub`, `Eq`, `Display`)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.op_overload import TraitRegistry


@dataclass
class Vector2D:
    x: float
    y: float


def test_vector2d_traits() -> None:
    reg = TraitRegistry()
    reg.register(Vector2D, "Add", {"add": lambda a, b: Vector2D(a.x + b.x, a.y + b.y)})
    reg.register(Vector2D, "Sub", {"sub": lambda a, b: Vector2D(a.x - b.x, a.y - b.y)})
    reg.register(Vector2D, "Eq", {"eq": lambda a, b: isinstance(b, Vector2D) and a.x == b.x and a.y == b.y})
    reg.register(Vector2D, "Display", {"fmt": lambda a: f"Vector2D({a.x}, {a.y})"})

    v1 = Vector2D(3.0, 4.0)
    v2 = Vector2D(1.0, 2.0)

    v_sum = reg.add(v1, v2)
    v_diff = reg.sub(v1, v2)
    assert reg.eq(v_sum, Vector2D(4.0, 6.0)) is True
    assert reg.eq(v_diff, Vector2D(2.0, 2.0)) is True
    assert reg.eq(v1, v2) is False
    assert reg.display(v_sum) == "Vector2D(4.0, 6.0)"

    # Primitive fallback
    assert reg.add(2, 3) == 5
    assert reg.sub(5, 2) == 3
    assert reg.eq(5, 5) is True
    assert reg.display(42) == "42"


def main() -> int:
    test_vector2d_traits()
    print("WHISP-215 PASS: Vector2D Add/Sub/Eq/Display trait operator overloading verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
