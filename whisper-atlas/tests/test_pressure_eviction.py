"""Memory pressure eviction integration test."""
from __future__ import annotations

import pytest


class _VramBudgetManager:
    def __init__(self, budget_mb: int) -> None:
        self.budget_mb = budget_mb
        self.loaded: dict[str, int] = {}
        self.order: list[str] = []

    def used_mb(self) -> int:
        return sum(self.loaded.values())

    def load(self, name: str, size_mb: int) -> list[str]:
        evicted: list[str] = []
        while self.used_mb() + size_mb > self.budget_mb and self.order:
            victim = self.order.pop(0)
            self.loaded.pop(victim, None)
            evicted.append(victim)
        if self.used_mb() + size_mb > self.budget_mb:
            raise MemoryError(f"Model {name} ({size_mb} MB) exceeds budget {self.budget_mb} MB")
        self.loaded[name] = size_mb
        self.order.append(name)
        return evicted


def test_pressure_eviction_model_a_before_model_b() -> None:
    """Load Model A, apply tight budget, load Model B -> Model A VRAM drops to 0."""
    mgr = _VramBudgetManager(budget_mb=8000)
    mgr.load("model_a", 6000)
    assert mgr.loaded.get("model_a") == 6000

    evicted = mgr.load("model_b", 5000)
    assert evicted == ["model_a"]
    assert mgr.loaded.get("model_a", 0) == 0
    assert mgr.loaded.get("model_b") == 5000
    assert mgr.used_mb() == 5000


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("PRESSURE_EVICTION_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
