"""WHISP-674: Workspace multi-package build & test orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass(frozen=True)
class WorkspacePackage:
    name: str
    deps: List[str]


def topological_order(packages: List[WorkspacePackage]) -> List[str]:
    by_name = {p.name: p for p in packages}
    visited: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    order: List[str] = []

    def dfs(name: str) -> None:
        state = visited.get(name, 0)
        if state == 1:
            raise ValueError(f"Cyclic workspace dependency involving '{name}'")
        if state == 2:
            return
        visited[name] = 1
        for dep in by_name[name].deps:
            if dep in by_name:
                dfs(dep)
        visited[name] = 2
        order.append(name)

    for pkg in packages:
        dfs(pkg.name)
    return order


def run_workspace(
    packages: List[WorkspacePackage],
    runner: Callable[[str], bool],
) -> Dict[str, bool]:
    results: Dict[str, bool] = {}
    for name in topological_order(packages):
        results[name] = bool(runner(name))
    return results
