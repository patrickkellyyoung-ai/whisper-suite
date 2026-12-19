"""WHISP-365: Prompt version registry & A/B comparison helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass(frozen=True)
class PromptVersion:
    name: str
    version: str
    template: str


class PromptRegistry:
    """Stores versioned prompts and runs A/B comparisons."""

    def __init__(self) -> None:
        self._versions: Dict[str, Dict[str, PromptVersion]] = {}

    def register(self, name: str, version: str, template: str) -> PromptVersion:
        pv = PromptVersion(name=name, version=version, template=template)
        self._versions.setdefault(name, {})[version] = pv
        return pv

    def get(self, name: str, version: str) -> PromptVersion:
        if name not in self._versions or version not in self._versions[name]:
            raise KeyError(f"Unknown prompt {name}@{version}")
        return self._versions[name][version]

    def ab_compare(
        self,
        name: str,
        ver_a: str,
        ver_b: str,
        inputs: List[str],
        evaluator: Callable[[str, str], float],
    ) -> Dict[str, object]:
        pa = self.get(name, ver_a).template
        pb = self.get(name, ver_b).template
        score_a = sum(evaluator(pa, inp) for inp in inputs) / max(1, len(inputs))
        score_b = sum(evaluator(pb, inp) for inp in inputs) / max(1, len(inputs))
        winner = ver_a if score_a >= score_b else ver_b
        return {"winner": winner, "score_a": score_a, "score_b": score_b}
