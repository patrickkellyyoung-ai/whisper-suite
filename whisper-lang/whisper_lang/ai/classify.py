"""WHISP-354: AI classification & sentiment helper (`ai.classify(text, labels)`)."""

from __future__ import annotations

from typing import Callable, Dict, Sequence


def classify(
    text: str,
    labels: Sequence[str],
    scorer: Callable[[str, str], float] | None = None,
) -> Dict[str, object]:
    if not labels:
        raise ValueError("labels must be non-empty")

    def _default_scorer(txt: str, lbl: str) -> float:
        t_words = set(txt.lower().split())
        l_words = set(lbl.lower().split())
        if not l_words:
            return 0.0
        overlap = len(t_words & l_words)
        return overlap / len(l_words)

    fn = scorer or _default_scorer
    scores = {label: float(fn(text, label)) for label in labels}
    best_label = max(labels, key=lambda l: scores[l])
    return {"label": best_label, "scores": scores}
