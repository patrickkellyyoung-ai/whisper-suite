"""APEX-078: Task effort & capability estimator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class TaskEstimate:
    is_estimate: bool
    label: str
    complexity: str
    uncertainty: str
    required_capabilities: List[str]
    estimated_minutes: int


def estimate_task(description: str, file_count: int = 1, has_tests: bool = True) -> TaskEstimate:
    """Assign complexity, uncertainty, required capabilities, and explicitly labeled estimates."""
    desc_l = description.lower()
    caps: List[str] = []
    if any(k in desc_l for k in ("file", "edit", "patch", "code", "rust", "python")):
        caps.append("fs.edit")
    if any(k in desc_l for k in ("test", "pytest", "cargo", "run", "cli")):
        caps.append("process.exec")
    if any(k in desc_l for k in ("browser", "http", "url", "web")):
        caps.append("browser.navigate")
    if any(k in desc_l for k in ("desktop", "window", "click")):
        caps.append("desktop.input")
    if not caps:
        caps.append("reasoning.plan")

    if file_count >= 5 or len(caps) >= 3:
        complexity = "high"
        mins = 30
    elif file_count >= 2 or len(caps) == 2:
        complexity = "medium"
        mins = 15
    else:
        complexity = "low"
        mins = 5

    uncertainty = "low" if has_tests else "high"
    return TaskEstimate(
        is_estimate=True,
        label="ESTIMATE",
        complexity=complexity,
        uncertainty=uncertainty,
        required_capabilities=caps,
        estimated_minutes=mins,
    )
