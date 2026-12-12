"""APEX-068: Reproducible failure runner."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import List, Optional, Sequence


class RepairBlockedError(RuntimeError):
    """Raised when a repair edit is attempted before observing a failing reproduction."""


@dataclass(frozen=True)
class ReproRecord:
    command: List[str]
    returncode: int
    stdout: str
    stderr: str
    failed: bool


class ReproRunner:
    """Executes and records a failing reproduction command before allowing repair edits."""

    def __init__(self) -> None:
        self.last_record: Optional[ReproRecord] = None

    def run_repro(self, command: Sequence[str], cwd: Optional[str] = None, timeout: float = 30.0) -> ReproRecord:
        proc = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rec = ReproRecord(
            command=list(command),
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            failed=proc.returncode != 0,
        )
        self.last_record = rec
        return rec

    def require_reproduced_failure(self) -> ReproRecord:
        if self.last_record is None or not self.last_record.failed:
            raise RepairBlockedError("Repair blocked: must observe a failing reproduction first")
        return self.last_record
