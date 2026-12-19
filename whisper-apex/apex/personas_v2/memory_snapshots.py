"""Persona memory snapshots with branch and rewind checkpoints (APEX2-021).

A PersonaMemorySnapshots object holds a persona's memory entries as an ordered
list of JSON-serialisable records, grouped into named branches. Each branch has
its own history of checkpoints. Operations:

  checkpoint(label)      -> save a deep copy of the current branch's entries
  rewind(checkpoint_id)  -> restore the entries saved at that checkpoint
                            (later checkpoints on that branch are discarded)
  branch(name, from_id)  -> start a new branch from a checkpoint
  switch(name)           -> make a branch current
  append(entry)          -> add a memory entry to the current branch

Checkpoints are immutable once taken: later edits never change saved state.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class SnapshotError(ValueError):
    """Raised on invalid snapshot, branch or rewind requests."""


@dataclass(frozen=True)
class Checkpoint:
    id: str
    branch: str
    label: str
    entries: tuple  # tuple of deep-copied dict records (immutable by convention)


@dataclass
class _Branch:
    name: str
    entries: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)  # ordered Checkpoint objects


class PersonaMemorySnapshots:
    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self._branches: dict[str, _Branch] = {"main": _Branch("main")}
        self._current = "main"
        self._index: dict[str, Checkpoint] = {}

    # ---- basic state -------------------------------------------------
    @property
    def current_branch(self) -> str:
        return self._current

    def branches(self) -> list[str]:
        return sorted(self._branches)

    def entries(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._branches[self._current].entries)

    def append(self, entry: dict[str, Any]) -> None:
        if not isinstance(entry, dict):
            raise SnapshotError("memory entry must be a dict")
        try:
            json.dumps(entry)
        except (TypeError, ValueError) as exc:
            raise SnapshotError(f"memory entry is not JSON-serialisable: {exc}") from exc
        self._branches[self._current].entries.append(copy.deepcopy(entry))

    # ---- checkpoints -------------------------------------------------
    def checkpoint(self, label: str = "") -> str:
        branch = self._branches[self._current]
        cid = f"cp-{next(self._ids):04d}"
        cp = Checkpoint(id=cid, branch=branch.name, label=str(label),
                        entries=tuple(copy.deepcopy(branch.entries)))
        branch.checkpoints.append(cp)
        self._index[cid] = cp
        return cid

    def checkpoint_info(self, checkpoint_id: str) -> dict[str, Any]:
        cp = self._get(checkpoint_id)
        return {"id": cp.id, "branch": cp.branch, "label": cp.label, "size": len(cp.entries)}

    def rewind(self, checkpoint_id: str) -> None:
        """Restore a checkpoint's entries on its branch and drop later checkpoints."""
        cp = self._get(checkpoint_id)
        branch = self._branches[cp.branch]
        position = next(i for i, c in enumerate(branch.checkpoints) if c.id == cp.id)
        for dropped in branch.checkpoints[position + 1:]:
            self._index.pop(dropped.id, None)
        branch.checkpoints = branch.checkpoints[: position + 1]
        branch.entries = copy.deepcopy(list(cp.entries))
        self._current = cp.branch

    # ---- branches ----------------------------------------------------
    def branch(self, name: str, from_checkpoint: str) -> None:
        if not name or name in self._branches:
            raise SnapshotError(f"branch name must be new and non-empty: {name!r}")
        cp = self._get(from_checkpoint)
        new = _Branch(name, entries=copy.deepcopy(list(cp.entries)))
        # the new branch's history starts with the checkpoint it forked from
        new.checkpoints = [cp]
        self._branches[name] = new
        self._current = name

    def switch(self, name: str) -> None:
        if name not in self._branches:
            raise SnapshotError(f"unknown branch: {name!r}")
        self._current = name

    # ---- persistence -------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {
            "current": self._current,
            "branches": {
                b.name: {
                    "entries": b.entries,
                    "checkpoints": [
                        {"id": c.id, "branch": c.branch, "label": c.label, "entries": list(c.entries)}
                        for c in b.checkpoints
                    ],
                }
                for b in self._branches.values()
            },
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PersonaMemorySnapshots":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls()
        obj._branches = {}
        highest = 0
        for name, b in data["branches"].items():
            branch = _Branch(name, entries=copy.deepcopy(b["entries"]))
            for c in b["checkpoints"]:
                cp = Checkpoint(id=c["id"], branch=c["branch"], label=c["label"],
                                entries=tuple(copy.deepcopy(c["entries"])))
                branch.checkpoints.append(cp)
                obj._index[cp.id] = cp
                highest = max(highest, int(cp.id.split("-")[1]))
            obj._branches[name] = branch
        obj._current = data["current"]
        obj._ids = itertools.count(highest + 1)
        return obj

    # ---- internals ---------------------------------------------------
    def _get(self, checkpoint_id: str) -> Checkpoint:
        try:
            return self._index[checkpoint_id]
        except KeyError:
            raise SnapshotError(f"unknown checkpoint: {checkpoint_id!r}") from None
