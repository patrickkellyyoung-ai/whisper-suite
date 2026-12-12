"""APEX-110: project memory export & reimport.

Portable, integrity-checked memory bundles: ``export_memory`` serializes a
project's memory items (notes, decisions, facts, conversation turns) to a
single JSON document whose manifest carries a SHA-256 over the canonical
item list; ``import_memory`` re-verifies the manifest and every item hash
before importing anything, so a tampered or truncated bundle is rejected
wholesale instead of half-applied. Conflicts resolve by explicit policy
(``skip`` / ``overwrite`` / ``error``). Export is deterministic: items are
sorted by id, so identical stores produce byte-identical bundles.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from apex.contracts import ApexError, utc_now

FORMAT = "whisper-apex.memory"
FORMAT_VERSION = 1


class ExportIntegrityError(ApexError):
    def __init__(self, message: str, cause: str | None = None):
        super().__init__(code="EXPORT_INTEGRITY", message=message, recoverable=False, cause=cause)


@dataclass
class MemoryItem:
    item_id: str
    kind: str
    content: str
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "kind": self.kind, "content": self.content,
                "tags": list(self.tags), "metadata": dict(self.metadata),
                "created_at": self.created_at or utc_now(),
                "content_sha256": self.content_sha256}


class ProjectMemoryStore:
    """Minimal dict-backed memory store the bundle IO operates on."""

    def __init__(self):
        self._items: dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> MemoryItem:
        if not item.item_id:
            raise ValueError("item_id must be non-empty")
        if not item.created_at:
            item.created_at = utc_now()
        self._items[item.item_id] = item
        return item

    def get(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def list_items(self) -> list[MemoryItem]:
        return [self._items[k] for k in sorted(self._items)]

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._items


def _manifest(items: list[dict[str, Any]]) -> str:
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_bundle(items: Iterable[MemoryItem], *, project: str = "") -> dict[str, Any]:
    """Build (but do not write) a verified bundle dict from memory items."""
    item_dicts = [it.to_dict() for it in sorted(items, key=lambda i: i.item_id)]
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "project": project,
        "exported_at": utc_now(),
        "items": item_dicts,
        "manifest_sha256": _manifest(item_dicts),
        "item_count": len(item_dicts),
    }


def export_memory(store: ProjectMemoryStore, path: str | Path, *, project: str = "") -> dict[str, Any]:
    """Write a deterministic bundle for ``store`` to ``path``; return the bundle."""
    bundle = build_bundle(store.list_items(), project=project)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out)
    return bundle


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Read and fully verify a bundle file; raises ExportIntegrityError on any tamper."""
    p = Path(path)
    try:
        bundle = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportIntegrityError(f"cannot read bundle {p}: {exc}", cause=str(exc)) from exc
    if bundle.get("format") != FORMAT:
        raise ExportIntegrityError(f"bad bundle format {bundle.get('format')!r}, expected {FORMAT!r}")
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ExportIntegrityError(
            f"unsupported bundle version {bundle.get('format_version')!r}, expected {FORMAT_VERSION}")
    items = bundle.get("items")
    if not isinstance(items, list) or bundle.get("item_count") != len(items):
        raise ExportIntegrityError("bundle item_count does not match items list")
    if _manifest(items) != bundle.get("manifest_sha256"):
        raise ExportIntegrityError("manifest hash mismatch: bundle was tampered with or truncated")
    for item in items:
        digest = hashlib.sha256(str(item.get("content", "")).encode("utf-8")).hexdigest()
        if digest != item.get("content_sha256"):
            raise ExportIntegrityError(
                f"item {item.get('item_id')!r} content hash mismatch (tampered content)")
    return bundle


@dataclass
class ImportReport:
    imported: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)


def import_memory(store: ProjectMemoryStore, path: str | Path, *,
                  on_conflict: str = "skip") -> ImportReport:
    """Verify then import a bundle into ``store`` under the conflict policy."""
    if on_conflict not in ("skip", "overwrite", "error"):
        raise ValueError(f"on_conflict must be skip/overwrite/error, got {on_conflict!r}")
    bundle = load_bundle(path)
    report = ImportReport()
    for raw in bundle["items"]:
        item = MemoryItem(item_id=raw["item_id"], kind=raw["kind"], content=raw["content"],
                          tags=list(raw.get("tags", [])), metadata=dict(raw.get("metadata", {})),
                          created_at=raw.get("created_at", ""))
        if item.item_id in store:
            if on_conflict == "error":
                raise ExportIntegrityError(f"conflicting item id {item.item_id!r} already in store",
                                           cause="on_conflict=error")
            if on_conflict == "skip":
                report.skipped.append(item.item_id)
                continue
            store.add(item)
            report.overwritten.append(item.item_id)
        else:
            store.add(item)
            report.imported.append(item.item_id)
    return report
