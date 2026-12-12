"""Directory recursive model scanner for Whisper ATLAS.

Recursively scans configured root directories for GGUF files and Safetensors
model directories with configurable ``max_depth``, ``ignore_globs``, and
cooperative ``CancellationToken`` support.
"""

from __future__ import annotations

import fnmatch
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Union

from atlas.cancellation import CancellationToken, CancelledError

DEFAULT_IGNORE_GLOBS: tuple[str, ...] = (
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "*.tmp",
    "*.part",
    "*.lock",
    "*.bak",
    ".DS_Store",
    "Thumbs.db",
)


@dataclass(frozen=True)
class DiscoveredModel:
    """Represents a discovered model source on disk."""

    path: Path
    format: str  # "gguf" or "safetensors"
    size_bytes: int
    files: List[Path] = field(default_factory=list)


def _is_ignored(name: str, rel_path: str, ignore_globs: Sequence[str]) -> bool:
    for pattern in ignore_globs:
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_path, pattern):
            return True
    return False


def _safe_stat_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def scan_roots(
    roots: Iterable[Union[str, Path]],
    max_depth: int = 4,
    ignore_globs: Optional[Sequence[str]] = None,
    cancel_token: Optional[CancellationToken] = None,
    follow_symlinks: bool = False,
) -> List[DiscoveredModel]:
    """Recursively scan ``roots`` for GGUF files and Safetensors directories.

    Args:
        roots: Root directories to scan.
        max_depth: Maximum directory recursion depth (0 = root only).
        ignore_globs: Glob patterns to skip (defaults to ``DEFAULT_IGNORE_GLOBS``).
        cancel_token: Optional cooperative cancellation token.
        follow_symlinks: Whether to follow directory symlinks.

    Returns:
        Sorted list of unique ``DiscoveredModel`` entries.
    """
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")

    globs = tuple(ignore_globs) if ignore_globs is not None else DEFAULT_IGNORE_GLOBS
    results: List[DiscoveredModel] = []
    seen_paths: Set[Path] = set()

    def _check_cancel() -> None:
        if cancel_token is not None:
            cancel_token.check()

    def _walk(current_dir: Path, root_dir: Path, depth: int) -> None:
        _check_cancel()
        try:
            entries = sorted(current_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return

        safetensors_files: List[Path] = []
        subdirs: List[Path] = []

        for entry in entries:
            _check_cancel()
            try:
                rel = entry.relative_to(root_dir).as_posix()
            except ValueError:
                rel = entry.name

            if _is_ignored(entry.name, rel, globs):
                continue

            if not follow_symlinks and entry.is_symlink():
                continue

            if entry.is_dir():
                subdirs.append(entry)
            elif entry.is_file():
                lower_name = entry.name.lower()
                if lower_name.endswith(".gguf"):
                    resolved = entry.resolve()
                    if resolved not in seen_paths:
                        seen_paths.add(resolved)
                        results.append(
                            DiscoveredModel(
                                path=resolved,
                                format="gguf",
                                size_bytes=_safe_stat_size(resolved),
                                files=[resolved],
                            )
                        )
                elif lower_name.endswith(".safetensors"):
                    safetensors_files.append(entry.resolve())

        if safetensors_files:
            resolved_dir = current_dir.resolve()
            if resolved_dir not in seen_paths:
                seen_paths.add(resolved_dir)
                total_size = sum(_safe_stat_size(f) for f in safetensors_files)
                results.append(
                    DiscoveredModel(
                        path=resolved_dir,
                        format="safetensors",
                        size_bytes=total_size,
                        files=sorted(safetensors_files),
                    )
                )

        if depth < max_depth:
            for sub in subdirs:
                _walk(sub, root_dir, depth + 1)

    for root in roots:
        _check_cancel()
        root_path = Path(root)
        if not root_path.exists() or not root_path.is_dir():
            continue
        _walk(root_path, root_path, 0)

    results.sort(key=lambda m: (m.format, str(m.path).lower()))
    return results


def main() -> int:
    """Run self-tests for directory recursive model scanner."""
    with tempfile.TemporaryDirectory(prefix="atlas_discovery_test_") as tmp:
        root = Path(tmp)

        # 1. Valid GGUF file at depth 1
        gguf_dir = root / "llama"
        gguf_dir.mkdir()
        gguf_file = gguf_dir / "model-q4_0.gguf"
        gguf_file.write_bytes(b"GGUF" + b"\x00" * 64)

        # 2. Valid Safetensors dir at depth 1
        st_dir = root / "qwen_st"
        st_dir.mkdir()
        (st_dir / "model-00001-of-00002.safetensors").write_bytes(b"\x01" * 32)
        (st_dir / "model-00002-of-00002.safetensors").write_bytes(b"\x02" * 48)
        (st_dir / "config.json").write_text('{"arch": "qwen2"}', encoding="utf-8")

        # 3. Ignored directory & junk files
        git_dir = root / ".git"
        git_dir.mkdir()
        (git_dir / "ignored.gguf").write_bytes(b"GGUF")
        (root / "notes.txt").write_text("junk", encoding="utf-8")
        (root / "partial.gguf.tmp").write_bytes(b"tmp")

        # 4. Beyond max_depth=2
        deep = root / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "too_deep.gguf").write_bytes(b"GGUF")

        found = scan_roots([root], max_depth=2)
        assert len(found) == 2, f"Expected 2 models, got {len(found)}: {found}"
        formats = {m.format: m for m in found}
        assert "gguf" in formats and formats["gguf"].size_bytes == 68
        assert "safetensors" in formats and formats["safetensors"].size_bytes == 80
        assert len(formats["safetensors"].files) == 2

        # 5. Cancellation token check
        token = CancellationToken()
        token.cancel("test_abort")
        cancelled_ok = False
        try:
            scan_roots([root], cancel_token=token)
        except CancelledError:
            cancelled_ok = True
        assert cancelled_ok, "Expected CancelledError when token is cancelled"

        # 6. Incomplete shard directory detection (ATLAS-032)
        inc_dir = root / "incomplete_st"
        inc_dir.mkdir()
        (inc_dir / "model-00001-of-00002.safetensors").write_bytes(b"\x01" * 16)
        (inc_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 32},
                    "weight_map": {
                        "layer.0.weight": "model-00001-of-00002.safetensors",
                        "layer.1.weight": "model-00002-of-00002.safetensors",
                    },
                }
            ),
            encoding="utf-8",
        )
        report = detect_incomplete_shards(inc_dir)
        assert not report.complete, "Expected incomplete shard directory to be flagged"
        assert report.missing_shards == ["model-00002-of-00002.safetensors"], (
            f"Expected exact missing shard, got {report.missing_shards}"
        )

    print("ATLAS-028_DISCOVERY_PASS: all discovery tests passed")
    return 0


@dataclass(frozen=True)
class ShardCompletenessReport:
    """Result of checking a Safetensors directory against model.safetensors.index.json."""

    model_dir: Path
    index_path: Optional[Path]
    expected_shards: List[str]
    present_shards: List[str]
    missing_shards: List[str]
    complete: bool
    error: Optional[str] = None


def detect_incomplete_shards(model_dir: Union[str, Path]) -> ShardCompletenessReport:
    """Detect Safetensors directories missing shards referenced in model.safetensors.index.json."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        return ShardCompletenessReport(
            model_dir=root,
            index_path=None,
            expected_shards=[],
            present_shards=[],
            missing_shards=[],
            complete=True,
        )

    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ShardCompletenessReport(
            model_dir=root,
            index_path=index_path,
            expected_shards=[],
            present_shards=[],
            missing_shards=[],
            complete=False,
            error=f"Invalid index JSON: {exc}",
        )

    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict):
        return ShardCompletenessReport(
            model_dir=root,
            index_path=index_path,
            expected_shards=[],
            present_shards=[],
            missing_shards=[],
            complete=False,
            error="Missing or invalid weight_map in model.safetensors.index.json",
        )
    if not weight_map:
        return ShardCompletenessReport(
            model_dir=root,
            index_path=index_path,
            expected_shards=[],
            present_shards=[],
            missing_shards=[],
            complete=False,
            error="Empty weight_map in model.safetensors.index.json",
        )
    values = list(weight_map.values())
    if any(not isinstance(v, str) or not v for v in values):
        return ShardCompletenessReport(
            model_dir=root,
            index_path=index_path,
            expected_shards=[],
            present_shards=[],
            missing_shards=[],
            complete=False,
            error="weight_map values must be non-empty shard filename strings",
        )

    expected = sorted({v for v in values})
    # Shard entries must be plain filenames inside the model dir. Anything
    # with separators/absolute paths is unsafe: report it missing (never
    # stat outside the directory) and flag the index as invalid.
    unsafe = [n for n in expected if Path(n).name != n or n in (".", "..")]
    safe = [n for n in expected if n not in unsafe]
    present = [name for name in safe if (root / name).is_file()]
    missing = [name for name in safe if not (root / name).is_file()] + unsafe
    return ShardCompletenessReport(
        model_dir=root,
        index_path=index_path,
        expected_shards=expected,
        present_shards=present,
        missing_shards=sorted(missing),
        complete=len(missing) == 0 and not unsafe,
        error=f"Unsafe shard names in index: {unsafe}" if unsafe else None,
    )


@dataclass(frozen=True)
class BatchRegistrationReport:
    """Summary of a batch directory auto-registration run."""

    discovered_count: int
    registered_count: int
    skipped_count: int
    registered_paths: List[str]
    skipped_paths: List[str]


def register_discovered_models(
    discovered: Sequence[DiscoveredModel],
    db_path: Optional[str] = None,
) -> BatchRegistrationReport:
    """Register discovered models into the SQLite registry, skipping already-registered canonical paths."""
    from atlas.registry import ModelRegistry

    registry = ModelRegistry(db_path=db_path)
    existing_paths = {str(Path(m.canonical_path).resolve()) for m in registry.list_models()}

    registered_paths: List[str] = []
    skipped_paths: List[str] = []

    for item in discovered:
        canon = str(Path(item.path).resolve())
        if canon in existing_paths:
            skipped_paths.append(canon)
            continue
        registry.register_model(canon)
        existing_paths.add(canon)
        registered_paths.append(canon)

    return BatchRegistrationReport(
        discovered_count=len(discovered),
        registered_count=len(registered_paths),
        skipped_count=len(skipped_paths),
        registered_paths=registered_paths,
        skipped_paths=skipped_paths,
    )


def auto_register_roots(
    roots: Iterable[Union[str, Path]],
    db_path: Optional[str] = None,
    max_depth: int = 4,
    ignore_globs: Optional[Sequence[str]] = None,
    cancel_token: Optional[CancellationToken] = None,
) -> BatchRegistrationReport:
    """Scan ``roots`` and register any newly discovered models idempotently."""
    discovered = scan_roots(
        roots=roots,
        max_depth=max_depth,
        ignore_globs=ignore_globs,
        cancel_token=cancel_token,
    )
    return register_discovered_models(discovered, db_path=db_path)


if __name__ == "__main__":
    raise SystemExit(main())
