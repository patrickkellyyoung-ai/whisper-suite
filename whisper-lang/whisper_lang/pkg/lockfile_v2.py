"""WHISP-662: reproducible ``whisper.lock`` v2 with SHA-256 integrity checks.

v1 lockfiles (``whisper_lang.pkg.manifest``) pin names and versions but say
nothing about *content*: a package can be silently re-published at the same
version and every install still "verifies". v2 fixes that by pinning a
SHA-256 checksum per package plus a digest over the whole locked set.

Format::

    version = 2

    [metadata]
    generator = "whisper pkg"
    package_count = 2
    lock_digest = "sha256:..."

    [[package]]
    name = "alpha"
    version = "1.2.0"
    source = "registry"
    checksum = "sha256:..."
    dependencies = { beta = "^0.4" }

Guarantees:

* **Reproducible** — entries are sorted by name, the file is written with LF
  newlines and no timestamps, and the digest is computed over a canonical
  rendering. The same inputs always produce byte-identical lockfiles.
* **Tamper-evident** — editing, reordering, adding or removing an entry
  without recomputing ``lock_digest`` is reported by :func:`verify`.
* **Content-addressed** — :func:`hash_tree` / :func:`hash_file` produce the
  ``sha256:...`` checksums, so a mutated package tree no longer matches.
* **Drift-aware** — :func:`verify` accepts the manifest and reports packages
  that no longer satisfy the declared version specs.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

PASS_TOKEN = "WHISP-662 PASS"

__all__ = [
    "PASS_TOKEN", "LOCKFILE_NAME", "LOCKFILE_VERSION",
    "LockEntry", "Lockfile", "LockfileFormatError", "IntegrityError",
    "hash_file", "hash_tree", "canonical_entry", "compute_lock_digest",
    "render", "parse", "build", "verify", "verify_or_raise", "diff",
    "read", "write",
]

LOCKFILE_NAME = "whisper.lock"
LOCKFILE_VERSION = 2
_GENERATOR = "whisper pkg"
_IGNORED_DIRS = {"__pycache__", ".git", ".hg", ".svn", "node_modules"}
_IGNORED_SUFFIXES = {".pyc", ".pyo"}


# --- repo-root import bootstrap (works as a module *and* as a bare script) ----

def _load_manifest_api():
    """Import the v1 manifest API, tolerating direct script execution."""
    try:
        from whisper_lang.pkg.manifest import Manifest, satisfies
        return Manifest, satisfies
    except Exception:  # pragma: no cover - exercised by the direct-run smoke test
        root = Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from whisper_lang.pkg.manifest import Manifest, satisfies  # type: ignore
        return Manifest, satisfies


class LockfileFormatError(ValueError):
    """Raised when lockfile text is not a valid v2 lockfile."""


class IntegrityError(ValueError):
    """Raised by :func:`verify_or_raise` when integrity checks fail."""

    def __init__(self, problems: Iterable[str]):
        self.problems = list(problems)
        super().__init__("lockfile integrity failure: " + "; ".join(self.problems))


# --- checksums ----------------------------------------------------------------

def hash_file(path: str | os.PathLike[str]) -> str:
    """Stream ``path`` through SHA-256 and return ``sha256:<hex>``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cannot checksum missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _iter_tree(root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for name in sorted(filenames):
            if Path(name).suffix.lower() in _IGNORED_SUFFIXES:
                continue
            yield Path(dirpath) / name


def hash_tree(root: str | os.PathLike[str]) -> str:
    """Deterministic directory checksum.

    Every included file contributes ``relpath NUL size NUL bytes`` to one
    SHA-256 stream, ordered by POSIX relative path. ``__pycache__``, VCS
    metadata and bytecode are skipped so checkouts hash identically.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"cannot checksum missing directory: {base}")
    h = hashlib.sha256()
    for path in _iter_tree(base):
        rel = path.relative_to(base).as_posix()
        data = path.read_bytes()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(data)
    return "sha256:" + h.hexdigest()


# --- data model ---------------------------------------------------------------

@dataclass
class LockEntry:
    """One pinned package: version, where it came from, and its checksum."""

    name: str
    version: str
    checksum: str | None = None
    source: str = "registry"
    dependencies: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "source": self.source,
                "checksum": self.checksum, "dependencies": dict(self.dependencies)}


@dataclass
class Lockfile:
    """A parsed v2 lockfile."""

    entries: list[LockEntry] = field(default_factory=list)
    generator: str = _GENERATOR
    version: int = LOCKFILE_VERSION
    lock_digest: str = ""

    def by_name(self) -> dict[str, LockEntry]:
        return {e.name: e for e in self.entries}

    def get(self, name: str) -> LockEntry | None:
        return self.by_name().get(name)

    def recompute_digest(self) -> str:
        return compute_lock_digest(self.entries)

    def seal(self) -> "Lockfile":
        """Recompute ``lock_digest`` so the lockfile is self-consistent."""
        self.lock_digest = compute_lock_digest(self.entries)
        return self


# --- canonical rendering / digest --------------------------------------------

def _escape(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def canonical_entry(entry: LockEntry) -> str:
    """One-line canonical form used for both the digest and diffing."""
    deps = ";".join(f"{k}={entry.dependencies[k]}" for k in sorted(entry.dependencies))
    return "\0".join([entry.name, entry.version, entry.source,
                      entry.checksum or "", deps])


def compute_lock_digest(entries: Iterable[LockEntry]) -> str:
    """SHA-256 over the sorted canonical entries -> ``sha256:<hex>``."""
    h = hashlib.sha256()
    for line in sorted(canonical_entry(e) for e in entries):
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


def render(lockfile: "Lockfile | list[LockEntry]") -> str:
    """Render a deterministic v2 lockfile (sorted, LF endings, no timestamps)."""
    entries = lockfile.entries if isinstance(lockfile, Lockfile) else list(lockfile)
    generator = lockfile.generator if isinstance(lockfile, Lockfile) else _GENERATOR
    entries = sorted(entries, key=lambda e: e.name)
    digest = compute_lock_digest(entries)

    lines = [
        "# whisper.lock v2 — generated by whisper pkg (deterministic; do not edit by hand)",
        "",
        f"version = {LOCKFILE_VERSION}",
        "",
        "[metadata]",
        f'generator = "{_escape(generator)}"',
        f"package_count = {len(entries)}",
        f'lock_digest = "{digest}"',
    ]
    for entry in entries:
        lines += ["", "[[package]]",
                  f'name = "{_escape(entry.name)}"',
                  f'version = "{_escape(entry.version)}"',
                  f'source = "{_escape(entry.source)}"']
        if entry.checksum:
            lines.append(f'checksum = "{_escape(entry.checksum)}"')
        if entry.dependencies:
            body = ", ".join(f'{k} = "{_escape(entry.dependencies[k])}"'
                             for k in sorted(entry.dependencies))
            lines.append(f"dependencies = {{ {body} }}")
    return "\n".join(lines) + "\n"


# --- parsing ------------------------------------------------------------------

def parse(text: str) -> Lockfile:
    """Parse v2 lockfile text into a :class:`Lockfile` (does not verify)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise LockfileFormatError(f"lockfile parse error: {exc}") from exc

    if "version" not in data:
        raise LockfileFormatError(
            "unversioned whisper.lock (v1 format) — regenerate with `whisper pkg lock`")
    version = data["version"]
    if not isinstance(version, int) or version != LOCKFILE_VERSION:
        raise LockfileFormatError(
            f"unsupported lockfile version {version!r} (expected {LOCKFILE_VERSION})")

    unknown = set(data) - {"version", "metadata", "package"}
    if unknown:
        raise LockfileFormatError(f"unknown top-level lockfile keys: {sorted(unknown)}")

    meta = data.get("metadata") or {}
    if not isinstance(meta, dict):
        raise LockfileFormatError("metadata must be a table")

    raw_packages = data.get("package") or []
    if not isinstance(raw_packages, list):
        raise LockfileFormatError("package must be an array of tables")

    entries: list[LockEntry] = []
    for index, raw in enumerate(raw_packages):
        if not isinstance(raw, dict):
            raise LockfileFormatError(f"package #{index} must be a table")
        for key in ("name", "version"):
            if not raw.get(key):
                raise LockfileFormatError(f"package #{index} is missing required {key!r}")
        deps = raw.get("dependencies") or {}
        if not isinstance(deps, dict):
            raise LockfileFormatError(f"package #{index} dependencies must be a table")
        entries.append(LockEntry(
            name=str(raw["name"]),
            version=str(raw["version"]),
            checksum=str(raw["checksum"]) if raw.get("checksum") else None,
            source=str(raw.get("source") or "registry"),
            dependencies={str(k): str(v) for k, v in deps.items()},
        ))

    return Lockfile(entries=entries, generator=str(meta.get("generator") or _GENERATOR),
                    version=version, lock_digest=str(meta.get("lock_digest") or ""))


def read(path: str | os.PathLike[str] = LOCKFILE_NAME) -> Lockfile:
    return parse(Path(path).read_text(encoding="utf-8"))


def write(path: str | os.PathLike[str], lockfile: "Lockfile | list[LockEntry]") -> Path:
    """Write bytes atomically (temp file + ``os.replace``) with LF endings."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = render(lockfile).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=".whisper-lock-", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out


# --- building -----------------------------------------------------------------

def _source_checksum(source: str | os.PathLike[str]) -> str:
    p = Path(source)
    if p.is_dir():
        return hash_tree(p)
    return hash_file(p)


def build(manifest: Any, registry: dict[str, dict[str, dict[str, str]]],
          sources: dict[str, str | os.PathLike[str]] | None = None,
          generator: str = _GENERATOR) -> Lockfile:
    """Resolve ``manifest`` against ``registry`` and pin checksums.

    ``sources`` maps package name -> directory or archive to checksum. Names
    without a source are pinned without a checksum (``None``) rather than
    inventing one; :func:`verify` reports those as unverified.
    """
    _, satisfies = _load_manifest_api()
    from whisper_lang.pkg.manifest import resolve_dependencies, semver_key

    sources = dict(sources or {})
    locked = resolve_dependencies(manifest, registry)
    entries: list[LockEntry] = []
    for pkg in locked:
        src = sources.get(pkg.name)
        checksum = _source_checksum(src) if src is not None else None
        source_kind = "registry"
        if src is not None:
            p = Path(src)
            source_kind = "path" if p.is_dir() else ("archive" if p.suffix.lower() in
                                                    (".zip", ".tar", ".gz", ".tgz") else "file")
        entries.append(LockEntry(name=pkg.name, version=pkg.version, checksum=checksum,
                                 source=source_kind,
                                 dependencies=dict(pkg.dependencies)))

    # Deterministic ordering by semver-aware name key keeps `render` stable even
    # for names that differ only by case/digits.
    entries.sort(key=lambda e: (e.name, semver_key(e.version)))
    lock = Lockfile(entries=entries, generator=generator)
    return lock.seal()


# --- verification -------------------------------------------------------------

def _check_shape(lockfile: Lockfile) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for entry in lockfile.entries:
        if entry.name in seen:
            problems.append(f"duplicate locked package {entry.name!r}")
        seen.add(entry.name)
        if entry.checksum is not None and not str(entry.checksum).startswith("sha256:"):
            problems.append(f"{entry.name} checksum {entry.checksum!r} is not sha256:")
        if entry.source not in ("registry", "path", "archive", "file", "git"):
            problems.append(f"{entry.name} has unknown source {entry.source!r}")
    names = [e.name for e in lockfile.entries]
    if names != sorted(names):
        problems.append("package entries are not sorted by name")
    return problems


def _check_digest(lockfile: Lockfile) -> list[str]:
    if not lockfile.lock_digest:
        return ["lockfile has no metadata.lock_digest"]
    actual = lockfile.recompute_digest()
    if actual != lockfile.lock_digest:
        return [f"lock_digest mismatch (recorded {lockfile.lock_digest}, "
                f"computed {actual}) — the lockfile was edited or corrupted"]
    return []


def _check_manifest(lockfile: Lockfile, manifest: Any,
                    roots: dict[str, str | os.PathLike[str]] | None) -> list[str]:
    _, satisfies = _load_manifest_api()
    problems: list[str] = []
    by_name = lockfile.by_name()
    for dep, spec in manifest.dependencies.items():
        entry = by_name.get(dep)
        if entry is None:
            problems.append(f"missing locked package {dep!r}")
        elif not satisfies(entry.version, spec):
            problems.append(f"locked {dep} {entry.version} does not satisfy spec {spec!r}")
    for entry in lockfile.entries:
        for dep, spec in entry.dependencies.items():
            dep_entry = by_name.get(dep)
            if dep_entry is None:
                problems.append(f"{entry.name} depends on unlocked {dep!r}")
            elif not satisfies(dep_entry.version, spec):
                problems.append(f"locked {dep} {dep_entry.version} does not satisfy "
                                f"{entry.name}'s spec {spec!r}")

    if roots:
        for entry in lockfile.entries:
            src = roots.get(entry.name)
            if src is None:
                continue
            if entry.checksum is None:
                problems.append(f"{entry.name} has no checksum to verify against {src}")
                continue
            try:
                actual = _source_checksum(src)
            except (FileNotFoundError, NotADirectoryError) as exc:
                problems.append(f"{entry.name}: cannot read source ({exc})")
                continue
            if actual != entry.checksum:
                problems.append(f"{entry.name} checksum mismatch (locked {entry.checksum}, "
                                f"source {actual}) — package content changed")
    return problems


def verify(lockfile: "Lockfile | str", manifest: Any = None,
           roots: dict[str, str | os.PathLike[str]] | None = None) -> list[str]:
    """Return every integrity problem found; an empty list means clean.

    ``lockfile`` may be a :class:`Lockfile` or raw text (then format errors are
    returned as problems instead of raised).
    """
    if isinstance(lockfile, str):
        try:
            lockfile = parse(lockfile)
        except LockfileFormatError as exc:
            return [str(exc)]
    problems = _check_shape(lockfile)
    problems += _check_digest(lockfile)
    if manifest is not None:
        problems += _check_manifest(lockfile, manifest, roots)
    return problems


def verify_or_raise(lockfile: "Lockfile | str", manifest: Any = None,
                    roots: dict[str, str | os.PathLike[str]] | None = None) -> Lockfile:
    parsed = parse(lockfile) if isinstance(lockfile, str) else lockfile
    problems = verify(parsed, manifest=manifest, roots=roots)
    if problems:
        raise IntegrityError(problems)
    return parsed


# --- diffing ------------------------------------------------------------------

def diff(old: "Lockfile | list[LockEntry]", new: "Lockfile | list[LockEntry]") -> dict[str, dict]:
    """Explain what changed between two lockfiles (for lock review output)."""
    old_map = {e.name: e for e in (old.entries if isinstance(old, Lockfile) else old)}
    new_map = {e.name: e for e in (new.entries if isinstance(new, Lockfile) else new)}
    added = sorted(set(new_map) - set(old_map))
    removed = sorted(set(old_map) - set(new_map))
    changed: dict[str, dict[str, Any]] = {}
    for name in sorted(set(old_map) & set(new_map)):
        before, after = old_map[name], new_map[name]
        fields = {}
        if before.version != after.version:
            fields["version"] = (before.version, after.version)
        if before.checksum != after.checksum:
            fields["checksum"] = (before.checksum, after.checksum)
        if before.dependencies != after.dependencies:
            fields["dependencies"] = (dict(before.dependencies), dict(after.dependencies))
        if fields:
            changed[name] = fields
    return {"added": added, "removed": removed, "changed": changed}


# --- self-check CLI -----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Self-check: build, seal, verify, then prove tampering is detected."""
    argv = list(sys.argv[1:] if argv is None else argv)
    _load_manifest_api()
    from whisper_lang.pkg.manifest import parse_manifest

    with tempfile.TemporaryDirectory(prefix="whisp662-") as tmp:
        root = Path(tmp)
        for name, version, body in (("alpha", "1.2.0", "fn main():\n    print(1)\n"),
                                    ("beta", "0.4.2", "fn main():\n    print(2)\n")):
            pkg_dir = root / "pkgs" / name
            pkg_dir.mkdir(parents=True)
            (pkg_dir / f"{name}.wh").write_text(body, encoding="utf-8")
            (pkg_dir / "whisper.toml").write_text(
                f'[package]\nname = "{name}"\nversion = "{version}"\n'
                f'entry = "{name}.wh"\n', encoding="utf-8")

        manifest = parse_manifest(
            '[package]\nname = "demo"\nversion = "1.0.0"\nentry = "demo.wh"\n'
            '[dependencies]\nalpha = "^1.0.0"\nbeta = "~0.4.0"\n')
        registry = {
            "alpha": {"1.2.0": {"beta": "^0.4.0"}},
            "beta": {"0.4.2": {}},
        }
        roots = {"alpha": root / "pkgs" / "alpha", "beta": root / "pkgs" / "beta"}

        lock = build(manifest, registry, roots)
        path = write(root / "whisper.lock", lock)
        text = path.read_text(encoding="utf-8")
        rewritten = render(read(path))
        reproduced = text == rewritten

        clean = verify(read(path), manifest=manifest, roots=roots)
        tampered_text = text.replace('version = "0.4.2"', 'version = "0.4.9"')
        tampered = verify(tampered_text)
        (root / "pkgs" / "beta" / "beta.wh").write_text("fn main():\n    print(99)\n",
                                                        encoding="utf-8")
        mutated = verify(read(path), manifest=manifest, roots=roots)
        delta = diff(lock, read(path))

    ok = not clean and reproduced and bool(tampered) and bool(mutated)
    print(f"lockfile: {len(lock.entries)} packages, digest {lock.lock_digest}")
    print(f"reproducible rewrite identical: {reproduced}")
    print(f"clean verify problems: {clean}")
    print(f"digest tamper detected: {bool(tampered)} -> {tampered[0] if tampered else None}")
    print(f"content mutation detected: {bool(mutated)} -> {mutated[0] if mutated else None}")
    print(f"diff vs unchanged lock: {delta}")
    if ok:
        print(PASS_TOKEN)
        return 0
    print("WHISP-662 FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
