"""Honest, machine-readable feature compatibility matrix for the Whisper language (WHISP-003).

Every Whisper feature (one per planned deliverable) gets exactly one status:

    implemented   a real (non-stub) deliverable exists on disk AND a passing, current, seal-verified test receipt covers it
    experimental  real code exists but is unproven (no verified receipt), partially stubbed, or the spec itself calls the
                  feature an alpha / subset / preview - it can never be reported higher than its own spec allows
    deferred      no deliverable, an empty file, or nothing but stubs

The status is COMPUTED from evidence, never typed in. A manual ``declare`` may only LOWER a status ("we know this
is flaky"); asking for a higher one raises. A committed matrix document can be re-checked with ``verify_document``,
which reports every entry that claims more than the evidence supports - so a doctored JSON cannot launder a claim.

The module is standalone (stdlib only, no IDE, no swarm tooling): seal verification is an injected callable, and
``default_seal_verifier`` merely *discovers* the swarm runner when it happens to be installed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

SCHEMA = "whisper-compat-matrix/v1"
MAX_READ_BYTES = 16 * 1024 * 1024
CEILING_WORDS = re.compile(r"\b(?:alpha|experimental|preview|beta|prototype|subset)\b", re.IGNORECASE)


class Status(str, Enum):
    IMPLEMENTED = "implemented"
    EXPERIMENTAL = "experimental"
    DEFERRED = "deferred"

    @property
    def rank(self) -> int:
        return {"deferred": 0, "experimental": 1, "implemented": 2}[self.value]


class MatrixError(ValueError):
    """Bad plan, bad override or bad matrix document."""


@dataclass(frozen=True)
class Feature:
    feature_id: str            # the planning ticket id, e.g. "WHISP-003"
    name: str
    group: str
    file: str                  # deliverable, relative to the project root, forward slashes
    points: int = 0
    ceiling: Status = Status.IMPLEMENTED   # the highest status the spec itself allows
    ceiling_reason: str = ""


@dataclass
class Evidence:
    file_exists: bool = False
    bytes: int = 0
    sha256: str = ""
    kind: str = "unknown"
    substantive: bool = False                       # real code/content present
    stub_findings: list = field(default_factory=list)
    receipt_found: bool = False
    receipt_passed: bool = False
    receipt_token_present: bool = False
    receipt_current: Optional[bool] = None          # receipt's deliverable still has the sha it was sealed with
    seal_verified: Optional[bool] = None            # None = no verifier available
    receipt_notes: list = field(default_factory=list)

    @property
    def receipt_valid(self) -> bool:
        return (self.receipt_found and self.receipt_passed and self.receipt_token_present
                and self.receipt_current is True and self.seal_verified is True)


@dataclass(frozen=True)
class Entry:
    feature: Feature
    status: Status
    reasons: tuple
    evidence: Evidence
    declared: Optional[Status] = None     # a manual downgrade, if any

    @property
    def supported(self) -> bool:
        return self.status is Status.IMPLEMENTED


# ------------------------------------------------------------------------------------------------ plans
def _rel_path(raw: Any, fid: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise MatrixError(f"{fid}: 'file' must be a non-empty string")
    p = raw.replace("\\", "/")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p) or any(part in ("..", "") for part in p.split("/")):
        raise MatrixError(f"{fid}: deliverable path {raw!r} must be relative and stay inside the project")
    return p


def load_plan_features(plan_paths: Iterable[os.PathLike | str]) -> list[Feature]:
    feats: list[Feature] = []
    seen: set[str] = set()
    for path in plan_paths:
        try:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MatrixError(f"cannot read plan {path}: {exc}") from exc
        items = doc if isinstance(doc, list) else doc.get("tickets") if isinstance(doc, dict) else None
        if isinstance(items, dict):
            items = list(items.values())
        if not isinstance(items, list):
            raise MatrixError(f"plan {path} has no ticket list")
        for t in items:
            if not isinstance(t, dict) or not isinstance(t.get("id"), str) or not t["id"].strip():
                raise MatrixError(f"plan {path}: ticket without an id: {t!r}")
            fid = t["id"]
            if fid in seen:
                raise MatrixError(f"duplicate feature id {fid}")
            seen.add(fid)
            text = f"{t.get('title', '')} {t.get('deliverable', '')}"
            hit = CEILING_WORDS.search(text)
            feats.append(Feature(
                feature_id=fid, name=str(t.get("title", fid)), group=str(t.get("epic") or t.get("group") or "ungrouped"),
                file=_rel_path(t.get("file"), fid), points=int(t.get("points", 0) or 0),
                ceiling=Status.EXPERIMENTAL if hit else Status.IMPLEMENTED,
                ceiling_reason=f"spec says '{hit.group(0).lower()}'" if hit else ""))
    return sorted(feats, key=lambda f: f.feature_id)


# ------------------------------------------------------------------------------------------------ stub detection
_RS_STUB = re.compile(r"\b(?:todo|unimplemented)!\s*\(|panic!\s*\(\s*\"(?:not (?:yet )?implemented|todo)", re.IGNORECASE)
_RS_ITEM = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct|enum|impl|trait|mod)\b", re.MULTILINE)
_JS_STUB = re.compile(r"throw\s+new\s+Error\(\s*['\"`][^'\"`]*(?:not (?:yet )?implemented|todo)", re.IGNORECASE)
_JS_ITEM = re.compile(r"\b(?:function|class|const|let|var|export)\b")
_WH_ITEM = re.compile(r"\b(?:fn|let|var|struct|enum|trait|impl|import|pyimport|match|if|for|while)\b")
_PLACEHOLDER = re.compile(r"\b(?:TODO|TBD|FIXME|lorem ipsum|placeholder|coming soon)\b", re.IGNORECASE)


def _py_findings(text: str) -> tuple[bool, list]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return False, [f"does not parse: {exc.msg} (line {exc.lineno})"]
    findings: list[str] = []
    substantive = 0

    def trivial(body: list) -> bool:
        stmts = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant)
                                         and isinstance(s.value.value, str))]
        if not stmts:
            return True
        if len(stmts) == 1:
            s = stmts[0]
            if isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis):
                return True
            if isinstance(s, ast.Raise) and s.exc is not None:
                name = s.exc.func.id if isinstance(s.exc, ast.Call) and isinstance(s.exc.func, ast.Name) else getattr(s.exc, "id", "")
                return name == "NotImplementedError"
        return False

    def abstract_context(node, parents: list) -> bool:
        decos = {getattr(d, "id", getattr(d, "attr", "")) for d in getattr(node, "decorator_list", [])}
        if decos & {"abstractmethod", "overload"}:
            return True
        return any(isinstance(p, ast.ClassDef) and any(getattr(b, "id", getattr(b, "attr", "")) in ("Protocol", "ABC") for b in p.bases)
                   for p in parents)

    def walk(node, parents):
        nonlocal substantive
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if trivial(child.body):
                    if not abstract_context(child, parents + [node]):
                        findings.append(f"stub function '{child.name}' (line {child.lineno})")
                else:
                    substantive += 1
            walk(child, parents + [node])

    walk(tree, [])
    top = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
           and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    if any(isinstance(n, (ast.Assign, ast.AnnAssign, ast.If, ast.For, ast.While, ast.With, ast.Try)) for n in top):
        substantive += 1
    # a class is substance only through real methods (counted above) or real data fields - never for merely existing
    for n in top:
        if isinstance(n, ast.ClassDef) and any(isinstance(s, (ast.Assign, ast.AnnAssign)) for s in n.body):
            substantive += 1
    if not substantive:
        findings.append("no executable content")
    return substantive > 0, findings


def assess_file(path: Path) -> tuple[bool, list, str]:
    """(substantive, stub findings, kind) for one deliverable."""
    suffix = path.suffix.lower()
    size = path.stat().st_size
    if size == 0:
        return False, ["empty file"], "other"
    if size > MAX_READ_BYTES:   # never judge a truncated read: say so instead of mis-parsing half a file
        return True, [f"too large to scan for stubs ({size} bytes > {MAX_READ_BYTES})"], "oversize"
    text = path.read_bytes().decode("utf-8", errors="replace")
    if suffix == ".py":
        sub, finds = _py_findings(text)
        return sub, finds, "python"
    if suffix == ".rs":
        finds = [f"unfinished macro: {m.group(0)}" for m in _RS_STUB.finditer(text)]
        items = len(_RS_ITEM.findall(text))
        sub = items > len(finds)                      # every stub macro sits inside an item: more items than stubs = real code
        return sub, finds + ([] if sub else ["no real items (fn/struct/enum/impl/trait/mod): only stubs or nothing"]), "rust"
    if suffix in (".js", ".mjs", ".ts"):
        finds = [f"throws 'not implemented': {m.group(0)[:50]}" for m in _JS_STUB.finditer(text)]
        decls = len(re.findall(r"\b(?:function|class)\b|=>", text))
        sub = decls > len(finds) or (not finds and bool(_JS_ITEM.search(text)))
        return sub, finds + ([] if sub else ["no real declarations: only stubs or nothing"]), "javascript"
    if suffix == ".wh":
        sub = bool(_WH_ITEM.search(text))
        return sub, ([] if sub else ["no Whisper statements"]), "whisper"
    if suffix in (".html", ".htm"):
        sub = bool(re.search(r"<\s*(?:html|body|main|div)\b", text, re.IGNORECASE))
        return sub, ([] if sub else ["no document body"]), "html"
    if suffix in (".md", ".txt", ".rst"):
        lines = [l for l in text.splitlines() if l.strip()]
        finds = [f"placeholder text: {m.group(0)}" for m in _PLACEHOLDER.finditer(text)][:3]
        sub = len(text.strip()) >= 400 and len(lines) >= 5
        return sub, finds + ([] if sub else ["document is only a stub (<400 chars or <5 lines)"]), "document"
    sub = len(text.strip()) > 0
    return sub, ([] if sub else ["empty file"]), "other"


# ------------------------------------------------------------------------------------------------ receipts
class ReceiptEvidence:
    """Looks up sealed test receipts (TEST_RECEIPT-<ticket>.json) in a directory."""

    def __init__(self, receipts_dir: Optional[os.PathLike | str], seal_verifier: Optional[Callable[[Path], bool]] = None):
        self.dir = Path(receipts_dir) if receipts_dir else None
        self.seal_verifier = seal_verifier

    def check(self, ticket_id: str, ev: Evidence) -> None:
        if self.dir is None:
            ev.receipt_notes.append("no receipts directory configured")
            return
        path = self.dir / f"TEST_RECEIPT-{ticket_id}.json"
        if not path.is_file():
            ev.receipt_notes.append("no receipt on disk")
            return
        ev.receipt_found = True
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise ValueError("receipt is not an object")
        except (OSError, ValueError) as exc:
            ev.receipt_notes.append(f"receipt unreadable: {exc}")
            return
        if doc.get("ticket_id") != ticket_id:
            ev.receipt_notes.append(f"receipt is for {doc.get('ticket_id')!r}, not {ticket_id!r}")
            return
        ev.receipt_passed = doc.get("passed") is True and doc.get("returncode") == 0
        ev.receipt_token_present = doc.get("token_present") is True
        if not ev.receipt_passed:
            ev.receipt_notes.append("receipt records a failing run")
        if not ev.receipt_token_present:
            ev.receipt_notes.append("receipt lacks the pass token")
        deliv = doc.get("deliverable") if isinstance(doc.get("deliverable"), dict) else {}
        dpath, dsha = deliv.get("path"), deliv.get("sha256")
        if isinstance(dpath, str) and dsha:
            try:
                ev.receipt_current = hashlib.sha256(Path(dpath).read_bytes()).hexdigest() == dsha
            except OSError:
                ev.receipt_current = False
            if not ev.receipt_current:
                ev.receipt_notes.append("receipt is stale: its deliverable changed or vanished since sealing")
        else:
            ev.receipt_current = False
            ev.receipt_notes.append("receipt names no deliverable hash")
        if self.seal_verifier is None:
            ev.receipt_notes.append("no seal verifier available: seal unchecked")
        else:
            try:
                ev.seal_verified = bool(self.seal_verifier(path))
            except Exception as exc:  # noqa: BLE001 - a verifier crash is a failed verification
                ev.seal_verified = False
                ev.receipt_notes.append(f"seal verifier raised {type(exc).__name__}")
            if ev.seal_verified is False:
                ev.receipt_notes.append("seal did not verify")


def default_receipts_dir(root: Path) -> Optional[Path]:
    env = os.environ.get("WHISPER_RECEIPTS_DIR")
    for cand in ([Path(env)] if env else []) + [root.parent / "swarm_agora" / "state" / "test_runner" / "receipts"]:
        if cand.is_dir():
            return cand
    return None


def default_seal_verifier(root: Path) -> Optional[Callable[[Path], bool]]:
    """The swarm runner's offline Ed25519 verifier, if it is installed next to this project; else None."""
    base = Path(os.environ.get("WHISPER_RUNNER_DIR", root.parent / "swarm_agora"))
    try:
        if not (base / "runner_cli.py").is_file():
            return None
        sys.path.insert(0, str(base))
        import runner_cli  # type: ignore

        runner = runner_cli._runner()

        def verify(path: Path) -> bool:
            out = runner.verify_test_receipt(str(path))
            return bool(out.get("ok") and out.get("valid"))

        return verify
    except Exception:  # noqa: BLE001 - discovery must never break the matrix
        return None


# ------------------------------------------------------------------------------------------------ matrix
def derive_status(feature: Feature, ev: Evidence) -> tuple[Status, list]:
    """The ONLY place a status is decided. Pure function of (feature, evidence)."""
    reasons: list[str] = []
    if not ev.file_exists:
        return Status.DEFERRED, ["deliverable not on disk: " + feature.file]
    if not ev.substantive:
        return Status.DEFERRED, ["deliverable is empty or a stub: " + "; ".join(ev.stub_findings or ["no content"])]
    status = Status.IMPLEMENTED
    if ev.stub_findings:
        status = Status.EXPERIMENTAL
        reasons.append("partly stubbed: " + "; ".join(ev.stub_findings[:3]))
    if not ev.receipt_valid:
        status = Status.EXPERIMENTAL
        reasons.append("no verified passing receipt" + (": " + "; ".join(ev.receipt_notes) if ev.receipt_notes else ""))
    if feature.ceiling.rank < status.rank:
        status = feature.ceiling
        reasons.append(f"capped by spec: {feature.ceiling_reason}")
    if status is Status.IMPLEMENTED:
        reasons.append("real deliverable + current, seal-verified passing receipt")
    return status, reasons


class CompatMatrix:
    def __init__(self, entries: Sequence[Entry], root: Path):
        self.entries = list(entries)
        self.root = root
        self._by_id = {e.feature.feature_id: e for e in self.entries}

    @classmethod
    def build(cls, root: os.PathLike | str, plans: Optional[Iterable[os.PathLike | str]] = None, *,
              receipts_dir: Optional[os.PathLike | str] = None, seal_verifier: Optional[Callable[[Path], bool]] = None,
              declarations: Optional[Mapping[str, tuple]] = None) -> "CompatMatrix":
        rootp = Path(root).resolve()
        plan_files = list(plans) if plans is not None else sorted((rootp / "plans").glob("*.json"))
        feats = load_plan_features(plan_files)
        if not feats:
            raise MatrixError("no features found in the plans")
        receipts = ReceiptEvidence(receipts_dir, seal_verifier)
        declarations = dict(declarations or {})
        unknown = set(declarations) - {f.feature_id for f in feats}
        if unknown:
            raise MatrixError(f"declarations for unknown features: {sorted(unknown)}")
        entries = []
        for f in feats:
            ev = Evidence()
            target = (rootp / f.file)
            try:
                inside = target.resolve().is_relative_to(rootp)
            except OSError:
                inside = False
            if inside and target.is_file():
                ev.file_exists = True
                data = target.read_bytes()
                ev.bytes, ev.sha256 = len(data), hashlib.sha256(data).hexdigest()
                ev.substantive, ev.stub_findings, ev.kind = assess_file(target)
                if ev.substantive:                   # a stub/empty file can never be promoted, so its receipt is irrelevant
                    receipts.check(f.feature_id, ev)
            status, reasons = derive_status(f, ev)
            declared = None
            if f.feature_id in declarations:
                want, why = declarations[f.feature_id]
                want = Status(want)
                if want.rank > status.rank:
                    raise MatrixError(f"{f.feature_id}: cannot declare '{want.value}' - the evidence only supports '{status.value}' "
                                      f"({'; '.join(reasons)}). Declarations may only lower a status.")
                if want.rank < status.rank:
                    status, declared = want, want
                    reasons = reasons + [f"declared {want.value}: {why}"]
            entries.append(Entry(f, status, tuple(reasons), ev, declared))
        return cls(entries, rootp)

    # -- queries ------------------------------------------------------------------------------------------------
    def get(self, feature_id: str) -> Entry:
        try:
            return self._by_id[feature_id]
        except KeyError:
            raise MatrixError(f"unknown feature {feature_id!r}") from None

    def by_status(self, status: Status) -> list[Entry]:
        return [e for e in self.entries if e.status is status]

    def supported(self) -> list[str]:
        return [e.feature.feature_id for e in self.entries if e.supported]

    def summary(self) -> dict:
        counts = {s.value: len(self.by_status(s)) for s in Status}
        groups: dict[str, dict] = {}
        for e in self.entries:
            g = groups.setdefault(e.feature.group, {s.value: 0 for s in Status})
            g[e.status.value] += 1
        total = len(self.entries)
        return {"total": total, **counts, "implemented_pct": round(100.0 * counts["implemented"] / total, 1), "groups": groups}

    # -- serialisation ---------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "summary": self.summary(), "features": [
            {"id": e.feature.feature_id, "name": e.feature.name, "group": e.feature.group, "file": e.feature.file,
             "points": e.feature.points, "status": e.status.value, "ceiling": e.feature.ceiling.value, "reasons": list(e.reasons),
             "evidence": {"file_exists": e.evidence.file_exists, "bytes": e.evidence.bytes, "sha256": e.evidence.sha256,
                          "kind": e.evidence.kind, "substantive": e.evidence.substantive, "stub_findings": list(e.evidence.stub_findings),
                          "receipt_valid": e.evidence.receipt_valid, "receipt_notes": list(e.evidence.receipt_notes)}}
            for e in self.entries]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    def to_markdown(self) -> str:
        s = self.summary()
        out = ["# Whisper feature compatibility matrix", "",
               f"{s['implemented']} implemented / {s['experimental']} experimental / {s['deferred']} deferred of {s['total']} features "
               f"({s['implemented_pct']}% implemented). Statuses are computed from on-disk evidence, never declared.", "",
               "| Feature | Name | Status | Why |", "|---|---|---|---|"]
        for e in self.entries:
            out.append(f"| {e.feature.feature_id} | {e.feature.name} | **{e.status.value}** | {e.reasons[0] if e.reasons else ''} |")
        return "\n".join(out) + "\n"


def validate_document(doc: Any) -> list:
    """Structural problems in a matrix document (empty list = well-formed)."""
    problems: list[str] = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA!r}"]
    feats = doc.get("features")
    if not isinstance(feats, list) or not feats:
        return ["'features' must be a non-empty list"]
    seen: set = set()
    for i, f in enumerate(feats):
        if not isinstance(f, dict):
            problems.append(f"features[{i}] is not an object")
            continue
        for key in ("id", "name", "group", "file", "status", "ceiling", "reasons", "evidence"):
            if key not in f:
                problems.append(f"features[{i}] missing {key!r}")
        if f.get("status") not in {s.value for s in Status}:
            problems.append(f"features[{i}] has invalid status {f.get('status')!r}")
        if f.get("id") in seen:
            problems.append(f"duplicate id {f.get('id')}")
        seen.add(f.get("id"))
    return problems


def verify_document(doc: Mapping, matrix: CompatMatrix) -> list:
    """Compare a stored matrix with freshly derived evidence; list every entry claiming MORE than it can back up."""
    problems = validate_document(dict(doc))
    if problems:
        return problems
    for f in doc["features"]:
        try:
            real = matrix.get(f["id"])
        except MatrixError:
            problems.append(f"{f['id']}: not part of this project's plan")
            continue
        claimed = Status(f["status"])
        if claimed.rank > real.status.rank:
            problems.append(f"{f['id']}: claims '{claimed.value}' but the evidence supports only '{real.status.value}' ({real.reasons[0]})")
    missing = {e.feature.feature_id for e in matrix.entries} - {f["id"] for f in doc["features"]}
    if missing:
        problems.append(f"document omits {len(missing)} planned features (e.g. {sorted(missing)[:3]})")
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="compat_matrix", description="Print or export the Whisper feature compatibility matrix.")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--json", metavar="PATH", help="write the matrix as JSON")
    ap.add_argument("--markdown", metavar="PATH", help="write the matrix as Markdown")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    m = CompatMatrix.build(root, receipts_dir=default_receipts_dir(root), seal_verifier=default_seal_verifier(root))
    if args.json:
        Path(args.json).write_text(m.to_json(), encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(m.to_markdown(), encoding="utf-8")
    s = m.summary()
    print(f"Whisper compatibility matrix: {s['implemented']} implemented, {s['experimental']} experimental, "
          f"{s['deferred']} deferred of {s['total']} ({s['implemented_pct']}% implemented)")
    for g, c in sorted(s["groups"].items()):
        print(f"  {g}: {c['implemented']} / {c['experimental']} / {c['deferred']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
