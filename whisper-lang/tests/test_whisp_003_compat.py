"""WHISP-003 acceptance: the compatibility matrix is honest - no unimplemented feature is ever marked supported.

Three layers of proof:
  1. an exhaustive truth table (file state x receipt state x spec ceiling = 80 combinations) checked against an
     independent oracle written here - 'implemented' must hold in EXACTLY the combinations that earn it;
  2. adversarial inputs: doctored matrix documents, path traversal in plans, stale/forged/failing receipts,
     manual overrides that try to claim more than the evidence;
  3. the real repository: every feature the real matrix calls implemented is re-verified from scratch with the
     real Ed25519 receipt verifier, and every missing/empty deliverable is deferred.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.compat_matrix import (  # noqa: E402
    CompatMatrix, MatrixError, Status, assess_file, default_receipts_dir, default_seal_verifier, load_plan_features,
    validate_document, verify_document)

REAL_CODE = '''"""real module"""
import math


def area(r):
    return math.pi * r * r


class Shape:
    def __init__(self, n):
        self.n = n

    def sides(self):
        return self.n * 2
'''
STUBS = {  # extension -> a deliverable that must NOT count as implemented
    "py_empty": ("py", ""),
    "py_pass": ("py", '"""x"""\n\ndef f():\n    pass\n\n\nclass A:\n    def g(self):\n        ...\n'),
    "py_notimpl": ("py", 'def f():\n    raise NotImplementedError("later")\n'),
    "py_docstring_only": ("py", '"""just a docstring"""\n'),
    "py_syntax_error": ("py", "def f(:\n"),
    "rs_todo": ("rs", "pub fn compile() { todo!() }\n"),
    "rs_empty_mod": ("rs", "// nothing here\n"),
    "js_throw": ("js", "export function run() { throw new Error('not implemented'); }\n"),
    "md_stub": ("md", "# Spec\nTODO\n"),
    "wh_empty": ("wh", "# comment only\n"),
    "html_empty": ("html", "<!-- soon -->"),
}
REAL = {
    "py": ("py", REAL_CODE),
    "rs": ("rs", "pub fn compile(x: u32) -> u32 { x + 1 }\npub struct Vm { pub pc: usize }\n"),
    "js": ("js", "export function run(a) { return a * 2; }\nexport class Panel {}\n"),
    "md": ("md", "# Whisper spec\n\n" + "\n".join(f"Section {i}: the language defines rule number {i} precisely." for i in range(12)) + "\n"),
    "wh": ("wh", "fn main():\n    let x = 1\n    print(x)\n"),
    "html": ("html", "<html><body><div id='app'>ready</div></body></html>"),
}


# ------------------------------------------------------------------------------------------------ fixtures
def write_plan(root: Path, features: list, name="plan.json"):
    (root / "plans").mkdir(parents=True, exist_ok=True)
    p = root / "plans" / name
    p.write_text(json.dumps([{"id": fid, "epic": "Group T", "points": 330, "title": title, "file": f, "deliverable": deliv, "acceptance": "x"}
                             for fid, f, title, deliv in features]), encoding="utf-8")
    return p


def write_receipt(rdir: Path, ticket: str, target: Path, **over):
    rdir.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "TEST_RECEIPT/v1", "ticket_id": ticket, "passed": True, "returncode": 0, "token_present": True,
           "deliverable": {"path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, "seal": {"x": 1}}
    doc.update(over)
    (rdir / f"TEST_RECEIPT-{ticket}.json").write_text(json.dumps(doc), encoding="utf-8")


RECEIPT_STATES = ["none", "valid", "failing", "no_token", "stale", "wrong_ticket", "corrupt_json", "seal_bad"]


def apply_receipt(state: str, rdir: Path, ticket: str, deliverable: Path):
    if state == "none":
        return
    if state == "valid":
        write_receipt(rdir, ticket, deliverable)
    elif state == "failing":
        write_receipt(rdir, ticket, deliverable, passed=False, returncode=1)
    elif state == "no_token":
        write_receipt(rdir, ticket, deliverable, token_present=False)
    elif state == "stale":
        write_receipt(rdir, ticket, deliverable, deliverable={"path": str(deliverable), "sha256": "0" * 64})
    elif state == "wrong_ticket":
        write_receipt(rdir, ticket, deliverable, ticket_id="WHISP-999")
    elif state == "corrupt_json":
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"TEST_RECEIPT-{ticket}.json").write_text("{not json", encoding="utf-8")
    elif state == "seal_bad":
        write_receipt(rdir, ticket, deliverable)


def seal_verifier_for(bad_ids):
    def verify(path: Path) -> bool:
        return not any(b in path.name for b in bad_ids)
    return verify


# ------------------------------------------------------------------------------------------------ 1. truth table
def oracle(file_state: str, receipt: str, alpha: bool, partial: bool) -> Status:
    """Independent statement of the honesty rules."""
    if file_state in ("missing",) or file_state in STUBS:
        return Status.DEFERRED
    status = Status.IMPLEMENTED
    if partial or receipt != "valid":
        status = Status.EXPERIMENTAL
    if alpha and status is Status.IMPLEMENTED:
        status = Status.EXPERIMENTAL
    return status


def test_exhaustive_truth_table_implemented_exactly_when_earned(tmp_path):
    root, rdir = tmp_path / "proj", tmp_path / "receipts"
    feats, cases = [], {}
    i = 0
    file_states = ["missing"] + sorted(STUBS) + [f"real_{k}" for k in REAL] + ["partial_py"]
    for fs in file_states:
        for rs in RECEIPT_STATES:
            for alpha in (False, True):
                i += 1
                fid = f"T-{i:03d}"
                if fs == "missing":
                    rel = f"src/{fid}.py"
                elif fs in STUBS:
                    ext, body = STUBS[fs]
                    rel = f"src/{fid}.{ext}"
                    (root / "src").mkdir(parents=True, exist_ok=True)
                    (root / rel).write_text(body, encoding="utf-8")
                elif fs == "partial_py":
                    rel = f"src/{fid}.py"
                    (root / "src").mkdir(parents=True, exist_ok=True)
                    (root / rel).write_text(REAL_CODE + "\n\ndef later():\n    raise NotImplementedError\n", encoding="utf-8")
                else:
                    ext, body = REAL[fs.split("_", 1)[1]]
                    rel = f"src/{fid}.{ext}"
                    (root / "src").mkdir(parents=True, exist_ok=True)
                    (root / rel).write_text(body, encoding="utf-8")
                if (root / rel).exists():
                    apply_receipt(rs, rdir, fid, root / rel)
                title = "Thing (alpha subset)" if alpha else "Thing"
                feats.append((fid, rel, title, "does a thing"))
                cases[fid] = (fs, rs, alpha)
    write_plan(root, feats)
    bad = [fid for fid, (fs, rs, a) in cases.items() if rs == "seal_bad"]
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=seal_verifier_for([f"-{b}." for b in bad]))
    assert len(m.entries) == len(cases) == len(file_states) * 8 * 2
    wrong, promoted = [], 0
    for e in m.entries:
        fs, rs, alpha = cases[e.feature.feature_id]
        rs_eff = "bad" if rs == "seal_bad" else rs
        expect = oracle(fs, "valid" if rs == "valid" else rs_eff, alpha, partial=(fs == "partial_py"))
        if e.status is not expect:
            wrong.append((e.feature.feature_id, fs, rs, alpha, e.status.value, expect.value, e.reasons))
        promoted += e.status is Status.IMPLEMENTED
        # THE acceptance property, restated directly: a supported feature always has real code + a verified receipt
        if e.supported:
            assert e.evidence.file_exists and e.evidence.substantive and not e.evidence.stub_findings and e.evidence.receipt_valid
            assert e.feature.ceiling is Status.IMPLEMENTED
    assert not wrong, f"{len(wrong)} wrong statuses, first: {wrong[:2]}"
    assert promoted == len(REAL), "exactly one combination per real file kind (valid receipt, no ceiling) may be implemented"
    s = m.summary()
    assert s["implemented"] + s["experimental"] + s["deferred"] == s["total"] == len(cases)


def test_every_stub_kind_is_detected_on_its_own(tmp_path):
    for name, (ext, body) in STUBS.items():
        p = tmp_path / f"{name}.{ext}"
        p.write_text(body, encoding="utf-8")
        sub, finds, kind = assess_file(p)
        assert not sub or finds, f"{name} was judged fully real"
    for name, (ext, body) in REAL.items():
        p = tmp_path / f"real.{ext}"
        p.write_text(body, encoding="utf-8")
        assert assess_file(p)[:2] == (True, []), name


def test_abstract_and_protocol_methods_are_not_stubs(tmp_path):
    p = tmp_path / "iface.py"
    p.write_text("from abc import ABC, abstractmethod\nfrom typing import Protocol\n\n\nclass Base(ABC):\n    @abstractmethod\n"
                 "    def run(self):\n        ...\n\n\nclass P(Protocol):\n    def go(self) -> int: ...\n\n\ndef real():\n    return 1\n", encoding="utf-8")
    assert assess_file(p)[:2] == (True, [])


def test_oversized_files_are_flagged_not_misjudged(tmp_path):
    p = tmp_path / "big.py"
    with open(p, "wb") as f:
        f.write(b"x = 1\n" * (3 * 1024 * 1024))     # ~18 MB of valid Python
    sub, finds, kind = assess_file(p)
    assert sub and kind == "oversize" and "too large" in finds[0]


# ------------------------------------------------------------------------------------------------ 2. adversarial inputs
def small_project(tmp_path):
    root, rdir = tmp_path / "proj", tmp_path / "receipts"
    (root / "src").mkdir(parents=True)
    (root / "src/a.py").write_text(REAL_CODE, encoding="utf-8")
    (root / "src/b.py").write_text(REAL_CODE, encoding="utf-8")
    write_plan(root, [("F-1", "src/a.py", "Lexer", "x"), ("F-2", "src/b.py", "Parser", "x"), ("F-3", "src/none.py", "Emitter", "x")])
    write_receipt(rdir, "F-1", root / "src/a.py")
    return root, rdir


def test_declarations_can_only_lower_a_status(tmp_path):
    root, rdir = small_project(tmp_path)
    ok = lambda p: True  # noqa: E731
    base = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok)
    assert [e.status.value for e in base.entries] == ["implemented", "experimental", "deferred"]
    lowered = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok, declarations={"F-1": ("experimental", "flaky on Windows")})
    e = lowered.get("F-1")
    assert e.status is Status.EXPERIMENTAL and e.declared is Status.EXPERIMENTAL and "flaky on Windows" in e.reasons[-1]
    with pytest.raises(MatrixError, match="may only lower"):
        CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok, declarations={"F-2": ("implemented", "trust me")})
    with pytest.raises(MatrixError, match="may only lower"):
        CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok, declarations={"F-3": ("experimental", "almost")})
    with pytest.raises(MatrixError, match="unknown features"):
        CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok, declarations={"F-99": ("deferred", "x")})
    with pytest.raises(ValueError):
        CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok, declarations={"F-1": ("shipping", "x")})


def test_without_a_seal_verifier_nothing_can_be_implemented(tmp_path):
    root, rdir = small_project(tmp_path)
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=None)
    assert m.supported() == [] and "seal unchecked" in " ".join(m.get("F-1").reasons)
    m2 = CompatMatrix.build(root, receipts_dir=None, seal_verifier=lambda p: True)
    assert m2.supported() == []


def test_a_crashing_seal_verifier_is_a_failed_verification(tmp_path):
    root, rdir = small_project(tmp_path)

    def boom(path):
        raise RuntimeError("no crypto")

    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=boom)
    assert m.supported() == [] and m.get("F-1").evidence.seal_verified is False


def test_editing_a_deliverable_after_sealing_invalidates_its_receipt(tmp_path):
    root, rdir = small_project(tmp_path)
    ok = lambda p: True  # noqa: E731
    assert CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok).supported() == ["F-1"]
    (root / "src/a.py").write_text(REAL_CODE + "\n# tampered after the receipt was sealed\n", encoding="utf-8")
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=ok)
    assert m.supported() == [] and "stale" in " ".join(m.get("F-1").reasons)


def test_doctored_matrix_documents_are_caught(tmp_path):
    root, rdir = small_project(tmp_path)
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=lambda p: True)
    doc = m.to_dict()
    assert validate_document(doc) == [] and verify_document(doc, m) == []
    lie = json.loads(json.dumps(doc))
    for f in lie["features"]:
        f["status"] = "implemented"
    problems = verify_document(lie, m)
    assert len(problems) == 2 and all("claims 'implemented'" in p for p in problems)      # F-2 and F-3 lie; F-1 is honest
    understated = json.loads(json.dumps(doc))
    understated["features"][0]["status"] = "deferred"
    assert verify_document(understated, m) == [], "claiming LESS than the evidence is allowed"
    dropped = json.loads(json.dumps(doc))
    dropped["features"].pop()
    assert any("omits" in p for p in verify_document(dropped, m))
    alien = json.loads(json.dumps(doc))
    alien["features"].append(dict(alien["features"][0], id="F-404"))
    assert any("not part of this project" in p for p in verify_document(alien, m))
    for broken, needle in ((None, "schema"), ({"schema": "nope"}, "schema"), ({"schema": doc["schema"], "features": []}, "non-empty"),
                           ({"schema": doc["schema"], "features": [{"id": "x", "status": "shipped"}]}, "invalid status")):
        assert any(needle in p for p in validate_document(broken)), broken


def test_plans_with_hostile_or_broken_content_are_rejected(tmp_path):
    def plan(items):
        p = tmp_path / "p.json"
        p.write_text(json.dumps(items), encoding="utf-8")
        return p

    base = {"id": "X-1", "title": "t", "epic": "g", "points": 1}
    for bad_file in ("../outside.py", "/etc/passwd", "C:/Windows/x.py", "C:\\Windows\\x.py", "a//b.py", "", "src/../../x.py", None, 5):
        with pytest.raises(MatrixError):
            load_plan_features([plan([dict(base, file=bad_file)])])
    with pytest.raises(MatrixError, match="duplicate"):
        load_plan_features([plan([dict(base, file="a.py"), dict(base, file="b.py")])])
    with pytest.raises(MatrixError):
        load_plan_features([plan([{"title": "no id", "file": "a.py"}])])
    with pytest.raises(MatrixError):
        load_plan_features([tmp_path / "missing.json"])
    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(MatrixError):
        load_plan_features([tmp_path / "bad.json"])
    with pytest.raises(MatrixError):
        load_plan_features([plan({"no": "tickets"})])
    assert len(load_plan_features([plan({"tickets": {"a": dict(base, file="a.py")}})])) == 1     # dict-of-tickets form
    empty_root = tmp_path / "empty"
    (empty_root / "plans").mkdir(parents=True)
    with pytest.raises(MatrixError, match="no features"):
        CompatMatrix.build(empty_root, plans=[])


def test_a_symlink_that_escapes_the_project_is_not_evidence(tmp_path):
    root, rdir = small_project(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.py").write_text(REAL_CODE, encoding="utf-8")
    link = root / "linked"
    if os.name == "nt":      # a directory junction needs no privileges (a file symlink does)
        made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside_dir)], capture_output=True, text=True).returncode == 0
    else:
        try:
            os.symlink(outside_dir, link, target_is_directory=True)
            made = True
        except OSError:
            made = False
    assert made, "could not create the escaping link; the escape check would be untested"
    assert (link / "secret.py").is_file()                       # the link really leads to a real, substantive file...
    write_plan(root, [("F-1", "src/a.py", "Lexer", "x"), ("F-3", "linked/secret.py", "Emitter", "x")])
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=lambda p: True)
    assert m.get("F-3").status is Status.DEFERRED               # ...yet it is outside the project, so it is not evidence
    assert "not on disk" in m.get("F-3").reasons[0]


def test_ceiling_words_cap_a_feature_no_matter_how_good_the_evidence(tmp_path):
    root, rdir = tmp_path / "proj", tmp_path / "receipts"
    (root / "src").mkdir(parents=True)
    feats = []
    for i, word in enumerate(["alpha", "Experimental", "subset", "preview", "beta", "prototype", "plain"]):
        (root / f"src/f{i}.py").write_text(REAL_CODE, encoding="utf-8")
        write_receipt(rdir, f"C-{i}", root / f"src/f{i}.py")
        feats.append((f"C-{i}", f"src/f{i}.py", f"Backend ({word})" if word != "plain" else "Backend", "x"))
    write_plan(root, feats)
    m = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=lambda p: True)
    assert [e.status.value for e in m.entries] == ["experimental"] * 6 + ["implemented"]
    assert "capped by spec" in m.get("C-0").reasons[-1]


def test_serialisation_is_deterministic_and_round_trips(tmp_path):
    root, rdir = small_project(tmp_path)
    a = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=lambda p: True)
    b = CompatMatrix.build(root, receipts_dir=rdir, seal_verifier=lambda p: True)
    assert a.to_json() == b.to_json() and a.to_markdown() == b.to_markdown()
    doc = json.loads(a.to_json())
    assert doc["schema"].startswith("whisper-compat-matrix/") and [f["id"] for f in doc["features"]] == ["F-1", "F-2", "F-3"]
    assert doc["summary"] == {"total": 3, "implemented": 1, "experimental": 1, "deferred": 1, "implemented_pct": 33.3, "groups": doc["summary"]["groups"]}
    md = a.to_markdown()
    assert "1 implemented / 1 experimental / 1 deferred of 3" in md and md.count("| F-") == 3
    with pytest.raises(MatrixError):
        a.get("nope")


# ------------------------------------------------------------------------------------------------ 3. the real repository
@pytest.fixture(scope="module")
def real():
    verifier = default_seal_verifier(ROOT)
    rdir = default_receipts_dir(ROOT)
    return CompatMatrix.build(ROOT, receipts_dir=rdir, seal_verifier=verifier), verifier, rdir


def test_real_plans_cover_all_175_features_exactly_once(real):
    m, _, _ = real
    ids = [e.feature.feature_id for e in m.entries]
    assert ids == [f"WHISP-{i:03d}" for i in range(1, 176)]
    assert len({e.feature.file for e in m.entries}) >= 170 and all(not e.feature.file.startswith(("/", "..")) for e in m.entries)
    groups = {e.feature.group.split(" — ")[0] for e in m.entries}
    assert groups == {f"Group {c}" for c in "ABCDEFG"}


def test_real_matrix_never_marks_a_missing_empty_or_stub_deliverable_as_supported(real):
    m, _, _ = real
    for e in m.entries:
        target = ROOT / e.feature.file
        if not target.is_file() or target.stat().st_size == 0:
            assert e.status is Status.DEFERRED, f"{e.feature.feature_id} has no deliverable but is {e.status.value}"
        if e.supported:
            sub, finds, _ = assess_file(target)
            assert sub and not finds, f"{e.feature.feature_id} is supported but its deliverable is a stub: {finds}"
    s = m.summary()
    print(f"\n     real matrix: {s['implemented']} implemented / {s['experimental']} experimental / {s['deferred']} deferred of {s['total']}")


def test_every_real_implemented_feature_is_reverified_from_scratch(real):
    m, verifier, rdir = real
    if verifier is None or rdir is None:
        pytest.skip("swarm receipts/verifier not available: nothing can be implemented, which test_exhaustive covers")
    for fid in m.supported():
        receipt = rdir / f"TEST_RECEIPT-{fid}.json"
        assert receipt.is_file(), fid
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert doc["ticket_id"] == fid and doc["passed"] is True and doc["token_present"] is True
        assert hashlib.sha256(Path(doc["deliverable"]["path"]).read_bytes()).hexdigest() == doc["deliverable"]["sha256"], f"{fid} receipt is stale"
        assert verifier(receipt), f"{fid}: Ed25519 seal does not verify"
        assert (ROOT / m.get(fid).feature.file).is_file()


def test_real_matrix_document_passes_its_own_audit_and_a_forged_one_fails(real):
    m, _, _ = real
    doc = m.to_dict()
    assert validate_document(doc) == [] and verify_document(doc, m) == []
    forged = json.loads(json.dumps(doc))
    victim = next(f for f in forged["features"] if f["status"] != "implemented")
    victim["status"] = "implemented"
    assert any(victim["id"] in p for p in verify_document(forged, m))


def test_matrix_is_identical_across_processes_and_hash_seeds():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from whisper_lang.compat_matrix import CompatMatrix; "
            "print(CompatMatrix.build(sys.argv[1], receipts_dir=None).to_json(), end='')")
    outs = set()
    for seed in ("0", "7", "random"):
        r = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONHASHSEED=seed))
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout)
    assert len(outs) == 1


def test_command_line_prints_a_summary_and_writes_exports(tmp_path):
    js, md = tmp_path / "m.json", tmp_path / "m.md"
    r = subprocess.run([sys.executable, str(ROOT / "whisper_lang" / "compat_matrix.py"), "--json", str(js), "--markdown", str(md)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "of 175" in r.stdout, r.stderr
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert validate_document(doc) == [] and len(doc["features"]) == 175
    assert md.read_text(encoding="utf-8").startswith("# Whisper feature compatibility matrix")


def test_building_the_full_matrix_is_fast(real):
    import time

    t0 = time.perf_counter()
    CompatMatrix.build(ROOT, receipts_dir=None)
    assert time.perf_counter() - t0 < 10


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-s"])
    if rc == 0:
        print("PASS: no unimplemented feature is marked supported - truth table, adversarial inputs, real-repo re-verification")
        print("WHISP-003 PASS: feature compatibility matrix")
    raise SystemExit(rc)
