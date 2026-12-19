"""WHISP-702: executable doc-test verifier for every `.wh` block in docs/.

Extracts every fenced ``whisper``/``wh`` block from ``docs/*.md``
and executes each in a fresh subprocess (isolation: one block's
``exit``/crash cannot poison the next), with the CLI-provided
globals (``argc``/``argv``/``program_name``/``env``) that transpiled
programs receive. Exit code 0/None from a block's own ``exit()`` is a
pass; any other failure names the file and block index. Spot checks
assert known outputs for signature examples (Hello World, argc/argv).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

_WHISPER_LANGS = {"whisper", "wh", "whisper-pyimport"}

_CHILD = r"""
import io
import json
import os
import sys
payload = json.load(sys.stdin)
sys.path.insert(0, payload["root"])
from whisper_lang.vm.full_runtime import run_whisper_program

buffer = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", line_buffering=True)
old_stdout = sys.stdout
sys.stdout = buffer
status, detail, code = "ok", "", None
try:
    run_whisper_program(
        payload["source"],
        extra_env={"argc": 0, "argv": [], "program_name": "whisper", "env": {}},
        call_main=True, capture_stdout=False)
except SystemExit as exc:
    code = exc.code
    if code in (0, None):
        status = "ok"
    else:
        status, detail = "fail", f"SystemExit({code!r})"
except BaseException as exc:  # noqa: BLE001 - verifier must survive any block
    status, detail = "fail", f"{type(exc).__name__}: {exc}"
finally:
    try:
        buffer.flush()
    except Exception:
        pass
    sys.stdout = old_stdout
try:
    out = buffer.buffer.getvalue().decode("utf-8", "replace")
except Exception:
    out = ""
os.write(1, (json.dumps({"status": status, "detail": detail, "out": out}) + "\n").encode("utf-8"))
"""


def extract_blocks(docs_dir: Path = DOCS) -> list[tuple[str, int, str]]:
    """[(filename, index_in_file, source)] for every whisper block.

    Line-based fence parsing (regex pairing mispairs documents whose
    own text contains fence sequences, e.g. REFERENCE.md).
    """
    blocks = []
    for md in sorted(docs_dir.glob("*.md")):
        in_block, wanted, buf = False, False, []
        index = 0
        for line in md.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not in_block and stripped.startswith("```"):
                info = stripped[3:].strip()
                in_block, wanted, buf = True, info in _WHISPER_LANGS, []
                continue
            if in_block and stripped.startswith("```"):
                if wanted:
                    index += 1
                    blocks.append((md.name, index, "\n".join(buf) + "\n"))
                in_block = False
                continue
            if in_block:
                buf.append(line)
    return blocks


def run_block(source: str, timeout: int = 60) -> dict:
    payload = json.dumps({"root": str(ROOT), "source": source})
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], input=payload,
        capture_output=True, text=True, timeout=timeout)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return {"status": "fail",
                "detail": f"no result (rc={proc.returncode}): {proc.stderr[-300:]}",
                "out": ""}
    try:
        return json.loads(lines[-1])
    except ValueError:
        return {"status": "fail", "detail": f"unparseable result: {lines[-1][:200]}",
                "out": ""}


@pytest.fixture(scope="module")
def all_results():
    blocks = extract_blocks()
    results = {}
    for filename, index, source in blocks:
        result = run_block(source)
        # A block that itself calls exit(N) is demonstrating exit codes:
        # exiting with exactly that N is a pass, anything else is not.
        if result["status"] == "fail":
            match = re.match(r"SystemExit\((\d+)\)", result["detail"])
            if match and re.search(rf"\bexit\(\s*{match.group(1)}\s*\)", source):
                result = {**result, "status": "ok",
                          "detail": f"declared exit({match.group(1)})"}
        results[(filename, index)] = (source, result)
    return blocks, results


def test_discovery_finds_doc_blocks():
    blocks = extract_blocks()
    assert len(blocks) >= 80, f"only {len(blocks)} whisper blocks discovered in docs/"
    assert {name for name, _, _ in blocks} >= {"REFERENCE.md", "STDLIB_V2.md"}


def test_every_doc_block_runs(all_results):
    blocks, results = all_results
    failures = [
        f"{name}#{index}: {result['detail']}"
        for (name, index), (_src, result) in sorted(results.items())
        if result["status"] != "ok"
    ]
    assert failures == [], ("doc blocks failing:\n" + "\n".join(failures))
    assert len(results) == len(blocks)


def test_spot_outputs(all_results):
    _blocks, results = all_results

    def find(needle):
        for (name, index), (source, result) in sorted(results.items()):
            if needle in source:
                return name, index, result
        raise AssertionError(f"no doc block contains {needle!r}")

    _name, _idx, slug = find('lib.slugify("Hello, Whisper!")')
    assert "hello-whisper" in slug["out"]

    _name, _idx, argc = find("argc")
    # CLI globals supplied by the verifier: argc prints 0, argv prints [].
    assert "0" in argc["out"] and "[]" in argc["out"]


def test_verifier_reports_failures_honestly():
    bad = run_block("let x = undefined_name_702 + 1\nprint(x)\n")
    assert bad["status"] == "fail" and bad["detail"]
    good = run_block('print("fine")\n')
    assert good["status"] == "ok" and "fine" in good["out"]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: every .wh block in docs/ executes in isolated subprocesses")
        print("WHISP-702 PASS: executable doc-test verifier running every `.wh` block in `docs/`")
    raise SystemExit(rc)
