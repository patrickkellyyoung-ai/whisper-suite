# ATLAS-171: atlas CLI tests (discover/inspect/register/unregister/list).
#
# Acceptance: commands manage model references without loading weights and
# original files remain untouched - proven by hashing every golden fixture
# file before/after the whole command sequence (registry lives in a temp
# DB). Commands are driven in-process through atlas.cli.main.main().
#
# Run: python tests/test_cli_atlas171.py
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cli.main import main  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
MODEL_FILE = FIXTURE / "single_safetensors" / "model.safetensors"
GGUF_FILE = FIXTURE / "model_f32.gguf"


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = main(argv)
        except SystemExit as exc:  # argparse --help / bad usage raises here
            rc = int(exc.code or 0)
    return rc, out.getvalue(), err.getvalue()


def tree_hashes(root: Path) -> dict[str, str]:
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            result[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def test_full_command_flow_leaves_files_untouched():
    before = tree_hashes(FIXTURE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db = str(Path(td) / "cli.db")

        # discover (JSON) over the golden fixture root
        rc, out, _ = run_cli(["--db", db, "discover", "--json", str(FIXTURE)])
        assert rc == 0, out
        found = json.loads(out)
        paths = {f["path"] for f in found}
        formats = {Path(f["path"]).name: f["format"] for f in found}
        assert any(p.endswith("model_f32.gguf") for p in paths), paths
        assert formats.get("single_safetensors") == "safetensors", formats
        assert formats.get("model_f32.gguf") == "gguf", formats
        assert all(f["size_bytes"] > 0 for f in found)

        rc, out, _ = run_cli(["--db", db, "discover", str(GGUF_FILE)])
        assert rc == 0 and "gguf" in out and "model_f32.gguf" in out

        rc, _, err = run_cli(["--db", db, "discover", str(FIXTURE / "missing")])
        assert rc == 1 and "does not exist" in err

        # inspect by path (header only, JSON) - GGUF and safetensors
        rc, out, _ = run_cli(["--db", db, "inspect", str(GGUF_FILE)])
        assert rc == 0, out
        info = json.loads(out)
        assert info["format"] == "GGUF" and info["arch"] == "llama"
        assert info["layers"] == 2 and info["d_model"] == 64 and info["tensor_count"] == 21

        rc, out, _ = run_cli(["--db", db, "inspect", str(MODEL_FILE)])
        assert rc == 0
        info = json.loads(out)
        assert info["format"] == "SAFETENSORS" and info["tensor_count"] == 21

        rc, _, err = run_cli(["--db", db, "inspect", str(FIXTURE / "nope.gguf")])
        assert rc == 1 and "no such model" in err

        # register (JSON + human), list, inspect-by-alias, unregister
        rc, out, _ = run_cli(["--db", db, "register", "--json",
                              str(FIXTURE / "single_safetensors"), "--alias", "golden-llama"])
        assert rc == 0, out
        reg = json.loads(out)
        assert reg["alias"] == "golden-llama" and reg["model_id"].startswith("mdl_")
        assert reg["total_bytes"] > 0

        rc, out, _ = run_cli(["--db", db, "list", "--json"])
        assert rc == 0 and [m["alias"] for m in json.loads(out)] == ["golden-llama"]

        # Re-registering the same canonical path fails cleanly (no traceback).
        rc, _, err = run_cli(["--db", db, "register",
                              str(FIXTURE / "single_safetensors"), "--alias", "dup"])
        assert rc == 1 and "registration failed" in err, err

        rc, out, _ = run_cli(["--db", db, "inspect", "golden-llama"])
        assert rc == 0, out
        info = json.loads(out)
        assert info["alias"] == "golden-llama" and info["registered"] is True
        assert info["format"] == "SAFETENSORS" and info["tensor_count"] == 21

        rc, out, _ = run_cli(["--db", db, "unregister", "golden-llama"])
        assert rc == 0 and "unregistered" in out
        rc, out, _ = run_cli(["--db", db, "list", "--json"])
        assert json.loads(out) == []

        rc, _, err = run_cli(["--db", db, "unregister", "golden-llama"])
        assert rc == 1 and "not found" in err

        rc, _, err = run_cli(["--db", db, "register", str(FIXTURE / "missing"), "--alias", "x"])
        assert rc == 1 and "missing path" in err

    after = tree_hashes(FIXTURE)
    assert before == after, "CLI commands modified original model files!"


def test_help_and_human_output():
    rc, out, _ = run_cli(["--help"])
    assert rc == 0 and "discover" in out and "register" in out
    # Human (non-JSON) list on a fresh temp DB prints the empty marker.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db = str(Path(td) / "h.db")
        rc, out, _ = run_cli(["--db", db, "list"])
        assert rc == 0 and "no registered models" in out
        rc, out, _ = run_cli(["--db", db, "register", str(GGUF_FILE), "--alias", "tiny-gguf"])
        assert rc == 0 and "registered alias=tiny-gguf" in out
        rc, out, _ = run_cli(["--db", db, "list"])
        assert "tiny-gguf" in out and "gguf" in out


test_full_command_flow_leaves_files_untouched()
test_help_and_human_output()

print("ATLAS-171 PASS: atlas CLI discover/inspect/register/unregister/list work on references only; originals untouched (hash-verified)")
print("ATLAS171_CLI_OK")
