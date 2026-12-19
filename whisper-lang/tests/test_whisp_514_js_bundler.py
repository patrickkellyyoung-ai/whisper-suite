"""WHISP-514 acceptance: multi-file .wh imports bundle into one runnable .js."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import main as cli_main  # noqa: E402
from whisper_lang.codegen.js_bundler import JsBundleError, bundle  # noqa: E402

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

LIB_SRC = """fn triple(x):
    return x * 3

let base = 40
"""

UTIL_SRC = """import lib
from lib import triple

fn compute():
    return triple(14)
"""

MAIN_SRC = """import util
from lib import base

fn main():
    let total = compute() + 0
    print(total)
    print(base)
"""
# compute's body calls triple from lib (bundled earlier); main adds nothing.


def _project(tmp_path):
    (tmp_path / "lib.wh").write_text(LIB_SRC, encoding="utf-8")
    (tmp_path / "util.wh").write_text(UTIL_SRC, encoding="utf-8")
    (tmp_path / "main.wh").write_text(MAIN_SRC, encoding="utf-8")
    return tmp_path / "main.wh"


@needs_node
def test_bundle_runs_end_to_end(tmp_path):
    entry = _project(tmp_path)
    result = bundle(entry, tmp_path / "bundle.js")
    assert result.modules == ["lib.wh", "util.wh", "main.wh"]  # dependency order
    assert "Modules (dependency order)" in result.js
    assert "import lib" not in result.js  # import lines stripped
    proc = subprocess.run([NODE, str(result.path)], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["42", "40"]


def test_missing_import_and_cycle_errors(tmp_path):
    (tmp_path / "main.wh").write_text("import ghost\nfn main():\n    return 1\n",
                                      encoding="utf-8")
    with pytest.raises(JsBundleError, match="cannot resolve import"):
        bundle(tmp_path / "main.wh", tmp_path / "out.js")

    (tmp_path / "a.wh").write_text("import b\nfn fa():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.wh").write_text("import a\nfn fb():\n    return 2\n", encoding="utf-8")
    with pytest.raises(JsBundleError, match="cycle"):
        bundle(tmp_path / "a.wh", tmp_path / "out.js")


def test_missing_from_import_name(tmp_path):
    (tmp_path / "lib.wh").write_text("fn present():\n    return 1\n", encoding="utf-8")
    (tmp_path / "main.wh").write_text(
        "from lib import absent\nfn main():\n    return absent()\n", encoding="utf-8")
    with pytest.raises(JsBundleError, match="cannot import"):
        bundle(tmp_path / "main.wh", tmp_path / "out.js")


def test_duplicate_top_level_names_rejected(tmp_path):
    (tmp_path / "one.wh").write_text("fn helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "two.wh").write_text("fn helper():\n    return 2\n", encoding="utf-8")
    (tmp_path / "main.wh").write_text(
        "import one\nimport two\nfn main():\n    return helper()\n", encoding="utf-8")
    with pytest.raises(JsBundleError, match="duplicate top-level name"):
        bundle(tmp_path / "main.wh", tmp_path / "out.js")


def test_aliased_import_rejected(tmp_path):
    (tmp_path / "lib.wh").write_text("fn f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "main.wh").write_text(
        "import lib as L\nfn main():\n    return L.f()\n", encoding="utf-8")
    with pytest.raises(JsBundleError, match="aliased"):
        bundle(tmp_path / "main.wh", tmp_path / "out.js")


@needs_node
def test_cli_build_js_bundle(tmp_path, capsys):
    entry = _project(tmp_path)
    out = tmp_path / "cli_bundle.js"
    assert cli_main(["build", str(entry), "--js", "--bundle", "-o", str(out)]) == 0
    assert "built JavaScript" in capsys.readouterr().out
    proc = subprocess.run([NODE, str(out)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0 and proc.stdout.splitlines() == ["42", "40"]
    # Missing import surfaces as CLI exit 1, not a traceback.
    (tmp_path / "bad.wh").write_text("import ghost\nfn main():\n    return 1\n",
                                     encoding="utf-8")
    assert cli_main(["build", str(tmp_path / "bad.wh"), "--js", "--bundle"]) == 1


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: multi-file imports bundle in dependency order and run under node")
        print("WHISP-514 PASS: JS bundler combining multi-file `.wh` imports into one `.js` file")
    raise SystemExit(rc)
