# APEX-051: repository scanner tests.
#
# Acceptance: accurate inventory on a multi-language test repo -
# files/languages/manifests/tree discovered while .gitignore (incl.
# negations and per-directory rules) and default artifact dirs are
# respected; manifest parse errors recorded, never raised.
#
# Run: python tests/test_apex_051_repo_scan.py
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.repo_scan import scan_repository  # noqa: E402


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def synthetic_repo(root: Path) -> None:
    write(root, "pyproject.toml",
          '[project]\nname = "demo"\ndependencies = ["numpy", "httpx"]\n')
    write(root, "package.json",
          '{"name": "demo-ui", "dependencies": {"react": "^18"}, "devDependencies": {"vite": "^5"}}\n')
    write(root, "Cargo.toml",
          '[package]\nname = "demo-rs"\n\n[dependencies]\nserde = "1"\n')
    write(root, "requirements.txt", "numpy\n# comment\nhttpx\n\n")
    write(root, "setup.py", "from setuptools import setup\nsetup(name='demo')\n")
    write(root, "src/main.py", "import os\n\nprint('hi')\n")
    write(root, "src/lib.rs", "fn main() {\n    println!(\"hi\");\n}\n")
    write(root, "src/app.js", "const x = 1;\n")
    write(root, "src/comp.ts", "export const y: number = 2;\n")
    write(root, "README.md", "# Demo\n")
    write(root, "secret.py", "TOKEN = 'nope'\n")
    write(root, "debug.log", "noise\n")
    write(root, "important.log", "keep me\n")
    write(root, "build/out.py", "generated = True\n")
    write(root, "target/gen.py", "generated = True\n")
    write(root, ".gitignore", "# comment\nsecret.py\n*.log\n!important.log\nbuild/\n")


# --------------------------------------------------------------------------
def test_inventory_languages_and_manifests():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        inv = scan_repository(root)
        paths = {f.path for f in inv.files}

        # .gitignore + defaults respected; negation re-includes.
        assert "secret.py" not in paths
        assert "debug.log" not in paths
        assert "important.log" in paths
        assert "build/out.py" not in paths
        assert "target/gen.py" not in paths

        lang = inv.languages
        assert lang["Python"]["files"] == 2, lang  # main.py + setup.py
        assert lang["Rust"]["files"] == 1
        assert lang["JavaScript"]["files"] == 1
        assert lang["TypeScript"]["files"] == 1
        assert lang["Markdown"]["files"] == 1

        main_entry = next(f for f in inv.files if f.path == "src/main.py")
        assert main_entry.lines == 3 and main_entry.size_bytes > 0

        man = inv.manifests
        assert man["pyproject.toml"]["name"] == "demo" and man["pyproject.toml"]["dependencies"] == 2
        assert man["package.json"]["name"] == "demo-ui" and man["package.json"]["dependencies"] == 2
        assert man["Cargo.toml"]["name"] == "demo-rs" and man["Cargo.toml"]["dependencies"] == 1
        assert man["requirements.txt"]["dependencies"] == 2
        assert man["setup.py"]["path"] == "setup.py"
        assert inv.errors == {}, inv.errors
        assert inv.ignored_count >= 3  # secret.py, debug.log, build/ (+target default)

        tree = inv.tree()
        assert "src/" in tree and "main.py" in tree and "secret.py" not in tree

        payload = inv.to_dict()
        assert payload["file_count"] == len(inv.files)
        assert payload["total_bytes"] == inv.total_bytes() > 0


def test_per_directory_gitignore_and_bad_manifest():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "pyproject.toml", "this is = not valid toml [\n")
        write(root, "keep.py", "x = 1\n")
        write(root, "sub/.gitignore", "ignored_here.py\n")
        write(root, "sub/ignored_here.py", "y = 2\n")
        write(root, "sub/kept.py", "z = 3\n")
        write(root, "ignored_here.py", "root-level namesake stays\n")

        inv = scan_repository(root)
        paths = {f.path for f in inv.files}
        assert "sub/ignored_here.py" not in paths
        assert "ignored_here.py" in paths, "sub/.gitignore must not leak to root"
        assert "sub/kept.py" in paths
        # Bad manifest recorded as inventory error, scan still completes.
        assert "pyproject.toml" in inv.errors, inv.errors
        assert inv.manifests["pyproject.toml"].get("name") is None


def test_real_repo_scan():
    inv = scan_repository(ROOT)
    paths = {f.path for f in inv.files}
    assert "apex/contracts.py" in paths
    assert "apex/coding/dep_graph.py" in paths
    assert inv.languages["Python"]["files"] >= 10
    # No artifact directories leak into the inventory.
    assert not any(p.startswith(("target/", "node_modules/")) for p in paths)
    print(f"  real repo scan: {inv.stats() if hasattr(inv, 'stats') else ''} "
          f"files={len(inv.files)} total_bytes={inv.total_bytes()}")


test_inventory_languages_and_manifests()
test_per_directory_gitignore_and_bad_manifest()
test_real_repo_scan()

print("APEX-051 PASS: repo scanner inventories languages/manifests/tree respecting .gitignore on synthetic + real repos")
print("APEX051_REPO_SCAN_OK")
