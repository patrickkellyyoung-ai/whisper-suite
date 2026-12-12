# APEX-063: test discovery tests.
#
# Acceptance: lists real tests matching runner collection. Synthetic
# multi-language repo (unit/integration/e2e, Python/JS/Rust, npm
# manifest) cross-checked against real pytest --collect-only nodeids
# and a real cargo --list on a temp crate, plus this repo itself.
#
# Run: python tests/test_apex_063_test_discover.py
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.test_discover import (  # noqa: E402
    classify_kind,
    discover_files,
    discover_tests,
)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def synthetic_repo(root: Path) -> None:
    write(root, "tests/test_math.py",
          "def test_add():\n    assert 1 + 1 == 2\n\n\ndef test_sub():\n    assert 3 - 1 == 2\n")
    write(root, "tests/unit/test_units.py", "def test_unit():\n    assert True\n")
    write(root, "tests/integration/test_api.py", "def test_api():\n    assert True\n")
    write(root, "tests/e2e/test_flow.py", "def test_flow():\n    assert True\n")
    write(root, "src/app.test.js", "test('adds', () => { expect(1).toBe(1); });\n")
    write(root, "cypress/login.spec.js", "it('logs in', () => {});\n")
    write(root, "main.go", "package main\n")
    write(root, "main_test.go", "package main\n")
    write(root, "package.json", '{"name": "x", "scripts": {"test": "jest"}}\n')


# --------------------------------------------------------------------------
def test_classify_and_inventory():
    assert classify_kind("tests/test_x.py") == "unit"
    assert classify_kind("tests/integration/test_api.py") == "integration"
    assert classify_kind("tests/e2e/test_flow.py") == "e2e"
    assert classify_kind("cypress/login.spec.js") == "e2e"
    assert classify_kind("src/playwright/run.ts") == "e2e"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        found = discover_files(root)
        by_path = {f.path: f for f in found}
        assert set(by_path) == {
            "tests/test_math.py", "tests/unit/test_units.py",
            "tests/integration/test_api.py", "tests/e2e/test_flow.py",
            "src/app.test.js", "cypress/login.spec.js", "main_test.go",
        }, sorted(by_path)
        assert by_path["tests/test_math.py"].test_functions == 2
        assert by_path["tests/integration/test_api.py"].kind == "integration"
        assert by_path["tests/e2e/test_flow.py"].kind == "e2e"
        assert by_path["cypress/login.spec.js"].kind == "e2e"

        discovery = discover_tests(root, collect_runners=False)
        counts = discovery.counts()
        assert counts["unit"] == 4 and counts["integration"] == 1 and counts["e2e"] == 2, counts
        assert discovery.npm_test_command == ["npm", "test"]
        assert discovery.pytest_targets is None  # collection explicitly skipped


def test_pytest_collection_matches_discovery():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        discovery = discover_tests(root, collect_runners=True)
        targets = discovery.pytest_targets
        assert targets is not None, discovery.errors
        # 2 (math) + 1 + 1 + 1 = 5 python tests collected by real pytest.
        assert len(targets) == 5, targets
        collected_files = {t.split("::")[0].replace("\\", "/") for t in targets}
        python_found = {f.path for f in discovery.files if f.language == "Python"}
        assert collected_files == {"tests/test_math.py", "tests/unit/test_units.py",
                                   "tests/integration/test_api.py", "tests/e2e/test_flow.py"}
        assert collected_files <= python_found
        assert any(t.endswith("test_add") for t in targets)


def test_cargo_targets_real_crate():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "Cargo.toml", '[package]\nname = "tiny"\nversion = "0.1.0"\nedition = "2021"\n')
        write(root, "src/lib.rs",
              "pub fn one() -> i32 { 1 }\n\n"
              "#[cfg(test)]\nmod tests {\n    #[test]\n    fn it_works() { assert_eq!(super::one(), 1); }\n"
              "    #[test]\n    fn it_also_works() { assert!(true); }\n}\n")
        write(root, "tests/smoke.rs", "#[test]\nfn smoke_test() { assert!(true); }\n")
        discovery = discover_tests(root, collect_runners=True)
        files = {f.path: f for f in discovery.files}
        assert "src/lib.rs" in files and files["src/lib.rs"].kind == "unit"
        assert files["src/lib.rs"].test_functions == 2
        assert "tests/smoke.rs" in files
        names = discovery.cargo_targets or []
        assert any(n.endswith("it_works") for n in names), names
        assert any(n.endswith("smoke_test") for n in names), names
        assert len(names) >= 3


def test_real_repo_discovery():
    discovery = discover_tests(ROOT, collect_runners=False)
    paths = {f.path for f in discovery.files}
    assert "tests/test_apex_051_repo_scan.py" in paths
    assert "tests/test_apex_053_dep_graph.py" in paths
    assert all(f.kind in ("unit", "integration", "e2e") for f in discovery.files)
    print(f"  real repo tests: counts={discovery.counts()} files={len(discovery.files)}")


test_classify_and_inventory()
test_pytest_collection_matches_discovery()
test_cargo_targets_real_crate()
test_real_repo_discovery()

print("APEX-063 PASS: discovery lists real unit/integration/e2e tests matching pytest/cargo/npm runner collection")
print("APEX063_TEST_DISCOVER_OK")
