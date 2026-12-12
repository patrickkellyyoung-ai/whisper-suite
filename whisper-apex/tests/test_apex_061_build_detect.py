# APEX-061: build-system auto-detector tests.
#
# Acceptance: selects correct commands for Python, Node, and Rust
# fixtures (plus CMake, mixed repos, bad manifests, availability
# honesty, and a real-repo consistency check).
#
# Run: python tests/test_apex_061_build_detect.py
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.build_detect import detect_build_system  # noqa: E402


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def argvs(system):
    return {c.kind: c.argv for c in system.commands}


# --------------------------------------------------------------------------
def test_python_fixture_selects_pytest_and_pip():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "pyproject.toml",
              '[project]\nname = "demo"\ndependencies = ["numpy"]\n\n'
              '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
        write(root, "tests/test_demo.py", "def test_ok():\n    assert True\n")
        det = detect_build_system(root)
        py = det.system("python")
        assert py is not None and det.primary() is py
        cmds = argvs(py)
        assert cmds["install"][-2:] == ["install", "-e", "."][-2:] or cmds["install"][-3:] == ["install", "-e", "."]
        assert cmds["install"][1:4] == ["-m", "pip", "install"]
        assert cmds["test"][1:4] == ["-m", "pytest", "-q"]
        test_cmd = py.command("test")
        assert test_cmd.available == (importlib.util.find_spec("pytest") is not None)
        assert py.details["project_name"] == "demo" and py.details["has_pytest_config"] is True
        assert det.errors == {}, det.errors


def test_node_fixture_scripts_gate_commands():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "package.json",
              '{"name": "demo-ui", "scripts": {"build": "tsc", "test": "jest"},'
              ' "dependencies": {"react": "^18"}, "devDependencies": {"jest": "^29"}}\n')
        det = detect_build_system(root)
        node = det.system("node")
        assert node is not None
        cmds = argvs(node)
        assert cmds["install"] == ["npm", "install"]
        assert cmds["build"] == ["npm", "run", "build"]
        assert cmds["test"] == ["npm", "test"]
        assert node.details["dependencies"] == 2 and node.details["package_name"] == "demo-ui"
        for c in node.commands:
            assert c.available == (shutil.which("npm") is not None)


def test_node_without_scripts_has_no_build_test_commands():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "package.json", '{"name": "bare"}\n')
        node = detect_build_system(root).system("node")
        kinds = {c.kind for c in node.commands}
        assert kinds == {"install"}, kinds  # never invents npm run build/test


def test_rust_fixture_cargo_commands_and_workspace():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "Cargo.toml",
              '[workspace]\nmembers = ["crates/a", "crates/b"]\n\n'
              '[package]\nname = "demo-rs"\n\n[dependencies]\nserde = "1"\n')
        det = detect_build_system(root)
        rust = det.system("rust")
        assert rust is not None
        cmds = argvs(rust)
        assert cmds["build"] == ["cargo", "build"] and cmds["test"] == ["cargo", "test"]
        assert rust.details["workspace_members"] == ["crates/a", "crates/b"]
        assert rust.details["package_name"] == "demo-rs" and rust.details["dependencies"] == 1
        for c in rust.commands:
            assert c.available == (shutil.which("cargo") is not None)


def test_cmake_and_mixed_repo_and_empty_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\nproject(demo)\n")
        det = detect_build_system(root)
        cmake = det.system("cmake")
        assert cmake is not None
        cmds = argvs(cmake)
        assert cmds["configure"] == ["cmake", "-S", ".", "-B", "build"]
        assert cmds["build"] == ["cmake", "--build", "build"]
        assert cmds["test"] == ["ctest", "--test-dir", "build"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "pyproject.toml", '[project]\nname = "mixed"\n')
        write(root, "package.json", '{"name": "mixed-ui", "scripts": {"test": "jest"}}\n')
        write(root, "Cargo.toml", '[package]\nname = "mixed-rs"\n')
        det = detect_build_system(root)
        assert [s.name for s in det.systems] == ["python", "node", "rust"]
        assert det.primary().name == "python"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        det = detect_build_system(td)
        assert det.systems == [] and det.errors == {} and det.primary() is None


def test_bad_manifests_recorded_not_raised():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "package.json", "{not json")
        write(root, "Cargo.toml", "this is = not [toml")
        det = detect_build_system(root)
        assert det.system("node") is not None and det.system("rust") is not None
        assert "package.json" in det.errors and "Cargo.toml" in det.errors


def test_real_repo_detection_consistent():
    det = detect_build_system(ROOT)
    # Consistency: every reported system has a real manifest on disk,
    # and every manifest present at the root is reported.
    manifest_to_system = {"pyproject.toml": "python", "package.json": "node",
                          "Cargo.toml": "rust", "CMakeLists.txt": "cmake"}
    present = {s.name for s in det.systems}
    for manifest, name in manifest_to_system.items():
        if (ROOT / manifest).is_file():
            assert name in present, f"{manifest} exists but {name} not detected: {det.to_dict()}"
    for system in det.systems:
        assert (ROOT / system.manifest).is_file()
        for cmd in system.commands:
            assert cmd.available == (cmd.argv[0] in (sys.executable,) or shutil.which(cmd.argv[0]) is not None
                                     or cmd.tool == "pytest" and importlib.util.find_spec("pytest") is not None
                                     or cmd.tool == "pip"), cmd.to_dict()
    print(f"  real repo systems: {[s.name for s in det.systems]} errors={det.errors}")


test_python_fixture_selects_pytest_and_pip()
test_node_fixture_scripts_gate_commands()
test_node_without_scripts_has_no_build_test_commands()
test_rust_fixture_cargo_commands_and_workspace()
test_cmake_and_mixed_repo_and_empty_dir()
test_bad_manifests_recorded_not_raised()
test_real_repo_detection_consistent()

print("APEX-061 PASS: build detector selects correct Python/Node/Rust/CMake commands from manifests with honest availability")
print("APEX061_BUILD_DETECT_OK")
