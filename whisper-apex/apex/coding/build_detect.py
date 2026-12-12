"""APEX-061: build-system auto-detector.

Inspects a repository root for build manifests and selects the real
build/test commands each ecosystem implies:

* **Python** (``pyproject.toml`` / ``setup.py`` / ``requirements.txt``)
  - install: ``python -m pip install -e .`` (when an installable
    project file exists), test: ``python -m pytest -q``;
* **Node** (``package.json``) - ``npm install``, plus ``npm run build``
  / ``npm test`` only when those scripts are actually declared;
* **Rust** (``Cargo.toml``) - ``cargo build`` / ``cargo test``, with
  workspace members surfaced from the manifest;
* **CMake** (``CMakeLists.txt``) - configure + build + ``ctest``.

Every proposed command records whether its tool binary is actually
available on this host right now (``available`` via PATH lookup /
importlib spec checks) - detected commands are never claimed to be
runnable when their tool is missing. Manifest parse failures are
recorded in `errors` and never raised; a system is still reported
from the manifest's mere presence.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BuildCommand:
    kind: str  # build | test | install | configure
    argv: list[str]
    cwd: str  # "." relative to scan root
    tool: str
    available: bool
    source_manifest: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "argv": self.argv, "cwd": self.cwd,
                "tool": self.tool, "available": self.available,
                "source_manifest": self.source_manifest}


@dataclass
class BuildSystem:
    name: str  # python | node | rust | cmake
    manifest: str
    commands: list[BuildCommand] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def command(self, kind: str) -> BuildCommand | None:
        for cmd in self.commands:
            if cmd.kind == kind:
                return cmd
        return None

    def to_dict(self) -> dict:
        return {"name": self.name, "manifest": self.manifest,
                "details": self.details,
                "commands": [c.to_dict() for c in self.commands]}


@dataclass
class BuildDetection:
    root: str
    systems: list[BuildSystem] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    def system(self, name: str) -> BuildSystem | None:
        for s in self.systems:
            if s.name == name:
                return s
        return None

    def primary(self) -> BuildSystem | None:
        """First detected system in precedence order (python, node, rust, cmake)."""
        return self.systems[0] if self.systems else None

    def to_dict(self) -> dict:
        return {"root": self.root,
                "systems": [s.to_dict() for s in self.systems],
                "errors": self.errors}


def _tool_available(tool: str) -> bool:
    if tool in ("python", sys.executable):
        return True
    return shutil.which(tool) is not None


def _cmd(kind: str, argv: list[str], tool: str, manifest: str,
         available: bool | None = None) -> BuildCommand:
    return BuildCommand(kind=kind, argv=argv, cwd=".", tool=tool,
                        available=_tool_available(tool) if available is None else available,
                        source_manifest=manifest)


def _detect_python(root: Path, errors: dict[str, str]) -> BuildSystem | None:
    pyproject = root / "pyproject.toml"
    setup_py = root / "setup.py"
    requirements = root / "requirements.txt"
    manifest = None
    details: dict = {}
    if pyproject.is_file():
        manifest = "pyproject.toml"
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            project = data.get("project", {}) if isinstance(data, dict) else {}
            details["project_name"] = project.get("name")
            details["dependencies"] = len(project.get("dependencies", []) or [])
            tool_cfg = data.get("tool", {}) if isinstance(data, dict) else {}
            details["has_pytest_config"] = "pytest" in tool_cfg
        except Exception as exc:  # noqa: BLE001 - recorded, system still reported
            errors[manifest] = f"{type(exc).__name__}: {exc}"
    elif setup_py.is_file():
        manifest = "setup.py"
    elif requirements.is_file():
        manifest = "requirements.txt"
        lines = [ln for ln in requirements.read_text(encoding="utf-8", errors="ignore").splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        details["requirements"] = len(lines)
    if manifest is None:
        return None

    system = BuildSystem(name="python", manifest=manifest, details=details)
    py = sys.executable
    if manifest in ("pyproject.toml", "setup.py"):
        system.commands.append(_cmd("install", [py, "-m", "pip", "install", "-e", "."], "pip", manifest))
    elif manifest == "requirements.txt":
        system.commands.append(_cmd("install", [py, "-m", "pip", "install", "-r", "requirements.txt"],
                                    "pip", manifest))
    pytest_available = importlib.util.find_spec("pytest") is not None
    system.commands.append(BuildCommand(
        kind="test", argv=[py, "-m", "pytest", "-q"], cwd=".", tool="pytest",
        available=pytest_available, source_manifest=manifest))
    system.commands.append(_cmd("build", [py, "-m", "compileall", "-q", "."], "python", manifest))
    return system


def _detect_node(root: Path, errors: dict[str, str]) -> BuildSystem | None:
    manifest_path = root / "package.json"
    if not manifest_path.is_file():
        return None
    details: dict = {"scripts": []}
    scripts: dict = {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            details["package_name"] = data.get("name")
            scripts = data.get("scripts", {}) or {}
            details["scripts"] = sorted(scripts.keys())
            deps = {}
            for key in ("dependencies", "devDependencies"):
                if isinstance(data.get(key), dict):
                    deps.update(data[key])
            details["dependencies"] = len(deps)
    except Exception as exc:  # noqa: BLE001
        errors["package.json"] = f"{type(exc).__name__}: {exc}"
    system = BuildSystem(name="node", manifest="package.json", details=details)
    system.commands.append(_cmd("install", ["npm", "install"], "npm", "package.json"))
    if "build" in scripts:
        system.commands.append(_cmd("build", ["npm", "run", "build"], "npm", "package.json"))
    if "test" in scripts:
        system.commands.append(_cmd("test", ["npm", "test"], "npm", "package.json"))
    return system


def _detect_rust(root: Path, errors: dict[str, str]) -> BuildSystem | None:
    manifest_path = root / "Cargo.toml"
    if not manifest_path.is_file():
        return None
    details: dict = {}
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            pkg = data.get("package", {}) or {}
            details["package_name"] = pkg.get("name")
            deps = data.get("dependencies", {}) or {}
            details["dependencies"] = len(deps) if isinstance(deps, dict) else 0
            ws = data.get("workspace", {}) or {}
            details["workspace_members"] = list(ws.get("members", []) or [])
    except Exception as exc:  # noqa: BLE001
        errors["Cargo.toml"] = f"{type(exc).__name__}: {exc}"
    system = BuildSystem(name="rust", manifest="Cargo.toml", details=details)
    system.commands.append(_cmd("build", ["cargo", "build"], "cargo", "Cargo.toml"))
    system.commands.append(_cmd("test", ["cargo", "test"], "cargo", "Cargo.toml"))
    return system


def _detect_cmake(root: Path, errors: dict[str, str]) -> BuildSystem | None:
    if not (root / "CMakeLists.txt").is_file():
        return None
    system = BuildSystem(name="cmake", manifest="CMakeLists.txt", details={})
    system.commands.append(_cmd("configure", ["cmake", "-S", ".", "-B", "build"], "cmake", "CMakeLists.txt"))
    system.commands.append(_cmd("build", ["cmake", "--build", "build"], "cmake", "CMakeLists.txt"))
    system.commands.append(BuildCommand(
        kind="test", argv=["ctest", "--test-dir", "build"], cwd=".", tool="ctest",
        available=shutil.which("ctest") is not None, source_manifest="CMakeLists.txt"))
    return system


def detect_build_system(root: str | Path) -> BuildDetection:
    """Detect every build system present at `root` (precedence order:
    python, node, rust, cmake). Never raises on bad manifests."""
    root = Path(root)
    detection = BuildDetection(root=str(root))
    if not root.is_dir():
        detection.errors[str(root)] = "scan root is not a directory"
        return detection
    for detector in (_detect_python, _detect_node, _detect_rust, _detect_cmake):
        system = detector(root, detection.errors)
        if system is not None:
            detection.systems.append(system)
    return detection


# Friendly alias matching the ticket's verb.
detect = detect_build_system


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else "."
    detection = detect_build_system(root)
    print(json.dumps(detection.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BuildCommand",
    "BuildDetection",
    "BuildSystem",
    "detect",
    "detect_build_system",
]
