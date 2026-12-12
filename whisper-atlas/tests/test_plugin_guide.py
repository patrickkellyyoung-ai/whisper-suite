"""ATLAS-295 acceptance tests for docs/PLUGIN_GUIDE.md.

Verifies the guide is not aspirational:
  * every symbol it tells developers to implement exists in the reference
    plugins (atlas/arch/qwen2.py, atlas/backends/native_cuda.py) and the
    registries;
  * its Python examples parse;
  * the documented registration and validation contracts actually execute.
"""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GUIDE = ROOT / "docs" / "PLUGIN_GUIDE.md"
QWEN2 = ROOT / "atlas" / "arch" / "qwen2.py"
NATIVE_CUDA = ROOT / "atlas" / "backends" / "native_cuda.py"
ARCH_REGISTRY = ROOT / "atlas" / "arch" / "registry.py"
BACKEND_REGISTRY = ROOT / "atlas" / "backends" / "registry.py"
INTERFACES = ROOT / "atlas" / "interfaces.py"

# Symbols the guide promises are available, and where they must live.
VERIFIED_SYMBOLS = {
    QWEN2: [
        "class Qwen2Architecture",
        "def expected_tensors",
        "def parse_config",
        "class Qwen2ConfigError",
        "FLOAT_DTYPES",
        "WEIGHT_DTYPES",
        "def required_tensors",
        "def validate",
    ],
    NATIVE_CUDA: [
        "class NativeCudaBackend",
        "ABI_SUPPORTED",
        "FFI_SYMBOLS",
        "def is_available",
        "def load_model",
        "def unload_model",
        "def forward",
        "def device_info",
    ],
    ARCH_REGISTRY: [
        "class ArchitectureRegistry",
        "def canonical_arch_id",
        "def register",
        "def validate_source",
        "def default_registry",
    ],
    BACKEND_REGISTRY: [
        "class BackendRegistry",
        "def register",
        "def probe_all",
        "def select",
        "def default_registry",
    ],
    INTERFACES: [
        "class ModelArchitecture",
        "class ExecutionBackend",
        "class CompatibilityReport",
        "class CompatibilityLevel",
        "class TensorSource",
    ],
}


class GuideStructureTests(unittest.TestCase):
    def setUp(self):
        self.text = GUIDE.read_text(encoding="utf-8")

    def test_guide_exists_and_is_substantive(self):
        self.assertEqual(GUIDE.name, "PLUGIN_GUIDE.md")
        self.assertGreater(len(self.text.splitlines()), 150)

    def test_required_sections_present(self):
        for heading in (
            "# Whisper ATLAS Plugin Developer Guide",
            "## 1. The two contracts",
            "## 2. Adding a model architecture",
            "## 3. Adding a hardware backend",
            "## 4. Test your plugin",
        ):
            self.assertIn(heading, self.text)

    def test_names_both_reference_plugins(self):
        self.assertIn("Qwen2Architecture", self.text)
        self.assertIn("NativeCudaBackend", self.text)
        self.assertIn("atlas/arch/qwen2.py", self.text)
        self.assertIn("atlas/backends/native_cuda.py", self.text)


class GuideAccuracyTests(unittest.TestCase):
    def test_referenced_symbols_exist_in_real_code(self):
        for path, symbols in VERIFIED_SYMBOLS.items():
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            defined = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            defined.add(target.id)
            for symbol in symbols:
                name = symbol.split(" ", 1)[-1]
                with self.subTest(path=path.name, symbol=symbol):
                    self.assertIn(name, defined,
                                  f"{symbol!r} promised by the guide is missing from {path}")

    def test_python_examples_parse(self):
        text = GUIDE.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
        self.assertGreaterEqual(len(blocks), 3)
        for i, block in enumerate(blocks):
            with self.subTest(block=i):
                ast.parse(block)

    def test_registry_signatures_match_documented_keywords(self):
        arch_src = ARCH_REGISTRY.read_text(encoding="utf-8")
        self.assertRegex(arch_src, r"def register\([\s\S]{0,400}?sample_config")
        self.assertRegex(arch_src, r"def register\([\s\S]{0,200}?replace")
        backend_src = BACKEND_REGISTRY.read_text(encoding="utf-8")
        self.assertRegex(backend_src, r"def register\([\s\S]{0,200}?replace")


class DocumentedContractExecutesTests(unittest.TestCase):
    """Run the plugin pattern the guide teaches, using only public APIs."""

    def test_minimal_architecture_plugin_round_trip(self):
        from atlas.arch.registry import ArchitectureRegistry
        from atlas.interfaces import (
            CompatibilityLevel,
            CompatibilityReport,
            ModelArchitecture,
            TensorInfo,
            TensorSource,
        )

        class TinyArch(ModelArchitecture):
            def arch_name(self) -> str:
                return "Tiny-Guide"

            def required_tensors(self, config):
                return ["embed.weight", "head.weight"]

            def validate(self, source):
                names = {t.name for t in source.list_tensors()}
                missing = [n for n in self.required_tensors({}) if n not in names]
                return CompatibilityReport(
                    source.format_name(), "tiny-guide",
                    CompatibilityLevel.TENSORS_SUPPORTED if not missing else CompatibilityLevel.PARSED,
                    not missing, [f"missing {n}" for n in missing],
                )

        class MemSource(TensorSource):
            def __init__(self, names):
                self._names = names

            def format_name(self):
                return "mem"

            def metadata(self):
                return {"general.architecture": "Tiny-Guide"}

            def list_tensors(self):
                return [TensorInfo(n, (2, 2), "F32", 0, 16, "mem") for n in self._names]

            def read_tensor_view(self, name):
                return memoryview(b"\x00" * 16)

            def close(self):
                pass

        registry = ArchitectureRegistry()
        arch_id = registry.register(TinyArch(), aliases=("tiny",), sample_config={})
        self.assertEqual(arch_id, "tiny-guide")
        self.assertIs(registry.get(" TINY "), registry.get("tiny-guide"))
        self.assertTrue(registry.validate_source(MemSource(["embed.weight", "head.weight"])).supported)
        self.assertFalse(registry.validate_source(MemSource(["embed.weight"])).supported)

        with self.assertRaises(Exception):
            registry.register(TinyArch())  # duplicate without replace=True
        with self.assertRaises(Exception):
            registry.register(TinyArch, replace=True)  # class, not instance

    def test_minimal_backend_plugin_round_trip(self):
        from atlas.backends.registry import BackendRegistry
        from atlas.interfaces import ExecutionBackend

        class NullBackend(ExecutionBackend):
            def name(self):
                return "null-guide"

            def device_info(self):
                return {"name": self.name(), "available": False}

            def is_available(self):
                return False

            def load_model(self, source, profile):
                raise RuntimeError("null-guide is a probe-only backend")

            def unload_model(self, handle):
                raise RuntimeError("null-guide is a probe-only backend")

            def forward(self, handle, token_ids, kv_cache=None):
                raise RuntimeError("null-guide is a probe-only backend")

        registry = BackendRegistry()
        plugin = registry.register(NullBackend())
        self.assertIs(registry.get("null-guide"), plugin)
        self.assertIn("null-guide", registry.names())
        probe = registry.probe_all()
        self.assertFalse(probe["null-guide"]["available"])
        self.assertEqual(probe["null-guide"]["device_info"]["name"], "null-guide")
        with self.assertRaises(ValueError):
            registry.register(NullBackend())  # duplicate id


if __name__ == "__main__":
    import unittest as _unittest

    result = _unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful():
        print("ATLAS-295 PASS")
        raise SystemExit(0)
    raise SystemExit(1)
