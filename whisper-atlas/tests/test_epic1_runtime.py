"""ATLAS-014 mock runtime integration harness.

Wires mock TensorSource, Tokenizer, Architecture, and Backend through the
lifecycle states, and checks the execution package does not import HTTP or
dashboard modules.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.interfaces import (  # noqa: E402
    CompatibilityLevel,
    CompatibilityReport,
    ExecutionBackend,
    ModelArchitecture,
    TensorInfo,
    TensorSource,
    TokenizerAdapter,
)
from atlas.lifecycle import RuntimeState  # noqa: E402

TOKEN = "ATLAS_014_OK"
FORBIDDEN_ROOTS = {
    "http",
    "urllib",
    "requests",
    "flask",
    "fastapi",
    "aiohttp",
    "dashboard",
    "starlette",
    "uvicorn",
}


class MockTensorSource(TensorSource):
    def __init__(self) -> None:
        self._closed = False
        self._views = {
            "tok_embeddings.weight": memoryview(b"\x00\x01\x02\x03"),
            "output.weight": memoryview(b"\x04\x05\x06\x07"),
        }

    def format_name(self) -> str:
        return "mock-gguf"

    def metadata(self) -> dict:
        return {"architecture": "llama", "n_vocab": 8}

    def list_tensors(self) -> list[TensorInfo]:
        return [
            TensorInfo(name, (2, 2), "F32", 0, len(buf), "mock")
            for name, buf in self._views.items()
        ]

    def read_tensor_view(self, name: str) -> memoryview:
        if self._closed:
            raise RuntimeError("source is closed")
        if name not in self._views:
            raise KeyError(name)
        return self._views[name]

    def close(self) -> None:
        self._closed = True


class MockTokenizer(TokenizerAdapter):
    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 8 for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(32 + (tid % 95)) for tid in token_ids)

    def eos_token_id(self) -> int | None:
        return 0


class MockArchitecture(ModelArchitecture):
    def arch_name(self) -> str:
        return "llama"

    def required_tensors(self, config: dict) -> list[str]:
        return ["tok_embeddings.weight", "output.weight"]

    def validate(self, source: TensorSource) -> CompatibilityReport:
        names = {info.name for info in source.list_tensors()}
        missing = [n for n in self.required_tensors({}) if n not in names]
        return CompatibilityReport(
            format_name=source.format_name(),
            architecture=self.arch_name() if not missing else None,
            level=CompatibilityLevel.TENSORS_SUPPORTED if not missing else CompatibilityLevel.PARSED,
            supported=not missing,
            reasons=[f"missing {n}" for n in missing],
        )


class MockBackend(ExecutionBackend):
    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.loaded: dict[int, dict] = {}
        self._next = 1

    def name(self) -> str:
        return "mock-cpu"

    def device_info(self) -> dict:
        return {"device": "cpu", "threads": 1}

    def is_available(self) -> bool:
        return self._available

    def load_model(self, source: TensorSource, profile: dict) -> int:
        if not self._available:
            raise RuntimeError("backend unavailable")
        handle = self._next
        self._next += 1
        views = {info.name: bytes(source.read_tensor_view(info.name)) for info in source.list_tensors()}
        self.loaded[handle] = {"profile": dict(profile), "views": views}
        return handle

    def unload_model(self, handle) -> None:
        if handle not in self.loaded:
            raise KeyError(handle)
        del self.loaded[handle]

    def forward(self, handle, token_ids: list[int], kv_cache=None):
        if handle not in self.loaded:
            raise KeyError(handle)
        # Deterministic four-logit row from token sum. Not a real model.
        seed = sum(token_ids) + len(self.loaded[handle]["views"])
        return [float((seed + i) % 7) for i in range(4)]


def run_session(text: str = "hi") -> dict:
    runtime = RuntimeState()
    source = MockTensorSource()
    tokenizer = MockTokenizer()
    architecture = MockArchitecture()
    backend = MockBackend()
    if runtime.state != "CREATED":
        raise RuntimeError("expected CREATED")
    runtime.initialize()
    report = architecture.validate(source)
    if not report.supported:
        raise RuntimeError("architecture rejected source")
    token_ids = tokenizer.encode(text)
    handle = backend.load_model(source, {"arch": architecture.arch_name()})
    logits = backend.forward(handle, token_ids)
    runtime.ready()
    runtime.stopping()
    backend.unload_model(handle)
    source.close()
    runtime.stopped()
    return {
        "state": runtime.state,
        "token_ids": token_ids,
        "logits": logits,
        "decoded": tokenizer.decode(token_ids),
        "level": report.level.value,
    }


def forbidden_imports(package_dir: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted(package_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                root = name.split(".", 1)[0]
                if root in FORBIDDEN_ROOTS or name.startswith("dashboard"):
                    found.append((path.name, name))
    return found


class Epic1RuntimeTests(unittest.TestCase):
    def test_full_lifecycle_wiring(self) -> None:
        session = run_session("atlas")
        self.assertEqual(session["state"], "STOPPED")
        self.assertEqual(session["token_ids"], [ord(c) % 8 for c in "atlas"])
        self.assertEqual(len(session["logits"]), 4)
        self.assertEqual(session["level"], "TENSORS_SUPPORTED")
        self.assertEqual(session["decoded"], MockTokenizer().decode(session["token_ids"]))

    def test_ready_before_init_refused(self) -> None:
        runtime = RuntimeState()
        with self.assertRaises(RuntimeError):
            runtime.ready()

    def test_missing_tensor_rejected(self) -> None:
        source = MockTensorSource()
        with self.assertRaises(KeyError):
            source.read_tensor_view("missing.weight")

    def test_closed_source_refuses_reads(self) -> None:
        source = MockTensorSource()
        source.close()
        with self.assertRaises(RuntimeError):
            source.read_tensor_view("output.weight")

    def test_unavailable_backend_refuses_load(self) -> None:
        backend = MockBackend(available=False)
        self.assertFalse(backend.is_available())
        with self.assertRaises(RuntimeError):
            backend.load_model(MockTensorSource(), {})

    def test_execution_package_has_no_http_or_dashboard(self) -> None:
        hits = forbidden_imports(ROOT / "atlas")
        self.assertEqual(hits, [])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Epic1RuntimeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        print(f"FAIL tests={result.testsRun} failed={len(result.failures)} errors={len(result.errors)}")
        return 1
    print(f"PASS tests={result.testsRun}")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
