"""ATLAS-096: drop model.layers.1.mlp.down_proj.weight and verify the architecture
preflight fails cleanly with the exact tensor name. Pass token: ATLAS-096 PASS

No weight bytes are copied or rewritten: a read-only filtering view hides one
tensor from the *real* golden fixtures, and the fixtures' hashes are checked
before and after.
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atlas.arch.validator import ArchValidationError, require_valid, validate_source  # noqa: E402
from atlas.errors import AtlasError  # noqa: E402
from atlas.interfaces import TensorSource  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402

FIX = ROOT / "fixtures"
TARGET = "model.layers.1.mlp.down_proj.weight"
FIXTURES = {
    "llama-safetensors": FIX / "golden_llama_tiny" / "single_safetensors" / "model.safetensors",
    "llama-sharded": FIX / "golden_llama_tiny" / "sharded_safetensors" / "model.safetensors.index.json",
    "llama-gguf-f32": FIX / "golden_llama_tiny" / "model_f32.gguf",
    "llama-gguf-q8": FIX / "golden_llama_tiny" / "model_q8_0.gguf",
    "qwen2-safetensors": FIX / "golden_qwen2_tiny" / "single_safetensors" / "model.safetensors",
}


class DroppedTensorSource(TensorSource):
    """Zero-copy view of ``inner`` that hides the named tensors."""

    def __init__(self, inner: TensorSource, drop):
        self._inner = inner
        self._drop = set([drop] if isinstance(drop, str) else drop)

    def format_name(self):
        return self._inner.format_name()

    def metadata(self):
        return self._inner.metadata()

    def list_tensors(self):
        return [t for t in self._inner.list_tensors() if t.name not in self._drop]

    def read_tensor_view(self, name):
        if name in self._drop:
            raise KeyError(name)
        return self._inner.read_tensor_view(name)

    def close(self):  # the wrapper does not own the inner source
        pass


def _tree_state(root: Path):
    return sorted((str(p.relative_to(root)), hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in root.rglob("*") if p.is_file())


def test_controls_validate_clean():
    for label, path in FIXTURES.items():
        src = open_tensor_source(path)
        try:
            names = {t.name for t in src.list_tensors()}
            assert TARGET in names, f"{label}: fixture lacks {TARGET}"
            rep = validate_source(src)
            assert rep.ok, f"{label}: control should pass: {rep.summary()}"
        finally:
            src.close()


def test_dropped_tensor_fails_with_exact_name():
    for label, path in FIXTURES.items():
        src = open_tensor_source(path)
        try:
            rep = validate_source(DroppedTensorSource(src, TARGET))
        finally:
            src.close()
        assert not rep.ok, f"{label}: preflight must fail"
        assert rep.codes() == {"MISSING_TENSOR"}, f"{label}: unexpected codes {rep.codes()}"
        issue = [i for i in rep.errors if i.code == "MISSING_TENSOR"][0]
        assert issue.actual == [TARGET], f"{label}: wrong name list {issue.actual}"
        assert TARGET in issue.message and "1 required tensor(s) missing" in issue.message, issue.message
        assert TARGET in rep.summary()


def test_require_valid_raises_clean_structured_error():
    src = open_tensor_source(FIXTURES["llama-safetensors"])
    try:
        view = DroppedTensorSource(src, TARGET)
        meta = view.metadata()
        try:
            require_valid(meta["config"], view.list_tensors(), arch=meta["architecture"])
        except ArchValidationError as exc:
            assert isinstance(exc, AtlasError)
            assert exc.code == "INVALID_MODEL" and exc.subsystem == "MODEL"
            assert TARGET in exc.cause and "MISSING_TENSOR" in exc.cause, exc.cause
        else:
            raise AssertionError("require_valid must raise on a missing tensor")
    finally:
        src.close()


def test_every_other_layer1_tensor_reports_its_own_exact_name():
    src = open_tensor_source(FIXTURES["llama-safetensors"])
    try:
        layer1 = sorted(t.name for t in src.list_tensors() if t.name.startswith("model.layers.1."))
        assert len(layer1) == 9
        for name in layer1:
            rep = validate_source(DroppedTensorSource(src, name))
            assert not rep.ok and "MISSING_TENSOR" in rep.codes(), name
            issue = [i for i in rep.errors if i.code == "MISSING_TENSOR"][0]
            assert issue.actual == [name], (name, issue.actual)
    finally:
        src.close()


def test_multiple_missing_tensors_are_all_named():
    src = open_tensor_source(FIXTURES["llama-safetensors"])
    try:
        drop = [TARGET, "model.layers.0.mlp.up_proj.weight"]
        rep = validate_source(DroppedTensorSource(src, drop))
        issue = [i for i in rep.errors if i.code == "MISSING_TENSOR"][0]
        assert sorted(issue.actual) == sorted(drop)
        assert "2 required tensor(s) missing" in issue.message
    finally:
        src.close()


def test_fixtures_untouched_and_no_weight_copies_created():
    before = _tree_state(FIX)
    test_dropped_tensor_fails_with_exact_name()
    assert _tree_state(FIX) == before, "fixture tree changed"
    weights = [p for p in ROOT.rglob("*") if p.suffix in (".gguf", ".safetensors")
               and "venv" not in p.parts and "target" not in p.parts]
    assert all(FIX in p.parents for p in weights), [str(p) for p in weights if FIX not in p.parents]


def main() -> int:
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc))
    if fails:
        print(f"{fails} failed")
        return 1
    print("ATLAS-096 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
