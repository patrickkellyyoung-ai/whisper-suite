import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.model_index import ModelIndex  # noqa: E402


def _tree_state(root: Path) -> dict[str, tuple[str, int, int]]:
    """sha256, size and mtime for every file under root: a filesystem audit."""
    out = {}
    for p in root.rglob("*"):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = (
                hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size, p.stat().st_mtime_ns)
    return out


@pytest.fixture
def models(tmp_path):
    root = tmp_path / "models"
    (root / "llama").mkdir(parents=True)
    (root / "whisper").mkdir()
    (root / "llama" / "Llama-tiny.gguf").write_bytes(b"GGUF" + b"\x01" * 500)
    (root / "llama" / "Llama-big.gguf").write_bytes(b"GGUF" + b"\x02" * 5000)
    (root / "whisper" / "whisper-base.safetensors").write_bytes(b"\x08" * 1200)
    (root / "whisper" / "readme.txt").write_text("not a model", encoding="utf-8")
    return root


def test_rebuild_indexes_only_weight_files(models, tmp_path):
    idx = ModelIndex(tmp_path / "idx" / "model_index.db")
    assert idx.rebuild([models]) == 3
    names = sorted(m.name for m in idx.dump())
    assert names == ["Llama-big.gguf", "Llama-tiny.gguf", "whisper-base.safetensors"]


def test_multi_field_filters(models, tmp_path):
    idx = ModelIndex(tmp_path / "idx.db")
    idx.rebuild([models])
    assert {m.name for m in idx.search(model_format="gguf")} == {"Llama-tiny.gguf", "Llama-big.gguf"}
    assert [m.name for m in idx.search(name_contains="LLAMA", max_bytes=1000)] == ["Llama-tiny.gguf"]
    assert [m.name for m in idx.search(min_bytes=1000, model_format="safetensors")] == ["whisper-base.safetensors"]
    assert idx.search(model_format="gguf", name_contains="whisper") == []


def test_rebuild_is_deterministic(models, tmp_path):
    a = ModelIndex(tmp_path / "a.db")
    b = ModelIndex(tmp_path / "b.db")
    a.rebuild([models])
    b.rebuild([models])
    assert a.dump() == b.dump()
    # Rebuilding the same index again yields the same rows.
    before = a.dump()
    a.rebuild([models])
    assert a.dump() == before


def test_deleting_index_never_alters_model_files(models, tmp_path):
    idx = ModelIndex(tmp_path / "idx" / "model_index.db")
    idx.rebuild([models])
    before = _tree_state(models)

    idx.delete_index()
    assert not (tmp_path / "idx" / "model_index.db").exists()
    assert _tree_state(models) == before

    # Rebuilding after deletion recreates an identical index.
    idx2 = ModelIndex(tmp_path / "idx" / "model_index.db")
    idx2.rebuild([models])
    assert _tree_state(models) == before
    assert len(idx2.dump()) == 3


def test_index_writes_nothing_into_model_tree(models, tmp_path):
    idx = ModelIndex(tmp_path / "idx.db")
    before = sorted(p.relative_to(models).as_posix() for p in models.rglob("*"))
    idx.rebuild([models])
    idx.search(model_format="gguf")
    assert sorted(p.relative_to(models).as_posix() for p in models.rglob("*")) == before


def test_missing_root_raises(tmp_path):
    idx = ModelIndex(tmp_path / "idx.db")
    with pytest.raises(NotADirectoryError) as exc:
        idx.rebuild([tmp_path / "nope"])


    assert isinstance(exc.value, NotADirectoryError)
if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
