import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.registry import ModelRegistry  # noqa: E402

WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt"}


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    """Map every file under root to (size, mtime_ns). Used as a filesystem audit."""
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*") if p.is_file()
    }


def _weight_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES)


def test_three_profiles_share_one_source_path_with_zero_duplicate_weights(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    weights = models / "whisper-tiny.gguf"
    weights.write_bytes(b"GGUF" + b"\x00" * 4096)

    reg_home = tmp_path / "registry_home"
    reg_home.mkdir()
    db_path = str(reg_home / "atlas_registry.db")

    before = _snapshot(models)
    reg = ModelRegistry(db_path=db_path)
    model = reg.register_model(str(weights), alias="tiny")

    reg.attach_profile("tiny", "fast", {"device_policy": "cuda", "context_len": 1024})
    reg.attach_profile("tiny", "long", {"device_policy": "cpu", "context_len": 8192})
    reg.attach_profile("tiny", "safe", {"device_policy": "auto", "context_len": 2048})

    # One physical model record, three profiles, one canonical source path.
    assert len(reg.list_models()) == 1
    assert reg.get_model("tiny").canonical_path == str(weights.resolve())
    assert sorted(reg.profiles_for("tiny")) == ["fast", "long", "safe"]
    assert reg.profiles_for("tiny")["long"] == {"device_policy": "cpu", "context_len": 8192}

    # Filesystem audit: model directory unchanged (no copies, no rewrites).
    assert _snapshot(models) == before
    # Zero duplicate weight files anywhere in the registry home or the models tree.
    assert _weight_files(reg_home) == []
    assert _weight_files(models) == ["whisper-tiny.gguf"]
    # Registry home holds only the SQLite database.
    assert sorted(p.name for p in reg_home.rglob("*") if p.is_file()) == ["atlas_registry.db"]


def test_attach_profile_to_unknown_model_raises(tmp_path):
    reg = ModelRegistry(db_path=str(tmp_path / "r.db"))
    with pytest.raises(KeyError) as exc:
        reg.attach_profile("nope", "fast", {})


    assert isinstance(exc.value, KeyError)
def test_reattach_same_profile_replaces_not_duplicates(tmp_path):
    w = tmp_path / "m.gguf"
    w.write_bytes(b"GGUF" + b"\x00" * 64)
    reg = ModelRegistry(db_path=str(tmp_path / "r.db"))
    reg.register_model(str(w), alias="m")
    reg.attach_profile("m", "fast", {"context_len": 1})
    reg.attach_profile("m", "fast", {"context_len": 2})
    assert reg.profiles_for("m") == {"fast": {"context_len": 2}}


if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
