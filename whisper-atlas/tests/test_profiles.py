import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.profiles import ExecutionProfile, ProfileRegistry  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_three_profiles_attach_to_one_model_without_altering_source(tmp_path):
    model = tmp_path / "models" / "tiny.gguf"
    model.parent.mkdir()
    model.write_bytes(b"FAKE-WEIGHTS-FOR-PATH-TEST" * 100)
    before = _sha(model)
    before_listing = sorted(p.name for p in model.parent.iterdir())

    reg = ProfileRegistry(tmp_path / "registry")
    profiles = [
        ExecutionProfile("fast", device_policy="cuda", context_len=1024, batch_limit=8, kv_dtype="float16"),
        ExecutionProfile("long", device_policy="cpu", context_len=8192, batch_limit=1, kv_dtype="int8",
                         sampling={"temperature": 0.7, "top_p": 0.9}),
        ExecutionProfile("safe", device_policy="auto", context_len=2048, batch_limit=2, kv_dtype="bfloat16"),
    ]
    for prof in profiles:
        reg.attach(model, prof)

    assert reg.list_profiles(model) == ["fast", "long", "safe"]
    assert reg.get(model, "long") == profiles[1]
    assert reg.get(model, "fast").device_policy == "cuda"

    # Source model untouched: same bytes, same directory listing.
    assert _sha(model) == before
    assert sorted(p.name for p in model.parent.iterdir()) == before_listing


def test_profile_json_round_trip(tmp_path):
    prof = ExecutionProfile("p", device_policy="cuda", context_len=4096, batch_limit=4, kv_dtype="float32")
    f = tmp_path / "p.json"
    prof.save(f)
    assert ExecutionProfile.load(f) == prof


@pytest.mark.parametrize("kwargs", [
    {"device_policy": "tpu"},
    {"kv_dtype": "float64"},
    {"context_len": 0},
    {"batch_limit": -1},
])
def test_invalid_profile_rejected(kwargs):
    with pytest.raises(ValueError) as exc:
        ExecutionProfile("bad", **kwargs)


    assert isinstance(exc.value, ValueError)
def test_attach_missing_model_raises(tmp_path):
    reg = ProfileRegistry(tmp_path / "registry")
    with pytest.raises(FileNotFoundError) as exc:
        reg.attach(tmp_path / "nope.gguf", ExecutionProfile("x"))


    assert isinstance(exc.value, FileNotFoundError)
if __name__ == "__main__":
    # Lets runner_cli.py `units` execute the real pytest suite when run as a script.
    raise SystemExit(pytest.main([__file__, "-v"]))
