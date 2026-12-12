import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")

from atlas.backends.torch_bridge import MmapBridge, mmap_tensor  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402
from test_cpu_st_golden import SafetensorsSource, ShardedSource  # noqa: E402


def _file_bytes(path: Path, offset: int, nbytes: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read(nbytes)


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_safetensors_single_tensors_bit_for_bit_zero_copy():
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    with MmapBridge() as bridge:
        tensors = bridge.tensors(source)
        assert len(tensors) == 21
        assert bridge.open_shards() == [str(source.path)]
        for info in source.list_tensors():
            view = tensors[info.name]
            assert view.shape == torch.Size(info.shape)
            assert view.dtype == torch.float32
            raw_disk = _file_bytes(source.path, source.data_start + info.offset, info.nbytes)
            assert view.numpy().tobytes() == raw_disk, f"{info.name} bytes differ"


def test_sharded_and_gguf_sources_bridge_bit_for_bit():
    sharded = ShardedSource(golden_path("sharded_safetensors"))
    gguf = GGUFSource(golden_path("model_f32.gguf"))
    with MmapBridge() as bridge:
        st = bridge.tensors(sharded)
        assert len(st) == 21
        assert len(bridge.open_shards()) == 2  # both shards mmap'd once each
        for info in sharded.list_tensors():
            shard, abs_off, nbytes = sharded._by_name[info.name]
            assert st[info.name].numpy().tobytes() == _file_bytes(shard, abs_off, nbytes)
        gt = bridge.tensors(gguf)
        assert len(gt) == 21
        embed = next(t for t in gguf.list_tensors() if t.name == "model.embed_tokens.weight")
        assert gt[embed.name].numpy().tobytes() == _file_bytes(
            gguf.path, gguf.data_start + embed.offset, embed.nbytes)


def test_views_share_mmap_memory_and_zero_extra_files():
    golden = golden_path("")
    before = _snapshot(golden)
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    with MmapBridge() as bridge:
        view = bridge.tensors(source)["model.embed_tokens.weight"]
        # Storage points into the mmap, not a fresh allocation: a second view
        # of the same tensor aliases the first's storage.
        again = bridge.tensor(source, source.list_tensors()[0]
                              if source.list_tensors()[0].name == "model.embed_tokens.weight"
                              else next(t for t in source.list_tensors()
                                        if t.name == "model.embed_tokens.weight"))
        assert view.data_ptr() == again.data_ptr()
        # Read-only mapping: mutation through the mmap is refused.
        mm = bridge._mmaps[str(source.path)]
        with pytest.raises(TypeError) as exc:
            mm[0] = 0
        assert isinstance(exc.value, TypeError)
    assert _snapshot(golden) == before


def test_mmap_tensor_one_shot_helper():
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    info = next(t for t in source.list_tensors() if t.name == "model.embed_tokens.weight")
    view = mmap_tensor(source.path, source.data_start + info.offset, info.shape, info.dtype)
    assert view.shape == torch.Size((256, 64))
    assert view.numpy().tobytes() == _file_bytes(
        source.path, source.data_start + info.offset, info.nbytes)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: torch.frombuffer views over read-only mmaps are bit-for-bit, "
              "alias one storage, create zero extra files")
        print("ATLAS-128 PASS: zero-copy mmap->tensor bridge (torch.frombuffer, no disk copies)")
    raise SystemExit(rc)
