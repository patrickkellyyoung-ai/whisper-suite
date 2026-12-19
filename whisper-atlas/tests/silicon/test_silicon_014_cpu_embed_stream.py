"""Actual GGUF row reads, independent Q8 math, and live two-GPU DMA."""
import struct
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas.silicon.cpu_embed_stream import CPUEmbeddingStreamer, EmbeddingError
from atlas.sources.gguf_source import GgufTensorSource


def write_gguf(path, dtype, width, vocabulary, payload):
    name = b"token_embd.weight"
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, width, vocabulary, dtype, 0)
    path.write_bytes(header + b"\0" * (-len(header) % 32) + payload)
    return path


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_actual_gguf_rows_are_ordered_independent_and_bounded(tmp_path, dtype):
    values = (np.arange(7 * 64, dtype=np.float32).reshape(7, 64) - 100) / 8
    if dtype == "F32":
        payload, type_id, expected = values.astype("<f4").tobytes(), 0, values
    elif dtype == "F16":
        payload, type_id, expected = values.astype("<f2").tobytes(), 1, values
    else:
        words = values.view(np.uint32) >> 16
        payload, type_id = words.astype("<u2").tobytes(), 30
        expected = (words << 16).view(np.float32)
    path = write_gguf(tmp_path / f"{dtype}.gguf", type_id, 64, 7, payload)
    with CPUEmbeddingStreamer.open(path, max_batch=3) as table:
        actual = table.fetch_cpu([6, 0, 6])
        np.testing.assert_array_equal(actual, expected[[6, 0, 6]])
        actual[0, 0] = -999
        assert table.fetch_cpu([6])[0, 0] == expected[6, 0]
        assert table.fetch_cpu([]).shape == (0, 64)
        for tokens in ([7], [-1], [True], [1.5], [0] * 4):
            with pytest.raises(EmbeddingError):
                table.fetch_cpu(tokens)
        np.testing.assert_array_equal(table.fetch_cuda([6, 0]).cpu().numpy(), expected[[6, 0]])
    path.unlink()
    with pytest.raises(EmbeddingError, match="closed"):
        table.fetch_cpu([0])


def q8_fixture(tmp_path):
    payload, expected = bytearray(), []
    for row in range(5):
        decoded = []
        for block in range(2):
            scale = (row + block + 1) / 8
            quantized = [((row * 13 + block * 17 + i) % 255) - 127 for i in range(32)]
            payload.extend(struct.pack("<e32b", scale, *quantized))
            decoded.extend(scale * value for value in quantized)
        expected.append(decoded)
    return write_gguf(tmp_path / "q8.gguf", 8, 64, 5, payload), np.asarray(expected, dtype=np.float32)


def test_q8_block_math_and_borrowed_source_lifetime(tmp_path):
    path, expected = q8_fixture(tmp_path)
    with GgufTensorSource(path) as source:
        table = CPUEmbeddingStreamer(source, max_batch=4)
        np.testing.assert_array_equal(table.fetch_cpu([4, 1, 0]), expected[[4, 1, 0]])
        table.close()
        assert source.list_tensors()[0].name == "token_embd.weight"
        view = source.read_tensor_view("token_embd.weight")
        assert len(view) == len(path.read_bytes()) - source.tensor_byte_range("token_embd.weight")[0]
        view.release()


def test_actual_cuda_staging_on_both_live_devices(tmp_path):
    assert torch.cuda.device_count() >= 2, "acceptance requires the two live CUDA devices"
    path, expected = q8_fixture(tmp_path)
    with CPUEmbeddingStreamer.open(path, max_batch=4) as table:
        for device in (0, 1):
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.device(device), torch.cuda.stream(stream):
                for ids in ([4, 0, 1], [2, 2]):
                    actual = table.fetch_cuda(ids, device=device)
                    assert actual.device.index == device
                    np.testing.assert_array_equal(actual.cpu().numpy(), expected[list(ids)])
    path.unlink()
    print("SILICON-014: real Q8_0 rows matched CPU oracle on cuda:0 and cuda:1")


def test_large_table_only_materializes_requested_rows(tmp_path):
    vocabulary, width = 250_000, 64
    path = write_gguf(tmp_path / "large.gguf", 0, width, vocabulary, b"")
    data_offset = path.stat().st_size
    last = [(index - 32) / 4 for index in range(width)]
    with path.open("r+b") as handle:
        handle.truncate(data_offset + vocabulary * width * 4)
        handle.seek(data_offset + (vocabulary - 1) * width * 4)
        handle.write(struct.pack("<64f", *last))
    with CPUEmbeddingStreamer.open(path, max_batch=3) as table:
        tracemalloc.start()
        try:
            actual = table.fetch_cpu([vocabulary - 1, 0, vocabulary - 1])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(actual, np.asarray([last, [0] * width, last], dtype=np.float32))
        assert peak < 1024 * 1024, f"row fetch materialized too much memory: {peak}"
    path.unlink()
    print(f"SILICON-014: 64 MB table, three rows, Python allocation peak {peak} bytes")


def test_rejected_open_releases_file_and_rejects_unknown_formats(tmp_path):
    path = write_gguf(tmp_path / "unsupported.gguf", 2, 32, 1, b"\0" * 18)
    with pytest.raises(EmbeddingError, match="unsupported"):
        CPUEmbeddingStreamer.open(path)
    path.unlink()
    path = write_gguf(tmp_path / "missing.gguf", 0, 32, 1, b"\0" * 128)
    with pytest.raises(KeyError, match="not found"):
        CPUEmbeddingStreamer.open(path, tensor="missing")
    path.unlink()


def main():
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-014 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
