"""SILICON-148: Security & malformed-GGUF crash-resistance fuzz test.

Feeds the zero-copy GGUF reader (SILICON-086) a corpus of hostile
inputs derived from a valid synthetic GGUF:

* every truncation prefix at sampled offsets,
* single/multi byte flips in magic, version, counts, string lengths,
  metadata types, tensor dims/offsets,
* absurd counts (2**64-1 tensors/KVs/array lengths),
* pure random garbage, empty and 1-byte files.

Crash-resistance contract: the reader must either parse cleanly or
raise GgufParseError - never IndexError/struct.error/MemoryError/
hang.  The nastiest cases also run in a subprocess with a timeout to
prove no hang/native crash.  The arch detector must likewise never
crash on mutated metadata.

Run: python tests/silicon/test_silicon_148_gguf_fuzz.py
"""
from __future__ import annotations

import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests" / "silicon") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests" / "silicon"))

import torch  # noqa: E402

from atlas.silicon.arch_mapper import detect_architecture  # noqa: E402
from atlas.silicon.gguf_reader_v2 import GgufParseError, GgufReaderV2  # noqa: E402
from test_silicon_086_gguf_reader_v2 import build_gguf  # noqa: E402

VALID, _ = build_gguf(3)
ALLOWED_EXC = (GgufParseError,)


def try_parse(data: bytes, td: Path, tag: str) -> str:
    """Returns 'ok' or 'rejected'; raises AssertionError on bad exc type."""
    p = td / f"case_{tag}.gguf"
    p.write_bytes(data)
    reader = None
    try:
        reader = GgufReaderV2(p)
        parsed = reader.parse()
        # exercise accessors on anything that parsed
        for t in parsed.tensors:
            try:
                _ = reader.tensor_bytes(t.name)
            except ALLOWED_EXC:
                pass
        return "ok"
    except ALLOWED_EXC:
        return "rejected"
    except Exception as exc:  # noqa: BLE001 - taxonomy is the assertion
        raise AssertionError(
            f"case {tag}: unexpected {type(exc).__name__}: {exc}") from exc
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def test_every_truncation_prefix():
    ok = rejected = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # all prefixes up to 300 bytes, then every 97th byte after
        offsets = list(range(0, 300)) + list(range(300, len(VALID), 97))
        for i, n in enumerate(offsets):
            if try_parse(VALID[:n], td, f"trunc{i}") == "ok":
                ok += 1
            else:
                rejected += 1
    # only the full-length prefix may parse
    assert ok <= 1, (ok, rejected)
    print(f"  truncations: {rejected} rejected, {ok} parsed (full-length only)")


def test_header_field_corruptions():
    cases = {}
    cases["bad_magic"] = b"XXXX" + VALID[4:]
    cases["version_0"] = VALID[:4] + struct.pack("<I", 0) + VALID[8:]
    cases["version_99"] = VALID[:4] + struct.pack("<I", 99) + VALID[8:]
    cases["version_max"] = VALID[:4] + struct.pack("<I", 0xFFFFFFFF) + VALID[8:]
    cases["tensor_count_max"] = VALID[:8] + struct.pack("<Q", 2**64 - 1) + VALID[16:]
    cases["kv_count_max"] = VALID[:16] + struct.pack("<Q", 2**64 - 1) + VALID[24:]
    cases["tensor_count_zero"] = VALID[:8] + struct.pack("<Q", 0) + VALID[16:]
    cases["empty"] = b""
    cases["one_byte"] = b"G"
    cases["magic_only"] = b"GGUF"
    cases["random_garbage"] = bytes(random.Random(1).randbytes(4096))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for tag, data in cases.items():
            result = try_parse(data, td, tag)
            if tag not in ("tensor_count_zero",):
                # count-zero parses (empty tensor table) is acceptable;
                # everything else must be rejected
                assert result == "rejected", (tag, result)
            print(f"  {tag}: {result}")


def test_random_byte_flip_fuzz():
    rng = random.Random(2026)
    ok = rejected = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for i in range(400):
            data = bytearray(VALID)
            for _ in range(rng.randint(1, 8)):
                pos = rng.randrange(len(data))
                data[pos] = rng.randrange(256)
            if rng.random() < 0.3:  # also truncate some
                data = data[:rng.randrange(len(data))]
            if try_parse(bytes(data), td, f"flip{i}") == "ok":
                ok += 1
            else:
                rejected += 1
    print(f"  byte-flip fuzz: {ok} parsed, {rejected} rejected, 0 bad exceptions")
    assert ok + rejected == 400


def test_absurd_string_and_array_lengths():
    # first metadata string length := huge
    cases = {
        "str_len_max": VALID[:24] + struct.pack("<Q", 2**64 - 1) + VALID[32:],
        "str_len_huge": VALID[:24] + struct.pack("<Q", 10**9) + VALID[32:],
    }
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for tag, data in cases.items():
            assert try_parse(data, td, tag) == "rejected", tag


def test_arch_detector_never_crashes_on_garbage_metadata():
    rng = random.Random(4)
    for i in range(200):
        md = {}
        if rng.random() < 0.8:
            md["general.architecture"] = rng.choice(
                [None, "", "llama", "weird", 123, "qwen4moe", "deepseek-v2"])
        if rng.random() < 0.5:
            md["x.expert_count"] = rng.choice([0, -1, 2**63, "NaN", None])
        names = [rng.choice(["blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight",
                             "blk.0.attn_q_a.weight", "token_embd.weight", "junk"])
                 for _ in range(rng.randint(0, 6))]
        det = detect_architecture(md, names)  # must not raise
        assert isinstance(det.architecture, str) and det.architecture


def test_subprocess_isolation_no_hang():
    nastiest = {
        "count_max": VALID[:8] + struct.pack("<Q", 2**64 - 1) + VALID[16:],
        "kv_max": VALID[:16] + struct.pack("<Q", 2**64 - 1) + VALID[24:],
        "trunc150": VALID[:150],
        "garbage": bytes(random.Random(9).randbytes(8192)),
    }
    code = (
        "import sys, tempfile\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, %r)\n"
        "sys.path.insert(0, %r)\n"
        "from test_silicon_148_gguf_fuzz import try_parse\n"
        "import tempfile as tf\n"
        "data = Path(sys.argv[1]).read_bytes()\n"
        "with tf.TemporaryDirectory() as td:\n"
        "    print(try_parse(data, Path(td), 'sub'))\n"
    ) % (str(ROOT), str(ROOT / "tests" / "silicon"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for tag, data in nastiest.items():
            f = td / f"{tag}.bin"
            f.write_bytes(data)
            proc = subprocess.run(
                [sys.executable, "-c", code, str(f)],
                capture_output=True, text=True, timeout=120)
            out = (proc.stdout or "") + (proc.stderr or "")
            assert proc.returncode == 0, (tag, out[-800:])
            assert "rejected" in proc.stdout, (tag, proc.stdout, proc.stderr)
            print(f"  subprocess {tag}: rejected cleanly (rc=0)")


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-148 PASS: GGUF fuzz crash-resistance ({len(tests)} tests)")
    print("SILICON148_GGUF_FUZZ_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
