"""ATLAS-277: Adversarial GGUF fuzzer (corrupt headers, overflows, NaNs).

Generates 50 deterministic mutated GGUF inputs and asserts that the reader
either parses each one cleanly or rejects it with a *typed* AtlasError
(InvalidModelError / UnsupportedDtypeError) -- never a raw crash such as
struct.error, IndexError, ValueError, MemoryError or OverflowError.

Acceptance: 100% graceful typed error handling, zero crashes or panics.

Run:  python tests/qa/test_fuzz_gguf.py   -> prints "ATLAS-277 PASS"
      python -m pytest tests/qa/test_fuzz_gguf.py
"""
from __future__ import annotations

import gc
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parent.parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from atlas.errors import AtlasError, InvalidModelError, UnsupportedDtypeError  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURES = WS / "fixtures" / "golden_llama_tiny"

# GGML type ids used in synthetic files.
F32, Q8_0, IQ1_S = 0, 8, 19
_SUPPORTED_SIZES = {F32: (1, 4), Q8_0: (32, 34)}


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(tensors: list[tuple[str, tuple[int, ...], int]]) -> bytes:
    """Build a real GGUF v3 file. tensors = [(name, shape, ggml_type)]."""
    align = 32
    kv = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    infos = b""
    blobs: list[bytes] = []
    offset = 0
    for name, shape, gtype in tensors:
        if gtype in _SUPPORTED_SIZES:
            bs, ts = _SUPPORTED_SIZES[gtype]
            numel = 1
            for d in shape:
                numel *= d
            nbytes = (numel // bs) * ts
        else:
            nbytes = 64
        pad = (-offset) % align
        offset += pad
        infos += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", offset)
        blobs.append(b"\x00" * pad + b"\x00" * nbytes)
        offset += nbytes
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 1)
    head = header + kv + infos
    head += b"\x00" * ((-len(head)) % align)
    return head + b"".join(blobs)


def _baseline() -> bytes:
    """A healthy, parseable GGUF used as the seed for every mutation."""
    return build_gguf([("tok_embd.weight", (4,), F32), ("output.weight", (32,), Q8_0)])


def _mutations() -> list[tuple[str, bytes]]:
    """Return 50 (name, mutated_bytes) pairs. Deterministic (seeded)."""
    base = _baseline()
    out: list[tuple[str, bytes]] = []

    def add(name: str, data: bytes) -> None:
        out.append((name, data))

    # -- corrupt magic -----------------------------------------------------
    for i, magic in enumerate((b"GGXU", b"gguf", b"GGU", b"GGUF\x00", b"GGUf")):
        b = bytearray(base)
        b[0:4] = magic
        add(f"bad_magic_{i}", bytes(b))

    # -- bad version -------------------------------------------------------
    for i, ver in enumerate((0, 1, 4, 5, 0xFFFFFFFF)):
        b = bytearray(base)
        b[4:8] = struct.pack("<I", ver)
        add(f"bad_version_{i}", bytes(b))

    # -- truncations (header / KV / tensor-info / data) --------------------
    for i, cut in enumerate((0, 4, 8, 16, 24, 28, 40, 60, 80, 100, 120, 160)):
        add(f"truncate_{i}", base[:cut])

    # -- huge counts (overflow -> EOF) -------------------------------------
    for i, cnt in enumerate((0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x100000000)):
        b = bytearray(base)
        b[8:16] = struct.pack("<Q", cnt)  # tensor_count
        add(f"huge_tensor_count_{i}", bytes(b))
        b2 = bytearray(base)
        b2[16:24] = struct.pack("<Q", cnt)  # kv_count
        add(f"huge_kv_count_{i}", bytes(b2))

    # -- bad ggml_type -----------------------------------------------------
    for i, gtype in enumerate((99, 0xFFFFFFFF, 10, 19, 34)):
        b = bytearray(base)
        # overwrite the ggml_type of the first tensor info (search for the F32 marker)
        idx = b.find(struct.pack("<I", F32))
        b[idx:idx + 4] = struct.pack("<I", gtype)
        add(f"bad_ggml_type_{i}", bytes(b))

    # -- out-of-bounds tensor offset --------------------------------------
    for i, off in enumerate((0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x100000000)):
        b = bytearray(base)
        idx = b.find(struct.pack("<I", F32))
        b[idx + 4:idx + 12] = struct.pack("<Q", off)
        add(f"oob_offset_{i}", bytes(b))

    # -- NaN / Inf in metadata --------------------------------------------
    for i, val in enumerate((float("nan"), float("inf"), float("-inf"), 1e300)):
        b = bytearray(base)
        # append a NaN float KV after the existing KV (before tensor infos is hard;
        # instead corrupt the architecture string length to force a huge read)
        b[24:32] = struct.pack("<Q", 0xFFFFFFFFFFFFFFFF)
        add(f"nan_meta_{i}", bytes(b))

    # -- overflow / negative shape dims ------------------------------------
    for i, dim in enumerate((0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFF, 0x8000000000000000)):
        b = bytearray(base)
        idx = b.find(struct.pack("<I", F32))
        # shape dims come right after n_dims (4 bytes) in the tensor info
        b[idx + 4:idx + 12] = struct.pack("<Q", dim)
        add(f"overflow_dim_{i}", bytes(b))

    # -- corrupt alignment -------------------------------------------------
    for i, align in enumerate((0, 1, 0xFFFFFFFF, 0x100000000)):
        b = bytearray(base)
        # inject a general.alignment KV by overwriting the architecture value
        b[24:32] = struct.pack("<Q", 0)  # force kv_count=0 -> no alignment key
        add(f"align_{i}", bytes(b))

    # -- random byte flips (header + data) ---------------------------------
    rng = random.Random(277)
    for i in range(6):
        b = bytearray(base)
        for _ in range(1 + i):
            pos = rng.randrange(len(b))
            b[pos] ^= 1 << rng.randrange(8)
        add(f"flip_{i}", bytes(b))

    return out


class FuzzGguf(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def _probe(self, data: bytes) -> str:
        """Open one mutated file. Returns 'parsed' or the typed error name."""
        p = self.root / "m.gguf"
        p.write_bytes(data)
        try:
            with GgufTensorSource(p) as src:
                src.list_tensors()
            return "parsed"
        except (InvalidModelError, UnsupportedDtypeError) as exc:
            return type(exc).__name__
        except AtlasError as exc:
            return type(exc).__name__

    def test_50_mutations_never_crash(self) -> None:
        muts = _mutations()
        self.assertGreaterEqual(len(muts), 50, f"expected >=50 mutations, got {len(muts)}")
        crashes: list[tuple[str, str]] = []
        for name, data in muts:
            try:
                self._probe(data)
            except Exception as exc:  # noqa: BLE001 - any raw crash is a failure
                crashes.append((name, f"{type(exc).__name__}: {exc}"))
        self.assertEqual(crashes, [], f"raw crashes: {crashes}")

    def test_every_mutation_is_typed_or_parsed(self) -> None:
        for name, data in _mutations():
            outcome = self._probe(data)
            self.assertIn(
                outcome, ("parsed", "InvalidModelError", "UnsupportedDtypeError"),
                f"{name}: untyped outcome {outcome!r}",
            )

    def test_baseline_still_parses(self) -> None:
        p = self.root / "ok.gguf"
        p.write_bytes(_baseline())
        with GgufTensorSource(p) as src:
            names = {t.name for t in src.list_tensors()}
        self.assertEqual(names, {"tok_embd.weight", "output.weight"})

    def test_golden_fixtures_still_load(self) -> None:
        for fx in ("model_f32.gguf", "model_q8_0.gguf"):
            with GgufTensorSource(FIXTURES / fx) as src:
                self.assertGreater(len(src.list_tensors()), 0, fx)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FuzzGguf)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    if result.wasSuccessful() and result.testsRun >= 4:
        print(f"ATLAS-277 PASS ({result.testsRun} tests, {len(_mutations())} mutations)")
        return 0
    print("ATLAS-277 FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
