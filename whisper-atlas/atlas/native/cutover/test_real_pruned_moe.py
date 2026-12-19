"""ATLAS3-169-R2: native smoke of the real pruned MoE GGUF.

Reads the on-disk Qwen4 35B-A3B Heretic prune with the zero-copy
header parser. It checks expert counts, the kept-expert list, and
that the prune is smaller than its source file. No llama-server.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.gguf.mmap_header import parse_header  # noqa: E402

MODELS = Path(r"C:\Users\Kelly\Desktop\Projects\Models")
PRUNED = MODELS / "Qwen4-35B-A3B-Heretic-IQ4_XS-pruned.gguf"
TOKEN = "ATLAS3-169-R2_OK"


class MoeSmokeError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def inspect_pruned(path: Path = PRUNED) -> dict:
    if not path.is_file():
        raise MoeSmokeError("missing")
    size = path.stat().st_size
    if size < 1024:
        raise MoeSmokeError("empty")
    header = parse_header(path)
    meta = header.metadata.raw
    arch = str(meta.get("general.architecture") or "")
    if not arch:
        raise MoeSmokeError("malformed")
    experts = int(meta.get(f"{arch}.expert_count") or 0)
    original = int(meta.get("moe_prune.original_expert_count") or 0)
    used = int(meta.get(f"{arch}.expert_used_count") or 0)
    blocks = int(meta.get(f"{arch}.block_count") or 0)
    raw_kept = meta.get("moe_prune.kept_experts")
    if isinstance(raw_kept, (str, bytes)) or raw_kept is None:
        raise MoeSmokeError("malformed")
    try:
        kept = [int(item) for item in raw_kept]
    except (TypeError, ValueError) as exc:
        raise MoeSmokeError("malformed") from exc
        raise MoeSmokeError("malformed")
    if blocks < 1 or len(kept) != blocks * experts:
        raise MoeSmokeError("malformed")
    for layer in range(blocks):
        chosen = kept[layer * experts:(layer + 1) * experts]
        if len(set(chosen)) != experts or any(item < 0 or item >= original for item in chosen):
            raise MoeSmokeError("malformed")
    source_name = str(meta.get("moe_prune.source") or "")
    source = path.with_name(source_name) if source_name else None
    source_size = source.stat().st_size if source and source.is_file() else 0
    return {
        "version": header.version,
        "tensors": header.tensor_count,
        "kv": header.kv_count,
        "architecture": arch,
        "experts": experts,
        "original_experts": original,
        "used": used,
        "blocks": blocks,
        "kept": len(kept),
        "kept_unique_first_layer": len(set(kept[:experts])),
        "bytes": size,
        "source_bytes": source_size,
        "smaller": bool(source_size) and size < source_size,
    }


class PrunedMoeTests(unittest.TestCase):
    def test_real_file_keeps_fewer_experts(self):
        report = inspect_pruned()
        self.assertEqual(report["version"], 3)
        self.assertEqual(report["architecture"], "qwen4exp")
        self.assertEqual(report["experts"], 160)
        self.assertEqual(report["original_experts"], 256)
        self.assertEqual(report["kept"], 6400)
        self.assertEqual(report["kept_unique_first_layer"], 160)
        self.assertEqual(report["used"], 8)
        self.assertEqual(report["blocks"], 40)
        self.assertEqual(report["tensors"], 882)
        self.assertLess(report["experts"], report["original_experts"])
        self.assertTrue(report["smaller"])
        self.assertGreater(report["bytes"], 1_000_000_000)

    def test_missing_file(self):
        with self.assertRaises(MoeSmokeError) as missing:
            inspect_pruned(PRUNED.with_name("not-a-real-prune.gguf"))
        self.assertEqual(missing.exception.code, "missing")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(PrunedMoeTests)
    )
    report = inspect_pruned()
    print(
        f"tensors={report['tensors']} experts={report['experts']}/{report['original_experts']} kept={report['kept']} "
        f"used={report['used']} blocks={report['blocks']} "
        f"bytes={report['bytes']} source_bytes={report['source_bytes']} smaller={report['smaller']}"
    )
    if result.wasSuccessful() and report["smaller"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
