"""ATLAS3-192-R2: measured ATLAS tok/s versus a llama.cpp bandwidth estimate.

The ATLAS number is one live completion on port 18950. The llama.cpp
number is the memory-bound decode model over the pruned Qwen4 GGUF
and a host copy bandwidth. This file does not spawn llama-server.
"""
from __future__ import annotations

import json
import sys
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from atlas.native.gguf.quant_bench import estimate_tok_s  # noqa: E402

TOKEN = "ATLAS3-192-R2_OK"
CHAT = "http://127.0.0.1:18950/v1/chat/completions"
PRUNED = Path(r"C:\Users\Kelly\Desktop\Projects\Models\Qwen4-35B-A3B-Heretic-IQ4_XS-pruned.gguf")


class ReportError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def tokens_per_second(tokens: int, seconds: float) -> float:
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ReportError("malformed")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
        raise ReportError("malformed")
    return tokens / float(seconds)


def host_copy_gbps(nbytes: int = 64 * 1024 * 1024, repeats: int = 3) -> float:
    if nbytes < 1_000_000 or repeats < 1:
        raise ReportError("malformed")
    blob = np.ones(nbytes // 4, dtype=np.float32)
    sink = np.empty_like(blob)
    sink[:] = blob
    started = time.perf_counter()
    for _ in range(repeats):
        sink[:] = blob
    elapsed = time.perf_counter() - started
    if elapsed <= 0:
        raise ReportError("malformed")
    return (nbytes * repeats) / elapsed / 1_000_000_000


def llama_cpp_estimate(weight_bytes: int, gbps: float) -> float:
    if weight_bytes < 1 or gbps <= 0:
        raise ReportError("malformed")
    return estimate_tok_s(float(weight_bytes), gbps, efficiency=1.0)


def live_atlas(timeout: float = 45.0) -> dict:
    body = json.dumps({
        "model": "qwen3.5-9b",
        "messages": [{"role": "user", "content": "Count from 1 to 8."}],
        "max_tokens": 32,
    }).encode()
    req = urllib.request.Request(CHAT, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        payload = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    if status != 200:
        raise ReportError("malformed")
    usage = payload.get("usage") or {}
    tokens = int(usage.get("completion_tokens") or 0)
    if tokens < 1:
        text = (((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        tokens = max(1, len(text.split()))
    return {
        "status": status,
        "seconds": elapsed,
        "tokens": tokens,
        "tok_s": tokens_per_second(tokens, elapsed),
        "served": str(payload.get("model") or ""),
    }


def build_report() -> dict:
    if not PRUNED.is_file():
        raise ReportError("missing")
    atlas = live_atlas()
    gbps = host_copy_gbps()
    weight = PRUNED.stat().st_size
    llama = llama_cpp_estimate(weight, gbps)
    return {
        "atlas_tok_s": round(atlas["tok_s"], 3),
        "atlas_tokens": atlas["tokens"],
        "llama_tok_s": round(llama, 3),
        "llama_kind": "bandwidth_estimate",
        "gbps": round(gbps, 3),
        "weight_bytes": weight,
        "ratio": round(atlas["tok_s"] / llama, 3) if llama else 0.0,
    }


class ReportTests(unittest.TestCase):
    def test_rate_math_and_estimate(self):
        self.assertEqual(tokens_per_second(8, 0.4), 20.0)
        with self.assertRaises(ReportError) as bad:
            tokens_per_second(4, 0)
        self.assertEqual(bad.exception.code, "malformed")
        rate = llama_cpp_estimate(4_000_000_000, 100.0)
        self.assertEqual(rate, 25.0)

    def test_live_report_uses_the_pruned_file(self):
        report = build_report()
        self.assertGreater(report["atlas_tok_s"], 0)
        self.assertEqual(report["weight_bytes"], PRUNED.stat().st_size)
        self.assertEqual(report["llama_kind"], "bandwidth_estimate")
        self.assertGreater(report["llama_tok_s"], 0)
        self.assertNotEqual(report["atlas_tok_s"], report["llama_tok_s"])


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ReportTests)
    )
    report = build_report()
    print(
        f"atlas_tok_s={report['atlas_tok_s']} tokens={report['atlas_tokens']} "
        f"llama_tok_s={report['llama_tok_s']} gbps={report['gbps']} "
        f"weight_bytes={report['weight_bytes']} ratio={report['ratio']}"
    )
    if result.wasSuccessful():
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
