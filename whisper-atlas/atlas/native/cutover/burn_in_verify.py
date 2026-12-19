"""ATLAS3-199-R2: ten-minute live burn-in against ATLAS on port 18950.

The clock is wall time. Each probe is a real HTTP call: model list,
and every third probe a short completion. No llama-server is spawned.
"""
from __future__ import annotations

import json
import time
import unittest
import urllib.error
import urllib.request

TOKEN = "ATLAS3-199-R2_OK"
MODELS = "http://127.0.0.1:18950/v1/models"
CHAT = "http://127.0.0.1:18950/v1/chat/completions"
BURN_SECONDS = 600.0


class BurnError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def summarize(samples_ms: list[float], failures: int) -> dict:
    if not samples_ms and failures == 0:
        raise BurnError("empty")
    if any(isinstance(sample, bool) or not isinstance(sample, (int, float)) or sample <= 0 for sample in samples_ms):
        raise BurnError("malformed")
    if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
        raise BurnError("malformed")
    ordered = sorted(float(sample) for sample in samples_ms)
    total = len(ordered) + failures
    mean = sum(ordered) / len(ordered) if ordered else 0.0
    return {
        "ok": failures == 0 and len(ordered) > 0,
        "requests": total,
        "failures": failures,
        "min_ms": round(ordered[0], 2) if ordered else 0.0,
        "max_ms": round(ordered[-1], 2) if ordered else 0.0,
        "mean_ms": round(mean, 2),
    }


def _get(url: str, timeout: float) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        if resp.status != 200:
            raise BurnError("malformed")
        resp.read()


def _chat(timeout: float) -> None:
    body = json.dumps({
        "model": "qwen3.5-9b",
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 8,
    }).encode()
    req = urllib.request.Request(CHAT, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise BurnError("malformed")
        payload = json.loads(resp.read().decode("utf-8"))
    content = (((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise BurnError("empty")


def burn(seconds: float = BURN_SECONDS, gap: float = 3.0) -> dict:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
        raise BurnError("malformed")
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or gap <= 0:
        raise BurnError("malformed")
    deadline = time.monotonic() + float(seconds)
    samples: list[float] = []
    failures = 0
    index = 0
    while time.monotonic() < deadline:
        index += 1
        started = time.perf_counter()
        try:
            if index % 3 == 0:
                _chat(timeout=40.0)
            else:
                _get(MODELS, timeout=8.0)
            samples.append((time.perf_counter() - started) * 1000.0)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, BurnError):
            failures += 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(gap, remaining))
    if not samples and failures == 0:
        raise BurnError("empty")
    report = summarize(samples, failures)
    report["seconds"] = round(float(seconds), 3)
    return report


class BurnTests(unittest.TestCase):
    def test_summary_math(self):
        report = summarize([12.5, 10.0, 15.25], 0)
        self.assertEqual(report["requests"], 3)
        self.assertEqual(report["min_ms"], 10.0)
        self.assertEqual(report["max_ms"], 15.25)
        self.assertEqual(report["mean_ms"], 12.58)
        self.assertTrue(report["ok"])
        failed = summarize([4.0], 2)
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["requests"], 3)
        with self.assertRaises(BurnError) as empty:
            summarize([], 0)
        self.assertEqual(empty.exception.code, "empty")
        with self.assertRaises(BurnError) as bad:
            burn(0)
        self.assertEqual(bad.exception.code, "malformed")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BurnTests)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)
    report = burn(BURN_SECONDS)
    print(
        f"seconds={report['seconds']} requests={report['requests']} failures={report['failures']} "
        f"min_ms={report['min_ms']} max_ms={report['max_ms']} mean_ms={report['mean_ms']} ok={report['ok']}"
    )
    if report["ok"] and report["seconds"] >= 600:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
