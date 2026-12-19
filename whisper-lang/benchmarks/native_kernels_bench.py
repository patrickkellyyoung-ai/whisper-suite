"""WHISP-269: Native `.exe` vs Python speed benchmark suite (5 kernels)."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KernelResult:
    name: str
    python_ms: float
    native_ms: float | None
    speedup: float | None


def _py_prime_sieve(limit: int = 5000) -> int:
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = [False] * len(range(i * i, limit + 1, i))
    return sum(sieve)


def _py_matmul(n: int = 24) -> int:
    a = [[(i + j) % 7 for j in range(n)] for i in range(n)]
    b = [[(i * j) % 5 for j in range(n)] for i in range(n)]
    c = [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return c[0][0]


def _py_json_parse() -> int:
    payload = json.dumps({"items": [{"id": i, "ok": i % 2 == 0} for i in range(200)]})
    data = json.loads(payload)
    return len(data["items"])


def _py_word_count() -> int:
    text = ("whisper native compiler speed test " * 400).strip()
    return len(text.split())


def _py_sort() -> int:
    arr = list(range(3000, 0, -1))
    arr.sort()
    return arr[0]


def run_benchmarks(with_native: bool = True) -> list[KernelResult]:
    kernels = [
        ("prime_sieve", _py_prime_sieve),
        ("matmul", _py_matmul),
        ("json_parse", _py_json_parse),
        ("word_count", _py_word_count),
        ("sort", _py_sort),
    ]
    native_times: dict[str, float] = {}
    if with_native and shutil.which("rustc"):
        native_times = _run_native_rust_kernels()

    results: list[KernelResult] = []
    for name, fn in kernels:
        t0 = time.perf_counter()
        fn()
        py_ms = (time.perf_counter() - t0) * 1000.0
        nat_ms = native_times.get(name)
        spd = (py_ms / nat_ms) if (nat_ms and nat_ms > 0) else None
        results.append(KernelResult(name=name, python_ms=py_ms, native_ms=nat_ms, speedup=spd))
    return results


def _run_native_rust_kernels() -> dict[str, float]:
    rust_src = r"""
use std::time::Instant;
fn main() {
    let t0 = Instant::now();
    let mut sieve = vec![true; 5001];
    sieve[0] = false; sieve[1] = false;
    for i in 2..=70 {
        if sieve[i] {
            let mut j = i * i;
            while j <= 5000 { sieve[j] = false; j += i; }
        }
    }
    let _p: usize = sieve.iter().filter(|&&b| b).count();
    let d0 = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let n = 24usize;
    let mut acc = 0usize;
    for i in 0..n { for j in 0..n { for k in 0..n { acc += ((i+k)%7)*((k*j)%5); } } }
    let d1 = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let s = "{\"a\":1,\"b\":[1,2,3]}".repeat(20);
    let _c = s.matches(':').count();
    let d2 = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let txt = "whisper native compiler speed test ".repeat(400);
    let _w = txt.split_whitespace().count();
    let d3 = t3.elapsed().as_secs_f64() * 1000.0;

    let t4 = Instant::now();
    let mut arr: Vec<i32> = (1..=3000).rev().collect();
    arr.sort();
    let d4 = t4.elapsed().as_secs_f64() * 1000.0;

    println!("{} {} {} {} {} {}", d0, d1, d2, d3, d4, acc + arr[0] as usize);
}
"""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rs = tmp / "bench.rs"
        exe = tmp / "bench.exe"
        rs.write_text(rust_src, encoding="utf-8")
        subprocess.run([shutil.which("rustc"), str(rs), "-O", "-o", str(exe)], check=True, capture_output=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip().split()
        return {
            "prime_sieve": float(out[0]),
            "matmul": float(out[1]),
            "json_parse": float(out[2]),
            "word_count": float(out[3]),
            "sort": float(out[4]),
        }
