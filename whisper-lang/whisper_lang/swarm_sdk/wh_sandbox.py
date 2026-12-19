"""Deterministic resource-limited executor for Whisper `.wh` programs."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
from whisper_lang.frontend.lexer import LexerError, tokenize

PASS_TOKEN = "WH_SANDBOX_PASS"
MAX_SOURCE_BYTES = 1_000_000
MAX_OUTPUT_BYTES = 256_000

_CHILD = r'''import json, random, sys
root = sys.argv[1]
sys.path.insert(0, root)
random.seed(0)
source = sys.stdin.read()
class LimitedWriter:
    def __init__(self, stream, cap): self.stream, self.cap, self.used = stream, cap, 0
    def write(self, text):
        raw = text.encode("utf-8", errors="replace")
        remain = self.cap - self.used
        if remain <= 0: raise SystemExit(124)
        if len(raw) > remain:
            self.stream.write(raw[:remain].decode("utf-8", errors="ignore")); self.stream.flush()
            raise SystemExit(124)
        self.used += len(raw); return self.stream.write(text)
    def flush(self): return self.stream.flush()
    def isatty(self): return False
sys.stdout = LimitedWriter(sys.stdout, int(sys.argv[2]))
from pathlib import Path

from whisper_lang.vm.full_runtime import run_whisper_program
run_whisper_program(source, source_path=Path("sandbox_case.wh"), call_main=True)
'''


class SandboxError(ValueError):
    pass


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    returncode: int
    timed_out: bool
    elapsed_seconds: float
    output: str
    error: str
    cpu_limit_seconds: float
    memory_limit_bytes: int
    output_limit_bytes: int


def _validate(source: str, timeout: float, memory_mb: int, output_bytes: int) -> None:
    if not isinstance(source, str) or not source.strip():
        raise SandboxError("source must be non-empty text")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise SandboxError(f"source exceeds {MAX_SOURCE_BYTES} bytes")
    if isinstance(timeout, bool) or not math.isfinite(timeout) or not 0.1 <= timeout <= 300:
        raise SandboxError("timeout must be finite and in [0.1, 300] seconds")
    if type(memory_mb) is not int or not 64 <= memory_mb <= 8192:
        raise SandboxError("memory_mb must be an integer in [64, 8192]")
    if type(output_bytes) is not int or not 1 <= output_bytes <= MAX_OUTPUT_BYTES:
        raise SandboxError(f"output_bytes must be in [1, {MAX_OUTPUT_BYTES}]")
    try:
        tokens = tokenize(source)
    except LexerError as exc:
        raise SandboxError(f"invalid Whisper source: {exc}") from exc
    blocked = {"import", "from", "open", "exec", "eval", "compile", "__import__",
               "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint"}
    for token in tokens:
        if token.lexeme in blocked:
            raise SandboxError(f"sandbox does not allow host access token {token.lexeme!r}")


def _windows_job(process: subprocess.Popen, memory_limit_bytes: int,
                 cpu_limit_seconds: float):
    """Assign the waiting child to a Windows Job Object with CPU/RAM caps."""
    import ctypes
    from ctypes import wintypes

    SIZE_T = ctypes.c_size_t
    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in
                    ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                     "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", SIZE_T), ("MaximumWorkingSetSize", SIZE_T),
                    ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", SIZE_T),
                    ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class EXT_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", SIZE_T), ("JobMemoryLimit", SIZE_T),
                    ("PeakProcessMemoryUsed", SIZE_T), ("PeakJobMemoryUsed", SIZE_T)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
    info = EXT_LIMIT()
    info.BasicLimitInformation.LimitFlags = 0x100 | 0x4  # PROCESS_MEMORY | JOB_TIME
    info.BasicLimitInformation.PerJobUserTimeLimit = int(cpu_limit_seconds * 10_000_000)
    info.ProcessMemoryLimit = memory_limit_bytes
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        kernel.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
    if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(process._handle)):
        kernel.CloseHandle(job)
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
    return job


def run_source(source: str, *, timeout: float = 5.0, memory_mb: int = 256,
               output_bytes: int = 16_384) -> SandboxResult:
    _validate(source, timeout, memory_mb, output_bytes)
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
           "WINDIR": os.environ.get("WINDIR", ""), "PYTHONHASHSEED": "0",
           "PYTHONIOENCODING": "utf-8"}
    preexec = None
    if os.name != "nt":
        import resource
        cpu_seconds = max(1, math.ceil(timeout))
        mem_bytes = memory_mb * 1024 * 1024
        def set_limits():
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        preexec = set_limits
    started = __import__("time").perf_counter()
    proc = subprocess.Popen([sys.executable, "-I", "-c", _CHILD, str(ROOT), str(output_bytes)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", env=env,
                            preexec_fn=preexec)
    job = None
    try:
        if os.name == "nt":
            job = _windows_job(proc, memory_mb * 1024 * 1024, timeout)
        stdout, stderr = proc.communicate(source, timeout=timeout)
        elapsed = __import__("time").perf_counter() - started
        return SandboxResult(proc.returncode == 0, int(proc.returncode or 0), False,
                             elapsed, stdout, stderr[-4000:], timeout,
                             memory_mb * 1024 * 1024, output_bytes)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        elapsed = __import__("time").perf_counter() - started
        return SandboxResult(False, int(proc.returncode or -1), True, elapsed,
                             stdout, stderr[-4000:], timeout, memory_mb * 1024 * 1024,
                             output_bytes)
    finally:
        if job:
            import ctypes
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(job)


def run_file(path: str | Path, **limits) -> SandboxResult:
    file_path = Path(path)
    try:
        source = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SandboxError(f"cannot read source {file_path}: {exc}") from exc
    return run_source(source, **limits)


def main(argv: Sequence[str] | None = None) -> int:
    import unittest

    class SandboxTests(unittest.TestCase):
        def test_successful_program_and_deterministic_output(self):
            source = "fn main():\n    print(6 * 7)\n"
            first, second = run_source(source), run_source(source)
            self.assertTrue(first.ok, first)
            self.assertEqual(first.output, second.output)
            self.assertIn("42", first.output)

        def test_cpu_timeout_is_killed(self):
            source = "fn main():\n    while true:\n        let x = 1\n"
            result = run_source(source, timeout=0.2, memory_mb=256)
            self.assertTrue(result.timed_out, result)

        def test_caps_and_bad_source_are_validated(self):
            for kwargs in ({"timeout": 0}, {"memory_mb": 32}, {"memory_mb": True},
                           {"output_bytes": MAX_OUTPUT_BYTES + 1}):
                with self.assertRaises(SandboxError):
                    run_source("fn main():\n    print(1)\n", **kwargs)
            with self.assertRaises(SandboxError):
                run_source("")
            with self.assertRaisesRegex(SandboxError, "does not allow host access"):
                run_source("import os\n")
            with self.assertRaisesRegex(SandboxError, "does not allow host access"):
                run_source("fn main():\n    open('secret.txt')\n")

        def test_output_cap_is_enforced(self):
            source = "fn main():\n    print('x' * 5000)\n"
            result = run_source(source, output_bytes=256, timeout=5)
            self.assertFalse(result.ok)
            self.assertLessEqual(len(result.output.encode("utf-8")), 256)

        def test_address_space_cap_rejects_large_allocation(self):
            source = "fn main():\n    let data = [0] * 20000000\n    print(len(data))\n"
            result = run_source(source, timeout=3, memory_mb=64)
            self.assertFalse(result.ok)
            self.assertIn("MemoryError", result.error)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(SandboxTests))
    if result.wasSuccessful():
        print(PASS_TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
