"""Native executable builder & linker (`whisper build`) using local rustc."""

from __future__ import annotations

import os
import subprocess
import uuid


def build_executable(rust_source: str, out_exe: str, release: bool = False) -> str:
    """Compile generated Rust source into a standalone runnable .exe binary."""
    out_abs = os.path.abspath(out_exe)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # Keep the transient source beside the requested output.  Using the global
    # OS temp directory fails in locked-down managed environments and can also
    # put compiler inputs outside the caller's visible build workspace.
    out_dir = os.path.dirname(out_abs)
    os.makedirs(out_dir, exist_ok=True)
    src_path = os.path.join(out_dir, f"whisper_{uuid.uuid4().hex}_main.rs")
    try:
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(rust_source)

        cmd = ["rustc", src_path, "-o", out_abs]
        if release:
            cmd.extend(["-C", "opt-level=3"])
        else:
            cmd.extend(["-C", "debuginfo=2"])

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"rustc failed ({res.returncode}): {res.stderr}")
    finally:
        try:
            os.unlink(src_path)
        except FileNotFoundError:
            pass
    return out_abs
