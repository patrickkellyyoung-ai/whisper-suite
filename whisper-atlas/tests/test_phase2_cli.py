"""Tests for ATLAS-428 (atlas/cli/phase2_cli.py)."""

import json
import subprocess
import sys

CLI_PATH = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\cli\phase2_cli.py"


def test_phase2_cli_commands() -> None:
    for args, key, expected in [
        (["plan", "model.gguf", "--gpu-layers", "24", "--kv-quant", "q8_0"], "kv_quant", "q8_0"),
        (["serve", "model.gguf", "--gpu-layers", "16", "--kv-quant", "q4_0", "--port", "11435"], "gpu_layers", 16),
        (["compat", "nonexistent.gguf"], "supported", False),
    ]:
        res = subprocess.run([sys.executable, CLI_PATH, *args], capture_output=True, text=True)
        assert res.returncode == 0, f"CLI failed for {args}: {res.stderr}"
        data = json.loads(res.stdout)
        assert data[key] == expected, f"Expected {key}={expected}, got {data}"


if __name__ == "__main__":
    test_phase2_cli_commands()
    print("ATLAS-428 PASS: phase2_cli.py plan/serve/compat commands exited 0")