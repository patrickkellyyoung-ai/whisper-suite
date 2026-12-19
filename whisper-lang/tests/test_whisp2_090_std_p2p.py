"""Execute the self-hosted std::p2p bus client checks (WHISP2-090-R2).

Runs swarm_sdk/std_p2p.wh through the Whisper CLI. Its main() asserts: per-sender
sequence numbers, sender exclusion from its own topic, topic isolation,
unsubscribe, length-prefixed frames carrying newlines and tabs, rejection of
truncated frames, receiver-side duplicate and gap handling, and name validation.
"""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "swarm_sdk" / "std_p2p.wh"


def test_std_p2p_runtime_checks_pass():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=120,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_090_R2_OK")


def test_std_p2p_source_defines_the_bus_api():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for implementation in ("fn make_bus", "fn subscribe", "fn publish", "fn poll",
                            "fn encode_frame", "fn decode_frame", "fn accept",
                            "fn check_name"):
        assert implementation in source


if __name__ == "__main__":
    test_std_p2p_runtime_checks_pass()
    test_std_p2p_source_defines_the_bus_api()
    print("WHISP2-090-R2 PASS")
