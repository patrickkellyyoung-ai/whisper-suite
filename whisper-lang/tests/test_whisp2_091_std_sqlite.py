"""Execute the self-hosted std::sqlite WAL binding checks (WHISP2-091-R2).

Runs swarm_sdk/std_sqlite.wh through the Whisper CLI. Its main() asserts: :memory:
is refused for WAL, a file database reports journal_mode wal with the configured
busy_timeout, foreign_keys and synchronous settings, committed rows are visible to
a second WAL connection, a successful transaction commits, an Err-returning
transaction rolls back and reports its own code, an SQL error inside a transaction
leaves no partial write, checkpoint succeeds, and empty SQL is refused.
"""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "swarm_sdk" / "std_sqlite.wh"


def test_std_sqlite_wal_checks_pass():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=120,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_091_R2_OK")


def test_std_sqlite_source_defines_the_binding():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for implementation in ("fn open_wal", "fn run_transaction", "fn checkpoint",
                            "fn setting", "fn remove_if_present", "pyimport whisper_lang.stdlib.sqlite_lib"):
        assert implementation in source


if __name__ == "__main__":
    test_std_sqlite_wal_checks_pass()
    test_std_sqlite_source_defines_the_binding()
    print("WHISP2-091-R2 PASS")
