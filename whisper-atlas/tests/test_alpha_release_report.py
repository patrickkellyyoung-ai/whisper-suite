"""Executable test for ATLAS-302 (reports/ATLAS_ALPHA_RELEASE_REPORT.md)."""

import os

REPORT_PATH = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\reports\ATLAS_ALPHA_RELEASE_REPORT.md"


def main() -> int:
    assert os.path.isfile(REPORT_PATH), f"Missing {REPORT_PATH}"
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    for section in (
        "Whisper ATLAS Alpha Release Report",
        "Native Rust/CUDA Backend",
        "Reference-Based SQLite WAL Registry",
        "WhisperAI Dark-Mode Web Dashboard",
        "Verification",
    ):
        assert section in text, f"Missing section: {section}"

    print("ATLAS-302 PASS: ATLAS_ALPHA_RELEASE_REPORT.md verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
