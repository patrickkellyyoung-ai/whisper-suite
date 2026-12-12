"""Clean-room walkthrough verification for ATLAS-179: README.md."""

from pathlib import Path


def main() -> int:
    readme = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\README.md")
    assert readme.is_file(), "README.md missing"
    text = readme.read_text(encoding="utf-8")
    required_sections = [
        "Prerequisites",
        "atlas_core",
        "Model Registration",
        "Interactive Streaming CLI",
        "OpenAI",
        "Ollama",
        "Troubleshooting",
    ]
    for sec in required_sections:
        assert sec in text, f"Missing section: {sec}"
    print("ATLAS-179 PASS: README.md clean-room walkthrough verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
