import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.bin_targets import BinTarget, parse_bin_targets


def test_bin_targets_manifest():
    toml_text = """
[package]
name = "multi_cli"

[[bin]]
name = "alpha"
path = "src/alpha.wh"

[[bin]]
name = "beta"
path = "src/beta.wh"
"""
    targets = parse_bin_targets(toml_text)
    assert targets == [
        BinTarget(name="alpha", path="src/alpha.wh"),
        BinTarget(name="beta", path="src/beta.wh"),
    ]


if __name__ == "__main__":
    test_bin_targets_manifest()
    print("WHISP-267_PASS")
