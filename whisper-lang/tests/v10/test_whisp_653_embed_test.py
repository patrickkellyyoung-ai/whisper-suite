"""Real WEMB1 assets survive a native .exe after source assets are removed.

The native fixture embeds and emits bundle bytes via Rust include_bytes!;
Whisper's actual EmbeddedAssets reader verifies/decompresses the recovered data.
This tests the bundle/native artifact boundary, not unimplemented compiler hooks.
"""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.codegen.embed_assets import AssetBundle, EmbedError, EmbeddedAssets, build_bundle, embed_file, embed_text


@pytest.fixture(scope="module")
def native_recovered_bundle(tmp_path_factory):
    work = tmp_path_factory.mktemp("native_embedded_assets")
    assets = work / "assets"
    (assets / "nested").mkdir(parents=True)
    expected = {
        "nested/banner.txt": ("Whisper embedded text: caf\u00e9\n" * 200).encode("utf-8"),
        "raw.bin": bytes(range(256)),
    }
    for name, data in expected.items():
        (assets / name).write_bytes(data)
    bundle = work / "app.assets"
    built = build_bundle(assets, bundle)
    assert {name: embed_file(name, assets=built) for name in built.names()} == expected
    packed = bundle.read_bytes()
    # The repeated text genuinely takes the compressed storage path.
    assert len(packed) < sum(len(data) for data in expected.values())
    source = work / "native.rs"
    source.write_text(
        "use std::io::{self, Write};\n"
        f"static BUNDLE: &[u8] = include_bytes!({json.dumps(str(bundle))});\n"
        "fn main() { io::stdout().write_all(BUNDLE).expect(\"write embedded bytes\"); }\n",
        encoding="utf-8",
    )
    executable = work / "embedded.exe"
    subprocess.run(["rustc", str(source), "-o", str(executable)], capture_output=True,
                   text=True, check=True, timeout=60)
    bundle.unlink()
    source.unlink()
    for name in expected:
        (assets / name).unlink()
    outside = work / "unrelated_cwd"
    outside.mkdir()
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    result = subprocess.run([str(executable)], cwd=outside, env=env, capture_output=True,
                            check=True, timeout=5)
    assert result.stdout == packed
    assert not bundle.exists() and all(not (assets / name).exists() for name in expected)
    return result.stdout, expected


def test_native_executable_recovers_every_actual_asset(native_recovered_bundle):
    packed, expected = native_recovered_bundle
    recovered = EmbeddedAssets.from_bytes(packed)
    assert recovered.names() == sorted(expected)
    for name, data in expected.items():
        assert embed_file(name, assets=recovered) == data
    assert embed_text("nested/banner.txt", assets=recovered).startswith("Whisper embedded text: caf\u00e9")
    with pytest.raises(EmbedError, match="not in bundle"):
        embed_file("not-present.bin", assets=recovered)


def test_recovered_native_bytes_detect_corruption(native_recovered_bundle):
    packed, _ = native_recovered_bundle
    damaged = bytearray(packed)
    damaged[-1] ^= 0xFF
    with pytest.raises(EmbedError, match="CRC|corrupt"):
        EmbeddedAssets.from_bytes(damaged)
    with pytest.raises(EmbedError):
        EmbeddedAssets.from_bytes(packed[:20])
    with pytest.raises(EmbedError, match="magic"):
        EmbeddedAssets.from_bytes(b"invalid" + packed)


def test_bundle_order_is_deterministic_and_builder_rejects_escape_names(tmp_path):
    values = {"b.bin": b"real b", "a.txt": b"real a"}
    first, second = AssetBundle(), AssetBundle()
    for name, data in values.items():
        first.add_bytes(name, data)
    for name, data in reversed(list(values.items())):
        second.add_bytes(name, data)
    first_path, second_path = tmp_path / "first.assets", tmp_path / "second.assets"
    first.write(first_path)
    second.write(second_path)
    assert first_path.read_bytes() == second_path.read_bytes()
    for name in ("../escape", "/absolute", r"C:\escape", "a//b"):
        with pytest.raises(EmbedError):
            AssetBundle().add_bytes(name, b"real payload")
    with pytest.raises(EmbedError, match="duplicate"):
        first.add_bytes("a.txt", b"duplicate")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-653 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
