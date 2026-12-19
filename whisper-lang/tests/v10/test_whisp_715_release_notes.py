"""Hash real artifacts and verify generated release notes and executable CLI."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_v1_release_notes.py"
spec = spec_from_file_location("whisp_715_generator", SCRIPT)
module = module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
generate_release = module.generate_release


def test_real_streamed_artifacts_hashes_sizes_and_reproducibility(tmp_path):
    first, second = tmp_path / "compiler.zip", tmp_path / "IDE [optional].zip"
    first.write_bytes(bytes(range(256)) * 5000)
    second.write_bytes(b"real independent artifact")
    manifest, notes = generate_release([first, second], tmp_path / "out", summary="Verified local build artifacts.")
    expected = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                       for p in sorted([first, second], key=lambda p: p.name))
    assert manifest.read_text() == expected
    content = notes.read_text()
    assert "IDE%20%5Boptional%5D.zip" in content
    assert str(first.stat().st_size) in content and hashlib.sha256(first.read_bytes()).hexdigest() in content
    before = manifest.read_bytes(), notes.read_bytes()
    generate_release([second, first], tmp_path / "out", summary="Verified local build artifacts.")
    assert before == (manifest.read_bytes(), notes.read_bytes())


def test_invalid_artifacts_do_not_produce_success_outputs(tmp_path):
    empty = tmp_path / "empty.zip"
    empty.write_bytes(b"")
    out = tmp_path / "out"
    for paths in ([], [empty], [tmp_path / "missing.zip"]):
        with pytest.raises((ValueError, FileNotFoundError)):
            generate_release(paths, out)
        assert not out.exists()
    artifact = tmp_path / "real.zip"
    artifact.write_bytes(b"actual")
    with pytest.raises(ValueError):
        generate_release([artifact, artifact], out)
    with pytest.raises(ValueError):
        generate_release([artifact], out, version="v1\nfake")
    named = tmp_path / "SHA256SUMS"
    named.write_bytes(b"input")
    with pytest.raises(ValueError, match="overwrite"):
        generate_release([named], tmp_path)
    assert named.read_bytes() == b"input"


def test_actual_generator_cli(tmp_path):
    artifact = tmp_path / "binary.exe"
    artifact.write_bytes(b"test binary payload")
    run = subprocess.run([sys.executable, str(SCRIPT), str(artifact), "--output", str(tmp_path / "release"),
                          "--version", "v1.0.0-rc.1"], capture_output=True, text=True, check=True)
    assert "SHA256SUMS" in run.stdout and "RELEASE_NOTES.md" in run.stdout
    assert "# Whisper v1.0.0-rc.1" in (tmp_path / "release" / "RELEASE_NOTES.md").read_text()


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-715 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
