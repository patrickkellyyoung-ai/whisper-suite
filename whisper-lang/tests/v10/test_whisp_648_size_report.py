"""Analyze a real rustc-built native executable and reject corrupt metadata."""
from dataclasses import asdict
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.tools.size_report import BinaryFormatError, render_report, size_report


@pytest.fixture(scope="module")
def real_binary(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native_size")
    source, binary = directory / "real.rs", directory / "real.exe"
    source.write_text('fn main() { println!("real native size fixture"); }\n')
    subprocess.run(["rustc", str(source), "-o", str(binary)], capture_output=True, text=True, check=True, timeout=60)
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=True, timeout=5)
    assert run.stdout.strip() == "real native size fixture"
    return binary


def test_actual_native_size_section_accounting_and_json_cli(real_binary):
    report = size_report(real_binary)
    assert report.bytes == real_binary.stat().st_size
    assert report.format == "PE32+" and report.architecture == "x86_64"
    assert any(section.name == ".text" and section.bytes > 0 for section in report.sections)
    assert sum(s.bytes for s in report.sections) + report.non_section_bytes == report.bytes
    assert report.non_section_bytes > 0
    assert "physical bytes" in render_report(report)
    run = subprocess.run([sys.executable, "-m", "whisper_lang.tools.size_report", str(real_binary), "--json"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == json.loads(json.dumps(asdict(report)))


def test_truncated_and_out_of_bounds_real_exe_metadata(real_binary, tmp_path):
    original = real_binary.read_bytes()
    path = tmp_path / "corrupt.exe"
    for data in (b"MZ", original[:100]):
        path.write_bytes(data)
        with pytest.raises(BinaryFormatError):
            size_report(path)
    data = bytearray(original)
    pe_offset = struct.unpack_from("<I", data, 60)[0]
    optional_size = struct.unpack_from("<H", data, pe_offset + 20)[0]
    section_offset = pe_offset + 24 + optional_size
    struct.pack_into("<I", data, section_offset + 20, len(data) + 100)
    path.write_bytes(data)
    with pytest.raises(BinaryFormatError, match="beyond"):
        size_report(path)


def test_opaque_and_empty_files_are_measured_not_fabricated(tmp_path):
    path = tmp_path / "opaque.bin"
    path.write_bytes(b"actual bytes")
    report = size_report(path)
    assert report.bytes == 12 and report.sections == () and report.format == "opaque"
    path.write_bytes(b"")
    report = size_report(path)
    assert report.bytes == 0 and report.non_section_bytes == 0
    with pytest.raises(FileNotFoundError):
        size_report(tmp_path / "missing.exe")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-648 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
