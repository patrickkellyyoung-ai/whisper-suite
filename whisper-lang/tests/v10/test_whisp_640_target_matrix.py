"""Validate every configured Rust target and execute a generated host build."""
from pathlib import Path
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.codegen.target import host_triple
from whisper_lang.codegen.target_matrix import build_matrix, verify_rustc_targets


def test_matrix_shared_capabilities_distinct_outputs_and_real_host_build(tmp_path):
    source = tmp_path / "generated.rs"
    source.write_text('fn main() { println!("matrix host works"); }\n')
    plans = build_matrix(source, tmp_path / "out")
    verify_rustc_targets(plans)
    assert len({plan.output for plan in plans}) == 4
    assert [plan.object_format for plan in plans] == ["pe", "elf", "macho", "wasm"]
    assert plans[3].argv[-2:] == ("--crate-type", "cdylib")
    host = next(plan for plan in plans if plan.triple == str(host_triple()))
    assert not host.cross_target
    Path(host.output).parent.mkdir(parents=True)
    subprocess.run(host.argv, capture_output=True, text=True, check=True, timeout=60)
    run = subprocess.run([host.output], capture_output=True, text=True, check=True, timeout=5)
    assert run.stdout.strip() == "matrix host works"


def test_arm_and_debug_configuration_and_real_cli(tmp_path):
    source = tmp_path / "generated.rs"
    source.write_text("fn main() {}\n")
    plans = build_matrix(source, tmp_path / "out", native_arch="aarch64", release=False)
    verify_rustc_targets(plans)
    assert all("-O" not in plan.argv for plan in plans)
    assert all(plan.triple.startswith("aarch64-") for plan in plans[:3])
    run = subprocess.run([sys.executable, "-m", "whisper_lang.codegen.target_matrix", str(source),
                          "--output-dir", str(tmp_path / "cli"), "--target", "wasm32", "--verify-rustc"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    document = json.loads(run.stdout)
    assert document["configuration_only"] is True
    assert document["targets"][0]["output"].endswith(".wasm")
    assert not (tmp_path / "cli").exists()


def test_invalid_configuration_is_explicit(tmp_path):
    source = tmp_path / "generated.rs"
    source.write_text("fn main() {}\n")
    for targets in ([], ["windows", "windows"], ["android"]):
        with pytest.raises(ValueError):
            build_matrix(source, tmp_path / "out", targets=targets)
    with pytest.raises(TypeError):
        build_matrix(source, tmp_path / "out", targets="windows")
    with pytest.raises(ValueError):
        build_matrix(source, tmp_path / "out", native_arch="mips")
    with pytest.raises(FileNotFoundError):
        build_matrix(tmp_path / "missing.rs", tmp_path / "out")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-640 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
