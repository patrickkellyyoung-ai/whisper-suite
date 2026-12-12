"""Runnable end-to-end verification suite for ATLAS-100 (Epic 5)."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUITE = (
    "test_arch_registry_atlas079.py",
    "test_gguf_arch_atlas049.py",
    "test_arch_compat_atlas084.py",
    "test_tokenizer_parity.py",
    "test_chat_template_atlas088.py",
    "test_chat_templates.py",
    "test_unknown_arch.py",
    "test_missing_tensor.py",
)


def test_llama_qwen2_and_unknown_architecture_identification():
    from atlas.arch.identify import identify_architecture

    assert identify_architecture({"general.architecture": "llama"}) == "llama"
    assert identify_architecture({"model_type": "Qwen2"}) == "qwen2"
    assert identify_architecture({"general.architecture": "mamba_v99"}) is None


def test_preflight_accepts_golden_llama_and_blocks_unknown_architecture():
    from atlas.preflight import run_preflight

    fixture = ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"
    model_file = fixture / "model.safetensors"
    healthy = run_preflight(
        fixture, architecture="llama", require_tokenizer=False,
        estimated_model_bytes=model_file.stat().st_size, available_ram_bytes=1 << 30,
    )
    unsupported = run_preflight(fixture, architecture="mamba_v99", require_tokenizer=False)
    assert healthy.ok, healthy.summary()
    assert not unsupported.ok
    assert any(check.name == "architecture" for check in unsupported.blockers)


def test_tokenizer_asset_discovery_uses_original_sidecar_files():
    from atlas.tokenizer.discover import discover_tokenizer

    sidecar = ROOT / "fixtures" / "tokenizer_sidecar"
    result = discover_tokenizer(sidecar)
    assert result.found and result.source == "hf_tokenizer_json"
    assert Path(result.tokenizer_json).resolve() == (sidecar / "tokenizer.json").resolve()


def main() -> int:
    missing = [name for name in SUITE if not (ROOT / "tests" / name).is_file()]
    if missing:
        print("Missing Epic 5 test modules: " + ", ".join(missing), file=sys.stderr)
        return 2
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               str(Path(__file__).resolve()),
               *(str(ROOT / "tests" / name) for name in SUITE)]
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    print("ATLAS-100 EPIC5 ARCHITECTURE TOKENIZER PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
