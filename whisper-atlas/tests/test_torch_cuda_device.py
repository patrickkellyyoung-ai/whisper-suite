import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires CUDA hardware (dual RTX 3050 workstation)")

from atlas.backends.torch_cuda_device import allocator_info, enumerate_devices, main, probe_report  # noqa: E402


def test_both_rtx_3050_cards_reported_accurately():
    devices = enumerate_devices()
    assert len(devices) == 2
    for i, d in enumerate(devices):
        assert d.index == i
        assert "RTX 3050" in d.name
        assert d.compute_capability == "8.6" and (d.major, d.minor) == (8, 6)
        assert 5 * 2**30 <= d.total_bytes <= 9 * 2**30  # 8 GiB-class cards
        assert 0 < d.free_bytes <= d.total_bytes
        assert d.multiprocessor_count > 0
        assert d.bf16_supported is True   # probed by real bf16 compute
        assert d.fp16_supported is True   # probed by real fp16 compute


def test_allocator_info_consistent():
    for i in range(2):
        info = allocator_info(i)
        assert info["device"] == i
        assert 0 <= info["allocated_bytes"] <= info["reserved_bytes"]
        assert info["peak_allocated_bytes"] >= info["allocated_bytes"]
        assert info["free_bytes"] > 0 and info["total_usable_bytes"] > 0
    # A real allocation moves the counters, then freeing returns them.
    before = allocator_info(0)["allocated_bytes"]
    t = torch.ones(1024 * 1024, device="cuda:0", dtype=torch.float32)
    during = allocator_info(0)["allocated_bytes"]
    assert during >= before + 4 * 1024 * 1024
    del t
    torch.cuda.empty_cache()
    assert allocator_info(0)["allocated_bytes"] == before


def test_probe_report_and_cli_json(tmp_path, capsys):
    report = probe_report()
    assert report["cuda_available"] is True and report["device_count"] == 2
    out = tmp_path / "cuda.json"
    assert main(["--json-out", str(out)]) == 0
    text = capsys.readouterr().out
    parsed = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert parsed["device_count"] == 2
    assert json.loads(out.read_text(encoding="utf-8"))["device_count"] == 2
    assert "ATLAS-129 PASS" in text


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("ATLAS-129 PASS: both RTX 3050 cards enumerated accurately (SM 8.6, VRAM, BF16/FP16 probed)")
    raise SystemExit(rc)
