"""Doctor report and `atlas silicon doctor` routing tests."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.cli_doctor import collect_report, main as doctor_main
from atlas.silicon.cli_backends import main as silicon_main


def test_cpu_only_report_is_degraded_and_does_not_claim_measurements():
    report = collect_report(cuda_probe=lambda: {
        "available": False, "reason": "no CUDA device", "devices": []
    }, cache_dir=ROOT / "target" / "doctor-empty-cache")
    assert report["status"] == "degraded"
    assert report["nvrtc_cuda"]["reason"] == "no CUDA device"
    assert report["ptx_cache"]["files"] >= 0
    assert "bandwidth" not in report["nvrtc_cuda"]


def test_available_report_preserves_device_and_measurement_evidence():
    cuda = {"available": True, "nvrtc_compile": "passed", "ptx_bytes": 128,
            "devices": [{"index": 0, "name": "test GPU", "compute_capability": "sm_86",
                         "free_bytes": 100, "total_bytes": 200}],
            "ptx_cache": {"available": True, "files": 1, "bytes": 128},
            "bandwidth": [{"device": "cuda:0", "status": "measured", "effective_gb_s": 4.5}]}
    report = collect_report(cuda_probe=lambda: cuda)
    assert report["status"] == "ready"
    assert report["nvrtc_cuda"]["devices"][0]["compute_capability"] == "sm_86"
    assert report["nvrtc_cuda"]["bandwidth"][0]["effective_gb_s"] == 4.5


def test_json_cli_and_atlas_silicon_doctor_route(capsys):
    sample = {"available": False, "reason": "CPU-only", "devices": []}
    with patch("atlas.silicon.cli_doctor.collect_report", return_value={
            "tool": "atlas silicon doctor", "status": "degraded", "nvrtc_cuda": sample,
            "ptx_cache": {"available": False}}):
        assert doctor_main(["--json"]) == 0
        parsed = json.loads(capsys.readouterr().out.split("SILICON-123 PASS")[0])
        assert parsed["status"] == "degraded" and parsed["nvrtc_cuda"]["reason"] == "CPU-only"
        assert silicon_main(["doctor", "--json"]) == 0
        routed = capsys.readouterr().out
        assert "SILICON-123 PASS" in routed and "atlas silicon doctor" in routed


def main():
    test_cpu_only_report_is_degraded_and_does_not_claim_measurements()
    test_available_report_preserves_device_and_measurement_evidence()
    print("SILICON-123 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
