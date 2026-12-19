"""ATLAS3-165 acceptance: silicon device auto-selector (cutover).

Run: python tests/silicon/test_silicon_selector_165.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.cutover.silicon_selector import (  # noqa: E402
    CUTOVER_ORDER, SelectorError, SiliconDeviceSelector, select_device,
    verify_parity,
)


def test_probe_all_availability_and_order():
    sel = SiliconDeviceSelector(env={})
    scores = sel.probe_all(verify=False)
    assert [s.backend for s in scores] == list(CUTOVER_ORDER)
    by_name = {s.backend: s for s in scores}
    assert by_name["cpu"].available is True
    assert by_name["cuda"].available is True     # live RTX 3050
    assert by_name["hip"].available is False     # no ROCm on this host
    assert by_name["metal"].available is False   # not macOS
    print("probe:", [(s.backend, s.available, s.detail) for s in scores])


def test_verified_probe_executes_live_add():
    sel = SiliconDeviceSelector(env={})
    scores = sel.probe_all(verify=True)
    by_name = {s.backend: s for s in scores}
    assert by_name["cuda"].verified is True, by_name["cuda"]
    assert by_name["cpu"].verified is True, by_name["cpu"]
    if by_name["wgpu"].available:
        assert by_name["wgpu"].verified is True, by_name["wgpu"]
    assert by_name["cuda"].probe_ms is not None


def test_auto_select_picks_cuda_on_this_host():
    sel = select_device(env={})
    assert sel.backend == "cuda", sel.to_dict()
    assert sel.engine.backend == "cuda"
    assert sel.evidence and "auto-selected cuda" in sel.evidence[0]
    # chosen engine really computes
    a = torch.randn(1024, device="cuda:0")
    b = torch.randn(1024, device="cuda:0")
    got = sel.engine.elementwise_add(a, b)
    assert (got - (a + b)).abs().max().item() < 1e-5


def test_explicit_and_env_preference():
    sel = SiliconDeviceSelector(env={})
    cpu = sel.select(preferred="cpu")
    assert cpu.backend == "cpu" and cpu.requested == "cpu"
    via_env = select_device(env={"ATLAS_GGUF_BACKEND": "cpu"})
    assert via_env.backend == "cpu"
    via_alias = select_device(preferred="pure-silicon", env={})
    assert via_alias.backend == "cuda" and via_alias.requested is None


def test_invalid_and_unavailable_requests_rejected():
    sel = SiliconDeviceSelector(env={})
    for bad in ("vulkan", "hip", "metal"):
        try:
            sel.select(preferred=bad)
        except SelectorError:
            pass
        else:
            raise AssertionError(f"expected SelectorError for {bad}")
    try:
        SiliconDeviceSelector(env={"ATLAS_GGUF_BACKEND": "tpu"}).select()
    except SelectorError as e:
        assert "ATLAS_GGUF_BACKEND" in str(e)
    else:
        raise AssertionError("expected SelectorError for bad env")


def test_parity_cuda_vs_cpu():
    r = verify_parity("cuda", "cpu")
    assert r["parity"] is True, r
    assert r["add_max_diff"] < 1e-3 and r["rmsnorm_max_diff"] < 1e-4


def test_parity_cuda_vs_wgpu_if_available():
    sel = SiliconDeviceSelector(env={})
    scores = {s.backend: s for s in sel.probe_all(verify=False)}
    if not scores["wgpu"].available:
        print("wgpu unavailable; parity-vs-wgpu skipped (probe honesty asserted)")
        return
    r = verify_parity("cuda", "wgpu")
    assert r["parity"] is True, r


def test_no_llama_references_in_module():
    text = Path(__file__).resolve().parents[2].joinpath(
        "atlas/native/cutover/silicon_selector.py").read_text(encoding="utf-8")
    assert "llama-server" not in text and "subprocess" not in text


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"ATLAS3-165 PASS: silicon selector ({len(tests)} tests)")
    print("ATLAS3_165_SILICON_SELECTOR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
