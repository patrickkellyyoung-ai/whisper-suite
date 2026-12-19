"""SILICON-116 acceptance: app default GGUF backend switch to pure-silicon.

Run: python tests/silicon/test_silicon_116_app_integration.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.backends.registry import BackendRegistry  # noqa: E402
from atlas.silicon.app_integration import (  # noqa: E402
    PureSiliconBackend, attach_to_app, build_engine, describe_for_dashboard,
    gguf_loader_decision, register_pure_silicon, resolve_default_backend,
)
from atlas.silicon.engine import EngineError  # noqa: E402


def test_resolve_default_backend_auto_and_env():
    assert resolve_default_backend(env={}) == "cuda"  # auto order on this host
    assert resolve_default_backend(env={"ATLAS_GGUF_BACKEND": "cpu"}) == "cpu"
    assert resolve_default_backend(env={"ATLAS_GGUF_BACKEND": "pure-silicon"}) == "cuda"
    assert resolve_default_backend(prefer="wgpu", env={"ATLAS_GGUF_BACKEND": "cpu"}) == "wgpu"
    try:
        resolve_default_backend(env={"ATLAS_GGUF_BACKEND": "vulkan"})
    except EngineError as e:
        assert "ATLAS_GGUF_BACKEND" in str(e)
    else:
        raise AssertionError("expected EngineError for invalid env backend")


def test_build_engine_and_live_op():
    eng = build_engine(env={"ATLAS_GGUF_BACKEND": "cpu"})
    assert eng.backend == "cpu"
    got = eng.elementwise_add(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
    assert torch.equal(got, torch.tensor([4.0, 6.0]))
    auto = build_engine()
    assert auto.backend == "cuda"
    a = torch.randn(1024, device="cuda:0")
    b = torch.randn(1024, device="cuda:0")
    got = auto.elementwise_add(a, b)
    assert (got - (a + b)).abs().max().item() < 1e-5


def test_dashboard_description_shape():
    desc = describe_for_dashboard(env={})
    assert desc["selected_backend"] == "cuda"
    assert desc["preference"] == ["cuda", "hip", "metal", "wgpu", "cpu"]
    names = [b["name"] for b in desc["backends"]]
    assert names == desc["preference"]
    by_name = {b["name"]: b for b in desc["backends"]}
    assert by_name["cpu"]["available"] is True
    assert by_name["cuda"]["available"] is True


def test_registry_registration_and_probe():
    reg = BackendRegistry()
    reg.register_defaults()
    adapter = register_pure_silicon(reg)
    assert "pure-silicon" in reg.names()
    assert reg.get("pure-silicon") is adapter
    probe = reg.probe_all()["pure-silicon"]
    assert probe["available"] is True
    info = probe["device_info"]
    assert info["selected_backend"] == "cuda" and info["device"] == "cuda"
    assert info["backends"]["cpu"] is True
    # duplicate registration without replace raises (registry contract)
    try:
        register_pure_silicon(reg)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on duplicate registration")
    register_pure_silicon(reg, backend=PureSiliconBackend(), replace=True)


def test_adapter_load_forward_contract():
    adapter = PureSiliconBackend()
    assert adapter.name() == "pure-silicon" and adapter.is_available()
    handle = adapter.load_model("some.gguf", {"profile": "test"})
    assert handle["engine"] is adapter.engine
    adapter.unload_model(handle)  # no-op, must not raise
    try:
        adapter.forward(handle, [1, 2, 3])
    except EngineError as e:
        assert "gguf_loader_decision" in str(e)
    else:
        raise AssertionError("expected honest EngineError from facade forward()")


def test_gguf_loader_decision_matrix():
    eng_cuda = build_engine(backend="cuda")
    big = 60 * 1024 * 1024
    assert gguf_loader_decision("gguf", big, eng_cuda, True) == "pure-silicon"
    assert gguf_loader_decision("gguf", big, eng_cuda, False) == "existing"
    assert gguf_loader_decision("gguf", 1024, eng_cuda, True) == "existing"   # too small
    assert gguf_loader_decision("safetensors", big, eng_cuda, True) == "existing"
    eng_cpu = build_engine(backend="cpu")
    assert gguf_loader_decision("gguf", big, eng_cpu, True) == "existing"     # cpu backend


def test_attach_to_app_module():
    fake_app = types.SimpleNamespace()
    eng = attach_to_app(fake_app, env={"ATLAS_GGUF_BACKEND": "cpu"})
    assert fake_app.PURE_SILICON_ENGINE is eng and eng.backend == "cpu"
    assert fake_app.PURE_SILICON_BACKEND_INFO["selected_backend"] == "cpu"
    # the attached engine is fully functional
    got = eng.elementwise_add(torch.tensor([1.0]), torch.tensor([2.0]))
    assert torch.equal(got, torch.tensor([3.0]))


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-116 PASS: app integration ({len(tests)} tests) - "
          "pure-silicon is the default GGUF backend")
    print("SILICON116_APP_INTEGRATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
