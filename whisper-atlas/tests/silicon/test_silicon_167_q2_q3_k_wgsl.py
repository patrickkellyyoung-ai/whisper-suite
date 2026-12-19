"""SILICON-167 packed Q2_K/Q3_K WGSL parity tests."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from atlas.silicon.wgpu.kernels.q2_q3_k_wgsl import (  # noqa: E402
    dequantize_q2_k_cpu,dequantize_q3_k_cpu,q2_k_gemv,q2_k_gemv_cpu,q3_k_gemv,q3_k_gemv_cpu,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver,get_wgpu_driver  # noqa: E402
PASS_TOKEN="SILICON_167_Q2_Q3_K_WGSL_PASS"

def _q2(rows,k,seed):
    rng=np.random.default_rng(seed);raw=rng.integers(0,256,(rows*(k//256),84),dtype=np.uint8)
    raw[:,80:82]=np.frombuffer(np.float16(.125).tobytes(),dtype=np.uint8);raw[:,82:84]=np.frombuffer(np.float16(.0625).tobytes(),dtype=np.uint8)
    return raw.reshape(-1)
def _q3(rows,k,seed):
    rng=np.random.default_rng(seed);raw=rng.integers(0,256,(rows*(k//256),110),dtype=np.uint8)
    raw[:,108:110]=np.frombuffer(np.float16(.125).tobytes(),dtype=np.uint8);return raw.reshape(-1)

def test_cpu_decoders_have_expected_shape_and_finite_values():
    a=dequantize_q2_k_cpu(_q2(2,512,2));b=dequantize_q3_k_cpu(_q3(2,512,3))
    assert a.shape==(1024,) and b.shape==(1024,)
    assert np.isfinite(a).all() and np.isfinite(b).all()

def test_q2_q3_fused_gemv_match_cpu_on_live_adapters():
    adapters=[a for a in WgpuComputeDriver.list_adapters() if a.adapter_type.upper()!="CPU"]
    assert adapters,"live wgpu adapter required"
    rows,k=3,512;x=np.random.default_rng(4).normal(0,.2,k).astype(np.float32);exercised=[]
    for info in adapters:
        driver=get_wgpu_driver(adapter_index=info.index,prefer_backend=info.backend_type)
        q2=_q2(rows,k,12);q3=_q3(rows,k,13)
        np.testing.assert_allclose(q2_k_gemv(q2,x,rows,k,driver=driver),q2_k_gemv_cpu(q2,x,rows,k),rtol=2e-4,atol=.03,err_msg=f"Q2_K {info.backend_type}/{info.device}")
        np.testing.assert_allclose(q3_k_gemv(q3,x,rows,k,driver=driver),q3_k_gemv_cpu(q3,x,rows,k),rtol=2e-4,atol=.03,err_msg=f"Q3_K {info.backend_type}/{info.device}")
        exercised.append(f"{info.backend_type}:{info.device}")
    print("live Q2_K/Q3_K GEMV: "+", ".join(exercised))

@pytest.mark.parametrize("fn,block",[(q2_k_gemv,84),(q3_k_gemv,110)])
def test_shape_validation(fn,block):
    with pytest.raises(ValueError): fn(np.zeros(block,np.uint8),np.ones(256,np.float32),1,255)

def main()->int:
    result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
    if result==pytest.ExitCode.OK: print(PASS_TOKEN)
    return int(result)
if __name__=="__main__": raise SystemExit(main())
