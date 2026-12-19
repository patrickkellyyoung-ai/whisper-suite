"""SILICON-163 Q5_0/Q5_1 decoder and cross-GPU GEMV tests."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from atlas.silicon.wgpu.kernels.q5_0_q5_1_wgsl import (  # noqa: E402
 dequantize_q5_0_cpu,dequantize_q5_1_cpu,q5_0_gemv,q5_0_gemv_cpu,q5_1_gemv,q5_1_gemv_cpu,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver,get_wgpu_driver  # noqa: E402
PASS_TOKEN="SILICON_163_Q5_0_Q5_1_WGSL_PASS"
def _q0(rows,k,seed):
 rng=np.random.default_rng(seed);raw=rng.integers(0,256,(rows*(k//32),22),dtype=np.uint8);raw[:,0:2]=np.frombuffer(np.float16(.125).tobytes(),dtype=np.uint8);return raw.reshape(-1)
def _q1(rows,k,seed):
 rng=np.random.default_rng(seed);raw=rng.integers(0,256,(rows*(k//32),24),dtype=np.uint8);raw[:,0:2]=np.frombuffer(np.float16(.125).tobytes(),dtype=np.uint8);raw[:,2:4]=np.frombuffer(np.float16(.0625).tobytes(),dtype=np.uint8);return raw.reshape(-1)
def test_decoder_known_values():
 b0=np.zeros(22,np.uint8);b0[:2]=np.frombuffer(np.float16(.5).tobytes(),dtype=np.uint8);b0[2]=1;b0[6:22]=0x21
 b1=np.zeros(24,np.uint8);b1[:2]=np.frombuffer(np.float16(.5).tobytes(),dtype=np.uint8);b1[2:4]=np.frombuffer(np.float16(.25).tobytes(),dtype=np.uint8);b1[8:24]=0x21
 np.testing.assert_allclose(dequantize_q5_0_cpu(b0)[:4],[.5,-7.5,-7.5,-7.5],atol=0)
 np.testing.assert_allclose(dequantize_q5_1_cpu(b1)[:4],[.75,.75,.75,.75],atol=0)
def test_q5_gemv_on_each_live_adapter():
 adapters=[a for a in WgpuComputeDriver.list_adapters() if a.adapter_type.upper()!="CPU"];assert adapters,"live wgpu adapter required"
 rows,k=3,96;x=np.random.default_rng(6).normal(0,.2,k).astype(np.float32);used=[]
 for info in adapters:
  d=get_wgpu_driver(adapter_index=info.index,prefer_backend=info.backend_type);q0=_q0(rows,k,10);q1=_q1(rows,k,11)
  np.testing.assert_allclose(q5_0_gemv(q0,x,rows,k,driver=d),q5_0_gemv_cpu(q0,x,rows,k),rtol=2e-4,atol=.02,err_msg=f"Q5_0 {info.backend_type}/{info.device}")
  np.testing.assert_allclose(q5_1_gemv(q1,x,rows,k,driver=d),q5_1_gemv_cpu(q1,x,rows,k),rtol=2e-4,atol=.02,err_msg=f"Q5_1 {info.backend_type}/{info.device}")
  used.append(f"{info.backend_type}:{info.device}")
 print("live Q5_0/Q5_1 GEMV: "+", ".join(used))
@pytest.mark.parametrize("fn,n",[(q5_0_gemv,22),(q5_1_gemv,24)])
def test_invalid_shape_rejected(fn,n):
 with pytest.raises(ValueError):fn(np.zeros(n,np.uint8),np.ones(32,np.float32),1,31)
def main()->int:
 result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print(PASS_TOKEN)
 return int(result)
if __name__=="__main__":raise SystemExit(main())
