"""SILICON-170 FP16/FP32 GEMM and GEMV GPU parity tests."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from atlas.silicon.wgpu.kernels.gemm_wgsl import prefill_gemm,gemm_cpu,decode_gemv,gemv_cpu  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver,get_wgpu_driver  # noqa: E402
PASS_TOKEN="SILICON_170_GEMM_WGSL_PASS"

@pytest.mark.parametrize("dtype",[np.float16,np.float32])
def test_tiled_prefill_and_decode_gemv_match_cpu_on_live_adapters(dtype):
 adapters=[a for a in WgpuComputeDriver.list_adapters() if a.adapter_type.upper()!="CPU"]
 assert adapters,"live wgpu GPU adapter required"
 rng=np.random.default_rng(170);a=(rng.normal(size=(19,37))*.1).astype(dtype);b=(rng.normal(size=(37,23))*.1).astype(dtype);x=(rng.normal(size=37)*.1).astype(dtype)
 expected_gemm=gemm_cpu(a,b);expected_gemv=gemv_cpu(a,x);used=[]
 for info in adapters:
  driver=get_wgpu_driver(adapter_index=info.index,prefer_backend=info.backend_type)
  np.testing.assert_allclose(prefill_gemm(a,b,driver=driver),expected_gemm,rtol=2e-4,atol=2e-5,err_msg=f"GEMM {dtype} {info.backend_type}/{info.device}")
  np.testing.assert_allclose(decode_gemv(a,x,driver=driver),expected_gemv,rtol=2e-4,atol=2e-5,err_msg=f"GEMV {dtype} {info.backend_type}/{info.device}")
  used.append(f"{info.backend_type}:{info.device}")
 print(f"live FP16/FP32 GEMM/GEMV ({np.dtype(dtype).name}): "+", ".join(used))

def test_shape_and_dtype_errors_are_rejected():
 with pytest.raises(ValueError,match="shapes"):prefill_gemm(np.ones((2,3),np.float32),np.ones((2,4),np.float32))
 with pytest.raises(ValueError,match="shapes"):decode_gemv(np.ones((2,3),np.float32),np.ones(4,np.float32))
 with pytest.raises(TypeError,match="float16 or float32"):prefill_gemm(np.ones((2,3),np.int8),np.ones((3,2),np.float32))

def main()->int:
 result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print(PASS_TOKEN)
 return int(result)
if __name__=="__main__":raise SystemExit(main())
