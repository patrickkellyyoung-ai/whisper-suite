"""Universal WGSL FP16/FP32 tiled prefill GEMM and decode GEMV."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any
import numpy as np
_ROOT=Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path: sys.path.insert(0,str(_ROOT))
from atlas.silicon.wgpu_driver import get_wgpu_driver  # noqa: E402

GEMM_WGSL=r"""
struct Params { m:u32,n:u32,k:u32,_pad:u32, };
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> atile:array<f32,256>;
var<workgroup> btile:array<f32,256>;
@compute @workgroup_size(16,16,1)
fn prefill_gemm(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>) {
 let row=wg.y*16u+lid.y;let col=wg.x*16u+lid.x;let linear=lid.y*16u+lid.x;var acc=0.0;var tile=0u;
 loop {if(tile>=p.k){break;} let ak=tile+lid.x;let bk=tile+lid.y;
  if(row<p.m&&ak<p.k){atile[linear]=a[row*p.k+ak];}else{atile[linear]=0.0;}
  if(bk<p.k&&col<p.n){btile[linear]=b[bk*p.n+col];}else{btile[linear]=0.0;}
  workgroupBarrier();
  for(var q=0u;q<16u;q=q+1u){acc=acc+atile[lid.y*16u+q]*btile[q*16u+lid.x];}
  workgroupBarrier();tile=tile+16u;
 }
 if(row<p.m&&col<p.n){c[row*p.n+col]=acc;}
}
@compute @workgroup_size(64)
fn decode_gemv(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>) {
 let row=wg.x;let lane=lid.x;if(row>=p.m){return;}var sum=0.0;var col=lane;
 loop {if(col>=p.k){break;}sum=sum+a[row*p.k+col]*b[col];col=col+64u;}
 atile[lane]=sum;workgroupBarrier();var stride=32u;
 loop {if(stride==0u){break;}if(lane<stride){atile[lane]=atile[lane]+atile[lane+stride];}workgroupBarrier();stride=stride>>1u;}
 if(lane==0u){c[row]=atile[0];}
}
"""

def _matrix(value:Any,name:str)->np.ndarray:
 arr=np.asarray(value)
 if arr.dtype not in (np.dtype(np.float16),np.dtype(np.float32)): raise TypeError(f"{name} must be float16 or float32")
 if not np.isfinite(arr).all(): raise ValueError(f"{name} contains NaN or infinity")
 return np.ascontiguousarray(arr,dtype=np.float32)

def gemm_cpu(a:Any,b:Any)->np.ndarray:
 left,right=_matrix(a,"a"),_matrix(b,"b")
 if left.ndim!=2 or right.ndim!=2 or left.shape[1]!=right.shape[0]: raise ValueError("GEMM shapes must be (m,k) and (k,n)")
 return left@right

def prefill_gemm(a:Any,b:Any,*,driver=None)->np.ndarray:
 left,right=_matrix(a,"a"),_matrix(b,"b")
 if left.ndim!=2 or right.ndim!=2 or left.shape[1]!=right.shape[0]: raise ValueError("GEMM shapes must be (m,k) and (k,n)")
 m,k=left.shape;n=right.shape[1];compute=driver or get_wgpu_driver();out=compute.create_empty_storage_buffer(m*n*4)
 ab=compute.create_storage_buffer(left);bb=compute.create_storage_buffer(right);pb=compute.create_uniform_buffer(np.asarray([m,n,k,0],np.uint32))
 pipe=compute.compile_compute(GEMM_WGSL,entry_point="prefill_gemm");compute.dispatch(pipe,[ab,bb,out,pb],((n+15)//16,(m+15)//16,1))
 return compute.read_buffer(out,np.float32,(m,n))

def gemv_cpu(a:Any,x:Any)->np.ndarray:
 mat,vec=_matrix(a,"a"),_matrix(x,"x")
 vec=vec.reshape(-1)
 if mat.ndim!=2 or mat.shape[1]!=vec.size: raise ValueError("GEMV shapes must be (m,k) and (k,)")
 return mat@vec

def decode_gemv(a:Any,x:Any,*,driver=None)->np.ndarray:
 mat,vec=_matrix(a,"a"),_matrix(x,"x").reshape(-1)
 if mat.ndim!=2 or mat.shape[1]!=vec.size: raise ValueError("GEMV shapes must be (m,k) and (k,)")
 m,k=mat.shape;compute=driver or get_wgpu_driver();out=compute.create_empty_storage_buffer(m*4)
 ab=compute.create_storage_buffer(mat);xb=compute.create_storage_buffer(vec);pb=compute.create_uniform_buffer(np.asarray([m,1,k,0],np.uint32))
 pipe=compute.compile_compute(GEMM_WGSL,entry_point="decode_gemv");compute.dispatch(pipe,[ab,xb,out,pb],(m,1,1))
 return compute.read_buffer(out,np.float32,(m,))

def main()->int:
 import pytest
 test=Path(__file__).resolve().parents[4]/"tests"/"silicon"/"test_silicon_170_gemm_wgsl.py"
 result=pytest.main([str(test),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print("SILICON_170_GEMM_WGSL_PASS")
 return int(result)
if __name__=="__main__":raise SystemExit(main())
