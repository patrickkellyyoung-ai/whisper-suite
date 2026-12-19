"""Fused GGML Q5_0 and Q5_1 dequant-GEMV WGSL kernels."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any
import numpy as np
_ROOT=Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:sys.path.insert(0,str(_ROOT))
from atlas.silicon.wgpu_driver import get_wgpu_driver  # noqa: E402
BLOCK_ELEMENTS=32
Q5_0_BYTES=22
Q5_1_BYTES=24

Q5_WGSL=r"""
struct Params { rows:u32,k:u32,blocks_per_row:u32,_pad:u32, };
@group(0) @binding(0) var<storage,read> packed:array<u32>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> sums:array<f32,64>;
fn byte_at(word:u32,shift:u32,off:u32)->u32 {let a=shift+off;let idx=word+a/4u;let bit=(a%4u)*8u;let v=packed[idx]>>bit;if(bit==24u){return (v|(packed[idx+1u]<<8u))&255u;}return v&255u;}
fn run_q5(row:u32,i:u32,block_bytes:u32,one:u32)->f32 {
 let bi=i/32u;let j=i%32u;let bb=(row*p.blocks_per_row+bi)*block_bytes;let word=bb/4u;let shift=bb%4u;
 let meta_offset=select(2u,4u,one==1u);let qlo=select(6u,8u,one==1u);
 let half=j/16u;let lane=j%16u;let qbyte=byte_at(word,shift,qlo+lane);
 let qhbyte=byte_at(word,shift,meta_offset+(lane+half*16u)/8u);
 let high=(qhbyte>>((lane+half*16u)%8u))&1u;
 let nib=select(qbyte&15u,qbyte>>4u,half==1u);let quant=nib|(high<<4u);
 let d=unpack2x16float(byte_at(word,shift,0u)|(byte_at(word,shift,1u)<<8u)).x;
 if(one==0u){return d*(f32(quant)-16.0);}
 let m=unpack2x16float(byte_at(word,shift,2u)|(byte_at(word,shift,3u)<<8u)).x;
 return d*f32(quant)+m;
}
@compute @workgroup_size(64)
fn q5_0_gemv(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
 let row=wg.x;let lane=lid.x;if(row>=p.rows){return;}var acc=0.0;var i=lane;loop{if(i>=p.k){break;}acc=acc+x[i]*run_q5(row,i,22u,0u);i=i+64u;}
 sums[lane]=acc;workgroupBarrier();var s=32u;loop{if(s==0u){break;}if(lane<s){sums[lane]=sums[lane]+sums[lane+s];}workgroupBarrier();s=s>>1u;}if(lane==0u){y[row]=sums[0];}
}
@compute @workgroup_size(64)
fn q5_1_gemv(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
 let row=wg.x;let lane=lid.x;if(row>=p.rows){return;}var acc=0.0;var i=lane;loop{if(i>=p.k){break;}acc=acc+x[i]*run_q5(row,i,24u,1u);i=i+64u;}
 sums[lane]=acc;workgroupBarrier();var s=32u;loop{if(s==0u){break;}if(lane<s){sums[lane]=sums[lane]+sums[lane+s];}workgroupBarrier();s=s>>1u;}if(lane==0u){y[row]=sums[0];}
}
"""

def _validate(packed:Any,vector:Any,rows:int,k:int,block_bytes:int):
 if isinstance(rows,bool) or not isinstance(rows,int) or rows<=0:raise ValueError("rows must be positive")
 if isinstance(k,bool) or not isinstance(k,int) or k<=0 or k%32:raise ValueError("k must be a positive multiple of 32")
 w=np.asarray(packed,dtype=np.uint8).reshape(-1);x=np.asarray(vector,dtype=np.float32).reshape(-1);blocks=k//32;expected=rows*blocks*block_bytes
 if w.nbytes!=expected:raise ValueError(f"packed weights have {w.nbytes} bytes; expected {expected}")
 if x.size!=k:raise ValueError(f"input vector has {x.size} elements; expected {k}")
 if not np.isfinite(x).all():raise ValueError("input vector contains NaN or infinity")
 return np.ascontiguousarray(w),np.ascontiguousarray(x),blocks

def dequantize_q5_0_cpu(packed:Any)->np.ndarray:
 raw=np.asarray(packed,dtype=np.uint8).reshape(-1)
 if not raw.size or raw.size%22:raise ValueError("Q5_0 packed bytes must be positive multiple of 22")
 out=np.empty((raw.size//22,32),np.float32)
 for n,b in enumerate(raw.reshape(-1,22)):
  d=np.frombuffer(b[:2].tobytes(),'<f2')[0].astype(np.float32);qh=int.from_bytes(b[2:6].tobytes(),'little')
  for j in range(16):
   p=int(b[6+j]);out[n,j]=d*(((p&15)|(((qh>>j)&1)<<4))-16);out[n,j+16]=d*(((p>>4)|(((qh>>(j+16))&1)<<4))-16)
 return out.reshape(-1)

def dequantize_q5_1_cpu(packed:Any)->np.ndarray:
 raw=np.asarray(packed,dtype=np.uint8).reshape(-1)
 if not raw.size or raw.size%24:raise ValueError("Q5_1 packed bytes must be positive multiple of 24")
 out=np.empty((raw.size//24,32),np.float32)
 for n,b in enumerate(raw.reshape(-1,24)):
  d=np.frombuffer(b[:2].tobytes(),'<f2')[0].astype(np.float32);m=np.frombuffer(b[2:4].tobytes(),'<f2')[0].astype(np.float32);qh=int.from_bytes(b[4:8].tobytes(),'little')
  for j in range(16):
   p=int(b[8+j]);out[n,j]=d*((p&15)|(((qh>>j)&1)<<4))+m;out[n,j+16]=d*((p>>4)|(((qh>>(j+16))&1)<<4))+m
 return out.reshape(-1)

def _gemv(packed,vector,rows,k,bb,entry,driver=None):
 w,x,blocks=_validate(packed,vector,rows,k,bb);compute=driver or get_wgpu_driver();out=compute.create_empty_storage_buffer(rows*4);wb=compute.create_storage_buffer(w);xb=compute.create_storage_buffer(x);pb=compute.create_uniform_buffer(np.asarray([rows,k,blocks,0],np.uint32));pipe=compute.compile_compute(Q5_WGSL,entry_point=entry);compute.dispatch(pipe,[wb,xb,out,pb],(rows,1,1));return compute.read_buffer(out,np.float32,(rows,))
def q5_0_gemv(packed_weights,input_vector,rows,k,*,driver=None):return _gemv(packed_weights,input_vector,rows,k,22,"q5_0_gemv",driver)
def q5_1_gemv(packed_weights,input_vector,rows,k,*,driver=None):return _gemv(packed_weights,input_vector,rows,k,24,"q5_1_gemv",driver)
def q5_0_gemv_cpu(packed_weights,input_vector,rows,k):
 w,x,b=_validate(packed_weights,input_vector,rows,k,22);return np.sum(dequantize_q5_0_cpu(w).reshape(rows,b*32)*x[None,:],axis=1,dtype=np.float32)
def q5_1_gemv_cpu(packed_weights,input_vector,rows,k):
 w,x,b=_validate(packed_weights,input_vector,rows,k,24);return np.sum(dequantize_q5_1_cpu(w).reshape(rows,b*32)*x[None,:],axis=1,dtype=np.float32)
def main()->int:
 import pytest
 test=Path(__file__).resolve().parents[4]/"tests"/"silicon"/"test_silicon_163_q5_0_q5_1_wgsl.py";result=pytest.main([str(test),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print("SILICON_163_Q5_0_Q5_1_WGSL_PASS")
 return int(result)
if __name__=="__main__":raise SystemExit(main())
