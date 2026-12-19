"""Fused universal WGSL GEMV kernels for GGML Q2_K and Q3_K blocks."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from atlas.silicon.wgpu_driver import get_wgpu_driver  # noqa: E402

BLOCK_ELEMENTS = 256
Q2_K_BYTES = 84
Q3_K_BYTES = 110

Q2_Q3_K_WGSL = r"""
struct Params { rows: u32, k: u32, blocks_per_row: u32, _pad: u32, };
@group(0) @binding(0) var<storage, read> packed: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> sums: array<f32, 64>;
fn byte_at(word: u32, shift: u32, off: u32) -> u32 {
    let absolute = shift + off; let idx = word + absolute / 4u; let bit = (absolute % 4u) * 8u;
    let v = packed[idx] >> bit;
    if (bit == 24u) { return (v | (packed[idx+1u] << 8u)) & 255u; }
    return v & 255u;
}
fn signed8(v: u32) -> i32 { if (v >= 128u) { return i32(v)-256; } return i32(v); }
fn run_q2(row: u32, i: u32) -> f32 {
    let bi=i/256u; let j=i%256u; let bbyte=(row*p.blocks_per_row+bi)*84u; let word=bbyte/4u; let shift=bbyte%4u;
    let half=j/128u; let local=j%128u; let chunk=local/32u; let within=local%32u;
    let sub=(local/16u); let scale_byte=byte_at(word,shift,sub);
    let d=unpack2x16float(byte_at(word,shift,80u)|(byte_at(word,shift,81u)<<8u)).x;
    let dm=unpack2x16float(byte_at(word,shift,82u)|(byte_at(word,shift,83u)<<8u)).x;
    let qbyte=byte_at(word,shift,16u+half*32u+chunk*8u+(within%16u)/2u);
    let q=(qbyte>>(((within%16u)/2u)*2u))&3u;
    return d*f32(scale_byte&15u)*f32(q)-dm*f32(scale_byte>>4u);
}
fn q3_scale(word:u32, shift:u32, idx:u32) -> i32 {
    var packed_sc: array<u32, 12>;
    for (var n=0u;n<12u;n=n+1u) { packed_sc[n]=byte_at(word,shift,96u+n); }
    var raw: array<u32,16>;
    for(var n=0u;n<4u;n=n+1u) {
        let b=n*4u;
        raw[n]=packed_sc[b]|(packed_sc[b+1u]<<8u)|(packed_sc[b+2u]<<16u)|(packed_sc[b+3u]<<24u);
    }
    let tmp=raw[2]; let m1=0x03030303u; let m2=0x0f0f0f0fu;
    raw[2]=((raw[0]>>4u)&m2)|(((tmp>>4u)&m1)<<4u);
    raw[3]=((raw[1]>>4u)&m2)|(((tmp>>6u)&m1)<<4u);
    raw[0]=(raw[0]&m2)|(((tmp>>0u)&m1)<<4u);
    raw[1]=(raw[1]&m2)|(((tmp>>2u)&m1)<<4u);
    let b=raw[idx/4u]; let v=(b>>((idx%4u)*8u))&255u;
    return signed8(v);
}
fn run_q3(row:u32,i:u32)->f32 {
    let bi=i/256u; let j=i%256u; let bbyte=(row*p.blocks_per_row+bi)*110u; let word=bbyte/4u; let shift=bbyte%4u;
    let half=j/128u; let local=j%128u; let chunk=local/32u; let within=local%32u;
    let qbyte=byte_at(word,shift,32u+half*32u+chunk*8u+(within%16u)/2u);
    let q2=(qbyte>>(((within%16u)/2u)*2u))&3u;
    let h=byte_at(word,shift,half*16u+(within%16u));
    let high=(h>>chunk)&1u;
    let q=i32(q2)-select(4,0,high==1u);
    let scale_idx=half*8u+chunk*2u+(within/16u);
    let sc=q3_scale(word,shift,scale_idx)-32;
    let d=unpack2x16float(byte_at(word,shift,108u)|(byte_at(word,shift,109u)<<8u)).x;
    return d*f32(sc)*f32(q);
}
@compute @workgroup_size(64)
fn q2_k_gemv(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>) {
    let row=wid.x;let lane=lid.x;if(row>=p.rows){return;}var acc=0.0;var i=lane;
    loop {if(i>=p.k){break;}acc=acc+x[i]*run_q2(row,i);i=i+64u;}
    sums[lane]=acc;workgroupBarrier();var stride=32u;
    loop {if(stride==0u){break;}if(lane<stride){sums[lane]=sums[lane]+sums[lane+stride];}workgroupBarrier();stride=stride>>1u;}
    if(lane==0u){y[row]=sums[0];}
}
@compute @workgroup_size(64)
fn q3_k_gemv(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>) {
    let row=wid.x;let lane=lid.x;if(row>=p.rows){return;}var acc=0.0;var i=lane;
    loop {if(i>=p.k){break;}acc=acc+x[i]*run_q3(row,i);i=i+64u;}
    sums[lane]=acc;workgroupBarrier();var stride=32u;
    loop {if(stride==0u){break;}if(lane<stride){sums[lane]=sums[lane]+sums[lane+stride];}workgroupBarrier();stride=stride>>1u;}
    if(lane==0u){y[row]=sums[0];}
}
"""


def _validate(packed: Any, vector: Any, rows: int, k: int, block_bytes: int):
    if isinstance(rows,bool) or not isinstance(rows,int) or rows<=0: raise ValueError("rows must be positive")
    if isinstance(k,bool) or not isinstance(k,int) or k<=0 or k%256: raise ValueError("k must be a positive multiple of 256")
    w=np.asarray(packed,dtype=np.uint8).reshape(-1); x=np.asarray(vector,dtype=np.float32).reshape(-1); blocks=k//256
    expected=rows*blocks*block_bytes
    if w.nbytes!=expected: raise ValueError(f"packed weights have {w.nbytes} bytes; expected {expected}")
    if x.size!=k: raise ValueError(f"input vector has {x.size} elements; expected {k}")
    if not np.isfinite(x).all(): raise ValueError("input vector contains NaN or infinity")
    return np.ascontiguousarray(w),np.ascontiguousarray(x),blocks


def dequantize_q2_k_cpu(packed: Any) -> np.ndarray:
    raw=np.asarray(packed,dtype=np.uint8).reshape(-1)
    if not raw.size or raw.size%84: raise ValueError("packed Q2_K length must be a positive multiple of 84")
    out=np.empty((raw.size//84,256),np.float32)
    for n,b in enumerate(raw.reshape(-1,84)):
        scales=b[:16];qs=b[16:80];d=np.frombuffer(b[80:82].tobytes(),'<f2')[0].astype(np.float32);dm=np.frombuffer(b[82:84].tobytes(),'<f2')[0].astype(np.float32)
        for j in range(256):
            half=j//128;local=j%128;chunk=local//32;within=local%32;sub=local//16
            qbyte=qs[half*32+chunk*8+(within%16)//2];q=(int(qbyte)>>(((within%16)//2)*2))&3;sc=int(scales[sub])
            out[n,j]=d*(sc&15)*q-dm*(sc>>4)
    return out.reshape(-1)


def dequantize_q3_k_cpu(packed: Any) -> np.ndarray:
    raw=np.asarray(packed,dtype=np.uint8).reshape(-1)
    if not raw.size or raw.size%110: raise ValueError("packed Q3_K length must be a positive multiple of 110")
    out=np.empty((raw.size//110,256),np.float32)
    for n,b in enumerate(raw.reshape(-1,110)):
        hmask,qs,scraw=b[:32],b[32:96],b[96:108]
        aux=[int.from_bytes(scraw[i:i+4].tobytes(),'little') for i in (0,4,8)]+[0]
        tmp=aux[2];m1=0x03030303;m2=0x0f0f0f0f
        aux[2]=((aux[0]>>4)&m2)|(((tmp>>4)&m1)<<4);aux[3]=((aux[1]>>4)&m2)|(((tmp>>6)&m1)<<4)
        aux[0]=(aux[0]&m2)|(((tmp>>0)&m1)<<4);aux[1]=(aux[1]&m2)|(((tmp>>2)&m1)<<4)
        scales=np.frombuffer(b''.join(v.to_bytes(4,'little') for v in aux),dtype=np.int8)
        d=np.frombuffer(b[108:110].tobytes(),'<f2')[0].astype(np.float32)
        for j in range(256):
            half=j//128;local=j%128;chunk=local//32;within=local%32
            qb=int(qs[half*32+chunk*8+(within%16)//2]);q2=(qb>>(((within%16)//2)*2))&3
            hm=int(hmask[half*16+(within%16)])
            high=(hm>>chunk)&1
            q=q2-(0 if high else 4)
            scale_idx=half*8+chunk*2+(within//16)
            out[n,j]=d*int(scales[scale_idx]-32)*q
    return out.reshape(-1)


def _gemv(packed,vector,rows,k,block_bytes,decoder,entry,driver=None):
    w,x,blocks=_validate(packed,vector,rows,k,block_bytes); compute=driver or get_wgpu_driver()
    out=compute.create_empty_storage_buffer(rows*4); wb=compute.create_storage_buffer(w); xb=compute.create_storage_buffer(x)
    pb=compute.create_uniform_buffer(np.asarray([rows,k,blocks,0],np.uint32));pipe=compute.compile_compute(Q2_Q3_K_WGSL,entry_point=entry)
    compute.dispatch(pipe,[wb,xb,out,pb],(rows,1,1));return compute.read_buffer(out,np.float32,(rows,))


def q2_k_gemv(packed_weights,input_vector,rows,k,*,driver=None): return _gemv(packed_weights,input_vector,rows,k,84,dequantize_q2_k_cpu,"q2_k_gemv",driver)
def q3_k_gemv(packed_weights,input_vector,rows,k,*,driver=None): return _gemv(packed_weights,input_vector,rows,k,110,dequantize_q3_k_cpu,"q3_k_gemv",driver)

def q2_k_gemv_cpu(packed_weights,input_vector,rows,k):
    w,x,b=_validate(packed_weights,input_vector,rows,k,84);return np.sum(dequantize_q2_k_cpu(w).reshape(rows,b*256)*x[None,:],axis=1,dtype=np.float32)
def q3_k_gemv_cpu(packed_weights,input_vector,rows,k):
    w,x,b=_validate(packed_weights,input_vector,rows,k,110);return np.sum(dequantize_q3_k_cpu(w).reshape(rows,b*256)*x[None,:],axis=1,dtype=np.float32)

def main()->int:
    import pytest
    test=Path(__file__).resolve().parents[4]/"tests"/"silicon"/"test_silicon_167_q2_q3_k_wgsl.py"
    result=pytest.main([str(test),"-q","-s","-p","no:cacheprovider"])
    if result==pytest.ExitCode.OK: print("SILICON_167_Q2_Q3_K_WGSL_PASS")
    return int(result)

if __name__=="__main__": raise SystemExit(main())
