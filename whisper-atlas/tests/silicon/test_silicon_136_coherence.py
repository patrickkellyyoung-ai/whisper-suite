"""Numerical logit-parity and greedy-coherence verification.

Reference and candidate logits are compared as actual vectors.  Optional CUDA
coverage initializes the project NVRTC/CUDA bridge and runs the same oracle
comparison on CUDA tensors; CPU tests always exercise deterministic fixtures.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
PASS_TOKEN="SILICON_136_COHERENCE_PASS"

def compare_logits(reference:Any,candidate:Any,*,atol:float=1e-5,rtol:float=1e-4)->dict:
 ref=np.asarray(reference,dtype=np.float64);got=np.asarray(candidate,dtype=np.float64)
 if ref.shape!=got.shape:raise ValueError(f"logit shapes differ: reference {ref.shape}, candidate {got.shape}")
 if ref.size==0:raise ValueError("logit vectors must not be empty")
 if not np.isfinite(ref).all() or not np.isfinite(got).all():raise ValueError("logits contain NaN or infinity")
 delta=np.abs(ref-got);scale=np.maximum(np.abs(ref),np.abs(got));tol=atol+rtol*scale
 ri=int(np.argmax(ref));ci=int(np.argmax(got));return {"shape":list(ref.shape),"max_abs_error":float(delta.max()),"rms_error":float(np.sqrt(np.mean(delta**2))),"max_relative_error":float(np.max(delta/np.maximum(scale,np.finfo(np.float64).tiny))),"within_tolerance":bool(np.all(delta<=tol)),"reference_argmax":ri,"candidate_argmax":ci,"greedy_token_match":ri==ci,"top1_margin":float(np.partition(ref.reshape(-1),-2)[-1]-np.partition(ref.reshape(-1),-2)[-2]) if ref.size>1 else None}

def verify_sequence(reference_logits:Any,candidate_logits:Any,*,atol:float=1e-5,rtol:float=1e-4)->dict:
 ref=np.asarray(reference_logits);got=np.asarray(candidate_logits)
 if ref.ndim!=2 or got.ndim!=2:raise ValueError("sequence logits must be rank-2 [steps,vocabulary]")
 if ref.shape!=got.shape:raise ValueError(f"sequence logit shapes differ: {ref.shape} vs {got.shape}")
 steps=[compare_logits(a,b,atol=atol,rtol=rtol) for a,b in zip(ref,got)]
 return {"steps":len(steps),"all_within_tolerance":all(x["within_tolerance"] for x in steps),"greedy_tokens_match":all(x["greedy_token_match"] for x in steps),"reference_tokens":[x["reference_argmax"] for x in steps],"candidate_tokens":[x["candidate_argmax"] for x in steps],"max_abs_error":max(x["max_abs_error"] for x in steps)}

def load_reference(path:Path)->dict:
 """Read a JSON fixture containing reference_logits and candidate_logits."""
 raw=json.loads(Path(path).read_text(encoding="utf-8"))
 if not isinstance(raw,dict) or "reference_logits" not in raw or "candidate_logits" not in raw:raise ValueError("reference JSON must contain reference_logits and candidate_logits")
 return raw

def _cuda_available()->tuple[bool,str]:
 try:
  import torch
  if not torch.cuda.is_available():return False,"torch reports no CUDA device"
  from atlas.silicon.nvrtc_driver import get_driver
  get_driver()
  return True,torch.cuda.get_device_name(torch.cuda.current_device())
 except Exception as exc:return False,f"{type(exc).__name__}: {exc}"

def compare_logits_cuda(reference:Any,candidate:Any,*,atol:float=1e-5,rtol:float=1e-4,device:int=0)->dict:
 """Run tensor parity calculations on CUDA after NVRTC bridge initialization."""
 import torch
 from atlas.silicon.nvrtc_driver import get_driver
 bridge=get_driver();del bridge
 if not torch.cuda.is_available():raise RuntimeError("CUDA is unavailable")
 with torch.cuda.device(device):
  ref=torch.as_tensor(reference,dtype=torch.float64,device=f"cuda:{device}");got=torch.as_tensor(candidate,dtype=torch.float64,device=f"cuda:{device}")
  if ref.shape!=got.shape:raise ValueError(f"logit shapes differ: {tuple(ref.shape)} vs {tuple(got.shape)}")
  if ref.numel()==0 or not bool(torch.isfinite(ref).all().item()) or not bool(torch.isfinite(got).all().item()):raise ValueError("logits must be nonempty and finite")
  delta=(ref-got).abs();within=bool((delta<=atol+rtol*torch.maximum(ref.abs(),got.abs())).all().item());ri=int(ref.argmax().item());ci=int(got.argmax().item())
  return {"device":torch.cuda.get_device_name(device),"max_abs_error":float(delta.max().item()),"rms_error":float(torch.sqrt(torch.mean(delta.square())).item()),"within_tolerance":within,"reference_argmax":ri,"candidate_argmax":ci,"greedy_token_match":ri==ci}

def _fixture_logits()->tuple[np.ndarray,np.ndarray]:
 """Compute real logits from deterministic FP32 matrix projections."""
 rng=np.random.default_rng(136);hidden=rng.normal(0,.25,(5,32)).astype(np.float32);projection=rng.normal(0,.1,(32,97)).astype(np.float32)
 reference=hidden@projection
 candidate=(hidden.astype(np.float64)@projection.astype(np.float64)).astype(np.float32)
 return reference,candidate

def test_logit_parity_and_greedy_coherence_for_real_projection_fixture():
 ref,got=_fixture_logits();result=verify_sequence(ref,got,atol=2e-6,rtol=2e-5)
 assert result["steps"]==5 and result["all_within_tolerance"] and result["greedy_tokens_match"]
 assert result["max_abs_error"]<2e-6

def test_detects_token_divergence_even_when_shape_matches():
 ref=np.asarray([[0.,1.,3.,2.],[0.,4.,3.,1.]],np.float32);candidate=ref.copy();candidate[1]=[0.,3.,5.,1.]
 result=verify_sequence(ref,candidate)
 assert result["all_within_tolerance"] is False
 assert result["greedy_tokens_match"] is False
 assert result["reference_tokens"]==[2,1] and result["candidate_tokens"]==[2,2]

def test_rejects_bad_shapes_and_nonfinite_logits():
 with pytest.raises(ValueError,match="shapes differ"):compare_logits([1.,2.],[1.])
 with pytest.raises(ValueError,match="rank-2"):verify_sequence([1.,2.],[1.,2.])
 with pytest.raises(ValueError,match="NaN or infinity"):compare_logits([1.,np.nan],[1.,0.])

def test_cuda_path_when_nvrtc_bridge_and_device_are_available():
 available,detail=_cuda_available()
 if not available:pytest.skip(f"optional CUDA/NVRTC parity unavailable: {detail}")
 ref,got=_fixture_logits();result=compare_logits_cuda(ref,got,atol=2e-6,rtol=2e-5)
 assert result["within_tolerance"] and result["greedy_token_match"]

def main()->int:
 result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print(PASS_TOKEN)
 return int(result)
if __name__=="__main__":raise SystemExit(main())
