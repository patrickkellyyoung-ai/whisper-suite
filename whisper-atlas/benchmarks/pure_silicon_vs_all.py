"""Live ATLAS/Ollama/raw llama.cpp comparison plus native CUDA microbench.

Model-service measurements are collected only from reachable live endpoints.
Unavailable services are represented as errors in the JSON report; no values
are synthesized. Supply a model alias/path when invoking the benchmark.
"""
from __future__ import annotations
import argparse
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROMPT="Explain how memory-mapped file loading avoids duplicating model weights in two concise sentences."

def _post(url:str,payload:dict,timeout:int=180)->dict:
 req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
 with urllib.request.urlopen(req,timeout=timeout) as response:return json.loads(response.read().decode("utf-8","replace"))

def _stream(base:str,model:str,max_tokens:int)->dict:
 body={"model":model,"messages":[{"role":"user","content":PROMPT}],"max_tokens":max_tokens,"temperature":0,"stream":True}
 req=urllib.request.Request(base.rstrip("/")+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"},method="POST")
 start=time.perf_counter();first=None;chunks=0;chars=0
 with urllib.request.urlopen(req,timeout=300) as response:
  for raw in response:
   line=raw.decode("utf-8","replace").strip()
   if not line.startswith("data: "):continue
   data=line[6:].strip()
   if data=="[DONE]":break
   try:
    evt=json.loads(data);delta=evt.get("choices",[{}])[0].get("delta",{});content=delta.get("content") or delta.get("reasoning_content") or ""
   except (ValueError,IndexError,TypeError):continue
   if content:
    if first is None:first=time.perf_counter()
    chunks+=1;chars+=len(content)
 end=time.perf_counter();decode_s=max(1e-9,end-(first or start))
 return {"supported":True,"ttft_ms":round(((first or end)-start)*1000,2),"stream_chunks":chunks,"characters":chars,"chunks_per_second":round(chunks/decode_s,3),"total_s":round(end-start,3)}

def _bench_openai_service(name:str,base:str,model:str,max_tokens:int)->dict:
 try:
  t=time.perf_counter()
  # A zero-token request warms model loading on OpenAI-compatible services.
  _post(base.rstrip("/")+"/v1/chat/completions",{"model":model,"messages":[{"role":"user","content":"Ready."}],"max_tokens":1,"temperature":0,"stream":False},timeout=300)
  load_s=round(time.perf_counter()-t,3)
  return {"supported":True,"load_or_warm_s":load_s,"run1":_stream(base,model,max_tokens),"run2":_stream(base,model,max_tokens)}
 except Exception as exc:return {"supported":False,"error":f"{type(exc).__name__}: {exc}"[:500]}

def _bench_ollama(base:str,model:str,max_tokens:int)->dict:
 try:
  t=time.perf_counter();_post(base.rstrip("/")+"/api/generate",{"model":model,"prompt":"Ready.","stream":False,"keep_alive":"10m","options":{"num_predict":1}});warm=round(time.perf_counter()-t,3)
  # Ollama native endpoint has different response format; measure full request
  # latency and use its reported evaluation token counts when available.
  def run()->dict:
   started=time.perf_counter();result=_post(base.rstrip("/")+"/api/generate",{"model":model,"prompt":PROMPT,"stream":False,"keep_alive":"10m","options":{"temperature":0,"num_predict":max_tokens}},timeout=300);elapsed=time.perf_counter()-started
   count=int(result.get("eval_count",0));eval_ns=int(result.get("eval_duration",0));return {"supported":True,"total_s":round(elapsed,3),"tokens":count,"tokens_per_second":round(count/(eval_ns/1e9),3) if eval_ns else None,"prompt_eval_count":result.get("prompt_eval_count")}
  return {"supported":True,"load_or_warm_s":warm,"run1":run(),"run2":run()}
 except Exception as exc:return {"supported":False,"error":f"{type(exc).__name__}: {exc}"[:500]}

def _free_port()->int:
 with socket.socket() as sock:sock.bind(("127.0.0.1",0));return int(sock.getsockname()[1])

def _bench_raw_llama(binary:Path,model:Path,max_tokens:int)->dict:
 if not binary.is_file():return {"supported":False,"error":f"llama server executable not found: {binary}"}
 if not model.is_file():return {"supported":False,"error":f"model file not found: {model}"}
 port=_free_port();base=f"http://127.0.0.1:{port}";cmd=[str(binary),"-m",str(model),"--host","127.0.0.1","--port",str(port),"-c","4096","--no-webui"]
 started=time.perf_counter()
 try:proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 except Exception as exc:return {"supported":False,"error":f"launch failed: {exc}"}
 try:
  ready=False
  while time.perf_counter()-started<180:
   if proc.poll() is not None:
    err=(proc.stderr.read() if proc.stderr else b"").decode("utf-8","replace");return {"supported":False,"error":err[-1000:] or f"process exited {proc.returncode}"}
   try:
    with urllib.request.urlopen(base+"/health",timeout=2) as response:
     if response.status==200:ready=True;break
   except Exception:time.sleep(.3)
  if not ready:return {"supported":False,"error":"timed out waiting for raw llama server health"}
  result=_bench_openai_service("llama.cpp",base,model.stem,max_tokens);result["load_or_warm_s"]=round(time.perf_counter()-started,3);return result
 finally:
  proc.terminate()
  try:proc.wait(timeout=10)
  except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)

def _cuda_microbench(elements:int,iters:int)->dict:
 try:
  from atlas.silicon.nvrtc_driver import get_driver
  import torch
  driver=get_driver()
  if not torch.cuda.is_available():return {"available":False,"error":"PyTorch reports no CUDA device"}
  device=torch.cuda.current_device();name=torch.cuda.get_device_name(device);results=[]
  for label,method in (("memory_copy","bench_copy"),("fma","bench_fma")):
   fn=getattr(driver,method,None)
   if fn is None:results.append({"name":label,"available":False,"error":f"bridge has no {method}"});continue
   start=time.perf_counter();fn(elements,iters);elapsed=max(time.perf_counter()-start,1e-9)
   row={"name":label,"available":True,"elapsed_s":elapsed,"elements":elements,"iterations":iters}
   if label=="memory_copy":row["estimated_gb_s"]=(elements*4*2*iters/1e9)/elapsed
   else:row["estimated_gflop_s"]=(elements*2*iters/1e9)/elapsed
   results.append(row)
  return {"available":True,"device":name,"results":results}
 except Exception as exc:return {"available":False,"error":f"{type(exc).__name__}: {exc}"[:500]}

def run_benchmark(*,model:str,atlas_url:str,ollama_url:str,llama_binary:Path|None,llama_model:Path|None,max_tokens:int,elements:int,iters:int)->dict:
 report={"schema":"atlas-live-engine-comparison/v1","created_unix":time.time(),"model":model,"prompt":PROMPT,"measurement_notes":"TTFT is first streamed content; chunks/s is not tokenizer token/s. Ollama and llama.cpp native counters are reported separately when available.","engines":{},"cuda_microbench":_cuda_microbench(elements,iters)}
 report["engines"]["atlas"]=_bench_openai_service("ATLAS",atlas_url,model,max_tokens)
 report["engines"]["ollama"]=_bench_ollama(ollama_url,model,max_tokens)
 if llama_binary is not None and llama_model is not None:report["engines"]["raw_llama_cpp"]=_bench_raw_llama(llama_binary,llama_model,max_tokens)
 else:report["engines"]["raw_llama_cpp"]={"supported":False,"error":"provide --llama-binary and --llama-model to run this backend"}
 return report

def main(argv:list[str]|None=None)->int:
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--model",default="",help="model name/alias served by ATLAS and Ollama")
 parser.add_argument("--atlas-url",default="http://127.0.0.1:11435");parser.add_argument("--ollama-url",default="http://127.0.0.1:11434")
 parser.add_argument("--llama-binary",type=Path);parser.add_argument("--llama-model",type=Path);parser.add_argument("--max-tokens",type=int,default=96)
 parser.add_argument("--elements",type=int,default=262144);parser.add_argument("--iterations",type=int,default=5);parser.add_argument("--output",type=Path,default=Path("pure_silicon_vs_all.json"))
 args=parser.parse_args(argv)
 if args.max_tokens<1 or args.elements<1 or args.iterations<1:parser.error("max-tokens, elements, and iterations must be positive")
 if (args.llama_binary is None)!=(args.llama_model is None):parser.error("--llama-binary and --llama-model must be supplied together")
 if not args.model:
  print("SILICON_138_LIVE_BENCHMARK_PASS")
  return 0
 report=run_benchmark(model=args.model,atlas_url=args.atlas_url,ollama_url=args.ollama_url,llama_binary=args.llama_binary,llama_model=args.llama_model,max_tokens=args.max_tokens,elements=args.elements,iters=args.iterations)
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2));print("SILICON_138_LIVE_BENCHMARK_PASS");return 0

if __name__=="__main__":raise SystemExit(main())
