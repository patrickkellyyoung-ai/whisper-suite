"""SILICON-138 report, service, and metric parsing tests."""
from __future__ import annotations
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import pytest
FILE=Path(__file__).resolve().parents[2]/"benchmarks"/"pure_silicon_vs_all.py"
SPEC=importlib.util.spec_from_file_location("pure_silicon_vs_all",FILE);bench=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=bench;SPEC.loader.exec_module(bench)
PASS_TOKEN="SILICON_138_LIVE_BENCHMARK_PASS"

class _Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  size=int(self.headers.get("Content-Length","0"));body=json.loads(self.rfile.read(size) or b"{}")
  if self.path.endswith("/v1/chat/completions") and body.get("stream"):
   payload=(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'+b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'+b'data: [DONE]\n\n')
   self.send_response(200);self.send_header("Content-Type","text/event-stream");self.send_header("Content-Length",str(len(payload)));self.end_headers();self.wfile.write(payload);return
  payload=json.dumps({"ok":True,"eval_count":7,"eval_duration":1000000000,"prompt_eval_count":3}).encode();self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(payload)));self.end_headers();self.wfile.write(payload)

@pytest.fixture
def service():
 server=HTTPServer(("127.0.0.1",0),_Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 try:yield f"http://127.0.0.1:{server.server_port}"
 finally:server.shutdown();thread.join(timeout=2);server.server_close()

def test_live_openai_stream_metrics(service):
 result=bench._stream(service,"tiny",8)
 assert result["supported"] and result["stream_chunks"]==2 and result["characters"]==11 and result["ttft_ms"]>=0

def test_ollama_metrics_use_native_token_counters(service):
 result=bench._bench_ollama(service,"tiny",8)
 assert result["supported"] and result["run1"]["tokens"]==7 and result["run1"]["tokens_per_second"]==7.0

def test_unreachable_backend_is_reported_without_fake_measurements():
 result=bench._bench_openai_service("ATLAS","http://127.0.0.1:1","tiny",2)
 assert result["supported"] is False and "error" in result and "ttft_ms" not in result

def test_report_shape_and_explicit_missing_llama_fields(monkeypatch):
 monkeypatch.setattr(bench,"_bench_openai_service",lambda *a:{"supported":False,"error":"offline"})
 monkeypatch.setattr(bench,"_bench_ollama",lambda *a:{"supported":False,"error":"offline"})
 monkeypatch.setattr(bench,"_cuda_microbench",lambda *a:{"available":False,"error":"no device"})
 report=bench.run_benchmark(model="tiny",atlas_url="http://atlas",ollama_url="http://ollama",llama_binary=None,llama_model=None,max_tokens=4,elements=16,iters=1)
 assert report["schema"]=="atlas-live-engine-comparison/v1"
 assert set(report["engines"])=={"atlas","ollama","raw_llama_cpp"}
 assert report["engines"]["raw_llama_cpp"]["supported"] is False
 assert report["cuda_microbench"]["available"] is False

def main()->int:
 result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print(PASS_TOKEN)
 return int(result)
if __name__=="__main__":raise SystemExit(main())
