"""SILICON-122 dashboard telemetry UI tests execute the real JS module."""
from __future__ import annotations
import json
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODULE=ROOT/"dashboard"/"silicon_telemetry.js"
INDEX=ROOT/"dashboard"/"index.html"
PASS_TOKEN="SILICON_122_TELEMETRY_PASS"

def _node()->str:
 path=shutil.which("node")
 if not path:raise RuntimeError("Node.js is required to execute dashboard module tests")
 return path

def _invoke(snapshot:dict)->dict:
 result=subprocess.run([_node(),str(MODULE),"--json",json.dumps(snapshot)],capture_output=True,text=True,check=False,timeout=20)
 if result.returncode:raise AssertionError(result.stderr or result.stdout)
 return json.loads(result.stdout)

def test_renders_actual_ptx_gpu_bandwidth_and_slot_measurements():
 sample={"sampled_at":"2026-12-14T04:00:00Z","ptx_cache":{"files":4,"bytes":2048,"hits":8,"misses":2,"path":"cache/ptx"},"gpus":[{"name":"GPU A","backend":"CUDA","bandwidth_gb_s":321.5,"memory_used_bytes":1024,"memory_total_bytes":4096,"utilization_percent":45}],"slots":{"used":2,"total":5,"active_requests":1}}
 result=_invoke(sample);html=result["html"]
 assert result["data"]["ptx"]["hits"]==8
 assert "321.50 GB/s" in html and "2 / 5" in html and "GPU A" in html and "2.0 KiB" in html

def test_unknown_metrics_are_marked_unavailable_instead_of_invented():
 result=_invoke({"ptx_cache":{},"gpus":[],"slots":{}})
 assert "Unavailable" in result["html"] and result["data"]["gpus"]==[]

def test_rejects_inconsistent_live_observations():
 result=subprocess.run([_node(),str(MODULE),"--json",json.dumps({"ptx_cache":{},"gpus":[],"slots":{"used":3,"total":2}})],capture_output=True,text=True,check=False,timeout=20)
 assert result.returncode!=0 and "Used slots exceed" in result.stderr

def test_dashboard_loads_module_and_mounts_live_endpoint():
 html=INDEX.read_text(encoding="utf-8")
 assert 'src="js/silicon_telemetry.js"' in html
 assert '/api/silicon/telemetry' in html

def test_browser_mount_polls_and_updates_dom():
 script = r'''const api=require(process.argv[1]);let calls=0;const node={innerHTML:"",textContent:""};
const snapshot={ptx_cache:{files:1,bytes:10,hits:2,misses:1},gpus:[],slots:{used:1,total:2}};
const fetch=async(url)=>{calls++;return {ok:true,json:async()=>snapshot};};
const panel=api.mount(node,{url:"/telemetry",intervalMs:250,fetch});
panel.refresh().then(()=>{if(!node.innerHTML.includes("1 / 2")||calls<1)process.exit(2);panel.stop();console.log("mount-ok");}).catch(()=>process.exit(3));'''
 result=subprocess.run([_node(),"-e",script,str(MODULE)],capture_output=True,text=True,check=False,timeout=20)
 assert result.returncode==0 and "mount-ok" in result.stdout

def main()->int:
 import pytest
 result=pytest.main([str(Path(__file__).resolve()),"-q","-s","-p","no:cacheprovider"])
 if result==pytest.ExitCode.OK:print(PASS_TOKEN)
 return int(result)
if __name__=="__main__":raise SystemExit(main())
