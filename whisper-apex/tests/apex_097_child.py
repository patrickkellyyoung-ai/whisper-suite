"""Child process for the APEX-097 hard-kill tests: runs the plan and dies with os._exit at a chosen fault point.

usage: python -I apex_097_child.py ROOT DB LOG RUN_ID N [POINT STEP]
No cleanup handlers run on os._exit, exactly like a power cut / kill -9: the lease stays held and nothing is flushed.
"""
import json
import os
import sys

root, db, log, run_id, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
point, step = (sys.argv[6], sys.argv[7]) if len(sys.argv) > 7 else (None, None)
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "tests"))

from apex.runtime.resume import CheckpointStore, ResumeEngine  # noqa: E402
from apex_097_steps import make_steps  # noqa: E402


def fault(p, s):
    if point is not None and p == point and s == step:
        os._exit(77)


store = CheckpointStore(db)
engine = ResumeEngine(store, fault=fault, lease_seconds=3600)
result = engine.run(run_id, make_steps(n, log))
print(json.dumps({"status": result.status, "results": result.results}))
