"""Minimal newline-delimited JSON-RPC 2.0 peer used to exercise stdio_transport.

Methods:
  echo        -> returns {"echo": params}
  slow        -> sleeps params["seconds"] before replying (for timeout tests)
  fail        -> returns a JSON-RPC error object
  notify_me   -> emits a notification, then replies
"""
import json
import sys
import time


def reply(msg_id, result=None, error=None):
    out = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        out["error"] = error
    else:
        out["result"] = result
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()


def main():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}
        if msg_id is None:
            continue  # notification from client: no reply
        if method == "echo":
            reply(msg_id, {"echo": params})
        elif method == "slow":
            time.sleep(float(params.get("seconds", 0)))
            reply(msg_id, {"slept": params.get("seconds", 0)})
        elif method == "fail":
            reply(msg_id, error={"code": -32601, "message": "no such thing", "data": {"m": method}})
        elif method == "notify_me":
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "progress", "params": {"n": 1}}) + "\n")
            sys.stdout.flush()
            reply(msg_id, {"done": True})
        else:
            reply(msg_id, error={"code": -32601, "message": f"unknown method {method}"})


if __name__ == "__main__":
    main()
