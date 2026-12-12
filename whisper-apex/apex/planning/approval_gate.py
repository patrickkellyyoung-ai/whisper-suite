"""Hold a high-impact plan until an explicit approval is recorded."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.contracts import AgentState, ApexError, utc_now


class ApprovalRequired(ApexError):
    def __init__(self, plan_id: str):
        super().__init__("approval_required", f"{plan_id} is WAITING for approval", recoverable=True)
        self.plan_id = plan_id


class ApprovalGate:
    def __init__(self):
        self._plans: dict[str, dict] = {}

    def submit(self, plan_id: str, summary: str) -> dict:
        if not plan_id or not summary:
            raise ApexError("malformed", "plan id and summary are required")
        record = {
            "plan_id": plan_id,
            "summary": summary,
            "state": AgentState.WAITING,
            "approval": None,
        }
        self._plans[plan_id] = record
        return dict(record)

    def approve(self, plan_id: str, actor: str) -> dict:
        if not actor or not actor.strip():
            raise ApexError("malformed", "approval needs a named actor")
        plan = self._require(plan_id)
        plan["approval"] = {"actor": actor.strip(), "at": utc_now(), "decision": "approved"}
        plan["state"] = AgentState.READY
        return dict(plan["approval"])

    def execute(self, plan_id: str) -> str:
        plan = self._require(plan_id)
        approval = plan["approval"]
        if plan["state"] != AgentState.READY or not approval or approval.get("decision") != "approved":
            raise ApprovalRequired(plan_id)
        plan["state"] = AgentState.EXECUTING
        return plan["summary"]

    def _require(self, plan_id: str) -> dict:
        if plan_id not in self._plans:
            raise ApexError("missing", plan_id)
        return self._plans[plan_id]


def main() -> None:
    gate = ApprovalGate()
    submitted = gate.submit("plan-1", "rename the index")
    if submitted["state"] != AgentState.WAITING:
        raise SystemExit("plan did not start WAITING")
    try:
        gate.execute("plan-1")
        raise SystemExit("executed without approval")
    except ApprovalRequired:
        pass
    recorded = gate.approve("plan-1", "Kelly")
    if recorded["actor"] != "Kelly" or recorded["decision"] != "approved":
        raise SystemExit("approval was not recorded")
    if gate.execute("plan-1") != "rename the index":
        raise SystemExit("approved plan did not run")
    print("blocked=1 approved_by=Kelly state=EXECUTING")
    print("APEX-080_OK")
    print("PASS")


if __name__ == "__main__":
    main()
