import uuid
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    requires_prompt: bool
    risk_level: str  # "low" | "medium" | "high"
    reason: str
    token: str | None = None


@dataclass
class PendingRequest:
    token: str
    tool_name: str
    arguments: dict
    risk_level: str
    status: str = "pending"  # pending | approved | denied


class MCPApprovalGate:
    """Approval gate for MCP tool calls with write/destructive annotation enforcement."""

    def __init__(self, policy: str = "auto_read_only"):
        if policy not in ("auto_read_only", "strict", "permissive"):
            raise ValueError(f"Unsupported policy: {policy}")
        self.policy = policy
        self.always_approved: set[str] = set()
        self.pending: dict[str, PendingRequest] = {}
        self.audit_log: list[dict] = []

    def classify_risk(self, annotations: dict | None) -> str:
        ann = annotations or {}
        if ann.get("destructiveHint"):
            return "high"
        if ann.get("readOnlyHint") is True:
            return "low"
        return "medium"

    def evaluate(
        self,
        tool_name: str,
        arguments: dict | None = None,
        annotations: dict | None = None,
    ) -> ApprovalDecision:
        risk = self.classify_risk(annotations)
        args = arguments or {}

        if self.policy == "permissive" and risk != "high":
            self.audit_log.append({"tool": tool_name, "risk": risk, "decision": "auto_approved"})
            return ApprovalDecision(True, False, risk, "permissive policy")

        if tool_name in self.always_approved and risk != "high":
            self.audit_log.append({"tool": tool_name, "risk": risk, "decision": "allowlisted"})
            return ApprovalDecision(True, False, risk, "tool in always_approved")

        if self.policy == "auto_read_only" and risk == "low":
            self.audit_log.append({"tool": tool_name, "risk": risk, "decision": "auto_read_only"})
            return ApprovalDecision(True, False, risk, "readOnlyHint=True")

        token = f"apr-{uuid.uuid4().hex[:10]}"
        self.pending[token] = PendingRequest(
            token=token,
            tool_name=tool_name,
            arguments=args,
            risk_level=risk,
        )
        reason = "destructiveHint=True requires explicit approval" if risk == "high" else "write/mutating tool requires approval"
        return ApprovalDecision(False, True, risk, reason, token=token)

    def resolve(self, token: str, approve: bool, remember: bool = False) -> PendingRequest:
        req = self.pending.get(token)
        if not req:
            raise KeyError(f"Unknown approval token: {token}")
        req.status = "approved" if approve else "denied"
        if approve and remember and req.risk_level != "high":
            self.always_approved.add(req.tool_name)
        self.audit_log.append({"tool": req.tool_name, "risk": req.risk_level, "decision": req.status, "token": token})
        return req
