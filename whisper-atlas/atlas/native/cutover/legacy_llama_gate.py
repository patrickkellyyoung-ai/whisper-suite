"""Explicit command-line opt-in policy for the legacy inference runtime."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Sequence

TOKEN = "ATLAS3-163-R2_OK"
LEGACY_FLAG = "--legacy-llama"


@dataclass(frozen=True)
class LegacyDecision:
    allowed: bool
    flag: str = LEGACY_FLAG
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"allowed": self.allowed, "flag": self.flag, "reason": self.reason}


def legacy_decision(argv: Sequence[str] | None = None) -> LegacyDecision:
    """Authorize legacy use only when the exact opt-in flag is present."""
    args = list(sys.argv[1:] if argv is None else argv)
    count = args.count(LEGACY_FLAG)
    if count == 1:
        return LegacyDecision(True, reason="explicit command-line opt-in")
    if count > 1:
        return LegacyDecision(False, reason="duplicate legacy opt-in flag")
    return LegacyDecision(False, reason="legacy runtime requires --legacy-llama")


def legacy_runtime_allowed(argv: Sequence[str] | None = None) -> bool:
    return legacy_decision(argv).allowed


def blocked_legacy_result(model_name: str, port: int) -> dict[str, object]:
    decision = legacy_decision()
    return {
        "ok": False,
        "port": None,
        "reused": False,
        "model": model_name,
        "message": decision.reason,
        "error": "legacy_runtime_opt_in_required",
        "required_flag": LEGACY_FLAG,
        "requested_port": port,
    }


def main() -> int:
    print(legacy_decision().to_dict())
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
