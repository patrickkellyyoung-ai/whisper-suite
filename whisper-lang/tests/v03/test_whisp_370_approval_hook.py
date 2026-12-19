import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.approval_hook import ToolApprovalGuard, ToolPermissionDenied


def test_approval_hook():
    guard = ToolApprovalGuard(
        auto_allow={"read_file"},
        on_tool_call=lambda name, args: name == "write_file" and args.get("safe") is True,
    )
    guard.authorize("read_file", {})
    guard.authorize("write_file", {"safe": True})

    try:
        guard.authorize("delete_db", {})
        assert False, "Expected ToolPermissionDenied"
    except ToolPermissionDenied:
        pass


if __name__ == "__main__":
    test_approval_hook()
    print("WHISP-370_PASS")
