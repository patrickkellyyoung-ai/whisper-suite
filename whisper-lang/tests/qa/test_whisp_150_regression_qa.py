import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.drop_scopes import DropScopePlanner


def test_protected_compiler_defect_regressions():
    planner = DropScopePlanner()
    planner.enter_scope()
    planner.enter_scope()
    assert len(planner._scopes) == 2


if __name__ == "__main__":
    test_protected_compiler_defect_regressions()
    print("WHISP-150_PASS")
