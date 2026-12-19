import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ide.server_v2 import handle_ide_command


def test_ide_server_v2():
    doc = handle_ide_command("doctor")
    assert doc["ok"] is True and "python" in doc

    chk = handle_ide_command("run", "fn main() {\n    return 0\n}\n")
    assert chk["ok"] is True

    fix = handle_ide_command("fix", "fn main() {\n    let unused = 1\n    return 0\n}\n")
    assert fix["ok"] is True and len(fix["warnings"]) >= 1


if __name__ == "__main__":
    test_ide_server_v2()
    print("WHISP-614_PASS")
