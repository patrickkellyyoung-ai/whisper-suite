import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.workspace_runner import WorkspacePackage, run_workspace, topological_order


def test_workspace_runner():
    pkgs = [
        WorkspacePackage("app", ["core", "cli"]),
        WorkspacePackage("cli", ["core"]),
        WorkspacePackage("core", []),
    ]
    order = topological_order(pkgs)
    assert order.index("core") < order.index("cli") < order.index("app")

    executed = []
    res = run_workspace(pkgs, lambda name: executed.append(name) or True)
    assert executed == order and all(res.values())


if __name__ == "__main__":
    test_workspace_runner()
    print("WHISP-674_PASS")
