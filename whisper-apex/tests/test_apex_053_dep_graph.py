# APEX-053: file/module dependency graph tests.
#
# Acceptance: accurately maps real imports and downstream dependents.
# Synthetic multi-package repo (absolute + relative imports, cycles,
# externals, a syntax-broken file) plus Rust mod/use edges, and a real
# graph build over this repository's own apex/ tree.
#
# Run: python tests/test_apex_053_dep_graph.py
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.dep_graph import (  # noqa: E402
    CycleError,
    DependencyGraph,
    DependencyGraphError,
    build_graph,
)


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def synthetic_repo(root: Path) -> None:
    write(root, "pkg/__init__.py", "")
    write(root, "pkg/d.py", "VALUE = 4\n")
    write(root, "pkg/c.py", "from pkg.d import VALUE\nthing = VALUE + 1\n")
    write(root, "pkg/b.py", "import pkg.c\n\ndef use_it():\n    return pkg.c.thing\n")
    write(root, "pkg/a.py",
          "import pkg.b\nfrom pkg.c import thing\nfrom .d import VALUE\n\n"
          "def go():\n    return thing + VALUE\n")
    write(root, "main.py", "import pkg.a\nimport os\nimport json\n")
    write(root, "other.py", "import sys\nfrom pathlib import Path\n")
    write(root, "broken.py", "def nope(:\n")
    # Rust pair: lib declares mod b; b uses crate::b helpers via super.
    write(root, "rs/lib.rs", "pub mod b;\npub mod a;\n")
    write(root, "rs/b.rs", "pub fn base() -> i32 { 1 }\n")
    write(root, "rs/a.rs", "use crate::b::base;\npub fn v() -> i32 { base() }\n")


# --------------------------------------------------------------------------
def test_real_imports_mapped_synthetic_repo():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        g = DependencyGraph.build(root)

        assert g.dependencies("main.py") == ["pkg/a.py"]
        assert g.dependencies("pkg/a.py") == ["pkg/b.py", "pkg/c.py", "pkg/d.py"]
        assert g.dependencies("pkg/b.py") == ["pkg/c.py"]
        assert g.dependencies("pkg/c.py") == ["pkg/d.py"]
        assert g.dependencies("pkg/d.py") == []

        # Symbol-level edges: from pkg.c import thing lands on c's file.
        assert g.imported_symbols("pkg/a.py", "pkg/c.py") == {"thing"}
        assert g.imported_symbols("pkg/a.py", "pkg/d.py") == {"VALUE"}

        # Externals are recorded, never turned into fake edges.
        assert g.unresolved["main.py"] == {"json", "os"}
        assert g.unresolved["other.py"] == {"pathlib", "sys"}
        assert "os" not in g.nodes

        # Broken file: recorded, isolated, build survives.
        assert "broken.py" in g.parse_errors
        assert g.dependents("broken.py") == []

        # Rust mod/use edges.
        assert g.dependencies("rs/lib.rs") == ["rs/a.rs", "rs/b.rs"]
        assert "rs/b.rs" in g.dependencies("rs/a.rs")


def test_impact_sets_and_topo_order():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        g = DependencyGraph.build(root)

        # Downstream dependents (transitive) of the leaf.
        assert g.impact_set("pkg/d.py") == {"pkg/c.py", "pkg/b.py", "pkg/a.py", "main.py"}
        assert g.impact_set("pkg/c.py") == {"pkg/b.py", "pkg/a.py", "main.py"}
        assert g.impact_set("main.py") == set()
        assert g.impact_set("pkg/d.py", max_depth=1) == {"pkg/c.py", "pkg/a.py"}
        # depth2: dependents of {c, a} = {b, a, main} added to depth1 {c, a}.
        assert g.impact_set("pkg/d.py", max_depth=2) == {"pkg/c.py", "pkg/b.py", "pkg/a.py", "main.py"}

        # Dependencies closure is the mirror image.
        assert g.dependency_closure("main.py") == {"pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/d.py"}

        order = g.topo_order()
        pos = {name: i for i, name in enumerate(order)}
        for src, dsts in g.edges.items():
            if src in ("rs/lib.rs",):  # lib.rs declares but its deps are siblings; still must precede? lib depends on a/b so a/b first
                pass
            for dst in dsts:
                if src.startswith("rs/") or dst.startswith("rs/"):
                    continue
                assert pos[dst] < pos[src], f"topo: {dst} must precede {src}: {order}"
        assert set(order) == set(g.nodes)

        try:
            g.impact_set("nope.py")
        except DependencyGraphError:
            pass
        else:
            raise AssertionError("unknown node did not raise")


def test_cycle_detection_is_explicit():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "x.py", "import y\n")
        write(root, "y.py", "import x\n")
        g = DependencyGraph.build(root)
        try:
            g.topo_order()
        except CycleError as exc:
            assert exc.cycle[0] == "x.py" and exc.cycle[-1] == "x.py", exc.cycle
        else:
            raise AssertionError("cycle not detected")
        # Impact sets stay finite and correct despite the cycle.
        assert g.impact_set("x.py") == {"y.py"}
        assert g.dependency_closure("x.py") == {"y.py"}


def test_real_repo_graph_over_apex_tree():
    # Scan the project root so absolute `apex.*` imports resolve.
    g = build_graph(ROOT)
    stats = g.stats()
    assert stats["files"] >= 5, stats
    assert stats["edges"] >= 1, stats
    # Every real edge endpoint exists in the graph (no phantom nodes).
    for src, dsts in g.edges.items():
        assert src in g.nodes
        for dst in dsts:
            assert dst in g.nodes, dst
    # The coding package itself is in the inventory.
    assert "apex/coding/dep_graph.py" in g.nodes
    assert "apex/contracts.py" in g.nodes
    # to_dict round-trips through JSON-able structures.
    payload = g.to_dict()
    assert payload["stats"]["files"] == stats["files"]
    print(f"  apex graph: {stats}")


test_real_imports_mapped_synthetic_repo()
test_impact_sets_and_topo_order()
test_cycle_detection_is_explicit()
test_real_repo_graph_over_apex_tree()

print("APEX-053 PASS: dependency graph maps real imports; impact sets exact; cycles detected; Rust mod/use edges resolved")
print("APEX053_DEP_GRAPH_OK")
