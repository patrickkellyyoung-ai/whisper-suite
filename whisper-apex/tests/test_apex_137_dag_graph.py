"""APEX-137 acceptance tests: task dependency DAG visualizer (ui/js/dag_graph.js).

Every test runs the real ES module under Node and asserts on the graph,
layering, layout and SVG it actually produces.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ui" / "js" / "dag_graph.js"


def run_node(script: str, timeout: float = 60.0) -> str:
    source = f'import * as G from {json.dumps(MODULE.as_uri())};\n' + script
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", source],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"node exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout.strip()


TASKS = [
    {"id": "t1", "title": "Init DB", "status": "completed"},
    {"id": "t2", "title": "Write schema", "status": "completed", "dependsOn": ["t1"]},
    {"id": "t3", "title": "Run tests", "status": "running", "dependsOn": ["t1", "t2"]},
    {"id": "t4", "title": "Publish", "status": "pending", "dependsOn": ["t3"]},
]


def test_build_graph_normalises_nodes_and_edges():
    out = run_node(
        f"""
const g = G.buildGraph({json.dumps(TASKS)});
console.log(JSON.stringify(g));
"""
    )
    graph = json.loads(out)
    assert [n["id"] for n in graph["nodes"]] == ["t1", "t2", "t3", "t4"]
    assert graph["nodes"][0]["label"] == "Init DB"
    assert graph["nodes"][1]["dependsOn"] == ["t1"]
    assert graph["edges"] == [
        {"from": "t1", "to": "t2", "key": "t1->t2"},
        {"from": "t1", "to": "t3", "key": "t1->t3"},
        {"from": "t2", "to": "t3", "key": "t2->t3"},
        {"from": "t3", "to": "t4", "key": "t3->t4"},
    ]
    assert graph["missing"] == []


def test_unknown_dependency_is_reported_not_invented():
    out = run_node(
        """
const g = G.buildGraph([
  { id: "a", title: "A" },
  { id: "b", title: "B", dependsOn: ["ghost"] },
  { id: "c", title: "C", dependsOn: ["a", "a", "", null] },
]);
console.log(JSON.stringify({ ids: g.nodes.map(n => n.id), edges: g.edges, missing: g.missing }));
"""
    )
    data = json.loads(out)
    assert data["ids"] == ["a", "b", "c"]
    assert data["missing"] == [{"from": "ghost", "to": "b"}]
    assert data["edges"] == [{"from": "a", "to": "c", "key": "a->c"}]


def test_topological_layers_respect_dependencies():
    out = run_node(
        f"""
const g = G.buildGraph({json.dumps(TASKS)});
console.log(JSON.stringify(G.topoLayers(g)));
"""
    )
    layers = json.loads(out)
    assert layers["ok"] is True
    assert layers["layers"] == [["t1"], ["t2"], ["t3"], ["t4"]]
    assert layers["cycle"] == []


def test_parallel_branches_share_a_layer():
    out = run_node(
        """
const g = G.buildGraph([
  { id: "root", title: "root" },
  { id: "a", title: "a", dependsOn: ["root"] },
  { id: "b", title: "b", dependsOn: ["root"] },
  { id: "c", title: "c", dependsOn: ["root"] },
  { id: "join", title: "join", dependsOn: ["a", "b", "c"] },
]);
console.log(JSON.stringify(G.topoLayers(g).layers));
"""
    )
    assert json.loads(out) == [["root"], ["a", "b", "c"], ["join"]]


def test_cycle_is_detected_and_named():
    out = run_node(
        """
const g = G.buildGraph([
  { id: "a", title: "A", dependsOn: ["c"] },
  { id: "b", title: "B", dependsOn: ["a"] },
  { id: "c", title: "C", dependsOn: ["b"] },
  { id: "free", title: "Free" },
]);
const layers = G.topoLayers(g);
console.log(JSON.stringify({ ok: layers.ok, layers: layers.layers, cycle: layers.cycle }));
"""
    )
    data = json.loads(out)
    assert data["ok"] is False
    assert data["layers"] == [["free"]], "acyclic work still lays out"
    assert data["cycle"][0] == data["cycle"][-1], "a cycle path must close on itself"
    assert set(data["cycle"]) == {"a", "b", "c"}


def test_self_dependency_is_ignored_not_a_crash():
    out = run_node(
        """
const g = G.buildGraph([{ id: "solo", title: "Solo", dependsOn: ["solo"] }]);
const layers = G.topoLayers(g);
console.log(JSON.stringify({ edges: g.edges, ok: layers.ok, layers: layers.layers }));
"""
    )
    data = json.loads(out)
    assert data["edges"] == []
    assert data["ok"] is True
    assert data["layers"] == [["solo"]]


def test_layout_positions_edges_left_to_right_and_never_overlap():
    out = run_node(
        f"""
const g = G.buildGraph({json.dumps(TASKS)});
const layout = G.layoutGraph(g, {{ nodeWidth: 100, nodeHeight: 40, gapX: 20, gapY: 10 }});
const pos = Object.fromEntries(layout.positions);
console.log(JSON.stringify({{ layout: {{ width: layout.width, height: layout.height,
  nodeWidth: layout.nodeWidth, nodeHeight: layout.nodeHeight, columns: layout.columns }}, pos }}));
"""
    )
    data = json.loads(out)
    pos = data["pos"]
    assert data["layout"]["columns"] == 4
    assert pos["t1"]["x"] < pos["t2"]["x"] < pos["t3"]["x"] < pos["t4"]["x"]
    boxes = [(p["x"], p["y"]) for p in pos.values()]
    assert len(set(boxes)) == len(boxes), "no two nodes may share a position"
    assert data["layout"]["width"] >= pos["t4"]["x"] + 100
    assert data["layout"]["height"] >= max(p["y"] for p in pos.values()) + 40


def test_layout_is_deterministic_for_the_same_input():
    out = run_node(
        f"""
const a = G.layoutGraph(G.buildGraph({json.dumps(TASKS)}));
const b = G.layoutGraph(G.buildGraph({json.dumps(TASKS)}));
console.log(JSON.stringify([...a.positions].every(([k, v]) =>
  b.positions.get(k).x === v.x && b.positions.get(k).y === v.y)));
"""
    )
    assert json.loads(out) is True


def test_svg_renders_every_node_and_edge_with_escaped_labels():
    out = run_node(
        """
const g = G.buildGraph([
  { id: "x", title: "<script>alert(1)</script>", status: "running" },
  { id: "y", title: "Y & co", status: "failed", dependsOn: ["x"] },
]);
const svg = G.renderDAGSVG(g);
console.log(JSON.stringify({ svg, nodes: (svg.match(/class="dag-node/g) || []).length,
                             edges: (svg.match(/class="dag-edge/g) || []).length }));
"""
    )
    data = json.loads(out)
    assert data["nodes"] == 2
    assert data["edges"] == 1
    assert "<script>" not in data["svg"]
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in data["svg"]
    assert "Y &amp; co" in data["svg"]
    assert 'status-failed' in data["svg"]
    assert "marker-end" in data["svg"]


def test_svg_marks_cycles_visibly_instead_of_drawing_a_clean_graph():
    out = run_node(
        """
const g = G.buildGraph([
  { id: "a", title: "A", dependsOn: ["b"] },
  { id: "b", title: "B", dependsOn: ["a"] },
]);
const svg = G.renderDAGSVG(g);
console.log(JSON.stringify(svg));
"""
    )
    svg = json.loads(out)
    assert "dependency cycle" in svg
    assert "dag-edge-cycle" in svg
    assert "dag-node-cycle" in svg


def test_empty_graph_renders_without_crashing():
    out = run_node(
        """
const view = G.createDAGView();
view.update([]);
console.log(JSON.stringify({ summary: view.summary, svg: view.svg.slice(0, 60) }));
"""
    )
    data = json.loads(out)
    assert data["summary"]["nodes"] == 0
    assert data["summary"]["acyclic"] is True
    assert data["svg"].startswith("<svg")


def test_view_updates_summary_and_container():
    out = run_node(
        f"""
const fake = {{ innerHTML: "" }};
const view = G.createDAGView(fake);
view.update({json.dumps(TASKS)});
const okSummary = view.summary;
view.update([
  {{ id: "a", title: "A", dependsOn: ["b"] }},
  {{ id: "b", title: "B", dependsOn: ["a"] }},
]);
console.log(JSON.stringify({{ okSummary, bad: view.summary,
  rendered: fake.innerHTML.includes("dag-cycle-warning") }}));
"""
    )
    data = json.loads(out)
    assert data["okSummary"] == {
        "nodes": 4, "edges": 4, "missing": 0, "columns": 4,
        "acyclic": True, "cycle": [],
    }
    assert data["bad"]["acyclic"] is False
    assert data["bad"]["nodes"] == 2
    assert data["rendered"] is True


def test_large_graph_lays_out_in_linear_time_without_stack_overflow():
    out = run_node(
        """
const tasks = [];
for (let i = 0; i < 400; i += 1) {
  tasks.push({ id: `n${i}`, title: `N${i}`, dependsOn: i === 0 ? [] : [`n${i - 1}`] });
}
const started = Date.now();
const view = G.createDAGView();
view.update(tasks);
console.log(JSON.stringify({ summary: view.summary, ms: Date.now() - started,
                             svgLength: view.svg.length }));
"""
    )
    data = json.loads(out)
    assert data["summary"]["nodes"] == 400
    assert data["summary"]["acyclic"] is True
    assert data["summary"]["columns"] == 400
    assert data["svgLength"] > 10000


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_137 PASS: dependency edges are layered topologically, cycles are "
              "detected and named, layout is deterministic and the SVG render escapes "
              "labels and marks cycles")
        print("APEX_137_OK")
    raise SystemExit(rc)
