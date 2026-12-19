"""Build real manifest/lock graphs and exercise the standalone CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.pkg.dep_graph import build_graph, cmd_graph, render_graph
from whisper_lang.pkg.manifest import LockedPackage, ManifestError, render_lockfile


@pytest.fixture
def project(tmp_path):
    (tmp_path / "whisper.toml").write_text(
        '[package]\nname="app"\nversion="1.0.0"\nentry="main.wh"\n'
        '[dependencies]\nalpha="^1.0.0"\nbeta="1.0.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "main.wh").write_text('print("graph example")\n', encoding="utf-8")
    return tmp_path


def lock(project):
    packages = [
        LockedPackage("beta", "1.0.0", {"shared": "^1.0.0"}),
        LockedPackage("shared", "1.2.0", {"alpha": "1.0.0"}),
        LockedPackage("alpha", "1.0.0", {"shared": "^1.0.0"}),
    ]
    (project / "whisper.lock").write_text(render_lockfile(packages), encoding="utf-8")


def test_unresolved_manifest_is_honest(project):
    graph = build_graph(project)
    assert [(node.name, node.version) for node in graph.nodes] == [
        ("app", "1.0.0"), ("alpha", None), ("beta", None)
    ]
    assert [(edge.source, edge.target) for edge in graph.edges] == [("@root", "alpha"), ("@root", "beta")]
    assert graph.cycles == ()
    assert "alpha@unresolved" in render_graph(graph)
    assert not (project / "whisper.lock").exists()


def test_real_transitive_diamond_and_cycle(project):
    lock(project)
    graph = build_graph(project)
    assert len(graph.nodes) == 4 and len(graph.edges) == 5
    assert graph.cycles == (("alpha", "shared", "alpha"),)
    text = render_graph(graph)
    assert "shared@1.2.0" in text
    assert "cycle: alpha@1.0.0 -> shared@1.2.0 -> alpha@1.0.0" in text
    assert json.loads(render_graph(graph, "json")) == graph.to_dict()
    svg = ET.fromstring(render_graph(graph, "svg"))
    node_ids = {element.attrib["data-node"] for element in svg if "data-node" in element.attrib}
    edges = {(element.attrib["data-source"], element.attrib["data-target"])
             for element in svg if "data-source" in element.attrib}
    assert node_ids == {"@root", "alpha", "beta", "shared"}
    assert edges == {("@root", "alpha"), ("@root", "beta"), ("alpha", "shared"),
                     ("beta", "shared"), ("shared", "alpha")}
    assert '"alpha" -> "shared" [label="^1.0.0"]' in render_graph(graph, "dot")
    assert render_graph(build_graph(project), "svg") == render_graph(graph, "svg")


def test_stale_duplicate_and_missing_transitive_locks_fail(project):
    lock(project)
    path = project / "whisper.lock"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace('version = "1.2.0"', 'version = "2.0.0"'), encoding="utf-8")
    with pytest.raises(ManifestError, match="does not satisfy"):
        build_graph(project)
    path.write_text(original + '\n[[package]]\nname="alpha"\nversion="1.0.0"\n', encoding="utf-8")
    with pytest.raises(ManifestError, match="duplicate"):
        build_graph(project)
    path.write_text(render_lockfile([LockedPackage("alpha", "1.0.0", {"missing": "1.0.0"}),
                                    LockedPackage("beta", "1.0.0")]), encoding="utf-8")
    with pytest.raises(ManifestError, match="unlocked"):
        build_graph(project)


def test_standalone_cli_and_persistent_svg(project):
    lock(project)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    path = project / "graph.svg"
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "pkg", "graph", str(project),
         "--format", "svg", "--output", str(path)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "wrote" in result.stdout
    assert ET.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    assert path.read_text(encoding="utf-8") == render_graph(build_graph(project), "svg")


def test_cli_errors_are_explicit(tmp_path, capsys):
    assert cmd_graph(tmp_path) == 1
    assert "dependency graph" in capsys.readouterr().err


def test_deep_real_lockfile_cycle_without_recursion(project):
    manifest = project / "whisper.toml"
    manifest.write_text(
        '[package]\nname="app"\nversion="1.0.0"\nentry="main.wh"\n'
        '[dependencies]\np0="1.0.0"\n', encoding="utf-8",
    )
    count = 1100
    packages = [LockedPackage(f"p{i}", "1.0.0", {f"p{(i + 1) % count}": "1.0.0"})
                for i in range(count)]
    (project / "whisper.lock").write_text(render_lockfile(packages), encoding="utf-8")
    graph = build_graph(project)
    assert len(graph.nodes) == count + 1
    assert len(graph.edges) == count + 1
    assert graph.cycles == (tuple([*(f"p{i}" for i in range(count)), "p0"]),)
