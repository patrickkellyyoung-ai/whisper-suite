"""WHISP2-124-R2 acceptance tests: tree-sitter-whisper grammar generator."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from whisper_lang.ecosystem.treesitter_wh import (
    declared_rules,
    generate_grammar_js,
    generate_project,
    query_node_names,
    validate_generated,
)
from whisper_lang.frontend.lexer import KEYWORDS, TWO_CHAR_OPS

NODE = shutil.which("node")


@pytest.fixture()
def project(tmp_path):
    written = generate_project(tmp_path / "tree-sitter-whisper")
    return tmp_path / "tree-sitter-whisper", written


def test_project_files_written(project):
    out, written = project
    assert sorted(written) == [
        "grammar.js", "package.json", "queries/folds.scm", "queries/highlights.scm",
        "queries/indents.scm", "queries/injections.scm", "tree-sitter.json",
    ]
    for path in written.values():
        assert path.is_file() and path.stat().st_size > 0


def test_grammar_contains_every_real_keyword_and_operator(project):
    out, _ = project
    grammar = (out / "grammar.js").read_text(encoding="utf-8")
    for keyword in KEYWORDS:
        assert f"'{keyword}'" in grammar, f"missing keyword {keyword}"
    for op in TWO_CHAR_OPS:
        assert f"'{op}'" in grammar, f"missing operator {op}"


def test_grammar_declares_core_rules(project):
    out, _ = project
    rules = declared_rules((out / "grammar.js").read_text(encoding="utf-8"))
    for expected in ("source_file", "block", "function_definition", "let_statement",
                     "binary_expression", "pipe_expression", "optional_chain_expression",
                     "wgsl_block", "comment"):
        assert expected in rules, f"missing rule {expected}"
    assert len(rules) >= 40


def test_queries_reference_only_declared_nodes(project):
    out, _ = project
    assert validate_generated(out) == []
    rules = declared_rules((out / "grammar.js").read_text(encoding="utf-8"))
    for query_file in (out / "queries").glob("*.scm"):
        nodes = query_node_names(query_file.read_text(encoding="utf-8"))
        assert nodes, f"{query_file.name} references no nodes"
        for node in nodes:
            assert node in rules or node in {"comment", "block"}, f"{query_file.name}: {node}"


def test_generation_is_deterministic(tmp_path):
    first = generate_project(tmp_path / "a")
    second = generate_project(tmp_path / "b")
    assert sorted(first) == sorted(second)
    for relative in first:
        assert first[relative].read_bytes() == second[relative].read_bytes(), relative


def test_grammar_is_valid_javascript(project):
    if NODE is None:
        pytest.skip("node not available")
    out, _ = project
    result = subprocess.run([NODE, "--check", "grammar.js"], cwd=out,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_grammar_loads_under_tree_sitter_dsl_shape(project):
    if NODE is None:
        pytest.skip("node not available")
    out, _ = project
    script = (
        "global.grammar = (g) => g;"
        "const g = require('./grammar.js');"
        "if (g.name !== 'whisper') throw new Error('bad name');"
        "if (!g.rules.source_file) throw new Error('no source_file');"
        "for (const [name, rule] of Object.entries(g.rules)) {"
        "  if (typeof rule !== 'function') throw new Error(name + ' is not a rule function');"
        "}"
        "process.stdout.write('RULES=' + Object.keys(g.rules).length);"
    )
    result = subprocess.run([NODE, "-e", script], cwd=out,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.split("RULES=")[1]) >= 40


def test_metadata_files_are_valid_json_and_reference_real_queries(project):
    out, _ = project
    metadata = json.loads((out / "tree-sitter.json").read_text(encoding="utf-8"))
    grammar = metadata["grammars"][0]
    assert grammar["scope"] == "source.whisper"
    assert grammar["file-types"] == ["wh"]
    for key in ("highlights", "injections", "folds", "indents"):
        assert (out / grammar[key]).is_file(), f"{key} query missing"
    package = json.loads((out / "package.json").read_text(encoding="utf-8"))
    assert package["name"] == "tree-sitter-whisper"
    assert package["tree-sitter"][0]["scope"] == "source.whisper"


def test_highlight_queries_cover_key_categories(project):
    out, _ = project
    highlights = (out / "queries" / "highlights.scm").read_text(encoding="utf-8")
    for capture in ("@keyword", "@string", "@number", "@comment", "@type",
                    "@function", "@variable", "@operator"):
        assert capture in highlights, f"missing capture {capture}"
    injections = (out / "queries" / "injections.scm").read_text(encoding="utf-8")
    assert "wgsl" in injections and (out / "grammar.js").read_text(encoding="utf-8").count("wgsl_block") >= 1


def test_validate_catches_an_undeclared_query_node(tmp_path):
    out = tmp_path / "broken"
    generate_project(out)
    query = out / "queries" / "highlights.scm"
    query.write_text(query.read_text(encoding="utf-8") + "\n(not_a_real_node) @broken\n", encoding="utf-8")
    problems = validate_generated(out)
    assert any("not_a_real_node" in p for p in problems)
