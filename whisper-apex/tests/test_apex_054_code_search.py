# APEX-054: combined regex + symbol search tests.
#
# Acceptance: finds exact symbol and literal matches with exact
# file/line/snippet context - on a synthetic multi-language repo
# (qualified Python names, JS/Rust extractors, known line:col) and on
# this repository itself.
#
# Run: python tests/test_apex_054_code_search.py
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.code_search import (  # noqa: E402
    combined_search,
    main,
    search_symbol,
    search_text,
)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def synthetic_repo(root: Path) -> dict[str, list[str]]:
    lines = {
        "pkg/mod.py": [
            "import os",                                   # 1
            "from pkg.util import helper",                 # 2
            "",                                            # 3
            "class Widget:",                               # 4
            "    def render(self):",                       # 5
            "        return 'needle-42 rendered'",         # 6
            "",                                            # 7
            "def top_level():",                            # 8
            "    return helper()",                         # 9
        ],
        "pkg/util.py": [
            "def helper():",                               # 1
            "    return 7",                                # 2
        ],
        "app.js": [
            "function greet(name) {",                      # 1
            "  return 'hi ' + name;",                      # 2
            "}",                                           # 3
            "const arrow = (x) => x * 2;",                 # 4
            "class Greeter {}",                            # 5
        ],
        "lib.rs": [
            "pub struct Config { pub size: usize }",       # 1
            "impl Config {",                               # 2
            "    pub fn new() -> Self { Config { size: 0 } }",  # 3
            "}",                                           # 4
            "fn compute(x: i32) -> i32 { x + 1 }",         # 5
        ],
    }
    for rel, ls in lines.items():
        write(root, rel, "\n".join(ls) + "\n")
    return lines


def hd(report):
    return {(h.path, h.line) for h in report.hits}


# --------------------------------------------------------------------------
def test_symbol_search_exact_locations():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)

        cases = [
            ("Widget", {("pkg/mod.py", 4)}),
            ("Widget.render", {("pkg/mod.py", 5)}),
            ("render", {("pkg/mod.py", 5)}),
            ("top_level", {("pkg/mod.py", 8)}),
            ("helper", {("pkg/mod.py", 2), ("pkg/util.py", 1)}),
            ("greet", {("app.js", 1)}),
            ("arrow", {("app.js", 4)}),
            ("Greeter", {("app.js", 5)}),
            ("compute", {("lib.rs", 5)}),
            ("Config", {("lib.rs", 1), ("lib.rs", 2)}),
            ("new", {("lib.rs", 3)}),
        ]
        for name, expected in cases:
            report = search_symbol(root, name)
            assert hd(report) == expected, (name, [(h.path, h.line, h.match) for h in report.hits])
            for hit in report.hits:
                assert hit.col >= 1 and hit.snippet, hit.to_dict()

        # Column exactness: 'def helper' starts at col 1; class Widget col 1.
        helper_hits = search_symbol(root, "helper").hits
        util_hit = next(h for h in helper_hits if h.path == "pkg/util.py")
        assert util_hit.col == 5, util_hit.to_dict()  # "def helper" -> name at col 5
        widget_hit = search_symbol(root, "Widget").hits[0]
        assert widget_hit.col == 7, widget_hit.to_dict()  # "class Widget"


def test_regex_and_literal_search_exact():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        lines = synthetic_repo(root)

        report = search_text(root, r"needle-\d+")
        assert [(h.path, h.line) for h in report.hits] == [("pkg/mod.py", 6)]
        hit = report.hits[0]
        expected_col = lines["pkg/mod.py"][5].index("needle-42") + 1
        assert hit.col == expected_col and hit.match == "needle-42"
        assert "needle-42 rendered" in hit.snippet

        lit = search_text(root, "NEEDLE-42", regex=False, case_sensitive=False)
        assert [(h.path, h.line) for h in lit.hits] == [("pkg/mod.py", 6)]
        assert lit.hits[0].kind == "literal"
        strict = search_text(root, "NEEDLE-42", regex=False, case_sensitive=True)
        assert strict.hits == []

        # Anchored class-level regex across files.
        cls = search_text(root, r"^class\s+\w+")
        assert {h.path for h in cls.hits} == {"pkg/mod.py", "app.js"}
        assert not cls.truncated and cls.files_scanned >= 4


def test_combined_search_dedupes_and_caps():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        synthetic_repo(root)
        both = combined_search(root, "helper")
        locations = {(h.path, h.line) for h in both.hits}
        assert ("pkg/util.py", 1) in locations and ("pkg/mod.py", 2) in locations
        # No duplicate (path,line,col) records.
        keys = [(h.path, h.line, h.col) for h in both.hits]
        assert len(keys) == len(set(keys))

        capped = search_text(root, r"\w+", max_results=3)
        assert len(capped.hits) == 3 and capped.truncated is True


def test_real_repo_search():
    report = search_symbol(ROOT, "DependencyGraph")
    hits = [(h.path, h.line) for h in report.hits]
    assert ("apex/coding/dep_graph.py", hits[0][1]) in hits or any(
        p == "apex/coding/dep_graph.py" for p, _ in hits), hits[:5]
    dep_hit = next(h for h in report.hits if h.path == "apex/coding/dep_graph.py")
    assert "class DependencyGraph" in dep_hit.snippet, dep_hit.to_dict()

    lit = search_text(ROOT, "APEX053_DEP_GRAPH_OK", regex=False, case_sensitive=True)
    assert any(h.path == "tests/test_apex_053_dep_graph.py" for h in lit.hits)

    assert main([str(ROOT), "DependencyGraph", "--symbol"]) == 0


test_symbol_search_exact_locations()
test_regex_and_literal_search_exact()
test_combined_search_dedupes_and_caps()
test_real_repo_search()

print("APEX-054 PASS: regex + symbol search return exact file/line/col/snippet (Python/JS/Rust + real repo)")
print("APEX054_CODE_SEARCH_OK")
