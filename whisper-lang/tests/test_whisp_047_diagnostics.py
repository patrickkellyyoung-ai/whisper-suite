"""WHISP-047 acceptance tests: rich source diagnostic renderer.

Acceptance: "verifies exact caret alignment on multi-line code."
"""

import pytest

from whisper_lang.sema.diagnostics import (
    Diagnostic,
    DiagnosticBag,
    render,
    render_all,
)

SOURCE = "let total = 0;\nlet y = x + 1;\nprint(y);\n"


def test_single_line_render_exact_shape():
    diag = Diagnostic(
        code="WHISP-E001", message="undefined variable `x`",
        line=2, col=9, length=1, hint="declare it first: let x = ...",
    )
    rendered = render(diag, SOURCE, filename="main.wh")
    assert rendered == (
        "error[WHISP-E001]: undefined variable `x`\n"
        " --> main.wh:2:9\n"
        "  |\n"
        "2 | let y = x + 1;\n"
        "  |         ^\n"
        "  = help: declare it first: let x = ..."
    )


def test_caret_alignment_under_span_start_and_length():
    diag = Diagnostic(code="E1", message="bad name", line=1, col=5, length=5)
    lines = render(diag, SOURCE, filename="m.wh").splitlines()
    source_line = lines[3]
    caret_line = lines[4]
    # '^' must sit exactly under 'total' in the rendered source line.
    source_col = source_line.index("total")
    caret_col = caret_line.index("^")
    assert caret_col == source_col
    assert caret_line.count("^") == 5


def test_multi_line_span_carets_on_every_covered_line():
    diag = Diagnostic(code="E2", message="crosses lines", line=1, col=5, length=20, file="m.wh")
    rendered = render(diag, SOURCE)
    lines = rendered.splitlines()
    caret_lines = [line for line in lines if "^" in line]
    assert len(caret_lines) == 2
    # First line: carets from 'total' to end of "let total = 0;" (10 chars).
    assert caret_lines[0].count("^") == 10
    # Second line: carets from column 1 through the span end (10 chars).
    assert caret_lines[1].count("^") == 10
    source_line_2 = next(line for line in lines if line.startswith("2 |"))
    assert caret_lines[1].index("^") == source_line_2.index("l"), "second-line carets start at column 1"


def test_gutter_widens_for_large_line_numbers():
    source = "\n".join(f"line {i}" for i in range(1, 105)) + "\n"
    diag = Diagnostic(code="E3", message="deep", line=100, col=1, length=4)
    rendered = render(diag, source, filename="big.wh")
    lines = rendered.splitlines()
    assert lines[1] == "   --> big.wh:100:1"
    assert lines[3].startswith("100 | line 100")
    assert "^^^^" in lines[4]


def test_tabs_expand_consistently_for_carets():
    source = "\tlet x = y;\n"
    diag = Diagnostic(code="E4", message="tabbed", line=1, col=6, length=1)
    rendered = render(diag, source, filename="t.wh")
    lines = rendered.splitlines()
    # '\tlet ' expands to 4 + 4 = 8 display cells before 'x'.
    assert lines[3].index("x") == lines[4].index("^")


def test_color_mode_adds_ansi_plain_mode_never_does():
    diag = Diagnostic(code="E5", message="colored", severity="warning", line=1, col=1, length=3)
    plain = render(diag, SOURCE)
    colored = render(diag, SOURCE, color=True)
    assert "\x1b[" not in plain
    assert "\x1b[" in colored
    assert "warning[E5]: colored" in plain


def test_render_all_sorts_by_position():
    diags = [
        Diagnostic(code="E2", message="later", line=3, col=1),
        Diagnostic(code="E1", message="earlier", line=1, col=1),
        Diagnostic(code="E1", message="same line later col", line=1, col=5),
    ]
    rendered = render_all(diags, SOURCE, filename="m.wh")
    positions = [rendered.index("earlier"), rendered.index("same line later col"), rendered.index("later")]
    assert positions == sorted(positions)


def test_bag_exit_codes_and_severities():
    bag = DiagnosticBag()
    bag.warning("W1", "careful", line=1, col=1)
    assert bag.exit_code() == 0
    assert not bag.has_errors
    bag.error("E1", "boom", line=2, col=1)
    assert bag.exit_code() == 1
    assert bag.has_errors
    assert "W1" in bag.render_all(SOURCE)


def test_validation_rejects_bad_diagnostics():
    with pytest.raises(ValueError):
        Diagnostic(code="", message="x")
    with pytest.raises(ValueError):
        Diagnostic(code="E", message="")
    with pytest.raises(ValueError):
        Diagnostic(code="E", message="x", severity="fatal")
    with pytest.raises(ValueError):
        Diagnostic(code="E", message="x", line=0)
    with pytest.raises(ValueError):
        Diagnostic(code="E", message="x", line=3, end_line=2)


def test_hint_line_and_no_hint():
    with_hint = render(
        Diagnostic(code="E6", message="m", line=1, col=1, hint="try this"), SOURCE
    )
    without = render(Diagnostic(code="E6", message="m", line=1, col=1), SOURCE)
    assert "= help: try this" in with_hint
    assert "= help:" not in without
