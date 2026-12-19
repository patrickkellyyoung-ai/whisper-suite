"""WHISP-611: acceptance tests for LSP v2 inlay type hints & semantic tokens."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.lsp.lsp_inlay import (
    LEGEND,
    SEMANTIC_TOKEN_MODIFIERS,
    SEMANTIC_TOKEN_TYPES,
    TYPE_INDEX,
    InlayError,
    WhisperInlayLsp,
    analyze,
    decode_semantic_tokens,
    encode_semantic_tokens,
    inlay_hints,
    semantic_tokens,
)

SAMPLE = (
    "struct Pt:\n"
    "    x: i64\n"
    "\n"
    "fn dist(a: Pt) -> i64:\n"
    "    return a.x\n"
    "\n"
    "fn main():\n"
    "    let m = dist(p)\n"
    "    return m\n"
)


def _find(tokens, line, character):
    for tok in tokens:
        if tok.line == line and tok.character == character:
            return tok
    raise AssertionError(f"no token at ({line}, {character})")


def _hints_for(hints, line):
    return [h for h in hints if h.line == line]


# --------------------------------------------------------------------------- #
# Semantic tokens
# --------------------------------------------------------------------------- #


def test_semantic_token_classification_uses_real_spans() -> None:
    tokens = semantic_tokens(SAMPLE)
    assert isinstance(tokens, list) and tokens

    # "struct" keyword on line 0, "Pt" as a struct definition name.
    kw = _find(tokens, 0, 0)
    assert (kw.token_type, kw.length) == ("keyword", 6)
    name = _find(tokens, 0, 7)
    assert name.token_type == "struct" and name.length == 2
    assert name.modifiers & (1 << SEMANTIC_TOKEN_MODIFIERS.index("definition"))

    # Fields inside a struct body are properties.
    assert _find(tokens, 1, 4).token_type == "property"
    # "i64" primitive stays a variable-ish identifier (not a declared type).
    assert _find(tokens, 1, 7).token_type == "variable"

    # Function definition and parameter declaration.
    fn = _find(tokens, 3, 3)
    assert fn.token_type == "function"
    assert fn.modifiers & (1 << SEMANTIC_TOKEN_MODIFIERS.index("definition"))
    param = _find(tokens, 3, 8)
    assert param.token_type == "parameter"
    assert param.modifiers & (1 << SEMANTIC_TOKEN_MODIFIERS.index("declaration"))

    # Return type annotation is a type token.
    assert _find(tokens, 3, 18).token_type == "type"

    # Attribute access is a property; a bare binding is a variable.
    assert _find(tokens, 4, 13).token_type == "property"
    assert _find(tokens, 7, 17).token_type == "variable"


def test_readonly_modifier_for_immutable_let() -> None:
    tokens = semantic_tokens("let a = 1\nlet mut b = 2\n")
    readonly = 1 << SEMANTIC_TOKEN_MODIFIERS.index("readonly")
    declaration = 1 << SEMANTIC_TOKEN_MODIFIERS.index("declaration")

    let_a = _find(tokens, 0, 4)
    assert let_a.token_type == "variable"
    assert let_a.modifiers & readonly
    assert let_a.modifiers & declaration

    let_b = _find(tokens, 1, 8)
    assert let_b.token_type == "variable"
    assert not let_b.modifiers & readonly


def test_literal_classification_string_number_operator() -> None:
    tokens = semantic_tokens('let n = 12 + 1\nlet s = "ok"\n')
    assert _find(tokens, 0, 8).token_type == "number"
    assert _find(tokens, 0, 13).token_type == "number"
    assert _find(tokens, 0, 11).token_type == "operator"
    assert _find(tokens, 1, 8).token_type == "string"


def test_comments_are_classified_and_doc_comments_flagged() -> None:
    src = '## doc\nlet s = "a # not a comment"\n# plain\n'
    tokens = semantic_tokens(src)
    comments = [t for t in tokens if t.token_type == "comment"]
    assert [c.line for c in comments] == [0, 2], comments
    doc_bit = 1 << SEMANTIC_TOKEN_MODIFIERS.index("documentation")
    assert comments[0].modifiers & doc_bit
    assert not comments[1].modifiers & doc_bit
    # The "#" inside the string literal must not produce a comment token.
    assert all(c.line != 1 for c in comments)


def test_no_tokens_are_emitted_twice() -> None:
    tokens = semantic_tokens(SAMPLE)
    keys = [(t.line, t.character, t.length) for t in tokens]
    assert len(keys) == len(set(keys))


def test_legend_matches_token_type_indices() -> None:
    assert LEGEND["tokenTypes"] == list(SEMANTIC_TOKEN_TYPES)
    assert LEGEND["tokenModifiers"] == list(SEMANTIC_TOKEN_MODIFIERS)
    assert TYPE_INDEX["keyword"] == SEMANTIC_TOKEN_TYPES.index("keyword")
    for tok in semantic_tokens(SAMPLE):
        assert SEMANTIC_TOKEN_TYPES[tok.type_index] == tok.token_type


# --------------------------------------------------------------------------- #
# Delta encoding
# --------------------------------------------------------------------------- #


def test_encode_decode_round_trip() -> None:
    tokens = semantic_tokens(SAMPLE)
    data = encode_semantic_tokens(tokens)
    assert len(data) % 5 == 0
    assert decode_semantic_tokens(data) == tokens


def test_delta_encoding_is_relative_to_previous_token() -> None:
    tokens = semantic_tokens("let a = 1\n")
    data = encode_semantic_tokens(tokens)
    assert data[:5] == [0, 0, 3, TYPE_INDEX["keyword"], 0]
    second = data[5:10]
    assert second[0] == 0 and second[1] == 4  # same line, delta char 4
    third = data[10:15]
    assert third[0] == 0 and third[1] == 2  # delta char from "a" (4) to "=" (6)
    assert SEMANTIC_TOKEN_TYPES[third[3]] == "operator"


def test_encode_of_empty_list_is_empty() -> None:
    assert encode_semantic_tokens([]) == []
    assert decode_semantic_tokens([]) == []


def test_decode_rejects_misaligned_data() -> None:
    with pytest.raises(InlayError):
        decode_semantic_tokens([1, 2, 3])


# --------------------------------------------------------------------------- #
# Inlay type hints
# --------------------------------------------------------------------------- #


def test_inferred_types_for_let_bindings() -> None:
    src = (
        "fn main():\n"
        "    let i = 42\n"
        "    let f = 3.5 / 2\n"
        "    let s = \"hi\" + \" there\"\n"
        "    let items = [1, 2, 3]\n"
        "    return i\n"
    )
    hints = inlay_hints(src)
    labels = {(h.line, h.character): h.label for h in hints if h.kind == 1}
    assert labels[(1, 9)] == ": i64"
    assert labels[(2, 9)] == ": f64"
    assert labels[(3, 9)] == ": str"
    assert labels[(4, 13)] == ": list[i64]"


def test_no_hint_when_binding_is_annotated() -> None:
    src = "fn main():\n    let n: i64 = 3\n    return n\n"
    binding_hints = [h for h in inlay_hints(src) if h.kind == 1 and h.line == 1]
    assert binding_hints == [], binding_hints
    # The annotation is still classified as a type token.
    assert any(
        t.line == 1 and t.character == 11 and t.token_type == "type"
        for t in semantic_tokens(src)
    )


def test_type_propagates_through_identifier_and_call() -> None:
    src = (
        "fn double(v: i64) -> i64:\n"
        "    return v * 2\n"
        "\n"
        "fn main():\n"
        "    let base = 7\n"
        "    let copy = base\n"
        "    let twice = double(base)\n"
        "    return twice\n"
    )
    analysis = analyze(src)
    labels = {h.line: h.label for h in analysis.hints if h.kind == 1}
    assert labels[4] == ": i64"
    assert labels[5] == ": i64"
    assert labels[6] == ": i64"
    assert analysis.functions["double"].return_type == "i64"


def test_for_loop_variable_types() -> None:
    src = (
        "fn main():\n"
        "    let xs = [1, 2]\n"
        "    for n in range(3):\n"
        "        print(n)\n"
        "    for v in xs:\n"
        "        print(v)\n"
        "    return 0\n"
    )
    hints = {h.line: h.label for h in inlay_hints(src) if h.kind == 1}
    assert hints[2] == ": i64"
    assert hints[4] == ": i64"


def test_return_type_hint_inferred_from_unique_return() -> None:
    src = "fn build():\n    return 3.5 * 2\n\nfn main():\n    return build()\n"
    analysis = analyze(src)
    return_hints = [h for h in analysis.hints if h.kind == 1 and h.line == 0]
    assert len(return_hints) == 1
    assert return_hints[0].label == ": f64"
    # Positioned immediately after the parameter list.
    assert return_hints[0].character == len("fn build()")


def test_no_return_hint_for_annotated_or_mixed_returns() -> None:
    annotated = "fn a() -> str:\n    return \"x\"\n"
    mixed = "fn b(x: bool):\n    if x:\n        return 1\n    return \"nope\"\n"
    assert [h for h in inlay_hints(annotated) if h.kind == 1] == []
    assert [h for h in inlay_hints(mixed) if h.kind == 1] == []


def test_hint_line_range_filtering() -> None:
    src = (
        "fn main():\n"
        "    let a = 1\n"
        "    let b = 2.5\n"
        "    let c = \"s\"\n"
        "    return a\n"
    )
    only_middle = inlay_hints(src, 2, 2)
    assert [h.line for h in only_middle] == [2]
    assert only_middle[0].label == ": f64"
    # Lines 0-3: the inferred return of main plus the three bindings.
    bounded = inlay_hints(src, 0, 3)
    assert [h.line for h in bounded] == [0, 1, 2, 3]
    assert inlay_hints(src, 3, 3)[0].label == ": str"


# --------------------------------------------------------------------------- #
# Parameter name hints
# --------------------------------------------------------------------------- #


def test_parameter_hints_at_call_site() -> None:
    src = (
        "fn mix(left: i64, right: str) -> str:\n"
        "    return right\n"
        "\n"
        "fn main():\n"
        "    return mix(1, \"x\")\n"
    )
    hints = [h for h in inlay_hints(src) if h.kind == 2]
    assert [(h.line, h.character, h.label) for h in hints] == [
        (4, 15, "left:"),
        (4, 18, "right:"),
    ]
    assert all(h.padding_left and h.padding_right for h in hints)


def test_parameter_hints_skip_unknown_calls_and_extra_args() -> None:
    src = (
        "fn one(a: i64) -> i64:\n"
        "    return a\n"
        "\n"
        "fn main():\n"
        "    let x = one(1, 2, 3)\n"
        "    let y = missing(1, 2)\n"
        "    return x\n"
    )
    hints = [h for h in inlay_hints(src) if h.kind == 2]
    assert [h.label for h in hints] == ["a:"]
    assert hints[0].line == 4


def test_definition_site_does_not_emit_parameter_hints() -> None:
    src = "fn solo(a: i64) -> i64:\n    return a\n"
    assert [h for h in inlay_hints(src) if h.kind == 2] == []


# --------------------------------------------------------------------------- #
# API surface
# --------------------------------------------------------------------------- #


def test_analyze_reports_types_and_signatures() -> None:
    src = (
        "struct Pt:\n"
        "    x: i64\n"
        "\n"
        "enum Kind:\n"
        "    A\n"
        "\n"
        "fn make(x: i64) -> Pt:\n"
        "    return x\n"
    )
    analysis = analyze(src)
    assert analysis.types == ("Pt", "Kind")
    assert analysis.functions["make"].params == (("x", "i64"),)
    assert analysis.functions["make"].return_type == "Pt"
    assert analysis.semantic and analysis.hints == analysis.hints  # tuple
    assert isinstance(analysis.semantic, tuple)


def test_lexer_errors_surface_as_inlay_error() -> None:
    with pytest.raises(InlayError):
        semantic_tokens("fn main():\n\treturn 1\n")


def test_lsp_facade_shapes() -> None:
    lsp = WhisperInlayLsp()
    analysis = lsp.did_open(SAMPLE)
    assert len(analysis.semantic) == len(semantic_tokens(SAMPLE))

    payload = lsp.semantic_tokens_full()
    assert set(payload) == {"data"}
    assert len(payload["data"]) % 5 == 0
    decoded = decode_semantic_tokens(payload["data"])
    assert decoded == list(analysis.semantic)

    hints = lsp.inlay_hint()
    assert hints and all({"position", "label", "kind"} <= set(h) for h in hints)
    assert hints[0]["position"]["line"] == 6

    legend = lsp.legend()
    assert legend["tokenTypes"] == list(SEMANTIC_TOKEN_TYPES)

    # Explicit source overrides the open document.
    assert lsp.semantic_tokens_full("let q = 1\n")["data"][:5] == [0, 0, 3, TYPE_INDEX["keyword"], 0]


def test_empty_document_yields_no_tokens_or_hints() -> None:
    assert semantic_tokens("") == []
    assert inlay_hints("") == []
    analysis = analyze("")
    assert analysis.functions == {} and analysis.types == ()


if __name__ == "__main__":
    import inspect

    failed = 0
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report and continue the sweep
            failed += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"ok   {name}")
    assert failed == 0, f"{failed} test(s) failed"
    print(f"WHISP-611 PASS all {len(tests)} checks passed")
