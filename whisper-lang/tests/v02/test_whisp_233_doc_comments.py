"""WHISP-233 acceptance tests: doc-comment AST attachment."""

import pytest

from whisper_lang.frontend.doc_comments import (
    attach_from_source,
    attach_to_declarations,
    find_declarations,
    render_markdown,
    scan_doc_blocks,
)


def test_module_and_item_docs_attach():
    source = (
        "//! Greeter module.\n"
        "//! Says hello politely.\n"
        "\n"
        "/// Greets one person.\n"
        "/// Returns the greeting.\n"
        "pub fn greet() {}\n"
    )
    result = attach_from_source(source)
    assert result.module_doc == "Greeter module.\nSays hello politely."
    assert result.doc_for("greet") == "Greets one person.\nReturns the greeting."
    assert result.errors == []


def test_all_decl_kinds_attach():
    source = "\n".join([
        "/// A function.", "fn a() {}",
        "/// A struct.", "struct B { x: int }",
        "/// An enum.", "enum C { X }",
        "/// A trait.", "trait D {}",
        "/// A type alias.", "type E = int",
        "pub fn undocumented() {}",
    ]) + "\n"
    result = attach_from_source(source)
    assert {a.name: a.kind for a in result.attached} == {
        "a": "fn", "B": "struct", "C": "enum", "D": "trait", "E": "type",
    }
    assert result.doc_for("undocumented") is None


def test_blank_line_breaks_attachment():
    source = "/// Detached doc.\n\nfn f() {}\n"
    result = attach_from_source(source)
    assert result.doc_for("f") is None
    assert len(result.orphans) == 1
    assert "Detached doc." in result.orphans[0].text


def test_four_slashes_is_not_a_doc_comment():
    source = "//// just a note\nfn f() {}\n"
    result = attach_from_source(source)
    assert result.doc_for("f") is None
    assert result.orphans == []


def test_late_module_doc_is_an_error():
    source = "fn f() {}\n\n//! too late\n"
    result = attach_from_source(source)
    assert len(result.errors) == 1
    assert "module doc" in result.errors[0]


def test_doc_text_stripping_rules():
    source = "///NoSpace\n///  two leading spaces kept one\n///\n///\nfn f() {}\n"
    result = attach_from_source(source)
    # One optional space stripped after ///; trailing blank doc lines trimmed.
    assert result.doc_for("f") == "NoSpace\n two leading spaces kept one"


def test_attach_to_parser_declarations_by_line():
    source = "/// Docs for the parser decl.\nfn parsed() {}\n"
    decls = [{"name": "parsed", "kind": "fn", "line": 2}]
    result = attach_to_declarations(source, decls)
    assert result.doc_for("parsed") == "Docs for the parser decl."
    assert result.attached[0].kind == "fn"


def test_attach_to_declarations_orphans_unmatched_blocks():
    source = "/// Nowhere to go.\n\nfn parsed() {}\n"
    decls = [{"name": "parsed", "kind": "fn", "line": 3}]
    result = attach_to_declarations(source, decls)
    assert result.doc_for("parsed") is None
    assert any("Nowhere" in o.text for o in result.orphans)


def test_find_declarations_positions():
    source = "pub fn alpha() {}\n  struct Beta {\n\tenum Gamma {\n"
    found = find_declarations(source)
    assert found == [("alpha", "fn", 1), ("Beta", "struct", 2), ("Gamma", "enum", 3)]


def test_scan_doc_blocks_positions():
    source = "//! Mod doc.\n\n/// Item doc line one.\n/// Item doc line two.\nfn f() {}\n"
    blocks, errors = scan_doc_blocks(source)
    assert errors == []
    assert [(b.kind, b.start_line, b.end_line) for b in blocks] == [("module", 1, 1), ("item", 3, 4)]


def test_render_markdown_includes_module_and_decls():
    source = "//! Mod.\n\n/// Thing doc.\nstruct Thing {}\n"
    markdown = render_markdown(attach_from_source(source), module_name="demo")
    assert "# `demo`" in markdown
    assert "Mod." in markdown
    assert "## `Thing` (struct)" in markdown
    assert "Thing doc." in markdown


def test_empty_source():
    result = attach_from_source("")
    assert result.module_doc is None
    assert result.attached == [] and result.orphans == [] and result.errors == []
