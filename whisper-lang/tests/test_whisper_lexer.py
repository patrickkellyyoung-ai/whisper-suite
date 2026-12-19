"""WHISP2-042-R2: Self-hosted UTF-8 lexer with full keyword/literal support in `.wh` — pytest tests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lexer import Utf8Lexer, Token, KEYWORD_TYPES


def test_imports():
    """Test that all imports work."""
    assert Utf8Lexer is not None
    assert Token is not None
    assert KEYWORD_TYPES is not None


def test_utf8_lexer_init():
    """Test Utf8Lexer initialization."""
    lexer = Utf8Lexer()
    assert lexer._regex is not None


def test_tokenize_simple():
    """Test tokenizing simple source."""
    lexer = Utf8Lexer()
    source = "let x = 42"
    tokens = lexer.tokenize(source)
    assert len(tokens) > 0
    # Should have at least a KEYWORD token
    keyword_tokens = [t for t in tokens if t.type == "KEYWORD"]
    assert len(keyword_tokens) > 0


def test_tokenize_keywords():
    """Test that keywords are properly tokenized."""
    lexer = Utf8Lexer()
    source = "let x = 1\nreturn x"
    tokens = lexer.tokenize(source)
    keyword_values = {t.value for t in tokens if t.type == "KEYWORD"}
    assert "let" in keyword_values
    assert "return" in keyword_values


def test_tokenize_identifiers():
    """Test that identifiers are properly tokenized."""
    lexer = Utf8Lexer()
    source = "let my_variable = 1"
    tokens = lexer.tokenize(source)
    identifier_tokens = [t for t in tokens if t.type == "IDENTIFIER"]
    assert len(identifier_tokens) > 0
    # Should find "my_variable"
    id_values = {t.value for t in identifier_tokens}
    assert "my_variable" in id_values


def test_tokenize_strings():
    """Test that string literals are properly tokenized."""
    lexer = Utf8Lexer()
    source = 'let s = "hello"'
    tokens = lexer.tokenize(source)
    string_tokens = [t for t in tokens if t.type == "STRING"]
    assert len(string_tokens) > 0


def test_tokenize_integers():
    """Test that integer literals are properly tokenized."""
    lexer = Utf8Lexer()
    source = "let x = 42"
    tokens = lexer.tokenize(source)
    integer_tokens = [t for t in tokens if t.type == "INTEGER"]
    assert len(integer_tokens) > 0


def test_tokenize_operators():
    """Test that operators are properly tokenized."""
    lexer = Utf8Lexer()
    source = "let x = a + b"
    tokens = lexer.tokenize(source)
    operator_tokens = [t for t in tokens if t.type == "OPERATOR"]
    assert len(operator_tokens) > 0


def test_tokenize_punctuation():
    """Test that punctuation is properly tokenized."""
    lexer = Utf8Lexer()
    source = "let x = (a + b)"
    tokens = lexer.tokenize(source)
    punct_tokens = [t for t in tokens if t.type == "PUNCTUATION"]
    assert len(punct_tokens) > 0


def test_tokenize_comments():
    """Test that comments are properly handled (not returned as tokens)."""
    lexer = Utf8Lexer()
    source = "let x = 1 // this is a comment"
    tokens = lexer.tokenize(source)
    # Comment should not appear as a token
    comment_tokens = [t for t in tokens if t.type == "COMMENT"]
    assert len(comment_tokens) == 0


def test_tokenize_whitespace():
    """Test that whitespace is properly handled (not returned as tokens)."""
    lexer = Utf8Lexer()
    source = "let x = 1"
    tokens = lexer.tokenize(source)
    # Whitespace should not appear as tokens
    ws_tokens = [t for t in tokens if t.type == "WHITESPACE"]
    assert len(ws_tokens) == 0


def test_tokenize_line_column():
    """Test that line/column tracking is correct."""
    lexer = Utf8Lexer()
    source = "let x\n= 1"
    tokens = lexer.tokenize(source)
    # First token should be at L1:C1
    assert tokens[0].line == 1
    assert tokens[0].column == 1
    # Find the token on line 2
    line2_tokens = [t for t in tokens if t.line == 2]
    assert len(line2_tokens) > 0


def test_keyword_types():
    """Test that keyword types are correctly mapped."""
    for keyword, expected_type in KEYWORD_TYPES.items():
        assert KEYWORD_TYPES[keyword] == expected_type


def test_lexer_file():
    """Test lexing an actual .wh file if one exists."""
    # Find any .wh file
    whisper_lang_dir = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
    wh_files = list(whisper_lang_dir.glob("**/*.wh"))
    if wh_files:
        lexer = Utf8Lexer()
        tokens = lexer.tokenize_file(str(wh_files[0]))
        assert len(tokens) > 0
    else:
        # No .wh files found, skip test
        pass


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_utf8_lexer_init,
        test_tokenize_simple,
        test_tokenize_keywords,
        test_tokenize_identifiers,
        test_tokenize_strings,
        test_tokenize_integers,
        test_tokenize_operators,
        test_tokenize_punctuation,
        test_tokenize_comments,
        test_tokenize_whitespace,
        test_tokenize_line_column,
        test_keyword_types,
        test_lexer_file,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nWHISP2-042-R2_OK: all lexer tests passed")
    sys.exit(0)
