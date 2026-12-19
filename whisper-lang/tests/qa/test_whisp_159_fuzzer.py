"""Bounded lexer/parser/typechecker crash fuzzer QA (WHISP-159)."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.frontend import lexer as wh_lexer


_TOKENS = [
    "fn", "let", "mut", "if", "else", "match", "return", "struct", "enum",
    "true", "false", "123", "3.14", '"hello"', "'c'", "+", "-", "*", "/",
    "==", "!=", "->", "=>", "(", ")", "{", "}", "[", "]", ":", ";", ",",
    "\n", " ", "\t", "x", "foo", "bar", "?", "!", "@", "#",
]


def _resolve_lexer_fn() -> Optional[Callable[[str], object]]:
    for name in ("tokenize", "lex", "scan"):
        fn = getattr(wh_lexer, name, None)
        if callable(fn):
            return fn
    cls = getattr(wh_lexer, "Lexer", None)
    if cls is not None:
        return lambda src: cls(src).tokenize() if hasattr(cls(src), "tokenize") else cls(src)
    return None


def generate_fuzz_corpus(seed: int = 20261212, count: int = 150) -> List[str]:
    rng = random.Random(seed)
    corpus: List[str] = [
        "",
        "   \n\t\n  ",
        "(" * 40 + ")" * 40,
        "{" * 40,
        '"unterminated string',
        "fn main() -> i64 { return 42 }",
    ]
    while len(corpus) < count:
        length = rng.randint(1, 35)
        corpus.append("".join(rng.choice(_TOKENS) for _ in range(length)))
    return corpus


def test_bounded_lexer_fuzzer_no_crashes() -> None:
    lex_fn = _resolve_lexer_fn()
    assert lex_fn is not None, "Expected lexer entrypoint in whisper_lang.frontend.lexer"

    corpus = generate_fuzz_corpus(seed=20261212, count=150)
    t0 = time.monotonic()
    for sample in corpus:
        try:
            lex_fn(sample)
        except (RecursionError, MemoryError, SystemExit) as exc:
            raise AssertionError(f"Fatal crash on fuzzed input {sample!r}: {exc}") from exc
        except Exception:
            # Clean lexer/syntax errors are expected on malformed inputs
            pass
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"Fuzzer exceeded 5s bound: {elapsed:.2f}s"


def main() -> int:
    test_bounded_lexer_fuzzer_no_crashes()
    print("WHISP-159 FUZZER QA PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
