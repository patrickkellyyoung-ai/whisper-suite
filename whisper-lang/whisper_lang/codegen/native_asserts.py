"""WHISP-262: Native .exe `assert_eq` / `assert_ne` rich failure messages."""

from __future__ import annotations


def emit_assert_eq(lhs: str, rhs: str, wh_file: str = "main.wh", line: int = 1) -> str:
    return (
        f'assert_eq!({lhs}, {rhs}, "Whisper assertion failed at {wh_file}:{line}: '
        f'expected {{:?}} == {{:?}}", {lhs}, {rhs});'
    )


def emit_assert_ne(lhs: str, rhs: str, wh_file: str = "main.wh", line: int = 1) -> str:
    return (
        f'assert_ne!({lhs}, {rhs}, "Whisper assertion failed at {wh_file}:{line}: '
        f'expected {{:?}} != {{:?}}", {lhs}, {rhs});'
    )


def emit_assert_true(cond: str, wh_file: str = "main.wh", line: int = 1) -> str:
    return (
        f'if !({cond}) {{ eprintln!("Whisper assertion failed at {wh_file}:{line}"); '
        f'std::process::exit(1); }}'
    )
