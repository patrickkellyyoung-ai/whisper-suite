//! High-speed Rust UTF-8 indentation lexer in `whisper_core` matching Python frontend tokens.

use crate::{Diagnostic, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Indent,
    Dedent,
    Newline,
    Ident,
    Keyword,
    Number,
    StringLit,
    Op,
    Punct,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub lexeme: String,
    pub span: Span,
}

fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "fn" | "let"
            | "mut"
            | "if"
            | "elif"
            | "else"
            | "while"
            | "for"
            | "in"
            | "return"
            | "struct"
            | "enum"
            | "import"
            | "from"
            | "as"
            | "match"
            | "true"
            | "false"
            | "none"
            | "and"
            | "or"
            | "not"
            | "break"
            | "continue"
    )
}

fn is_two_char_op(s: &str) -> bool {
    matches!(
        s,
        "==" | "!=" | "<=" | ">=" | "->" | "=>" | "+=" | "-=" | "*=" | "/=" | "**"
    )
}

/// Tokenize Whisper UTF-8 source code with Python-style INDENT/DEDENT/NEWLINE handling.
pub fn tokenize(source: &str) -> Result<Vec<Token>, Diagnostic> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut bracket_depth: usize = 0;

    let mut pos: usize = 0;
    let mut line: u32 = 1;
    let mut line_start: usize = 0;
    let mut at_line_start = true;

    while pos < n {
        let ch = bytes[pos] as char;

        if at_line_start {
            if ch == '\r' {
                pos += 1;
                continue;
            }
            if ch == '\n' {
                pos += 1;
                line += 1;
                line_start = pos;
                continue;
            }

            let mut indent = 0usize;
            while pos < n && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
                if bytes[pos] == b'\t' {
                    return Err(Diagnostic::error(
                        "E001",
                        "Tabs are not allowed for indentation",
                        Span {
                            file_id: 0,
                            start: pos,
                            end: pos + 1,
                            line,
                            col: (pos - line_start + 1) as u32,
                        },
                    ));
                }
                indent += 1;
                pos += 1;
            }

            if pos >= n || bytes[pos] == b'\r' || bytes[pos] == b'\n' || bytes[pos] == b'#' {
                while pos < n && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }

            if bracket_depth == 0 {
                let top = *indent_stack.last().unwrap();
                if indent > top {
                    indent_stack.push(indent);
                    tokens.push(Token {
                        kind: TokenKind::Indent,
                        lexeme: String::new(),
                        span: Span {
                            file_id: 0,
                            start: pos - indent,
                            end: pos,
                            line,
                            col: 1,
                        },
                    });
                } else if indent < top {
                    while indent < *indent_stack.last().unwrap() {
                        indent_stack.pop();
                        tokens.push(Token {
                            kind: TokenKind::Dedent,
                            lexeme: String::new(),
                            span: Span {
                                file_id: 0,
                                start: pos - indent,
                                end: pos,
                                line,
                                col: 1,
                            },
                        });
                    }
                    if indent != *indent_stack.last().unwrap() {
                        return Err(Diagnostic::error(
                            "E002",
                            "Inconsistent dedent level",
                            Span {
                                file_id: 0,
                                start: pos - indent,
                                end: pos,
                                line,
                                col: (indent + 1) as u32,
                            },
                        ));
                    }
                }
            }
            at_line_start = false;
            continue;
        }

        if ch == ' ' || ch == '\t' || ch == '\r' {
            pos += 1;
            continue;
        }

        if ch == '#' {
            while pos < n && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        if ch == '\n' {
            if bracket_depth == 0
                && !matches!(
                    tokens.last().map(|t| t.kind),
                    Some(TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent) | None
                )
            {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    lexeme: "\n".to_string(),
                    span: Span {
                        file_id: 0,
                        start: pos,
                        end: pos + 1,
                        line,
                        col: (pos - line_start + 1) as u32,
                    },
                });
            }
            pos += 1;
            line += 1;
            line_start = pos;
            at_line_start = true;
            continue;
        }

        let col = (pos - line_start + 1) as u32;

        if ch == '"' || ch == '\'' {
            let quote = bytes[pos];
            let start = pos;
            pos += 1;
            while pos < n && bytes[pos] != quote {
                if bytes[pos] == b'\\' && pos + 1 < n {
                    pos += 2;
                    continue;
                }
                if bytes[pos] == b'\n' {
                    return Err(Diagnostic::error(
                        "E003",
                        "Unterminated string literal",
                        Span {
                            file_id: 0,
                            start,
                            end: pos,
                            line,
                            col,
                        },
                    ));
                }
                pos += 1;
            }
            if pos >= n {
                return Err(Diagnostic::error(
                    "E003",
                    "Unterminated string literal",
                    Span {
                        file_id: 0,
                        start,
                        end: pos,
                        line,
                        col,
                    },
                ));
            }
            pos += 1;
            tokens.push(Token {
                kind: TokenKind::StringLit,
                lexeme: source[start..pos].to_string(),
                span: Span {
                    file_id: 0,
                    start,
                    end: pos,
                    line,
                    col,
                },
            });
            continue;
        }

        if ch.is_ascii_digit() {
            let start = pos;
            while pos < n && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                pos += 1;
            }
            if pos < n && bytes[pos] == b'.' && pos + 1 < n && bytes[pos + 1].is_ascii_digit() {
                pos += 1;
                while pos < n && (bytes[pos].is_ascii_digit() || bytes[pos] == b'_') {
                    pos += 1;
                }
            }
            tokens.push(Token {
                kind: TokenKind::Number,
                lexeme: source[start..pos].to_string(),
                span: Span {
                    file_id: 0,
                    start,
                    end: pos,
                    line,
                    col,
                },
            });
            continue;
        }

        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = pos;
            while pos < n && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let lex = &source[start..pos];
            let kind = if is_keyword(lex) {
                TokenKind::Keyword
            } else {
                TokenKind::Ident
            };
            tokens.push(Token {
                kind,
                lexeme: lex.to_string(),
                span: Span {
                    file_id: 0,
                    start,
                    end: pos,
                    line,
                    col,
                },
            });
            continue;
        }

        if matches!(ch, '(' | '[' | '{') {
            bracket_depth += 1;
            tokens.push(Token {
                kind: TokenKind::Punct,
                lexeme: ch.to_string(),
                span: Span {
                    file_id: 0,
                    start: pos,
                    end: pos + 1,
                    line,
                    col,
                },
            });
            pos += 1;
            continue;
        }

        if matches!(ch, ')' | ']' | '}') {
            bracket_depth = bracket_depth.saturating_sub(1);
            tokens.push(Token {
                kind: TokenKind::Punct,
                lexeme: ch.to_string(),
                span: Span {
                    file_id: 0,
                    start: pos,
                    end: pos + 1,
                    line,
                    col,
                },
            });
            pos += 1;
            continue;
        }

        if pos + 1 < n && is_two_char_op(&source[pos..pos + 2]) {
            let op = &source[pos..pos + 2];
            tokens.push(Token {
                kind: TokenKind::Op,
                lexeme: op.to_string(),
                span: Span {
                    file_id: 0,
                    start: pos,
                    end: pos + 2,
                    line,
                    col,
                },
            });
            pos += 2;
            continue;
        }

        tokens.push(Token {
            kind: TokenKind::Op,
            lexeme: ch.to_string(),
            span: Span {
                file_id: 0,
                start: pos,
                end: pos + 1,
                line,
                col,
            },
        });
        pos += 1;
    }

    if !matches!(
        tokens.last().map(|t| t.kind),
        Some(TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent) | None
    ) {
        tokens.push(Token {
            kind: TokenKind::Newline,
            lexeme: "\n".to_string(),
            span: Span {
                file_id: 0,
                start: pos,
                end: pos,
                line,
                col: (pos - line_start + 1) as u32,
            },
        });
    }

    while indent_stack.len() > 1 {
        indent_stack.pop();
        tokens.push(Token {
            kind: TokenKind::Dedent,
            lexeme: String::new(),
            span: Span {
                file_id: 0,
                start: pos,
                end: pos,
                line,
                col: 1,
            },
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        lexeme: String::new(),
        span: Span {
            file_id: 0,
            start: pos,
            end: pos,
            line,
            col: (pos - line_start + 1) as u32,
        },
    });
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rust_lexer_indent_dedent() {
        let src = "fn add(a, b):\n    if a > 0:\n        return a + b\n    return b\n";
        let toks = tokenize(src).expect("valid Whisper source should tokenize");
        let indents = toks.iter().filter(|t| t.kind == TokenKind::Indent).count();
        let dedents = toks.iter().filter(|t| t.kind == TokenKind::Dedent).count();
        assert_eq!(indents, 2);
        assert_eq!(dedents, 2);
        assert_eq!(toks.last().unwrap().kind, TokenKind::Eof);
    }

    #[test]
    fn test_rust_lexer_inconsistent_dedent() {
        let bad = "fn f():\n    let x = 1\n  let y = 2\n";
        let err = tokenize(bad).expect_err("inconsistent dedent must fail");
        assert_eq!(err.code, "E002");
        assert_eq!(err.span.line, 3);
    }
}
