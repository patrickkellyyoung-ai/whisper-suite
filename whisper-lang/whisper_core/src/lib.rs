//! Whisper Programming Language (.wh) — Day 0 shared compiler contracts.
//!
//! "Make simple things effortless, complex things possible, and dangerous things explicit."

pub const WHISPER_VERSION: &str = "0.1.0";

/// Byte-accurate source span attached to every token, AST node, and diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub file_id: u32,
    pub start: usize,
    pub end: usize,
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: String,
    pub severity: Severity,
    pub message: String,
    pub span: Span,
    pub hint: Option<String>,
}

impl Diagnostic {
    pub fn error(code: impl Into<String>, message: impl Into<String>, span: Span) -> Self {
        Self {
            code: code.into(),
            severity: Severity::Error,
            message: message.into(),
            span,
            hint: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day0_contracts_work() {
        let sp = Span { file_id: 1, start: 0, end: 5, line: 1, col: 1 };
        let d = Diagnostic::error("W0001", "unexpected token", sp);
        assert_eq!(WHISPER_VERSION, "0.1.0");
        assert_eq!(d.severity, Severity::Error);
        assert_eq!(d.span.line, 1);
    }
}
pub mod arena;
pub mod bytecode_io;
pub mod collections;
pub mod compiler;
pub mod exec_vm;
pub mod glob;
pub mod json;
pub mod lexer;
pub mod parser;
pub mod sandbox;
pub mod tensor_ops;
pub mod typecheck;
pub mod value;
pub mod vm;
pub mod upvalues;
