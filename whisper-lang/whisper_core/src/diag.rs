//! WHISP-285: Rust `whisper_core` source-span & pretty error renderer.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSpan {
    pub line: usize,
    pub col: usize,
    pub len: usize,
}

pub fn render_diagnostic(
    file: &str,
    code: &str,
    message: &str,
    source: &str,
    span: SourceSpan,
) -> String {
    let line_text = source.lines().nth(span.line.saturating_sub(1)).unwrap_or("");
    let pad = " ".repeat(span.col.saturating_sub(1));
    let carets = "^".repeat(span.len.max(1));
    format!(
        "error[{code}]: {message}\n  --> {file}:{line}:{col}\n   |\n{line:>2} | {line_text}\n   | {pad}{carets}\n",
        line = span.line,
        col = span.col
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_source_span_with_carets() {
        let src = "fn main() {\n    return missing_var\n}\n";
        let rendered = render_diagnostic(
            "main.wh",
            "E0004",
            "Undefined name 'missing_var'",
            src,
            SourceSpan { line: 2, col: 12, len: 11 },
        );
        assert!(rendered.contains("error[E0004]: Undefined name 'missing_var'"));
        assert!(rendered.contains("--> main.wh:2:12"));
        assert!(rendered.contains("^^^^^^^^^^^"));
    }
}
