//! WHISP-271: Rust `whisper_core` AST & recursive-descent parser.
//!
//! Implements a native Rust AST and expression/statement parser inside the
//! `whisper_core` crate. The parser handles:
//! - Literals: int, float, bool, string
//! - Identifiers and keywords
//! - Unary/binary expressions with precedence climbing (Pratt)
//! - Parenthesized expressions
//! - Function calls
//! - Let/var declarations
//! - If/else statements
//! - While loops
//! - Return statements
//! - Print statements
//! - Block statements
//!
//! All parsing errors are reported as `ParseError` values (never panics).

use std::fmt;

/// A source location for error reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// A parsing error with a stable code.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    pub code: String,
    pub message: String,
    pub span: Span,
}

impl ParseError {
    fn new(code: &str, message: impl Into<String>, span: Span) -> Self {
        Self { code: code.to_string(), message: message.into(), span }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} at {}:{}", self.code, self.message, self.span.line, self.span.col)
    }
}

impl std::error::Error for ParseError {}

/// Token kinds produced by the lexer (minimal set for the parser).
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Ident(String),
    Keyword(&'static str),
    Symbol(&'static str),
    Eof,
}

/// A single token with its span.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// The AST: expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Var(String),
    Unary(UnOp, Box<Expr>),
    Binary(Box<Expr>, BinOp, Box<Expr>),
    Call(String, Vec<Expr>),
    Grouped(Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// The AST: statements.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let(String, Expr),
    Var(String, Expr),
    Assign(String, Expr),
    ExprStmt(Expr),
    Return(Option<Expr>),
    Print(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    Break,
    Continue,
    Block(Vec<Stmt>),
}

/// A function declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
}

/// A whole program: a list of function declarations.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Program {
    pub functions: Vec<FnDecl>,
}

/// Precedence levels for Pratt parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Prec {
    Lowest = 0,
    Or = 1,
    And = 2,
    Equality = 3,
    Comparison = 4,
    Term = 5,
    Factor = 6,
    Unary = 7,
    Call = 8,
    Primary = 9,
}

/// The recursive-descent parser.
pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    /// Create a new parser from a token slice.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    /// Parse a whole program (sequence of function declarations).
    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut functions = Vec::new();

        while !self.is_at_end() {
            functions.push(self.parse_fn_decl()?);
        }

        Ok(Program { functions })
    }

    /// Parse `fn name(params) { body }`.
    fn parse_fn_decl(&mut self) -> Result<FnDecl, ParseError> {
        self.expect_keyword("fn")?;
        let name = self.expect_ident()?;
        self.expect_symbol("(")?;
        let mut params = Vec::new();
        if !self.check_symbol(")") {
            loop {
                params.push(self.expect_ident()?);
                if self.check_symbol(",") {
                    self.advance();
                    continue;
                }
                break;
            }
        }
        self.expect_symbol(")")?;
        self.expect_symbol("{")?;
        let body = self.parse_block_stmts()?;
        self.expect_symbol("}")?;
        Ok(FnDecl { name, params, body })
    }

    /// Parse a list of statements until `}`.
    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, ParseError> {
        let mut stmts = Vec::new();
        while !self.check_symbol("}") && !self.is_at_end() {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    /// Parse a single statement.
    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        let _span = self.current_span();

        if self.check_keyword("let") {
            self.advance();
            let name = self.expect_ident()?;
            self.expect_symbol("=")?;
            let value = self.parse_expression(Prec::Lowest)?;
            self.expect_symbol(";")?;
            return Ok(Stmt::Let(name, value));
        }

        if self.check_keyword("var") {
            self.advance();
            let name = self.expect_ident()?;
            self.expect_symbol("=")?;
            let value = self.parse_expression(Prec::Lowest)?;
            self.expect_symbol(";")?;
            return Ok(Stmt::Var(name, value));
        }

        if self.check_keyword("return") {
            self.advance();
            if self.check_symbol(";") {
                self.advance();
                return Ok(Stmt::Return(None));
            }
            let value = Some(self.parse_expression(Prec::Lowest)?);
            self.expect_symbol(";")?;
            return Ok(Stmt::Return(value));
        }

        if self.check_keyword("print") {
            self.advance();
            let value = self.parse_expression(Prec::Lowest)?;
            self.expect_symbol(";")?;
            return Ok(Stmt::Print(value));
        }

        if self.check_keyword("if") {
            return self.parse_if_stmt();
        }

        if self.check_keyword("while") {
            return self.parse_while_stmt();
        }

        if self.check_keyword("break") {
            self.advance();
            self.expect_symbol(";")?;
            return Ok(Stmt::Break);
        }

        if self.check_keyword("continue") {
            self.advance();
            self.expect_symbol(";")?;
            return Ok(Stmt::Continue);
        }

        if self.check_symbol("{") {
            self.advance();
            let body = self.parse_block_stmts()?;
            self.expect_symbol("}")?;
            return Ok(Stmt::Block(body));
        }

        // Otherwise it's an expression statement or assignment
        let expr = self.parse_expression(Prec::Lowest)?;

        // Check for assignment: `ident = expr;`
        if let Expr::Var(name) = &expr {
            if self.check_symbol("=") {
                self.advance();
                let value = self.parse_expression(Prec::Lowest)?;
                self.expect_symbol(";")?;
                return Ok(Stmt::Assign(name.clone(), value));
            }
        }

        self.expect_symbol(";")?;
        Ok(Stmt::ExprStmt(expr))
    }

    /// Parse `if cond { then } else { else }`.
    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.expect_keyword("if")?;
        // `if x { }` and `if (x) { }` are both accepted.
        let parenthesised = self.check_symbol("(");
        if parenthesised {
            self.advance();
        }
        let cond = self.parse_expression(Prec::Lowest)?;
        if parenthesised {
            self.expect_symbol(")")?;
        }
        self.expect_symbol("{")?;
        let then_branch = self.parse_block_stmts()?;
        self.expect_symbol("}")?;

        let else_branch = if self.check_keyword("else") {
            self.advance();
            if self.check_keyword("if") {
                // else if chain
                let nested = self.parse_if_stmt()?;
                vec![nested]
            } else {
                self.expect_symbol("{")?;
                let stmts = self.parse_block_stmts()?;
                self.expect_symbol("}")?;
                stmts
            }
        } else {
            Vec::new()
        };

        Ok(Stmt::If(cond, then_branch, else_branch))
    }

    /// Parse `while cond { body }`.
    fn parse_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.expect_keyword("while")?;
        // `while x { }` and `while (x) { }` are both accepted.
        let parenthesised = self.check_symbol("(");
        if parenthesised {
            self.advance();
        }
        let cond = self.parse_expression(Prec::Lowest)?;
        if parenthesised {
            self.expect_symbol(")")?;
        }
        self.expect_symbol("{")?;
        let body = self.parse_block_stmts()?;
        self.expect_symbol("}")?;
        Ok(Stmt::While(cond, body))
    }

    /// Parse an expression using precedence climbing (Pratt).
    fn parse_expression(&mut self, min_prec: Prec) -> Result<Expr, ParseError> {
        let mut left = self.parse_primary()?;

        loop {
            let prec = self.current_precedence();
            // `Prec::Lowest` is the "not an infix operator" sentinel: breaking
            // on it keeps tokens such as `;`, `)` and `}` for the caller
            // instead of consuming them here.
            if prec <= Prec::Lowest || prec < min_prec {
                break;
            }

            let op_token = self.advance_token_kind();
            let op = match op_token {
                TokenKind::Symbol("+") => BinOp::Add,
                TokenKind::Symbol("-") => BinOp::Sub,
                TokenKind::Symbol("*") => BinOp::Mul,
                TokenKind::Symbol("/") => BinOp::Div,
                TokenKind::Symbol("%") => BinOp::Rem,
                TokenKind::Symbol("==") => BinOp::Eq,
                TokenKind::Symbol("!=") => BinOp::Ne,
                TokenKind::Symbol("<") => BinOp::Lt,
                TokenKind::Symbol("<=") => BinOp::Le,
                TokenKind::Symbol(">") => BinOp::Gt,
                TokenKind::Symbol(">=") => BinOp::Ge,
                TokenKind::Keyword("and") => BinOp::And,
                TokenKind::Keyword("or") => BinOp::Or,
                _ => break,
            };

            let next_prec = match op {
                BinOp::And | BinOp::Or => prec,
                _ => prec.next_higher(),
            };

            let right = self.parse_expression(next_prec)?;
            left = Expr::Binary(Box::new(left), op, Box::new(right));
        }

        // Handle call suffix: `expr(args)`
        if self.check_symbol("(") {
            self.advance();
            let mut args = Vec::new();
            if !self.check_symbol(")") {
                loop {
                    args.push(self.parse_expression(Prec::Lowest)?);
                    if self.check_symbol(",") {
                        self.advance();
                        continue;
                    }
                    break;
                }
            }
            self.expect_symbol(")")?;
            if let Expr::Var(name) = &left {
                left = Expr::Call(name.clone(), args);
            } else {
                return Err(ParseError::new(
                    "P001",
                    "cannot call non-identifier expression",
                    self.current_span(),
                ));
            }
        }

        Ok(left)
    }

    /// Parse a primary expression: literal, identifier, grouped, or unary.
    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let span = self.current_span();
        let kind = self.current_token_kind().clone();

        match kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok(Expr::Int(v))
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(Expr::Float(v))
            }
            TokenKind::Bool(v) => {
                self.advance();
                Ok(Expr::Bool(v))
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(Expr::Str(s))
            }
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Expr::Var(name))
            }
            TokenKind::Symbol("(") => {
                self.advance();
                let inner = self.parse_expression(Prec::Lowest)?;
                self.expect_symbol(")")?;
                Ok(Expr::Grouped(Box::new(inner)))
            }
            TokenKind::Symbol("-") => {
                self.advance();
                let operand = self.parse_expression(Prec::Unary)?;
                Ok(Expr::Unary(UnOp::Neg, Box::new(operand)))
            }
            TokenKind::Keyword("not") => {
                self.advance();
                let operand = self.parse_expression(Prec::Unary)?;
                Ok(Expr::Unary(UnOp::Not, Box::new(operand)))
            }
            TokenKind::Keyword("true") | TokenKind::Keyword("false") => {
                // Handled by Bool above, but keywords need explicit handling
                let v = matches!(kind, TokenKind::Keyword("true"));
                self.advance();
                Ok(Expr::Bool(v))
            }
            _ => Err(ParseError::new(
                "P002",
                format!("unexpected token: {kind:?}"),
                span,
            )),
        }
    }

    // ---------- helpers ----------

    fn current_token_kind(&self) -> &TokenKind {
        &self.tokens[self.pos].kind
    }

    fn current_span(&self) -> Span {
        self.tokens[self.pos].span
    }

    fn is_at_end(&self) -> bool {
        matches!(self.tokens[self.pos].kind, TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if !self.is_at_end() {
            self.pos += 1;
        }
        tok
    }

    fn advance_token_kind(&mut self) -> TokenKind {
        let kind = self.current_token_kind().clone();
        self.advance();
        kind
    }

    fn check_symbol(&self, s: &str) -> bool {
        matches!(self.current_token_kind(), TokenKind::Symbol(t) if *t == s)
    }

    fn check_keyword(&self, k: &str) -> bool {
        matches!(self.current_token_kind(), TokenKind::Keyword(t) if *t == k)
    }

    fn expect_symbol(&mut self, s: &str) -> Result<(), ParseError> {
        if self.check_symbol(s) {
            self.advance();
            Ok(())
        } else {
            Err(ParseError::new(
                "P003",
                format!("expected symbol '{s}'"),
                self.current_span(),
            ))
        }
    }

    fn expect_keyword(&mut self, k: &str) -> Result<(), ParseError> {
        if self.check_keyword(k) {
            self.advance();
            Ok(())
        } else {
            Err(ParseError::new(
                "P004",
                format!("expected keyword '{k}'"),
                self.current_span(),
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.current_token_kind() {
            TokenKind::Ident(name) => {
                let n = name.clone();
                self.advance();
                Ok(n)
            }
            _ => Err(ParseError::new(
                "P005",
                "expected identifier".to_string(),
                self.current_span(),
            )),
        }
    }

    fn current_precedence(&self) -> Prec {
        match self.current_token_kind() {
            TokenKind::Keyword("or") => Prec::Or,
            TokenKind::Keyword("and") => Prec::And,
            TokenKind::Symbol("==") | TokenKind::Symbol("!=") => Prec::Equality,
            TokenKind::Symbol("<")
            | TokenKind::Symbol("<=")
            | TokenKind::Symbol(">")
            | TokenKind::Symbol(">=") => Prec::Comparison,
            TokenKind::Symbol("+") | TokenKind::Symbol("-") => Prec::Term,
            TokenKind::Symbol("*") | TokenKind::Symbol("/") | TokenKind::Symbol("%") => Prec::Factor,
            _ => Prec::Lowest,
        }
    }
}

impl Prec {
    fn next_higher(self) -> Prec {
        match self {
            Prec::Lowest => Prec::Or,
            Prec::Or => Prec::And,
            Prec::And => Prec::Equality,
            Prec::Equality => Prec::Comparison,
            Prec::Comparison => Prec::Term,
            Prec::Term => Prec::Factor,
            Prec::Factor => Prec::Unary,
            Prec::Unary => Prec::Call,
            Prec::Call => Prec::Primary,
            Prec::Primary => Prec::Primary,
        }
    }
}

/// A minimal lexer for testing the parser standalone.
/// Produces tokens from a simple Whisper-like source string.
/// Map a lexed symbol to its `'static` spelling.
///
/// `TokenKind::Symbol` stays allocation-free, so every symbol the lexer can
/// recognise is listed here; anything else is rejected by `lex`.
fn intern_symbol(candidate: &str) -> Option<&'static str> {
    Some(match candidate {
        "+" => "+",
        "-" => "-",
        "*" => "*",
        "/" => "/",
        "%" => "%",
        "=" => "=",
        "!" => "!",
        "<" => "<",
        ">" => ">",
        "(" => "(",
        ")" => ")",
        "{" => "{",
        "}" => "}",
        ";" => ";",
        "," => ",",
        ":" => ":",
        "." => ".",
        "[" => "[",
        "]" => "]",
        "&" => "&",
        "|" => "|",
        "->" => "->",
        "==" => "==",
        "!=" => "!=",
        "<=" => "<=",
        ">=" => ">=",
        _ => return None,
    })
}

pub fn lex(source: &str) -> Result<Vec<Token>, ParseError> {
    let mut tokens = Vec::new();
    let mut line = 1usize;
    let mut col = 1usize;
    let chars: Vec<char> = source.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        let span = Span { line, col };

        match ch {
            ' ' | '\t' => {
                col += 1;
                i += 1;
                continue;
            }
            '\n' => {
                line += 1;
                col = 1;
                i += 1;
                continue;
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => {
                // Line comment
                while i < chars.len() && chars[i] != '\n' {
                    col += 1;
                    i += 1;
                }
                continue;
            }
            '"' => {
                // String literal
                i += 1;
                col += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        match chars[i + 1] {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            _ => s.push(chars[i + 1]),
                        }
                        i += 2;
                        col += 2;
                    } else {
                        s.push(chars[i]);
                        i += 1;
                        col += 1;
                    }
                }
                if i >= chars.len() {
                    return Err(ParseError::new("L001", "unterminated string", span));
                }
                i += 1; // skip closing "
                col += 1;
                tokens.push(Token { kind: TokenKind::Str(s), span });
                continue;
            }
            '0'..='9' => {
                // Number literal
                let start = i;
                let mut is_float = false;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    if chars[i] == '.' {
                        is_float = true;
                    }
                    col += 1;
                    i += 1;
                }
                let num_str: String = chars[start..i].iter().collect();
                if is_float {
                    if let Ok(v) = num_str.parse::<f64>() {
                        tokens.push(Token { kind: TokenKind::Float(v), span });
                    } else {
                        return Err(ParseError::new("L002", "invalid float literal", span));
                    }
                } else {
                    if let Ok(v) = num_str.parse::<i64>() {
                        tokens.push(Token { kind: TokenKind::Int(v), span });
                    } else {
                        return Err(ParseError::new("L003", "invalid int literal", span));
                    }
                }
                continue;
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                // Identifier or keyword
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    col += 1;
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                let kind = match word.as_str() {
                    "fn" => TokenKind::Keyword("fn"),
                    "let" => TokenKind::Keyword("let"),
                    "var" => TokenKind::Keyword("var"),
                    "return" => TokenKind::Keyword("return"),
                    "print" => TokenKind::Keyword("print"),
                    "if" => TokenKind::Keyword("if"),
                    "else" => TokenKind::Keyword("else"),
                    "while" => TokenKind::Keyword("while"),
                    "break" => TokenKind::Keyword("break"),
                    "continue" => TokenKind::Keyword("continue"),
                    "true" => TokenKind::Keyword("true"),
                    "false" => TokenKind::Keyword("false"),
                    "not" => TokenKind::Keyword("not"),
                    "and" => TokenKind::Keyword("and"),
                    "or" => TokenKind::Keyword("or"),
                    _ => TokenKind::Ident(word),
                };
                tokens.push(Token { kind, span });
                continue;
            }
            '+' | '-' | '*' | '/' | '%' | '=' | '!' | '<' | '>' | '(' | ')' | '{' | '}' | ';' | ',' => {
                // Multi-char symbols
                let mut s = String::new();
                s.push(ch);
                col += 1;
                i += 1;

                // Check for two-char symbols
                if i < chars.len() {
                    let next = chars[i];
                    let combined = format!("{}{}", ch, next);
                    if matches!(combined.as_str(), "==" | "!=" | "<=" | ">=") {
                        s.push(next);
                        col += 1;
                        i += 1;
                    }
                }

                let symbol = intern_symbol(&s).ok_or_else(|| {
                    ParseError::new("L005", format!("unsupported symbol `{s}`"), span)
                })?;
                tokens.push(Token { kind: TokenKind::Symbol(symbol), span });
                continue;
            }
            _ => {
                return Err(ParseError::new(
                    "P002",
                    format!("unexpected character '{ch}'"),
                    span,
                ));
            }
        }
    }

    tokens.push(Token { kind: TokenKind::Eof, span: Span { line, col } });
    Ok(tokens)
}

/// Convenience: parse a source string into a Program.
pub fn parse_source(source: &str) -> Result<Program, ParseError> {
    let tokens = lex(source)?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> Program {
        parse_source(src).unwrap()
    }

    #[test]
    fn parses_simple_function_with_return() {
        let prog = parse("fn main() { return 42; }");
        assert_eq!(prog.functions.len(), 1);
        let f = &prog.functions[0];
        assert_eq!(f.name, "main");
        assert_eq!(f.params.len(), 0);
        assert_eq!(f.body.len(), 1);
        assert!(matches!(f.body[0], Stmt::Return(Some(Expr::Int(42)))));
    }

    #[test]
    fn parses_arithmetic_with_precedence() {
        // 2 + 3 * 4 should parse as 2 + (3 * 4)
        let prog = parse("fn main() { return 2 + 3 * 4; }");
        let f = &prog.functions[0];
        match &f.body[0] {
            Stmt::Return(Some(Expr::Binary(left, BinOp::Add, right))) => {
                assert!(matches!(**left, Expr::Int(2)));
                assert!(matches!(**right, Expr::Binary(_, BinOp::Mul, _)));
            }
            _ => panic!("expected binary add expression"),
        }
    }

    #[test]
    fn parses_let_and_var_declarations() {
        let prog = parse("fn main() { let x = 1; var y = 2; }");
        let f = &prog.functions[0];
        assert_eq!(f.body.len(), 2);
        assert!(matches!(f.body[0], Stmt::Let(ref name, _) if name == "x"));
        assert!(matches!(f.body[1], Stmt::Var(ref name, _) if name == "y"));
    }

    #[test]
    fn parses_if_else() {
        let prog = parse("fn main() { if x > 0 { return 1; } else { return 2; } }");
        let f = &prog.functions[0];
        assert!(matches!(f.body[0], Stmt::If(_, _, _)));
    }

    #[test]
    fn parses_while_loop() {
        let prog = parse("fn main() { while x < 10 { x = x + 1; } }");
        let f = &prog.functions[0];
        assert!(matches!(f.body[0], Stmt::While(_, _)));
    }

    #[test]
    fn parses_function_call() {
        let prog = parse("fn main() { return foo(1, 2); }");
        let f = &prog.functions[0];
        match &f.body[0] {
            Stmt::Return(Some(Expr::Call(name, args))) => {
                assert_eq!(name, "foo");
                assert_eq!(args.len(), 2);
            }
            _ => panic!("expected call expression"),
        }
    }

    #[test]
    fn parses_function_with_params() {
        let prog = parse("fn add(a, b) { return a + b; }");
        let f = &prog.functions[0];
        assert_eq!(f.name, "add");
        assert_eq!(f.params, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn parses_block_statements() {
        let prog = parse("fn main() { { let x = 1; } }");
        let f = &prog.functions[0];
        assert!(matches!(f.body[0], Stmt::Block(_)));
    }

    #[test]
    fn parses_unary_negation() {
        let prog = parse("fn main() { return -5; }");
        let f = &prog.functions[0];
        match &f.body[0] {
            Stmt::Return(Some(Expr::Unary(UnOp::Neg, inner))) => {
                assert!(matches!(**inner, Expr::Int(5)));
            }
            _ => panic!("expected unary neg expression"),
        }
    }

    #[test]
    fn parses_comparison_and_logical() {
        let prog = parse("fn main() { return a == b and c or d; }");
        let f = &prog.functions[0];
        match &f.body[0] {
            Stmt::Return(Some(Expr::Binary(_, BinOp::Or, _))) => {}
            _ => panic!("expected top-level 'or' expression"),
        }
    }

    #[test]
    fn rejects_unexpected_token() {
        let err = parse_source("fn main() { @invalid; }").unwrap_err();
        assert_eq!(err.code, "P002");
    }

    #[test]
    fn rejects_missing_semicolon() {
        let err = parse_source("fn main() { let x = 1 }").unwrap_err();
        assert_eq!(err.code, "P003");
    }

    #[test]
    fn parses_multiple_functions() {
        let prog = parse("fn a() { return 1; } fn b() { return 2; }");
        assert_eq!(prog.functions.len(), 2);
        assert_eq!(prog.functions[0].name, "a");
        assert_eq!(prog.functions[1].name, "b");
    }

    #[test]
    fn parses_print_statement() {
        let prog = parse("fn main() { print \"hello\"; }");
        let f = &prog.functions[0];
        assert!(matches!(f.body[0], Stmt::Print(Expr::Str(_))));
    }

    #[test]
    fn parses_break_and_continue() {
        let prog = parse("fn main() { while true { break; continue; } }");
        let f = &prog.functions[0];
        match &f.body[0] {
            Stmt::While(_, body) => {
                assert_eq!(body.len(), 2);
                assert!(matches!(body[0], Stmt::Break));
                assert!(matches!(body[1], Stmt::Continue));
            }
            _ => panic!("expected while statement"),
        }
    }
}
