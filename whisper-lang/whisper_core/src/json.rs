//! Zero dependency RFC 8259 JSON parser and serializer.
//!
//! The parser accepts one complete JSON value (with surrounding JSON whitespace),
//! rejects trailing data, validates number grammar, and combines UTF-16 surrogate
//! pairs in `\\u` escapes into Unicode scalar values.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for JsonError {}

impl JsonValue {
    /// Serialize using deterministic object-key order and RFC 8259 escaping.
    pub fn stringify(&self) -> Result<String, JsonError> {
        let mut out = String::new();
        write_value(self, &mut out)?;
        Ok(out)
    }

    pub fn parse(input: &str) -> Result<Self, JsonError> {
        parse(input)
    }
}

pub fn parse(input: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser { input, pos: 0 };
    parser.ws();
    let value = parser.value()?;
    parser.ws();
    if parser.pos != input.len() {
        return Err(parser.error("trailing characters after JSON value"));
    }
    Ok(value)
}

pub fn stringify(value: &JsonValue) -> Result<String, JsonError> {
    value.stringify()
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, message: impl Into<String>) -> JsonError {
        JsonError { offset: self.pos, message: message.into() }
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) { self.bump(); }
    }

    fn value(&mut self) -> Result<JsonValue, JsonError> {
        match self.peek() {
            Some('n') => { self.keyword("null")?; Ok(JsonValue::Null) }
            Some('t') => { self.keyword("true")?; Ok(JsonValue::Bool(true)) }
            Some('f') => { self.keyword("false")?; Ok(JsonValue::Bool(false)) }
            Some('"') => self.string().map(JsonValue::String),
            Some('[') => self.array(),
            Some('{') => self.object(),
            Some('-' | '0'..='9') => self.number().map(JsonValue::Number),
            Some(_) => Err(self.error("expected a JSON value")),
            None => Err(self.error("unexpected end of input")),
        }
    }

    fn keyword(&mut self, word: &str) -> Result<(), JsonError> {
        if self.input[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(())
        } else { Err(self.error(format!("expected {word}"))) }
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.bump(); // opening quote
        let mut out = String::new();
        loop {
            match self.bump() {
                Some('"') => return Ok(out),
                Some('\\') => match self.bump() {
                    Some('"') => out.push('"'), Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'), Some('b') => out.push('\u{0008}'),
                    Some('f') => out.push('\u{000c}'), Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'), Some('t') => out.push('\t'),
                    Some('u') => {
                        let first = self.hex4()?;
                        let scalar = if (0xD800..=0xDBFF).contains(&first) {
                            if self.bump() != Some('\\') || self.bump() != Some('u') {
                                return Err(self.error("high surrogate must be followed by a low surrogate"));
                            }
                            let second = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err(self.error("invalid low surrogate"));
                            }
                            0x10000 + (((first - 0xD800) as u32) << 10) + (second - 0xDC00) as u32
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err(self.error("unpaired low surrogate"));
                        } else { first as u32 };
                        out.push(char::from_u32(scalar).ok_or_else(|| self.error("invalid Unicode scalar"))?);
                    }
                    Some(_) => return Err(self.error("invalid string escape")),
                    None => return Err(self.error("unterminated string escape")),
                },
                Some(c) if (c as u32) < 0x20 => return Err(self.error("unescaped control character in string")),
                Some(c) => out.push(c),
                None => return Err(self.error("unterminated string")),
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, JsonError> {
        let start = self.pos;
        for _ in 0..4 {
            if !matches!(self.bump(), Some(c) if c.is_ascii_hexdigit()) {
                return Err(self.error("expected four hexadecimal digits after \\u"));
            }
        }
        u16::from_str_radix(&self.input[start..self.pos], 16)
            .map_err(|_| self.error("invalid Unicode escape"))
    }

    fn array(&mut self) -> Result<JsonValue, JsonError> {
        self.bump(); self.ws();
        let mut values = Vec::new();
        if self.peek() == Some(']') { self.bump(); return Ok(JsonValue::Array(values)); }
        loop {
            values.push(self.value()?); self.ws();
            match self.bump() {
                Some(',') => { self.ws(); }
                Some(']') => return Ok(JsonValue::Array(values)),
                _ => return Err(self.error("expected ',' or ']' in array")),
            }
        }
    }

    fn object(&mut self) -> Result<JsonValue, JsonError> {
        self.bump(); self.ws();
        let mut values = BTreeMap::new();
        if self.peek() == Some('}') { self.bump(); return Ok(JsonValue::Object(values)); }
        loop {
            if self.peek() != Some('"') { return Err(self.error("object key must be a string")); }
            let key = self.string()?; self.ws();
            if self.bump() != Some(':') { return Err(self.error("expected ':' after object key")); }
            self.ws();
            let value = self.value()?;
            values.insert(key, value);
            self.ws();
            match self.bump() {
                Some(',') => { self.ws(); }
                Some('}') => return Ok(JsonValue::Object(values)),
                _ => return Err(self.error("expected ',' or '}' in object")),
            }
        }
    }

    fn number(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        if self.peek() == Some('-') { self.bump(); }
        match self.peek() {
            Some('0') => { self.bump(); if matches!(self.peek(), Some('0'..='9')) { return Err(self.error("leading zero in number")); } }
            Some('1'..='9') => { self.bump(); while matches!(self.peek(), Some('0'..='9')) { self.bump(); } }
            _ => return Err(self.error("expected digit in number")),
        }
        if self.peek() == Some('.') {
            self.bump();
            if !matches!(self.peek(), Some('0'..='9')) { return Err(self.error("fraction requires at least one digit")); }
            while matches!(self.peek(), Some('0'..='9')) { self.bump(); }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) { self.bump(); }
            if !matches!(self.peek(), Some('0'..='9')) { return Err(self.error("exponent requires at least one digit")); }
            while matches!(self.peek(), Some('0'..='9')) { self.bump(); }
        }
        self.input[start..self.pos].parse::<f64>().map_err(|_| self.error("number is outside supported range"))
    }
}

fn write_value(value: &JsonValue, out: &mut String) -> Result<(), JsonError> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if !n.is_finite() { return Err(JsonError { offset: 0, message: "JSON number must be finite".into() }); }
            out.push_str(&n.to_string());
        }
        JsonValue::String(s) => write_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() { if i > 0 { out.push(','); } write_value(item, out)?; }
            out.push(']');
        }
        JsonValue::Object(items) => {
            out.push('{');
            for (i, (key, value)) in items.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_string(key, out); out.push(':'); write_value(value, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_string(value: &str, out: &mut String) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"), '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_values_round_trip_with_unicode_escapes_and_numbers() {
        let input = r#" {"z":[null,true,false,-12,0.25,6.02e23],"a":{"escaped":"quote: \" slash: \\ line:\n face:\uD83D\uDE03"}} "#;
        let value = parse(input).unwrap();
        let encoded = stringify(&value).unwrap();
        assert_eq!(parse(&encoded).unwrap(), value);
        assert!(encoded.starts_with("{\"a\":"), "object keys serialize deterministically");
    }

    #[test]
    fn rejects_bad_delimiters_numbers_unicode_and_trailing_input() {
        for bad in ["[1,]", "{\"a\" 1}", "01", "1.", "1e", "\"\\uDEAD\"", "\"\\uD800x\"", "true false"] {
            assert!(parse(bad).is_err(), "accepted malformed JSON: {bad}");
        }
    }

    #[test]
    fn serializer_rejects_non_finite_numbers_and_escapes_controls() {
        assert!(stringify(&JsonValue::Number(f64::NAN)).is_err());
        let value = JsonValue::String("a\u{0001}b".into());
        assert_eq!(stringify(&value).unwrap(), "\"a\\u0001b\"");
    }
}
