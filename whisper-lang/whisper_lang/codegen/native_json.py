"""WHISP-240: Native `.exe` zero-dependency JSON parser & serializer."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


RUST_JSON_PRELUDE = r'''
mod wh_json {
    use std::collections::BTreeMap;

    #[derive(Debug, Clone, PartialEq)]
    pub enum JsonValue {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<JsonValue>),
        Obj(BTreeMap<String, JsonValue>),
    }

    pub fn dumps(val: &JsonValue) -> String {
        match val {
            JsonValue::Null => "null".to_string(),
            JsonValue::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
            JsonValue::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{}", n)
                }
            }
            JsonValue::Str(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
            JsonValue::Arr(items) => {
                let parts: Vec<String> = items.iter().map(dumps).collect();
                format!("[{}]", parts.join(","))
            }
            JsonValue::Obj(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", k.replace('\\', "\\\\").replace('"', "\\\""), dumps(v)))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }

        fn parse_val(&mut self) -> Result<JsonValue, String> {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err("unexpected EOF".into());
            }
            match self.bytes[self.pos] {
                b'n' => {
                    if self.bytes[self.pos..].starts_with(b"null") {
                        self.pos += 4;
                        Ok(JsonValue::Null)
                    } else {
                        Err("invalid literal".into())
                    }
                }
                b't' => {
                    if self.bytes[self.pos..].starts_with(b"true") {
                        self.pos += 4;
                        Ok(JsonValue::Bool(true))
                    } else {
                        Err("invalid literal".into())
                    }
                }
                b'f' => {
                    if self.bytes[self.pos..].starts_with(b"false") {
                        self.pos += 5;
                        Ok(JsonValue::Bool(false))
                    } else {
                        Err("invalid literal".into())
                    }
                }
                b'"' => self.parse_str().map(JsonValue::Str),
                b'[' => self.parse_arr(),
                b'{' => self.parse_obj(),
                b'-' | b'0'..=b'9' => self.parse_num(),
                c => Err(format!("unexpected byte: {}", c as char)),
            }
        }

        fn parse_str(&mut self) -> Result<String, String> {
            self.pos += 1; // skip opening quote
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                if b == b'"' {
                    return Ok(out);
                }
                if b == b'\\' && self.pos < self.bytes.len() {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        other => out.push(other as char),
                    }
                } else {
                    out.push(b as char);
                }
            }
            Err("unterminated string".into())
        }

        fn parse_num(&mut self) -> Result<JsonValue, String> {
            let start = self.pos;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
            s.parse::<f64>().map(JsonValue::Num).map_err(|e| e.to_string())
        }

        fn parse_arr(&mut self) -> Result<JsonValue, String> {
            self.pos += 1; // '['
            let mut items = Vec::new();
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(JsonValue::Arr(items));
            }
            loop {
                items.push(self.parse_val()?);
                self.skip_ws();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                    self.pos += 1;
                } else if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                    self.pos += 1;
                    return Ok(JsonValue::Arr(items));
                } else {
                    return Err("expected ',' or ']'".into());
                }
            }
        }

        fn parse_obj(&mut self) -> Result<JsonValue, String> {
            self.pos += 1; // '{'
            let mut map = BTreeMap::new();
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(JsonValue::Obj(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_str()?;
                self.skip_ws();
                if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                    return Err("expected ':'".into());
                }
                self.pos += 1;
                let val = self.parse_val()?;
                map.insert(key, val);
                self.skip_ws();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b',' {
                    self.pos += 1;
                } else if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    return Ok(JsonValue::Obj(map));
                } else {
                    return Err("expected ',' or '}'".into());
                }
            }
        }
    }

    pub fn loads(input: &str) -> Result<JsonValue, String> {
        let mut p = Parser { bytes: input.as_bytes(), pos: 0 };
        p.parse_val()
    }
}
'''


def emit_rust_json_helpers() -> str:
    """Return zero-dependency Rust JSON parser/serializer runtime helpers."""
    return RUST_JSON_PRELUDE


def compile_rust_with_json(main_body_rs: str, out_exe: Path) -> Path:
    rustc = shutil.which("rustc")
    if not rustc:
        raise RuntimeError("rustc not found on PATH")
    src_path = out_exe.with_suffix(".rs")
    src_path.write_text(f"{RUST_JSON_PRELUDE}\n{main_body_rs}\n", encoding="utf-8")
    proc = subprocess.run(
        [rustc, str(src_path), "-O", "-o", str(out_exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rustc failed: {proc.stderr}")
    return out_exe
