"""WHISP-372: Native `.exe` `ask` runtime via local HTTP to Whisper ATLAS."""

from __future__ import annotations

import json


RUST_NATIVE_ASK = r"""
use std::io::{Read, Write};
use std::net::TcpStream;

pub fn native_ask(host_port: &str, prompt: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(host_port)?;
    let escaped = prompt.replace('\\', "\\\\").replace('"', "\\\"");
    let body = format!("{{\"prompt\":\"{escaped}\"}}");
    let req = format!(
        "POST /v1/ask HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    Ok(resp)
}
""".lstrip()


def emit_native_ask_helper() -> str:
    return RUST_NATIVE_ASK


def emit_native_ask_call(prompt_expr: str, host_port: str = "127.0.0.1:8787") -> str:
    return f'native_ask("{host_port}", {prompt_expr})'


def build_atlas_ask_payload(prompt: str, model: str = "atlas-default") -> str:
    return json.dumps({"prompt": prompt, "model": model})
