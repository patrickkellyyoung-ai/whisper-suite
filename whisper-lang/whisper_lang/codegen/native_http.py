"""WHISP-250: Native .exe local TCP & HTTP/1.1 client (zero external crates)."""

from __future__ import annotations


RUST_HTTP_HELPER = r"""
use std::io::{Read, Write};
use std::net::TcpStream;

pub fn http_request(host_port: &str, method: &str, path: &str, body: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(host_port)?;
    let req = if body.is_empty() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n"
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
    };
    stream.write_all(req.as_bytes())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    Ok(resp)
}
""".lstrip()


def emit_http_helper() -> str:
    return RUST_HTTP_HELPER


def emit_http_get(host_port: str, path: str) -> str:
    return f'http_request("{host_port}", "GET", "{path}", "")'


def emit_http_post(host_port: str, path: str, body_expr: str) -> str:
    return f'http_request("{host_port}", "POST", "{path}", {body_expr})'
