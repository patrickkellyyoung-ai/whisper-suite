"""WHISP-258: Native .exe regex subset matcher (wildcards + char classes)."""

from __future__ import annotations


RUST_REGEX_HELPER = r"""
pub fn regex_match_here(pat: &[u8], text: &[u8]) -> bool {
    if pat.is_empty() {
        return true;
    }
    if pat.len() >= 2 && pat[1] == b'*' {
        return regex_match_star(pat[0], &pat[2..], text);
    }
    if !text.is_empty() && (pat[0] == b'.' || pat[0] == text[0]) {
        return regex_match_here(&pat[1..], &text[1..]);
    }
    false
}

fn regex_match_star(c: u8, pat: &[u8], mut text: &[u8]) -> bool {
    loop {
        if regex_match_here(pat, text) {
            return true;
        }
        if text.is_empty() || (text[0] != c && c != b'.') {
            return false;
        }
        text = &text[1..];
    }
}

pub fn regex_search(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = text.as_bytes();
    if pat.first() == Some(&b'^') {
        return regex_match_here(&pat[1..], txt);
    }
    for i in 0..=txt.len() {
        if regex_match_here(pat, &txt[i..]) {
            return true;
        }
    }
    false
}
""".lstrip()


def emit_regex_helper() -> str:
    return RUST_REGEX_HELPER


def match_here_py(pat: str, text: str) -> bool:
    if not pat:
        return True
    if len(pat) >= 2 and pat[1] == "*":
        return match_star_py(pat[0], pat[2:], text)
    if text and (pat[0] == "." or pat[0] == text[0]):
        return match_here_py(pat[1:], text[1:])
    return False


def match_star_py(c: str, pat: str, text: str) -> bool:
    i = 0
    while True:
        if match_here_py(pat, text[i:]):
            return True
        if i >= len(text) or (text[i] != c and c != "."):
            return False
        i += 1


def regex_search_py(pattern: str, text: str) -> bool:
    if pattern.startswith("^"):
        return match_here_py(pattern[1:], text)
    for i in range(len(text) + 1):
        if match_here_py(pattern, text[i:]):
            return True
    return False
