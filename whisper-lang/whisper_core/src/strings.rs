//! WHISP-277: Rust `whisper_core` UTF-8 String & fast interner.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymbolId(pub u32);

#[derive(Debug, Default)]
pub struct StringInterner {
    map: HashMap<String, SymbolId>,
    strings: Vec<String>,
}

impl StringInterner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, s: &str) -> SymbolId {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = SymbolId(self.strings.len() as u32);
        let owned = s.to_string();
        self.strings.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    pub fn resolve(&self, id: SymbolId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(|s| s.as_str())
    }
}

pub fn wh_split(s: &str, sep: &str) -> Vec<String> {
    s.split(sep).map(|p| p.to_string()).collect()
}

pub fn wh_trim(s: &str) -> String {
    s.trim().to_string()
}

pub fn wh_replace(s: &str, from: &str, to: &str) -> String {
    s.replace(from, to)
}

pub fn wh_contains(s: &str, pat: &str) -> bool {
    s.contains(pat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_and_string_ops() {
        let mut interner = StringInterner::new();
        let a = interner.intern("whisper_αβγ");
        let b = interner.intern("whisper_αβγ");
        let c = interner.intern("other");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(interner.resolve(a), Some("whisper_αβγ"));

        assert_eq!(wh_trim("  hi  "), "hi");
        assert_eq!(wh_split("a,b,c", ","), vec!["a", "b", "c"]);
        assert_eq!(wh_replace("hello world", "world", "whisper"), "hello whisper");
        assert!(wh_contains("whisper_lang", "lang"));
    }
}
