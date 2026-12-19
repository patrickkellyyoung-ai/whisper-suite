//! WHISP-288: zero-dependency glob & substring pattern matching.
//!
//! Path-aware glob matching for Rust VM utilities (no external crates):
//!
//! * `*`   matches any run of characters except `/`
//! * `**`  matches any run of characters, including `/`
//! * `?`   matches exactly one character except `/`
//! * `[abc]`, `[a-z]`, `[!a-z]` character classes (with ranges)
//! * `{a,b}` alternation of sub-patterns
//! * `\x` escapes the next character literally
//!
//! Matching is a dynamic-programming scan over `char`s (Unicode-safe,
//! no exponential backtracking). [`glob_match`] anchors at both ends;
//! [`glob_contains`] searches for the pattern anywhere in the text;
//! [`find_substring`] is a plain literal substring search returning a
//! byte index.

/// One compiled glob token.
#[derive(Debug, Clone, PartialEq)]
enum Token {
    Literal(char),
    /// `*` — any run except `/`.
    Star,
    /// `**` — any run, including `/`.
    DoubleStar,
    /// `?` — one character except `/`.
    Question,
    /// `[...]` — character class (ranges are inclusive pairs).
    Class { negated: bool, ranges: Vec<(char, char)> },
}

impl Token {
    fn matches_one(&self, c: char) -> bool {
        match self {
            Token::Literal(l) => *l == c,
            Token::Question => c != '/',
            Token::Class { negated, ranges } => {
                let inside = ranges.iter().any(|(lo, hi)| *lo <= c && c <= *hi);
                inside != *negated
            }
            Token::Star | Token::DoubleStar => false,
        }
    }
}

/// Parse a character class starting at `chars[start] == '['`.
/// Returns `(token, chars_consumed)` or `None` if unterminated.
fn parse_class(chars: &[char], start: usize) -> Option<(Token, usize)> {
    let mut i = start + 1;
    let mut negated = false;
    if i < chars.len() && (chars[i] == '!' || chars[i] == '^') {
        negated = true;
        i += 1;
    }
    let mut ranges = Vec::new();
    let mut first = true;
    while i < chars.len() {
        let c = chars[i];
        if c == ']' && !first {
            return Some((Token::Class { negated, ranges }, i - start + 1));
        }
        first = false;
        let lo = if c == '\\' && i + 1 < chars.len() {
            i += 1;
            chars[i]
        } else {
            c
        };
        // range?  lo '-' hi  (hi not the closing bracket)
        if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
            let hi = chars[i + 2];
            ranges.push((lo, hi));
            i += 3;
        } else {
            ranges.push((lo, lo));
            i += 1;
        }
    }
    None
}

/// Split pattern chars on top-level commas inside `{...}` (one level of
/// nesting handled by recursion in `expand`).
fn split_alternates(inner: &[char]) -> Vec<Vec<char>> {
    let mut parts: Vec<Vec<char>> = vec![Vec::new()];
    let mut depth = 0usize;
    let mut i = 0;
    while i < inner.len() {
        let c = inner[i];
        if c == '\\' && i + 1 < inner.len() {
            parts.last_mut().unwrap().extend([c, inner[i + 1]]);
            i += 2;
            continue;
        }
        match c {
            '[' => {
                // copy class verbatim so commas inside don't split
                if let Some((_, n)) = parse_class(inner, i) {
                    parts.last_mut().unwrap().extend_from_slice(&inner[i..i + n]);
                    i += n;
                    continue;
                }
                parts.last_mut().unwrap().push(c);
            }
            '{' => {
                depth += 1;
                parts.last_mut().unwrap().push(c);
            }
            '}' => {
                depth = depth.saturating_sub(1);
                parts.last_mut().unwrap().push(c);
            }
            ',' if depth == 0 => parts.push(Vec::new()),
            _ => parts.last_mut().unwrap().push(c),
        }
        i += 1;
    }
    parts
}

/// Expand `{a,b}` alternation into multiple token sequences (cartesian,
/// capped at 128 expansions; beyond the cap braces stay literal).
fn expand(chars: &[char]) -> Vec<Vec<char>> {
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            i += 2;
            continue;
        }
        if c == '{' {
            // find matching close (handling nesting + classes)
            let mut depth = 0usize;
            let mut j = i;
            let mut close = None;
            while j < chars.len() {
                match chars[j] {
                    '\\' => j += 1,
                    '[' => {
                        if let Some((_, n)) = parse_class(chars, j) {
                            j += n;
                            continue;
                        }
                    }
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if let Some(close) = close {
                let alternatives = split_alternates(&chars[i + 1..close]);
                if alternatives.len() > 1 {
                    let mut out = Vec::new();
                    for alt in &alternatives {
                        let mut combined: Vec<char> = Vec::new();
                        combined.extend_from_slice(&chars[..i]);
                        combined.extend_from_slice(alt);
                        combined.extend_from_slice(&chars[close + 1..]);
                        out.extend(expand(&combined));
                        if out.len() >= 128 {
                            out.truncate(128);
                            return out;
                        }
                    }
                    return out;
                }
            }
        }
        i += 1;
    }
    vec![chars.to_vec()]
}

/// Compile one alternate-free pattern into tokens.
fn compile(pattern: &[char]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < pattern.len() {
        let c = pattern[i];
        match c {
            '\\' if i + 1 < pattern.len() => {
                tokens.push(Token::Literal(pattern[i + 1]));
                i += 2;
            }
            '*' => {
                if i + 1 < pattern.len() && pattern[i + 1] == '*' {
                    tokens.push(Token::DoubleStar);
                    i += 2;
                    // collapse `***`+ runs: extra stars after ** are no-ops
                    while i < pattern.len() && pattern[i] == '*' {
                        i += 1;
                    }
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            '?' => {
                tokens.push(Token::Question);
                i += 1;
            }
            '[' => match parse_class(pattern, i) {
                Some((tok, n)) => {
                    tokens.push(tok);
                    i += n;
                }
                None => {
                    tokens.push(Token::Literal('['));
                    i += 1;
                }
            },
            _ => {
                tokens.push(Token::Literal(c));
                i += 1;
            }
        }
    }
    tokens
}

/// DP match of one token sequence against text chars.
fn match_tokens(tokens: &[Token], text: &[char]) -> bool {
    let (n, m) = (tokens.len(), text.len());
    // dp[i][j] == tokens[i..] matches text[j..], filled back-to-front.
    let mut dp = vec![vec![false; m + 1]; n + 1];
    dp[n][m] = true;
    for i in (0..n).rev() {
        for j in (0..=m).rev() {
            dp[i][j] = match &tokens[i] {
                Token::Star => {
                    dp[i + 1][j]
                        || (j < m && text[j] != '/' && dp[i][j + 1])
                }
                Token::DoubleStar => dp[i + 1][j] || (j < m && dp[i][j + 1]),
                tok => j < m && tok.matches_one(text[j]) && dp[i + 1][j + 1],
            };
        }
    }
    dp[0][0]
}

/// All alternate-free token sequences for a pattern.
fn token_sequences(pattern: &str) -> Vec<Vec<Token>> {
    let chars: Vec<char> = pattern.chars().collect();
    expand(&chars).iter().map(|p| compile(p)).collect()
}

/// Path-aware glob match, anchored at both ends.
/// `*`/`?` never cross `/`; `**` crosses everything.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let text_chars: Vec<char> = text.chars().collect();
    token_sequences(pattern)
        .iter()
        .any(|toks| match_tokens(toks, &text_chars))
}

/// Glob match anywhere in `text` (implicit `**` around the pattern's
/// matching span is NOT added across `/` boundaries for `*`-only
/// patterns; use [`glob_match`] with explicit `**` for full control).
pub fn glob_contains(pattern: &str, text: &str) -> bool {
    let text_chars: Vec<char> = text.chars().collect();
    let seqs = token_sequences(pattern);
    // try every start offset; a match may end anywhere
    for start in 0..=text_chars.len() {
        for toks in &seqs {
            // match toks against text[start..] allowing a trailing-any end:
            // reuse DP by appending a DoubleStar sentinel.
            let mut with_tail: Vec<Token> = toks.clone();
            with_tail.push(Token::DoubleStar);
            if match_tokens(&with_tail, &text_chars[start..]) {
                return true;
            }
        }
    }
    false
}

/// Literal substring search. Returns the byte index of the first match.
pub fn find_substring(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.find(needle)
}

/// Whether `text` contains `needle` as a literal substring.
pub fn contains_substring(haystack: &str, needle: &str) -> bool {
    find_substring(haystack, needle).is_some()
}

/// Escape a literal string so it matches itself as a glob pattern.
pub fn escape_glob(literal: &str) -> String {
    let mut out = String::with_capacity(literal.len());
    for c in literal.chars() {
        if matches!(c, '*' | '?' | '[' | ']' | '{' | '}' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_star_matches_within_segment_only() {
        assert!(glob_match("*.rs", "main.rs"));
        assert!(glob_match("src/*.rs", "src/lib.rs"));
        assert!(!glob_match("*.rs", "src/lib.rs"), "* must not cross /");
        assert!(glob_match("a*c", "abbbc"));
        assert!(!glob_match("a*c", "ab/c"));
        assert!(glob_match("*", ""));
        assert!(glob_match("*", "anything"));
    }

    #[test]
    fn glob_question_matches_single_non_slash() {
        assert!(glob_match("?.rs", "a.rs"));
        assert!(!glob_match("?.rs", "ab.rs"));
        assert!(!glob_match("a?c", "a/c"));
        assert!(glob_match("a?c", "abc"));
    }

    #[test]
    fn glob_double_star_crosses_directories() {
        assert!(glob_match("src/**/*.rs", "src/a/b/lib.rs"));
        assert!(glob_match("**/*.rs", "src/lib.rs"));
        assert!(glob_match("**", "any/thing/at/all"));
        assert!(glob_match("src/**", "src/deep/nested/file.txt"));
        assert!(!glob_match("src/**/*.rs", "src/lib.txt"));
        assert!(!glob_match("**/*.rs", "lib.rs"), "**/ still needs a / segment boundary");
    }

    #[test]
    fn glob_exact_and_empty() {
        assert!(glob_match("exact.txt", "exact.txt"));
        assert!(!glob_match("exact.txt", "exact.tx"));
        assert!(!glob_match("exact.txt", "exact.txt.bak"));
        assert!(glob_match("", ""));
        assert!(!glob_match("", "x"));
    }

    #[test]
    fn glob_character_classes() {
        assert!(glob_match("[abc].txt", "b.txt"));
        assert!(!glob_match("[abc].txt", "d.txt"));
        assert!(glob_match("[a-z].txt", "q.txt"));
        assert!(!glob_match("[a-z].txt", "Q.txt"));
        assert!(glob_match("[!a-z].txt", "Q.txt"));
        assert!(glob_match("[^0-9].txt", "x.txt"));
        assert!(!glob_match("[!a-z].txt", "q.txt"));
        assert!(glob_match("file[0-9][0-9].log", "file42.log"));
    }

    #[test]
    fn glob_alternates_and_escapes() {
        assert!(glob_match("*.{rs,toml}", "main.rs"));
        assert!(glob_match("*.{rs,toml}", "Cargo.toml"));
        assert!(!glob_match("*.{rs,toml}", "main.py"));
        assert!(glob_match(r"literal\*.txt", "literal*.txt"));
        assert!(!glob_match(r"literal\*.txt", "literalX.txt"));
        assert!(glob_match(r"what\?.txt", "what?.txt"));
        // unterminated '[' is a literal
        assert!(glob_match("a[b", "a[b"));
    }

    #[test]
    fn glob_contains_and_substring() {
        assert!(glob_contains("*.rs", "src/lib.rs"));
        assert!(glob_contains("lib", "src/library.rs"));
        assert!(!glob_contains("*.py", "src/lib.rs"));
        assert!(contains_substring("hello world", "o w"));
        assert!(!contains_substring("hello", "z"));
        assert_eq!(find_substring("hello world", "world"), Some(6));
        assert_eq!(find_substring("hello", ""), Some(0));
        assert_eq!(find_substring("hello", "z"), None);
        // unicode byte indices stay on char boundaries
        assert_eq!(find_substring("héllo→x", "→x"), Some("héllo".len()));
    }

    #[test]
    fn glob_escape_roundtrip() {
        let lit = "a*b?c[d]{e}\\f";
        let pat = escape_glob(lit);
        assert!(glob_match(&pat, lit));
        assert!(!glob_match(&pat, "aXbXcXdXeXf"));
    }

    #[test]
    fn glob_unicode_chars() {
        assert!(glob_match("héllo→*", "héllo→world"));
        assert!(glob_match("?é?", "aéb"));
        assert!(!glob_match("?", "éé"));
    }
}
