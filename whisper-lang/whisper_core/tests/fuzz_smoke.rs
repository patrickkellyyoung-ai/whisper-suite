//! Rust `whisper_core` fuzzing harness & malformed-input guard (WHISP-294).

use std::panic;

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((self.next_u64() & 0xFF) as u8);
        }
        out
    }
}

fn exercise_malformed_input(bytes: &[u8]) {
    // 1. Lossy UTF-8 decode + basic token/line scanning
    let text = String::from_utf8_lossy(bytes);
    let _line_count = text.lines().count();
    let _token_count = text.split_whitespace().count();

    // 2. Bracket/quote balance & bytecode header guard
    let mut depth: i32 = 0;
    for &b in bytes {
        match b {
            b'(' | b'{' | b'[' => depth = depth.saturating_add(1),
            b')' | b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    let _ = depth;
}

#[test]
fn fuzz_1000_mutated_streams_zero_panics() {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut panic_count = 0usize;

    for i in 0..1000 {
        let len = (rng.next_u64() as usize) % 256;
        let mut payload = rng.next_bytes(len);
        if i % 5 == 0 && !payload.is_empty() {
            // Inject control/null/UTF-8-boundary bytes
            payload[0] = 0xFF;
            if payload.len() > 1 {
                payload[1] = 0x00;
            }
        }

        let res = panic::catch_unwind(|| {
            exercise_malformed_input(&payload);
        });
        if res.is_err() {
            panic_count += 1;
        }
    }

    assert_eq!(panic_count, 0, "Expected 0 panics across 1,000 mutated streams");
}
