//! WHISP-287: Rust `whisper_core` deterministic PRNG & math builtins.

#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
}

pub fn wh_sqrt(x: f64) -> f64 {
    x.sqrt()
}

pub fn wh_pow(base: f64, exp: f64) -> f64 {
    base.powf(exp)
}

pub fn wh_abs_i64(x: i64) -> i64 {
    x.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_prng_and_math() {
        let mut a = XorShift64::new(12345);
        let mut b = XorShift64::new(12345);
        assert_eq!(a.next_u64(), b.next_u64());
        assert_eq!(a.next_u64(), b.next_u64());
        assert!((wh_sqrt(9.0) - 3.0).abs() < 1e-12);
        assert!((wh_pow(2.0, 4.0) - 16.0).abs() < 1e-12);
        assert_eq!(wh_abs_i64(-42), 42);
    }
}
