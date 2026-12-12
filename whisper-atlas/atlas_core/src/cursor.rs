//! Safe bounds-checked little-endian binary cursor (ATLAS-038).
//!
//! Every read checks the remaining length first and returns `Err` instead of
//! panicking. Length-prefixed reads validate the declared length against the
//! bytes that actually remain *before* any allocation happens, so a hostile
//! header cannot trigger a huge allocation. A failed read never advances the
//! cursor.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CursorError {
    /// A fixed-size read asked for more bytes than remain.
    OutOfBounds { needed: usize, remaining: usize },
    /// A length prefix declared more bytes than remain (or does not fit in usize).
    LengthTooLarge { declared: u64, remaining: usize },
    /// A string payload was not valid UTF-8.
    InvalidUtf8,
}

impl fmt::Display for CursorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CursorError::OutOfBounds { needed, remaining } => {
                write!(f, "read of {needed} bytes exceeds {remaining} remaining")
            }
            CursorError::LengthTooLarge { declared, remaining } => {
                write!(f, "declared length {declared} exceeds {remaining} remaining")
            }
            CursorError::InvalidUtf8 => write!(f, "string payload is not valid UTF-8"),
        }
    }
}

impl std::error::Error for CursorError {}

pub type CursorResult<T> = Result<T, CursorError>;

/// Bounds-checked little-endian reader over a byte slice.
#[derive(Debug, Clone)]
pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Cursor { data, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        // Invariant: pos <= data.len(), maintained by `take`.
        self.data.len() - self.pos
    }

    /// Take exactly `n` bytes as a borrowed slice.
    pub fn take(&mut self, n: usize) -> CursorResult<&'a [u8]> {
        let remaining = self.remaining();
        if n > remaining {
            return Err(CursorError::OutOfBounds { needed: n, remaining });
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> CursorResult<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn read_u32(&mut self) -> CursorResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_u64(&mut self) -> CursorResult<u64> {
        let b = self.take(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(u64::from_le_bytes(arr))
    }

    pub fn read_f32(&mut self) -> CursorResult<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    /// Read a u64 length prefix followed by that many UTF-8 bytes.
    /// The declared length is checked against `remaining()` before allocating.
    pub fn read_string(&mut self) -> CursorResult<String> {
        let declared = self.read_u64()?;
        let remaining = self.remaining();
        let len = usize::try_from(declared)
            .ok()
            .filter(|&l| l <= remaining)
            .ok_or(CursorError::LengthTooLarge { declared, remaining })?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| CursorError::InvalidUtf8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_little_endian_values() {
        let mut data = Vec::new();
        data.push(0xAB);
        data.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        data.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        data.extend_from_slice(&1.5f32.to_le_bytes());
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_u8().unwrap(), 0xAB);
        assert_eq!(c.read_u32().unwrap(), 0x1122_3344);
        assert_eq!(c.read_u64().unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(c.read_f32().unwrap(), 1.5);
        assert_eq!(c.remaining(), 0);
    }

    #[test]
    fn truncated_u32_returns_err_not_panic() {
        let data = [1u8, 2, 3];
        let mut c = Cursor::new(&data);
        assert_eq!(
            c.read_u32(),
            Err(CursorError::OutOfBounds { needed: 4, remaining: 3 })
        );
    }

    #[test]
    fn failed_read_does_not_advance_cursor() {
        let data = [1u8, 2, 3];
        let mut c = Cursor::new(&data);
        assert!(c.read_u64().is_err());
        assert_eq!(c.position(), 0);
        assert_eq!(c.read_u8().unwrap(), 1);
    }

    #[test]
    fn oversized_string_length_rejected_before_allocation() {
        // Declares 2^40 bytes with none present. Must be rejected, not allocated.
        let data = (1u64 << 40).to_le_bytes();
        let mut c = Cursor::new(&data);
        assert_eq!(
            c.read_string(),
            Err(CursorError::LengthTooLarge { declared: 1 << 40, remaining: 0 })
        );
    }

    #[test]
    fn max_u64_length_rejected() {
        let data = u64::MAX.to_le_bytes();
        let mut c = Cursor::new(&data);
        assert!(matches!(c.read_string(), Err(CursorError::LengthTooLarge { .. })));
    }

    #[test]
    fn string_roundtrip() {
        let mut data = Vec::new();
        data.extend_from_slice(&5u64.to_le_bytes());
        data.extend_from_slice(b"hello");
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_string().unwrap(), "hello");
        assert_eq!(c.remaining(), 0);
    }

    #[test]
    fn invalid_utf8_string_rejected() {
        let mut data = Vec::new();
        data.extend_from_slice(&2u64.to_le_bytes());
        data.extend_from_slice(&[0xFF, 0xFE]);
        let mut c = Cursor::new(&data);
        assert_eq!(c.read_string(), Err(CursorError::InvalidUtf8));
    }

    #[test]
    fn every_truncation_of_a_full_record_errs_without_panic() {
        // Full record: u8 + u32 + u64 + string("abc") = 1+4+8+8+3 = 24 bytes.
        let mut full = vec![7u8];
        full.extend_from_slice(&9u32.to_le_bytes());
        full.extend_from_slice(&11u64.to_le_bytes());
        full.extend_from_slice(&3u64.to_le_bytes());
        full.extend_from_slice(b"abc");
        assert_eq!(full.len(), 24);

        for cut in 0..full.len() {
            let data = &full[..cut];
            let mut c = Cursor::new(data);
            let result = (|| -> CursorResult<()> {
                c.read_u8()?;
                c.read_u32()?;
                c.read_u64()?;
                c.read_string()?;
                Ok(())
            })();
            assert!(result.is_err(), "truncation at {cut} should fail");
        }

        let mut c = Cursor::new(&full);
        c.read_u8().unwrap();
        c.read_u32().unwrap();
        c.read_u64().unwrap();
        assert_eq!(c.read_string().unwrap(), "abc");
    }
}
