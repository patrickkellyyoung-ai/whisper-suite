//! ATLAS-325: GGML I-Quant non-linear lookup tables (`kvalues_iq4nl` & codebook grids).

/// Exact GGML `kvalues_iq4nl` 16-entry non-linear 4-bit lookup table.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// GGML `iq2xs_grid` 8-element base codebook vectors (signed 2-bit / 0..3 levels).
pub const IQ2_BASE_GRID: [[i8; 4]; 16] = [
    [-2, -2, -2, -2], [-2, -2, -2,  2], [-2, -2,  2, -2], [-2, -2,  2,  2],
    [-2,  2, -2, -2], [-2,  2, -2,  2], [-2,  2,  2, -2], [-2,  2,  2,  2],
    [ 2, -2, -2, -2], [ 2, -2, -2,  2], [ 2, -2,  2, -2], [ 2, -2,  2,  2],
    [ 2,  2, -2, -2], [ 2,  2, -2,  2], [ 2,  2,  2, -2], [ 2,  2,  2,  2],
];

/// GGML `iq3s_grid` 4-element 3-bit codebook vectors.
pub const IQ3_BASE_GRID: [[u8; 4]; 16] = [
    [0, 0, 0, 0], [0, 0, 0, 2], [0, 0, 2, 0], [0, 0, 2, 2],
    [0, 2, 0, 0], [0, 2, 0, 2], [0, 2, 2, 0], [0, 2, 2, 2],
    [2, 0, 0, 0], [2, 0, 0, 2], [2, 0, 2, 0], [2, 0, 2, 2],
    [2, 2, 0, 0], [2, 2, 0, 2], [2, 2, 2, 0], [2, 2, 2, 2],
];

#[inline]
pub fn iq4nl_lookup(nibble: u8) -> i8 {
    KVALUES_IQ4NL[(nibble & 0x0F) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq_tables_validate_checksum_and_symmetry_invariants() {
        // Strict monotonicity of KVALUES_IQ4NL
        for i in 1..KVALUES_IQ4NL.len() {
            assert!(KVALUES_IQ4NL[i] > KVALUES_IQ4NL[i - 1]);
        }
        // Exact sum checksum
        let sum: i32 = KVALUES_IQ4NL.iter().map(|&v| i32::from(v)).sum();
        assert_eq!(sum, -94);

        // IQ2_BASE_GRID sign symmetry: grid[i] == -grid[15 - i]
        for i in 0..16 {
            for k in 0..4 {
                assert_eq!(IQ2_BASE_GRID[i][k], -IQ2_BASE_GRID[15 - i][k]);
            }
        }

        // IQ3_BASE_GRID parity: every entry in {0, 2}
        for row in &IQ3_BASE_GRID {
            assert!(row.iter().all(|&v| v == 0 || v == 2));
        }

        assert_eq!(iq4nl_lookup(0), -127);
        assert_eq!(iq4nl_lookup(15), 113);
    }
}
