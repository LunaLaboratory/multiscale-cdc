//! Rabin-fingerprint content-defined chunking.
//!
//! A 48-byte sliding window is hashed with the degree-53 polynomial
//! `0x3DA3358B4DC173` over GF(2)[x] modulo that polynomial. A boundary is
//! selected when the low `ceil(log2(avg))` bits of the fingerprint are zero.

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};

/// Polynomial used by the classic Rabin CDC implementation.
pub const POLY: u64 = 0x003d_a335_8b4d_c173;
/// Sliding window size in bytes.
pub const WINDOW: usize = 48;

/// Rolling window state.
#[derive(Clone, Debug)]
pub struct RabinState {
    hash: u64,
    window: [u8; WINDOW],
    pos: usize,
    len: usize,
}

impl Default for RabinState {
    fn default() -> Self {
        Self {
            hash: 0,
            window: [0u8; WINDOW],
            pos: 0,
            len: 0,
        }
    }
}

/// Rabin-fingerprint chunker.
#[derive(Clone, Debug)]
pub struct RabinChunker {
    config: ChunkConfig,
    out_table: [u64; 256],
    mask: u64,
}

impl RabinChunker {
    /// Advances the rolling fingerprint by one byte and returns the new value.
    pub fn slide(&self, state: &mut RabinState, byte: u8) -> u64 {
        if state.len < WINDOW {
            state.hash = ((state.hash << 8) | byte as u64) % POLY;
            state.len += 1;
        } else {
            let old = state.window[state.pos] as usize;
            state.hash = (state.hash + POLY - self.out_table[old]) % POLY;
            state.hash = ((state.hash << 8) | byte as u64) % POLY;
        }
        state.window[state.pos] = byte;
        state.pos += 1;
        if state.pos == WINDOW {
            state.pos = 0;
        }
        state.hash
    }

    /// Creates a Rabin chunker.
    pub fn new(config: ChunkConfig) -> Self {
        let x_pow = mod_pow(256, WINDOW - 1, POLY);
        let mut out_table = [0u64; 256];
        for (byte, slot) in out_table.iter_mut().enumerate() {
            *slot = ((byte as u64) * x_pow) % POLY;
        }
        Self {
            config,
            out_table,
            mask: ChunkConfig::mask(config.avg_bits()),
        }
    }
}

impl Chunker for RabinChunker {
    fn name(&self) -> &'static str {
        "rabin"
    }

    fn params(&self) -> String {
        format!("{},window={}", self.config.params(), WINDOW)
    }

    fn bounds(&self) -> (usize, usize) {
        (self.config.min, self.config.max)
    }

    #[allow(clippy::needless_range_loop)] // absolute offsets and chunk length are needed
    fn split(&self, data: &[u8]) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut start = 0;

        while start < data.len() {
            let remaining = data.len() - start;
            if remaining <= self.config.min {
                chunks.push(Chunk::new(start, remaining));
                break;
            }

            let hard_end = core::cmp::min(start + self.config.max, data.len());
            let mut cut = hard_end;
            let mut state = RabinState::default();

            for i in start..hard_end {
                let hash = self.slide(&mut state, data[i]);
                let len = i + 1 - start;
                if len >= self.config.min && (hash & self.mask) == 0 {
                    cut = i + 1;
                    break;
                }
            }

            chunks.push(Chunk::new(start, cut - start));
            start = cut;
        }

        assert_full_coverage(data.len(), &chunks);
        chunks
    }
}

fn mod_pow(mut base: u64, mut exp: usize, modulus: u64) -> u64 {
    let mut result = 1u64;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            result = ((result as u128 * base as u128) % modulus as u128) as u64;
        }
        base = ((base as u128 * base as u128) % modulus as u128) as u64;
        exp >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ChunkConfig {
        ChunkConfig::new(1024, 2048, 8192).unwrap()
    }

    #[test]
    fn respects_limits_and_covers() {
        let data: Vec<u8> = (0..100_000).map(|i| (i * 53 % 251) as u8).collect();
        let chunker = RabinChunker::new(config());
        let chunks = chunker.split(&data);
        assert_full_coverage(data.len(), &chunks);
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(chunk.len >= 1024);
            assert!(chunk.len <= 8192);
        }
    }

    #[test]
    fn deterministic() {
        let data: Vec<u8> = (0..50_000).map(|i| (i % 256) as u8).collect();
        let chunker = RabinChunker::new(config());
        assert_eq!(chunker.split(&data), chunker.split(&data));
    }

    #[test]
    fn rolling_matches_naive() {
        let chunker = RabinChunker::new(config());
        let data: Vec<u8> = (0..10_000).map(|i| (i * 97 % 251) as u8).collect();
        let mut state = RabinState::default();
        for (i, &byte) in data.iter().enumerate() {
            let got = chunker.slide(&mut state, byte);
            let start = (i + 1).saturating_sub(WINDOW);
            let mut expected = 0u64;
            for &b in &data[start..=i] {
                expected = ((expected << 8) | b as u64) % POLY;
            }
            assert_eq!(got, expected, "rolling hash mismatch at {i}");
        }
    }

    #[test]
    fn mod_pow_smoke() {
        assert_eq!(mod_pow(256, 0, POLY), 1);
        assert_eq!(mod_pow(2, 10, 1024), 0);
        assert_eq!(mod_pow(2, 3, 1000), 8);
    }
}
