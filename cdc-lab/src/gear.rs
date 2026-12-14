//! Gear-based content-defined chunking.

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};

/// Default seed for the deterministic Gear hash table.
pub const DEFAULT_GEAR_SEED: u64 = 0x1234_5678_9abc_def0;

/// Deterministic 64-bit mixer used to build the Gear table.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Builds the 256-entry Gear table from a seed.
pub fn gear_table(seed: u64) -> [u64; 256] {
    let mut state = seed;
    let mut table = [0u64; 256];
    for slot in &mut table {
        *slot = splitmix64(&mut state);
    }
    table
}

/// Gear CDC: `hash = (hash << 1) + table[byte]`, cut when the masked hash is zero.
#[derive(Clone, Debug)]
pub struct GearChunker {
    config: ChunkConfig,
    table: [u64; 256],
    mask: u64,
}

impl GearChunker {
    /// Creates a Gear chunker with the default table seed.
    pub fn new(config: ChunkConfig) -> Self {
        Self::with_seed(config, DEFAULT_GEAR_SEED)
    }

    /// Creates a Gear chunker with an explicit table seed.
    pub fn with_seed(config: ChunkConfig, seed: u64) -> Self {
        Self {
            config,
            table: gear_table(seed),
            mask: ChunkConfig::mask(config.avg_bits()),
        }
    }
}

impl Chunker for GearChunker {
    fn name(&self) -> &'static str {
        "gear"
    }

    fn params(&self) -> String {
        self.config.params()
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
            let mut hash = 0u64;
            let mut cut = hard_end;

            for i in start..hard_end {
                hash = (hash << 1).wrapping_add(self.table[data[i] as usize]);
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

/// Shared Gear rolling update, used by FastCDC.
#[inline]
pub(crate) fn gear_step(hash: u64, byte: u8, table: &[u64; 256]) -> u64 {
    (hash << 1).wrapping_add(table[byte as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ChunkConfig {
        ChunkConfig::new(1024, 2048, 8192).unwrap()
    }

    #[test]
    fn respects_limits_and_covers() {
        let data: Vec<u8> = (0..100_000).map(|i| (i * 37 % 251) as u8).collect();
        let chunker = GearChunker::new(config());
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
        let chunker = GearChunker::new(config());
        assert_eq!(chunker.split(&data), chunker.split(&data));
    }

    #[test]
    fn empty_input() {
        assert!(GearChunker::new(config()).split(b"").is_empty());
    }
}
