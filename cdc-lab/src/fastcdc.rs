//! FastCDC-style normalized chunking.
//!
//! Uses the Gear hash with two masks: a stricter mask below the target average
//! and a looser mask above it. This is the normalized chunking variant from
//! the FastCDC paper, not the original Gear CDC.

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};
use crate::gear::{gear_step, gear_table, DEFAULT_GEAR_SEED};

/// FastCDC chunker.
#[derive(Clone, Debug)]
pub struct FastCdcChunker {
    config: ChunkConfig,
    table: [u64; 256],
    mask_small: u64,
    mask_large: u64,
}

impl FastCdcChunker {
    /// Creates a FastCDC chunker with the default table seed.
    pub fn new(config: ChunkConfig) -> Self {
        Self::with_seed(config, DEFAULT_GEAR_SEED)
    }

    /// Creates a FastCDC chunker with an explicit table seed.
    pub fn with_seed(config: ChunkConfig, seed: u64) -> Self {
        let bits = config.avg_bits();
        Self {
            config,
            table: gear_table(seed),
            mask_small: ChunkConfig::mask(bits + 2),
            mask_large: ChunkConfig::mask(bits.saturating_sub(2)),
        }
    }
}

impl Chunker for FastCdcChunker {
    fn name(&self) -> &'static str {
        "fastcdc"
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
                hash = gear_step(hash, data[i], &self.table);
                let len = i + 1 - start;
                if len < self.config.min {
                    continue;
                }
                let mask = if len < self.config.avg {
                    self.mask_small
                } else {
                    self.mask_large
                };
                if (hash & mask) == 0 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ChunkConfig {
        ChunkConfig::new(1024, 2048, 8192).unwrap()
    }

    #[test]
    fn respects_limits_and_covers() {
        let data: Vec<u8> = (0..100_000).map(|i| (i * 31 % 251) as u8).collect();
        let chunker = FastCdcChunker::new(config());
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
        let chunker = FastCdcChunker::new(config());
        assert_eq!(chunker.split(&data), chunker.split(&data));
    }

    #[test]
    fn empty_input() {
        assert!(FastCdcChunker::new(config()).split(b"").is_empty());
    }
}
