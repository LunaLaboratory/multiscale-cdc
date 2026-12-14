//! Common chunker interface and size constraints.

use core::fmt;

/// A chunk's byte range inside the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Byte offset from the start of the input.
    pub offset: usize,
    /// Length in bytes. Always greater than zero.
    pub len: usize,
}

impl Chunk {
    /// Creates a chunk.
    pub fn new(offset: usize, len: usize) -> Self {
        Self { offset, len }
    }

    /// Offset one past the last byte.
    pub fn end(&self) -> usize {
        self.offset + self.len
    }
}

/// Minimum, average and maximum chunk sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkConfig {
    /// Minimum size in bytes. Boundaries before this point are not selected.
    pub min: usize,
    /// Target average size in bytes. Used to derive boundary masks.
    pub avg: usize,
    /// Maximum size in bytes. A boundary is forced here.
    pub max: usize,
}

impl ChunkConfig {
    /// Builds and validates a configuration.
    pub fn new(min: usize, avg: usize, max: usize) -> Result<Self, String> {
        let config = Self { min, avg, max };
        config.validate()?;
        Ok(config)
    }

    /// Checks the invariants `0 < min <= avg <= max`.
    pub fn validate(&self) -> Result<(), String> {
        if self.min == 0 {
            return Err("min chunk size must be greater than zero".to_string());
        }
        if self.min > self.avg {
            return Err("min chunk size must not exceed avg".to_string());
        }
        if self.avg > self.max {
            return Err("avg chunk size must not exceed max".to_string());
        }
        if self.max == 0 {
            return Err("max chunk size must be greater than zero".to_string());
        }
        Ok(())
    }

    /// `ceil(log2(avg))`, used to pick boundary masks.
    pub fn avg_bits(&self) -> u32 {
        ceil_log2(self.avg)
    }

    /// Mask selecting `bits` low bits.
    pub fn mask(bits: u32) -> u64 {
        let bits = bits.min(63);
        if bits == 0 {
            0
        } else {
            (1u64 << bits) - 1
        }
    }

    /// A human-readable parameter string used in reports.
    pub fn params(&self) -> String {
        format!("min={},avg={},max={}", self.min, self.avg, self.max)
    }
}

/// Rounds up to the next power of two and returns its exponent.
pub fn ceil_log2(value: usize) -> u32 {
    assert!(value > 0, "log2 of zero");
    let mut bits = 0u32;
    let mut v = 1usize;
    while v < value {
        v <<= 1;
        bits += 1;
    }
    bits
}

/// A content-defined (or fixed-size) chunking algorithm.
pub trait Chunker {
    /// Short algorithm name used in reports.
    fn name(&self) -> &'static str;

    /// Human-readable configuration.
    fn params(&self) -> String;

    /// Configured minimum and maximum chunk sizes.
    fn bounds(&self) -> (usize, usize);

    /// Splits `data` into a contiguous, non-overlapping sequence of chunks.
    ///
    /// Implementations must cover the input exactly. Empty input yields an
    /// empty vector.
    fn split(&self, data: &[u8]) -> Vec<Chunk>;
}

/// Buildable description of one algorithm, used by the CLI and reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkerSpec {
    /// Fixed-size control group.
    Fixed {
        /// Chunk size in bytes.
        size: usize,
    },
    /// Rabin fingerprint CDC.
    Rabin(ChunkConfig),
    /// Gear CDC.
    Gear(ChunkConfig),
    /// FastCDC normalized chunking.
    FastCdc(ChunkConfig),
}

impl ChunkerSpec {
    /// All four baselines with the given bounds.
    pub fn all(config: ChunkConfig) -> Vec<Self> {
        vec![
            ChunkerSpec::Fixed { size: config.avg },
            ChunkerSpec::Rabin(config),
            ChunkerSpec::Gear(config),
            ChunkerSpec::FastCdc(config),
        ]
    }

    /// Stable algorithm name.
    pub fn name(&self) -> &'static str {
        match self {
            ChunkerSpec::Fixed { .. } => "fixed",
            ChunkerSpec::Rabin(_) => "rabin",
            ChunkerSpec::Gear(_) => "gear",
            ChunkerSpec::FastCdc(_) => "fastcdc",
        }
    }

    /// Builds the chunker.
    pub fn build(&self) -> Box<dyn Chunker> {
        match self {
            ChunkerSpec::Fixed { size } => Box::new(crate::fixed::FixedChunker::new(*size)),
            ChunkerSpec::Rabin(config) => Box::new(crate::rabin::RabinChunker::new(*config)),
            ChunkerSpec::Gear(config) => Box::new(crate::gear::GearChunker::new(*config)),
            ChunkerSpec::FastCdc(config) => Box::new(crate::fastcdc::FastCdcChunker::new(*config)),
        }
    }
}

impl fmt::Debug for dyn Chunker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Chunker({}, {})", self.name(), self.params())
    }
}

/// Validates that chunks cover the input exactly.
pub fn assert_full_coverage(data_len: usize, chunks: &[Chunk]) {
    let mut expected = 0;
    for chunk in chunks {
        assert_eq!(chunk.offset, expected, "chunk gap or overlap");
        assert!(chunk.len > 0, "empty chunk");
        expected = chunk.end();
    }
    assert_eq!(expected, data_len, "chunks do not cover the whole input");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_log2_works() {
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(4096), 12);
        assert_eq!(ceil_log2(4097), 13);
    }

    #[test]
    fn config_validation() {
        assert!(ChunkConfig::new(0, 1, 1).is_err());
        assert!(ChunkConfig::new(2, 1, 3).is_err());
        assert!(ChunkConfig::new(1, 4, 3).is_err());
        assert!(ChunkConfig::new(1, 1, 1).is_ok());
    }
}
