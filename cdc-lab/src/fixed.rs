//! Fixed-size chunking (the non-CDC control group).

use crate::chunker::{assert_full_coverage, Chunk, Chunker};

/// Splits the input into equal-size chunks; the last chunk may be shorter.
#[derive(Clone, Debug)]
pub struct FixedChunker {
    size: usize,
}

impl FixedChunker {
    /// Creates a fixed-size chunker.
    ///
    /// # Panics
    ///
    /// Panics if `size` is zero.
    pub fn new(size: usize) -> Self {
        assert!(size > 0, "fixed chunk size must be greater than zero");
        Self { size }
    }

    /// Configured chunk size.
    pub fn size(&self) -> usize {
        self.size
    }
}

impl Chunker for FixedChunker {
    fn name(&self) -> &'static str {
        "fixed"
    }

    fn params(&self) -> String {
        format!("size={}", self.size)
    }

    fn bounds(&self) -> (usize, usize) {
        (self.size, self.size)
    }

    fn split(&self, data: &[u8]) -> Vec<Chunk> {
        let mut chunks = Vec::with_capacity(data.len().div_ceil(self.size));
        let mut offset = 0;
        while offset < data.len() {
            let len = core::cmp::min(self.size, data.len() - offset);
            chunks.push(Chunk::new(offset, len));
            offset += len;
        }
        assert_full_coverage(data.len(), &chunks);
        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_chunks() {
        let chunker = FixedChunker::new(4);
        let chunks = chunker.split(b"abcdefghij");
        assert_eq!(
            chunks,
            vec![Chunk::new(0, 4), Chunk::new(4, 4), Chunk::new(8, 2)]
        );
    }

    #[test]
    fn empty_input() {
        assert!(FixedChunker::new(4).split(b"").is_empty());
    }
}
