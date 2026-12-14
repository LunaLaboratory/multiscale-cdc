//! Deduplication store model shared by every chunker.

use std::collections::HashSet;

use hashpotato::blake3;

/// Byte accounting for chunk metadata.
///
/// The defaults model a 32-byte BLAKE3 chunk ID plus a 4-byte length for both
/// the unique-chunk table and each file reference. Experiments may override
/// these values, but every algorithm must use the same model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataModel {
    /// Bytes per unique chunk record (ID + length).
    pub unique_record_bytes: u64,
    /// Bytes per reference in a file manifest (ID + length).
    pub reference_record_bytes: u64,
}

impl Default for MetadataModel {
    fn default() -> Self {
        Self {
            unique_record_bytes: 36,
            reference_record_bytes: 36,
        }
    }
}

/// Computes the BLAKE3 identifier of a chunk.
pub fn content_hash(chunk: &[u8]) -> [u8; 32] {
    blake3::hash(chunk)
}

/// Set of chunk identifiers already stored.
///
/// The key includes the chunk length so that a hypothetical BLAKE3 collision
/// across different lengths cannot merge records. Collisions of equal-length
/// chunks are treated as identical; the 256-bit hash is the collision guard
/// required by the experiment spec.
#[derive(Clone, Debug, Default)]
pub struct DedupStore {
    seen: HashSet<([u8; 32], usize)>,
}

impl DedupStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a chunk and returns `true` if it was not already present.
    pub fn add(&mut self, chunk: &[u8]) -> bool {
        self.add_hashed(content_hash(chunk), chunk.len())
    }

    /// Inserts a precomputed identifier and returns `true` if it was new.
    pub fn add_hashed(&mut self, hash: [u8; 32], len: usize) -> bool {
        self.seen.insert((hash, len))
    }

    /// Number of unique chunk records.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Returns true when nothing has been stored.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_chunks_deduplicate() {
        let mut store = DedupStore::new();
        assert!(store.add(b"abcdef"));
        assert!(!store.add(b"abcdef"));
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn different_lengths_are_distinct() {
        let mut store = DedupStore::new();
        assert!(store.add(b"abc"));
        assert!(store.add(b"abcd"));
        assert_eq!(store.len(), 2);
    }
}
