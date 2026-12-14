//! Merge-unit fragmentation on real version pairs.
//!
//! For every old-version chunk (a merge unit), find its content in the new
//! version. If it is split across multiple new chunks, it is fragmented.
//! Three outcomes are tracked separately:
//!
//! - preserved: the exact chunk id exists in the new version,
//! - contained: the content exists inside one new chunk,
//! - fragmented: the content exists but spans multiple new chunks,
//! - lost: the content is not found.
//!
//! `fragmentation_rate` is the fraction of old units that are fragmented;
//! `fragmentation_severity` is the fraction of old bytes in fragmented units.

use std::collections::HashSet;

use crate::chunker::Chunker;
use crate::history::VersionPair;
use crate::store::content_hash;

/// Aggregated fragmentation result.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FragmentationStats {
    /// Old-version chunks evaluated.
    pub units: u64,
    /// Exact chunk-id matches in the new version.
    pub preserved: u64,
    /// Content found inside exactly one new chunk.
    pub contained: u64,
    /// Content split across multiple new chunks.
    pub fragmented: u64,
    /// Content not found in the new version.
    pub lost: u64,
    /// Old-version bytes represented by `units`.
    pub old_bytes: u64,
    /// Bytes in fragmented old units.
    pub fragmented_bytes: u64,
    /// `sum(Fi-1) / sum(max(Fi,1))`, with Fi=0 for lost units.
    pub mf: f64,
}

impl FragmentationStats {
    /// Fragmented units / all units.
    pub fn rate(&self) -> f64 {
        if self.units == 0 {
            0.0
        } else {
            self.fragmented as f64 / self.units as f64
        }
    }

    /// Fragmented bytes / all old bytes.
    pub fn severity(&self) -> f64 {
        if self.old_bytes == 0 {
            0.0
        } else {
            self.fragmented_bytes as f64 / self.old_bytes as f64
        }
    }
}

/// Evaluates fragmentation for one chunker over version pairs.
pub fn evaluate_fragmentation(chunker: &dyn Chunker, pairs: &[VersionPair]) -> FragmentationStats {
    let mut stats = FragmentationStats::default();
    let mut mf_numerator = 0u64;
    let mut mf_denominator = 0u64;

    for pair in pairs {
        let old_chunks = chunker.split(&pair.old);
        let new_chunks = chunker.split(&pair.new);
        let mut new_hashes = HashSet::new();
        for chunk in &new_chunks {
            new_hashes.insert(content_hash(&pair.new[chunk.offset..chunk.end()]));
        }
        let mut new_boundaries: Vec<usize> = new_chunks
            .iter()
            .take(new_chunks.len().saturating_sub(1))
            .map(|chunk| chunk.end())
            .collect();
        new_boundaries.sort_unstable();

        for old_chunk in &old_chunks {
            let bytes = &pair.old[old_chunk.offset..old_chunk.end()];
            stats.units += 1;
            stats.old_bytes += old_chunk.len as u64;

            if new_hashes.contains(&content_hash(bytes)) {
                stats.preserved += 1;
                mf_denominator += 1;
                continue;
            }

            let Some(position) = kmp_find(&pair.new, bytes) else {
                stats.lost += 1;
                mf_denominator += 1;
                continue;
            };
            let end = position + old_chunk.len;
            let inner = new_boundaries
                .iter()
                .filter(|&&boundary| boundary > position && boundary < end)
                .count();
            let regions = 1 + inner;
            mf_numerator += inner as u64;
            mf_denominator += regions as u64;
            if regions == 1 {
                stats.contained += 1;
            } else {
                stats.fragmented += 1;
                stats.fragmented_bytes += old_chunk.len as u64;
            }
        }
    }

    stats.mf = if mf_denominator == 0 {
        0.0
    } else {
        mf_numerator as f64 / mf_denominator as f64
    };
    stats
}

/// Knuth-Morris-Pratt substring search.
fn kmp_find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    let mut prefix = vec![0usize; needle.len()];
    let mut length = 0usize;
    let mut index = 1usize;
    while index < needle.len() {
        if needle[index] == needle[length] {
            length += 1;
            prefix[index] = length;
            index += 1;
        } else if length > 0 {
            length = prefix[length - 1];
        } else {
            prefix[index] = 0;
            index += 1;
        }
    }

    let mut haystack_index = 0usize;
    let mut needle_index = 0usize;
    while haystack_index < haystack.len() {
        if haystack[haystack_index] == needle[needle_index] {
            haystack_index += 1;
            needle_index += 1;
            if needle_index == needle.len() {
                return Some(haystack_index - needle_index);
            }
        } else if needle_index > 0 {
            needle_index = prefix[needle_index - 1];
        } else {
            haystack_index += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::FixedChunker;

    fn pair(old: &[u8], new: &[u8]) -> VersionPair {
        VersionPair {
            id: "t".to_string(),
            path: "file".to_string(),
            old_path: "file".to_string(),
            change: crate::history::ChangeKind::Modify,
            binary: false,
            old: old.to_vec(),
            new: new.to_vec(),
        }
    }

    #[test]
    fn detects_split_units() {
        let old = b"abcdefghijklmnop".to_vec();
        let new = b"xxabcdefghijklmnop".to_vec();
        let chunker = FixedChunker::new(4);
        let stats = evaluate_fragmentation(&chunker, &[pair(&old, &new)]);
        assert!(stats.fragmented > 0);
        assert!(stats.rate() > 0.0);
    }

    #[test]
    fn exact_copy_is_preserved() {
        let data = b"abcdefgh".to_vec();
        let chunker = FixedChunker::new(4);
        let stats = evaluate_fragmentation(&chunker, &[pair(&data, &data)]);
        assert_eq!(stats.preserved, stats.units);
        assert_eq!(stats.rate(), 0.0);
    }

    #[test]
    fn kmp_finds_subslice() {
        assert_eq!(kmp_find(b"abcdef", b"cde"), Some(2));
        assert_eq!(kmp_find(b"abcdef", b"xyz"), None);
    }
}
