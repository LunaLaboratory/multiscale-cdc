//! Metric definitions fixed before the first experiment.

use std::collections::HashSet;

use crate::chunker::Chunk;
use crate::store::MetadataModel;
use crate::workload::Variant;

/// Raw counters accumulated over one or more inputs.
#[derive(Clone, Debug, Default)]
pub struct Counters {
    /// Total input bytes.
    pub input_bytes: u64,
    /// Total input chunks.
    pub input_chunks: u64,
    /// Bytes first stored as unique chunks.
    pub unique_bytes: u64,
    /// Number of unique chunks.
    pub unique_chunks: u64,
    /// Input bytes reused from existing chunks.
    pub reused_bytes: u64,
    /// Number of chunks reused from existing chunks.
    pub reused_chunks: u64,
    /// Chunk lengths, used for the size distribution.
    pub sizes: Vec<usize>,
}

impl Counters {
    /// Records one chunk.
    pub fn record(&mut self, len: usize, is_new: bool) {
        self.input_bytes += len as u64;
        self.input_chunks += 1;
        self.sizes.push(len);
        if is_new {
            self.unique_bytes += len as u64;
            self.unique_chunks += 1;
        } else {
            self.reused_bytes += len as u64;
            self.reused_chunks += 1;
        }
    }

    /// Merges another counter set into this one.
    pub fn merge(&mut self, other: &Counters) {
        self.input_bytes += other.input_bytes;
        self.input_chunks += other.input_chunks;
        self.unique_bytes += other.unique_bytes;
        self.unique_chunks += other.unique_chunks;
        self.reused_bytes += other.reused_bytes;
        self.reused_chunks += other.reused_chunks;
        self.sizes.extend_from_slice(&other.sizes);
    }

    /// Produces a reportable summary.
    pub fn summary(&self, metadata: MetadataModel, min: usize, max: usize) -> DedupSummary {
        let unique_meta = self.unique_chunks * metadata.unique_record_bytes;
        let reference_meta = self.input_chunks * metadata.reference_record_bytes;
        let total_storage = self.unique_bytes + unique_meta + reference_meta;

        DedupSummary {
            input_bytes: self.input_bytes,
            input_chunks: self.input_chunks,
            unique_bytes: self.unique_bytes,
            unique_chunks: self.unique_chunks,
            reused_bytes: self.reused_bytes,
            reused_chunks: self.reused_chunks,
            unique_meta_bytes: unique_meta,
            reference_meta_bytes: reference_meta,
            total_storage_bytes: total_storage,
            storage_reduction: ratio1(self.input_bytes, total_storage),
            reuse_rate: ratio(self.reused_bytes, self.input_bytes),
            chunk_match_rate: ratio(self.reused_chunks, self.input_chunks),
            size: SizeStats::from_sizes(&self.sizes, min, max),
        }
    }
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// `1 - used/input`, guarded for empty inputs.
fn ratio1(input: u64, used: u64) -> f64 {
    if input == 0 {
        0.0
    } else {
        1.0 - used as f64 / input as f64
    }
}

/// Aggregated deduplication metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct DedupSummary {
    /// Total input bytes.
    pub input_bytes: u64,
    /// Total input chunks.
    pub input_chunks: u64,
    /// Unique chunk bytes.
    pub unique_bytes: u64,
    /// Unique chunk count.
    pub unique_chunks: u64,
    /// Reused input bytes.
    pub reused_bytes: u64,
    /// Reused chunk count.
    pub reused_chunks: u64,
    /// Metadata bytes for unique chunks.
    pub unique_meta_bytes: u64,
    /// Metadata bytes for file references.
    pub reference_meta_bytes: u64,
    /// Unique data plus metadata.
    pub total_storage_bytes: u64,
    /// `1 - total_storage / input_bytes`.
    pub storage_reduction: f64,
    /// `reused_bytes / input_bytes`.
    pub reuse_rate: f64,
    /// `reused_chunks / input_chunks`.
    pub chunk_match_rate: f64,
    /// Chunk size distribution.
    pub size: SizeStats,
}

/// Chunk size distribution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SizeStats {
    /// Number of chunks.
    pub count: u64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Smallest chunk.
    pub min: usize,
    /// Largest chunk.
    pub max: usize,
    /// 5th percentile.
    pub p05: usize,
    /// 25th percentile.
    pub p25: usize,
    /// Median.
    pub p50: usize,
    /// 75th percentile.
    pub p75: usize,
    /// 95th percentile.
    pub p95: usize,
    /// 99th percentile.
    pub p99: usize,
    /// Number of chunks at the configured minimum.
    pub at_min: u64,
    /// Number of chunks at the configured maximum.
    pub at_max: u64,
    /// Fraction of chunks at the configured minimum.
    pub at_min_rate: f64,
    /// Fraction of chunks at the configured maximum.
    pub at_max_rate: f64,
}

impl SizeStats {
    /// Computes distribution statistics.
    pub fn from_sizes(sizes: &[usize], min_bound: usize, max_bound: usize) -> Self {
        if sizes.is_empty() {
            return Self::default();
        }
        let mut sorted = sizes.to_vec();
        sorted.sort_unstable();
        let count = sorted.len();
        let sum: u64 = sorted.iter().map(|&v| v as u64).sum();
        let at_min = sorted.iter().filter(|&&v| v == min_bound).count() as u64;
        let at_max = sorted.iter().filter(|&&v| v == max_bound).count() as u64;
        Self {
            count: count as u64,
            mean: sum as f64 / count as f64,
            min: sorted[0],
            max: sorted[count - 1],
            p05: percentile(&sorted, 5),
            p25: percentile(&sorted, 25),
            p50: percentile(&sorted, 50),
            p75: percentile(&sorted, 75),
            p95: percentile(&sorted, 95),
            p99: percentile(&sorted, 99),
            at_min,
            at_max,
            at_min_rate: at_min as f64 / count as f64,
            at_max_rate: at_max as f64 / count as f64,
        }
    }
}

fn percentile(sorted: &[usize], percent: usize) -> usize {
    let rank = (sorted.len() * percent).div_ceil(100);
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// Boundary stability for one mutated variant.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StabilityStats {
    /// Bytes in regions that were not changed.
    pub unchanged_bytes: u64,
    /// Unchanged bytes covered by chunks that match the base file.
    pub reused_unchanged_bytes: u64,
    /// `unchanged_bytes - reused_unchanged_bytes`.
    pub lost_bytes: u64,
    /// Number of chunks in the variant.
    pub chunks: u64,
    /// Chunks whose identifier exists in the base file.
    pub matching_chunks: u64,
    /// Distance from the mutation end to the first matching boundary.
    pub resync_distance: Option<u64>,
}

impl StabilityStats {
    /// Fraction of unchanged bytes recovered by matching chunks.
    pub fn reuse_rate(&self) -> f64 {
        ratio(self.reused_unchanged_bytes, self.unchanged_bytes)
    }
}

/// Aggregated stability over all files for one workload.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StabilityAggregate {
    /// Number of variants.
    pub variants: u64,
    /// Unchanged bytes.
    pub unchanged_bytes: u64,
    /// Reused unchanged bytes.
    pub reused_unchanged_bytes: u64,
    /// Lost unchanged bytes.
    pub lost_bytes: u64,
    /// Variants with a measured resync distance.
    pub resync_count: u64,
    /// Sum of resync distances.
    pub resync_sum: u64,
    /// Maximum resync distance.
    pub resync_max: u64,
    /// Variants with no matching boundary after the mutation.
    pub resync_none: u64,
}

impl StabilityAggregate {
    /// Adds one variant result.
    pub fn add(&mut self, stats: &StabilityStats) {
        self.variants += 1;
        self.unchanged_bytes += stats.unchanged_bytes;
        self.reused_unchanged_bytes += stats.reused_unchanged_bytes;
        self.lost_bytes += stats.lost_bytes;
        match stats.resync_distance {
            Some(distance) => {
                self.resync_count += 1;
                self.resync_sum += distance;
                self.resync_max = self.resync_max.max(distance);
            }
            None => self.resync_none += 1,
        }
    }

    /// Fraction of unchanged bytes recovered.
    pub fn reuse_rate(&self) -> f64 {
        ratio(self.reused_unchanged_bytes, self.unchanged_bytes)
    }

    /// Mean resync distance over variants that resynchronized.
    pub fn mean_resync_distance(&self) -> f64 {
        ratio(self.resync_sum, self.resync_count).max(0.0)
    }
}

/// Computes stability for one variant.
///
/// A chunk is counted as reused only when it lies entirely in an unchanged
/// region and its identifier exists in the base file. The resync distance is
/// measured from `variant.mutation_end` to the first such chunk at or after it.
pub fn compute_stability(
    base_hashes: &HashSet<[u8; 32]>,
    chunks: &[Chunk],
    chunk_hashes: &[[u8; 32]],
    variant: &Variant,
) -> StabilityStats {
    debug_assert_eq!(chunks.len(), chunk_hashes.len());
    let mut stats = StabilityStats {
        unchanged_bytes: variant.unchanged.iter().map(|r| r.len() as u64).sum(),
        chunks: chunks.len() as u64,
        ..StabilityStats::default()
    };

    let mut resync = None;
    for (chunk, hash) in chunks.iter().zip(chunk_hashes) {
        let matching = base_hashes.contains(hash);
        if matching {
            stats.matching_chunks += 1;
        }
        let fully_unchanged = variant
            .unchanged
            .iter()
            .any(|range| range.start <= chunk.offset && chunk.end() <= range.end);
        if matching && fully_unchanged {
            stats.reused_unchanged_bytes += chunk.len as u64;
            if resync.is_none() && chunk.offset >= variant.mutation_end {
                resync = Some((chunk.offset - variant.mutation_end) as u64);
            }
        }
    }

    stats.lost_bytes = stats
        .unchanged_bytes
        .saturating_sub(stats.reused_unchanged_bytes);
    stats.resync_distance = resync;
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_and_summary() {
        let mut counters = Counters::default();
        counters.record(100, true);
        counters.record(100, false);
        let summary = counters.summary(MetadataModel::default(), 100, 100);
        assert_eq!(summary.input_bytes, 200);
        assert_eq!(summary.reused_bytes, 100);
        assert!((summary.reuse_rate - 0.5).abs() < 1e-9);
        assert_eq!(summary.size.p50, 100);
        assert_eq!(summary.size.at_min, 2);
    }

    #[test]
    fn empty_summary_is_zero() {
        let summary = Counters::default().summary(MetadataModel::default(), 1, 2);
        assert_eq!(summary.input_bytes, 0);
        assert_eq!(summary.storage_reduction, 0.0);
    }
}
