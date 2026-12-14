//! Boundary-candidate generation as an independent CDC component.
//!
//! No BPE, no merge rules, no learning. Candidates are positions in the input
//! where a boundary may be placed; a separate selection step chooses the ones
//! nearest the target size under min/max constraints. Two independent
//! generators are implemented: multi-scale rolling fingerprints and local
//! content-transition detection.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};
use crate::history::VersionPair;
use crate::store::content_hash;

/// Policy for choosing a boundary from the candidates near the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Candidate closest to the target offset.
    Nearest,
    /// Nearest candidate before the target.
    Before,
    /// Nearest candidate after the target.
    After,
    /// Among nearby candidates, prefer local fingerprint continuity.
    Fingerprint,
    /// Same candidate set, but fingerprint scores replaced by position hashes.
    FingerprintShuffled,
    /// Local continuity inverted: prefer discontinuity instead of continuity.
    FingerprintInverse,
    /// Local continuity combined with distance from the target.
    FingerprintDistance,
    /// Prefer the candidate nearest the median fingerprint of nearby candidates.
    FingerprintMedian,
    /// Prefer the candidate farthest from that median.
    FingerprintOutlier,
    /// Production B1 rule: prefer local repetition continuity.
    Repetition,
}

impl Selection {
    /// Parses a CLI value.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "nearest" => Some(Self::Nearest),
            "before" => Some(Self::Before),
            "after" => Some(Self::After),
            "fingerprint" => Some(Self::Fingerprint),
            "shuffled" => Some(Self::FingerprintShuffled),
            "inverse" => Some(Self::FingerprintInverse),
            "combined" => Some(Self::FingerprintDistance),
            "median" => Some(Self::FingerprintMedian),
            "outlier" => Some(Self::FingerprintOutlier),
            "repetition" => Some(Self::Repetition),
            _ => None,
        }
    }

    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Before => "before",
            Self::After => "after",
            Self::Fingerprint => "fingerprint",
            Self::FingerprintShuffled => "shuffled",
            Self::FingerprintInverse => "inverse",
            Self::FingerprintDistance => "combined",
            Self::FingerprintMedian => "median",
            Self::FingerprintOutlier => "outlier",
            Self::Repetition => "repetition",
        }
    }

    /// True when the policy scores nearby candidates by fingerprint values.
    pub fn uses_fingerprint(&self) -> bool {
        matches!(
            self,
            Self::Fingerprint
                | Self::FingerprintShuffled
                | Self::FingerprintInverse
                | Self::FingerprintDistance
                | Self::FingerprintMedian
                | Self::FingerprintOutlier
        )
    }
}

/// Production selection rule with an operational rollback override.
///
/// Defaults to [`Selection::Repetition`] (the B1-E freeze). The `CDC_SELECTION`
/// environment variable accepts any name understood by [`Selection::parse`]
/// (for example `fingerprint` for the A0 baseline), so a deployment can roll
/// back without rebuilding.
pub fn production_selection() -> Selection {
    std::env::var("CDC_SELECTION")
        .ok()
        .and_then(|value| Selection::parse(&value))
        .unwrap_or(Selection::Repetition)
}

/// Independent boundary-candidate generator.
#[derive(Clone, Debug)]
pub enum CandidateGenerator {
    /// Rolling fingerprints over several window widths.
    MultiScale {
        /// Window widths in bytes.
        windows: Vec<usize>,
        /// Modulus multiplier; larger values produce fewer candidates.
        modulus_factor: usize,
    },
    /// Changes in local statistics across the stream.
    Transition {
        /// Observation window in bytes.
        window: usize,
        /// Sampling stride in bytes.
        stride: usize,
        /// Sum of quantized feature changes required for a candidate.
        threshold: u64,
        /// Minimum distance between emitted candidates.
        min_gap: usize,
    },
}

impl CandidateGenerator {
    /// Stable report name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::MultiScale { .. } => "multiscale",
            Self::Transition { .. } => "transition",
        }
    }

    /// Parameter label.
    pub fn params(&self) -> String {
        match self {
            Self::MultiScale {
                windows,
                modulus_factor,
            } => {
                format!("windows={:?},modulus_x{}", windows, modulus_factor)
            }
            Self::Transition {
                window,
                stride,
                threshold,
                min_gap,
            } => format!("window={window},stride={stride},threshold={threshold},min_gap={min_gap}"),
        }
    }

    /// Generates candidate boundary offsets for one byte stream.
    pub fn candidates(&self, data: &[u8], avg: usize) -> Vec<usize> {
        match self {
            Self::MultiScale {
                windows,
                modulus_factor,
            } => multiscale_candidates(data, windows, avg, *modulus_factor),
            Self::Transition {
                window,
                stride,
                threshold,
                min_gap,
            } => transition_candidates(data, *window, *stride, *threshold, *min_gap),
        }
    }
}

const ROLLING_PRIME: u64 = 0x9e37_79b1;

/// Candidates produced by one fingerprint window width.
pub fn single_window_candidates(data: &[u8], width: usize, modulus: u64) -> Vec<usize> {
    if width == 0 || data.len() <= width {
        return Vec::new();
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let fast = FastMod::new(modulus);
    let mut hash = 0u64;
    let mut result = BTreeSet::new();
    for index in 0..data.len() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(data[index]));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            if index + 1 >= width && fast.is_zero(hash) {
                result.insert(index + 1);
            }
        }
    }
    result.into_iter().collect()
}

/// Exact replacement for `value % divisor == 0` with a runtime constant
/// divisor. Powers of two use a mask; other divisors use a precomputed
/// multiply-and-shift quotient (Granlund-Montgomery style).
#[derive(Clone, Copy, Debug)]
pub struct FastMod {
    divisor: u64,
    multiplier: u128,
    shift: u32,
    mask: Option<u64>,
}

impl FastMod {
    /// Precomputes the magic constants for `divisor`.
    pub fn new(divisor: u64) -> Self {
        assert!(divisor > 0, "divisor must be positive");
        let mask = if divisor.is_power_of_two() {
            Some(divisor - 1)
        } else {
            None
        };
        let multiplier = if mask.is_some() {
            0
        } else {
            ((1u128 << 64) / divisor as u128) + 1
        };
        Self {
            divisor,
            multiplier,
            shift: 64,
            mask,
        }
    }

    /// The divisor this instance was built for.
    pub fn divisor_u64(&self) -> u64 {
        self.divisor
    }

    /// True when `value` is divisible by the precomputed divisor.
    #[inline(always)]
    pub fn is_zero(&self, value: u64) -> bool {
        if let Some(mask) = self.mask {
            return value & mask == 0;
        }
        let quotient = ((value as u128 * self.multiplier) >> self.shift) as u64;
        value.wrapping_sub(quotient.wrapping_mul(self.divisor)) == 0
    }
}

/// Rolling update and subtraction only; returns a checksum to prevent elision.
pub fn rolling_update_only(data: &[u8], width: usize) -> u64 {
    if width == 0 || data.len() <= width {
        return 0;
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let mut hash = 0u64;
    let mut checksum = 0u64;
    for (index, byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            checksum ^= hash;
        }
    }
    checksum
}

/// Four rolling fingerprints advanced in one byte scan, no candidate storage.
pub fn rolling_interleaved_checksum(data: &[u8], windows: &[usize]) -> u64 {
    if data.is_empty() || windows.is_empty() {
        return 0;
    }
    let powers: Vec<u64> = windows
        .iter()
        .map(|width| {
            let mut power = 1u64;
            for _ in 0..*width {
                power = power.wrapping_mul(ROLLING_PRIME);
            }
            power
        })
        .collect();
    let mut hashes = vec![0u64; windows.len()];
    let mut checksum = 0u64;
    for (index, byte) in data.iter().enumerate() {
        for (slot, hash) in hashes.iter_mut().enumerate() {
            *hash = hash
                .wrapping_mul(ROLLING_PRIME)
                .wrapping_add(u64::from(*byte));
            let width = windows[slot];
            if index >= width {
                *hash =
                    hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(powers[slot]));
                checksum ^= *hash;
            }
        }
    }
    checksum
}

/// Rolling update plus candidate condition, storing into a Vec (no dedup).
pub fn single_window_candidates_vec(data: &[u8], width: usize, modulus: u64) -> Vec<usize> {
    if width == 0 || data.len() <= width {
        return Vec::new();
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let mut hash = 0u64;
    let mut result = Vec::new();
    for (index, byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            if index + 1 >= width && hash % modulus == 0 {
                result.push(index + 1);
            }
        }
    }
    result
}

/// Candidate list using the exact fast-division remainder test.
pub fn single_window_candidates_fastmod(data: &[u8], width: usize, fast: &FastMod) -> Vec<usize> {
    if width == 0 || data.len() <= width {
        return Vec::new();
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let mut hash = 0u64;
    let mut result = Vec::new();
    for (index, byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            if index + 1 >= width && fast.is_zero(hash) {
                result.push(index + 1);
            }
        }
    }
    result
}

/// Rolling loop with the warm-up and steady phases separated, so the
/// `index >= width` check is paid once per window instead of once per byte.
pub fn single_window_candidates_unrolled(data: &[u8], width: usize, modulus: u64) -> Vec<usize> {
    if width == 0 || data.len() <= width {
        return Vec::new();
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let fast = FastMod::new(modulus);
    let mut hash = 0u64;
    for byte in &data[..width] {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
    }
    let mut result = Vec::new();
    for index in width..data.len() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(data[index]));
        hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
        if fast.is_zero(hash) {
            result.push(index + 1);
        }
    }
    result
}

/// Independent per-window streams: each window builds its own Vec, then the
/// streams are merged once. Bit-for-bit identical to the BTreeSet path.
pub fn multiscale_candidates_independent(
    data: &[u8],
    windows: &[usize],
    modulus: u64,
) -> Vec<usize> {
    let fast = FastMod::new(modulus);
    let streams: Vec<Vec<usize>> = windows
        .iter()
        .map(|width| single_window_candidates_fastmod(data, *width, &fast))
        .collect();
    union_btree(&streams)
}

/// Rolling loop with hardware remainder, returning a checksum (no storage).
pub fn rolling_remainder_checksum(data: &[u8], width: usize, modulus: u64) -> u64 {
    if width == 0 || data.len() <= width {
        return 0;
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let mut hash = 0u64;
    let mut checksum = 0u64;
    for (index, byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            checksum ^= if hash % modulus == 0 { 1 } else { 0 };
        }
    }
    checksum
}

/// Rolling loop with fastmod remainder, returning a checksum (no storage).
pub fn fastmod_remainder_checksum(data: &[u8], width: usize, fast: &FastMod) -> u64 {
    if width == 0 || data.len() <= width {
        return 0;
    }
    let mut power = 1u64;
    for _ in 0..width {
        power = power.wrapping_mul(ROLLING_PRIME);
    }
    let mut hash = 0u64;
    let mut checksum = 0u64;
    for (index, byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
        if index >= width {
            hash = hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(power));
            checksum ^= u64::from(fast.is_zero(hash));
        }
    }
    checksum
}

/// Merges per-window candidate lists with a BTreeSet.
pub fn union_btree(lists: &[Vec<usize>]) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for list in lists {
        for position in list {
            set.insert(*position);
        }
    }
    set.into_iter().collect()
}

/// Merges per-window candidate lists by sorting and deduplicating a Vec.
pub fn union_vec_sort(lists: &[Vec<usize>]) -> Vec<usize> {
    let mut merged: Vec<usize> = lists.iter().flat_map(|list| list.iter().copied()).collect();
    merged.sort_unstable();
    merged.dedup();
    merged
}

/// Modulus used for a given window set and target size.
pub fn multiscale_modulus(windows: &[usize], avg: usize, modulus_factor: usize) -> u64 {
    ((avg / windows.len().max(1)).max(64) * modulus_factor.max(1)) as u64
}

/// Exact single-pass equivalent of the per-window candidate loop.
///
/// All window hashes advance together over one byte scan; the resulting set is
/// identical to running `single_window_candidates` once per window and taking
/// the union. Used as the generation path so no behaviour changes.
pub fn multiscale_candidates_optimized(data: &[u8], windows: &[usize], modulus: u64) -> Vec<usize> {
    if data.is_empty() || windows.is_empty() {
        return Vec::new();
    }
    let powers: Vec<u64> = windows
        .iter()
        .map(|width| {
            let mut power = 1u64;
            for _ in 0..*width {
                power = power.wrapping_mul(ROLLING_PRIME);
            }
            power
        })
        .collect();
    let mut hashes = vec![0u64; windows.len()];
    let mut result = Vec::new();
    for (index, byte) in data.iter().enumerate() {
        for (slot, hash) in hashes.iter_mut().enumerate() {
            *hash = hash
                .wrapping_mul(ROLLING_PRIME)
                .wrapping_add(u64::from(*byte));
            let width = windows[slot];
            if index >= width {
                *hash =
                    hash.wrapping_sub((u64::from(data[index - width])).wrapping_mul(powers[slot]));
                if index + 1 >= width && *hash % modulus == 0 {
                    result.push(index + 1);
                }
            }
        }
    }
    result.sort_unstable();
    result.dedup();
    result
}

/// Generates candidates with the production path: one BTreeSet per window,
/// using the exact fast-division remainder test.
pub fn multiscale_candidates(
    data: &[u8],
    windows: &[usize],
    avg: usize,
    modulus_factor: usize,
) -> Vec<usize> {
    // The per-window union path is measurably faster than the single-pass
    // variant on this workload, so it remains the generation path. Both
    // produce bit-for-bit identical candidate sets (unit test).
    let modulus = multiscale_modulus(windows, avg, modulus_factor);
    let mut result = BTreeSet::new();
    for &width in windows {
        for position in single_window_candidates(data, width, modulus) {
            result.insert(position);
        }
    }
    result.into_iter().collect()
}

fn entropy_level(counts: &[u32; 256], total: usize) -> u64 {
    if total == 0 {
        return 0;
    }
    let mut entropy = 0.0f64;
    for count in counts {
        if *count == 0 {
            continue;
        }
        let probability = *count as f64 / total as f64;
        entropy -= probability * probability.log2();
    }
    (entropy / 8.0 * 15.0).clamp(0.0, 15.0) as u64
}

fn local_features(counts: &[u32; 256], total: usize) -> (u64, u64, u64) {
    let entropy = entropy_level(counts, total);
    let zeros = (u64::from(counts[0]) * 15 / total.max(1) as u64).min(15);
    let mut sum = 0u64;
    for (index, count) in counts.iter().enumerate() {
        sum += u64::from(*count) * index as u64;
    }
    let mean = (sum / total.max(1) as u64) * 15 / 255;
    (entropy, zeros, mean.min(15))
}

fn transition_candidates(
    data: &[u8],
    window: usize,
    stride: usize,
    threshold: u64,
    min_gap: usize,
) -> Vec<usize> {
    let stride = stride.max(1);
    if data.len() <= window || window == 0 {
        return Vec::new();
    }
    let mut counts = [0u32; 256];
    for byte in &data[..window] {
        counts[*byte as usize] += 1;
    }
    let mut previous = local_features(&counts, window);
    let mut candidates = Vec::new();
    let mut last = 0usize;
    let mut position = window;
    while position < data.len() {
        let current = local_features(&counts, window);
        let change = current.0.abs_diff(previous.0)
            + current.1.abs_diff(previous.1)
            + current.2.abs_diff(previous.2);
        if change >= threshold && position.saturating_sub(last) >= min_gap {
            candidates.push(position);
            last = position;
        }
        previous = current;
        let end = (position + stride).min(data.len());
        for index in position..end {
            counts[data[index] as usize] += 1;
            if index >= window {
                counts[data[index - window] as usize] -= 1;
            }
        }
        position = end;
    }
    candidates
}

/// Bootstrap confidence interval for a mean.
#[derive(Clone, Copy, Debug, Default)]
pub struct BootstrapInterval {
    /// Point estimate (sample mean).
    pub mean: f64,
    /// 2.5th percentile of resampled means.
    pub lcb: f64,
    /// 97.5th percentile of resampled means.
    pub ucb: f64,
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 * fraction) as usize).min(sorted.len() - 1);
    sorted[index]
}

/// Nonparametric percentile bootstrap over independent samples.
pub fn bootstrap_ci(samples: &[f64], iterations: usize, seed: u64) -> BootstrapInterval {
    if samples.is_empty() {
        return BootstrapInterval::default();
    }
    use crate::rng::Rng;
    let mut rng = Rng::new(seed);
    let mut means = Vec::with_capacity(iterations.max(1));
    for _ in 0..iterations.max(1) {
        let mut sum = 0.0;
        for _ in 0..samples.len() {
            sum += samples[rng.below(samples.len())];
        }
        means.push(sum / samples.len() as f64);
    }
    means.sort_by(f64::total_cmp);
    BootstrapInterval {
        mean: samples.iter().sum::<f64>() / samples.len() as f64,
        lcb: percentile(&means, 0.025),
        ucb: percentile(&means, 0.975),
    }
}

/// Bootstrap that resamples whole clusters, preserving within-cluster pairs.
pub fn bootstrap_cluster_ci(
    samples: &[(String, f64)],
    iterations: usize,
    seed: u64,
) -> BootstrapInterval {
    let mut groups: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (cluster, value) in samples {
        groups.entry(cluster.as_str()).or_default().push(*value);
    }
    if groups.is_empty() {
        return BootstrapInterval::default();
    }
    let keys: Vec<String> = groups.keys().map(|key| key.to_string()).collect();
    use crate::rng::Rng;
    let mut rng = Rng::new(seed);
    let mut means = Vec::with_capacity(iterations.max(1));
    for _ in 0..iterations.max(1) {
        let mut sum = 0.0;
        let mut count = 0usize;
        for _ in 0..keys.len() {
            let key = &keys[rng.below(keys.len())];
            if let Some(values) = groups.get(key.as_str()) {
                for value in values {
                    sum += value;
                    count += 1;
                }
            }
        }
        means.push(if count == 0 { 0.0 } else { sum / count as f64 });
    }
    means.sort_by(f64::total_cmp);
    let all: Vec<f64> = samples.iter().map(|(_, value)| *value).collect();
    BootstrapInterval {
        mean: if all.is_empty() {
            0.0
        } else {
            all.iter().sum::<f64>() / all.len() as f64
        },
        lcb: percentile(&means, 0.025),
        ucb: percentile(&means, 0.975),
    }
}

/// Diagnostic breakdown of resync behaviour on one version pair.
#[derive(Clone, Debug, Default)]
pub struct ResyncDiagnostics {
    /// Mean distance from unmatched new boundaries to the nearest old boundary.
    pub displacement_mean: f64,
    /// Median boundary displacement.
    pub displacement_p50: f64,
    /// 95th-percentile boundary displacement.
    pub displacement_p95: f64,
    /// Bytes from first divergence until K consecutive chunks match again.
    pub sustained_delay: f64,
    /// Whether a sustained resync (K consecutive matches) was found.
    pub has_sustained_resync: bool,
    /// Mean signed offset of order-aligned new boundaries from old ones.
    pub signed_offset_mean: f64,
    /// Mean absolute signed boundary offset.
    pub signed_offset_abs_mean: f64,
    /// Fraction of aligned boundaries that moved earlier in the new version.
    pub offset_negative_ratio: f64,
    /// Fraction of aligned boundaries that moved later in the new version.
    pub offset_positive_ratio: f64,
    /// Mean absolute change of signed offset between adjacent boundaries.
    pub consecutive_change_mean: f64,
    /// Fraction of adjacent offsets that keep the sign and grow in magnitude.
    pub accumulation_ratio: f64,
    /// Mismatched new bytes whose contents were unchanged at the same offsets.
    pub mismatch_boundary_bytes: u64,
    /// Mismatched new bytes whose contents actually changed.
    pub mismatch_content_bytes: u64,
    /// Share of mismatched bytes attributable to boundary shift alone.
    pub mismatch_boundary_ratio: f64,
    /// Fraction of new bytes classified A (same boundary, unchanged content).
    pub class_a_ratio: f64,
    /// Fraction of new bytes classified B (same boundary, changed content).
    pub class_b_ratio: f64,
    /// Fraction of new bytes classified C (different boundary, unchanged content).
    pub class_c_ratio: f64,
    /// Fraction of new bytes classified D (different boundary, changed content).
    pub class_d_ratio: f64,
    /// Fraction of new bytes that differ from the old version bytewise.
    pub changed_byte_ratio: f64,
    /// Number of new chunks touching at least one changed byte.
    pub changed_chunk_count: usize,
    /// Mean byte-range overlap of new chunks with the best old chunk.
    pub boundary_overlap: f64,
    /// Reuse ratio among chunks touching changed bytes.
    pub reuse_near_change: f64,
    /// One minus `reuse_near_change`.
    pub reuse_loss_near_change: f64,
    /// Ratio of new to old boundary density around the divergence.
    pub density_change: f64,
    /// Data-only reuse for this pair.
    pub reuse: f64,
    /// Whether a matching chunk reappeared after divergence.
    pub resynced: bool,
}

fn percentile_u64(sorted: &[u64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 * fraction) as usize).min(sorted.len() - 1);
    sorted[index] as f64
}

/// Diagnoses why resynchronization is weak, without introducing a new score.
pub fn diagnose_resync(chunker: &dyn Chunker, pair: &VersionPair) -> ResyncDiagnostics {
    let old_chunks = chunker.split(&pair.old);
    let new_chunks = chunker.split(&pair.new);
    let old_ends: Vec<usize> = old_chunks.iter().map(|chunk| chunk.end()).collect();
    let new_ends: Vec<usize> = new_chunks.iter().map(|chunk| chunk.end()).collect();
    let old_set: BTreeSet<usize> = old_ends.iter().copied().collect();
    let new_set: BTreeSet<usize> = new_ends.iter().copied().collect();

    let mut displacements = Vec::new();
    for end in new_set.difference(&old_set) {
        let distance = old_ends
            .iter()
            .map(|old| old.abs_diff(*end) as u64)
            .min()
            .unwrap_or(0);
        displacements.push(distance);
    }
    displacements.sort_unstable();

    let old_hashes: BTreeSet<[u8; 32]> = old_chunks
        .iter()
        .map(|chunk| content_hash(&pair.old[chunk.offset..chunk.end()]))
        .collect();
    let matches: Vec<bool> = new_chunks
        .iter()
        .map(|chunk| old_hashes.contains(&content_hash(&pair.new[chunk.offset..chunk.end()])))
        .collect();
    let first_divergence = matches.iter().position(|matched| !matched);
    let mut sustained_delay = 0.0f64;
    let mut has_sustained_resync = false;
    if let Some(divergence) = first_divergence {
        let window = 3usize;
        if let Some(resync) = (divergence..matches.len().saturating_sub(window - 1))
            .find(|start| (0..window).all(|offset| matches[start + offset]))
        {
            let start = new_chunks[divergence].offset;
            let end = new_chunks[resync].end();
            sustained_delay = end.saturating_sub(start) as f64;
            has_sustained_resync = true;
        }
    }

    let divergence_offset = first_divergence
        .map(|index| new_chunks[index].offset)
        .unwrap_or(0);
    let span = 8 * 1024usize;
    let lower = divergence_offset.saturating_sub(span);
    let upper = (divergence_offset + span).min(pair.new.len());
    let old_density = old_ends
        .iter()
        .filter(|end| **end >= lower && **end <= upper)
        .count();
    let new_density = new_ends
        .iter()
        .filter(|end| **end >= lower && **end <= upper)
        .count();
    let density_change = if old_density == 0 {
        1.0
    } else {
        new_density as f64 / old_density as f64
    };

    let reused: u64 = new_chunks
        .iter()
        .zip(&matches)
        .filter(|(_, matched)| **matched)
        .map(|(chunk, _)| chunk.len as u64)
        .sum();

    let aligned = old_ends.len().min(new_ends.len());
    let offsets: Vec<i64> = (0..aligned)
        .map(|index| new_ends[index] as i64 - old_ends[index] as i64)
        .collect();
    let offset_count = offsets.len().max(1) as f64;
    let signed_offset_mean = offsets.iter().sum::<i64>() as f64 / offset_count;
    let signed_offset_abs_mean =
        offsets.iter().map(|offset| offset.abs()).sum::<i64>() as f64 / offset_count;
    let negative = offsets.iter().filter(|offset| **offset < 0).count();
    let positive = offsets.iter().filter(|offset| **offset > 0).count();
    let mut consecutive_total = 0i64;
    let mut accumulations = 0usize;
    for pair_offsets in offsets.windows(2) {
        let previous = pair_offsets[0];
        let current = pair_offsets[1];
        consecutive_total += (current - previous).abs();
        if previous != 0
            && current != 0
            && previous.signum() == current.signum()
            && current.abs() > previous.abs()
        {
            accumulations += 1;
        }
    }
    let consecutive_count = offsets.len().saturating_sub(1).max(1) as f64;

    let mut mismatch_boundary_bytes = 0u64;
    let mut mismatch_content_bytes = 0u64;
    for (chunk, matched) in new_chunks.iter().zip(&matches) {
        if *matched {
            continue;
        }
        let end = chunk.end();
        let unchanged =
            end <= pair.old.len() && pair.new[chunk.offset..end] == pair.old[chunk.offset..end];
        if unchanged {
            mismatch_boundary_bytes += chunk.len as u64;
        } else {
            mismatch_content_bytes += chunk.len as u64;
        }
    }
    let mismatch_total = mismatch_boundary_bytes + mismatch_content_bytes;

    let changed: Vec<bool> = (0..pair.new.len())
        .map(|index| index >= pair.old.len() || pair.old[index] != pair.new[index])
        .collect();
    let mut class_a = 0u64;
    let mut class_b = 0u64;
    let mut class_c = 0u64;
    let mut class_d = 0u64;
    let mut changed_chunk_count = 0usize;
    let mut overlap_total = 0usize;
    let mut near_bytes = 0u64;
    let mut near_reused = 0u64;
    for (index, chunk) in new_chunks.iter().enumerate() {
        let end = chunk.end();
        let aligned =
            (chunk.offset == 0 || old_set.contains(&chunk.offset)) && old_set.contains(&end);
        let touches_change = (chunk.offset..end).any(|position| changed[position]);
        let matched = matches[index];
        if aligned && !touches_change {
            class_a += chunk.len as u64;
        } else if aligned && touches_change {
            class_b += chunk.len as u64;
        } else if !aligned && !touches_change {
            class_c += chunk.len as u64;
        } else {
            class_d += chunk.len as u64;
        }
        if touches_change {
            changed_chunk_count += 1;
            near_bytes += chunk.len as u64;
            if matched {
                near_reused += chunk.len as u64;
            }
        }
        let best_overlap = old_chunks
            .iter()
            .map(|old| {
                let left = chunk.offset.max(old.offset);
                let right = end.min(old.end());
                right.saturating_sub(left)
            })
            .max()
            .unwrap_or(0);
        overlap_total += best_overlap;
    }
    let changed_total = changed.iter().filter(|flag| **flag).count();
    let new_len = pair.new.len().max(1) as f64;
    let reuse_near_change = if near_bytes == 0 {
        1.0
    } else {
        near_reused as f64 / near_bytes as f64
    };

    ResyncDiagnostics {
        class_a_ratio: class_a as f64 / new_len,
        class_b_ratio: class_b as f64 / new_len,
        class_c_ratio: class_c as f64 / new_len,
        class_d_ratio: class_d as f64 / new_len,
        changed_byte_ratio: changed_total as f64 / new_len,
        changed_chunk_count,
        boundary_overlap: overlap_total as f64 / new_len,
        reuse_near_change,
        reuse_loss_near_change: 1.0 - reuse_near_change,
        signed_offset_mean,
        signed_offset_abs_mean,
        offset_negative_ratio: negative as f64 / offset_count,
        offset_positive_ratio: positive as f64 / offset_count,
        consecutive_change_mean: consecutive_total as f64 / consecutive_count,
        accumulation_ratio: if offsets.len() < 2 {
            0.0
        } else {
            accumulations as f64 / (offsets.len() - 1) as f64
        },
        mismatch_boundary_bytes,
        mismatch_content_bytes,
        mismatch_boundary_ratio: if mismatch_total == 0 {
            0.0
        } else {
            mismatch_boundary_bytes as f64 / mismatch_total as f64
        },
        displacement_mean: if displacements.is_empty() {
            0.0
        } else {
            displacements.iter().sum::<u64>() as f64 / displacements.len() as f64
        },
        displacement_p50: percentile_u64(&displacements, 0.5),
        displacement_p95: percentile_u64(&displacements, 0.95),
        sustained_delay,
        has_sustained_resync,
        density_change,
        reuse: if pair.new.is_empty() {
            0.0
        } else {
            reused as f64 / pair.new.len() as f64
        },
        resynced: first_divergence.is_none() || matches.iter().skip(1).any(|matched| *matched),
    }
}

/// One algorithm row in the resync diagnostic report.
#[derive(Clone, Debug)]
pub struct ResyncRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
    /// Mean boundary displacement in bytes.
    pub displacement_mean: f64,
    /// Median boundary displacement.
    pub displacement_p50: f64,
    /// 95th-percentile boundary displacement.
    pub displacement_p95: f64,
    /// Mean sustained resync delay in bytes (zero when no resync).
    pub sustained_delay: f64,
    /// Mean delay among pairs that achieved sustained resync.
    pub sustained_delay_conditional: f64,
    /// Fraction of pairs with sustained resync.
    pub sustained_resync_ratio: f64,
    /// Mean signed boundary offset.
    pub signed_offset_mean: f64,
    /// Mean absolute boundary offset.
    pub signed_offset_abs_mean: f64,
    /// Mean change of signed offset between adjacent boundaries.
    pub consecutive_change_mean: f64,
    /// Fraction of adjacent offsets that keep sign and grow.
    pub accumulation_ratio: f64,
    /// Share of mismatched bytes explained by boundary shift alone.
    pub mismatch_boundary_ratio: f64,
    /// Fraction of new bytes in class A (same boundary, unchanged).
    pub class_a_ratio: f64,
    /// Fraction of new bytes in class B (same boundary, changed).
    pub class_b_ratio: f64,
    /// Fraction of new bytes in class C (different boundary, unchanged).
    pub class_c_ratio: f64,
    /// Fraction of new bytes in class D (different boundary, changed).
    pub class_d_ratio: f64,
    /// Fraction of new bytes that changed.
    pub changed_byte_ratio: f64,
    /// Mean number of chunks touching changed bytes.
    pub changed_chunk_count: f64,
    /// Mean byte-range overlap with the best old chunk.
    pub boundary_overlap: f64,
    /// Reuse loss among chunks touching changed bytes.
    pub reuse_loss_near_change: f64,
    /// Mean boundary density ratio around divergence.
    pub density_change: f64,
}

/// Recovery distances measured on the same change pair.
#[derive(Clone, Debug, Default)]
pub struct RecoveryDiagnostics {
    /// Bytes until the boundary sequence matches again (three aligned ends).
    pub boundary_resync_distance: f64,
    /// Bytes until an identical chunk hash reappears after divergence.
    pub chunk_reuse_distance: f64,
    /// Chunk-reuse distance conditional on a recovered chunk.
    pub chunk_reuse_distance_conditional: f64,
    /// Bytes until exact reused bytes reach half of the pair's reused bytes.
    pub byte_reuse_exact_distance: f64,
    /// Bytes until partially reused bytes reach that same half.
    pub byte_reuse_partial_distance: f64,
    /// Whether boundary alignment recovered.
    pub boundary_resynced: bool,
    /// Whether chunk-hash reuse recovered.
    pub chunk_reuse_recovered: bool,
    /// Boundary recovered while chunk reuse did not.
    pub boundary_only: bool,
    /// Chunk reuse recovered while boundary did not.
    pub reuse_only: bool,
}

fn first_half_distance(flags: &[bool], positions: &[usize], target: f64) -> f64 {
    let total: usize = flags.iter().filter(|flag| **flag).count();
    if total == 0 || positions.len() != flags.len() {
        return 0.0;
    }
    let mut cumulative = 0usize;
    for (index, flag) in flags.iter().enumerate() {
        if *flag {
            cumulative += 1;
        }
        if cumulative as f64 >= target {
            return positions[index] as f64;
        }
    }
    positions.last().copied().unwrap_or(0) as f64
}

/// Compares boundary-level and reuse-level recovery on one pair.
pub fn diagnose_recovery(chunker: &dyn Chunker, pair: &VersionPair) -> RecoveryDiagnostics {
    let old_chunks = chunker.split(&pair.old);
    let new_chunks = chunker.split(&pair.new);
    let old_ends: Vec<usize> = old_chunks.iter().map(|chunk| chunk.end()).collect();
    let new_ends: Vec<usize> = new_chunks.iter().map(|chunk| chunk.end()).collect();
    let old_hashes: HashSet<[u8; 32]> = old_chunks
        .iter()
        .map(|chunk| content_hash(&pair.old[chunk.offset..chunk.end()]))
        .collect();

    let exact_flags: Vec<bool> = new_chunks
        .iter()
        .map(|chunk| old_hashes.contains(&content_hash(&pair.new[chunk.offset..chunk.end()])))
        .collect();
    let partial_flags: Vec<bool> = new_chunks
        .iter()
        .map(|chunk| {
            let end = chunk.end().min(pair.old.len());
            if end <= chunk.offset {
                return false;
            }
            let same = (chunk.offset..end)
                .filter(|index| pair.new[*index] == pair.old[*index])
                .count();
            same * 2 >= chunk.len
        })
        .collect();

    let divergence = exact_flags.iter().position(|flag| !flag).unwrap_or(0);
    let divergence_offset = new_chunks
        .get(divergence)
        .map(|chunk| chunk.offset)
        .unwrap_or(0);

    let mut boundary_resync_distance = 0.0f64;
    let mut boundary_resynced = false;
    let aligned = new_ends.len().min(old_ends.len()).saturating_sub(2);
    for index in divergence.min(aligned)..aligned {
        if (0..3).all(|offset| new_ends[index + offset] == old_ends[index + offset]) {
            boundary_resync_distance = new_ends[index].saturating_sub(divergence_offset) as f64;
            boundary_resynced = true;
            break;
        }
    }
    let mut chunk_reuse_distance = 0.0f64;
    let mut chunk_reuse_recovered = false;
    for index in divergence..exact_flags.len() {
        if exact_flags[index] {
            chunk_reuse_distance = new_chunks[index].end().saturating_sub(divergence_offset) as f64;
            chunk_reuse_recovered = true;
            break;
        }
    }

    let total_reused = exact_flags.iter().filter(|flag| **flag).count();
    let target = total_reused as f64 / 2.0;
    let positions: Vec<usize> = new_chunks.iter().map(|chunk| chunk.end()).collect();
    let byte_reuse_exact_distance = first_half_distance(&exact_flags, &positions, target);
    let byte_reuse_partial_distance = first_half_distance(&partial_flags, &positions, target);

    RecoveryDiagnostics {
        boundary_resync_distance,
        chunk_reuse_distance,
        chunk_reuse_distance_conditional: if chunk_reuse_recovered {
            chunk_reuse_distance
        } else {
            0.0
        },
        byte_reuse_exact_distance,
        byte_reuse_partial_distance,
        boundary_resynced,
        chunk_reuse_recovered,
        boundary_only: boundary_resynced && !chunk_reuse_recovered,
        reuse_only: chunk_reuse_recovered && !boundary_resynced,
    }
}

/// Classifier validation result for one expected pattern.
#[derive(Clone, Debug)]
pub struct ClassifierCheckRow {
    /// Expected pattern name.
    pub expected: String,
    /// Generated cases.
    pub cases: usize,
    /// Correctly classified cases.
    pub correct: usize,
    /// Precision for this class.
    pub precision: f64,
    /// Recall for this class.
    pub recall: f64,
    /// Predicted classes for this expected class.
    pub predicted: Vec<(String, usize)>,
}

/// Full classifier validation report.
#[derive(Clone, Debug)]
pub struct ClassifierCheckReport {
    /// Seed used for generated data.
    pub seed: u64,
    /// All rows.
    pub rows: Vec<ClassifierCheckRow>,
}

/// Per-change-pattern evaluation row.
#[derive(Clone, Debug)]
pub struct PatternRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Change pattern.
    pub pattern: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
    /// Fragmentation rate (not measured in this stratification).
    pub fragmentation_rate: f64,
    /// Share of new bytes in pairs with no measured resync (not unit loss).
    pub no_resync_byte_share: f64,
}

/// Per-category evaluation row.
#[derive(Clone, Debug)]
pub struct CategoryRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// File category.
    pub category: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
}

/// Per-compression-class evaluation row.
#[derive(Clone, Debug)]
pub struct CompressionRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// `compressed` or `uncompressed`.
    pub class: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
}

/// One frozen configuration value with its role and constraints.
#[derive(Clone, Debug)]
pub struct ParamSpec {
    /// Parameter name.
    pub name: String,
    /// Current value as a string.
    pub value: String,
    /// Layer: observation, selection, or constraint.
    pub layer: String,
    /// Role in the algorithm.
    pub role: String,
    /// Allowed range or categorical values.
    pub range: String,
    /// Dependencies on other parameters.
    pub depends_on: String,
}

/// Full frozen-parameter specification.
#[derive(Clone, Debug)]
pub struct ParamsReport {
    /// Format version of this report structure.
    pub schema_version: u32,
    /// Version of the algorithm being described.
    pub algorithm_version: u32,
    /// Configuration label.
    pub config: String,
    /// Whether these are learned weights (always false for the current CDC).
    pub learned_weights: bool,
    /// Attention module present (always false for the current CDC).
    pub attention_module: bool,
    /// All values.
    pub params: Vec<ParamSpec>,
}

/// Per-compression-format evaluation row.
#[derive(Clone, Debug)]
pub struct CompressionFormatRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Format class.
    pub format: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
}

/// Full stratified quality report.
#[derive(Clone, Debug)]
pub struct PatternReport {
    /// Config label.
    pub config: String,
    /// Validation repositories.
    pub validation_repos: Vec<String>,
    /// Test repositories.
    pub test_repos: Vec<String>,
    /// Pattern distribution (pattern, count).
    pub pattern_distribution: Vec<(String, usize)>,
    /// Category distribution (category, count).
    pub category_distribution: Vec<(String, usize)>,
    /// Repository distribution (repo, count).
    pub repo_distribution: Vec<(String, usize)>,
    /// Largest share of pairs from one repository.
    pub max_repo_share: f64,
    /// Total changed bytes across all pairs.
    pub changed_bytes_total: u64,
    /// Number of pairs with at least one changed byte.
    pub changed_pair_count: usize,
    /// Number of byte-identical pairs.
    pub unchanged_pair_count: usize,
    /// Number of pairs whose path indicates compressed data.
    pub compressed_pair_count: usize,
    /// Number of pairs whose path indicates uncompressed data.
    pub uncompressed_pair_count: usize,
    /// Per-pattern rows.
    pub rows: Vec<PatternRow>,
    /// Per-category rows.
    pub categories: Vec<CategoryRow>,
    /// Per-compression rows.
    pub compressions: Vec<CompressionRow>,
    /// Per-compression-format rows.
    pub compression_formats: Vec<CompressionFormatRow>,
}

/// End-to-end stage timing on real version pairs.
#[derive(Clone, Debug)]
pub struct E2ERow {
    /// Stage name.
    pub stage: String,
    /// Milliseconds.
    pub ms: f64,
    /// Share of total measured time.
    pub share: f64,
}

/// Full end-to-end report.
#[derive(Clone, Debug)]
pub struct E2EReport {
    /// Config label.
    pub config: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Input bytes.
    pub bytes: u64,
    /// Input digest.
    pub input_hash: String,
    /// All rows.
    pub rows: Vec<E2ERow>,
}

/// One feature-ablation configuration result.
#[derive(Clone, Debug)]
pub struct AblationRow {
    /// Configuration id.
    pub id: String,
    /// Feature/window description.
    pub config: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
    /// Nanoseconds per candidate evaluation.
    pub ns_per_candidate: f64,
    /// Chunking throughput in MiB/s.
    pub throughput_mib_s: f64,
    /// Paired G_data difference against A0 (same pairs).
    pub delta_vs_a0: f64,
    /// Repository-cluster bootstrap lower bound of the paired difference.
    pub delta_lcb: f64,
    /// Repository-cluster bootstrap upper bound of the paired difference.
    pub delta_ucb: f64,
    /// Metadata-inclusive storage reduction against A0 storage.
    pub g_storage: f64,
    /// Fraction of chunks in the new version that matched an old chunk.
    pub chunk_match_rate: f64,
    /// Smallest observed new chunk size.
    pub chunk_min: usize,
    /// Median new chunk size.
    pub chunk_p50: usize,
    /// 95th percentile new chunk size.
    pub chunk_p95: usize,
    /// Largest observed new chunk size.
    pub chunk_max: usize,
    /// Fraction of new chunks forced at the maximum size.
    pub at_max_rate: f64,
    /// Guard: fraction of pool candidates rejected by the median rule.
    pub guard_rejection_rate: f64,
    /// Guard: fraction of chunks whose repetition-only choice was rejected.
    pub g0_rejected_rate: f64,
    /// Tie-break: fraction of chunks with a tie at the best repetition score.
    pub tie_chunk_rate: f64,
    /// Tie-break: fraction of tie chunks whose choice changed.
    pub tie_changed_rate: f64,
    /// Fraction of chunks whose hybrid choice differs from repetition-only.
    pub boundary_change_rate: f64,
    /// Paired G_data difference against G0 (repetition only).
    pub delta_vs_g0: f64,
    /// Repository-cluster bootstrap lower bound of the G0 difference.
    pub g0_lcb: f64,
    /// Repository-cluster bootstrap upper bound of the G0 difference.
    pub g0_ucb: f64,
}

/// Full feature-ablation report.
#[derive(Clone, Debug)]
pub struct AblationReport {
    /// Candidate generation config.
    pub config: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// All rows.
    pub rows: Vec<AblationRow>,
    /// Mean paired ΔG vs A0 by change pattern: (config id, pattern, count, mean ΔG).
    pub by_change: Vec<(String, String, usize, f64)>,
    /// Mean paired ΔG vs A0 by repository: (config id, repo, count, mean ΔG).
    pub by_repo: Vec<(String, String, usize, f64)>,
    /// Config ids in column order for [`PairDiagRow::rates`].
    pub config_ids: Vec<String>,
    /// Per-pair diagnostics for failure analysis.
    pub by_pair: Vec<PairDiagRow>,
}

/// One pair's diagnostic record.
#[derive(Clone, Debug)]
pub struct PairDiagRow {
    /// Short repository name.
    pub repo: String,
    /// Change kind.
    pub change: String,
    /// Mean entropy feature over the pair's candidates.
    pub mean_entropy: f64,
    /// Mean repetition feature over the pair's candidates.
    pub mean_repetition: f64,
    /// G_data under each config, in [`AblationReport::config_ids`] order.
    pub rates: Vec<f64>,
}

/// One row of the independent-stream scaling benchmark.
#[derive(Clone, Debug)]
pub struct StreamRow {
    /// Number of independent streams.
    pub streams: usize,
    /// Execution mode (`sequential` or `threads`).
    pub mode: String,
    /// Median milliseconds.
    pub median_ms: f64,
    /// 95th-percentile milliseconds.
    pub p95_ms: f64,
    /// Median absolute deviation.
    pub mad_ms: f64,
    /// Throughput in MiB/s.
    pub throughput_mib_s: f64,
    /// Speedup relative to the single-stream baseline.
    pub speedup: f64,
}

/// Full independent-stream scaling report.
#[derive(Clone, Debug)]
pub struct StreamReport {
    /// Config label.
    pub config: String,
    /// Operating system.
    pub os: String,
    /// Architecture.
    pub arch: String,
    /// CPU identifier when available.
    pub cpu: String,
    /// rustc version string.
    pub rustc: String,
    /// Debug or release profile.
    pub profile: String,
    /// BLAKE3 input digest label.
    pub input_hash: String,
    /// Warm-up rounds.
    pub warmup: usize,
    /// Measured rounds.
    pub rounds: usize,
    /// All rows.
    pub rows: Vec<StreamRow>,
}

/// Repeated measurement with median, 95th percentile and MAD.
#[derive(Clone, Debug)]
pub struct BenchRow {
    /// Variant name.
    pub variant: String,
    /// Median milliseconds.
    pub median_ms: f64,
    /// 95th-percentile milliseconds.
    pub p95_ms: f64,
    /// Median absolute deviation in milliseconds.
    pub mad_ms: f64,
}

/// Full interleaved benchmark report with environment provenance.
#[derive(Clone, Debug)]
pub struct BenchReport {
    /// Config label.
    pub config: String,
    /// Benchmark scope (`generation` or `rolling`).
    pub mode: String,
    /// Operating system.
    pub os: String,
    /// Architecture.
    pub arch: String,
    /// CPU identifier when available.
    pub cpu: String,
    /// rustc version string when available.
    pub rustc: String,
    /// Debug or release profile.
    pub profile: String,
    /// BLAKE3 input digest label.
    pub input_hash: String,
    /// Number of warm-up rounds.
    pub warmup: usize,
    /// Number of measured rounds.
    pub rounds: usize,
    /// Per-variant results.
    pub rows: Vec<BenchRow>,
}

/// Median and 95th percentile of repeated timings.
#[derive(Clone, Copy, Debug, Default)]
pub struct MicroStat {
    /// Median milliseconds.
    pub median_ms: f64,
    /// 95th-percentile milliseconds.
    pub p95_ms: f64,
}

/// Fine-grained candidate-generation microbenchmark row.
#[derive(Clone, Debug)]
pub struct MicroRow {
    /// Stage name.
    pub stage: String,
    /// Number of repeated measurements.
    pub iterations: usize,
    /// Timing distribution.
    pub stat: MicroStat,
}

/// Full candidate-generation microbenchmark report.
#[derive(Clone, Debug)]
pub struct MicroReport {
    /// Config label.
    pub config: String,
    /// Input bytes.
    pub bytes: u64,
    /// All rows.
    pub rows: Vec<MicroRow>,
}

/// Per-stage timing for one algorithm over a set of pairs.
#[derive(Clone, Debug, Default)]
pub struct ProfileRow {
    /// Algorithm name.
    pub generator: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Total input bytes.
    pub bytes: u64,
    /// Fingerprint/candidate generation milliseconds (per-window union path).
    pub candidate_ms: f64,
    /// Single-pass candidate generation milliseconds (exact equivalent).
    pub optimized_candidate_ms: f64,
    /// Per-window fingerprint milliseconds.
    pub window_ms: Vec<(usize, f64)>,
    /// Candidate selection milliseconds.
    pub selection_ms: f64,
    /// Chunk-list construction milliseconds.
    pub chunking_ms: f64,
    /// BLAKE3 hashing milliseconds.
    pub hash_ms: f64,
    /// Dedup lookup milliseconds.
    pub dedup_ms: f64,
    /// Metadata accounting milliseconds.
    pub metadata_ms: f64,
}

/// Full profiling report.
#[derive(Clone, Debug)]
pub struct ProfileReport {
    /// Chunk configuration label.
    pub config: String,
    /// Split label.
    pub split: String,
    /// All rows.
    pub rows: Vec<ProfileRow>,
}

/// One row of the practical CDC evaluation.
#[derive(Clone, Debug)]
pub struct FinalRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse (`G_data`).
    pub g_data: f64,
    /// Metadata-inclusive storage reduction versus fixed-size baseline.
    pub g_storage: f64,
    /// Fraction of pairs where chunk reuse recovered.
    pub recovery_probability: f64,
    /// Mean chunk-reuse distance among recovered pairs.
    pub recovery_distance_conditional: f64,
    /// Chunking time in milliseconds.
    pub chunk_ms: u128,
    /// Chunking throughput in MiB/s.
    pub throughput_mib_s: f64,
    /// Process peak working set in KiB during the measurement.
    pub peak_memory_kib: u64,
    /// Unique chunk records after storing the new versions.
    pub unique_chunks: usize,
}

/// Full practical CDC evaluation report.
#[derive(Clone, Debug)]
pub struct FinalReport {
    /// Chunk configuration label.
    pub config: String,
    /// Metadata model label.
    pub metadata: String,
    /// Development validation repositories.
    pub validation_repos: Vec<String>,
    /// Held-out test repositories.
    pub test_repos: Vec<String>,
    /// All rows.
    pub rows: Vec<FinalRow>,
}

/// One row of the recovery-metric comparison.
#[derive(Clone, Debug)]
pub struct RecoveryRow {
    /// Algorithm name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Mean boundary-resync distance.
    pub boundary_resync_distance: f64,
    /// Fraction of pairs where chunk reuse recovered (recovery probability).
    pub chunk_reuse_recovery_probability: f64,
    /// Mean chunk-reuse distance over all pairs (includes non-recovered zeros).
    pub chunk_reuse_distance: f64,
    /// Mean chunk-reuse distance among recovered pairs.
    pub chunk_reuse_distance_conditional: f64,
    /// Mean exact byte-reuse recovery distance.
    pub byte_reuse_exact_distance: f64,
    /// Mean partial byte-reuse recovery distance.
    pub byte_reuse_partial_distance: f64,
    /// Fraction of pairs where boundary recovered but reuse did not.
    pub boundary_only_ratio: f64,
    /// Fraction of pairs where reuse recovered but boundary did not.
    pub reuse_only_ratio: f64,
}

/// Full recovery-metric report.
#[derive(Clone, Debug)]
pub struct RecoveryReport {
    /// Chunk configuration label.
    pub config: String,
    /// Development validation repositories.
    pub validation_repos: Vec<String>,
    /// Held-out test repositories.
    pub test_repos: Vec<String>,
    /// All rows.
    pub rows: Vec<RecoveryRow>,
}

/// One scenario row in the boundary/content control experiment.
#[derive(Clone, Debug)]
pub struct ControlRow {
    /// Scenario label.
    pub scenario: String,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse for the scenario.
    pub reuse: f64,
}

/// Full boundary/content control report.
#[derive(Clone, Debug)]
pub struct ControlReport {
    /// Chunk configuration label.
    pub config: String,
    /// Development validation repositories.
    pub validation_repos: Vec<String>,
    /// Held-out test repositories.
    pub test_repos: Vec<String>,
    /// All rows.
    pub rows: Vec<ControlRow>,
}

/// Full resync diagnostic report.
#[derive(Clone, Debug)]
pub struct ResyncReport {
    /// Chunk configuration label.
    pub config: String,
    /// Development validation repositories.
    pub validation_repos: Vec<String>,
    /// Held-out test repositories.
    pub test_repos: Vec<String>,
    /// All algorithm rows.
    pub rows: Vec<ResyncRow>,
}

/// Descriptive statistics of candidate placement.
#[derive(Clone, Debug, Default)]
pub struct CandidateStats {
    /// Number of candidates.
    pub count: usize,
    /// Candidates per input byte.
    pub density: f64,
    /// Mean gap between candidates.
    pub gap_mean: f64,
    /// Median gap.
    pub gap_p50: f64,
    /// 95th-percentile gap.
    pub gap_p95: f64,
    /// Deviation from a uniform quartile distribution (0 = balanced).
    pub quartile_balance: f64,
}

impl CandidateStats {
    /// Computes statistics for candidate offsets in a stream.
    pub fn from(candidates: &[usize], data_len: usize) -> Self {
        if data_len == 0 {
            return Self::default();
        }
        let mut gaps = Vec::with_capacity(candidates.len() + 1);
        let mut previous = 0usize;
        for &candidate in candidates {
            gaps.push(candidate.saturating_sub(previous));
            previous = candidate;
        }
        gaps.push(data_len.saturating_sub(previous));
        gaps.retain(|gap| *gap > 0);
        gaps.sort_unstable();
        let percentile = |fraction: f64| -> f64 {
            if gaps.is_empty() {
                0.0
            } else {
                let index = ((gaps.len() as f64 * fraction) as usize).min(gaps.len() - 1);
                gaps[index] as f64
            }
        };
        let mut quartiles = [0usize; 4];
        for &candidate in candidates {
            let bucket = (candidate * 4 / data_len).min(3);
            quartiles[bucket] += 1;
        }
        let expected = candidates.len() as f64 / 4.0;
        let balance = if candidates.is_empty() {
            0.0
        } else {
            quartiles
                .iter()
                .map(|count| (*count as f64 - expected).abs() / expected)
                .sum::<f64>()
                / 4.0
        };
        Self {
            count: candidates.len(),
            density: candidates.len() as f64 / data_len as f64,
            gap_mean: if gaps.is_empty() {
                0.0
            } else {
                gaps.iter().sum::<usize>() as f64 / gaps.len() as f64
            },
            gap_p50: percentile(0.5),
            gap_p95: percentile(0.95),
            quartile_balance: balance,
        }
    }
}

/// Deterministic position-only hash used by the shuffled control.
fn shuffled_fingerprint(position: usize) -> u64 {
    let mut value = (position as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value
}

fn window_fingerprint(data: &[u8], start: usize) -> u64 {
    const WINDOW: usize = 32;
    let end = (start + WINDOW).min(data.len());
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in &data[start..end] {
        hash = hash
            .wrapping_mul(ROLLING_PRIME)
            .wrapping_add(u64::from(*byte));
    }
    hash
}

/// Mean distance of selected ends from the nearest target offset.
pub fn target_distance(ends: &[usize], avg: usize) -> f64 {
    if ends.is_empty() || avg == 0 {
        return 0.0;
    }
    let mut start = 0usize;
    let mut total = 0f64;
    for end in ends {
        let target = start + avg;
        total += (*end).abs_diff(target) as f64;
        start = *end;
    }
    total / ends.len() as f64
}

/// Mean normalized trailing-window fingerprint of selected ends.
pub fn selected_fingerprint(data: &[u8], ends: &[usize]) -> f64 {
    if ends.is_empty() {
        return 0.0;
    }
    ends.iter()
        .map(|end| {
            let start = end.saturating_sub(32);
            window_fingerprint(data, start) as f64 / u64::MAX as f64
        })
        .sum::<f64>()
        / ends.len() as f64
}

/// Symmetric difference of two boundary sets, normalized by the larger size.
pub fn boundary_disagreement(left: &[usize], right: &[usize]) -> f64 {
    let a: BTreeSet<usize> = left.iter().copied().collect();
    let b: BTreeSet<usize> = right.iter().copied().collect();
    let denominator = a.len().max(b.len());
    if denominator == 0 {
        0.0
    } else {
        a.symmetric_difference(&b).count() as f64 / denominator as f64
    }
}

/// Mean normalized boundary-position shift between old and new versions.
pub fn boundary_shift(old: &[usize], new: &[usize], old_len: usize, new_len: usize) -> f64 {
    if old.is_empty() || old_len == 0 || new_len == 0 {
        return 0.0;
    }
    let count = old.len().min(new.len());
    (0..count)
        .map(|index| {
            let before = old[index] as f64 / old_len as f64;
            let after = new[index] as f64 / new_len as f64;
            (before - after).abs()
        })
        .sum::<f64>()
        / count as f64
}

/// How raw feature-difference scores are turned into a candidate ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scorer {
    /// Raw bounded difference (the F1–F7 behaviour).
    Raw,
    /// Min-max normalization over candidates inside the current chunk range.
    PairNormalized,
    /// Percentile-rank normalization over candidates inside the current chunk range.
    PairRank,
    /// Z-score normalization over candidates inside the current chunk range.
    PairZScore,
    /// Hamming distance between quantized feature values (a non-monotonic
    /// alternative to the magnitude of the difference).
    HammingBits,
    /// Rank-normalized score where the *largest* discontinuity wins.
    RankMax,
}

impl Scorer {
    /// Stable report label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::PairNormalized => "pair_minmax",
            Self::PairRank => "pair_rank",
            Self::PairZScore => "pair_zscore",
            Self::HammingBits => "hamming_bits",
            Self::RankMax => "rank_max",
        }
    }

    /// Normalization applied before ranking.
    pub fn rank_mode(&self) -> Self {
        match self {
            Self::RankMax => Self::PairRank,
            other => *other,
        }
    }

    /// Whether the highest normalized score is selected.
    pub fn select_max(&self) -> bool {
        *self == Self::RankMax
    }
}

/// Hybrid repetition/fingerprint mode (B1-A.2).
///
/// Fingerprint never becomes the primary score in either mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridMode {
    /// G1: reject candidates whose fingerprint discontinuity is above the
    /// pool median, then pick the best remaining repetition candidate.
    FingerprintGuard,
    /// G2: fingerprint only breaks exact ties in repetition score.
    FingerprintTieBreak,
}

impl HybridMode {
    /// Stable report label.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FingerprintGuard => "g1_guard",
            Self::FingerprintTieBreak => "g2_tiebreak",
        }
    }
}

/// Counters collected while a hybrid selection runs.
#[derive(Clone, Copy, Debug, Default)]
pub struct HybridStats {
    /// Chunks with a non-empty candidate pool.
    pub chunks: usize,
    /// Chunks whose candidate pool was empty (forced boundary).
    pub pool_empty: usize,
    /// Chunks with more than one candidate tied at the best repetition score.
    pub tied_chunks: usize,
    /// Tie chunks where the hybrid choice differs from the repetition-only choice.
    pub tie_changed: usize,
    /// Candidates examined by the guard across all chunks.
    pub guard_pool: usize,
    /// Candidates rejected by the guard median rule.
    pub guard_rejected: usize,
    /// Chunks where the repetition-only choice was rejected by the guard.
    pub g0_rejected: usize,
    /// Chunks where the hybrid choice differs from the repetition-only choice.
    pub changed: usize,
}

/// Configuration for a hybrid selection experiment.
#[derive(Clone, Debug)]
pub struct HybridSelection {
    /// Hybrid mode.
    pub mode: HybridMode,
    /// Half-width of the repetition observation.
    pub repetition_window: usize,
    /// Fingerprint window in bytes (the A0 window is 32).
    pub fingerprint_window: usize,
}

/// Feature-based scoring configuration for boundary selection.
#[derive(Clone, Debug)]
pub struct FeatureSelection {
    /// Feature names to combine.
    pub kinds: Vec<crate::features::FeatureKind>,
    /// Observation windows to use for each feature.
    pub windows: Vec<usize>,
    /// Ranking applied to the raw feature-difference scores.
    pub scorer: Scorer,
}

fn feature_continuity(
    data: &[u8],
    candidate: usize,
    kinds: &[crate::features::FeatureKind],
    windows: &[usize],
) -> u64 {
    let mut score = 0u64;
    for kind in kinds {
        for window in windows {
            let before = candidate.saturating_sub(*window);
            let left = crate::features::feature_value(*kind, data, data, before, *window);
            let right = crate::features::feature_value(*kind, data, data, candidate, *window);
            score += left.abs_diff(right) as u64;
        }
    }
    score
}

/// Fingerprint continuity: popcount of the XOR between the fingerprint before
/// and at the candidate. This is the A0 score.
fn fingerprint_continuity(data: &[u8], candidate: usize, window: usize) -> u64 {
    let before = candidate.saturating_sub(window);
    let left = window_fingerprint(data, before);
    let right = window_fingerprint(data, candidate);
    (left ^ right).count_ones() as u64
}

/// Alternative scorer: Hamming distance between quantized feature values.
///
/// Unlike the magnitude of the difference, bit count is not monotonic in the
/// scalar difference, so it produces a genuinely different candidate ranking.
fn feature_hamming(
    data: &[u8],
    candidate: usize,
    kinds: &[crate::features::FeatureKind],
    windows: &[usize],
) -> u64 {
    let mut score = 0u64;
    for kind in kinds {
        for window in windows {
            let before = candidate.saturating_sub(*window);
            let left = crate::features::feature_value(*kind, data, data, before, *window);
            let right = crate::features::feature_value(*kind, data, data, candidate, *window);
            score += (left ^ right).count_ones() as u64;
        }
    }
    score
}

/// Normalizes raw scores over one chunk's candidate pool.
///
/// The normalization uses only candidates inside the current chunk interval;
/// no data from other pairs or other chunk decisions is used.
fn rank_scores(raw: &[f64], scorer: Scorer) -> Vec<f64> {
    match scorer {
        Scorer::Raw | Scorer::HammingBits => raw.to_vec(),
        Scorer::PairNormalized => {
            let low = raw.iter().copied().fold(f64::INFINITY, f64::min);
            let high = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let span = high - low;
            if span == 0.0 {
                vec![0.0; raw.len()]
            } else {
                raw.iter().map(|value| (value - low) / span).collect()
            }
        }
        Scorer::PairRank | Scorer::RankMax => {
            let mut sorted = raw.to_vec();
            sorted.sort_by(f64::total_cmp);
            let count = sorted.len().max(1);
            raw.iter()
                .map(|value| {
                    let rank = sorted
                        .binary_search_by(|probe| probe.total_cmp(value))
                        .unwrap_or_else(|index| index);
                    rank as f64 / (count - 1).max(1) as f64
                })
                .collect()
        }
        Scorer::PairZScore => {
            let count = raw.len().max(1) as f64;
            let mean = raw.iter().sum::<f64>() / count;
            let variance = raw.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count;
            let deviation = variance.sqrt();
            if deviation == 0.0 {
                vec![0.0; raw.len()]
            } else {
                raw.iter().map(|value| (value - mean) / deviation).collect()
            }
        }
    }
}

/// Chunker that selects from precomputed candidates. No learning is involved.
#[derive(Clone, Debug)]
pub struct CandidateChunker {
    generator: CandidateGenerator,
    selection: Selection,
    config: ChunkConfig,
    feature_selection: Option<FeatureSelection>,
    hybrid: Option<HybridSelection>,
}

impl CandidateChunker {
    /// Creates a chunker for one generator and selection policy.
    ///
    /// `Selection::Repetition` is the adopted B1 production rule: it scores
    /// nearby candidates by repetition continuity over a 256-byte window.
    pub fn new(generator: CandidateGenerator, selection: Selection, config: ChunkConfig) -> Self {
        let feature_selection = (selection == Selection::Repetition).then(|| FeatureSelection {
            kinds: vec![crate::features::FeatureKind::Repetition],
            windows: vec![256],
            scorer: Scorer::Raw,
        });
        Self {
            generator,
            selection,
            config,
            feature_selection,
            hybrid: None,
        }
    }

    /// Creates a chunker whose selection score is a feature combination.
    pub fn with_features(
        generator: CandidateGenerator,
        selection: Selection,
        config: ChunkConfig,
        feature_selection: FeatureSelection,
    ) -> Self {
        Self {
            generator,
            selection,
            config,
            feature_selection: Some(feature_selection),
            hybrid: None,
        }
    }

    /// Creates a chunker with a hybrid repetition/fingerprint rule.
    pub fn with_hybrid(
        generator: CandidateGenerator,
        selection: Selection,
        config: ChunkConfig,
        hybrid: HybridSelection,
    ) -> Self {
        Self {
            generator,
            selection,
            config,
            feature_selection: None,
            hybrid: Some(hybrid),
        }
    }

    /// Candidate offsets for one stream.
    pub fn candidates(&self, data: &[u8]) -> Vec<usize> {
        self.generator.candidates(data, self.config.avg)
    }

    /// Chunk configuration in use.
    pub fn config(&self) -> ChunkConfig {
        self.config
    }

    /// Active selection policy.
    pub fn selection(&self) -> Selection {
        self.selection
    }

    /// Same generator with a different selection policy.
    pub fn with_selection(&self, selection: Selection) -> Self {
        Self {
            generator: self.generator.clone(),
            selection,
            config: self.config,
            feature_selection: self.feature_selection.clone(),
            hybrid: self.hybrid.clone(),
        }
    }

    /// Selects chunk ends from candidates under min/max constraints.
    pub fn chunk_ends(&self, data: &[u8], candidates: &[usize]) -> Vec<usize> {
        self.chunk_ends_inner(data, candidates, None)
    }

    /// Same as [`Self::chunk_ends`], also returning hybrid-selection counters.
    pub fn chunk_ends_stats(&self, data: &[u8], candidates: &[usize]) -> (Vec<usize>, HybridStats) {
        let mut stats = HybridStats::default();
        let ends = self.chunk_ends_inner(data, candidates, Some(&mut stats));
        (ends, stats)
    }

    fn chunk_ends_inner(
        &self,
        data: &[u8],
        candidates: &[usize],
        mut stats: Option<&mut HybridStats>,
    ) -> Vec<usize> {
        let data_len = data.len();
        if data_len == 0 {
            return Vec::new();
        }
        let candidates: BTreeSet<usize> = candidates.iter().copied().collect();
        let mut result = Vec::new();
        let mut start = 0usize;
        while start < data_len {
            let max_end = (start + self.config.max).min(data_len);
            let min_end = (start + self.config.min).min(data_len).max(start + 1);
            let target = (start + self.config.avg).min(data_len);
            let nearby: Vec<usize> = candidates.range(min_end..=max_end).copied().collect();
            let feature_chosen = self.feature_selection.as_ref().and_then(|selection| {
                if nearby.is_empty() {
                    return None;
                }
                let raw: Vec<f64> = nearby
                    .iter()
                    .map(|end| {
                        let value = if selection.scorer == Scorer::HammingBits {
                            feature_hamming(data, *end, &selection.kinds, &selection.windows)
                        } else {
                            feature_continuity(data, *end, &selection.kinds, &selection.windows)
                        };
                        value as f64
                    })
                    .collect();
                let ranked = rank_scores(&raw, selection.scorer.rank_mode());
                let compare =
                    |left_end: &usize, left_score: &f64, right_end: &usize, right_score: &f64| {
                        left_score
                            .total_cmp(right_score)
                            .then_with(|| left_end.cmp(right_end))
                    };
                let chosen = if selection.scorer.select_max() {
                    nearby.iter().zip(ranked).max_by(
                        |(left_end, left_score), (right_end, right_score)| {
                            compare(left_end, left_score, right_end, right_score)
                        },
                    )
                } else {
                    nearby.iter().zip(ranked).min_by(
                        |(left_end, left_score), (right_end, right_score)| {
                            compare(left_end, left_score, right_end, right_score)
                        },
                    )
                };
                chosen.map(|(end, _)| *end)
            });
            let mut hybrid_chosen: Option<usize> = None;
            if let Some(hybrid) = self.hybrid.as_ref() {
                if nearby.is_empty() {
                    if let Some(stats) = stats.as_deref_mut() {
                        stats.pool_empty += 1;
                    }
                } else {
                    let repetition: Vec<(usize, u64)> = nearby
                        .iter()
                        .map(|end| {
                            (
                                *end,
                                feature_continuity(
                                    data,
                                    *end,
                                    &[crate::features::FeatureKind::Repetition],
                                    &[hybrid.repetition_window],
                                ),
                            )
                        })
                        .collect();
                    let fingerprint: Vec<(usize, u64)> = nearby
                        .iter()
                        .map(|end| {
                            (
                                *end,
                                fingerprint_continuity(data, *end, hybrid.fingerprint_window),
                            )
                        })
                        .collect();
                    let best = repetition
                        .iter()
                        .map(|(_, score)| *score)
                        .min()
                        .unwrap_or(0);
                    let tied = repetition
                        .iter()
                        .filter(|(_, score)| *score == best)
                        .count();
                    let g0_choice = repetition
                        .iter()
                        .min_by_key(|(end, score)| (*score, *end))
                        .map(|(end, _)| *end);
                    let mut rejected = 0usize;
                    let mut g0_rejected = false;
                    hybrid_chosen = match hybrid.mode {
                        HybridMode::FingerprintGuard => {
                            let mut values: Vec<u64> =
                                fingerprint.iter().map(|(_, value)| *value).collect();
                            values.sort_unstable();
                            let median = values[values.len() / 2];
                            rejected = fingerprint
                                .iter()
                                .filter(|(_, discontinuity)| *discontinuity > median)
                                .count();
                            g0_rejected = g0_choice
                                .and_then(|choice| {
                                    fingerprint
                                        .iter()
                                        .find(|(end, _)| *end == choice)
                                        .map(|(_, discontinuity)| *discontinuity > median)
                                })
                                .unwrap_or(false);
                            repetition
                                .iter()
                                .zip(&fingerprint)
                                .filter(|(_, (_, discontinuity))| *discontinuity <= median)
                                .min_by_key(|((end, score), (_, discontinuity))| {
                                    (*score, *discontinuity, *end)
                                })
                                .map(|((end, _), _)| *end)
                        }
                        HybridMode::FingerprintTieBreak => repetition
                            .iter()
                            .zip(&fingerprint)
                            .filter(|((_, score), _)| *score == best)
                            .min_by_key(|((end, _), (_, discontinuity))| (*discontinuity, *end))
                            .map(|((end, _), _)| *end),
                    };
                    if let Some(stats) = stats.as_deref_mut() {
                        stats.chunks += 1;
                        stats.guard_pool += fingerprint.len();
                        stats.guard_rejected += rejected;
                        stats.g0_rejected += usize::from(g0_rejected);
                        if tied > 1 {
                            stats.tied_chunks += 1;
                        }
                        if hybrid_chosen != g0_choice {
                            stats.changed += 1;
                            if tied > 1 {
                                stats.tie_changed += 1;
                            }
                        }
                    }
                }
            }
            let chosen = if let Some(end) = hybrid_chosen.or(feature_chosen) {
                Some(end)
            } else {
                match self.selection {
                    Selection::Repetition | Selection::Nearest => nearby
                        .iter()
                        .copied()
                        .min_by_key(|end| ((*end as i64 - target as i64).abs(), *end)),
                    Selection::Before => nearby
                        .iter()
                        .copied()
                        .filter(|end| *end <= target)
                        .max()
                        .or_else(|| nearby.first().copied()),
                    Selection::After => nearby
                        .iter()
                        .copied()
                        .filter(|end| *end >= target)
                        .min()
                        .or_else(|| nearby.last().copied()),
                    Selection::Fingerprint
                    | Selection::FingerprintShuffled
                    | Selection::FingerprintInverse
                    | Selection::FingerprintDistance
                    | Selection::FingerprintMedian
                    | Selection::FingerprintOutlier => {
                        let window = (self.config.avg / 2).max(256);
                        let lower = target.saturating_sub(window).max(min_end);
                        let upper = (target + window).min(max_end);
                        let pool: Vec<usize> = nearby
                            .iter()
                            .copied()
                            .filter(|end| *end >= lower && *end <= upper)
                            .collect();
                        let score = |end: usize| -> u32 {
                            if self.selection == Selection::FingerprintShuffled {
                                (shuffled_fingerprint(end) & 0x3f) as u32
                            } else {
                                let before = end.saturating_sub(32);
                                let left = window_fingerprint(data, before);
                                let right = window_fingerprint(data, end);
                                (left ^ right).count_ones()
                            }
                        };
                        let chosen = match self.selection {
                            Selection::FingerprintMedian | Selection::FingerprintOutlier => {
                                let mut values: Vec<u32> =
                                    pool.iter().map(|end| score(*end)).collect();
                                if values.is_empty() {
                                    None
                                } else {
                                    values.sort_unstable();
                                    let median = values[values.len() / 2];
                                    if self.selection == Selection::FingerprintMedian {
                                        pool.iter()
                                            .copied()
                                            .min_by_key(|end| (score(*end).abs_diff(median), *end))
                                    } else {
                                        pool.iter().copied().min_by_key(|end| {
                                            (u32::MAX - score(*end).abs_diff(median), *end)
                                        })
                                    }
                                }
                            }
                            Selection::FingerprintInverse => pool
                                .iter()
                                .copied()
                                .min_by_key(|end| (32 - score(*end), *end)),
                            Selection::FingerprintDistance => {
                                pool.iter().copied().min_by_key(|end| {
                                    let distance =
                                        (*end).abs_diff(target) * 16 / self.config.avg.max(1);
                                    (distance as u32 + score(*end), *end)
                                })
                            }
                            _ => pool.iter().copied().min_by_key(|end| (score(*end), *end)),
                        };
                        chosen.or_else(|| {
                            nearby
                                .iter()
                                .copied()
                                .min_by_key(|end| ((*end as i64 - target as i64).abs(), *end))
                        })
                    }
                }
            };
            let chosen = chosen.unwrap_or(max_end);
            result.push(chosen);
            start = chosen;
        }
        if result.len() >= 2
            && result[result.len() - 1] - result[result.len() - 2] < self.config.min
        {
            let last = result.len() - 1;
            let merged_start = if last >= 2 { result[last - 2] } else { 0 };
            if result[last] - merged_start <= self.config.max {
                result.remove(last - 1);
            }
        }
        result
    }
}

impl Chunker for CandidateChunker {
    fn name(&self) -> &'static str {
        self.generator.name()
    }

    fn params(&self) -> String {
        self.generator.params()
    }

    fn bounds(&self) -> (usize, usize) {
        (self.config.min, self.config.max)
    }

    fn split(&self, data: &[u8]) -> Vec<Chunk> {
        if data.is_empty() {
            return Vec::new();
        }
        let candidates = self.candidates(data);
        let ends = self.chunk_ends(data, &candidates);
        let mut chunks = Vec::with_capacity(ends.len());
        let mut start = 0usize;
        for end in ends {
            chunks.push(Chunk::new(start, end - start));
            start = end;
        }
        assert_full_coverage(data.len(), &chunks);
        chunks
    }
}

/// One row of the candidate-generator comparison.
#[derive(Clone, Debug)]
pub struct CandidateRow {
    /// Generator name.
    pub generator: String,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse.
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
    /// Fragmentation rate.
    pub fragmentation_rate: f64,
    /// Unit-loss rate.
    pub unit_loss: f64,
    /// Mean candidate density.
    pub density: f64,
    /// Mean gap between candidates.
    pub gap_mean: f64,
    /// Median gap.
    pub gap_p50: f64,
    /// 95th-percentile gap.
    pub gap_p95: f64,
    /// Positional bias of candidates.
    pub quartile_balance: f64,
    /// Mean gap between selected chunk boundaries.
    pub selected_gap_mean: f64,
    /// Median gap between selected chunk boundaries.
    pub selected_gap_p50: f64,
    /// 95th-percentile gap between selected chunk boundaries.
    pub selected_gap_p95: f64,
    /// Positional bias of selected boundaries.
    pub selected_bias: f64,
    /// Mean distance from the nearest target offset.
    pub target_distance: f64,
    /// Mean normalized fingerprint value of selected candidates.
    pub selected_fingerprint: f64,
    /// Boundary disagreement with the alternative selection policy.
    pub disagreement: f64,
    /// Normalized boundary shift between old and new versions.
    pub old_new_shift: f64,
    /// Evaluation milliseconds.
    pub evaluate_ms: u128,
}

/// Paired bootstrap row for one split and resampling unit.
#[derive(Clone, Debug)]
pub struct BootstrapRow {
    /// Split label.
    pub split: String,
    /// Resampling unit (`pair`, `path`, or `repo`).
    pub estimator: String,
    /// Number of clusters (pairs for pair bootstrap).
    pub clusters: usize,
    /// Number of underlying version pairs.
    pub pairs: usize,
    /// Mean paired `G_data` difference.
    pub delta_mean: f64,
    /// 2.5% lower bound of the paired difference.
    pub delta_lcb: f64,
    /// 97.5% upper bound of the paired difference.
    pub delta_ucb: f64,
    /// Candidate aggregate `G_data`.
    pub candidate_g: f64,
    /// Baseline aggregate `G_data`.
    pub baseline_g: f64,
}

/// Full paired-bootstrap report.
#[derive(Clone, Debug)]
pub struct BootstrapReport {
    /// Chunk configuration label.
    pub config: String,
    /// Baseline algorithm name.
    pub baseline: String,
    /// Resample count.
    pub iterations: usize,
    /// Bootstrap seed.
    pub seed: u64,
    /// All rows.
    pub rows: Vec<BootstrapRow>,
}

/// Full candidate-generator report.
#[derive(Clone, Debug)]
pub struct CandidateReport {
    /// Validation repositories.
    pub validation_repos: Vec<String>,
    /// Test repositories.
    pub test_repos: Vec<String>,
    /// Chunk configuration label.
    pub config: String,
    /// Generator parameter labels.
    pub generators: Vec<String>,
    /// All rows.
    pub rows: Vec<CandidateRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        (0..200_000).map(|index| (index % 251) as u8).collect()
    }

    #[test]
    fn chunk_sizes_respect_bounds_except_the_final_chunk() {
        let data = sample();
        let config = ChunkConfig::new(4096, 8192, 65536).unwrap();
        let generator = CandidateGenerator::MultiScale {
            windows: vec![8, 32, 128, 512],
            modulus_factor: 2,
        };
        let chunker = CandidateChunker::new(generator, Selection::Fingerprint, config);
        let chunks = chunker.split(&data);
        assert!(chunks.len() > 1);
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(
                chunk.len >= config.min,
                "interior chunk {} < min",
                chunk.len
            );
            assert!(
                chunk.len <= config.max,
                "interior chunk {} > max",
                chunk.len
            );
        }
        let last = &chunks[chunks.len() - 1];
        assert!(last.len <= config.max, "final chunk {} > max", last.len);
        // A whole file shorter than min is a single, short final chunk.
        let tiny = &data[..5];
        let single = chunker.split(tiny);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].len, 5);
    }

    #[test]
    fn multiscale_candidates_are_increasing_and_in_bounds() {
        let data = sample();
        let generator = CandidateGenerator::MultiScale {
            windows: vec![16, 64, 256],
            modulus_factor: 1,
        };
        let candidates = generator.candidates(&data, 4096);
        assert!(!candidates.is_empty());
        assert!(candidates.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(candidates.iter().all(|position| *position <= data.len()));
    }

    #[test]
    fn fastmod_matches_remainder_on_edge_and_random_inputs() {
        use crate::rng::Rng;
        let divisors = [
            1u64,
            2,
            3,
            4,
            7,
            16,
            63,
            64,
            65,
            100,
            255,
            256,
            257,
            1000,
            1024,
            1 << 20,
            (1 << 20) + 1,
            u64::MAX,
        ];
        let mut rng = Rng::new(99);
        for divisor in divisors {
            let fast = FastMod::new(divisor);
            let mut values = vec![
                0u64,
                1,
                u64::MAX,
                divisor - 1,
                divisor,
                divisor.saturating_add(1),
            ];
            for _ in 0..2000 {
                values.push(rng.next_u64());
            }
            for value in values {
                assert_eq!(
                    fast.is_zero(value),
                    value % divisor == 0,
                    "divisor={divisor} value={value}"
                );
            }
        }
    }

    #[test]
    fn independent_streams_match_current_path() {
        let data: Vec<u8> = (0..50_000).map(|index| (index % 251) as u8).collect();
        let windows = [8usize, 32, 128, 512];
        let modulus = multiscale_modulus(&windows, 8192, 2);
        assert_eq!(
            multiscale_candidates_independent(&data, &windows, modulus),
            multiscale_candidates(&data, &windows, 8192, 2)
        );
    }

    #[test]
    fn unrolled_candidates_match_standard_loop() {
        use crate::rng::Rng;
        let mut rng = Rng::new(123);
        for width in [1usize, 8, 32, 128] {
            let data: Vec<u8> = (0..20_000).map(|_| (rng.below(256)) as u8).collect();
            let modulus = 2048u64;
            assert_eq!(
                single_window_candidates_unrolled(&data, width, modulus),
                single_window_candidates(&data, width, modulus),
                "width {width}"
            );
        }
    }

    #[test]
    fn fastmod_candidates_match_hardware_remainder() {
        let data: Vec<u8> = (0..50_000).map(|index| (index % 251) as u8).collect();
        for (modulus, width) in [(2048u64, 16usize), (1000, 64), (4096, 128)] {
            let fast = FastMod::new(modulus);
            assert_eq!(
                single_window_candidates_fastmod(&data, width, &fast),
                single_window_candidates_vec(&data, width, modulus)
            );
        }
    }

    #[test]
    fn single_pass_candidates_match_per_window_union() {
        use crate::rng::Rng;
        let windows = [8usize, 32, 128, 512];
        let modulus = multiscale_modulus(&windows, 8192, 2);
        let mut rng = Rng::new(77);
        for length in [0usize, 9, 64, 513, 4096, 20_000] {
            let data: Vec<u8> = (0..length).map(|_| (rng.below(256)) as u8).collect();
            let mut expected = BTreeSet::new();
            for width in windows {
                for position in single_window_candidates(&data, width, modulus) {
                    expected.insert(position);
                }
            }
            let expected: Vec<usize> = expected.into_iter().collect();
            let actual = multiscale_candidates_optimized(&data, &windows, modulus);
            assert_eq!(actual, expected, "length {length}");
        }
    }

    #[test]
    fn transition_candidates_respect_min_gap() {
        let data = sample();
        let generator = CandidateGenerator::Transition {
            window: 64,
            stride: 16,
            threshold: 2,
            min_gap: 512,
        };
        let candidates = generator.candidates(&data, 4096);
        assert!(candidates.windows(2).all(|pair| pair[1] - pair[0] >= 512));
    }

    #[test]
    fn chunking_covers_data_and_respects_bounds() {
        let data = sample();
        let config = ChunkConfig::new(512, 4096, 16384).unwrap();
        let chunker = CandidateChunker::new(
            CandidateGenerator::MultiScale {
                windows: vec![16, 64],
                modulus_factor: 1,
            },
            Selection::Nearest,
            config,
        );
        let chunks = chunker.split(&data);
        assert_full_coverage(data.len(), &chunks);
        assert!(chunks.iter().all(|chunk| chunk.len <= config.max));
    }
}
