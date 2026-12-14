//! B1 feature definitions for a future attention layer.
//!
//! Every feature returns a bounded integer in `0..=255`. No floating-point
//! state is exported; computation uses integers and fixed-point scaling so it
//! stays deterministic on binary data.

/// Candidate feature kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FeatureKind {
    /// Local byte entropy of a window.
    Entropy,
    /// Longest repeated run fraction in a window.
    Repetition,
    /// Fraction of bytes changed between old and new versions.
    ChangeDensity,
    /// Prefix/suffix agreement with the old version at the same offsets (P0).
    PrefixSuffix,
    /// P1: matching bytes over the whole window, without /16 collapse.
    PrefixSuffixDirect,
    /// P2a: matching bytes in the leading 8 bytes only.
    PrefixMatch,
    /// P2b: matching bytes in the trailing 8 bytes only.
    SuffixMatch,
    /// P3: log-compressed match length over the whole window.
    PrefixSuffixLog,
    /// Quantized rolling fingerprint of the window tail.
    RollingFingerprint,
}

impl FeatureKind {
    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Entropy => "entropy",
            Self::Repetition => "repetition",
            Self::ChangeDensity => "change_density",
            Self::PrefixSuffix => "prefix_suffix",
            Self::PrefixSuffixDirect => "prefix_direct",
            Self::PrefixMatch => "prefix_match",
            Self::SuffixMatch => "suffix_match",
            Self::PrefixSuffixLog => "prefix_log",
            Self::RollingFingerprint => "rolling_fingerprint",
        }
    }

    /// All features in a stable order.
    pub const ALL: [Self; 9] = [
        Self::Entropy,
        Self::Repetition,
        Self::ChangeDensity,
        Self::PrefixSuffix,
        Self::PrefixSuffixDirect,
        Self::PrefixMatch,
        Self::SuffixMatch,
        Self::PrefixSuffixLog,
        Self::RollingFingerprint,
    ];
}

/// Numeric specification of one feature.
#[derive(Clone, Debug)]
pub struct FeatureSpec {
    /// Feature name.
    pub name: String,
    /// Definition formula.
    pub formula: String,
    /// Minimum output value.
    pub min: i64,
    /// Maximum output value.
    pub max: i64,
    /// Fixed-point quantum (one output unit).
    pub quantum: String,
    /// Saturation rule.
    pub saturation: String,
    /// Needs the old version as well as the new one.
    pub needs_old: bool,
}

/// Specification for all B1 features.
pub fn feature_specs() -> Vec<FeatureSpec> {
    FeatureKind::ALL
        .iter()
        .map(|kind| {
            let (formula, needs_old) = match kind {
                FeatureKind::Entropy => (
                    "floor(-sum(p*log2(p)) * 32) over a byte histogram; entropy in 0..8",
                    false,
                ),
                FeatureKind::Repetition => ("floor(longest_run(window) * 255 / window_len)", false),
                FeatureKind::ChangeDensity => (
                    "floor(changed_bytes(old[i..j], new[i..j]) * 255 / window_len)",
                    true,
                ),
                FeatureKind::PrefixSuffix => {
                    ("floor((matching_first8 + matching_last8) * 255 / 16)", true)
                }
                FeatureKind::PrefixSuffixDirect => {
                    ("floor(matching_bytes(window) * 255 / window_len)", true)
                }
                FeatureKind::PrefixMatch => ("floor(matching_first8 * 255 / 8)", true),
                FeatureKind::SuffixMatch => ("floor(matching_last8 * 255 / 8)", true),
                FeatureKind::PrefixSuffixLog => (
                    "floor(255 * ln(1 + matching_bytes) / ln(1 + window_len))",
                    true,
                ),
                FeatureKind::RollingFingerprint => (
                    "top 8 bits of the polynomial rolling hash ending at the window",
                    false,
                ),
            };
            FeatureSpec {
                name: kind.as_str().to_string(),
                formula: formula.to_string(),
                min: 0,
                max: 255,
                quantum: "1/255 of the normalized feature range".to_string(),
                saturation: "clamp to 0..=255".to_string(),
                needs_old,
            }
        })
        .collect()
}

/// Measured distribution of one feature on real version pairs.
#[derive(Clone, Debug)]
pub struct FeatureProbeRow {
    /// Feature name.
    pub feature: String,
    /// Observed minimum.
    pub min: u8,
    /// Observed median.
    pub p50: u8,
    /// Observed 95th percentile.
    pub p95: u8,
    /// Observed maximum.
    pub max: u8,
    /// Fraction of samples saturated at 255.
    pub saturation_high: f64,
    /// Fraction of samples saturated at 0.
    pub saturation_low: f64,
    /// Number of distinct quantized values actually used.
    pub unique_values: usize,
    /// Interquartile range of quantized values.
    pub iqr: f64,
    /// Histogram counts in 16 equal-width buckets.
    pub histogram: Vec<usize>,
    /// Mean absolute difference between consecutive candidates.
    pub mean_adjacent_diff: f64,
    /// Fraction of distinct raw values collapsed by quantization.
    pub quantization_collision: f64,
}

/// Per-feature, per-window observation row.
#[derive(Clone, Debug)]
pub struct CrossScaleRow {
    /// Feature name.
    pub feature: String,
    /// Observation window.
    pub window: usize,
    /// Distinct quantized values.
    pub unique_values: usize,
    /// Saturation at 255.
    pub saturation_high: f64,
    /// Mean adjacent-candidate difference.
    pub adjacent_diff: f64,
}

/// Cross-scale observation report.
#[derive(Clone, Debug)]
pub struct CrossScaleReport {
    /// Config label.
    pub config: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Observation windows.
    pub windows: Vec<usize>,
    /// Per-window feature rows.
    pub rows: Vec<CrossScaleRow>,
    /// Same feature at different windows: (feature, window_a, window_b, r).
    pub cross_scale: Vec<(String, usize, usize, f64)>,
    /// Conditional information gain between features at one window.
    pub info_gain: Vec<(usize, String, String, f64)>,
}

/// Full feature probe report.
#[derive(Clone, Debug)]
pub struct FeatureProbeReport {
    /// Configuration label.
    pub config: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Observation window.
    pub window: usize,
    /// All rows.
    pub rows: Vec<FeatureProbeRow>,
    /// Pairwise Pearson correlations between features.
    pub correlations: Vec<(String, String, f64)>,
}

const FINGERPRINT_PRIME: u64 = 0x9e37_79b1;

fn clamp255(value: i64) -> u8 {
    value.clamp(0, 255) as u8
}

/// Normalized pre-quantization value in `0.0..=1.0`.
pub fn feature_raw(kind: FeatureKind, old: &[u8], new: &[u8], offset: usize, window: usize) -> f64 {
    let start = offset.saturating_sub(window);
    let end = (offset + window).min(new.len());
    let slice = &new[start..end];
    match kind {
        FeatureKind::Entropy => {
            let mut counts = [0u32; 256];
            for byte in slice {
                counts[*byte as usize] += 1;
            }
            let total = slice.len() as f64;
            let mut entropy = 0.0f64;
            for count in counts {
                if count == 0 {
                    continue;
                }
                let probability = count as f64 / total;
                entropy -= probability * probability.log2();
            }
            (entropy / 8.0).clamp(0.0, 1.0)
        }
        FeatureKind::Repetition => {
            let mut best = 0usize;
            let mut run = 0usize;
            let mut previous = None;
            for byte in slice {
                if previous == Some(*byte) {
                    run += 1;
                } else {
                    run = 1;
                    previous = Some(*byte);
                }
                best = best.max(run);
            }
            (best as f64 / slice.len().max(1) as f64).clamp(0.0, 1.0)
        }
        FeatureKind::ChangeDensity => {
            let mut changed = 0usize;
            for index in start..end {
                if index >= old.len() || old[index] != new[index] {
                    changed += 1;
                }
            }
            (changed as f64 / slice.len().max(1) as f64).clamp(0.0, 1.0)
        }
        FeatureKind::PrefixSuffix => {
            let mut matching = 0usize;
            for &index in &[start, end.saturating_sub(8)] {
                for position in index..(index + 8).min(end) {
                    if position < old.len() && old[position] == new[position] {
                        matching += 1;
                    }
                }
            }
            (matching as f64 / 16.0).clamp(0.0, 1.0)
        }
        FeatureKind::PrefixSuffixDirect
        | FeatureKind::PrefixMatch
        | FeatureKind::SuffixMatch
        | FeatureKind::PrefixSuffixLog => {
            let prefix_end = (start + 8).min(end);
            let suffix_start = end.saturating_sub(8);
            let mut prefix_matching = 0usize;
            for position in start..prefix_end {
                if position < old.len() && old[position] == new[position] {
                    prefix_matching += 1;
                }
            }
            let mut suffix_matching = 0usize;
            for position in suffix_start..end {
                if position < old.len() && old[position] == new[position] {
                    suffix_matching += 1;
                }
            }
            match kind {
                FeatureKind::PrefixMatch => (prefix_matching as f64 / 8.0).clamp(0.0, 1.0),
                FeatureKind::SuffixMatch => (suffix_matching as f64 / 8.0).clamp(0.0, 1.0),
                FeatureKind::PrefixSuffixDirect => {
                    let mut matching = 0usize;
                    for position in start..end {
                        if position < old.len() && old[position] == new[position] {
                            matching += 1;
                        }
                    }
                    (matching as f64 / slice.len().max(1) as f64).clamp(0.0, 1.0)
                }
                FeatureKind::PrefixSuffixLog => {
                    let mut matching = 0usize;
                    for position in start..end {
                        if position < old.len() && old[position] == new[position] {
                            matching += 1;
                        }
                    }
                    let denominator = (1.0 + slice.len().max(1) as f64).ln();
                    ((1.0 + matching as f64).ln() / denominator).clamp(0.0, 1.0)
                }
                _ => unreachable!(),
            }
        }
        FeatureKind::RollingFingerprint => {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for byte in slice {
                hash = hash
                    .wrapping_mul(FINGERPRINT_PRIME)
                    .wrapping_add(u64::from(*byte));
            }
            ((hash >> 56) as f64) / 255.0
        }
    }
}

/// Quantized bounded value derived from the normalized raw value.
pub fn feature_value(
    kind: FeatureKind,
    old: &[u8],
    new: &[u8],
    offset: usize,
    window: usize,
) -> u8 {
    let raw = feature_raw(kind, old, new, offset, window);
    clamp255((raw * 255.0) as i64)
}

/// Conditional information gain `I(X;Y) = H(Y) - H(Y|X)` in bits.
///
/// Computed from the empirical joint histogram of two quantized features.
pub fn conditional_information_gain(x: &[u8], y: &[u8]) -> f64 {
    let count = x.len().min(y.len());
    if count == 0 {
        return 0.0;
    }
    let mut joint = vec![0u32; 256 * 256];
    let mut marginal_y = [0u32; 256];
    for index in 0..count {
        let xi = x[index] as usize;
        let yi = y[index] as usize;
        joint[xi * 256 + yi] += 1;
        marginal_y[yi] += 1;
    }
    let total = count as f64;
    let mut entropy_y = 0.0f64;
    for &value in &marginal_y {
        if value == 0 {
            continue;
        }
        let probability = value as f64 / total;
        entropy_y -= probability * probability.log2();
    }
    let mut conditional = 0.0f64;
    for xi in 0..256 {
        let row_total: u32 = (0..256).map(|yi| joint[xi * 256 + yi]).sum();
        if row_total == 0 {
            continue;
        }
        let row_probability = row_total as f64 / total;
        for yi in 0..256 {
            let value = joint[xi * 256 + yi];
            if value == 0 {
                continue;
            }
            let probability = value as f64 / row_total as f64;
            conditional += row_probability * probability * probability.log2();
        }
    }
    (entropy_y + conditional).max(0.0)
}

/// N1: affine rescale from an observed range to the full 0..255 range.
pub fn linear_rescale(value: u8, low: u8, high: u8) -> u8 {
    if high <= low {
        return value;
    }
    let numerator = (value as i32 - low as i32) * 255;
    clamp255((numerator / (high as i32 - low as i32)) as i64)
}

/// N3: invert the meaning of a feature value.
pub fn inverse(value: u8) -> u8 {
    255 - value
}

/// N4: logarithmic compression of a bounded feature value.
pub fn log_compress(value: u8) -> u8 {
    clamp255(((255.0 * (1.0 + value as f64).ln()) / 256.0_f64.ln()) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_are_bounded_and_invert_is_exact() {
        assert_eq!(linear_rescale(37, 37, 186), 0);
        assert_eq!(linear_rescale(186, 37, 186), 255);
        assert_eq!(linear_rescale(100, 0, 255), 100);
        assert_eq!(inverse(0), 255);
        assert_eq!(inverse(255), 0);
        assert_eq!(inverse(inverse(123)), 123);
        assert!(log_compress(0) < log_compress(128));
        assert!(log_compress(128) < log_compress(255));
    }

    #[test]
    fn features_are_bounded_and_deterministic() {
        let old: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();
        let new = old.clone();
        for kind in FeatureKind::ALL {
            let spec = feature_specs()
                .into_iter()
                .find(|item| item.name == kind.as_str())
                .unwrap();
            assert_eq!(spec.min, 0);
            assert_eq!(spec.max, 255);
            for offset in [0usize, 64, 2048] {
                let value = feature_value(kind, &old, &new, offset, 256);
                let again = feature_value(kind, &old, &new, offset, 256);
                assert_eq!(value, again);
                assert!((value as i64) <= spec.max);
            }
        }
    }
}
