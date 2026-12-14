//! Phase 2 evaluation primitives: dedup gain, boundary stability, efficiency,
//! and Pareto dominance.
//!
//! Weights are deliberately not fixed. The experiment reports individual axes
//! first; a combined score is computed only when every weight is supplied.

use std::collections::HashSet;

use crate::chunker::Chunker;
use crate::fragmentation::FragmentationStats;
use crate::metrics::SizeStats;
use crate::timing::TimingStats;

/// One algorithm's raw metrics from the dedup and history runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RawPoint {
    /// Algorithm name.
    pub algorithm: String,
    /// Storage reduction from the dedup experiment (0..1).
    pub storage_reduction: f64,
    /// Total stored bytes (unique data + metadata) in the dedup experiment.
    pub stored_bytes: u64,
    /// Mean chunk size in the dedup experiment.
    pub dedup_mean_chunk: f64,
    /// Dedup chunk size distribution.
    pub dedup_size: SizeStats,
    /// Real-change byte reuse `R_c` (0..1).
    pub reuse_rate: f64,
    /// Mean chunk size in the history evaluation.
    pub history_mean_chunk: f64,
    /// History chunk size distribution.
    pub history_size: SizeStats,
    /// Real-change resync coverage `R_r` (0..1).
    pub resync_coverage: f64,
    /// Mean resync distance, when any pair resynchronized.
    pub mean_resync_distance: Option<f64>,
    /// Throughput in MiB/s.
    pub throughput_mib_s: f64,
    /// Repeated timing statistics.
    pub timing: TimingStats,
    /// Boundary change rate versus the reference chunker on the dedup corpus.
    pub dedup_boundary_change: Option<f64>,
    /// Boundary change rate versus the reference chunker on history new versions.
    pub history_boundary_change: Option<f64>,
    /// Merge-unit fragmentation on real version pairs.
    pub fragmentation: Option<FragmentationStats>,
}

/// Boundary counts for a candidate chunker relative to a reference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundaryChange {
    /// Number of reference boundaries.
    pub reference_boundaries: u64,
    /// Number of boundaries in the union of reference and candidate.
    pub union_boundaries: u64,
    /// Symmetric difference size (removed + added).
    pub changed_boundaries: u64,
    /// Number of files evaluated.
    pub files: u64,
}

impl BoundaryChange {
    /// Jaccard distance on boundary sets: `changed / union`.
    ///
    /// Bounded to `0.0..=1.0`; a candidate with many extra boundaries cannot
    /// push the rate above 100%.
    pub fn rate(&self) -> f64 {
        if self.union_boundaries == 0 {
            0.0
        } else {
            self.changed_boundaries as f64 / self.union_boundaries as f64
        }
    }
}

/// Computes boundary change rate against `reference` over a set of files.
///
/// Internal chunk ends are used; the file end is ignored. The rate is the
/// Jaccard distance of the two boundary sets, so it is bounded to 0..1.
pub fn boundary_change_rate<'a, I>(
    reference: &dyn Chunker,
    candidate: &dyn Chunker,
    files: I,
) -> BoundaryChange
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut result = BoundaryChange::default();
    for data in files {
        let mut reference_set = HashSet::new();
        let reference_chunks = reference.split(data);
        for chunk in reference_chunks
            .iter()
            .take(reference_chunks.len().saturating_sub(1))
        {
            reference_set.insert(chunk.end());
        }
        let mut candidate_set = HashSet::new();
        let candidate_chunks = candidate.split(data);
        for chunk in candidate_chunks
            .iter()
            .take(candidate_chunks.len().saturating_sub(1))
        {
            candidate_set.insert(chunk.end());
        }

        let removed = reference_set.difference(&candidate_set).count() as u64;
        let added = candidate_set.difference(&reference_set).count() as u64;
        let union = reference_set.union(&candidate_set).count() as u64;
        result.reference_boundaries += reference_set.len() as u64;
        result.union_boundaries += union;
        result.changed_boundaries += removed + added;
        result.files += 1;
    }
    result
}

/// Optional weighting model for a combined score.
#[derive(Clone, Debug, Default)]
pub struct ScoreOptions {
    /// Reference algorithm for `G_d` (default `fixed`).
    pub baseline: String,
    /// Weight for reuse within `G_s`.
    pub alpha: Option<f64>,
    /// Weight for resync coverage within `G_s`.
    pub beta: Option<f64>,
    /// Normalization coefficient for `G_c` (`T` is seconds per MiB).
    pub lambda: Option<f64>,
    /// Weight for `G_d`.
    pub weight_dedup: Option<f64>,
    /// Weight for `G_s`.
    pub weight_stability: Option<f64>,
    /// Weight for `G_c`.
    pub weight_efficiency: Option<f64>,
}

/// A point with derived metrics and optional scores.
#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationPoint {
    /// Raw metrics.
    pub raw: RawPoint,
    /// `G_d = (D_before - D_after) / D_before`.
    pub dedup_gain: f64,
    /// `G_s = alpha * R_c + beta * R_r`, when weights are supplied.
    pub stability_score: Option<f64>,
    /// `G_c = 1 / (1 + lambda * T)`, when lambda is supplied.
    pub efficiency_score: Option<f64>,
    /// `w_d G_d + w_s G_s + w_c G_c`, when all components are available.
    pub combined_score: Option<f64>,
}

/// Computes `G_d` from stored bytes.
///
/// Positive means the candidate stores less than the baseline.
pub fn dedup_gain(baseline_stored_bytes: u64, candidate_stored_bytes: u64) -> f64 {
    if baseline_stored_bytes == 0 {
        0.0
    } else {
        (baseline_stored_bytes as f64 - candidate_stored_bytes as f64)
            / baseline_stored_bytes as f64
    }
}

/// Computes `G_s = alpha * R_c + beta * R_r`.
pub fn stability_score(reuse_rate: f64, resync_coverage: f64, alpha: f64, beta: f64) -> f64 {
    alpha * reuse_rate + beta * resync_coverage
}

/// Computes `G_c = 1 / (1 + lambda * T)` with `T` in seconds per MiB.
pub fn efficiency_score(throughput_mib_s: f64, lambda: f64) -> f64 {
    if throughput_mib_s <= 0.0 {
        0.0
    } else {
        let seconds_per_mib = 1.0 / throughput_mib_s;
        1.0 / (1.0 + lambda * seconds_per_mib)
    }
}

/// Builds evaluation points and computes the optional scores.
pub fn evaluate(points: &[RawPoint], options: &ScoreOptions) -> Vec<EvaluationPoint> {
    let baseline_bytes = points
        .iter()
        .find(|point| point.algorithm == options.baseline)
        .map(|point| point.stored_bytes)
        .or_else(|| points.first().map(|point| point.stored_bytes))
        .unwrap_or(0);

    points
        .iter()
        .map(|point| {
            let gain = dedup_gain(baseline_bytes, point.stored_bytes);
            let stability = match (options.alpha, options.beta) {
                (Some(alpha), Some(beta)) => Some(stability_score(
                    point.reuse_rate,
                    point.resync_coverage,
                    alpha,
                    beta,
                )),
                _ => None,
            };
            let efficiency = options
                .lambda
                .map(|lambda| efficiency_score(point.throughput_mib_s, lambda));
            let combined = match (
                options.weight_dedup,
                options.weight_stability,
                options.weight_efficiency,
                stability,
                efficiency,
            ) {
                (Some(wd), Some(ws), Some(wc), Some(stability), Some(efficiency)) => {
                    Some(wd * gain + ws * stability + wc * efficiency)
                }
                _ => None,
            };
            EvaluationPoint {
                raw: point.clone(),
                dedup_gain: gain,
                stability_score: stability,
                efficiency_score: efficiency,
                combined_score: combined,
            }
        })
        .collect()
}

/// Storage-reduction axis.
pub fn axis_storage(point: &EvaluationPoint) -> f64 {
    finite(point.raw.storage_reduction)
}

/// Real-change reuse axis.
pub fn axis_reuse(point: &EvaluationPoint) -> f64 {
    finite(point.raw.reuse_rate)
}

/// Resync-coverage axis.
pub fn axis_resync(point: &EvaluationPoint) -> f64 {
    finite(point.raw.resync_coverage)
}

/// Throughput axis.
pub fn axis_throughput(point: &EvaluationPoint) -> f64 {
    finite(point.raw.throughput_mib_s)
}

/// Returns the non-dominated set on two maximized axes.
pub fn pareto_front_2d(
    points: &[EvaluationPoint],
    first: fn(&EvaluationPoint) -> f64,
    second: fn(&EvaluationPoint) -> f64,
) -> Vec<usize> {
    let mut front = Vec::new();
    for (index, candidate) in points.iter().enumerate() {
        let dominated = points.iter().enumerate().any(|(other_index, other)| {
            if other_index == index {
                return false;
            }
            let a1 = finite(first(other));
            let b1 = finite(first(candidate));
            let a2 = finite(second(other));
            let b2 = finite(second(candidate));
            a1 >= b1 && a2 >= b2 && (a1 > b1 || a2 > b2)
        });
        if !dominated {
            front.push(index);
        }
    }
    front
}

/// Returns indices of the non-dominated points on the three deterministic axes:
/// storage reduction, real-change reuse, and resync coverage.
///
/// Throughput is noisy in single-run measurements, so it is used only in the
/// separate `storage_throughput` front. `mean_resync_distance` is reported
/// separately because lower is better.
pub fn pareto_front(points: &[EvaluationPoint]) -> Vec<usize> {
    let mut front = Vec::new();
    for (index, candidate) in points.iter().enumerate() {
        let dominated = points
            .iter()
            .enumerate()
            .any(|(other_index, other)| other_index != index && dominates(other, candidate));
        if !dominated {
            front.push(index);
        }
    }
    front
}

fn dominates(left: &EvaluationPoint, right: &EvaluationPoint) -> bool {
    let axes = [
        (left.raw.storage_reduction, right.raw.storage_reduction),
        (left.raw.reuse_rate, right.raw.reuse_rate),
        (left.raw.resync_coverage, right.raw.resync_coverage),
    ];
    let mut strictly_better = false;
    for (left_value, right_value) in axes {
        let left_value = finite(left_value);
        let right_value = finite(right_value);
        if left_value < right_value {
            return false;
        }
        if left_value > right_value {
            strictly_better = true;
        }
    }
    strictly_better
}

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(name: &str, stored: u64, reuse: f64, resync: f64, throughput: f64) -> RawPoint {
        RawPoint {
            algorithm: name.to_string(),
            storage_reduction: 0.0,
            stored_bytes: stored,
            dedup_mean_chunk: 0.0,
            dedup_size: SizeStats::default(),
            reuse_rate: reuse,
            history_mean_chunk: 0.0,
            history_size: SizeStats::default(),
            resync_coverage: resync,
            mean_resync_distance: None,
            throughput_mib_s: throughput,
            timing: TimingStats::default(),
            dedup_boundary_change: None,
            history_boundary_change: None,
            fragmentation: None,
        }
    }

    #[test]
    fn dedup_gain_is_relative_to_baseline() {
        assert!((dedup_gain(100, 80) - 0.2).abs() < 1e-12);
        assert!((dedup_gain(100, 120) + 0.2).abs() < 1e-12);
        assert_eq!(dedup_gain(0, 10), 0.0);
    }

    #[test]
    fn stability_and_efficiency() {
        assert!((stability_score(0.5, 0.25, 2.0, 4.0) - 2.0).abs() < 1e-12);
        assert!((efficiency_score(2.0, 1.0) - (1.0 / 1.5)).abs() < 1e-12);
        assert_eq!(efficiency_score(0.0, 1.0), 0.0);
    }

    #[test]
    fn pareto_keeps_tradeoffs() {
        let raw = vec![
            point("a", 80, 0.4, 0.1, 100.0),
            point("b", 100, 0.5, 0.2, 90.0),
            point("c", 120, 0.3, 0.05, 50.0),
        ];
        let mut evaluated = evaluate(
            &raw,
            &ScoreOptions {
                baseline: "a".to_string(),
                ..ScoreOptions::default()
            },
        );
        evaluated[0].raw.storage_reduction = 0.20;
        evaluated[1].raw.storage_reduction = 0.10;
        evaluated[2].raw.storage_reduction = 0.05;
        let front = pareto_front(&evaluated);
        assert_eq!(front, vec![0, 1]);
        assert_eq!(evaluated[0].dedup_gain, 0.0);
        assert!((evaluated[1].dedup_gain + 0.25).abs() < 1e-12);

        // On storage + reuse, point c is dominated by b.
        let front_2d = pareto_front_2d(&evaluated, axis_storage, axis_reuse);
        assert_eq!(front_2d, vec![0, 1]);
    }

    #[test]
    fn boundary_change_rate_detects_different_boundaries() {
        use crate::fixed::FixedChunker;
        let reference = FixedChunker::new(4);
        let same = FixedChunker::new(4);
        let different = FixedChunker::new(2);
        let data = [0u8; 8];
        assert_eq!(
            boundary_change_rate(&reference, &same, [data.as_slice()]).rate(),
            0.0
        );
        let change = boundary_change_rate(&reference, &different, [data.as_slice()]);
        assert_eq!(change.reference_boundaries, 1);
        assert!(change.rate() > 0.0);
    }

    #[test]
    fn combined_score_requires_all_weights() {
        let raw = vec![point("a", 100, 0.5, 0.2, 10.0)];
        let evaluated = evaluate(
            &raw,
            &ScoreOptions {
                baseline: "a".to_string(),
                alpha: Some(0.5),
                beta: Some(0.5),
                lambda: Some(1.0),
                weight_dedup: Some(1.0),
                weight_stability: Some(1.0),
                weight_efficiency: Some(1.0),
            },
        );
        assert!(evaluated[0].combined_score.is_some());
        let evaluated = evaluate(
            &raw,
            &ScoreOptions {
                baseline: "a".to_string(),
                alpha: Some(0.5),
                beta: Some(0.5),
                ..ScoreOptions::default()
            },
        );
        assert!(evaluated[0].combined_score.is_none());
    }
}
