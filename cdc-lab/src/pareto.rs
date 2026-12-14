//! Phase 2 Pareto evaluation: storage vs stability vs efficiency.
//!
//! Runs a dedup experiment and a real-history evaluation, combines the axes,
//! and reports the non-dominated set. A weighted score is optional and never
//! applied by default.

use std::collections::BTreeMap;
use std::path::Path;

use crate::calibrate::{calibrate_all, CalibrationOptions};
use crate::chunker::ChunkerSpec;
use crate::dataset::{classify_path, CorpusFile, Scale};
use crate::evaluate::{
    axis_resync, axis_reuse, axis_storage, axis_throughput, evaluate, pareto_front,
    pareto_front_2d, EvaluationPoint, RawPoint, ScoreOptions,
};
use crate::git::head_commit;
use crate::harness::{Experiment, ExperimentConfig};
use crate::history::{evaluate_history, extract_version_pairs, HistoryOptions};
use crate::store::MetadataModel;

/// Builds the standard front set from evaluated points.
pub fn build_fronts(points: &[EvaluationPoint]) -> BTreeMap<String, Vec<usize>> {
    let mut fronts = BTreeMap::new();
    fronts.insert("all_axes".to_string(), pareto_front(points));
    fronts.insert(
        "storage_reuse".to_string(),
        pareto_front_2d(points, axis_storage, axis_reuse),
    );
    fronts.insert(
        "reuse_resync".to_string(),
        pareto_front_2d(points, axis_reuse, axis_resync),
    );
    fronts.insert(
        "storage_throughput".to_string(),
        pareto_front_2d(points, axis_storage, axis_throughput),
    );
    fronts
}

/// Pareto evaluation configuration.
#[derive(Clone, Debug)]
pub struct ParetoConfig {
    /// Master seed.
    pub seed: u64,
    /// Corpus scale label.
    pub scale: Scale,
    /// Algorithms.
    pub chunkers: Vec<ChunkerSpec>,
    /// Dedup corpus.
    pub corpus: Vec<CorpusFile>,
    /// Metadata model.
    pub metadata: MetadataModel,
    /// Include generated mutation workloads in the dedup experiment.
    pub include_variants: bool,
    /// Timing repetitions for the dedup experiment.
    pub repeats: usize,
    /// Repository used for real adjacent-version history.
    pub history_repo: String,
    /// History extraction limits.
    pub history: HistoryOptions,
    /// Optional mean-size calibration target.
    pub match_mean: Option<usize>,
    /// Optional weights (all axes are reported even when unset).
    pub scores: ScoreOptions,
}

/// Deterministic train/evaluation split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CorpusSplit {
    /// Training file count.
    pub train_files: usize,
    /// Evaluation file count.
    pub eval_files: usize,
    /// Training bytes.
    pub train_bytes: u64,
    /// Evaluation bytes.
    pub eval_bytes: u64,
}

/// Completed Pareto evaluation.
#[derive(Clone, Debug)]
pub struct ParetoReport {
    /// Master seed.
    pub seed: u64,
    /// Scale label.
    pub scale: String,
    /// Dedup corpus bytes.
    pub corpus_bytes: u64,
    /// Dedup corpus fingerprint.
    pub corpus_hash: [u8; 32],
    /// Real history pair count.
    pub pair_count: usize,
    /// Repository HEAD at extraction time.
    pub head: Option<String>,
    /// Baseline algorithm for `G_d`.
    pub baseline: String,
    /// Weights actually used (most fields are `None` by default).
    pub scores: ScoreOptions,
    /// Train/evaluation split when models were trained.
    pub split: Option<CorpusSplit>,
    /// Points with derived metrics.
    pub points: Vec<EvaluationPoint>,
    /// Indices of the non-dominated points on all four axes.
    pub pareto: Vec<usize>,
    /// Pairwise Pareto fronts for the requested trade-offs.
    pub fronts: BTreeMap<String, Vec<usize>>,
}

impl ParetoReport {
    /// Runs both experiments and combines their axes.
    pub fn run(config: ParetoConfig) -> Result<Self, String> {
        let mut chunkers = config.chunkers;
        let pairs = extract_version_pairs(Path::new(&config.history_repo), &config.history)?;

        // Mean calibration targets the real changed versions. The dedup
        // corpus has a different file-size distribution, so its achieved mean
        // is reported separately instead of being forced to the same value.
        if let Some(target) = config.match_mean {
            let calibration_corpus: Vec<CorpusFile> = if pairs.is_empty() {
                config.corpus.clone()
            } else {
                pairs
                    .iter()
                    .map(|pair| CorpusFile {
                        id: pair.id.clone(),
                        category: classify_path(Path::new(&pair.path), pair.new.len() as u64),
                        data: pair.new.clone(),
                    })
                    .collect()
            };
            let results = calibrate_all(
                &chunkers,
                &calibration_corpus,
                CalibrationOptions::new(target),
            );
            chunkers = results.iter().map(|result| result.spec).collect();
        }

        let experiment = Experiment::run(ExperimentConfig {
            seed: config.seed,
            scale: config.scale,
            chunkers: chunkers.clone(),
            corpus: config.corpus,
            metadata: config.metadata,
            include_variants: config.include_variants,
            collect_boundaries: false,
            repeats: config.repeats,
        });

        let history = evaluate_history(&config.history_repo, &pairs, &chunkers);
        let history_by_name: BTreeMap<&str, &crate::history::HistoryAlgorithm> = history
            .algorithms
            .iter()
            .map(|algorithm| (algorithm.name.as_str(), algorithm))
            .collect();

        let raw: Vec<RawPoint> = experiment
            .reports
            .iter()
            .map(|report| {
                let history = history_by_name.get(report.name.as_str());
                let reuse_rate = history
                    .map(|algorithm| algorithm.overall.reuse_rate())
                    .unwrap_or(0.0);
                let resync_coverage = history
                    .map(|algorithm| algorithm.overall.resync_coverage())
                    .unwrap_or(0.0);
                let mean_resync_distance = history.and_then(|algorithm| {
                    if algorithm.overall.resync_count == 0 {
                        None
                    } else {
                        Some(algorithm.overall.mean_resync_distance())
                    }
                });
                let history_size = history
                    .map(|algorithm| algorithm.size.clone())
                    .unwrap_or_default();
                let history_mean_chunk = history
                    .map(|algorithm| algorithm.overall.new_mean_chunk())
                    .unwrap_or(0.0);
                RawPoint {
                    algorithm: report.name.clone(),
                    storage_reduction: report.overall.storage_reduction,
                    stored_bytes: report.overall.total_storage_bytes,
                    dedup_mean_chunk: report.overall.size.mean,
                    dedup_size: report.overall.size.clone(),
                    reuse_rate,
                    history_mean_chunk,
                    history_size,
                    resync_coverage,
                    mean_resync_distance,
                    throughput_mib_s: report.throughput_mib_s,
                    timing: report.timing.clone(),
                    dedup_boundary_change: None,
                    history_boundary_change: None,
                    fragmentation: None,
                }
            })
            .collect();

        let points = evaluate(&raw, &config.scores);
        let pareto = pareto_front(&points);
        let fronts = build_fronts(&points);

        let baseline = config.scores.baseline.clone();
        let head = head_commit(Path::new(&config.history_repo));
        Ok(Self {
            seed: config.seed,
            scale: config.scale.as_str().to_string(),
            corpus_bytes: experiment.corpus_bytes,
            corpus_hash: experiment.corpus_hash,
            pair_count: pairs.len(),
            head,
            baseline,
            scores: config.scores,
            split: None,
            points,
            pareto,
            fronts,
        })
    }

    /// Points on the Pareto front.
    pub fn front(&self) -> impl Iterator<Item = &EvaluationPoint> {
        self.pareto.iter().map(|&index| &self.points[index])
    }
}
