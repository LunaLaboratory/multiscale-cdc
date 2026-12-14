//! Phase 2-A: Rabin vs BPE-frequency vs Rabin+BPE vs Rabin+custom.
//!
//! The four tracks are evaluated with the same Phase 2 metric vector. The
//! custom track uses document-frequency merge scoring as a first
//! reuse-potential proxy; it is not the final custom formula.

use std::collections::BTreeMap;
use std::path::Path;

use crate::bpe::{fixed_micro_size, rabin_micro, train_bpe, BpeChunker, BpeScore, MicroBase};
use crate::chunker::{ChunkConfig, Chunker};
use crate::dataset::{CorpusFile, Scale};
use crate::evaluate::{boundary_change_rate, evaluate, pareto_front, RawPoint, ScoreOptions};
use crate::fragmentation::{evaluate_fragmentation, FragmentationStats};
use crate::git::head_commit;
use crate::harness::{Experiment, ExperimentConfig};
use crate::history::{evaluate_history_chunkers, extract_version_pairs, HistoryOptions};
use crate::pareto::{build_fronts, CorpusSplit, ParetoReport};
use crate::rabin::RabinChunker;
use crate::store::MetadataModel;

/// Phase 2-A configuration.
#[derive(Clone, Debug)]
pub struct Phase2Config {
    /// Master seed.
    pub seed: u64,
    /// Scale label.
    pub scale: Scale,
    /// Final chunk bounds.
    pub config: ChunkConfig,
    /// Full corpus before the train/evaluation split.
    pub corpus: Vec<CorpusFile>,
    /// Fraction of files used for BPE training (0..1).
    pub train_ratio: f64,
    /// Metadata model.
    pub metadata: MetadataModel,
    /// Include generated mutation workloads.
    pub include_variants: bool,
    /// Timing repetitions.
    pub repeats: usize,
    /// Repository for real adjacent-version history.
    pub history_repo: String,
    /// History limits.
    pub history: HistoryOptions,
    /// Maximum learned merge rules per BPE model.
    pub max_rules: usize,
    /// Minimum pair count for a merge rule.
    pub min_count: u64,
    /// Optional weights.
    pub scores: ScoreOptions,
}

/// Builds and evaluates the four Phase 2-A tracks.
pub struct Phase2Report;

impl Phase2Report {
    /// Runs Phase 2-A.
    pub fn run(config: Phase2Config) -> Result<ParetoReport, String> {
        let (train_corpus, eval_corpus) = split_corpus(config.corpus, config.train_ratio);
        if train_corpus.is_empty() || eval_corpus.is_empty() {
            return Err("phase2 requires non-empty train and eval splits".to_string());
        }
        let split = CorpusSplit {
            train_files: train_corpus.len(),
            eval_files: eval_corpus.len(),
            train_bytes: train_corpus.iter().map(|file| file.data.len() as u64).sum(),
            eval_bytes: eval_corpus.iter().map(|file| file.data.len() as u64).sum(),
        };

        let micro = rabin_micro(config.config);
        let fixed_size = fixed_micro_size(config.config);

        let frequency_model = train_bpe(
            &train_corpus,
            MicroBase::Fixed { size: fixed_size },
            BpeScore::Frequency,
            config.config.avg,
            config.max_rules,
            config.min_count,
        );
        let rabin_frequency_model = train_bpe(
            &train_corpus,
            MicroBase::Rabin {
                min: micro.min,
                avg: micro.avg,
                max: micro.max,
            },
            BpeScore::Frequency,
            config.config.avg,
            config.max_rules,
            config.min_count,
        );
        let rabin_custom_model = train_bpe(
            &train_corpus,
            MicroBase::Rabin {
                min: micro.min,
                avg: micro.avg,
                max: micro.max,
            },
            BpeScore::DocumentFrequency,
            config.config.avg,
            config.max_rules,
            config.min_count,
        );

        let chunkers: Vec<Box<dyn Chunker>> = vec![
            Box::new(RabinChunker::new(config.config)),
            Box::new(BpeChunker::new(
                frequency_model,
                BpeScore::Frequency,
                config.config,
                "bpe-freq",
            )),
            Box::new(BpeChunker::new(
                rabin_frequency_model,
                BpeScore::Frequency,
                config.config,
                "rabin+bpe-freq",
            )),
            Box::new(BpeChunker::new(
                rabin_custom_model,
                BpeScore::DocumentFrequency,
                config.config,
                "rabin+bpe-doc",
            )),
        ];

        let pairs = extract_version_pairs(Path::new(&config.history_repo), &config.history)?;
        let mut boundary_change: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        if let Some(reference) = chunkers.first() {
            for chunker in &chunkers {
                let dedup = boundary_change_rate(
                    reference.as_ref(),
                    chunker.as_ref(),
                    eval_corpus.iter().map(|file| file.data.as_slice()),
                );
                let history_change = boundary_change_rate(
                    reference.as_ref(),
                    chunker.as_ref(),
                    pairs.iter().map(|pair| pair.new.as_slice()),
                );
                boundary_change.insert(
                    chunker.name().to_string(),
                    (dedup.rate(), history_change.rate()),
                );
            }
        }

        let fragmentation: BTreeMap<String, FragmentationStats> = chunkers
            .iter()
            .map(|chunker| {
                (
                    chunker.name().to_string(),
                    evaluate_fragmentation(chunker.as_ref(), &pairs),
                )
            })
            .collect();

        let experiment = Experiment::run_chunkers_repeated(
            &ExperimentConfig {
                seed: config.seed,
                scale: config.scale,
                chunkers: Vec::new(),
                corpus: eval_corpus,
                metadata: config.metadata,
                include_variants: config.include_variants,
                collect_boundaries: false,
                repeats: 1,
            },
            &chunkers,
            config.repeats,
        );

        let history = evaluate_history_chunkers(&config.history_repo, &pairs, &chunkers);
        let history_by_name: BTreeMap<&str, _> = history
            .algorithms
            .iter()
            .map(|algorithm| (algorithm.name.as_str(), algorithm))
            .collect();

        let raw: Vec<RawPoint> = experiment
            .reports
            .iter()
            .map(|report| {
                let history = history_by_name.get(report.name.as_str());
                RawPoint {
                    algorithm: report.name.clone(),
                    storage_reduction: report.overall.storage_reduction,
                    stored_bytes: report.overall.total_storage_bytes,
                    dedup_mean_chunk: report.overall.size.mean,
                    dedup_size: report.overall.size.clone(),
                    reuse_rate: history
                        .map(|algorithm| algorithm.overall.reuse_rate())
                        .unwrap_or(0.0),
                    history_mean_chunk: history
                        .map(|algorithm| algorithm.overall.new_mean_chunk())
                        .unwrap_or(0.0),
                    history_size: history
                        .map(|algorithm| algorithm.size.clone())
                        .unwrap_or_default(),
                    resync_coverage: history
                        .map(|algorithm| algorithm.overall.resync_coverage())
                        .unwrap_or(0.0),
                    mean_resync_distance: history.and_then(|algorithm| {
                        if algorithm.overall.resync_count == 0 {
                            None
                        } else {
                            Some(algorithm.overall.mean_resync_distance())
                        }
                    }),
                    throughput_mib_s: report.throughput_mib_s,
                    timing: report.timing.clone(),
                    dedup_boundary_change: boundary_change
                        .get(report.name.as_str())
                        .map(|(rate, _)| *rate),
                    history_boundary_change: boundary_change
                        .get(report.name.as_str())
                        .map(|(_, rate)| *rate),
                    fragmentation: fragmentation.get(report.name.as_str()).copied(),
                }
            })
            .collect();

        let points = evaluate(&raw, &config.scores);
        let pareto = pareto_front(&points);
        let fronts = build_fronts(&points);
        let baseline = config.scores.baseline.clone();

        Ok(ParetoReport {
            seed: config.seed,
            scale: config.scale.as_str().to_string(),
            corpus_bytes: experiment.corpus_bytes,
            corpus_hash: experiment.corpus_hash,
            pair_count: pairs.len(),
            head: head_commit(Path::new(&config.history_repo)),
            baseline,
            scores: config.scores,
            split: Some(split),
            points,
            pareto,
            fronts,
        })
    }
}

fn fnv1a(value: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Deterministic split by file id, stable across runs and platforms.
fn split_corpus(corpus: Vec<CorpusFile>, train_ratio: f64) -> (Vec<CorpusFile>, Vec<CorpusFile>) {
    let ratio = train_ratio.clamp(0.0, 1.0);
    let threshold = (ratio * 10_000.0) as u64;
    corpus
        .into_iter()
        .partition(|file| fnv1a(&file.id) % 10_000 < threshold)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::synthetic_corpus;

    #[test]
    fn phase2_tracks_cover_the_corpus() {
        let config = Scale::Tiny.chunk_config();
        let corpus = synthetic_corpus(11, Scale::Tiny);
        let micro = rabin_micro(config);
        let model = train_bpe(
            &corpus,
            MicroBase::Rabin {
                min: micro.min,
                avg: micro.avg,
                max: micro.max,
            },
            BpeScore::Frequency,
            config.avg,
            16,
            2,
        );
        let chunker = BpeChunker::new(model, BpeScore::Frequency, config, "test");
        for file in &corpus {
            let chunks = chunker.split(&file.data);
            crate::chunker::assert_full_coverage(file.data.len(), &chunks);
        }
    }
}
