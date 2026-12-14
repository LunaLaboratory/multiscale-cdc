//! Chunk-size sweep: fixed-size / matched-average CDC across a size list.
//!
//! The sweep answers "where in 32 KiB .. 4 MiB is the deduplication optimum?"
//! before the research algorithm's average chunk size is fixed. It runs one
//! full [`Experiment`] per size with the same corpus and seeds.

use std::collections::BTreeMap;

use crate::chunker::{ChunkConfig, ChunkerSpec};
use crate::dataset::Scale;
use crate::harness::{Experiment, ExperimentConfig, ManifestEntry};
use crate::metrics::{DedupSummary, StabilityAggregate};
use crate::store::MetadataModel;

/// Initial research minimum and maximum from the specification.
pub const RESEARCH_MIN: usize = 32 * 1024;
/// Initial research maximum from the specification.
pub const RESEARCH_MAX: usize = 4 * 1024 * 1024;

/// Algorithms that can be swept across target sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepAlgorithm {
    /// Fixed-size control group.
    Fixed,
    /// Rabin fingerprint CDC with `avg = size`.
    Rabin,
    /// Gear CDC with `avg = size`.
    Gear,
    /// FastCDC with `avg = size`.
    FastCdc,
}

impl SweepAlgorithm {
    /// Parses a CLI name.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "fixed" => Some(SweepAlgorithm::Fixed),
            "rabin" => Some(SweepAlgorithm::Rabin),
            "gear" => Some(SweepAlgorithm::Gear),
            "fastcdc" => Some(SweepAlgorithm::FastCdc),
            _ => None,
        }
    }

    /// Stable report name.
    pub fn name(&self) -> &'static str {
        match self {
            SweepAlgorithm::Fixed => "fixed",
            SweepAlgorithm::Rabin => "rabin",
            SweepAlgorithm::Gear => "gear",
            SweepAlgorithm::FastCdc => "fastcdc",
        }
    }

    /// Builds the chunker for a target size.
    ///
    /// CDC sweeps scale the minimum and maximum with the target while keeping
    /// the research bounds where possible:
    /// `min = max(32 KiB, size / 4)`, `max = min(4 MiB, size * 4)`.
    pub fn spec(&self, size: usize) -> Result<ChunkerSpec, String> {
        if size == 0 {
            return Err("sweep size must be greater than zero".to_string());
        }
        match self {
            SweepAlgorithm::Fixed => Ok(ChunkerSpec::Fixed { size }),
            _ => {
                let min = (size / 4).max(RESEARCH_MIN).min(size);
                let max = (size.saturating_mul(4)).min(RESEARCH_MAX).max(size);
                let config = ChunkConfig::new(min, size, max)?;
                Ok(match self {
                    SweepAlgorithm::Rabin => ChunkerSpec::Rabin(config),
                    SweepAlgorithm::Gear => ChunkerSpec::Gear(config),
                    SweepAlgorithm::FastCdc => ChunkerSpec::FastCdc(config),
                    SweepAlgorithm::Fixed => unreachable!(),
                })
            }
        }
    }
}

/// Sweep configuration.
#[derive(Clone, Debug)]
pub struct SweepConfig {
    /// Master seed.
    pub seed: u64,
    /// Corpus scale label.
    pub scale: Scale,
    /// Target chunk sizes in bytes.
    pub sizes: Vec<usize>,
    /// Algorithms to sweep.
    pub algorithms: Vec<SweepAlgorithm>,
    /// Base corpus.
    pub corpus: Vec<crate::dataset::CorpusFile>,
    /// Metadata model.
    pub metadata: MetadataModel,
    /// Generate mutation variants and stability metrics.
    pub include_variants: bool,
}

/// One row of the sweep.
#[derive(Clone, Debug)]
pub struct SweepRow {
    /// Target size in bytes.
    pub size: usize,
    /// Algorithm name.
    pub algorithm: String,
    /// Configured minimum chunk size.
    pub min: usize,
    /// Configured maximum chunk size.
    pub max: usize,
    /// Aggregate dedup metrics.
    pub overall: DedupSummary,
    /// Per-category dedup metrics.
    pub categories: BTreeMap<String, DedupSummary>,
    /// Workload stability aggregates.
    pub workloads: BTreeMap<String, StabilityAggregate>,
    /// Wall-clock runtime (informational).
    pub elapsed_ms: u64,
    /// Input MiB per second (informational).
    pub throughput_mib_s: f64,
}

/// Completed sweep.
#[derive(Clone, Debug)]
pub struct SweepReport {
    /// Master seed.
    pub seed: u64,
    /// Scale label.
    pub scale: String,
    /// Sorted, deduplicated sizes actually run.
    pub sizes: Vec<usize>,
    /// Corpus manifest.
    pub manifest: Vec<ManifestEntry>,
    /// Total base corpus bytes.
    pub corpus_bytes: u64,
    /// One row per size and algorithm.
    pub rows: Vec<SweepRow>,
}

impl SweepReport {
    /// Runs the sweep.
    pub fn run(config: SweepConfig) -> Result<Self, String> {
        if config.sizes.is_empty() {
            return Err("sweep requires at least one size".to_string());
        }
        if config.algorithms.is_empty() {
            return Err("sweep requires at least one algorithm".to_string());
        }

        let SweepConfig {
            seed,
            scale,
            mut sizes,
            algorithms,
            corpus,
            metadata,
            include_variants,
        } = config;
        sizes.sort_unstable();
        sizes.dedup();

        let mut base = ExperimentConfig {
            seed,
            scale,
            chunkers: Vec::new(),
            corpus,
            metadata,
            include_variants,
            collect_boundaries: false,
            repeats: 1,
        };

        let mut rows = Vec::new();
        let mut manifest = Vec::new();
        let mut corpus_bytes = 0;

        for &size in &sizes {
            let mut chunkers = Vec::with_capacity(algorithms.len());
            for algorithm in &algorithms {
                chunkers.push(algorithm.spec(size)?);
            }
            base.chunkers = chunkers;

            let experiment = Experiment::run_with(&base);
            if manifest.is_empty() {
                manifest = experiment.manifest.clone();
                corpus_bytes = experiment.corpus_bytes;
            }
            for report in experiment.reports {
                rows.push(SweepRow {
                    size,
                    algorithm: report.name,
                    min: report.min,
                    max: report.max,
                    overall: report.overall,
                    categories: report.categories,
                    workloads: report.workloads,
                    elapsed_ms: report.elapsed_ms,
                    throughput_mib_s: report.throughput_mib_s,
                });
            }
        }

        Ok(Self {
            seed,
            scale: scale.as_str().to_string(),
            sizes,
            manifest,
            corpus_bytes,
            rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn algorithm_specs_respect_research_bounds() {
        for size in [32 * 1024, 64 * 1024, 1024 * 1024, 4 * 1024 * 1024] {
            for algorithm in [
                SweepAlgorithm::Rabin,
                SweepAlgorithm::Gear,
                SweepAlgorithm::FastCdc,
            ] {
                let spec = algorithm.spec(size).unwrap();
                let chunker = spec.build();
                let (min, max) = chunker.bounds();
                assert!(min <= size);
                assert!(max >= size);
                assert!(max <= RESEARCH_MAX);
            }
        }
        assert_eq!(
            SweepAlgorithm::Fixed.spec(4096).unwrap(),
            ChunkerSpec::Fixed { size: 4096 }
        );
    }

    #[test]
    fn sweep_runs_all_sizes() {
        let config = SweepConfig {
            seed: 31,
            scale: Scale::Tiny,
            sizes: vec![4096, 8192],
            algorithms: vec![SweepAlgorithm::Fixed],
            corpus: crate::dataset::synthetic_corpus(31, Scale::Tiny),
            metadata: MetadataModel::default(),
            include_variants: false,
        };
        let report = SweepReport::run(config).unwrap();
        assert_eq!(report.sizes, vec![4096, 8192]);
        assert_eq!(report.rows.len(), 2);
        assert!(report.rows.iter().all(|row| row.size >= 4096));
        assert!(!report.manifest.is_empty());
    }
}
