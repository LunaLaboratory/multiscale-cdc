//! Experiment orchestration: one store per algorithm, base files first.

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use crate::chunker::{Chunker, ChunkerSpec};
use crate::dataset::{CorpusFile, Scale};
use crate::metrics::{
    compute_stability, Counters, DedupSummary, StabilityAggregate, StabilityStats,
};
use crate::store::{content_hash, DedupStore, MetadataModel};
use crate::timing::TimingStats;
use crate::workload::{build_variants, seed_for};

/// Configuration for one experiment run.
#[derive(Clone, Debug)]
pub struct ExperimentConfig {
    /// Master seed for corpora and workloads.
    pub seed: u64,
    /// Corpus scale (informational; the corpus is supplied explicitly).
    pub scale: Scale,
    /// Algorithms to compare.
    pub chunkers: Vec<ChunkerSpec>,
    /// Base files.
    pub corpus: Vec<CorpusFile>,
    /// Metadata accounting model.
    pub metadata: MetadataModel,
    /// Generate mutation variants and stability metrics.
    pub include_variants: bool,
    /// Record chunk boundaries for CSV output.
    pub collect_boundaries: bool,
    /// Number of timing repetitions (results are deterministic; only time varies).
    pub repeats: usize,
}

impl ExperimentConfig {
    /// Standard four-baseline configuration for a corpus.
    pub fn standard(corpus: Vec<CorpusFile>, seed: u64, scale: Scale) -> Self {
        Self {
            seed,
            scale,
            chunkers: ChunkerSpec::all(scale.chunk_config()),
            corpus,
            metadata: MetadataModel::default(),
            include_variants: true,
            collect_boundaries: true,
            repeats: 1,
        }
    }
}

/// Corpus manifest entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestEntry {
    /// Stable file id.
    pub id: String,
    /// Category name.
    pub category: String,
    /// File size in bytes.
    pub size: u64,
    /// BLAKE3 of the whole file.
    pub hash: [u8; 32],
}

/// Per-file (or per-variant) result.
#[derive(Clone, Debug)]
pub struct FileResult {
    /// Base file id.
    pub file_id: String,
    /// Category name.
    pub category: String,
    /// Variant name (`base` for the original file).
    pub variant: String,
    /// Deduplication metrics accumulated for this input.
    pub summary: DedupSummary,
    /// Stability metrics, present only for variants.
    pub stability: Option<StabilityStats>,
}

/// One recorded chunk boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryRecord {
    /// Base file id.
    pub file_id: String,
    /// Variant name.
    pub variant: String,
    /// Chunk index within this input.
    pub index: u64,
    /// Byte offset.
    pub offset: u64,
    /// Chunk length.
    pub len: u64,
    /// BLAKE3 of the chunk.
    pub hash: [u8; 32],
}

/// Results for one algorithm.
#[derive(Clone, Debug)]
pub struct AlgorithmReport {
    /// Algorithm name.
    pub name: String,
    /// Algorithm parameters.
    pub params: String,
    /// Configured minimum chunk size.
    pub min: usize,
    /// Configured maximum chunk size.
    pub max: usize,
    /// Aggregate deduplication metrics.
    pub overall: DedupSummary,
    /// Per-category metrics.
    pub categories: BTreeMap<String, DedupSummary>,
    /// Per-workload stability aggregates.
    pub workloads: BTreeMap<String, StabilityAggregate>,
    /// Per-input results (base and variants).
    pub files: Vec<FileResult>,
    /// Chunk boundaries, if collection was enabled.
    pub boundaries: Vec<BoundaryRecord>,
    /// Wall-clock runtime in milliseconds (median; informational).
    pub elapsed_ms: u64,
    /// Input MiB per second (from the median; informational).
    pub throughput_mib_s: f64,
    /// Repeated timing statistics.
    pub timing: TimingStats,
}

/// Completed experiment.
#[derive(Clone, Debug)]
pub struct Experiment {
    /// Master seed.
    pub seed: u64,
    /// Scale name.
    pub scale: String,
    /// Metadata model used.
    pub metadata: MetadataModel,
    /// Base corpus manifest.
    pub manifest: Vec<ManifestEntry>,
    /// Total base corpus bytes.
    pub corpus_bytes: u64,
    /// Fingerprint of the corpus manifest (id, size, file hash).
    pub corpus_hash: [u8; 32],
    /// One report per algorithm.
    pub reports: Vec<AlgorithmReport>,
}

impl Experiment {
    /// Runs every configured algorithm over the corpus.
    pub fn run(config: ExperimentConfig) -> Self {
        if config.repeats > 1 {
            Self::run_repeated(&config, config.repeats)
        } else {
            Self::run_with(&config)
        }
    }

    /// Runs the whole experiment several times and keeps repeated timing
    /// statistics. Results are deterministic; only the timing fields change.
    pub fn run_repeated(config: &ExperimentConfig, repeats: usize) -> Self {
        let chunkers: Vec<Box<dyn Chunker>> =
            config.chunkers.iter().map(|spec| spec.build()).collect();
        Self::run_chunkers_repeated(config, &chunkers, repeats)
    }

    /// Repeated timing for already-built chunkers.
    pub fn run_chunkers_repeated(
        config: &ExperimentConfig,
        chunkers: &[Box<dyn Chunker>],
        repeats: usize,
    ) -> Self {
        let repeats = repeats.max(1);
        let mut base = Self::run_chunkers(config, chunkers);
        let mut samples: Vec<Vec<f64>> = base
            .reports
            .iter()
            .map(|report| vec![report.timing.median_ms])
            .collect();

        for _ in 1..repeats {
            let run = Self::run_chunkers(config, chunkers);
            for (index, report) in run.reports.iter().enumerate() {
                if let Some(values) = samples.get_mut(index) {
                    values.push(report.timing.median_ms);
                }
            }
        }

        for (index, report) in base.reports.iter_mut().enumerate() {
            let values = samples.get(index).cloned().unwrap_or_default();
            report.timing = TimingStats::from_samples(&values);
            report.elapsed_ms = report.timing.median_ms.round() as u64;
            report.throughput_mib_s = report.timing.throughput_mib_s(report.overall.input_bytes);
        }
        base
    }

    /// Runs the experiment from specifications.
    pub fn run_with(config: &ExperimentConfig) -> Self {
        let chunkers: Vec<Box<dyn Chunker>> =
            config.chunkers.iter().map(|spec| spec.build()).collect();
        Self::run_chunkers(config, &chunkers)
    }

    /// Runs the experiment with already-built chunkers.
    ///
    /// This lets Phase 2 algorithms carry trained models or other state.
    pub fn run_chunkers(config: &ExperimentConfig, chunkers: &[Box<dyn Chunker>]) -> Self {
        let manifest: Vec<ManifestEntry> = config
            .corpus
            .iter()
            .map(|file| ManifestEntry {
                id: file.id.clone(),
                category: file.category.as_str().to_string(),
                size: file.data.len() as u64,
                hash: content_hash(&file.data),
            })
            .collect();
        let corpus_bytes = manifest.iter().map(|entry| entry.size).sum();
        let mut corpus_hasher = hashpotato::blake3::Blake3::new();
        for entry in &manifest {
            corpus_hasher.update(entry.id.as_bytes());
            corpus_hasher.update(&entry.size.to_le_bytes());
            corpus_hasher.update(&entry.hash);
        }
        let corpus_hash = corpus_hasher.finalize();

        let mut reports = Vec::with_capacity(config.chunkers.len());

        for chunker in chunkers {
            let (min, max) = chunker.bounds();
            let started = Instant::now();

            let mut store = DedupStore::new();
            let mut overall = Counters::default();
            let mut categories: BTreeMap<String, Counters> = BTreeMap::new();
            let mut workloads: BTreeMap<String, StabilityAggregate> = BTreeMap::new();
            let mut files = Vec::new();
            let mut boundaries = Vec::new();
            let mut base_hashes = Vec::with_capacity(config.corpus.len());

            for file in &config.corpus {
                let chunks = chunker.split(&file.data);
                let mut counters = Counters::default();
                let mut hashes = HashSet::new();

                for (index, chunk) in chunks.iter().enumerate() {
                    let bytes = &file.data[chunk.offset..chunk.end()];
                    let hash = content_hash(bytes);
                    hashes.insert(hash);
                    let is_new = store.add_hashed(hash, chunk.len);
                    counters.record(chunk.len, is_new);
                    if config.collect_boundaries {
                        boundaries.push(BoundaryRecord {
                            file_id: file.id.clone(),
                            variant: "base".to_string(),
                            index: index as u64,
                            offset: chunk.offset as u64,
                            len: chunk.len as u64,
                            hash,
                        });
                    }
                }

                overall.merge(&counters);
                categories
                    .entry(file.category.as_str().to_string())
                    .or_default()
                    .merge(&counters);
                base_hashes.push(hashes);
                files.push(FileResult {
                    file_id: file.id.clone(),
                    category: file.category.as_str().to_string(),
                    variant: "base".to_string(),
                    summary: counters.summary(config.metadata, min, max),
                    stability: None,
                });
            }

            if config.include_variants {
                for (file_index, file) in config.corpus.iter().enumerate() {
                    let variant_seed = seed_for(&file.id, config.seed);
                    for variant in build_variants(&file.data, variant_seed) {
                        let chunks = chunker.split(&variant.data);
                        let mut chunk_hashes = Vec::with_capacity(chunks.len());
                        let mut counters = Counters::default();

                        for chunk in &chunks {
                            let hash = content_hash(&variant.data[chunk.offset..chunk.end()]);
                            chunk_hashes.push(hash);
                            let is_new = store.add_hashed(hash, chunk.len);
                            counters.record(chunk.len, is_new);
                        }

                        overall.merge(&counters);
                        categories
                            .entry(file.category.as_str().to_string())
                            .or_default()
                            .merge(&counters);

                        let stability = compute_stability(
                            &base_hashes[file_index],
                            &chunks,
                            &chunk_hashes,
                            &variant,
                        );
                        workloads
                            .entry(variant.name.to_string())
                            .or_default()
                            .add(&stability);

                        if config.collect_boundaries {
                            for (index, chunk) in chunks.iter().enumerate() {
                                boundaries.push(BoundaryRecord {
                                    file_id: file.id.clone(),
                                    variant: variant.name.to_string(),
                                    index: index as u64,
                                    offset: chunk.offset as u64,
                                    len: chunk.len as u64,
                                    hash: chunk_hashes[index],
                                });
                            }
                        }

                        files.push(FileResult {
                            file_id: file.id.clone(),
                            category: file.category.as_str().to_string(),
                            variant: variant.name.to_string(),
                            summary: counters.summary(config.metadata, min, max),
                            stability: Some(stability),
                        });
                    }
                }
            }

            let elapsed_ms_f = started.elapsed().as_secs_f64() * 1000.0;
            let elapsed_ms = elapsed_ms_f.round() as u64;
            let timing = TimingStats::from_samples(&[elapsed_ms_f]);
            let throughput_mib_s = timing.throughput_mib_s(overall.input_bytes);
            let category_summaries = categories
                .into_iter()
                .map(|(name, counters)| (name, counters.summary(config.metadata, min, max)))
                .collect();

            reports.push(AlgorithmReport {
                name: chunker.name().to_string(),
                params: chunker.params(),
                min,
                max,
                overall: overall.summary(config.metadata, min, max),
                categories: category_summaries,
                workloads,
                files,
                boundaries,
                elapsed_ms,
                throughput_mib_s,
                timing,
            });
        }

        Self {
            seed: config.seed,
            scale: config.scale.as_str().to_string(),
            metadata: config.metadata,
            manifest,
            corpus_bytes,
            corpus_hash,
            reports,
        }
    }

    /// Looks up a report by algorithm name.
    pub fn report(&self, name: &str) -> Option<&AlgorithmReport> {
        self.reports.iter().find(|report| report.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config(seed: u64) -> ExperimentConfig {
        ExperimentConfig {
            seed,
            scale: Scale::Tiny,
            chunkers: vec![ChunkerSpec::Gear(Scale::Tiny.chunk_config())],
            corpus: crate::dataset::synthetic_corpus(seed, Scale::Tiny),
            metadata: MetadataModel::default(),
            include_variants: true,
            collect_boundaries: true,
            repeats: 1,
        }
    }

    #[test]
    fn run_is_deterministic() {
        let a = Experiment::run(tiny_config(7));
        let b = Experiment::run(tiny_config(7));
        assert_eq!(a.manifest, b.manifest);
        assert_eq!(a.reports.len(), b.reports.len());
        for (left, right) in a.reports.iter().zip(&b.reports) {
            assert_eq!(left.boundaries, right.boundaries);
            assert_eq!(left.overall, right.overall);
            assert_eq!(left.workloads, right.workloads);
        }
    }

    #[test]
    fn unchanged_variant_reuses_everything() {
        let experiment = Experiment::run(tiny_config(11));
        let report = &experiment.reports[0];
        for file in &report.files {
            if file.variant == "unchanged" {
                let stability = file.stability.as_ref().unwrap();
                assert!((stability.reuse_rate() - 1.0).abs() < 1e-12);
                assert_eq!(stability.resync_distance, Some(0));
            }
        }
    }

    #[test]
    fn repeated_variant_deduplicates() {
        let experiment = Experiment::run(tiny_config(13));
        let report = &experiment.reports[0];
        let repeated: Vec<_> = report
            .files
            .iter()
            .filter(|file| file.variant == "repeat")
            .collect();
        assert!(!repeated.is_empty());
        assert!(repeated.iter().any(|file| file.summary.reused_bytes > 0));
    }
}
