//! Automatic mean-chunk-size calibration.
//!
//! CDC masks are powers of two, so an arbitrary requested average is not
//! always reachable. Calibration measures the corpus and selects the available
//! setting whose observed mean is closest to the target, reporting the full
//! size distribution rather than the mean alone.

use crate::chunker::{ChunkConfig, ChunkerSpec};
use crate::dataset::CorpusFile;
use crate::metrics::SizeStats;

/// Calibration settings.
#[derive(Clone, Copy, Debug)]
pub struct CalibrationOptions {
    /// Desired mean chunk size in bytes.
    pub target_mean: usize,
    /// Relative tolerance that stops the search early.
    pub tolerance: f64,
    /// Maximum measured candidates.
    pub max_iterations: usize,
}

impl CalibrationOptions {
    /// Creates options with a 2% tolerance and 16 iterations.
    pub fn new(target_mean: usize) -> Self {
        Self {
            target_mean,
            tolerance: 0.02,
            max_iterations: 16,
        }
    }
}

/// Result of calibrating one algorithm.
#[derive(Clone, Debug)]
pub struct CalibrationResult {
    /// Algorithm name.
    pub algorithm: String,
    /// Chosen parameters.
    pub params: String,
    /// Chosen specification.
    pub spec: ChunkerSpec,
    /// Requested mean.
    pub target_mean: usize,
    /// Observed size distribution.
    pub achieved: SizeStats,
    /// Number of measured candidates.
    pub iterations: usize,
}

/// Calibrates one algorithm against a corpus.
pub fn calibrate(
    spec: ChunkerSpec,
    corpus: &[CorpusFile],
    options: CalibrationOptions,
) -> CalibrationResult {
    if options.target_mean == 0 {
        return finish(spec, corpus, options, 0);
    }
    match spec {
        ChunkerSpec::Fixed { .. } => calibrate_fixed(spec, corpus, options),
        _ => calibrate_cdc(spec, corpus, options),
    }
}

/// Calibrates several algorithms.
pub fn calibrate_all(
    specs: &[ChunkerSpec],
    corpus: &[CorpusFile],
    options: CalibrationOptions,
) -> Vec<CalibrationResult> {
    specs
        .iter()
        .map(|spec| calibrate(*spec, corpus, options))
        .collect()
}

fn calibrate_fixed(
    spec: ChunkerSpec,
    corpus: &[CorpusFile],
    options: CalibrationOptions,
) -> CalibrationResult {
    let target = options.target_mean;
    let mut low = 1usize;
    let mut high = (target.saturating_mul(4)).max(64 * 1024);
    let mut best: Option<(f64, SizeStats, ChunkerSpec)> = None;
    let mut iterations = 0;

    for _ in 0..options.max_iterations.max(1) {
        if low > high {
            break;
        }
        let mid = low + (high - low) / 2;
        let candidate = ChunkerSpec::Fixed { size: mid };
        let stats = measure(candidate, corpus);
        iterations += 1;
        let mean = stats.mean;
        let diff = (mean - target as f64).abs();
        let replace = match &best {
            Some((best_diff, _, _)) => diff < *best_diff,
            None => true,
        };
        if replace {
            best = Some((diff, stats, candidate));
        }
        if diff <= target as f64 * options.tolerance {
            break;
        }
        if mean < target as f64 {
            low = mid.saturating_add(1);
        } else {
            high = mid.saturating_sub(1);
        }
    }

    match best {
        Some((_, stats, candidate)) => finish_with(candidate, stats, options, iterations),
        None => finish(spec, corpus, options, iterations),
    }
}

fn calibrate_cdc(
    spec: ChunkerSpec,
    corpus: &[CorpusFile],
    options: CalibrationOptions,
) -> CalibrationResult {
    let config = match spec {
        ChunkerSpec::Rabin(c) | ChunkerSpec::Gear(c) | ChunkerSpec::FastCdc(c) => c,
        ChunkerSpec::Fixed { .. } => unreachable!(),
    };

    let mut candidates = Vec::new();
    let mut avg = config.min.max(1).next_power_of_two();
    while avg <= config.max {
        candidates.push(avg);
        avg = match avg.checked_mul(2) {
            Some(next) => next,
            None => break,
        };
    }
    let target = options.target_mean;
    for value in [
        target,
        target.saturating_mul(3) / 2,
        target.saturating_mul(2),
        config.avg,
    ] {
        if value >= config.min && value <= config.max {
            candidates.push(value);
        }
    }
    candidates.sort_unstable();
    candidates.dedup();

    let mut best: Option<(f64, SizeStats, ChunkerSpec)> = None;
    let mut iterations = 0;
    for avg in candidates {
        if iterations >= options.max_iterations {
            break;
        }
        let candidate = with_average(spec, config, avg);
        let stats = measure(candidate, corpus);
        iterations += 1;
        let diff = (stats.mean - options.target_mean as f64).abs();
        let replace = match &best {
            Some((best_diff, _, _)) => diff < *best_diff,
            None => true,
        };
        if replace {
            best = Some((diff, stats, candidate));
        }
        if diff <= options.target_mean as f64 * options.tolerance {
            break;
        }
    }

    match best {
        Some((_, stats, candidate)) => finish_with(candidate, stats, options, iterations),
        None => finish(spec, corpus, options, iterations),
    }
}

fn with_average(spec: ChunkerSpec, config: ChunkConfig, avg: usize) -> ChunkerSpec {
    let avg = avg.clamp(config.min, config.max);
    let config = ChunkConfig::new(config.min, avg, config.max).expect("clamped config is valid");
    match spec {
        ChunkerSpec::Rabin(_) => ChunkerSpec::Rabin(config),
        ChunkerSpec::Gear(_) => ChunkerSpec::Gear(config),
        ChunkerSpec::FastCdc(_) => ChunkerSpec::FastCdc(config),
        ChunkerSpec::Fixed { size } => ChunkerSpec::Fixed { size },
    }
}

fn finish(
    spec: ChunkerSpec,
    corpus: &[CorpusFile],
    options: CalibrationOptions,
    iterations: usize,
) -> CalibrationResult {
    finish_with(spec, measure(spec, corpus), options, iterations)
}

fn finish_with(
    spec: ChunkerSpec,
    stats: SizeStats,
    options: CalibrationOptions,
    iterations: usize,
) -> CalibrationResult {
    let chunker = spec.build();
    CalibrationResult {
        algorithm: chunker.name().to_string(),
        params: chunker.params(),
        spec,
        target_mean: options.target_mean,
        achieved: stats,
        iterations,
    }
}

fn measure(spec: ChunkerSpec, corpus: &[CorpusFile]) -> SizeStats {
    let chunker = spec.build();
    let (min, max) = chunker.bounds();
    let mut sizes = Vec::new();
    for file in corpus {
        for chunk in chunker.split(&file.data) {
            sizes.push(chunk.len);
        }
    }
    SizeStats::from_sizes(&sizes, min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{synthetic_corpus, Scale};

    #[test]
    fn fixed_calibration_approaches_target() {
        let corpus = synthetic_corpus(3, Scale::Tiny);
        let result = calibrate(
            ChunkerSpec::Fixed { size: 8192 },
            &corpus,
            CalibrationOptions::new(8192),
        );
        assert!(result.achieved.count > 0);
        assert!((result.achieved.mean - 8192.0).abs() < 1000.0);
    }

    #[test]
    fn cdc_calibration_reports_distribution() {
        let corpus = synthetic_corpus(4, Scale::Tiny);
        let config = Scale::Tiny.chunk_config();
        let result = calibrate(
            ChunkerSpec::Gear(config),
            &corpus,
            CalibrationOptions::new(config.avg),
        );
        assert!(result.achieved.count > 0);
        assert!(result.achieved.p50 > 0);
        assert!(result.iterations > 0);
    }
}
