//! Phase 2-A: BPE-style merge rules over micro-chunks.
//!
//! Two decisions are explicit:
//!
//! - **Initial units**: fixed micro-blocks (standalone BPE baseline) or
//!   Rabin micro-chunks (Rabin + merge).
//! - **Merge score**: raw adjacent-pair frequency, or document frequency
//!   (a simple cross-file reuse-potential proxy).
//!
//! Training produces an ordered rule list. Online chunking applies those rules
//! to a file's micro-chunks, then enforces min/max and coalesces undersized
//! units.

use std::collections::{HashMap, HashSet};

use hashpotato::blake3;

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};
use crate::dataset::CorpusFile;
use crate::fixed::FixedChunker;
use crate::rabin::RabinChunker;

/// Initial unit source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroBase {
    /// Fixed-size micro-blocks.
    Fixed {
        /// Micro-block size.
        size: usize,
    },
    /// Rabin micro-chunks.
    Rabin {
        /// Minimum micro-chunk size.
        min: usize,
        /// Target micro-chunk size.
        avg: usize,
        /// Maximum micro-chunk size.
        max: usize,
    },
}

/// Merge scoring rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BpeScore {
    /// Raw adjacent-pair frequency.
    Frequency,
    /// Number of files containing the pair (document frequency).
    DocumentFrequency,
}

impl BpeScore {
    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            BpeScore::Frequency => "freq",
            BpeScore::DocumentFrequency => "docfreq",
        }
    }
}

/// One learned merge rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeRule {
    /// Left symbol.
    pub left: u64,
    /// Right symbol.
    pub right: u64,
    /// Merged symbol.
    pub merged: u64,
}

/// Trained BPE model.
#[derive(Clone, Debug)]
pub struct BpeModel {
    /// Base unit source.
    pub base: MicroBase,
    /// Initial micro-unit size for reports.
    pub target_avg: usize,
    /// Ordered merge rules.
    pub rules: Vec<MergeRule>,
}

#[derive(Clone, Copy, Debug)]
struct Span {
    start: usize,
    len: usize,
    symbol: u64,
}

#[derive(Default)]
struct PairStat {
    total: u64,
    docs: u64,
}

/// Trains a BPE model over a corpus.
///
/// The training corpus is the same corpus used for the dedup experiment in
/// this prototype; this is **not** a held-out generalization test.
pub fn train_bpe(
    corpus: &[CorpusFile],
    base: MicroBase,
    score: BpeScore,
    target_avg: usize,
    max_rules: usize,
    min_count: u64,
) -> BpeModel {
    let mut sequences: Vec<Vec<u64>> = corpus
        .iter()
        .map(|file| {
            initial_spans(&file.data, base)
                .into_iter()
                .map(|span| span.symbol)
                .collect()
        })
        .collect();
    let total_bytes: usize = corpus.iter().map(|file| file.data.len()).sum();
    let target_units = total_bytes.div_ceil(target_avg.max(1)).max(1);
    let mut total_units: usize = sequences.iter().map(Vec::len).sum();
    let mut rules = Vec::new();

    while rules.len() < max_rules && total_units > target_units {
        let Some((pair, _)) = best_pair(&sequences, score, min_count) else {
            break;
        };
        let merged = u64::MAX - rules.len() as u64;
        rules.push(MergeRule {
            left: pair.0,
            right: pair.1,
            merged,
        });
        for sequence in &mut sequences {
            apply_symbol_rule(sequence, pair.0, pair.1, merged);
        }
        total_units = sequences.iter().map(Vec::len).sum();
    }

    BpeModel {
        base,
        target_avg,
        rules,
    }
}

fn best_pair(
    sequences: &[Vec<u64>],
    score: BpeScore,
    min_count: u64,
) -> Option<((u64, u64), PairStat)> {
    let mut stats: HashMap<(u64, u64), PairStat> = HashMap::new();
    for sequence in sequences {
        let mut seen = HashSet::new();
        for pair in sequence.windows(2) {
            let key = (pair[0], pair[1]);
            let entry = stats.entry(key).or_default();
            entry.total += 1;
            if seen.insert(key) {
                entry.docs += 1;
            }
        }
    }

    let mut best: Option<((u64, u64), PairStat)> = None;
    for (pair, stat) in stats {
        if stat.total < min_count {
            continue;
        }
        if score == BpeScore::DocumentFrequency && stat.docs < 2 {
            // The custom track is explicitly cross-file: pairs that only
            // occur within a single file are not eligible.
            continue;
        }
        let replace = match &best {
            None => true,
            Some((best_pair, best_stat)) => match score {
                BpeScore::Frequency => {
                    stat.total > best_stat.total
                        || (stat.total == best_stat.total && pair < *best_pair)
                }
                BpeScore::DocumentFrequency => {
                    // Cross-file spread normalized by within-corpus
                    // frequency: docs / (1 + total).
                    let left = stat.docs as u128 * (1 + best_stat.total) as u128;
                    let right = best_stat.docs as u128 * (1 + stat.total) as u128;
                    left > right
                        || (left == right && stat.total > best_stat.total)
                        || (left == right && stat.total == best_stat.total && pair < *best_pair)
                }
            },
        };
        if replace {
            best = Some((pair, stat));
        }
    }
    best
}

fn apply_symbol_rule(sequence: &mut Vec<u64>, left: u64, right: u64, merged: u64) {
    if sequence.len() < 2 {
        return;
    }
    let mut out = Vec::with_capacity(sequence.len());
    let mut index = 0;
    while index < sequence.len() {
        if index + 1 < sequence.len() && sequence[index] == left && sequence[index + 1] == right {
            out.push(merged);
            index += 2;
        } else {
            out.push(sequence[index]);
            index += 1;
        }
    }
    *sequence = out;
}

fn symbol(bytes: &[u8]) -> u64 {
    let hash = blake3::hash(bytes);
    u64::from_le_bytes(hash[..8].try_into().expect("8-byte prefix"))
}

fn initial_spans(data: &[u8], base: MicroBase) -> Vec<Span> {
    match base {
        MicroBase::Fixed { size } => FixedChunker::new(size)
            .split(data)
            .into_iter()
            .map(|chunk| Span {
                start: chunk.offset,
                len: chunk.len,
                symbol: symbol(&data[chunk.offset..chunk.end()]),
            })
            .collect(),
        MicroBase::Rabin { min, avg, max } => {
            let config = ChunkConfig::new(min, avg, max).expect("valid micro config");
            RabinChunker::new(config)
                .split(data)
                .into_iter()
                .map(|chunk| Span {
                    start: chunk.offset,
                    len: chunk.len,
                    symbol: symbol(&data[chunk.offset..chunk.end()]),
                })
                .collect()
        }
    }
}

/// BPE chunker that applies a trained model.
#[derive(Clone, Debug)]
pub struct BpeChunker {
    base: MicroBase,
    score: BpeScore,
    config: ChunkConfig,
    rules: Vec<MergeRule>,
    label: &'static str,
}

impl BpeChunker {
    /// Creates a chunker from a trained model.
    pub fn new(model: BpeModel, score: BpeScore, config: ChunkConfig, label: &'static str) -> Self {
        Self {
            base: model.base,
            score,
            config,
            rules: model.rules,
            label,
        }
    }

    fn apply_rule(&self, units: &mut Vec<Span>, rule: MergeRule) {
        let _ = self.apply_rule_counted(units, rule);
    }

    fn apply_rule_counted(&self, units: &mut Vec<Span>, rule: MergeRule) -> usize {
        if units.len() < 2 {
            return 0;
        }
        let mut out = Vec::with_capacity(units.len());
        let mut index = 0;
        let mut applications = 0usize;
        while index < units.len() {
            if index + 1 < units.len()
                && units[index].symbol == rule.left
                && units[index + 1].symbol == rule.right
            {
                let len = units[index].len + units[index + 1].len;
                if len <= self.config.max {
                    out.push(Span {
                        start: units[index].start,
                        len,
                        symbol: rule.merged,
                    });
                    index += 2;
                    applications += 1;
                    continue;
                }
            }
            out.push(units[index]);
            index += 1;
        }
        *units = out;
        applications
    }

    /// Counts how many times each rule applies to one byte stream.
    ///
    /// Rules skipped because the target unit count was already reached have a
    /// zero count. The vector is indexed by rule position in the model.
    pub fn rule_usage(&self, data: &[u8]) -> Vec<usize> {
        let mut units = initial_spans(data, self.base);
        let target_units = data.len().div_ceil(self.config.avg).max(1);
        let mut counts = vec![0usize; self.rules.len()];
        for (index, &rule) in self.rules.iter().enumerate() {
            if units.len() <= target_units {
                break;
            }
            counts[index] = self.apply_rule_counted(&mut units, rule);
        }
        counts
    }

    /// Merges the smallest undersized unit with its cheaper neighbor. This is
    /// a min-size constraint, not a target-size normalizer; it preserves the
    /// learned large units as much as possible.
    fn coalesce_min(&self, units: &mut Vec<Span>) {
        if self.config.min == 0 {
            return;
        }
        loop {
            let mut best: Option<(usize, usize, usize)> = None;
            for index in 0..units.len() {
                if units[index].len >= self.config.min {
                    continue;
                }
                let mut neighbor: Option<(usize, usize)> = None;
                if index > 0 {
                    let merged = units[index - 1].len + units[index].len;
                    if merged <= self.config.max {
                        neighbor = Some((index - 1, merged));
                    }
                }
                if index + 1 < units.len() {
                    let merged = units[index].len + units[index + 1].len;
                    if merged <= self.config.max
                        && neighbor.is_none_or(|(_, best_len)| merged < best_len)
                    {
                        neighbor = Some((index + 1, merged));
                    }
                }
                let Some((neighbor, merged)) = neighbor else {
                    continue;
                };
                let replace = match best {
                    None => true,
                    Some((best_index, _, best_len)) => {
                        units[index].len < units[best_index].len
                            || (units[index].len == units[best_index].len
                                && (merged < best_len
                                    || (merged == best_len && index < best_index)))
                    }
                };
                if replace {
                    best = Some((index, neighbor, merged));
                }
            }
            let Some((index, neighbor, merged)) = best else {
                break;
            };
            let (left, right) = if neighbor < index {
                (neighbor, index)
            } else {
                (index, neighbor)
            };
            units[left].len = merged;
            units[left].symbol = 0;
            units.remove(right);
        }
    }

    fn enforce_max(&self, units: Vec<Span>) -> Vec<Span> {
        let mut out = Vec::new();
        for unit in units {
            if unit.len <= self.config.max {
                out.push(unit);
                continue;
            }
            let mut start = unit.start;
            let mut remaining = unit.len;
            while remaining > self.config.max {
                out.push(Span {
                    start,
                    len: self.config.max,
                    symbol: 0,
                });
                start += self.config.max;
                remaining -= self.config.max;
            }
            if remaining > 0 {
                out.push(Span {
                    start,
                    len: remaining,
                    symbol: 0,
                });
            }
        }
        out
    }
}

impl Chunker for BpeChunker {
    fn name(&self) -> &'static str {
        self.label
    }

    fn params(&self) -> String {
        format!(
            "{},{},rules={}",
            self.config.params(),
            self.score.as_str(),
            self.rules.len()
        )
    }

    fn bounds(&self) -> (usize, usize) {
        (self.config.min, self.config.max)
    }

    fn split(&self, data: &[u8]) -> Vec<Chunk> {
        let mut units = initial_spans(data, self.base);
        let target_units = data.len().div_ceil(self.config.avg).max(1);
        for &rule in &self.rules {
            if units.len() <= target_units {
                break;
            }
            self.apply_rule(&mut units, rule);
        }
        self.coalesce_min(&mut units);
        let units = self.enforce_max(units);
        let chunks: Vec<Chunk> = units
            .into_iter()
            .map(|unit| Chunk::new(unit.start, unit.len))
            .collect();
        assert_full_coverage(data.len(), &chunks);
        chunks
    }
}

/// Builds a Rabin micro configuration suitable for merge training.
pub fn rabin_micro(config: ChunkConfig) -> ChunkConfig {
    let min = (config.min / 8).max(512);
    let avg = (config.avg / 8).max(1024);
    let max = (avg.saturating_mul(4)).min(config.max).max(avg);
    ChunkConfig::new(min, avg, max).expect("valid micro config")
}

/// Builds a fixed micro size for the standalone BPE baseline.
pub fn fixed_micro_size(config: ChunkConfig) -> usize {
    (config.min / 8).max(512)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{synthetic_corpus, Scale};

    #[test]
    fn bpe_training_produces_rules_and_covers() {
        let corpus = synthetic_corpus(7, Scale::Tiny);
        let config = Scale::Tiny.chunk_config();
        let base = MicroBase::Rabin {
            min: rabin_micro(config).min,
            avg: rabin_micro(config).avg,
            max: rabin_micro(config).max,
        };
        let model = train_bpe(&corpus, base, BpeScore::Frequency, config.avg, 64, 2);
        assert!(!model.rules.is_empty());
        let chunker = BpeChunker::new(model, BpeScore::Frequency, config, "test");
        for file in &corpus {
            let chunks = chunker.split(&file.data);
            assert_full_coverage(file.data.len(), &chunks);
        }
    }

    #[test]
    fn document_frequency_trains() {
        let corpus = synthetic_corpus(8, Scale::Tiny);
        let config = Scale::Tiny.chunk_config();
        let base = MicroBase::Fixed {
            size: fixed_micro_size(config),
        };
        let model = train_bpe(
            &corpus,
            base,
            BpeScore::DocumentFrequency,
            config.avg,
            64,
            1,
        );
        assert!(model.rules.len() <= 64);
    }

    #[test]
    fn rule_usage_counts_match_rule_length() {
        let corpus = synthetic_corpus(9, Scale::Tiny);
        let config = Scale::Tiny.chunk_config();
        let base = fixed_micro_size(config);
        let model = train_bpe(
            &corpus,
            MicroBase::Fixed { size: base },
            BpeScore::Frequency,
            config.avg,
            32,
            1,
        );
        let chunker = BpeChunker::new(model.clone(), BpeScore::Frequency, config, "test");
        let usage = chunker.rule_usage(&corpus[0].data);
        assert_eq!(usage.len(), model.rules.len());
        assert!(usage.iter().all(|count| *count <= corpus[0].data.len()));
    }
}
