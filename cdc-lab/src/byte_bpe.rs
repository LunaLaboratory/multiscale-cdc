//! 3-A.2: Byte-level BPE as an independent candidate generator.
//!
//! Initial symbols are the 256 byte values, so a learned merge can fire on any
//! file with the same byte pattern. This contrasts with content-based BPE,
//! whose initial symbols are exact BLAKE3 prefixes of micro-chunk contents.
//!
//! Learned rules are **not** chunks. They produce boundary candidates, from
//! which a chunker cuts near the target size while respecting min/max bounds.

use std::collections::{BTreeSet, HashSet};

use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};
use crate::dataset::CorpusFile;

/// Provenance of one learned byte-level merge rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleStat {
    /// Left symbol.
    pub left: u64,
    /// Right symbol.
    pub right: u64,
    /// Merged symbol.
    pub merged: u64,
    /// Number of adjacent occurrences seen during training.
    pub frequency: u64,
    /// Number of training files containing the pair.
    pub file_count: u64,
    /// Number of training repositories containing the pair.
    pub repo_count: u64,
    /// Number of training categories containing the pair.
    pub category_count: u64,
}

/// Trained byte-level BPE model.
#[derive(Clone, Debug)]
pub struct ByteBpeModel {
    /// Ordered merge rules.
    pub rules: Vec<crate::bpe::MergeRule>,
    /// Provenance aligned with `rules`.
    pub stats: Vec<RuleStat>,
    /// Minimum adjacent occurrence count used during training.
    pub min_count: u64,
}

#[derive(Default, Clone)]
struct PairAcc {
    total: u64,
    files: HashSet<u32>,
    repos: HashSet<u32>,
    categories: HashSet<u32>,
}

type PairCounts = std::collections::HashMap<(u64, u64), PairAcc>;

fn add_pair(counts: &mut PairCounts, pair: (u64, u64), file: u32, repo: u32, category: u32) {
    let entry = counts.entry(pair).or_default();
    entry.total += 1;
    entry.files.insert(file);
    entry.repos.insert(repo);
    entry.categories.insert(category);
}

fn remove_pair(counts: &mut PairCounts, pair: (u64, u64)) {
    let empty = match counts.get_mut(&pair) {
        Some(entry) => {
            entry.total = entry.total.saturating_sub(1);
            entry.total == 0
        }
        None => false,
    };
    if empty {
        counts.remove(&pair);
    }
}

/// Frequency-only training; the other counters are recorded, not weighted.
///
/// Pair counts are updated incrementally: a merge only changes pairs adjacent
/// to its sites. The merged symbol is newly allocated on every rule, so any
/// pair containing it is new by construction.
pub fn train_byte_bpe(
    corpus: &[(String, CorpusFile)],
    config: ChunkConfig,
    max_rules: usize,
    min_count: u64,
) -> ByteBpeModel {
    train_byte_bpe_sampled(corpus, config, max_rules, min_count, usize::MAX)
}

/// Training with a cap on total sampled bytes, for comparable rule-count sweeps.
pub fn train_byte_bpe_sampled(
    corpus: &[(String, CorpusFile)],
    config: ChunkConfig,
    max_rules: usize,
    min_count: u64,
    max_bytes: usize,
) -> ByteBpeModel {
    let mut repo_ids: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut category_ids: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut next_repo = 0u32;
    let mut next_category = 0u32;
    let mut meta = Vec::with_capacity(corpus.len());
    let mut sequences = Vec::with_capacity(corpus.len());
    if corpus.is_empty() {
        return ByteBpeModel {
            rules: Vec::new(),
            stats: Vec::new(),
            min_count,
        };
    }
    // Spread the budget evenly so rules are not learned from a single file.
    let per_file = (max_bytes / corpus.len()).max(1);
    for (index, (repo, file)) in corpus.iter().enumerate() {
        let repo_id = match repo_ids.get(repo.as_str()) {
            Some(id) => *id,
            None => {
                let id = next_repo;
                next_repo += 1;
                repo_ids.insert(repo.as_str(), id);
                id
            }
        };
        let category_id = match category_ids.get(file.category.as_str()) {
            Some(id) => *id,
            None => {
                let id = next_category;
                next_category += 1;
                category_ids.insert(file.category.as_str(), id);
                id
            }
        };
        let take = file.data.len().min(per_file);
        meta.push((index as u32, repo_id, category_id));
        sequences.push(
            file.data[..take]
                .iter()
                .map(|byte| u64::from(*byte))
                .collect(),
        );
    }
    let total_bytes: usize = sequences.iter().map(Vec::len).sum();
    let target_units = total_bytes.div_ceil(config.avg.max(1)).max(1);
    let mut total_units: usize = sequences.iter().map(Vec::len).sum();
    let mut counts: PairCounts = std::collections::HashMap::new();
    for (file_index, sequence) in sequences.iter().enumerate() {
        let (file_id, repo_id, category_id) = meta[file_index];
        for pair in sequence.windows(2) {
            add_pair(
                &mut counts,
                (pair[0], pair[1]),
                file_id,
                repo_id,
                category_id,
            );
        }
    }

    let mut rules = Vec::new();
    let mut stats = Vec::new();
    while rules.len() < max_rules && total_units > target_units {
        let mut best: Option<((u64, u64), u64)> = None;
        for (pair, acc) in &counts {
            if acc.total < min_count {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((best_pair, best_total)) => {
                    acc.total > *best_total || (acc.total == *best_total && pair < best_pair)
                }
            };
            if replace {
                best = Some((*pair, acc.total));
            }
        }
        let Some((pair, frequency)) = best else {
            break;
        };
        let (left, right) = pair;
        let merged = u64::MAX - rules.len() as u64;
        let acc = counts.get(&pair).cloned().unwrap_or_default();
        rules.push(crate::bpe::MergeRule {
            left,
            right,
            merged,
        });
        stats.push(RuleStat {
            left,
            right,
            merged,
            frequency,
            file_count: acc.files.len() as u64,
            repo_count: acc.repos.len() as u64,
            category_count: acc.categories.len() as u64,
        });

        for (file_index, sequence) in sequences.iter_mut().enumerate() {
            if sequence.len() < 2 {
                continue;
            }
            let (file_id, repo_id, category_id) = meta[file_index];
            let mut site = vec![false; sequence.len()];
            let mut index = 0;
            while index + 1 < sequence.len() {
                if sequence[index] == left && sequence[index + 1] == right {
                    site[index] = true;
                    site[index + 1] = true;
                    index += 2;
                } else {
                    index += 1;
                }
            }
            for position in 0..sequence.len().saturating_sub(1) {
                if site[position] || site[position + 1] {
                    remove_pair(&mut counts, (sequence[position], sequence[position + 1]));
                }
            }
            let mut next = Vec::with_capacity(sequence.len());
            let mut cursor = 0;
            while cursor < sequence.len() {
                if site[cursor] {
                    next.push(merged);
                    cursor += 2;
                } else {
                    next.push(sequence[cursor]);
                    cursor += 1;
                }
            }
            total_units = total_units - sequence.len() + next.len();
            *sequence = next;
            for pair in sequence.windows(2) {
                if pair[0] == merged || pair[1] == merged {
                    add_pair(
                        &mut counts,
                        (pair[0], pair[1]),
                        file_id,
                        repo_id,
                        category_id,
                    );
                }
            }
        }
    }

    ByteBpeModel {
        rules,
        stats,
        min_count,
    }
}

/// One row of the independent-repository comparison.
#[derive(Clone, Debug)]
pub struct EvaluationRow {
    /// Generator label.
    pub generator: String,
    /// Rule count, or 0 for non-BPE baselines.
    pub rules: usize,
    /// Split label.
    pub split: String,
    /// Evaluated pairs.
    pub pairs: usize,
    /// Data-only reuse (`G_data`).
    pub g_data: f64,
    /// Resync coverage.
    pub resync_coverage: f64,
    /// Fragmentation rate.
    pub fragmentation_rate: f64,
    /// Unit-loss rate.
    pub unit_loss: f64,
    /// Rules that applied at least once.
    pub applicable_rule_count: usize,
    /// Applicable rules / total rules.
    pub applicable_rule_ratio: f64,
    /// Pairs with at least one rule application / pairs.
    pub matched_pair_ratio: f64,
    /// Changed boundaries / boundary count.
    pub changed_boundary_ratio: f64,
    /// Training time in milliseconds (0 for baselines).
    pub train_ms: u128,
    /// Evaluation time in milliseconds.
    pub evaluate_ms: u128,
}

/// Full Byte-level BPE comparison report.
#[derive(Clone, Debug)]
pub struct ByteBpeReport {
    /// Training repositories.
    pub train_repos: Vec<String>,
    /// Validation repositories.
    pub validation_repos: Vec<String>,
    /// Test repositories.
    pub test_repos: Vec<String>,
    /// Rule counts swept.
    pub rule_counts: Vec<usize>,
    /// Byte budget used for training.
    pub max_train_bytes: usize,
    /// Chunk config parameters.
    pub config: String,
    /// All comparison rows.
    pub rows: Vec<EvaluationRow>,
    /// Provenance of the largest trained byte-level model.
    pub largest_rule_stats: Vec<RuleStat>,
}

/// Byte-level BPE chunker. Rules only create boundary candidates.
#[derive(Clone, Debug)]
pub struct ByteBpeChunker {
    rules: Vec<crate::bpe::MergeRule>,
    config: ChunkConfig,
    label: &'static str,
}

impl ByteBpeChunker {
    /// Builds a chunker from a trained model.
    pub fn new(model: &ByteBpeModel, config: ChunkConfig, label: &'static str) -> Self {
        Self {
            rules: model.rules.clone(),
            config,
            label,
        }
    }

    /// Builds a rule-free chunker with the same boundary-selection policy.
    pub fn base(config: ChunkConfig, label: &'static str) -> Self {
        Self {
            rules: Vec::new(),
            config,
            label,
        }
    }

    /// Applies rules once and returns `(unit end offsets, per-rule usage)`.
    ///
    /// Symbols and lengths are kept in flat vectors and swapped between rules,
    /// so no per-unit allocation happens inside the rule loop.
    pub fn apply_rules_ends(&self, data: &[u8]) -> (Vec<usize>, Vec<usize>) {
        let mut symbols: Vec<u64> = data.iter().map(|byte| u64::from(*byte)).collect();
        let mut lengths: Vec<usize> = vec![1; data.len()];
        let mut symbol_buffer: Vec<u64> = Vec::with_capacity(symbols.len());
        let mut length_buffer: Vec<usize> = Vec::with_capacity(lengths.len());
        let target_units = data.len().div_ceil(self.config.avg.max(1)).max(1);
        let mut usage = vec![0usize; self.rules.len()];

        for (index, rule) in self.rules.iter().enumerate() {
            if symbols.len() <= target_units {
                break;
            }
            symbol_buffer.clear();
            length_buffer.clear();
            let mut cursor = 0;
            while cursor < symbols.len() {
                if cursor + 1 < symbols.len()
                    && symbols[cursor] == rule.left
                    && symbols[cursor + 1] == rule.right
                {
                    let len = lengths[cursor] + lengths[cursor + 1];
                    if len <= self.config.max {
                        symbol_buffer.push(rule.merged);
                        length_buffer.push(len);
                        cursor += 2;
                        usage[index] += 1;
                        continue;
                    }
                }
                symbol_buffer.push(symbols[cursor]);
                length_buffer.push(lengths[cursor]);
                cursor += 1;
            }
            std::mem::swap(&mut symbols, &mut symbol_buffer);
            std::mem::swap(&mut lengths, &mut length_buffer);
        }

        let mut ends = Vec::with_capacity(lengths.len());
        let mut offset = 0usize;
        for length in lengths {
            offset += length;
            ends.push(offset);
        }
        (ends, usage)
    }

    /// Number of applications of each rule on one byte stream.
    pub fn rule_usage(&self, data: &[u8]) -> Vec<usize> {
        self.apply_rules_ends(data).1
    }

    /// Selects chunk ends from unit ends under the min/max constraints.
    pub fn chunk_ends(&self, data_len: usize, ends: &[usize]) -> Vec<usize> {
        if data_len == 0 {
            return Vec::new();
        }
        let candidates: BTreeSet<usize> = ends.iter().copied().collect();
        let mut result = Vec::new();
        let mut start = 0usize;
        while start < data_len {
            let max_end = (start + self.config.max).min(data_len);
            let min_end = (start + self.config.min).min(data_len).max(start + 1);
            let target = (start + self.config.avg).min(data_len);
            let chosen = candidates
                .range(min_end..=max_end)
                .min_by_key(|end| ((**end as i64 - target as i64).abs(), **end))
                .copied()
                .unwrap_or(max_end);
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

impl Chunker for ByteBpeChunker {
    fn name(&self) -> &'static str {
        self.label
    }

    fn params(&self) -> String {
        format!("{},rules={}", self.config.params(), self.rules.len())
    }

    fn bounds(&self) -> (usize, usize) {
        (self.config.min, self.config.max)
    }

    fn split(&self, data: &[u8]) -> Vec<Chunk> {
        if data.is_empty() {
            return Vec::new();
        }
        let (ends, _) = self.apply_rules_ends(data);
        let chunk_ends = self.chunk_ends(data.len(), &ends);
        let mut chunks = Vec::with_capacity(chunk_ends.len());
        let mut start = 0usize;
        for end in chunk_ends {
            chunks.push(Chunk::new(start, end - start));
            start = end;
        }
        assert_full_coverage(data.len(), &chunks);
        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{synthetic_corpus, Scale};

    fn labelled(corpus: Vec<CorpusFile>) -> Vec<(String, CorpusFile)> {
        corpus
            .into_iter()
            .map(|file| ("repo".to_string(), file))
            .collect()
    }

    #[test]
    fn training_records_frequency_provenance() {
        let config = ChunkConfig::new(1024, 4096, 16384).unwrap();
        let corpus = labelled(synthetic_corpus(11, Scale::Tiny));
        let model = train_byte_bpe(&corpus, config, 32, 1);
        assert!(!model.rules.is_empty());
        assert_eq!(model.rules.len(), model.stats.len());
        assert!(model.stats.iter().all(|stat| stat.frequency >= 1));
        assert!(model.stats.iter().all(|stat| stat.file_count >= 1));
        assert!(model.stats.iter().all(|stat| stat.repo_count == 1));
    }

    #[test]
    fn chunking_covers_data_and_respects_max() {
        let config = ChunkConfig::new(64, 256, 1024).unwrap();
        let corpus = labelled(synthetic_corpus(12, Scale::Tiny));
        let model = train_byte_bpe(&corpus, config, 16, 1);
        let chunker = ByteBpeChunker::new(&model, config, "test");
        for (_, file) in corpus {
            let chunks = chunker.split(&file.data);
            assert_full_coverage(file.data.len(), &chunks);
            assert!(chunks.iter().all(|chunk| chunk.len <= config.max));
        }
    }

    #[test]
    fn rule_usage_matches_rule_count() {
        let config = ChunkConfig::new(64, 256, 1024).unwrap();
        let corpus = labelled(synthetic_corpus(13, Scale::Tiny));
        let model = train_byte_bpe(&corpus, config, 16, 1);
        let chunker = ByteBpeChunker::new(&model, config, "test");
        assert_eq!(
            chunker.rule_usage(&corpus[0].1.data).len(),
            model.rules.len()
        );
    }

    #[test]
    fn sampled_training_caps_bytes() {
        let config = ChunkConfig::new(64, 256, 1024).unwrap();
        let corpus = labelled(synthetic_corpus(14, Scale::Tiny));
        let model = train_byte_bpe_sampled(&corpus, config, 16, 1, 64);
        assert!(model.rules.len() <= 16);
        assert!(model.stats.iter().all(|stat| stat.frequency > 0));
    }
}
