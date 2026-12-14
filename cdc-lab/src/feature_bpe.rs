//! 3-A.3: Feature-based BPE as an independent candidate generator.
//!
//! Initial symbols encode micro-unit properties instead of exact bytes or
//! exact content. Three tracks are kept separate so attribution stays clear:
//! Structural (size class + prefix/suffix), Statistical (entropy and byte
//! distribution), and Rolling (windowed fingerprint at the unit end).
//!
//! Diagnostics added here (symbol count, concentration, collision rate) are
//! descriptive statistics, not new loss functions.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::bpe::MergeRule;
use crate::chunker::{assert_full_coverage, Chunk, ChunkConfig, Chunker};
use crate::dataset::CorpusFile;

/// Independent feature track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureKind {
    /// Size class and first/last byte.
    Structural,
    /// Quantized entropy and byte distribution.
    Statistical,
    /// Quantized rolling fingerprint of the trailing window.
    Rolling,
}

impl FeatureKind {
    /// Parses a CLI value.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "structural" => Some(Self::Structural),
            "statistical" => Some(Self::Statistical),
            "rolling" => Some(Self::Rolling),
            _ => None,
        }
    }

    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Structural => "structural",
            Self::Statistical => "statistical",
            Self::Rolling => "rolling",
        }
    }

    /// All tracks in a stable order.
    pub const ALL: [Self; 3] = [Self::Structural, Self::Statistical, Self::Rolling];
}

/// Descriptive statistics of the feature symbol space.
#[derive(Clone, Debug, Default)]
pub struct FeatureDiagnostics {
    /// Distinct feature symbols observed in training.
    pub symbol_kinds: usize,
    /// Largest symbol frequency / total micro-units.
    pub top_symbol_share: f64,
    /// Distinct byte patterns mapped onto an already used symbol / patterns.
    pub collision_rate: f64,
    /// Number of distinct byte patterns seen.
    pub distinct_patterns: usize,
}

/// Provenance of one learned merge rule.
#[derive(Clone, Debug)]
pub struct RuleStat {
    /// Left symbol.
    pub left: u64,
    /// Right symbol.
    pub right: u64,
    /// Merged symbol.
    pub merged: u64,
    /// Adjacent occurrences in training.
    pub frequency: u64,
    /// Training files containing the pair.
    pub file_count: u64,
    /// Training repositories containing the pair.
    pub repo_count: u64,
    /// Training categories containing the pair.
    pub category_count: u64,
}

/// Trained feature-level BPE model.
#[derive(Clone, Debug)]
pub struct FeatureBpeModel {
    /// Feature track.
    pub kind: FeatureKind,
    /// Ordered merge rules.
    pub rules: Vec<MergeRule>,
    /// Rule provenance aligned with `rules`.
    pub stats: Vec<RuleStat>,
    /// Feature-space diagnostics.
    pub diagnostics: FeatureDiagnostics,
    /// Micro-unit size used for feature extraction.
    pub micro_size: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct PairAcc {
    total: u64,
}

type PairCounts = HashMap<(u64, u64), PairAcc>;

fn add_pair(counts: &mut PairCounts, pair: (u64, u64)) {
    counts
        .entry(pair)
        .and_modify(|acc| acc.total += 1)
        .or_insert(PairAcc { total: 1 });
}

fn remove_pair(counts: &mut PairCounts, pair: (u64, u64)) {
    let empty = match counts.get_mut(&pair) {
        Some(acc) => {
            acc.total = acc.total.saturating_sub(1);
            acc.total == 0
        }
        None => false,
    };
    if empty {
        counts.remove(&pair);
    }
}

fn micro_size(config: ChunkConfig) -> usize {
    // Small enough that a per-file training sample still contains many
    // adjacent micro-units; otherwise no adjacent feature pair can be learned.
    (config.avg / 32).max(64).min(config.max.max(64))
}

fn micro_ranges(len: usize, size: usize) -> Vec<(usize, usize)> {
    (0..len)
        .step_by(size)
        .map(|start| (start, (start + size).min(len)))
        .collect()
}

/// Quantized entropy in 0..16.
fn entropy_level(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut histogram = [0u32; 256];
    for byte in bytes {
        histogram[*byte as usize] += 1;
    }
    let total = bytes.len() as f64;
    let mut entropy = 0.0f64;
    for count in histogram {
        if count == 0 {
            continue;
        }
        let probability = count as f64 / total;
        entropy -= probability * probability.log2();
    }
    (entropy / 8.0 * 16.0).clamp(0.0, 15.0) as u64
}

fn feature_symbol(kind: FeatureKind, bytes: &[u8], micro: usize) -> u64 {
    match kind {
        FeatureKind::Structural => {
            let bucket = ((bytes.len() * 4) / micro).clamp(0, 3) as u64;
            let first = u64::from(bytes[0]);
            let last = u64::from(bytes[bytes.len() - 1]);
            (bucket << 16) | (first << 8) | last
        }
        FeatureKind::Statistical => {
            let mut histogram = [0u32; 256];
            let mut sum = 0u64;
            for byte in bytes {
                histogram[*byte as usize] += 1;
                sum += u64::from(*byte);
            }
            let distinct = histogram.iter().filter(|count| **count > 0).count() as u64;
            let distinct_bucket = (distinct * 16 / 256).min(15);
            let mean = (sum / bytes.len() as u64) * 16 / 256;
            let zeros = histogram[0] * 16 / bytes.len() as u32;
            (entropy_level(bytes) << 12)
                | ((zeros.min(15) as u64) << 8)
                | ((mean.min(15)) << 4)
                | distinct_bucket
        }
        FeatureKind::Rolling => {
            // Deterministic polynomial fingerprint over the trailing window.
            const WINDOW: usize = 32;
            const PRIME: u64 = 0x9e37_79b9_7f4a_7c15;
            let start = bytes.len().saturating_sub(WINDOW);
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for byte in &bytes[start..] {
                hash = hash.wrapping_mul(PRIME).wrapping_add(u64::from(*byte));
            }
            (hash >> 44) & 0xF_FFFF
        }
    }
}

fn feature_sequence(kind: FeatureKind, data: &[u8], micro: usize) -> Vec<u64> {
    micro_ranges(data.len(), micro)
        .into_iter()
        .map(|(start, end)| feature_symbol(kind, &data[start..end], micro))
        .collect()
}

/// Frequency-only training on feature symbols.
pub fn train_feature_bpe(
    corpus: &[(String, CorpusFile)],
    config: ChunkConfig,
    kind: FeatureKind,
    max_rules: usize,
    min_count: u64,
    max_bytes: usize,
) -> FeatureBpeModel {
    let micro = micro_size(config);
    let mut repo_ids: HashMap<&str, u32> = HashMap::new();
    let mut category_ids: HashMap<&str, u32> = HashMap::new();
    let mut next_repo = 0u32;
    let mut next_category = 0u32;
    let mut meta = Vec::with_capacity(corpus.len());
    let mut sequences = Vec::with_capacity(corpus.len());
    let mut symbols_by_pattern: HashMap<u64, HashSet<u64>> = HashMap::new();
    let mut symbol_freq: HashMap<u64, u64> = HashMap::new();
    let mut distinct_patterns: HashSet<u64> = HashSet::new();

    if corpus.is_empty() {
        return FeatureBpeModel {
            kind,
            rules: Vec::new(),
            stats: Vec::new(),
            diagnostics: FeatureDiagnostics::default(),
            micro_size: micro,
        };
    }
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
        sequences.push(feature_sequence(kind, &file.data[..take], micro));
        for (start, end) in micro_ranges(take, micro) {
            let bytes = &file.data[start..end];
            let pattern = crate::store::content_hash(bytes);
            let pattern_id = u64::from_le_bytes(pattern[..8].try_into().expect("8 bytes"));
            let symbol = feature_symbol(kind, bytes, micro);
            distinct_patterns.insert(pattern_id);
            symbols_by_pattern
                .entry(symbol)
                .or_default()
                .insert(pattern_id);
            *symbol_freq.entry(symbol).or_insert(0) += 1;
        }
    }

    let total_units: u64 = symbol_freq.values().sum();
    let diagnostics = FeatureDiagnostics {
        symbol_kinds: symbol_freq.len(),
        top_symbol_share: if total_units == 0 {
            0.0
        } else {
            symbol_freq.values().copied().max().unwrap_or(0) as f64 / total_units as f64
        },
        collision_rate: if distinct_patterns.is_empty() {
            0.0
        } else {
            let shared = symbols_by_pattern
                .values()
                .filter(|patterns| patterns.len() > 1)
                .map(|patterns| patterns.len() - 1)
                .sum::<usize>();
            (shared as f64 / distinct_patterns.len() as f64).min(1.0)
        },
        distinct_patterns: distinct_patterns.len(),
    };

    let mut counts: PairCounts = HashMap::new();
    for sequence in &sequences {
        for pair in sequence.windows(2) {
            add_pair(&mut counts, (pair[0], pair[1]));
        }
    }

    let mut rules = Vec::new();
    let mut stats = Vec::new();
    let mut total_units: usize = sequences.iter().map(Vec::len).sum();
    let target_units = total_units.div_ceil(config.avg.max(1)).max(1);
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
        rules.push(MergeRule {
            left,
            right,
            merged,
        });
        let mut file_count = 0u64;
        let mut repo_set = HashSet::new();
        let mut category_set = HashSet::new();
        for (file_index, sequence) in sequences.iter().enumerate() {
            if sequence
                .windows(2)
                .any(|window| (window[0], window[1]) == pair)
            {
                let (_, repo_id, category_id) = meta[file_index];
                file_count += 1;
                repo_set.insert(repo_id);
                category_set.insert(category_id);
            }
        }
        stats.push(RuleStat {
            left,
            right,
            merged,
            frequency,
            file_count,
            repo_count: repo_set.len() as u64,
            category_count: category_set.len() as u64,
        });

        for sequence in sequences.iter_mut() {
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
            for window in sequence.windows(2) {
                if window[0] == merged || window[1] == merged {
                    add_pair(&mut counts, (window[0], window[1]));
                }
            }
        }
    }

    FeatureBpeModel {
        kind,
        rules,
        stats,
        diagnostics,
        micro_size: micro,
    }
}

/// Feature-level BPE chunker. Rules only create boundary candidates.
#[derive(Clone, Debug)]
pub struct FeatureBpeChunker {
    kind: FeatureKind,
    micro: usize,
    rules: Vec<MergeRule>,
    config: ChunkConfig,
}

impl FeatureBpeChunker {
    /// Builds a chunker from a trained model.
    pub fn new(model: &FeatureBpeModel, config: ChunkConfig) -> Self {
        Self {
            kind: model.kind,
            micro: model.micro_size,
            rules: model.rules.clone(),
            config,
        }
    }

    /// Applies rules once and returns `(unit end offsets, per-rule usage)`.
    pub fn apply_rules_ends(&self, data: &[u8]) -> (Vec<usize>, Vec<usize>) {
        let mut symbols = feature_sequence(self.kind, data, self.micro);
        let mut ends = micro_ranges(data.len(), self.micro)
            .into_iter()
            .map(|(_, end)| end)
            .collect::<Vec<_>>();
        let mut symbol_buffer = Vec::with_capacity(symbols.len());
        let mut length_buffer = Vec::with_capacity(ends.len());
        let target_units = symbols.len().div_ceil(self.config.avg.max(1)).max(1);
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
                    let len = ends[cursor + 1] - if cursor == 0 { 0 } else { ends[cursor - 1] };
                    if len <= self.config.max {
                        symbol_buffer.push(rule.merged);
                        length_buffer.push(ends[cursor + 1]);
                        cursor += 2;
                        usage[index] += 1;
                        continue;
                    }
                }
                symbol_buffer.push(symbols[cursor]);
                length_buffer.push(ends[cursor]);
                cursor += 1;
            }
            std::mem::swap(&mut symbols, &mut symbol_buffer);
            std::mem::swap(&mut ends, &mut length_buffer);
        }
        (ends, usage)
    }

    /// Selects chunk ends from unit ends under min/max constraints.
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

impl Chunker for FeatureBpeChunker {
    fn name(&self) -> &'static str {
        self.kind.as_str()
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

/// One row of the 3-A.3 comparison.
#[derive(Clone, Debug)]
pub struct FeatureRow {
    /// Feature track name.
    pub generator: String,
    /// Rule count.
    pub rules: usize,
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
    /// Feature symbol kinds.
    pub symbol_kinds: usize,
    /// Top symbol share.
    pub top_symbol_share: f64,
    /// Feature collision rate.
    pub collision_rate: f64,
    /// Applicable rule count.
    pub applicable_rule_count: usize,
    /// Applicable rule ratio.
    pub applicable_rule_ratio: f64,
    /// Matched pair ratio.
    pub matched_pair_ratio: f64,
    /// Changed boundary ratio.
    pub changed_boundary_ratio: f64,
    /// Training milliseconds.
    pub train_ms: u128,
    /// Evaluation milliseconds.
    pub evaluate_ms: u128,
}

/// Full 3-A.3 report.
#[derive(Clone, Debug)]
pub struct FeatureBpeReport {
    /// Training repositories.
    pub train_repos: Vec<String>,
    /// Validation repositories.
    pub validation_repos: Vec<String>,
    /// Test repositories.
    pub test_repos: Vec<String>,
    /// Rule counts swept.
    pub rule_counts: Vec<usize>,
    /// Training byte budget.
    pub max_train_bytes: usize,
    /// Chunk configuration label.
    pub config: String,
    /// All rows.
    pub rows: Vec<FeatureRow>,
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
    fn tracks_produce_distinct_symbols() {
        let data: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();
        let micro = 256;
        let values = FeatureKind::ALL
            .iter()
            .map(|kind| feature_sequence(*kind, &data, micro))
            .collect::<Vec<_>>();
        assert!(values.iter().all(|sequence| sequence.len() == 16));
        assert_ne!(values[0], values[1]);
        assert_ne!(values[1], values[2]);
    }

    #[test]
    fn training_records_feature_diagnostics() {
        let config = ChunkConfig::new(64, 256, 1024).unwrap();
        let corpus = labelled(synthetic_corpus(21, Scale::Tiny));
        let model = train_feature_bpe(&corpus, config, FeatureKind::Structural, 16, 1, 512);
        assert!(model.rules.len() <= 16);
        assert!(model.diagnostics.symbol_kinds > 0);
        assert!((0.0..=1.0).contains(&model.diagnostics.collision_rate));
        assert!((0.0..=1.0).contains(&model.diagnostics.top_symbol_share));
    }

    #[test]
    fn chunking_covers_data_and_respects_max() {
        let config = ChunkConfig::new(64, 256, 1024).unwrap();
        let corpus = labelled(synthetic_corpus(22, Scale::Tiny));
        let model = train_feature_bpe(&corpus, config, FeatureKind::Statistical, 16, 1, 512);
        let chunker = FeatureBpeChunker::new(&model, config);
        for (_, file) in corpus {
            let chunks = chunker.split(&file.data);
            assert_full_coverage(file.data.len(), &chunks);
            assert!(chunks.iter().all(|chunk| chunk.len <= config.max));
        }
    }
}
