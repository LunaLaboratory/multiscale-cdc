//! Real adjacent-version evaluation from Git history.
//!
//! Instead of generated mutations, this compares the old and new blobs of the
//! same path across commits. It measures chunk reuse and how quickly matching
//! chunks reappear after the first divergence, including renames and binary
//! updates.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::process::Command;

use crate::chunker::{Chunker, ChunkerSpec};
use crate::git::{head_commit, read_blob_objects};
use crate::metrics::SizeStats;
use crate::store::content_hash;

/// Limits for history extraction.
#[derive(Clone, Copy, Debug)]
pub struct HistoryOptions {
    /// Number of recent commits to inspect.
    pub max_commits: usize,
    /// Maximum number of old/new pairs to evaluate.
    pub max_pairs: usize,
    /// Maximum size of either version.
    pub max_file_bytes: u64,
}

impl Default for HistoryOptions {
    fn default() -> Self {
        Self {
            max_commits: 500,
            max_pairs: 500,
            max_file_bytes: 1024 * 1024,
        }
    }
}

/// Kind of change represented by a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChangeKind {
    /// Same path, modified content.
    Modify,
    /// Content moved to a new path.
    Rename,
}

impl ChangeKind {
    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            ChangeKind::Modify => "modify",
            ChangeKind::Rename => "rename",
        }
    }
}

/// One old/new version pair.
#[derive(Clone, Debug)]
pub struct VersionPair {
    /// Stable id derived from commit and path.
    pub id: String,
    /// New path.
    pub path: String,
    /// Old path (differs for renames).
    pub old_path: String,
    /// Change kind.
    pub change: ChangeKind,
    /// True when either side contains a NUL byte.
    pub binary: bool,
    /// Old content.
    pub old: Vec<u8>,
    /// New content.
    pub new: Vec<u8>,
}

struct RawChange {
    commit: String,
    old: String,
    new: String,
    old_path: String,
    new_path: String,
    change: ChangeKind,
}

/// Extracts adjacent old/new pairs from `repo`'s recent history.
pub fn extract_version_pairs(
    repo: &Path,
    options: &HistoryOptions,
) -> Result<Vec<VersionPair>, String> {
    let max_commits = options.max_commits.max(1).to_string();
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "log",
            "--all",
            "--format=commit:%H",
            "--raw",
            "--no-abbrev",
            "--find-renames",
            "--max-count",
        ])
        .arg(max_commits)
        .output()
        .map_err(|error| format!("git log: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git log failed in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let mut raw = Vec::new();
    let mut commit = String::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if let Some(value) = line.strip_prefix("commit:") {
            commit = value.trim().to_string();
            continue;
        }
        if !line.starts_with(':') {
            continue;
        }
        let Some((meta, paths)) = line.split_once('\t') else {
            continue;
        };
        let mut fields = meta.trim_start_matches(':').split_whitespace();
        let (Some(old_mode), Some(new_mode), Some(old), Some(new), Some(status)) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            continue;
        };
        if old_mode == "160000" || new_mode == "160000" {
            // Submodule gitlinks store commit ids, not blob contents.
            continue;
        }
        let status = status.as_bytes().first().copied().unwrap_or(b'?');
        let (old_path, new_path, change) = match status {
            b'M' => (paths.to_string(), paths.to_string(), ChangeKind::Modify),
            b'R' => {
                let mut parts = paths.split('\t');
                let (Some(old_path), Some(new_path)) = (parts.next(), parts.next()) else {
                    continue;
                };
                (
                    old_path.to_string(),
                    new_path.to_string(),
                    ChangeKind::Rename,
                )
            }
            _ => continue,
        };
        if old.chars().all(|ch| ch == '0') || new.chars().all(|ch| ch == '0') {
            continue;
        }
        if change == ChangeKind::Modify && old == new {
            continue;
        }
        raw.push(RawChange {
            commit: commit.clone(),
            old: old.to_string(),
            new: new.to_string(),
            old_path,
            new_path,
            change,
        });
    }

    // Keep one pair per (old blob, new blob, new path), most recent first.
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for change in raw {
        if seen.insert((
            change.old.clone(),
            change.new.clone(),
            change.new_path.clone(),
        )) {
            unique.push(change);
        }
    }

    // Fetch every blob in one batch.
    let mut ids: Vec<String> = Vec::new();
    let mut id_set = HashSet::new();
    for change in &unique {
        for id in [&change.old, &change.new] {
            if id_set.insert(id.clone()) {
                ids.push(id.clone());
            }
        }
    }
    let blobs = read_blob_objects(repo, &ids)?;

    let mut pairs = Vec::new();
    for change in unique {
        let (Some(old), Some(new)) = (blobs.get(&change.old), blobs.get(&change.new)) else {
            continue;
        };
        if old.is_empty()
            || new.is_empty()
            || old.len() as u64 > options.max_file_bytes
            || new.len() as u64 > options.max_file_bytes
        {
            continue;
        }
        if change.change == ChangeKind::Modify && old == new {
            continue;
        }
        let binary = old.contains(&0) || new.contains(&0);
        pairs.push(VersionPair {
            id: format!("{}/{}", short_commit(&change.commit), change.new_path),
            path: change.new_path,
            old_path: change.old_path,
            change: change.change,
            binary,
            old: old.clone(),
            new: new.clone(),
        });
        if pairs.len() >= options.max_pairs {
            break;
        }
    }

    Ok(pairs)
}

fn short_commit(commit: &str) -> &str {
    commit.get(..12).unwrap_or(commit)
}

/// Comparison result for one pair and one chunker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairStats {
    /// Old version bytes.
    pub old_bytes: u64,
    /// New version bytes.
    pub new_bytes: u64,
    /// Old chunk count.
    pub old_chunks: u64,
    /// New chunk count.
    pub new_chunks: u64,
    /// New bytes covered by chunks that also exist in the old version.
    pub reused_bytes: u64,
    /// New chunks that also exist in the old version.
    pub reused_chunks: u64,
    /// `reused_bytes / new_bytes`.
    pub reuse_rate: f64,
    /// Matching new bytes before the first divergence.
    pub prefix_match_bytes: u64,
    /// Offset of the first new chunk not present in the old version.
    pub first_divergence_offset: Option<u64>,
    /// Distance from the first divergence to the first matching chunk afterwards.
    pub resync_distance: Option<u64>,
    /// New-version chunk lengths (used for the aggregate distribution).
    pub new_chunk_sizes: Vec<usize>,
}

/// One pair result.
#[derive(Clone, Debug)]
pub struct PairRecord {
    /// Pair id.
    pub pair_id: String,
    /// Path.
    pub path: String,
    /// Change kind.
    pub change: String,
    /// Binary flag.
    pub binary: bool,
    /// Metrics.
    pub stats: PairStats,
}

/// Aggregate over pairs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairAggregate {
    /// Number of pairs.
    pub pairs: u64,
    /// Old bytes.
    pub old_bytes: u64,
    /// New bytes.
    pub new_bytes: u64,
    /// Old chunk count.
    pub old_chunks: u64,
    /// New chunk count.
    pub new_chunks: u64,
    /// Reused new bytes.
    pub reused_bytes: u64,
    /// Pairs with a measured resync distance.
    pub resync_count: u64,
    /// Sum of resync distances.
    pub resync_sum: u64,
    /// Pairs with no matching chunk after divergence.
    pub resync_none: u64,
}

impl PairAggregate {
    /// Adds one pair.
    pub fn add(&mut self, stats: &PairStats) {
        self.pairs += 1;
        self.old_bytes += stats.old_bytes;
        self.new_bytes += stats.new_bytes;
        self.old_chunks += stats.old_chunks;
        self.new_chunks += stats.new_chunks;
        self.reused_bytes += stats.reused_bytes;
        match stats.resync_distance {
            Some(distance) => {
                self.resync_count += 1;
                self.resync_sum += distance;
            }
            None => self.resync_none += 1,
        }
    }

    /// Byte reuse rate over the new versions.
    pub fn reuse_rate(&self) -> f64 {
        if self.new_bytes == 0 {
            0.0
        } else {
            self.reused_bytes as f64 / self.new_bytes as f64
        }
    }

    /// Mean resync distance.
    pub fn mean_resync_distance(&self) -> f64 {
        if self.resync_count == 0 {
            0.0
        } else {
            self.resync_sum as f64 / self.resync_count as f64
        }
    }

    /// Mean new-version chunk size.
    pub fn new_mean_chunk(&self) -> f64 {
        if self.new_chunks == 0 {
            0.0
        } else {
            self.new_bytes as f64 / self.new_chunks as f64
        }
    }

    /// Fraction of pairs where a matching chunk reappeared after divergence.
    pub fn resync_coverage(&self) -> f64 {
        if self.pairs == 0 {
            0.0
        } else {
            self.resync_count as f64 / self.pairs as f64
        }
    }
}

/// Results for one algorithm.
#[derive(Clone, Debug)]
pub struct HistoryAlgorithm {
    /// Algorithm name.
    pub name: String,
    /// Parameters.
    pub params: String,
    /// Per-pair records.
    pub records: Vec<PairRecord>,
    /// Overall aggregate.
    pub overall: PairAggregate,
    /// Aggregate by change kind.
    pub by_change: BTreeMap<String, PairAggregate>,
    /// Aggregate for text and binary pairs.
    pub by_binary: BTreeMap<String, PairAggregate>,
    /// New-version chunk size distribution.
    pub size: SizeStats,
}

/// Full history report.
#[derive(Clone, Debug)]
pub struct HistoryReport {
    /// Repository path as given on the command line.
    pub repository: String,
    /// Number of evaluated pairs.
    pub pair_count: usize,
    /// Repository HEAD at extraction time.
    pub head: Option<String>,
    /// Algorithm results.
    pub algorithms: Vec<HistoryAlgorithm>,
}

/// Evaluates every pair with every spec.
pub fn evaluate_history(
    repository: &str,
    pairs: &[VersionPair],
    specs: &[ChunkerSpec],
) -> HistoryReport {
    let chunkers: Vec<Box<dyn Chunker>> = specs.iter().map(|spec| spec.build()).collect();
    evaluate_history_chunkers(repository, pairs, &chunkers)
}

/// Evaluates every pair with already-built chunkers.
pub fn evaluate_history_chunkers(
    repository: &str,
    pairs: &[VersionPair],
    chunkers: &[Box<dyn Chunker>],
) -> HistoryReport {
    let mut algorithms = Vec::new();
    for chunker in chunkers {
        let (min, max) = chunker.bounds();
        let mut records = Vec::with_capacity(pairs.len());
        let mut overall = PairAggregate::default();
        let mut by_change: BTreeMap<String, PairAggregate> = BTreeMap::new();
        let mut by_binary: BTreeMap<String, PairAggregate> = BTreeMap::new();
        let mut new_sizes = Vec::new();

        for pair in pairs {
            let stats = evaluate_pair(chunker.as_ref(), pair);
            new_sizes.extend_from_slice(&stats.new_chunk_sizes);
            overall.add(&stats);
            by_change
                .entry(pair.change.as_str().to_string())
                .or_default()
                .add(&stats);
            by_binary
                .entry(if pair.binary { "binary" } else { "text" }.to_string())
                .or_default()
                .add(&stats);
            records.push(PairRecord {
                pair_id: pair.id.clone(),
                path: pair.path.clone(),
                change: pair.change.as_str().to_string(),
                binary: pair.binary,
                stats,
            });
        }

        algorithms.push(HistoryAlgorithm {
            name: chunker.name().to_string(),
            params: chunker.params(),
            records,
            overall,
            by_change,
            by_binary,
            size: SizeStats::from_sizes(&new_sizes, min, max),
        });
    }

    HistoryReport {
        repository: repository.to_string(),
        pair_count: pairs.len(),
        head: head_commit(Path::new(repository)),
        algorithms,
    }
}

/// Evaluates one old/new pair.
pub fn evaluate_pair(chunker: &dyn Chunker, pair: &VersionPair) -> PairStats {
    let old_chunks = chunker.split(&pair.old);
    let new_chunks = chunker.split(&pair.new);
    let old_hashes: HashSet<[u8; 32]> = old_chunks
        .iter()
        .map(|chunk| content_hash(&pair.old[chunk.offset..chunk.end()]))
        .collect();

    let mut stats = PairStats {
        old_bytes: pair.old.len() as u64,
        new_bytes: pair.new.len() as u64,
        old_chunks: old_chunks.len() as u64,
        new_chunks: new_chunks.len() as u64,
        new_chunk_sizes: new_chunks.iter().map(|chunk| chunk.len).collect(),
        ..PairStats::default()
    };

    let mut diverged = false;
    let mut first_divergence = None;
    for chunk in &new_chunks {
        let hash = content_hash(&pair.new[chunk.offset..chunk.end()]);
        let matching = old_hashes.contains(&hash);
        if matching {
            stats.reused_chunks += 1;
            stats.reused_bytes += chunk.len as u64;
            if !diverged {
                stats.prefix_match_bytes += chunk.len as u64;
            } else if stats.resync_distance.is_none() {
                stats.resync_distance = first_divergence.map(|start| (chunk.offset - start) as u64);
            }
        } else if !diverged {
            diverged = true;
            first_divergence = Some(chunk.offset);
            stats.first_divergence_offset = Some(chunk.offset as u64);
        }
    }

    if first_divergence.is_none() {
        stats.resync_distance = Some(0);
    }
    stats.reuse_rate = if stats.new_bytes == 0 {
        0.0
    } else {
        stats.reused_bytes as f64 / stats.new_bytes as f64
    };
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::ChunkConfig;

    fn pair(old: &[u8], new: &[u8]) -> VersionPair {
        VersionPair {
            id: "test".to_string(),
            path: "file".to_string(),
            old_path: "file".to_string(),
            change: ChangeKind::Modify,
            binary: false,
            old: old.to_vec(),
            new: new.to_vec(),
        }
    }

    #[test]
    fn identical_versions_fully_reuse() {
        let data: Vec<u8> = (0..100_000).map(|i| (i % 251) as u8).collect();
        let spec = ChunkerSpec::Gear(ChunkConfig::new(1024, 2048, 8192).unwrap());
        let chunker = spec.build();
        let stats = evaluate_pair(chunker.as_ref(), &pair(&data, &data));
        assert_eq!(stats.reused_bytes, stats.new_bytes);
        assert_eq!(stats.first_divergence_offset, None);
    }

    #[test]
    fn prefix_reuse_and_resync() {
        let old: Vec<u8> = (0..100_000).map(|i| (i % 251) as u8).collect();
        let mut new = old.clone();
        let start = 40_000;
        for byte in &mut new[start..start + 5000] {
            *byte = byte.wrapping_add(1);
        }
        let spec = ChunkerSpec::Gear(ChunkConfig::new(1024, 2048, 8192).unwrap());
        let chunker = spec.build();
        let stats = evaluate_pair(chunker.as_ref(), &pair(&old, &new));
        assert!(stats.prefix_match_bytes > 0);
        assert!(stats.reused_bytes > 0);
        let divergence = stats.first_divergence_offset.unwrap();
        assert!(divergence <= start as u64);
        assert!(start as u64 - divergence < 8192);
    }

    #[test]
    fn rename_pair_uses_content() {
        let old = vec![7u8; 10_000];
        let new = vec![7u8; 10_000];
        let spec = ChunkerSpec::Fixed { size: 4096 };
        let chunker = spec.build();
        let mut version = pair(&old, &new);
        version.change = ChangeKind::Rename;
        version.old_path = "old.txt".to_string();
        version.path = "new.txt".to_string();
        let stats = evaluate_pair(chunker.as_ref(), &version);
        assert_eq!(stats.reused_bytes, stats.new_bytes);
    }
}
