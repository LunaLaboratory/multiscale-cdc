//! Phase 3-A: deterministic online BPE updates with change-pair validation,
//! bootstrap lower confidence bound, per-metric gates, rollback, drift,
//! repository-level split, and final test evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::bpe::{rabin_micro, train_bpe, BpeChunker, BpeModel, BpeScore, MicroBase};
use crate::chunker::{ChunkConfig, Chunker};
use crate::dataset::{CorpusFile, Scale};
use crate::fragmentation::evaluate_fragmentation;
use crate::history::{evaluate_pair, extract_version_pairs, HistoryOptions, VersionPair};
use crate::journal::{ModelId, ModelJournal, PrequentialRecord};
use crate::rng::Rng;

/// Which bootstrap distribution the gate uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateBootstrap {
    /// Resample individual change pairs (current behavior).
    Pair,
    /// Resample whole repositories, keeping all their pairs together.
    RepoCluster,
}

impl GateBootstrap {
    /// Parses a CLI value.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "pair" => Some(Self::Pair),
            "repo" | "repo-cluster" | "cluster" => Some(Self::RepoCluster),
            _ => None,
        }
    }

    /// Stable report name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pair => "pair",
            Self::RepoCluster => "repo-cluster",
        }
    }
}

/// Phase 3-A configuration.
#[derive(Clone, Debug)]
pub struct Phase3Config {
    /// Scale label.
    pub scale: Scale,
    /// Final chunk bounds.
    pub config: ChunkConfig,
    /// Training corpus (all files are training data).
    pub corpus: Vec<CorpusFile>,
    /// Repositories whose files may feed the training corpus.
    pub train_repos: Vec<String>,
    /// Number of online update steps.
    pub steps: usize,
    /// Maximum learned rules per model.
    pub max_rules: usize,
    /// Minimum pair count.
    pub min_count: u64,
    /// Validation repositories. Never used for the final test evaluation.
    pub validation_repos: Vec<String>,
    /// Test repositories. Only used once, after all model decisions.
    pub test_repos: Vec<String>,
    /// Validation pair limits (applied per repository).
    pub history: HistoryOptions,
    /// Required LCB improvement in reuse.
    pub min_improvement: f64,
    /// Bootstrap iterations.
    pub bootstrap_iterations: usize,
    /// Bootstrap seed.
    pub bootstrap_seed: u64,
    /// Which bootstrap drives the gate.
    pub gate_bootstrap: GateBootstrap,
    /// Allowed drop in resync coverage.
    pub max_resync_drop: f64,
    /// Allowed increase in fragmentation rate.
    pub max_fragmentation_increase: f64,
    /// Allowed increase in unit-loss rate.
    pub max_unit_loss_increase: f64,
    /// Source label for the report.
    pub source: String,
}

/// Aggregate metrics for one model on one set of pairs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetricSet {
    /// Number of pairs.
    pub pairs: usize,
    /// Data-only reuse (`G_data`). Metadata-inclusive storage is not measured.
    pub g_data: f64,
    /// Fraction of pairs where a matching chunk reappeared after divergence.
    pub resync_coverage: f64,
    /// Merge-unit fragmentation rate.
    pub fragmentation_rate: f64,
    /// Fraction of old merge units not detected by the evaluator.
    pub unit_loss: f64,
}

/// One-time final evaluation on the held-out test repositories.
#[derive(Clone, Debug, Default)]
pub struct FinalEvaluation {
    /// All test pairs aggregated.
    pub overall: MetricSet,
    /// Metadata-inclusive storage reduction. Not measured yet.
    pub g_storage: Option<f64>,
    /// Metrics per test repository.
    pub by_repo: BTreeMap<String, MetricSet>,
    /// Metrics per file category.
    pub by_category: BTreeMap<String, MetricSet>,
}

/// Rule-application diagnostics for one candidate on one pair set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RuleDiagnostics {
    /// Total rules in the candidate model.
    pub rule_count: usize,
    /// Rules that applied at least once on any pair.
    pub applicable_rule_count: usize,
    /// `applicable_rule_count / rule_count`.
    pub applicable_rule_ratio: f64,
    /// Pairs where at least one rule applied.
    pub matched_pair_count: usize,
    /// `matched_pair_count / pair_count`.
    pub matched_pair_ratio: f64,
    /// Boundary offsets that differ from the rule-free base chunker.
    pub changed_boundary_count: usize,
    /// Changed boundaries divided by the larger boundary-set size.
    pub changed_boundary_ratio: f64,
    /// Diagnostics grouped by repository.
    pub by_repo: BTreeMap<String, GroupRuleDiagnostics>,
    /// Diagnostics grouped by file category.
    pub by_category: BTreeMap<String, GroupRuleDiagnostics>,
}

/// Per-group rule-application diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupRuleDiagnostics {
    /// Rules that applied in this group, divided by total rules.
    pub applicable_rule_ratio: f64,
    /// Pairs in this group where at least one rule applied.
    pub matched_pair_ratio: f64,
    /// Changed boundaries divided by the larger boundary-set size.
    pub changed_boundary_ratio: f64,
}

/// Bootstrap provenance recorded with every run.
#[derive(Clone, Debug)]
pub struct BootstrapInfo {
    /// RNG seed.
    pub seed: u64,
    /// Number of resamples.
    pub iterations: usize,
    /// Confidence interval construction.
    pub ci_method: String,
    /// Number of evaluated pairs.
    pub pair_count: usize,
    /// Number of distinct file paths behind those pairs.
    pub unique_paths: usize,
    /// Number of distinct repositories behind those pairs.
    pub repo_count: usize,
    /// How pairs were extracted.
    pub pair_extraction: String,
    /// How multiple adjacent versions of one file are handled.
    pub duplicate_policy: String,
    /// Which distribution the gate uses.
    pub gate_bootstrap: String,
}

/// One online step.
#[derive(Clone, Debug)]
pub struct Phase3Step {
    /// Step number.
    pub step: u64,
    /// Model used for the prequential prediction.
    pub model: ModelId,
    /// Rule count of the current model.
    pub rules: usize,
    /// Rule count of the candidate model.
    pub candidate_rules: usize,
    /// Training files seen so far.
    pub train_files: usize,
    /// Data-only reuse before the candidate (`G_data`).
    pub g_data_before: f64,
    /// Data-only reuse of the candidate (`G_data`).
    pub g_data_after: f64,
    /// Metadata-inclusive storage reduction. Not measured yet.
    pub g_storage: Option<f64>,
    /// Mean per-pair reuse delta.
    pub delta_g: f64,
    /// Pair-bootstrap 2.5% lower bound of the reuse delta.
    pub lcb_pair: f64,
    /// Repository-cluster bootstrap 2.5% lower bound.
    pub lcb_repo: f64,
    /// Path-cluster bootstrap 2.5% lower bound (adjacent versions grouped).
    pub lcb_path: f64,
    /// Lower bound actually used by the gate.
    pub lcb: f64,
    /// Recent validation reuse.
    pub recent: f64,
    /// Historical validation reuse.
    pub historical: f64,
    /// `|recent - historical|`.
    pub drift: f64,
    /// Candidate resync coverage minus current.
    pub delta_resync: f64,
    /// Candidate fragmentation rate minus current.
    pub delta_fragmentation: f64,
    /// Candidate unit-loss rate minus current.
    pub delta_unit_loss: f64,
    /// Candidate rule-application diagnostics on validation pairs.
    pub diagnostics: RuleDiagnostics,
    /// Whether the update was accepted.
    pub accepted: bool,
    /// Gate reason.
    pub reason: String,
}

/// Completed Phase 3-A run.
#[derive(Clone, Debug)]
pub struct Phase3Report {
    /// Source label.
    pub source: String,
    /// Repositories allowed to feed training.
    pub train_repos: Vec<String>,
    /// Validation repositories.
    pub validation_repos: Vec<String>,
    /// Test repositories (held out from every decision).
    pub test_repos: Vec<String>,
    /// Training file count.
    pub train_files: usize,
    /// Training bytes.
    pub train_bytes: u64,
    /// Validation pairs.
    pub validation_pairs: usize,
    /// Bootstrap provenance.
    pub bootstrap: BootstrapInfo,
    /// Final held-out evaluation, if test repos were provided.
    pub test: Option<FinalEvaluation>,
    /// Per-step records.
    pub steps: Vec<Phase3Step>,
    /// Append-only journal.
    pub journal: ModelJournal,
}

/// A version pair tagged with its repository and file category.
#[derive(Clone, Debug)]
struct LabelledPair {
    repo: String,
    path: String,
    category: String,
    pair: VersionPair,
}

/// Per-pair validation outcome.
#[derive(Clone, Debug)]
struct PairEval {
    repo: String,
    path: String,
    category: String,
    reused_bytes: u64,
    new_bytes: u64,
    resync: bool,
}

impl PairEval {
    fn reuse_rate(&self) -> f64 {
        if self.new_bytes == 0 {
            0.0
        } else {
            self.reused_bytes as f64 / self.new_bytes as f64
        }
    }
}

/// Validation result for one model.
#[derive(Clone, Debug)]
struct ModelValidation {
    pairs: Vec<PairEval>,
    fragmentation_rate: f64,
    unit_loss: f64,
    by_repo_frag: BTreeMap<String, (f64, f64)>,
    by_category_frag: BTreeMap<String, (f64, f64)>,
}

impl ModelValidation {
    fn reuse(&self, indices: &[usize]) -> f64 {
        let mut reused = 0u64;
        let mut total = 0u64;
        for &index in indices {
            if let Some(pair) = self.pairs.get(index) {
                reused += pair.reused_bytes;
                total += pair.new_bytes;
            }
        }
        if total == 0 {
            0.0
        } else {
            reused as f64 / total as f64
        }
    }

    fn resync_coverage(&self) -> f64 {
        if self.pairs.is_empty() {
            0.0
        } else {
            self.pairs.iter().filter(|pair| pair.resync).count() as f64 / self.pairs.len() as f64
        }
    }

    fn metric_set(&self) -> MetricSet {
        MetricSet {
            pairs: self.pairs.len(),
            g_data: self.reuse(&(0..self.pairs.len()).collect::<Vec<_>>()),
            resync_coverage: self.resync_coverage(),
            fragmentation_rate: self.fragmentation_rate,
            unit_loss: self.unit_loss,
        }
    }

    fn grouped(&self) -> (BTreeMap<String, MetricSet>, BTreeMap<String, MetricSet>) {
        // (reused bytes, new bytes, resync count, pair count)
        let mut repos: BTreeMap<String, (u64, u64, usize, usize)> = BTreeMap::new();
        let mut categories: BTreeMap<String, (u64, u64, usize, usize)> = BTreeMap::new();
        for pair in &self.pairs {
            let entry = repos.entry(pair.repo.clone()).or_insert((0, 0, 0, 0));
            entry.0 += pair.reused_bytes;
            entry.1 += pair.new_bytes;
            entry.2 += usize::from(pair.resync);
            entry.3 += 1;
            let entry = categories
                .entry(pair.category.clone())
                .or_insert((0, 0, 0, 0));
            entry.0 += pair.reused_bytes;
            entry.1 += pair.new_bytes;
            entry.2 += usize::from(pair.resync);
            entry.3 += 1;
        }
        let make = |map: BTreeMap<String, (u64, u64, usize, usize)>,
                    frags: &BTreeMap<String, (f64, f64)>| {
            map.into_iter()
                .map(|(key, (reused, total, resync, count))| {
                    let (fragmentation_rate, unit_loss) =
                        frags.get(&key).copied().unwrap_or((0.0, 0.0));
                    let value = if total == 0 {
                        0.0
                    } else {
                        reused as f64 / total as f64
                    };
                    (
                        key,
                        MetricSet {
                            pairs: count,
                            g_data: value,
                            resync_coverage: if count == 0 {
                                0.0
                            } else {
                                resync as f64 / count as f64
                            },
                            fragmentation_rate,
                            unit_loss,
                        },
                    )
                })
                .collect::<BTreeMap<String, MetricSet>>()
        };
        (
            make(repos, &self.by_repo_frag),
            make(categories, &self.by_category_frag),
        )
    }
}

impl Phase3Report {
    /// Runs the online loop.
    pub fn run(config: Phase3Config) -> Result<Self, String> {
        if config.corpus.is_empty() {
            return Err("phase3 requires a non-empty training corpus".to_string());
        }
        if config.validation_repos.is_empty() {
            return Err("phase3 requires at least one validation repository".to_string());
        }
        for repo in &config.test_repos {
            if config.validation_repos.contains(repo) {
                return Err(format!(
                    "test repository '{repo}' is also a validation repository"
                ));
            }
        }

        let mut pairs = collect_pairs(&config.validation_repos, &config.history)?;
        if pairs.is_empty() {
            return Err("phase3 validation requires version pairs".to_string());
        }
        let unique_paths = pairs
            .iter()
            .map(|pair| pair.path.as_str())
            .collect::<BTreeSet<_>>()
            .len();
        let repo_count = pairs
            .iter()
            .map(|pair| pair.repo.as_str())
            .collect::<BTreeSet<_>>()
            .len();
        let bootstrap = BootstrapInfo {
            seed: config.bootstrap_seed,
            iterations: config.bootstrap_iterations,
            ci_method: "nonparametric percentile, 2.5% lower bound".to_string(),
            pair_count: pairs.len(),
            unique_paths,
            repo_count,
            pair_extraction: "git log --all --raw --find-renames; dedup (old,new,path); per-repo max_commits/max_pairs/max_file_bytes"
                .to_string(),
            duplicate_policy: "all adjacent pairs kept; unique_paths reported; path and repo cluster bootstraps also computed"
                .to_string(),
            gate_bootstrap: config.gate_bootstrap.as_str().to_string(),
        };
        pairs.sort_by(|left, right| left.pair.id.cmp(&right.pair.id));
        let half = (pairs.len() / 2).max(1);
        let historical_indices: Vec<usize> = (0..half).collect();
        let recent_indices: Vec<usize> = (pairs.len().saturating_sub(half)..pairs.len()).collect();

        let steps = config.steps.max(1);
        let batch_size = (config.corpus.len() / steps).max(1);
        let mut train_files = 0usize;
        let mut journal = ModelJournal::new();
        let mut step_records = Vec::new();

        let initial = config.corpus.len().min(batch_size.max(1));
        train_files += initial;
        let first_model = train_model(
            &config.corpus[..initial],
            config.config,
            config.max_rules,
            config.min_count,
        );
        let mut current = journal.register(first_model, None);

        for step in 1..steps {
            let start = train_files;
            let end = (start + batch_size).min(config.corpus.len());
            if start >= end {
                break;
            }
            let current_model = journal
                .current_model()
                .cloned()
                .ok_or_else(|| "phase3 lost the current model".to_string())?;
            let before = evaluate_model(&current_model, config.config, &pairs);
            let recent = before.reuse(&recent_indices);
            let historical = before.reuse(&historical_indices);
            let drift = (recent - historical).abs();
            journal.record_prequential(PrequentialRecord {
                step: step as u64,
                model: current,
                recent,
                historical,
                drift,
            });

            let candidate = train_model(
                &config.corpus[..end],
                config.config,
                config.max_rules,
                config.min_count,
            );
            let after = evaluate_model(&candidate, config.config, &pairs);
            let diagnostics = diagnose_model(&candidate, config.config, &pairs);

            let deltas: Vec<f64> = before
                .pairs
                .iter()
                .zip(&after.pairs)
                .map(|(old, new)| new.reuse_rate() - old.reuse_rate())
                .collect();
            let delta_g = if deltas.is_empty() {
                0.0
            } else {
                deltas.iter().sum::<f64>() / deltas.len() as f64
            };
            let clustered: Vec<(String, f64)> = before
                .pairs
                .iter()
                .zip(&deltas)
                .map(|(pair, delta)| (pair.repo.clone(), *delta))
                .collect();
            let lcb_pair = bootstrap_lcb(
                &deltas,
                config.bootstrap_iterations,
                config.bootstrap_seed.wrapping_add(step as u64),
            );
            let lcb_repo = bootstrap_cluster_lcb(
                &clustered,
                config.bootstrap_iterations,
                config.bootstrap_seed.wrapping_add(step as u64),
            );
            let by_path: Vec<(String, f64)> = before
                .pairs
                .iter()
                .zip(&deltas)
                .map(|(pair, delta)| (pair.path.clone(), *delta))
                .collect();
            let lcb_path = bootstrap_cluster_lcb(
                &by_path,
                config.bootstrap_iterations,
                config.bootstrap_seed.wrapping_add(step as u64),
            );
            let lcb = match config.gate_bootstrap {
                GateBootstrap::Pair => lcb_pair,
                GateBootstrap::RepoCluster => lcb_repo,
            };
            let delta_resync = after.resync_coverage() - before.resync_coverage();
            let delta_fragmentation = after.fragmentation_rate - before.fragmentation_rate;
            let delta_unit_loss = after.unit_loss - before.unit_loss;

            let limits = GateLimits {
                min_improvement: config.min_improvement,
                max_resync_drop: config.max_resync_drop,
                max_fragmentation_increase: config.max_fragmentation_increase,
                max_unit_loss_increase: config.max_unit_loss_increase,
            };
            let (accepted, reason) = gate_decision(
                lcb,
                delta_resync,
                delta_fragmentation,
                delta_unit_loss,
                &limits,
            );

            let g_data_before = before.metric_set().g_data;
            let g_data_after = after.metric_set().g_data;
            let candidate_rules = candidate.rules.len();
            if accepted {
                let id = journal.commit_update(
                    step as u64,
                    format!("batch-{step}"),
                    candidate,
                    g_data_before,
                    g_data_after,
                );
                current = id;
            } else {
                journal.reject_update(
                    step as u64,
                    format!("batch-{step}"),
                    reason.clone(),
                    g_data_before,
                    g_data_after,
                );
            }

            step_records.push(Phase3Step {
                step: step as u64,
                model: current,
                rules: journal
                    .current_model()
                    .map(|model| model.rules.len())
                    .unwrap_or(0),
                candidate_rules,
                train_files: end,
                g_data_before,
                g_data_after,
                g_storage: None,
                delta_g,
                lcb_pair,
                lcb_repo,
                lcb_path,
                lcb,
                recent,
                historical,
                drift,
                delta_resync,
                delta_fragmentation,
                delta_unit_loss,
                diagnostics,
                accepted,
                reason,
            });
            train_files = end;
        }

        let test = if config.test_repos.is_empty() {
            None
        } else {
            let test_pairs = collect_pairs(&config.test_repos, &config.history)?;
            if test_pairs.is_empty() {
                return Err("phase3 test repositories yielded no version pairs".to_string());
            }
            let final_model = journal
                .current_model()
                .cloned()
                .ok_or_else(|| "phase3 lost the final model".to_string())?;
            let evaluation = evaluate_model(&final_model, config.config, &test_pairs);
            let (by_repo, by_category) = evaluation.grouped();
            Some(FinalEvaluation {
                overall: evaluation.metric_set(),
                g_storage: None,
                by_repo,
                by_category,
            })
        };

        Ok(Self {
            source: config.source,
            train_repos: config.train_repos,
            validation_repos: config.validation_repos,
            test_repos: config.test_repos,
            train_files: config.corpus.len(),
            train_bytes: config
                .corpus
                .iter()
                .map(|file| file.data.len() as u64)
                .sum(),
            validation_pairs: pairs.len(),
            bootstrap,
            test,
            steps: step_records,
            journal,
        })
    }
}

struct GateLimits {
    min_improvement: f64,
    max_resync_drop: f64,
    max_fragmentation_increase: f64,
    max_unit_loss_increase: f64,
}

fn gate_decision(
    lcb: f64,
    delta_resync: f64,
    delta_fragmentation: f64,
    delta_unit_loss: f64,
    limits: &GateLimits,
) -> (bool, String) {
    if lcb <= limits.min_improvement {
        return (
            false,
            format!(
                "LCB {lcb:.6} <= min improvement {:.6}",
                limits.min_improvement
            ),
        );
    }
    if delta_resync < -limits.max_resync_drop {
        return (
            false,
            format!(
                "resync drop {delta_resync:.6} exceeds {:.6}",
                limits.max_resync_drop
            ),
        );
    }
    if delta_fragmentation > limits.max_fragmentation_increase {
        return (
            false,
            format!(
                "fragmentation increase {delta_fragmentation:.6} exceeds {:.6}",
                limits.max_fragmentation_increase
            ),
        );
    }
    if delta_unit_loss > limits.max_unit_loss_increase {
        return (
            false,
            format!(
                "unit-loss increase {delta_unit_loss:.6} exceeds {:.6}",
                limits.max_unit_loss_increase
            ),
        );
    }
    (true, "accepted".to_string())
}

/// Deterministic bootstrap lower confidence bound (2.5th percentile of means).
pub fn bootstrap_lcb(samples: &[f64], iterations: usize, seed: u64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut rng = Rng::new(seed);
    let mut means = Vec::with_capacity(iterations.max(1));
    for _ in 0..iterations.max(1) {
        let mut sum = 0.0;
        for _ in 0..samples.len() {
            sum += samples[rng.below(samples.len())];
        }
        means.push(sum / samples.len() as f64);
    }
    means.sort_by(f64::total_cmp);
    let index = (means.len() * 25 / 1000).min(means.len() - 1);
    means[index]
}

/// Bootstrap lower bound that resamples whole clusters (repositories).
pub fn bootstrap_cluster_lcb(samples: &[(String, f64)], iterations: usize, seed: u64) -> f64 {
    let mut groups: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (cluster, value) in samples {
        groups.entry(cluster.as_str()).or_default().push(*value);
    }
    if groups.is_empty() {
        return 0.0;
    }
    let keys: Vec<String> = groups.keys().map(|key| key.to_string()).collect();
    let mut rng = Rng::new(seed);
    let mut means = Vec::with_capacity(iterations.max(1));
    for _ in 0..iterations.max(1) {
        let mut sum = 0.0;
        let mut count = 0usize;
        for _ in 0..keys.len() {
            let key = &keys[rng.below(keys.len())];
            if let Some(values) = groups.get(key.as_str()) {
                for value in values {
                    sum += value;
                    count += 1;
                }
            }
        }
        means.push(if count == 0 { 0.0 } else { sum / count as f64 });
    }
    means.sort_by(f64::total_cmp);
    let index = (means.len() * 25 / 1000).min(means.len() - 1);
    means[index]
}

fn collect_pairs(repos: &[String], options: &HistoryOptions) -> Result<Vec<LabelledPair>, String> {
    let mut all = Vec::new();
    for repo in repos {
        let pairs = extract_version_pairs(Path::new(repo), options)?;
        for pair in pairs {
            let path = pair.path.clone();
            let category = classify(&path, pair.binary);
            all.push(LabelledPair {
                repo: repo.clone(),
                path,
                category,
                pair,
            });
        }
    }
    Ok(all)
}

/// Coarse file category for per-category reporting.
fn classify(path: &str, binary: bool) -> String {
    let lower = path.to_ascii_lowercase();
    let extension = lower.rsplit_once('.').map(|(_, ext)| ext).unwrap_or("");
    match extension {
        "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "7z" | "jar" | "rar" | "zst" => {
            "archive".to_string()
        }
        "png" | "jpg" | "jpeg" | "gif" | "svg" | "webp" | "ico" | "bmp" | "mp3" | "wav" | "ogg"
        | "mp4" | "webm" | "pdf" => "media".to_string(),
        "json" | "jsonl" | "xml" | "yaml" | "yml" | "toml" | "proto" | "csv" | "tsv" | "ini" => {
            "structured".to_string()
        }
        _ if binary => "binary".to_string(),
        "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "c" | "h" | "cc" | "cpp" | "hpp" | "go"
        | "java" | "rb" | "sh" | "php" | "swift" | "kt" | "lua" | "zig" | "md" | "html" | "css" => {
            "source".to_string()
        }
        _ => "other".to_string(),
    }
}

fn train_model(
    corpus: &[CorpusFile],
    config: ChunkConfig,
    max_rules: usize,
    min_count: u64,
) -> BpeModel {
    let micro = rabin_micro(config);
    train_bpe(
        corpus,
        MicroBase::Rabin {
            min: micro.min,
            avg: micro.avg,
            max: micro.max,
        },
        BpeScore::Frequency,
        config.avg,
        max_rules,
        min_count,
    )
}

fn evaluate_model(
    model: &BpeModel,
    config: ChunkConfig,
    pairs: &[LabelledPair],
) -> ModelValidation {
    let chunker = BpeChunker::new(model.clone(), BpeScore::Frequency, config, "phase3");
    let mut pair_evals = Vec::with_capacity(pairs.len());
    for labelled in pairs {
        let stats = evaluate_pair(&chunker, &labelled.pair);
        pair_evals.push(PairEval {
            repo: labelled.repo.clone(),
            path: labelled.path.clone(),
            category: labelled.category.clone(),
            reused_bytes: stats.reused_bytes,
            new_bytes: stats.new_bytes,
            resync: stats.resync_distance.is_some(),
        });
    }
    let all: Vec<VersionPair> = pairs.iter().map(|pair| pair.pair.clone()).collect();
    let fragmentation = evaluate_fragmentation(&chunker, &all);
    let unit_loss = if fragmentation.units == 0 {
        0.0
    } else {
        fragmentation.lost as f64 / fragmentation.units as f64
    };
    let mut by_repo: BTreeMap<String, Vec<VersionPair>> = BTreeMap::new();
    let mut by_category: BTreeMap<String, Vec<VersionPair>> = BTreeMap::new();
    for labelled in pairs {
        by_repo
            .entry(labelled.repo.clone())
            .or_default()
            .push(labelled.pair.clone());
        by_category
            .entry(labelled.category.clone())
            .or_default()
            .push(labelled.pair.clone());
    }
    let frag_for = |values: &[VersionPair]| {
        let result = evaluate_fragmentation(&chunker, values);
        if result.units == 0 {
            (result.rate(), 0.0)
        } else {
            (result.rate(), result.lost as f64 / result.units as f64)
        }
    };
    ModelValidation {
        pairs: pair_evals,
        fragmentation_rate: fragmentation.rate(),
        unit_loss,
        by_repo_frag: by_repo
            .iter()
            .map(|(key, v)| (key.clone(), frag_for(v)))
            .collect(),
        by_category_frag: by_category
            .iter()
            .map(|(key, v)| (key.clone(), frag_for(v)))
            .collect(),
    }
}

#[derive(Default)]
struct DiagnosticAcc {
    used: Vec<usize>,
    pairs: usize,
    matched: usize,
    changed: usize,
    boundaries: usize,
}

impl DiagnosticAcc {
    fn with_rules(rules: usize) -> Self {
        Self {
            used: vec![0; rules],
            ..Self::default()
        }
    }

    fn add(&mut self, usage: &[usize], matched: bool, changed: usize, boundaries: usize) {
        for (slot, count) in self.used.iter_mut().zip(usage) {
            *slot += count;
        }
        self.pairs += 1;
        self.matched += usize::from(matched);
        self.changed += changed;
        self.boundaries += boundaries;
    }

    fn applicable_rule_count(&self) -> usize {
        self.used.iter().filter(|count| **count > 0).count()
    }

    fn group(&self, rule_count: usize) -> GroupRuleDiagnostics {
        GroupRuleDiagnostics {
            applicable_rule_ratio: if rule_count == 0 {
                0.0
            } else {
                self.applicable_rule_count() as f64 / rule_count as f64
            },
            matched_pair_ratio: if self.pairs == 0 {
                0.0
            } else {
                self.matched as f64 / self.pairs as f64
            },
            changed_boundary_ratio: if self.boundaries == 0 {
                0.0
            } else {
                self.changed as f64 / self.boundaries as f64
            },
        }
    }
}

fn boundary_set(chunker: &BpeChunker, data: &[u8]) -> BTreeSet<usize> {
    chunker
        .split(data)
        .iter()
        .map(|chunk| chunk.end())
        .collect()
}

/// Measures whether candidate rules apply at all, and whether applying them
/// actually moves chunk boundaries. These are deliberately separate signals.
fn diagnose_model(
    model: &BpeModel,
    config: ChunkConfig,
    pairs: &[LabelledPair],
) -> RuleDiagnostics {
    let rule_count = model.rules.len();
    let candidate = BpeChunker::new(model.clone(), BpeScore::Frequency, config, "phase3-diag");
    let base_model = BpeModel {
        base: model.base,
        target_avg: model.target_avg,
        rules: Vec::new(),
    };
    let base = BpeChunker::new(base_model, BpeScore::Frequency, config, "phase3-base");

    let mut overall = DiagnosticAcc::with_rules(rule_count);
    let mut by_repo: BTreeMap<String, DiagnosticAcc> = BTreeMap::new();
    let mut by_category: BTreeMap<String, DiagnosticAcc> = BTreeMap::new();

    for labelled in pairs {
        let usage = candidate.rule_usage(&labelled.pair.new);
        let matched = usage.iter().any(|count| *count > 0);
        let base_set = boundary_set(&base, &labelled.pair.new);
        let candidate_set = boundary_set(&candidate, &labelled.pair.new);
        let changed = base_set.symmetric_difference(&candidate_set).count();
        let boundaries = base_set.len().max(candidate_set.len());
        overall.add(&usage, matched, changed, boundaries);
        by_repo
            .entry(labelled.repo.clone())
            .or_insert_with(|| DiagnosticAcc::with_rules(rule_count))
            .add(&usage, matched, changed, boundaries);
        by_category
            .entry(labelled.category.clone())
            .or_insert_with(|| DiagnosticAcc::with_rules(rule_count))
            .add(&usage, matched, changed, boundaries);
    }

    let applicable_rule_count = overall.applicable_rule_count();
    RuleDiagnostics {
        rule_count,
        applicable_rule_count,
        applicable_rule_ratio: if rule_count == 0 {
            0.0
        } else {
            applicable_rule_count as f64 / rule_count as f64
        },
        matched_pair_count: overall.matched,
        matched_pair_ratio: if pairs.is_empty() {
            0.0
        } else {
            overall.matched as f64 / pairs.len() as f64
        },
        changed_boundary_count: overall.changed,
        changed_boundary_ratio: if overall.boundaries == 0 {
            0.0
        } else {
            overall.changed as f64 / overall.boundaries as f64
        },
        by_repo: by_repo
            .into_iter()
            .map(|(key, value)| (key, value.group(rule_count)))
            .collect(),
        by_category: by_category
            .into_iter()
            .map(|(key, value)| (key, value.group(rule_count)))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_is_bounded_and_deterministic() {
        let samples = [0.1, 0.2, 0.3, 0.4, 0.5];
        let a = bootstrap_lcb(&samples, 200, 7);
        let b = bootstrap_lcb(&samples, 200, 7);
        assert_eq!(a, b);
        assert!((0.1..=0.5).contains(&a));
    }

    #[test]
    fn cluster_bootstrap_is_bounded_and_deterministic() {
        let samples = vec![
            ("a".to_string(), 0.1),
            ("a".to_string(), 0.2),
            ("b".to_string(), 0.3),
            ("b".to_string(), 0.4),
        ];
        let a = bootstrap_cluster_lcb(&samples, 200, 7);
        let b = bootstrap_cluster_lcb(&samples, 200, 7);
        assert_eq!(a, b);
        assert!((0.1..=0.4).contains(&a));
    }

    #[test]
    fn gate_rejects_metric_degradation() {
        let limits = GateLimits {
            min_improvement: 0.0,
            max_resync_drop: 0.05,
            max_fragmentation_increase: 0.05,
            max_unit_loss_increase: 0.05,
        };
        let (accepted, _) = gate_decision(0.1, -0.2, 0.0, 0.0, &limits);
        assert!(!accepted);
        let (accepted, _) = gate_decision(0.1, -0.01, 0.0, 0.0, &limits);
        assert!(accepted);
    }

    #[test]
    fn category_classification_is_stable() {
        assert_eq!(classify("src/lib.rs", false), "source");
        assert_eq!(classify("data/config.json", false), "structured");
        assert_eq!(classify("assets/a.png", true), "media");
        assert_eq!(classify("pack.zip", true), "archive");
        assert_eq!(classify("blob.bin", true), "binary");
        assert_eq!(classify("unknown.zzz", false), "other");
    }
}
