use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::env;
use std::path::Path;
use std::process;

use std::time::Instant;

use cdc_lab::bpe::{rabin_micro, train_bpe, BpeChunker, BpeScore, MicroBase};
use cdc_lab::byte_bpe::{
    train_byte_bpe_sampled, ByteBpeChunker, ByteBpeModel, ByteBpeReport, EvaluationRow,
};
use cdc_lab::calibrate::{calibrate_all, CalibrationOptions};
use cdc_lab::candidates::{
    bootstrap_ci, bootstrap_cluster_ci, boundary_disagreement, boundary_shift, diagnose_recovery,
    diagnose_resync, fastmod_remainder_checksum, multiscale_candidates,
    multiscale_candidates_independent, multiscale_candidates_optimized, multiscale_modulus,
    production_selection, rolling_interleaved_checksum, rolling_remainder_checksum,
    rolling_update_only, selected_fingerprint, single_window_candidates,
    single_window_candidates_fastmod, single_window_candidates_unrolled,
    single_window_candidates_vec, target_distance, union_btree, union_vec_sort, AblationReport,
    AblationRow, BenchReport, BenchRow, BootstrapReport, BootstrapRow, CandidateChunker,
    CandidateGenerator, CandidateReport, CandidateRow, CandidateStats, CategoryRow,
    ClassifierCheckReport, ClassifierCheckRow, CompressionFormatRow, CompressionRow, ControlReport,
    ControlRow, E2EReport, E2ERow, FastMod, FeatureSelection, FinalReport, FinalRow, HybridMode,
    HybridSelection, HybridStats, MicroReport, MicroRow, MicroStat, PairDiagRow, ParamSpec,
    ParamsReport, PatternReport, PatternRow, ProfileReport, ProfileRow, RecoveryReport,
    RecoveryRow, ResyncReport, ResyncRow, Scorer, Selection, StreamReport, StreamRow,
};
use cdc_lab::change_pattern::{classify as classify_change, ChangePattern};
use cdc_lab::chunker::{ChunkConfig, Chunker, ChunkerSpec};
use cdc_lab::dataset::{
    classify_path, load_corpus_dir_with_options, synthetic_corpus, CorpusFile, Scale,
};
use cdc_lab::evaluate::ScoreOptions;
use cdc_lab::feature_bpe::{
    train_feature_bpe, FeatureBpeChunker, FeatureBpeModel, FeatureBpeReport, FeatureKind,
    FeatureRow,
};
use cdc_lab::features::{
    conditional_information_gain, feature_raw, feature_value, CrossScaleReport, CrossScaleRow,
    FeatureKind as B1FeatureKind, FeatureProbeReport, FeatureProbeRow,
};
use cdc_lab::fragmentation::evaluate_fragmentation;
use cdc_lab::git::{load_git_blobs, GitCorpusOptions};
use cdc_lab::harness::{Experiment, ExperimentConfig};
use cdc_lab::history::{evaluate_history, evaluate_pair, extract_version_pairs, HistoryOptions};
use cdc_lab::pareto::{ParetoConfig, ParetoReport};
use cdc_lab::phase2::{Phase2Config, Phase2Report};
use cdc_lab::phase3::{GateBootstrap, Phase3Config, Phase3Report};
use cdc_lab::report::{
    write_ablation_report, write_bench_report, write_bootstrap_report, write_byte_bpe_report,
    write_calibration_report, write_candidates_report, write_classifier_check_report,
    write_control_report, write_cross_scale_report, write_e2e_report, write_feature_bpe_report,
    write_feature_probe_report, write_final_report, write_history_reports, write_micro_report,
    write_params_report, write_pareto_report, write_pattern_report, write_phase2_report,
    write_phase3_report, write_profile_report, write_recovery_report, write_reports,
    write_resync_report, write_stream_report, write_sweep_reports,
};
use cdc_lab::store::{content_hash, MetadataModel};
use cdc_lab::sweep::{SweepAlgorithm, SweepConfig, SweepReport};

#[cfg(windows)]
mod process_memory {
    use std::ffi::c_void;
    use std::mem;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    unsafe extern "C" {
        fn GetCurrentProcess() -> *mut c_void;
    }

    #[link(name = "psapi")]
    unsafe extern "C" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            length: u32,
        ) -> i32;
    }

    /// Process peak working set in KiB.
    pub fn peak_kib() -> u64 {
        unsafe {
            let mut counters: ProcessMemoryCounters = mem::zeroed();
            counters.cb = mem::size_of::<ProcessMemoryCounters>() as u32;
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) == 0 {
                return 0;
            }
            (counters.peak_working_set_size / 1024) as u64
        }
    }
}

#[cfg(not(windows))]
mod process_memory {
    /// Process peak working set is not available on this platform.
    pub fn peak_kib() -> u64 {
        0
    }
}

const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const DEFAULT_SWEEP_SIZES: [usize; 8] = [
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
];

fn main() {
    if let Err(error) = run() {
        eprintln!("cdc-lab: {error}");
        process::exit(2);
    }
}

fn usage() -> &'static str {
    "cdc-lab - content-defined chunking experiment harness

Usage:
  cdc-lab run [options]
  cdc-lab sweep [options]
  cdc-lab history --git-repo DIR [options]
  cdc-lab calibrate --target BYTES [options]
  cdc-lab pareto --git-repo DIR [options]
  cdc-lab phase2 --git-repo DIR [options]
  cdc-lab phase3 --git-repo DIR [options]
  cdc-lab bytebpe [options]
  cdc-lab featurebpe [options]
  cdc-lab candidates [options]
  cdc-lab bootstrap [options]
  cdc-lab resync [options]
  cdc-lab control [options]
  cdc-lab recovery [options]
  cdc-lab final [options]
  cdc-lab profile [options]
  cdc-lab microprofile [options]
  cdc-lab bench [options]
  cdc-lab streambench [options]
  cdc-lab e2e [options]
  cdc-lab pattern-eval [options]
  cdc-lab classifier-check [options]
  cdc-lab params [options]
  cdc-lab feature-probe [options]
  cdc-lab cross-scale-probe [options]
  cdc-lab feature-ablation [options]
  cdc-lab list
  cdc-lab help

Options for `run`:
  --out DIR             output directory (default: results/latest)
  --scale NAME          tiny | small | medium (default: small)
  --seed N              master seed (default: 42)
  --min BYTES           override minimum chunk size (supports 32k, 4m)
  --avg BYTES           override target average chunk size
  --max BYTES           override maximum chunk size
  --algos LIST          comma list: fixed,rabin,gear,fastcdc (default: all)
  --match-mean N        calibrate each algorithm to this mean before running
  --repeat N            repeat the run for median/p95 timing (default: 1)
  --corpus DIR          use files under DIR instead of the synthetic corpus
  --git-repo DIR        add historical blobs from DIR as a Git corpus
  --git-max-total-bytes N  limit total Git corpus bytes (default: 536870912)
  --git-max-blobs N     limit Git blob count (default: 50000)
  --max-file-bytes N    skip external/git files larger than N (default: 67108864)
  --include-git         include .git contents from the external corpus
  --no-variants         skip mutation workloads and stability metrics
  --no-boundaries       do not write boundaries.csv

Options for `sweep`:
  --out DIR             output directory (default: results/sweep)
  --sizes LIST          comma list of target sizes (default: 32k,64k,128k,
                        256k,512k,1m,2m,4m)
  --algos LIST          fixed (default) or fixed,rabin,gear,fastcdc
  --seed N              master seed (default: 42)
  --scale NAME          tiny | small | medium (default: small)
  --corpus DIR          use files under DIR instead of the synthetic corpus
  --git-repo DIR        add historical blobs from DIR as a Git corpus
  --git-max-total-bytes N  limit total Git corpus bytes (default: 536870912)
  --git-max-blobs N     limit Git blob count (default: 50000)
  --max-file-bytes N    skip external/git files larger than N
  --include-git         include .git contents from the external corpus
  --no-variants         skip mutation workloads and stability metrics

Options for `history` (real adjacent Git versions):
  --git-repo DIR        repository to inspect (required)
  --max-commits N       recent commits to scan (default: 500)
  --max-pairs N         maximum old/new pairs (default: 500)
  --max-file-bytes N    skip versions larger than N (default: 1048576)
  --match-mean N        calibrate each algorithm on the new versions
  --scale NAME / --min/--avg/--max   chunk bounds
  --algos LIST          fixed,rabin,gear,fastcdc (default: all)
  --out DIR             output directory (default: results/history)

Options for `calibrate`:
  --target BYTES        desired mean chunk size (required)
  --out DIR             output directory (default: results/calibration)
  --corpus DIR / --git-repo DIR / --git-max-* / --include-git
  --scale NAME / --min/--avg/--max / --algos LIST

Options for `pareto` (Phase 2 evaluation):
  --git-repo DIR        source corpus and first history repo (required)
  --corpus DIR          additional dedup corpus
  --out DIR             output directory (default: results/pareto)
  --max-commits N / --max-pairs N / --max-file-bytes N
  --match-mean N        calibrate before both experiments
  --repeat N            repeat dedup timing (default: 1)
  --baseline NAME       baseline for G_d (default: fixed)
  --alpha/--beta N      weights for G_s = alpha*R_c + beta*R_r
  --lambda N            coefficient for G_c = 1/(1+lambda*T)
  --w-d/--w-s/--w-c N   weights for the optional combined score
  --algos LIST / --scale / --min/--avg/--max
  --include-variants    include generated mutation workloads in dedup

Options for `phase2` (Rabin / BPE Frequency / Rabin+BPE / Rabin+doc-frequency):
  --git-repo DIR        training/dedup corpus and history repo (required)
  --corpus DIR          additional training/dedup corpus
  --avg BYTES           target chunk size for training and evaluation
  --max-rules N         learned merge rules per model (default: 512)
  --min-count N         minimum pair count for a rule (default: 2)
  --train-ratio F       fraction of files used for BPE training (default: 0.75)
  --max-commits/--max-pairs/--max-file-bytes
  --repeat N            repeated timing (default: 1)
  --baseline/--alpha/--beta/--lambda/--w-d/--w-s/--w-c
  --out DIR             output directory (default: results/phase2)

Options for `phase3` (online journal / prequential / rollback):
  --git-repo DIR        training corpus source (required)
  --validation-git-repo DIR  validation repo (repeatable; default: first --git-repo)
  --test-git-repo DIR   held-out test repo (repeatable, never used for decisions)
  --gate-bootstrap pair|repo  which LCB drives the gate (default: pair)
  --corpus DIR          additional training corpus
  --avg BYTES           target chunk size
  --steps N             online update steps (default: 4)
  --max-rules N         rules per model (default: 512)
  --min-count N         minimum pair count (default: 2)
  --max-commits N / --max-pairs N   validation pair limits
  --history-max-file-bytes N
  --min-improvement F   required LCB improvement (default: 0.0)
  --bootstrap N         bootstrap iterations (default: 200)
  --bootstrap-seed N    bootstrap seed (default: 42)
  --max-resync-drop F   allowed resync drop (default: 0.05)
  --max-frag-increase F allowed fragmentation increase (default: 0.05)
  --max-unit-loss-increase F allowed unit-loss increase (default: 0.05)
  --max-file-bytes N
  --out DIR             output directory (default: results/phase3)

Options for `bytebpe` (3-A.2 independent candidate generator):
  --train-git-repo DIR  training repo (repeatable)
  --corpus DIR          additional training corpus
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --rule-counts 32,64,128  rule-count sweep (default: 32,64,128,256,512,1024)
  --max-train-bytes N   training sample byte budget (default: 65536)
  --min/--avg/--max BYTES  chunk bounds
  --min-count N / --max-commits N / --max-pairs N
  --history-max-file-bytes N / --out DIR

Options for `featurebpe` (3-A.3 feature tracks):
  --feature structural|statistical|rolling  repeatable (default: all three)
  other options are the same as `bytebpe`

Options for `candidates` (boundary generator, no learning):
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --generator multiscale|transition  repeatable (default: both)
  --windows 16,64,256 / --window-sets '16,64,256;32,128'
  --modulus-factors 1,2,4
  --selection nearest,before,after,fingerprint,shuffled,inverse,combined,median,outlier
  --window N / --stride N / --threshold N / --min-gap N
  --min/--avg/--max BYTES
  --max-commits N / --max-pairs N / --history-max-file-bytes N / --out DIR

Options for `bootstrap` (paired delta vs fastcdc):
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --bootstrap N / --seed N / --min/--avg/--max BYTES
  --window-sets / --modulus-factors / --selection
  --max-commits / --max-pairs / --history-max-file-bytes / --out DIR

Options for `resync` (diagnose why resync is weak):
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --selection
  --max-commits / --max-pairs / --history-max-file-bytes / --out DIR

Options for `control` (boundary vs content effects):
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

Options for `final` (practical CDC evaluation):
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

Options for `profile` (P1 timing decomposition):
  --validation-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

Options for `microprofile` (candidate-generation sub-stages):
  --validation-git-repo DIR / --iterations N (default 9)
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

Options for `bench` (interleaved exact-variant comparison):
  --mode generation|rolling (default: generation)
  --validation-git-repo DIR / --rounds N / --warmup N
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

Options for `streambench` (independent-stream scaling):
  --validation-git-repo DIR / --stream-counts 1,2,4,8
  --rounds N / --warmup N / --windows / --out DIR

Options for `e2e` (stage timings on real pairs):
  --validation-git-repo DIR / --windows / --min/--avg/--max BYTES / --out DIR

Options for `pattern-eval` (change-pattern and category stratification):
  --validation-git-repo DIR / --test-git-repo DIR
  --windows / --min/--avg/--max BYTES / --out DIR

`run` writes run.json, summary.json, summary.md, dedup.csv, and optionally
boundaries.csv. `sweep` writes sweep.json, sweep.md, and sweep.csv.
`history` writes history.json, history.md, and history.csv.
`calibrate` writes calibration.json and calibration.md; `run --match-mean`
writes the same files next to its summary.
`pareto` writes pareto.json, pareto.md, and pareto.csv.
`phase2` writes phase2.json, phase2.md, and phase2.csv.
`phase3` writes phase3.json, phase3.md, and phase3.csv."
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "help".to_string());
    match command.as_str() {
        "run" => run_command(args.collect()),
        "sweep" => sweep_command(args.collect()),
        "history" => history_command(args.collect()),
        "calibrate" => calibrate_command(args.collect()),
        "pareto" => pareto_command(args.collect()),
        "phase2" => phase2_command(args.collect()),
        "phase3" => phase3_command(args.collect()),
        "bytebpe" => bytebpe_command(args.collect()),
        "featurebpe" => featurebpe_command(args.collect()),
        "candidates" => candidates_command(args.collect()),
        "bootstrap" => bootstrap_command(args.collect()),
        "resync" => resync_command(args.collect()),
        "control" => control_command(args.collect()),
        "recovery" => recovery_command(args.collect()),
        "final" => final_command(args.collect()),
        "profile" => profile_command(args.collect()),
        "microprofile" => microprofile_command(args.collect()),
        "bench" => bench_command(args.collect()),
        "streambench" => streambench_command(args.collect()),
        "e2e" => e2e_command(args.collect()),
        "pattern-eval" => pattern_eval_command(args.collect()),
        "classifier-check" => classifier_check_command(args.collect()),
        "params" => params_command(args.collect()),
        "feature-probe" => feature_probe_command(args.collect()),
        "cross-scale-probe" => cross_scale_command(args.collect()),
        "feature-ablation" => feature_ablation_command(args.collect()),
        "list" | "--list" => {
            println!("algorithms: fixed, rabin, gear, fastcdc");
            println!("scales: tiny, small, medium");
            println!("sweep sizes: 32k,64k,128k,256k,512k,1m,2m,4m");
            Ok(())
        }
        "help" | "--help" | "-h" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{}", usage())),
    }
}

fn run_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/latest".to_string();
    let mut scale = Scale::Small;
    let mut seed = 42u64;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut algos = None;
    let mut match_mean = None;
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut include_git = false;
    let mut include_variants = true;
    let mut collect_boundaries = true;
    let mut repeats = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value)
                    .ok_or_else(|| format!("unknown scale '{value}' (tiny|small|medium)"))?;
            }
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("invalid seed '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(
                    parse_size(&value).ok_or_else(|| format!("invalid --min value '{value}'"))?,
                );
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(
                    parse_size(&value).ok_or_else(|| format!("invalid --avg value '{value}'"))?,
                );
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(
                    parse_size(&value).ok_or_else(|| format!("invalid --max value '{value}'"))?,
                );
            }
            "--algos" => {
                algos = Some(take_value(&args, &mut i, "--algos")?);
            }
            "--match-mean" => {
                let value = take_value(&args, &mut i, "--match-mean")?;
                match_mean = Some(
                    parse_size(&value)
                        .ok_or_else(|| format!("invalid --match-mean value '{value}'"))?,
                );
            }
            "--corpus" => {
                corpus_dirs.push(take_value(&args, &mut i, "--corpus")?);
            }
            "--git-repo" => {
                git_repos.push(take_value(&args, &mut i, "--git-repo")?);
            }
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            "--no-variants" => {
                include_variants = false;
                i += 1;
            }
            "--no-boundaries" => {
                collect_boundaries = false;
                i += 1;
            }
            "--repeat" => {
                let value = take_value(&args, &mut i, "--repeat")?;
                repeats = value
                    .parse()
                    .map_err(|_| format!("invalid --repeat value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;

    let mut chunkers = build_chunkers(algos.as_deref(), config)?;

    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        true,
        seed,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    if let Some(target) = match_mean {
        let results = calibrate_all(&chunkers, &corpus, CalibrationOptions::new(target));
        write_calibration_report(&results, target, Path::new(&out_dir))?;
        for result in &results {
            println!(
                "  calibrated {:8} target={} mean={:.0} p50={} p95={}",
                result.algorithm,
                target,
                result.achieved.mean,
                result.achieved.p50,
                result.achieved.p95
            );
        }
        chunkers = results.iter().map(|result| result.spec).collect();
    }

    let experiment = Experiment::run(ExperimentConfig {
        seed,
        scale,
        chunkers,
        corpus,
        metadata: MetadataModel::default(),
        include_variants,
        collect_boundaries,
        repeats,
    });

    write_reports(&experiment, Path::new(&out_dir), collect_boundaries)?;

    println!(
        "wrote {out_dir} (seed={seed}, scale={}, files={}, bytes={})",
        scale.as_str(),
        experiment.manifest.len(),
        experiment.corpus_bytes
    );
    for report in &experiment.reports {
        println!(
            "  {:8} reduction={:7.2}% reuse={:7.2}% chunks={:8} mean={:8.0} MiB/s={:.2}",
            report.name,
            report.overall.storage_reduction * 100.0,
            report.overall.reuse_rate * 100.0,
            report.overall.input_chunks,
            report.overall.size.mean,
            report.throughput_mib_s
        );
    }
    Ok(())
}

fn calibrate_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/calibration".to_string();
    let mut target = None;
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut algos = None;
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut include_git = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--target" => {
                let value = take_value(&args, &mut i, "--target")?;
                target = Some(
                    parse_size(&value)
                        .ok_or_else(|| format!("invalid --target value '{value}'"))?,
                );
            }
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value)
                    .ok_or_else(|| format!("unknown scale '{value}' (tiny|small|medium)"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--algos" => algos = Some(take_value(&args, &mut i, "--algos")?),
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    let target = target.ok_or_else(|| "--target is required for calibrate".to_string())?;
    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let chunkers = build_chunkers(algos.as_deref(), config)?;

    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        true,
        42,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    let results = calibrate_all(&chunkers, &corpus, CalibrationOptions::new(target));
    write_calibration_report(&results, target, Path::new(&out_dir))?;
    println!("wrote {out_dir} (target={target}, files={})", corpus.len());
    for result in &results {
        println!(
            "  {:8} params={} mean={:.0} p50={} p95={} iterations={}",
            result.algorithm,
            result.params,
            result.achieved.mean,
            result.achieved.p50,
            result.achieved.p95,
            result.iterations
        );
    }
    Ok(())
}

fn history_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/history".to_string();
    let mut git_repos = Vec::new();
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut max_file_bytes = 1024 * 1024u64;
    let mut match_mean = None;
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut algos = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value)
                    .ok_or_else(|| format!("unknown scale '{value}' (tiny|small|medium)"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--algos" => algos = Some(take_value(&args, &mut i, "--algos")?),
            "--match-mean" => {
                let value = take_value(&args, &mut i, "--match-mean")?;
                match_mean = Some(
                    parse_size(&value)
                        .ok_or_else(|| format!("invalid --match-mean value '{value}'"))?,
                );
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    let repo = git_repos
        .into_iter()
        .next()
        .ok_or_else(|| "--git-repo is required for history".to_string())?;
    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let chunkers = build_chunkers(algos.as_deref(), config)?;

    let pairs = extract_version_pairs(
        Path::new(&repo),
        &HistoryOptions {
            max_commits,
            max_pairs,
            max_file_bytes,
        },
    )?;
    if pairs.is_empty() {
        return Err("no adjacent version pairs found".to_string());
    }

    let specs = if let Some(target) = match_mean {
        let corpus: Vec<CorpusFile> = pairs
            .iter()
            .map(|pair| CorpusFile {
                id: pair.id.clone(),
                category: classify_path(Path::new(&pair.path), pair.new.len() as u64),
                data: pair.new.clone(),
            })
            .collect();
        let results = calibrate_all(&chunkers, &corpus, CalibrationOptions::new(target));
        write_calibration_report(&results, target, Path::new(&out_dir))?;
        results.iter().map(|result| result.spec).collect()
    } else {
        chunkers
    };

    let report = evaluate_history(&repo, &pairs, &specs);
    write_history_reports(&report, Path::new(&out_dir))?;

    println!("wrote {out_dir} (repo={repo}, pairs={})", report.pair_count);
    for algorithm in &report.algorithms {
        println!(
            "  {:8} reuse={:7.2}% new_bytes={:10} mean={:7.0} resync_cov={:6.2}% resync_mean={:8.0} no_resync={}",
            algorithm.name,
            algorithm.overall.reuse_rate() * 100.0,
            algorithm.overall.new_bytes,
            algorithm.overall.new_mean_chunk(),
            algorithm.overall.resync_coverage() * 100.0,
            algorithm.overall.mean_resync_distance(),
            algorithm.overall.resync_none
        );
    }
    Ok(())
}

fn sweep_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/sweep".to_string();
    let mut seed = 42u64;
    let mut scale = Scale::Small;
    let mut sizes = DEFAULT_SWEEP_SIZES.to_vec();
    let mut algorithms = vec![SweepAlgorithm::Fixed];
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut include_git = false;
    let mut include_variants = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("invalid seed '{value}'"))?;
            }
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value)
                    .ok_or_else(|| format!("unknown scale '{value}' (tiny|small|medium)"))?;
            }
            "--sizes" => {
                let value = take_value(&args, &mut i, "--sizes")?;
                sizes = parse_sizes(&value)?;
            }
            "--algos" => {
                let value = take_value(&args, &mut i, "--algos")?;
                algorithms = parse_sweep_algorithms(&value)?;
            }
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            "--no-variants" => {
                include_variants = false;
                i += 1;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        true,
        seed,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    let report = SweepReport::run(SweepConfig {
        seed,
        scale,
        sizes,
        algorithms,
        corpus,
        metadata: MetadataModel::default(),
        include_variants,
    })?;
    write_sweep_reports(&report, Path::new(&out_dir))?;

    println!(
        "wrote {out_dir} (seed={seed}, scale={}, files={}, sizes={})",
        scale.as_str(),
        report.manifest.len(),
        report.sizes.len()
    );
    for row in &report.rows {
        println!(
            "  {:>9} {:8} reduction={:7.2}% reuse={:7.2}% mean={:8.0} chunks={:8}",
            row.size,
            row.algorithm,
            row.overall.storage_reduction * 100.0,
            row.overall.reuse_rate * 100.0,
            row.overall.size.mean,
            row.overall.input_chunks
        );
    }
    Ok(())
}

fn parse_size(value: &str) -> Option<usize> {
    let normalized = value.trim().to_ascii_lowercase();
    if let Some(number) = normalized
        .strip_suffix("kib")
        .or_else(|| normalized.strip_suffix('k'))
    {
        return number.parse::<usize>().ok().map(|value| value * 1024);
    }
    if let Some(number) = normalized
        .strip_suffix("mib")
        .or_else(|| normalized.strip_suffix('m'))
    {
        return number
            .parse::<usize>()
            .ok()
            .map(|value| value * 1024 * 1024);
    }
    normalized.parse().ok()
}

fn parse_sizes(value: &str) -> Result<Vec<usize>, String> {
    let mut sizes = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let size = parse_size(part).ok_or_else(|| format!("invalid size '{part}'"))?;
        if size == 0 {
            return Err("sizes must be greater than zero".to_string());
        }
        sizes.push(size);
    }
    if sizes.is_empty() {
        return Err("--sizes selected no sizes".to_string());
    }
    Ok(sizes)
}

fn parse_sweep_algorithms(value: &str) -> Result<Vec<SweepAlgorithm>, String> {
    let mut algorithms = Vec::new();
    for name in value.split(',') {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        algorithms.push(
            SweepAlgorithm::parse(name)
                .ok_or_else(|| format!("unknown sweep algorithm '{name}'"))?,
        );
    }
    if algorithms.is_empty() {
        return Err("--algos selected no algorithms".to_string());
    }
    Ok(algorithms)
}

fn take_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    let value = args
        .get(*index + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?
        .clone();
    *index += 2;
    Ok(value)
}

fn pareto_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/pareto".to_string();
    let mut seed = 42u64;
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut algos = None;
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = DEFAULT_MAX_FILE_BYTES;
    let mut include_git = false;
    let mut include_variants = false;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut repeat = 1usize;
    let mut match_mean = None;
    let mut baseline = "fixed".to_string();
    let mut alpha = None;
    let mut beta = None;
    let mut lambda = None;
    let mut weight_dedup = None;
    let mut weight_stability = None;
    let mut weight_efficiency = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("invalid --seed value '{value}'"))?;
            }
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--algos" => algos = Some(take_value(&args, &mut i, "--algos")?),
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            "--include-variants" => {
                include_variants = true;
                i += 1;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            "--match-mean" => {
                let value = take_value(&args, &mut i, "--match-mean")?;
                match_mean = Some(
                    parse_size(&value)
                        .ok_or_else(|| format!("invalid --match-mean value '{value}'"))?,
                );
            }
            "--repeat" => {
                let value = take_value(&args, &mut i, "--repeat")?;
                repeat = value
                    .parse()
                    .map_err(|_| format!("invalid --repeat value '{value}'"))?;
            }
            "--baseline" => baseline = take_value(&args, &mut i, "--baseline")?,
            "--alpha" => {
                let value = take_value(&args, &mut i, "--alpha")?;
                alpha = Some(parse_f64(&value, "--alpha")?);
            }
            "--beta" => {
                let value = take_value(&args, &mut i, "--beta")?;
                beta = Some(parse_f64(&value, "--beta")?);
            }
            "--lambda" => {
                let value = take_value(&args, &mut i, "--lambda")?;
                lambda = Some(parse_f64(&value, "--lambda")?);
            }
            "--w-d" => {
                let value = take_value(&args, &mut i, "--w-d")?;
                weight_dedup = Some(parse_f64(&value, "--w-d")?);
            }
            "--w-s" => {
                let value = take_value(&args, &mut i, "--w-s")?;
                weight_stability = Some(parse_f64(&value, "--w-s")?);
            }
            "--w-c" => {
                let value = take_value(&args, &mut i, "--w-c")?;
                weight_efficiency = Some(parse_f64(&value, "--w-c")?);
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    if git_repos.is_empty() {
        return Err("--git-repo is required for the history axes".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let chunkers = build_chunkers(algos.as_deref(), config)?;
    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        false,
        seed,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    let report = ParetoReport::run(ParetoConfig {
        seed,
        scale,
        chunkers,
        corpus,
        metadata: MetadataModel::default(),
        include_variants,
        repeats: repeat,
        history_repo: git_repos[0].clone(),
        history: HistoryOptions {
            max_commits,
            max_pairs,
            max_file_bytes: history_max_file_bytes,
        },
        match_mean,
        scores: ScoreOptions {
            baseline,
            alpha,
            beta,
            lambda,
            weight_dedup,
            weight_stability,
            weight_efficiency,
        },
    })?;
    write_pareto_report(&report, Path::new(&out_dir))?;

    println!(
        "wrote {out_dir} (seed={seed}, pairs={}, baseline={})",
        report.pair_count, report.baseline
    );
    for (index, point) in report.points.iter().enumerate() {
        println!(
            "  {:8} storage={:7.2}% Gd={:7.2}% Rc={:7.2}% Rr={:7.2}% MiB/s={:7.2} {}",
            point.raw.algorithm,
            point.raw.storage_reduction * 100.0,
            point.dedup_gain * 100.0,
            point.raw.reuse_rate * 100.0,
            point.raw.resync_coverage * 100.0,
            point.raw.throughput_mib_s,
            if report.pareto.contains(&index) {
                "pareto"
            } else {
                ""
            }
        );
    }
    Ok(())
}

fn parse_f64(value: &str, flag: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("invalid {flag} value '{value}'"))
}

fn phase2_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/phase2".to_string();
    let mut seed = 42u64;
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = 1024 * 1024u64;
    let mut include_git = false;
    let mut include_variants = false;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut repeat = 1usize;
    let mut max_rules = 512usize;
    let mut min_count = 2u64;
    let mut train_ratio = 0.75f64;
    let mut baseline = "rabin".to_string();
    let mut alpha = None;
    let mut beta = None;
    let mut lambda = None;
    let mut weight_dedup = None;
    let mut weight_stability = None;
    let mut weight_efficiency = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("invalid --seed value '{value}'"))?;
            }
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" | "--target" => {
                let flag = args[i].clone();
                let value = take_value(&args, &mut i, &flag)?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            "--include-variants" => {
                include_variants = true;
                i += 1;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--repeat" => {
                let value = take_value(&args, &mut i, "--repeat")?;
                repeat = value
                    .parse()
                    .map_err(|_| format!("invalid --repeat value '{value}'"))?;
            }
            "--max-rules" => {
                let value = take_value(&args, &mut i, "--max-rules")?;
                max_rules = value
                    .parse()
                    .map_err(|_| format!("invalid --max-rules value '{value}'"))?;
            }
            "--min-count" => {
                let value = take_value(&args, &mut i, "--min-count")?;
                min_count = value
                    .parse()
                    .map_err(|_| format!("invalid --min-count value '{value}'"))?;
            }
            "--train-ratio" => {
                let value = take_value(&args, &mut i, "--train-ratio")?;
                train_ratio = parse_f64(&value, "--train-ratio")?;
            }
            "--baseline" => baseline = take_value(&args, &mut i, "--baseline")?,
            "--alpha" => {
                let value = take_value(&args, &mut i, "--alpha")?;
                alpha = Some(parse_f64(&value, "--alpha")?);
            }
            "--beta" => {
                let value = take_value(&args, &mut i, "--beta")?;
                beta = Some(parse_f64(&value, "--beta")?);
            }
            "--lambda" => {
                let value = take_value(&args, &mut i, "--lambda")?;
                lambda = Some(parse_f64(&value, "--lambda")?);
            }
            "--w-d" => {
                let value = take_value(&args, &mut i, "--w-d")?;
                weight_dedup = Some(parse_f64(&value, "--w-d")?);
            }
            "--w-s" => {
                let value = take_value(&args, &mut i, "--w-s")?;
                weight_stability = Some(parse_f64(&value, "--w-s")?);
            }
            "--w-c" => {
                let value = take_value(&args, &mut i, "--w-c")?;
                weight_efficiency = Some(parse_f64(&value, "--w-c")?);
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    if git_repos.is_empty() {
        return Err("--git-repo is required for phase2 history".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        false,
        seed,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    let report = Phase2Report::run(Phase2Config {
        seed,
        scale,
        config,
        corpus,
        train_ratio,
        metadata: MetadataModel::default(),
        include_variants,
        repeats: repeat,
        history_repo: git_repos[0].clone(),
        history: HistoryOptions {
            max_commits,
            max_pairs,
            max_file_bytes,
        },
        max_rules,
        min_count,
        scores: ScoreOptions {
            baseline,
            alpha,
            beta,
            lambda,
            weight_dedup,
            weight_stability,
            weight_efficiency,
        },
    })?;
    write_phase2_report(&report, Path::new(&out_dir))?;

    println!(
        "wrote {out_dir} (seed={seed}, pairs={}, baseline={})",
        report.pair_count, report.baseline
    );
    for (index, point) in report.points.iter().enumerate() {
        println!(
            "  {:14} storage={:7.2}% Rc={:7.2}% Rr={:7.2}% median={:7.2}ms {}",
            point.raw.algorithm,
            point.raw.storage_reduction * 100.0,
            point.raw.reuse_rate * 100.0,
            point.raw.resync_coverage * 100.0,
            point.raw.timing.median_ms,
            if report.pareto.contains(&index) {
                "pareto"
            } else {
                ""
            }
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // comparison harness argument bundle
fn evaluate_byte_split(
    generator: &str,
    rules: usize,
    split: &str,
    config: ChunkConfig,
    chunker: &dyn Chunker,
    pairs: &[cdc_lab::history::VersionPair],
    byte_model: Option<&ByteBpeModel>,
    train_ms: u128,
) -> EvaluationRow {
    let started = Instant::now();
    let mut reused = 0u64;
    let mut new_bytes = 0u64;
    let mut resync = 0usize;
    for pair in pairs {
        let stats = evaluate_pair(chunker, pair);
        reused += stats.reused_bytes;
        new_bytes += stats.new_bytes;
        if stats.resync_distance.is_some() {
            resync += 1;
        }
    }
    let fragmentation = evaluate_fragmentation(chunker, pairs);
    let unit_loss = if fragmentation.units == 0 {
        0.0
    } else {
        fragmentation.lost as f64 / fragmentation.units as f64
    };

    let (applicable_rule_count, applicable_rule_ratio, matched_pair_ratio, changed_boundary_ratio) =
        match byte_model {
            Some(model) => {
                let candidate = ByteBpeChunker::new(model, config, "byte-diag");
                let base = ByteBpeChunker::base(config, "byte-base");
                let mut used = vec![0usize; model.rules.len()];
                let mut matched = 0usize;
                let mut changed = 0usize;
                let mut boundaries = 0usize;
                for pair in pairs {
                    let (candidate_ends, usage) = candidate.apply_rules_ends(&pair.new);
                    for (slot, count) in used.iter_mut().zip(&usage) {
                        *slot += *count;
                    }
                    if usage.iter().any(|count| *count > 0) {
                        matched += 1;
                    }
                    let a: BTreeSet<usize> = base
                        .split(&pair.new)
                        .iter()
                        .map(|chunk| chunk.end())
                        .collect();
                    let b: BTreeSet<usize> = candidate
                        .chunk_ends(pair.new.len(), &candidate_ends)
                        .into_iter()
                        .collect();
                    changed += a.symmetric_difference(&b).count();
                    boundaries += a.len().max(b.len());
                }
                let applicable = used.iter().filter(|count| **count > 0).count();
                (
                    applicable,
                    if model.rules.is_empty() {
                        0.0
                    } else {
                        applicable as f64 / model.rules.len() as f64
                    },
                    if pairs.is_empty() {
                        0.0
                    } else {
                        matched as f64 / pairs.len() as f64
                    },
                    if boundaries == 0 {
                        0.0
                    } else {
                        changed as f64 / boundaries as f64
                    },
                )
            }
            None => (0, 0.0, 0.0, 0.0),
        };

    EvaluationRow {
        generator: generator.to_string(),
        rules,
        split: split.to_string(),
        pairs: pairs.len(),
        g_data: if new_bytes == 0 {
            0.0
        } else {
            reused as f64 / new_bytes as f64
        },
        resync_coverage: if pairs.is_empty() {
            0.0
        } else {
            resync as f64 / pairs.len() as f64
        },
        fragmentation_rate: fragmentation.rate(),
        unit_loss,
        applicable_rule_count,
        applicable_rule_ratio,
        matched_pair_ratio,
        changed_boundary_ratio,
        train_ms,
        evaluate_ms: started.elapsed().as_millis(),
    }
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn bytebpe_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/bytebpe".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut train_repos = Vec::new();
    let mut corpus_dirs = Vec::new();
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut rule_counts = vec![32usize, 64, 128, 256, 512, 1024];
    let mut max_train_bytes = 64 * 1024usize;
    let mut min_count = 2u64;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--train-git-repo" => train_repos.push(take_value(&args, &mut i, "--train-git-repo")?),
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--rule-counts" => {
                let value = take_value(&args, &mut i, "--rule-counts")?;
                rule_counts = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --rule-counts value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--max-train-bytes" => {
                let value = take_value(&args, &mut i, "--max-train-bytes")?;
                max_train_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-train-bytes value '{value}'"))?;
            }
            "--min-count" => {
                let value = take_value(&args, &mut i, "--min-count")?;
                min_count = value
                    .parse()
                    .map_err(|_| format!("invalid --min-count value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("bytebpe requires both --validation-git-repo and --test-git-repo".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut validation_pairs = Vec::new();
    for repo in &validation_repos {
        validation_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let mut test_pairs = Vec::new();
    for repo in &test_repos {
        test_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    if validation_pairs.is_empty() || test_pairs.is_empty() {
        return Err("bytebpe requires version pairs in both validation and test repos".to_string());
    }

    let mut labelled: Vec<(String, CorpusFile)> = Vec::new();
    for dir in &corpus_dirs {
        for file in load_corpus_dir_with_options(Path::new(dir), max_file_bytes, false)? {
            labelled.push(("corpus".to_string(), file));
        }
    }
    for repo in &train_repos {
        let options = GitCorpusOptions {
            max_file_bytes,
            max_total_bytes: 16 * 1024 * 1024,
            max_blobs: 3000,
            max_versions_per_path: 16,
        };
        for file in load_git_blobs(Path::new(repo), &options)? {
            labelled.push((repo.clone(), file));
        }
    }
    if labelled.is_empty() {
        for file in synthetic_corpus(42, scale) {
            labelled.push(("synthetic".to_string(), file));
        }
    }

    let mut rows = Vec::new();
    let mut largest_rule_stats = Vec::new();
    for rules in &rule_counts {
        let started = Instant::now();
        let model = train_byte_bpe_sampled(&labelled, config, *rules, min_count, max_train_bytes);
        let train_ms = started.elapsed().as_millis();
        if model.rules.len() == *rules {
            largest_rule_stats = model.stats.clone();
        }
        let chunker = ByteBpeChunker::new(&model, config, "byte-bpe");
        rows.push(evaluate_byte_split(
            "byte-bpe",
            model.rules.len(),
            "validation",
            config,
            &chunker,
            &validation_pairs,
            Some(&model),
            train_ms,
        ));
        rows.push(evaluate_byte_split(
            "byte-bpe",
            model.rules.len(),
            "test",
            config,
            &chunker,
            &test_pairs,
            Some(&model),
            train_ms,
        ));
    }

    let corpus: Vec<CorpusFile> = labelled.iter().map(|(_, file)| file.clone()).collect();
    let micro = rabin_micro(config);
    let content_model = train_bpe(
        &corpus,
        MicroBase::Rabin {
            min: micro.min,
            avg: micro.avg,
            max: micro.max,
        },
        BpeScore::Frequency,
        config.avg,
        128,
        min_count,
    );
    let content = BpeChunker::new(content_model, BpeScore::Frequency, config, "content-bpe");
    rows.push(evaluate_byte_split(
        "content-bpe",
        128,
        "validation",
        config,
        &content,
        &validation_pairs,
        None,
        0,
    ));
    rows.push(evaluate_byte_split(
        "content-bpe",
        128,
        "test",
        config,
        &content,
        &test_pairs,
        None,
        0,
    ));
    for (spec, name) in [
        (ChunkerSpec::Rabin(config), "rabin"),
        (ChunkerSpec::FastCdc(config), "fastcdc"),
    ] {
        let chunker = spec.build();
        rows.push(evaluate_byte_split(
            name,
            0,
            "validation",
            config,
            chunker.as_ref(),
            &validation_pairs,
            None,
            0,
        ));
        rows.push(evaluate_byte_split(
            name,
            0,
            "test",
            config,
            chunker.as_ref(),
            &test_pairs,
            None,
            0,
        ));
    }

    let report = ByteBpeReport {
        train_repos,
        validation_repos,
        test_repos,
        rule_counts,
        max_train_bytes,
        config: format!("min={},avg={},max={}", config.min, config.avg, config.max),
        rows,
        largest_rule_stats,
    };
    write_byte_bpe_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, {} rule counts, val={} pairs, test={} pairs)",
        report.rows.len(),
        report.rule_counts.len(),
        validation_pairs.len(),
        test_pairs.len()
    );
    for row in &report.rows {
        println!(
            "  {:11} {:4} rules {:10} G_data={:.4} resync={:.4} frag={:.4} unit={:.4} appl={:.3} match={:.3} chg={:.3} train={}ms eval={}ms",
            row.generator,
            row.rules,
            row.split,
            row.g_data,
            row.resync_coverage,
            row.fragmentation_rate,
            row.unit_loss,
            row.applicable_rule_ratio,
            row.matched_pair_ratio,
            row.changed_boundary_ratio,
            row.train_ms,
            row.evaluate_ms
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // comparison harness argument bundle
fn evaluate_feature_split(
    generator: &str,
    rules: usize,
    split: &str,
    config: ChunkConfig,
    chunker: &dyn Chunker,
    pairs: &[cdc_lab::history::VersionPair],
    feature_model: Option<&FeatureBpeModel>,
    train_ms: u128,
) -> FeatureRow {
    let started = Instant::now();
    let mut reused = 0u64;
    let mut new_bytes = 0u64;
    let mut resync = 0usize;
    for pair in pairs {
        let stats = evaluate_pair(chunker, pair);
        reused += stats.reused_bytes;
        new_bytes += stats.new_bytes;
        if stats.resync_distance.is_some() {
            resync += 1;
        }
    }
    let fragmentation = evaluate_fragmentation(chunker, pairs);
    let unit_loss = if fragmentation.units == 0 {
        0.0
    } else {
        fragmentation.lost as f64 / fragmentation.units as f64
    };

    let (
        symbol_kinds,
        top_symbol_share,
        collision_rate,
        applicable,
        applicable_ratio,
        matched,
        changed,
    ) = match feature_model {
        Some(model) => {
            let candidate = FeatureBpeChunker::new(model, config);
            let mut used = vec![0usize; model.rules.len()];
            let mut matched_count = 0usize;
            let mut changed_count = 0usize;
            let mut boundaries = 0usize;
            for pair in pairs {
                let (candidate_ends, usage) = candidate.apply_rules_ends(&pair.new);
                for (slot, count) in used.iter_mut().zip(&usage) {
                    *slot += *count;
                }
                if usage.iter().any(|count| *count > 0) {
                    matched_count += 1;
                }
                let base_ends: Vec<usize> = (0..pair.new.len()).map(|index| index + 1).collect();
                let a: BTreeSet<usize> = candidate
                    .chunk_ends(pair.new.len(), &base_ends)
                    .into_iter()
                    .collect();
                let b: BTreeSet<usize> = candidate
                    .chunk_ends(pair.new.len(), &candidate_ends)
                    .into_iter()
                    .collect();
                changed_count += a.symmetric_difference(&b).count();
                boundaries += a.len().max(b.len());
            }
            let count = used.iter().filter(|value| **value > 0).count();
            (
                model.diagnostics.symbol_kinds,
                model.diagnostics.top_symbol_share,
                model.diagnostics.collision_rate,
                count,
                if model.rules.is_empty() {
                    0.0
                } else {
                    count as f64 / model.rules.len() as f64
                },
                if pairs.is_empty() {
                    0.0
                } else {
                    matched_count as f64 / pairs.len() as f64
                },
                if boundaries == 0 {
                    0.0
                } else {
                    changed_count as f64 / boundaries as f64
                },
            )
        }
        None => (0, 0.0, 0.0, 0, 0.0, 0.0, 0.0),
    };

    FeatureRow {
        generator: generator.to_string(),
        rules,
        split: split.to_string(),
        pairs: pairs.len(),
        g_data: if new_bytes == 0 {
            0.0
        } else {
            reused as f64 / new_bytes as f64
        },
        resync_coverage: if pairs.is_empty() {
            0.0
        } else {
            resync as f64 / pairs.len() as f64
        },
        fragmentation_rate: fragmentation.rate(),
        unit_loss,
        symbol_kinds,
        top_symbol_share,
        collision_rate,
        applicable_rule_count: applicable,
        applicable_rule_ratio: applicable_ratio,
        matched_pair_ratio: matched,
        changed_boundary_ratio: changed,
        train_ms,
        evaluate_ms: started.elapsed().as_millis(),
    }
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn featurebpe_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/featurebpe".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut train_repos = Vec::new();
    let mut corpus_dirs = Vec::new();
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut features = Vec::new();
    let mut rule_counts = vec![32usize, 64, 128, 256, 512, 1024];
    let mut max_train_bytes = 64 * 1024usize;
    let mut min_count = 2u64;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--feature" => {
                let value = take_value(&args, &mut i, "--feature")?;
                features.push(
                    FeatureKind::parse(&value)
                        .ok_or_else(|| format!("unknown --feature value '{value}'"))?,
                );
            }
            "--train-git-repo" => train_repos.push(take_value(&args, &mut i, "--train-git-repo")?),
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--rule-counts" => {
                let value = take_value(&args, &mut i, "--rule-counts")?;
                rule_counts = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --rule-counts value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--max-train-bytes" => {
                let value = take_value(&args, &mut i, "--max-train-bytes")?;
                max_train_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-train-bytes value '{value}'"))?;
            }
            "--min-count" => {
                let value = take_value(&args, &mut i, "--min-count")?;
                min_count = value
                    .parse()
                    .map_err(|_| format!("invalid --min-count value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if features.is_empty() {
        features.extend_from_slice(&FeatureKind::ALL);
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err(
            "featurebpe requires both --validation-git-repo and --test-git-repo".to_string(),
        );
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut validation_pairs = Vec::new();
    for repo in &validation_repos {
        validation_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let mut test_pairs = Vec::new();
    for repo in &test_repos {
        test_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    if validation_pairs.is_empty() || test_pairs.is_empty() {
        return Err("featurebpe requires version pairs in both splits".to_string());
    }

    let mut labelled: Vec<(String, CorpusFile)> = Vec::new();
    for dir in &corpus_dirs {
        for file in load_corpus_dir_with_options(Path::new(dir), max_file_bytes, false)? {
            labelled.push(("corpus".to_string(), file));
        }
    }
    for repo in &train_repos {
        let options = GitCorpusOptions {
            max_file_bytes,
            max_total_bytes: 16 * 1024 * 1024,
            max_blobs: 3000,
            max_versions_per_path: 16,
        };
        for file in load_git_blobs(Path::new(repo), &options)? {
            labelled.push((repo.clone(), file));
        }
    }
    if labelled.is_empty() {
        for file in synthetic_corpus(42, scale) {
            labelled.push(("synthetic".to_string(), file));
        }
    }

    let mut rows = Vec::new();
    for kind in &features {
        for rules in &rule_counts {
            let started = Instant::now();
            let model =
                train_feature_bpe(&labelled, config, *kind, *rules, min_count, max_train_bytes);
            let train_ms = started.elapsed().as_millis();
            let chunker = FeatureBpeChunker::new(&model, config);
            rows.push(evaluate_feature_split(
                kind.as_str(),
                model.rules.len(),
                "validation",
                config,
                &chunker,
                &validation_pairs,
                Some(&model),
                train_ms,
            ));
            rows.push(evaluate_feature_split(
                kind.as_str(),
                model.rules.len(),
                "test",
                config,
                &chunker,
                &test_pairs,
                Some(&model),
                train_ms,
            ));
        }
    }
    for (spec, name) in [
        (ChunkerSpec::Rabin(config), "rabin"),
        (ChunkerSpec::FastCdc(config), "fastcdc"),
    ] {
        let chunker = spec.build();
        rows.push(evaluate_feature_split(
            name,
            0,
            "validation",
            config,
            chunker.as_ref(),
            &validation_pairs,
            None,
            0,
        ));
        rows.push(evaluate_feature_split(
            name,
            0,
            "test",
            config,
            chunker.as_ref(),
            &test_pairs,
            None,
            0,
        ));
    }

    let report = FeatureBpeReport {
        train_repos,
        validation_repos,
        test_repos,
        rule_counts,
        max_train_bytes,
        config: format!("min={},avg={},max={}", config.min, config.avg, config.max),
        rows,
    };
    write_feature_bpe_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, val={} pairs, test={} pairs)",
        report.rows.len(),
        validation_pairs.len(),
        test_pairs.len()
    );
    for row in &report.rows {
        println!(
            "  {:11} {:4} rules {:10} G_data={:.4} resync={:.4} frag={:.4} unit={:.4} appl={:.3} chg={:.3} symbols={} collide={:.3} train={}ms",
            row.generator,
            row.rules,
            row.split,
            row.g_data,
            row.resync_coverage,
            row.fragmentation_rate,
            row.unit_loss,
            row.applicable_rule_ratio,
            row.changed_boundary_ratio,
            row.symbol_kinds,
            row.collision_rate,
            row.train_ms
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // comparison harness argument bundle
fn evaluate_candidate_split(
    chunker: &CandidateChunker,
    generator: &str,
    split: &str,
    pairs: &[cdc_lab::history::VersionPair],
) -> CandidateRow {
    let started = Instant::now();
    let mut reused = 0u64;
    let mut new_bytes = 0u64;
    let mut resync = 0usize;
    let mut density = 0.0f64;
    let mut gap_mean = 0.0f64;
    let mut gap_p50 = 0.0f64;
    let mut gap_p95 = 0.0f64;
    let mut balance = 0.0f64;
    let mut selected_gap_mean = 0.0f64;
    let mut selected_gap_p50 = 0.0f64;
    let mut selected_gap_p95 = 0.0f64;
    let mut selected_bias = 0.0f64;
    let mut target_distance_sum = 0.0f64;
    let mut fingerprint_sum = 0.0f64;
    let mut disagreement_sum = 0.0f64;
    let mut shift_sum = 0.0f64;
    for pair in pairs {
        let stats = evaluate_pair(chunker, pair);
        reused += stats.reused_bytes;
        new_bytes += stats.new_bytes;
        if stats.resync_distance.is_some() {
            resync += 1;
        }
        let candidates = chunker.candidates(&pair.new);
        let candidate_stats = CandidateStats::from(&candidates, pair.new.len());
        let ends = chunker.chunk_ends(&pair.new, &candidates);
        let selected = CandidateStats::from(&ends, pair.new.len());
        target_distance_sum += target_distance(&ends, chunker.config().avg);
        fingerprint_sum += selected_fingerprint(&pair.new, &ends);
        if chunker.selection() == Selection::Before || chunker.selection().uses_fingerprint() {
            let alternative = if chunker.selection() == Selection::Before {
                Selection::Fingerprint
            } else {
                Selection::Before
            };
            let other = chunker.with_selection(alternative);
            let other_ends = other.chunk_ends(&pair.new, &other.candidates(&pair.new));
            disagreement_sum += boundary_disagreement(&ends, &other_ends);
            let old_ends = chunker.chunk_ends(&pair.old, &chunker.candidates(&pair.old));
            shift_sum += boundary_shift(&old_ends, &ends, pair.old.len(), pair.new.len());
        }
        density += candidate_stats.density;
        gap_mean += candidate_stats.gap_mean;
        gap_p50 += candidate_stats.gap_p50;
        gap_p95 += candidate_stats.gap_p95;
        balance += candidate_stats.quartile_balance;
        selected_gap_mean += selected.gap_mean;
        selected_gap_p50 += selected.gap_p50;
        selected_gap_p95 += selected.gap_p95;
        selected_bias += selected.quartile_balance;
    }
    let fragmentation = evaluate_fragmentation(chunker, pairs);
    let count = pairs.len().max(1) as f64;
    CandidateRow {
        generator: generator.to_string(),
        split: split.to_string(),
        pairs: pairs.len(),
        g_data: if new_bytes == 0 {
            0.0
        } else {
            reused as f64 / new_bytes as f64
        },
        resync_coverage: if pairs.is_empty() {
            0.0
        } else {
            resync as f64 / pairs.len() as f64
        },
        fragmentation_rate: fragmentation.rate(),
        unit_loss: if fragmentation.units == 0 {
            0.0
        } else {
            fragmentation.lost as f64 / fragmentation.units as f64
        },
        density: density / count,
        gap_mean: gap_mean / count,
        gap_p50: gap_p50 / count,
        gap_p95: gap_p95 / count,
        quartile_balance: balance / count,
        selected_gap_mean: selected_gap_mean / count,
        selected_gap_p50: selected_gap_p50 / count,
        selected_gap_p95: selected_gap_p95 / count,
        selected_bias: selected_bias / count,
        target_distance: target_distance_sum / count,
        selected_fingerprint: fingerprint_sum / count,
        disagreement: disagreement_sum / count,
        old_new_shift: shift_sum / count,
        evaluate_ms: started.elapsed().as_millis(),
    }
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn candidates_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/candidates".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut generators = Vec::new();
    let mut windows = vec![16usize, 64, 256];
    let mut window_sets: Vec<Vec<usize>> = Vec::new();
    let mut modulus_factors = vec![1usize];
    let mut selections: Vec<Selection> = Vec::new();
    let mut window = 64usize;
    let mut stride = 16usize;
    let mut threshold = 2u64;
    let mut min_gap = 2048usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--generator" => generators.push(take_value(&args, &mut i, "--generator")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--window-sets" => {
                let value = take_value(&args, &mut i, "--window-sets")?;
                window_sets = value
                    .split(';')
                    .map(|group| {
                        group
                            .split(',')
                            .map(|part| {
                                part.trim()
                                    .parse::<usize>()
                                    .map_err(|_| format!("invalid --window-sets value '{value}'"))
                            })
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factors = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --modulus-factors value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--selection" => {
                let value = take_value(&args, &mut i, "--selection")?;
                selections.push(
                    Selection::parse(&value)
                        .ok_or_else(|| format!("unknown --selection value '{value}'"))?,
                );
            }
            "--window" => {
                let value = take_value(&args, &mut i, "--window")?;
                window = value
                    .parse()
                    .map_err(|_| format!("invalid --window value '{value}'"))?;
            }
            "--stride" => {
                let value = take_value(&args, &mut i, "--stride")?;
                stride = value
                    .parse()
                    .map_err(|_| format!("invalid --stride value '{value}'"))?;
            }
            "--threshold" => {
                let value = take_value(&args, &mut i, "--threshold")?;
                threshold = value
                    .parse()
                    .map_err(|_| format!("invalid --threshold value '{value}'"))?;
            }
            "--min-gap" => {
                let value = take_value(&args, &mut i, "--min-gap")?;
                min_gap = value
                    .parse()
                    .map_err(|_| format!("invalid --min-gap value '{value}'"))?;
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if generators.is_empty() {
        generators.extend_from_slice(&["multiscale".to_string(), "transition".to_string()]);
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("candidates requires --validation-git-repo and --test-git-repo".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut validation_pairs = Vec::new();
    for repo in &validation_repos {
        validation_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let mut test_pairs = Vec::new();
    for repo in &test_repos {
        test_pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    if validation_pairs.is_empty() || test_pairs.is_empty() {
        return Err("candidates requires version pairs in both splits".to_string());
    }

    let mut rows = Vec::new();
    let mut params = Vec::new();
    let mut configs: Vec<(CandidateGenerator, Selection, String)> = Vec::new();
    let window_sets = if window_sets.is_empty() {
        vec![windows.clone()]
    } else {
        window_sets
    };
    let selections = if selections.is_empty() {
        vec![Selection::Nearest]
    } else {
        selections
    };
    for name in &generators {
        match name.as_str() {
            "multiscale" => {
                for set in &window_sets {
                    for factor in &modulus_factors {
                        for selection in &selections {
                            let generator = CandidateGenerator::MultiScale {
                                windows: set.clone(),
                                modulus_factor: *factor,
                            };
                            let label = format!(
                                "multiscale/w={}/x{}/{}",
                                set.iter()
                                    .map(|value| value.to_string())
                                    .collect::<Vec<_>>()
                                    .join("-"),
                                factor,
                                selection.as_str()
                            );
                            configs.push((generator, *selection, label));
                        }
                    }
                }
            }
            "transition" => {
                for selection in &selections {
                    let generator = CandidateGenerator::Transition {
                        window,
                        stride,
                        threshold,
                        min_gap,
                    };
                    let label = format!("transition/{}", selection.as_str());
                    configs.push((generator, *selection, label));
                }
            }
            other => return Err(format!("unknown --generator value '{other}'")),
        }
    }
    for (generator, selection, label) in configs {
        params.push(format!("{} {}", generator.params(), selection.as_str()));
        let chunker = CandidateChunker::new(generator, selection, config);
        rows.push(evaluate_candidate_split(
            &chunker,
            &label,
            "validation",
            &validation_pairs,
        ));
        rows.push(evaluate_candidate_split(
            &chunker,
            &label,
            "test",
            &test_pairs,
        ));
    }
    for (spec, name) in [
        (ChunkerSpec::Rabin(config), "rabin"),
        (ChunkerSpec::FastCdc(config), "fastcdc"),
    ] {
        let chunker = spec.build();
        for (split, pairs) in [("validation", &validation_pairs), ("test", &test_pairs)] {
            let mut reused = 0u64;
            let mut new_bytes = 0u64;
            let mut resync = 0usize;
            for pair in pairs {
                let stats = evaluate_pair(chunker.as_ref(), pair);
                reused += stats.reused_bytes;
                new_bytes += stats.new_bytes;
                if stats.resync_distance.is_some() {
                    resync += 1;
                }
            }
            let fragmentation = evaluate_fragmentation(chunker.as_ref(), pairs);
            rows.push(CandidateRow {
                generator: name.to_string(),
                split: split.to_string(),
                pairs: pairs.len(),
                g_data: if new_bytes == 0 {
                    0.0
                } else {
                    reused as f64 / new_bytes as f64
                },
                resync_coverage: if pairs.is_empty() {
                    0.0
                } else {
                    resync as f64 / pairs.len() as f64
                },
                fragmentation_rate: fragmentation.rate(),
                unit_loss: if fragmentation.units == 0 {
                    0.0
                } else {
                    fragmentation.lost as f64 / fragmentation.units as f64
                },
                density: 0.0,
                gap_mean: 0.0,
                gap_p50: 0.0,
                gap_p95: 0.0,
                quartile_balance: 0.0,
                selected_gap_mean: 0.0,
                selected_gap_p50: 0.0,
                selected_gap_p95: 0.0,
                selected_bias: 0.0,
                target_distance: 0.0,
                selected_fingerprint: 0.0,
                disagreement: 0.0,
                old_new_shift: 0.0,
                evaluate_ms: 0,
            });
        }
    }

    let report = CandidateReport {
        validation_repos,
        test_repos,
        config: format!("min={},avg={},max={}", config.min, config.avg, config.max),
        generators: params,
        rows,
    };
    write_candidates_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, val={} pairs, test={} pairs)",
        report.rows.len(),
        validation_pairs.len(),
        test_pairs.len()
    );
    for row in &report.rows {
        println!(
            "  {:11} {:10} G_data={:.4} resync={:.4} frag={:.4} unit={:.4} density={:.5} gap={:.0} bias={:.3}",
            row.generator,
            row.split,
            row.g_data,
            row.resync_coverage,
            row.fragmentation_rate,
            row.unit_loss,
            row.density,
            row.gap_mean,
            row.quartile_balance
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn bootstrap_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/bootstrap".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![16usize, 64, 256];
    let mut modulus_factor = 2usize;
    let mut selection = production_selection();
    let mut baseline_name = "fastcdc".to_string();
    let mut iterations = 160usize;
    let mut seed = 42u64;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--selection" => {
                let value = take_value(&args, &mut i, "--selection")?;
                selection = Selection::parse(&value)
                    .ok_or_else(|| format!("unknown selection '{value}'"))?;
            }
            "--baseline" => baseline_name = take_value(&args, &mut i, "--baseline")?,
            "--bootstrap" => {
                let value = take_value(&args, &mut i, "--bootstrap")?;
                iterations = value
                    .parse()
                    .map_err(|_| format!("invalid --bootstrap value '{value}'"))?;
            }
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value
                    .parse()
                    .map_err(|_| format!("invalid --seed value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("bootstrap requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let candidate = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        selection,
        config,
    );
    let baseline_spec = match baseline_name.as_str() {
        "fastcdc" => ChunkerSpec::FastCdc(config),
        "rabin" => ChunkerSpec::Rabin(config),
        other => return Err(format!("unknown --baseline value '{other}'")),
    };
    let baseline = baseline_spec.build();

    let mut rows = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut labelled = Vec::new();
        for repo in repos {
            for pair in extract_version_pairs(Path::new(repo), &history)? {
                labelled.push((repo.clone(), pair));
            }
        }
        let mut deltas = Vec::new();
        let mut paths = Vec::new();
        let mut repo_ids = Vec::new();
        let mut candidate_sum = 0u64;
        let mut candidate_total = 0u64;
        let mut baseline_sum = 0u64;
        let mut baseline_total = 0u64;
        for (repo, pair) in &labelled {
            let a = evaluate_pair(&candidate, pair);
            let b = evaluate_pair(baseline.as_ref(), pair);
            let a_rate = if a.new_bytes == 0 {
                0.0
            } else {
                a.reused_bytes as f64 / a.new_bytes as f64
            };
            let b_rate = if b.new_bytes == 0 {
                0.0
            } else {
                b.reused_bytes as f64 / b.new_bytes as f64
            };
            deltas.push(a_rate - b_rate);
            paths.push(pair.path.clone());
            repo_ids.push(repo.clone());
            candidate_sum += a.reused_bytes;
            candidate_total += a.new_bytes;
            baseline_sum += b.reused_bytes;
            baseline_total += b.new_bytes;
        }
        let pair_ci = bootstrap_ci(&deltas, iterations, seed);
        let path_samples: Vec<(String, f64)> = paths
            .iter()
            .zip(&deltas)
            .map(|(path, delta)| (path.clone(), *delta))
            .collect();
        let repo_samples: Vec<(String, f64)> = repo_ids
            .iter()
            .zip(&deltas)
            .map(|(repo, delta)| (repo.clone(), *delta))
            .collect();
        let path_ci = bootstrap_cluster_ci(&path_samples, iterations, seed);
        let repo_ci = bootstrap_cluster_ci(&repo_samples, iterations, seed);
        let path_count = paths
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let repo_count = repo_ids
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        for (name, ci, clusters) in [
            ("pair", pair_ci, deltas.len()),
            ("path", path_ci, path_count),
            ("repo", repo_ci, repo_count),
        ] {
            rows.push(BootstrapRow {
                split: split.to_string(),
                estimator: name.to_string(),
                clusters,
                pairs: deltas.len(),
                delta_mean: ci.mean,
                delta_lcb: ci.lcb,
                delta_ucb: ci.ucb,
                candidate_g: if candidate_total == 0 {
                    0.0
                } else {
                    candidate_sum as f64 / candidate_total as f64
                },
                baseline_g: if baseline_total == 0 {
                    0.0
                } else {
                    baseline_sum as f64 / baseline_total as f64
                },
            });
        }
    }

    let report = BootstrapReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{},selection={}",
            config.min,
            config.avg,
            config.max,
            windows,
            modulus_factor,
            selection.as_str()
        ),
        baseline: baseline_name,
        iterations,
        seed,
        rows,
    };
    write_bootstrap_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, {} resamples, seed={})",
        report.rows.len(),
        iterations,
        seed
    );
    for row in &report.rows {
        println!(
            "  {:10} {:6} clusters={:3} ΔG={:+.4} CI=[{:+.4},{:+.4}] candidate={:.4} baseline={:.4}",
            row.split,
            row.estimator,
            row.clusters,
            row.delta_mean,
            row.delta_lcb,
            row.delta_ucb,
            row.candidate_g,
            row.baseline_g
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn resync_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/resync".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut selection = production_selection();
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--selection" => {
                let value = take_value(&args, &mut i, "--selection")?;
                selection = Selection::parse(&value)
                    .ok_or_else(|| format!("unknown selection '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("resync requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        selection,
        config,
    );
    let algorithms: Vec<(String, Box<dyn Chunker>)> = vec![
        ("multiscale".to_string(), Box::new(multiscale)),
        ("rabin".to_string(), ChunkerSpec::Rabin(config).build()),
        ("fastcdc".to_string(), ChunkerSpec::FastCdc(config).build()),
    ];

    let mut rows = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut pairs = Vec::new();
        for repo in repos {
            pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
        }
        for (name, chunker) in &algorithms {
            let mut displacement = 0.0f64;
            let mut displacement_p50 = 0.0f64;
            let mut displacement_p95 = 0.0f64;
            let mut delay = 0.0f64;
            let mut delay_conditional = 0.0f64;
            let mut sustained_count = 0usize;
            let mut density = 0.0f64;
            let mut signed_offset = 0.0f64;
            let mut abs_offset = 0.0f64;
            let mut consecutive_change = 0.0f64;
            let mut accumulation = 0.0f64;
            let mut mismatch_boundary_total = 0u64;
            let mut mismatch_content_total = 0u64;
            let mut class_a = 0.0f64;
            let mut class_b = 0.0f64;
            let mut class_c = 0.0f64;
            let mut class_d = 0.0f64;
            let mut changed_ratio = 0.0f64;
            let mut changed_chunks = 0.0f64;
            let mut overlap = 0.0f64;
            let mut reuse_loss = 0.0f64;
            let mut reused = 0u64;
            let mut new_bytes = 0u64;
            let mut resynced = 0usize;
            for pair in &pairs {
                let diagnostic = diagnose_resync(chunker.as_ref(), pair);
                displacement += diagnostic.displacement_mean;
                displacement_p50 += diagnostic.displacement_p50;
                displacement_p95 += diagnostic.displacement_p95;
                delay += diagnostic.sustained_delay;
                if diagnostic.has_sustained_resync {
                    delay_conditional += diagnostic.sustained_delay;
                    sustained_count += 1;
                }
                density += diagnostic.density_change;
                signed_offset += diagnostic.signed_offset_mean;
                abs_offset += diagnostic.signed_offset_abs_mean;
                consecutive_change += diagnostic.consecutive_change_mean;
                accumulation += diagnostic.accumulation_ratio;
                mismatch_boundary_total += diagnostic.mismatch_boundary_bytes;
                mismatch_content_total += diagnostic.mismatch_content_bytes;
                class_a += diagnostic.class_a_ratio;
                class_b += diagnostic.class_b_ratio;
                class_c += diagnostic.class_c_ratio;
                class_d += diagnostic.class_d_ratio;
                changed_ratio += diagnostic.changed_byte_ratio;
                changed_chunks += diagnostic.changed_chunk_count as f64;
                overlap += diagnostic.boundary_overlap;
                reuse_loss += diagnostic.reuse_loss_near_change;
                reused += (diagnostic.reuse * pair.new.len() as f64) as u64;
                new_bytes += pair.new.len() as u64;
                resynced += usize::from(diagnostic.resynced);
            }
            let count = pairs.len().max(1) as f64;
            rows.push(ResyncRow {
                generator: name.clone(),
                split: split.to_string(),
                pairs: pairs.len(),
                g_data: if new_bytes == 0 {
                    0.0
                } else {
                    reused as f64 / new_bytes as f64
                },
                resync_coverage: if pairs.is_empty() {
                    0.0
                } else {
                    resynced as f64 / pairs.len() as f64
                },
                displacement_mean: displacement / count,
                displacement_p50: displacement_p50 / count,
                displacement_p95: displacement_p95 / count,
                sustained_delay: delay / count,
                sustained_delay_conditional: if sustained_count == 0 {
                    0.0
                } else {
                    delay_conditional / sustained_count as f64
                },
                sustained_resync_ratio: if pairs.is_empty() {
                    0.0
                } else {
                    sustained_count as f64 / pairs.len() as f64
                },
                signed_offset_mean: signed_offset / count,
                signed_offset_abs_mean: abs_offset / count,
                consecutive_change_mean: consecutive_change / count,
                accumulation_ratio: accumulation / count,
                mismatch_boundary_ratio: {
                    let total = mismatch_boundary_total + mismatch_content_total;
                    if total == 0 {
                        0.0
                    } else {
                        mismatch_boundary_total as f64 / total as f64
                    }
                },
                class_a_ratio: class_a / count,
                class_b_ratio: class_b / count,
                class_c_ratio: class_c / count,
                class_d_ratio: class_d / count,
                changed_byte_ratio: changed_ratio / count,
                changed_chunk_count: changed_chunks / count,
                boundary_overlap: overlap / count,
                reuse_loss_near_change: reuse_loss / count,
                density_change: density / count,
            });
        }
    }

    let report = ResyncReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{},selection={}",
            config.min,
            config.avg,
            config.max,
            windows,
            modulus_factor,
            selection.as_str()
        ),
        validation_repos,
        test_repos,
        rows,
    };
    write_resync_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, val={} repos, test={} repos)",
        report.rows.len(),
        report.validation_repos.len(),
        report.test_repos.len()
    );
    for row in &report.rows {
        println!(
            "  {:10} {:10} G_data={:.4} resync={:.4} disp={:.0} p50={:.0} p95={:.0} delay={:.0} density={:.3}",
            row.generator,
            row.split,
            row.g_data,
            row.resync_coverage,
            row.displacement_mean,
            row.displacement_p50,
            row.displacement_p95,
            row.sustained_delay,
            row.density_change
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn control_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/control".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("control requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );
    let fixed = ChunkerSpec::Fixed { size: config.avg }.build();

    let mut rows = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut pairs = Vec::new();
        for repo in repos {
            pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
        }
        let mut combined = (0u64, 0u64);
        let mut content_only = (0u64, 0u64);
        let mut boundary_only = (0u64, 0u64);
        for pair in &pairs {
            let real = evaluate_pair(&multiscale, pair);
            combined.0 += real.reused_bytes;
            combined.1 += real.new_bytes;
            let fixed_stats = evaluate_pair(fixed.as_ref(), pair);
            content_only.0 += fixed_stats.reused_bytes;
            content_only.1 += fixed_stats.new_bytes;

            let old_hashes: HashSet<[u8; 32]> = multiscale
                .split(&pair.old)
                .iter()
                .map(|chunk| content_hash(&pair.old[chunk.offset..chunk.end()]))
                .collect();
            for chunk in fixed.split(&pair.old) {
                let hash = content_hash(&pair.old[chunk.offset..chunk.end()]);
                boundary_only.1 += chunk.len as u64;
                if old_hashes.contains(&hash) {
                    boundary_only.0 += chunk.len as u64;
                }
            }
        }
        let ratio = |value: (u64, u64)| -> f64 {
            if value.1 == 0 {
                0.0
            } else {
                value.0 as f64 / value.1 as f64
            }
        };
        rows.push(ControlRow {
            scenario: "combined (change + multiscale boundaries)".to_string(),
            split: split.to_string(),
            pairs: pairs.len(),
            reuse: ratio(combined),
        });
        rows.push(ControlRow {
            scenario: "content-only (fixed boundaries)".to_string(),
            split: split.to_string(),
            pairs: pairs.len(),
            reuse: ratio(content_only),
        });
        rows.push(ControlRow {
            scenario: "boundary-only (same content)".to_string(),
            split: split.to_string(),
            pairs: pairs.len(),
            reuse: ratio(boundary_only),
        });
    }

    let report = ControlReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        validation_repos,
        test_repos,
        rows,
    };
    write_control_report(&report, Path::new(&out_dir))?;
    println!("wrote {out_dir} ({} rows)", report.rows.len());
    for row in &report.rows {
        println!(
            "  {:10} {:44} reuse={:.4}",
            row.split, row.scenario, row.reuse
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn recovery_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/recovery".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("recovery requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );
    let algorithms: Vec<(String, Box<dyn Chunker>)> = vec![
        ("multiscale".to_string(), Box::new(multiscale)),
        ("rabin".to_string(), ChunkerSpec::Rabin(config).build()),
        ("fastcdc".to_string(), ChunkerSpec::FastCdc(config).build()),
    ];

    let mut rows = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut pairs = Vec::new();
        for repo in repos {
            pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
        }
        for (name, chunker) in &algorithms {
            let mut boundary = 0.0f64;
            let mut chunk = 0.0f64;
            let mut chunk_conditional = 0.0f64;
            let mut chunk_recovered = 0usize;
            let mut exact = 0.0f64;
            let mut partial = 0.0f64;
            let mut boundary_only = 0usize;
            let mut reuse_only = 0usize;
            for pair in &pairs {
                let diagnostic = diagnose_recovery(chunker.as_ref(), pair);
                boundary += diagnostic.boundary_resync_distance;
                chunk += diagnostic.chunk_reuse_distance;
                if diagnostic.chunk_reuse_recovered {
                    chunk_conditional += diagnostic.chunk_reuse_distance_conditional;
                    chunk_recovered += 1;
                }
                exact += diagnostic.byte_reuse_exact_distance;
                partial += diagnostic.byte_reuse_partial_distance;
                boundary_only += usize::from(diagnostic.boundary_only);
                reuse_only += usize::from(diagnostic.reuse_only);
            }
            let count = pairs.len().max(1) as f64;
            rows.push(RecoveryRow {
                generator: name.clone(),
                split: split.to_string(),
                pairs: pairs.len(),
                boundary_resync_distance: boundary / count,
                chunk_reuse_recovery_probability: if pairs.is_empty() {
                    0.0
                } else {
                    chunk_recovered as f64 / pairs.len() as f64
                },
                chunk_reuse_distance: chunk / count,
                chunk_reuse_distance_conditional: if chunk_recovered == 0 {
                    0.0
                } else {
                    chunk_conditional / chunk_recovered as f64
                },
                byte_reuse_exact_distance: exact / count,
                byte_reuse_partial_distance: partial / count,
                boundary_only_ratio: boundary_only as f64 / count,
                reuse_only_ratio: reuse_only as f64 / count,
            });
        }
    }

    let report = RecoveryReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        validation_repos,
        test_repos,
        rows,
    };
    write_recovery_report(&report, Path::new(&out_dir))?;
    println!("wrote {out_dir} ({} rows)", report.rows.len());
    for row in &report.rows {
        println!(
            "  {:10} {:10} boundary={:.0} chunk={:.0} byte_exact={:.0} byte_partial={:.0} b-only={:.3} r-only={:.3}",
            row.generator,
            row.split,
            row.boundary_resync_distance,
            row.chunk_reuse_distance,
            row.byte_reuse_exact_distance,
            row.byte_reuse_partial_distance,
            row.boundary_only_ratio,
            row.reuse_only_ratio
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn final_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/final".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("final requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );
    let algorithms: Vec<(String, Box<dyn Chunker>)> = vec![
        ("multiscale".to_string(), Box::new(multiscale)),
        ("rabin".to_string(), ChunkerSpec::Rabin(config).build()),
        ("fastcdc".to_string(), ChunkerSpec::FastCdc(config).build()),
    ];
    let baseline = ChunkerSpec::Fixed { size: config.avg }.build();
    let metadata = MetadataModel::default();

    let storage = |chunker: &dyn Chunker, contents: &[Vec<u8>]| -> (u64, usize) {
        let mut unique: HashSet<([u8; 32], usize)> = HashSet::new();
        let mut references = 0u64;
        for data in contents {
            for chunk in chunker.split(data) {
                references += 1;
                unique.insert((content_hash(&data[chunk.offset..chunk.end()]), chunk.len));
            }
        }
        let unique_bytes: u64 = unique.iter().map(|entry| entry.1 as u64).sum();
        let stored = unique_bytes
            + unique.len() as u64 * metadata.unique_record_bytes
            + references * metadata.reference_record_bytes;
        (stored, unique.len())
    };

    let mut rows = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut pairs = Vec::new();
        for repo in repos {
            pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
        }
        let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();
        let baseline_stored = storage(baseline.as_ref(), &contents).0;

        for (name, chunker) in &algorithms {
            let started = Instant::now();
            let mut reused = 0u64;
            let mut new_bytes = 0u64;
            let mut recovered = 0usize;
            let mut recovered_distance = 0.0f64;
            for pair in &pairs {
                let stats = evaluate_pair(chunker.as_ref(), pair);
                reused += stats.reused_bytes;
                new_bytes += stats.new_bytes;
                let recovery = diagnose_recovery(chunker.as_ref(), pair);
                if recovery.chunk_reuse_recovered {
                    recovered += 1;
                    recovered_distance += recovery.chunk_reuse_distance_conditional;
                }
            }
            let elapsed = started.elapsed();
            let (stored, unique_chunks) = storage(chunker.as_ref(), &contents);
            let total_bytes: u64 = contents.iter().map(|data| data.len() as u64).sum();
            let seconds = elapsed.as_secs_f64().max(1e-9);
            rows.push(FinalRow {
                generator: name.clone(),
                split: split.to_string(),
                pairs: pairs.len(),
                g_data: if new_bytes == 0 {
                    0.0
                } else {
                    reused as f64 / new_bytes as f64
                },
                g_storage: if baseline_stored == 0 {
                    0.0
                } else {
                    (baseline_stored as f64 - stored as f64) / baseline_stored as f64
                },
                recovery_probability: if pairs.is_empty() {
                    0.0
                } else {
                    recovered as f64 / pairs.len() as f64
                },
                recovery_distance_conditional: if recovered == 0 {
                    0.0
                } else {
                    recovered_distance / recovered as f64
                },
                chunk_ms: elapsed.as_millis(),
                throughput_mib_s: total_bytes as f64 / seconds / (1024.0 * 1024.0),
                // Process-wide lifetime peak. It cannot be attributed to a
                // single algorithm; reported as a reference only.
                peak_memory_kib: process_memory::peak_kib(),
                unique_chunks,
            });
        }
    }

    let report = FinalReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        metadata: format!(
            "unique_record={},reference_record={}",
            metadata.unique_record_bytes, metadata.reference_record_bytes
        ),
        validation_repos,
        test_repos,
        rows,
    };
    write_final_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, val={} repos, test={} repos)",
        report.rows.len(),
        report.validation_repos.len(),
        report.test_repos.len()
    );
    for row in &report.rows {
        println!(
            "  {:10} {:10} G_data={:.4} G_storage={:+.4} recovery={:.3} dist={:.0} throughput={:.1}MiB/s peak={}KiB",
            row.generator,
            row.split,
            row.g_data,
            row.g_storage,
            row.recovery_probability,
            row.recovery_distance_conditional,
            row.throughput_mib_s,
            row.peak_memory_kib
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn profile_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/profile".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() {
        return Err("profile requires --validation-git-repo".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();

    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );
    let modulus = multiscale_modulus(&windows, config.avg, modulus_factor);
    let algorithms: Vec<(String, Box<dyn Chunker>)> = vec![
        ("multiscale".to_string(), Box::new(multiscale.clone())),
        ("rabin".to_string(), ChunkerSpec::Rabin(config).build()),
        ("fastcdc".to_string(), ChunkerSpec::FastCdc(config).build()),
    ];

    let mut rows = Vec::new();
    for (name, chunker) in &algorithms {
        let is_multiscale = name == "multiscale";
        let mut row = ProfileRow {
            generator: name.clone(),
            pairs: contents.len(),
            bytes: contents.iter().map(|data| data.len() as u64).sum(),
            window_ms: windows.iter().map(|width| (*width, 0.0f64)).collect(),
            ..ProfileRow::default()
        };
        for data in &contents {
            let mut candidate_set = BTreeSet::new();
            if is_multiscale {
                for (index, width) in windows.iter().enumerate() {
                    let started = Instant::now();
                    for position in single_window_candidates(data, *width, modulus) {
                        candidate_set.insert(position);
                    }
                    row.window_ms[index].1 += started.elapsed().as_secs_f64() * 1000.0;
                }
                let started = Instant::now();
                let optimized = multiscale_candidates_optimized(data, &windows, modulus);
                row.optimized_candidate_ms += started.elapsed().as_secs_f64() * 1000.0;
                debug_assert_eq!(optimized, candidate_set.iter().copied().collect::<Vec<_>>());
            }
            let started = Instant::now();
            let ends = if is_multiscale {
                multiscale.chunk_ends(data, &candidate_set.into_iter().collect::<Vec<_>>())
            } else {
                chunker
                    .split(data)
                    .iter()
                    .map(|chunk| chunk.end())
                    .collect()
            };
            row.selection_ms += started.elapsed().as_secs_f64() * 1000.0;

            let started = Instant::now();
            let mut chunks = Vec::with_capacity(ends.len());
            let mut start = 0usize;
            for end in &ends {
                chunks.push(cdc_lab::chunker::Chunk::new(start, end - start));
                start = *end;
            }
            row.chunking_ms += started.elapsed().as_secs_f64() * 1000.0;

            let started = Instant::now();
            let hashes: Vec<[u8; 32]> = chunks
                .iter()
                .map(|chunk| content_hash(&data[chunk.offset..chunk.end()]))
                .collect();
            row.hash_ms += started.elapsed().as_secs_f64() * 1000.0;

            let started = Instant::now();
            let mut seen: HashSet<([u8; 32], usize)> = HashSet::new();
            for (index, chunk) in chunks.iter().enumerate() {
                seen.insert((hashes[index], chunk.len));
            }
            row.dedup_ms += started.elapsed().as_secs_f64() * 1000.0;

            let started = Instant::now();
            let unique_bytes: u64 = seen.iter().map(|entry| entry.1 as u64).sum();
            let _ = unique_bytes + seen.len() as u64 + chunks.len() as u64;
            row.metadata_ms += started.elapsed().as_secs_f64() * 1000.0;
        }
        row.candidate_ms = row.window_ms.iter().map(|entry| entry.1).sum();
        rows.push(row);
    }

    let report = ProfileReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        split: "validation".to_string(),
        rows,
    };
    write_profile_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, {} pairs, {} bytes)",
        report.rows.len(),
        pairs.len(),
        report.rows.first().map(|row| row.bytes).unwrap_or(0)
    );
    for row in &report.rows {
        println!(
            "  {:10} total={:.0}ms candidates={:.0} selection={:.0} chunking={:.0} hash={:.0} dedup={:.0} meta={:.0}",
            row.generator,
            row.candidate_ms + row.selection_ms + row.chunking_ms + row.hash_ms + row.dedup_ms
                + row.metadata_ms,
            row.candidate_ms,
            row.selection_ms,
            row.chunking_ms,
            row.hash_ms,
            row.dedup_ms,
            row.metadata_ms
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn microprofile_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/microprofile".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut iterations = 9usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--iterations" => {
                let value = take_value(&args, &mut i, "--iterations")?;
                iterations = value
                    .parse()
                    .map_err(|_| format!("invalid --iterations value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() {
        return Err("microprofile requires --validation-git-repo".to_string());
    }
    let iterations = iterations.max(3);

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();
    let modulus = multiscale_modulus(&windows, config.avg, modulus_factor);
    let chunker = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );

    let fast = FastMod::new(modulus);
    let mut rolling = Vec::new();
    let mut remainder_hw = Vec::new();
    let mut remainder_fast = Vec::new();
    let mut condition_fast = Vec::new();
    let mut condition_unrolled = Vec::new();
    let mut condition = Vec::new();
    let mut btree = Vec::new();
    let mut vecsort = Vec::new();
    let mut full = Vec::new();
    let mut checksum = 0u64;
    for _ in 0..iterations {
        let started = Instant::now();
        for data in &contents {
            for width in &windows {
                checksum ^= rolling_update_only(data, *width);
            }
        }
        rolling.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        for data in &contents {
            for width in &windows {
                checksum ^= rolling_remainder_checksum(data, *width, modulus);
            }
        }
        remainder_hw.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        for data in &contents {
            for width in &windows {
                checksum ^= fastmod_remainder_checksum(data, *width, &fast);
            }
        }
        remainder_fast.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        for data in &contents {
            for width in &windows {
                let candidates = single_window_candidates_fastmod(data, *width, &fast);
                checksum ^= candidates.len() as u64;
            }
        }
        condition_fast.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        for data in &contents {
            for width in &windows {
                checksum ^= single_window_candidates_unrolled(data, *width, modulus).len() as u64;
            }
        }
        condition_unrolled.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        let mut per_window: Vec<Vec<usize>> = Vec::new();
        for data in &contents {
            let mut merged = Vec::new();
            for width in &windows {
                let candidates = single_window_candidates_vec(data, *width, modulus);
                merged.extend_from_slice(&candidates);
            }
            per_window.push(merged);
        }
        condition.push(started.elapsed().as_secs_f64() * 1000.0);

        for (data_index, data) in contents.iter().enumerate() {
            let hardware = single_window_candidates_vec(data, windows[0], modulus);
            let fast_candidates = single_window_candidates_fastmod(data, windows[0], &fast);
            assert_eq!(hardware, fast_candidates, "iteration data {data_index}");
        }

        let started = Instant::now();
        let unioned = union_btree(&per_window);
        btree.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        let unioned_vec = union_vec_sort(&per_window);
        vecsort.push(started.elapsed().as_secs_f64() * 1000.0);

        let started = Instant::now();
        for data in &contents {
            checksum ^= chunker.candidates(data).len() as u64;
        }
        full.push(started.elapsed().as_secs_f64() * 1000.0);

        assert_eq!(unioned, unioned_vec, "BTreeSet and Vec union differ");
    }
    let _ = checksum;

    let stat = |samples: &[f64]| -> MicroStat {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let p95 = sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)];
        MicroStat {
            median_ms: median,
            p95_ms: p95,
        }
    };
    let condition_net: Vec<f64> = condition
        .iter()
        .zip(&rolling)
        .map(|(total, base)| (total - base).max(0.0))
        .collect();
    let condition_fast_net: Vec<f64> = condition_fast
        .iter()
        .zip(&rolling)
        .map(|(total, base)| (total - base).max(0.0))
        .collect();
    let rows = vec![
        MicroRow {
            stage: "rolling update only".to_string(),
            iterations,
            stat: stat(&rolling),
        },
        MicroRow {
            stage: "remainder via hardware div".to_string(),
            iterations,
            stat: stat(&remainder_hw),
        },
        MicroRow {
            stage: "remainder via fastmod".to_string(),
            iterations,
            stat: stat(&remainder_fast),
        },
        MicroRow {
            stage: "candidate condition + push (net)".to_string(),
            iterations,
            stat: stat(&condition_net),
        },
        MicroRow {
            stage: "candidate condition fastmod (full)".to_string(),
            iterations,
            stat: stat(&condition_fast),
        },
        MicroRow {
            stage: "candidate condition fastmod (net)".to_string(),
            iterations,
            stat: stat(&condition_fast_net),
        },
        MicroRow {
            stage: "candidate condition unrolled".to_string(),
            iterations,
            stat: stat(&condition_unrolled),
        },
        MicroRow {
            stage: "union via BTreeSet".to_string(),
            iterations,
            stat: stat(&btree),
        },
        MicroRow {
            stage: "union via Vec sort/dedup".to_string(),
            iterations,
            stat: stat(&vecsort),
        },
        MicroRow {
            stage: "full generation path".to_string(),
            iterations,
            stat: stat(&full),
        },
    ];

    let report = MicroReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        bytes: contents.iter().map(|data| data.len() as u64).sum(),
        rows,
    };
    write_micro_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} iterations, {} bytes)",
        iterations, report.bytes
    );
    for row in &report.rows {
        println!(
            "  {:36} median={:.1}ms p95={:.1}ms",
            row.stage, row.stat.median_ms, row.stat.p95_ms
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn bench_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/bench".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut rounds = 11usize;
    let mut warmup = 2usize;
    let mut mode = "generation".to_string();
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--mode" => mode = take_value(&args, &mut i, "--mode")?,
            "--rounds" => {
                let value = take_value(&args, &mut i, "--rounds")?;
                rounds = value
                    .parse()
                    .map_err(|_| format!("invalid --rounds value '{value}'"))?;
            }
            "--warmup" => {
                let value = take_value(&args, &mut i, "--warmup")?;
                warmup = value
                    .parse()
                    .map_err(|_| format!("invalid --warmup value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() {
        return Err("bench requires --validation-git-repo".to_string());
    }
    let rounds = rounds.max(3);

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();
    let modulus = multiscale_modulus(&windows, config.avg, modulus_factor);

    let mut digest = [0u8; 32];
    for data in &contents {
        let hash = content_hash(data);
        for (slot, byte) in digest.iter_mut().zip(hash) {
            *slot ^= byte;
        }
    }
    let input_hash: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();

    let generation = mode == "generation";
    let variants: &[&str] = if generation {
        &["current", "independent", "unrolled"]
    } else if mode == "rolling" {
        &["rolling-per-window", "rolling-interleaved"]
    } else {
        return Err(format!("unknown --mode value '{mode}'"));
    };
    let mut samples: Vec<(String, Vec<f64>)> = variants
        .iter()
        .map(|name| (name.to_string(), Vec::new()))
        .collect();
    let run_variant = |name: &str, data: &[u8]| -> Vec<u64> {
        if generation {
            let candidates = match name {
                "current" => multiscale_candidates(data, &windows, config.avg, modulus_factor),
                "independent" => multiscale_candidates_independent(data, &windows, modulus),
                "unrolled" => {
                    let mut set = BTreeSet::new();
                    for width in &windows {
                        for position in single_window_candidates_unrolled(data, *width, modulus) {
                            set.insert(position);
                        }
                    }
                    set.into_iter().collect()
                }
                other => unreachable!("unknown variant {other}"),
            };
            candidates
                .into_iter()
                .map(|position| position as u64)
                .collect()
        } else {
            let checksum = match name {
                "rolling-per-window" => windows
                    .iter()
                    .map(|width| rolling_update_only(data, *width))
                    .fold(0u64, |left, right| left ^ right),
                "rolling-interleaved" => rolling_interleaved_checksum(data, &windows),
                other => unreachable!("unknown variant {other}"),
            };
            vec![checksum]
        }
    };

    let total_rounds = warmup + rounds;
    for round in 0..total_rounds {
        let order: Vec<usize> = if round % 2 == 0 {
            (0..variants.len()).collect()
        } else {
            (0..variants.len()).rev().collect()
        };
        for &index in &order {
            let name = variants[index];
            let started = Instant::now();
            for data in &contents {
                let result = run_variant(name, data);
                if round == 0 {
                    for other in variants {
                        assert_eq!(result, run_variant(other, data), "variant mismatch");
                    }
                }
            }
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            if round >= warmup {
                samples[index].1.push(elapsed);
            }
        }
    }

    let summarize = |values: &[f64]| -> BenchRow {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let p95 = sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)];
        let deviations: Vec<f64> = values.iter().map(|value| (value - median).abs()).collect();
        let mut sorted_dev = deviations;
        sorted_dev.sort_by(f64::total_cmp);
        BenchRow {
            variant: String::new(),
            median_ms: median,
            p95_ms: p95,
            mad_ms: sorted_dev[sorted_dev.len() / 2],
        }
    };
    let rows: Vec<BenchRow> = samples
        .into_iter()
        .map(|(variant, values)| {
            let mut row = summarize(&values);
            row.variant = variant;
            row
        })
        .collect();

    let rustc = process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let report = BenchReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        mode,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu: std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string()),
        rustc,
        profile: if cfg!(debug_assertions) {
            "debug".to_string()
        } else {
            "release".to_string()
        },
        input_hash,
        warmup,
        rounds,
        rows,
    };
    write_bench_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rounds + {} warmup, input={})",
        report.rounds, report.warmup, report.input_hash
    );
    for row in &report.rows {
        println!(
            "  {:12} median={:.1}ms p95={:.1}ms MAD={:.1}ms",
            row.variant, row.median_ms, row.p95_ms, row.mad_ms
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn streambench_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/streambench".to_string();
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut stream_counts = vec![1usize, 2, 4, 8];
    let mut rounds = 11usize;
    let mut warmup = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--stream-counts" => {
                let value = take_value(&args, &mut i, "--stream-counts")?;
                stream_counts = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --stream-counts value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--rounds" => {
                let value = take_value(&args, &mut i, "--rounds")?;
                rounds = value
                    .parse()
                    .map_err(|_| format!("invalid --rounds value '{value}'"))?;
            }
            "--warmup" => {
                let value = take_value(&args, &mut i, "--warmup")?;
                warmup = value
                    .parse()
                    .map_err(|_| format!("invalid --warmup value '{value}'"))?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() {
        return Err("streambench requires --validation-git-repo".to_string());
    }
    let rounds = rounds.max(3);

    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();
    let total_bytes: u64 = contents.iter().map(|data| data.len() as u64).sum();

    let mut digest = [0u8; 32];
    for data in &contents {
        let hash = content_hash(data);
        for (slot, byte) in digest.iter_mut().zip(hash) {
            *slot ^= byte;
        }
    }
    let input_hash: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();

    let configs: Vec<(usize, &str)> = stream_counts
        .iter()
        .flat_map(|count| [(*count, "sequential"), (*count, "threads")])
        .collect();
    let mut samples: Vec<(usize, String, Vec<f64>)> = configs
        .iter()
        .map(|(count, mode)| (*count, mode.to_string(), Vec::new()))
        .collect();

    let run_config = |streams: usize, mode: &str| -> u64 {
        let mut groups: Vec<Vec<&Vec<u8>>> = vec![Vec::new(); streams];
        for (index, data) in contents.iter().enumerate() {
            groups[index % streams].push(data);
        }
        let checksum_group = |group: &[&Vec<u8>]| -> u64 {
            let mut checksum = 0u64;
            for data in group {
                for width in &windows {
                    checksum ^= rolling_update_only(data, *width);
                }
            }
            checksum
        };
        if mode == "threads" {
            let mut results = vec![0u64; streams];
            std::thread::scope(|scope| {
                for (index, group) in groups.iter().enumerate() {
                    results[index] = scope
                        .spawn(move || checksum_group(group))
                        .join()
                        .unwrap_or(0);
                }
            });
            results.into_iter().fold(0u64, |left, right| left ^ right)
        } else {
            groups
                .iter()
                .fold(0u64, |left, group| left ^ checksum_group(group))
        }
    };

    let total_rounds = warmup + rounds;
    for round in 0..total_rounds {
        let order: Vec<usize> = if round % 2 == 0 {
            (0..configs.len()).collect()
        } else {
            (0..configs.len()).rev().collect()
        };
        for &index in &order {
            let (streams, mode) = configs[index];
            let started = Instant::now();
            let checksum = run_config(streams, mode);
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            if round == 0 {
                for &(other_streams, other_mode) in &configs {
                    let other = run_config(other_streams, other_mode);
                    assert_eq!(checksum, other, "checksum mismatch");
                }
            }
            if round >= warmup {
                samples[index].2.push(elapsed);
            }
        }
    }

    let summarize = |values: &[f64]| -> (f64, f64, f64) {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let p95 = sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)];
        let mut deviations: Vec<f64> = values.iter().map(|value| (value - median).abs()).collect();
        deviations.sort_by(f64::total_cmp);
        (median, p95, deviations[deviations.len() / 2])
    };
    let baseline = {
        let (median, _, _) = summarize(
            &samples
                .iter()
                .find(|sample| sample.0 == 1 && sample.1 == "sequential")
                .map(|sample| sample.2.clone())
                .unwrap_or_default(),
        );
        median
    };
    let rows: Vec<StreamRow> = samples
        .into_iter()
        .map(|(streams, mode, values)| {
            let (median_ms, p95_ms, mad_ms) = summarize(&values);
            StreamRow {
                streams,
                mode,
                median_ms,
                p95_ms,
                mad_ms,
                throughput_mib_s: total_bytes as f64
                    / (median_ms / 1000.0).max(1e-9)
                    / (1024.0 * 1024.0),
                speedup: baseline / median_ms.max(1e-9),
            }
        })
        .collect();

    let rustc = process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let report = StreamReport {
        config: format!(
            "windows={:?},bytes={},streams={:?}",
            windows, total_bytes, stream_counts
        ),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu: std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string()),
        rustc,
        profile: if cfg!(debug_assertions) {
            "debug".to_string()
        } else {
            "release".to_string()
        },
        input_hash,
        warmup,
        rounds,
        rows,
    };
    write_stream_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} configs, {} rounds, input={})",
        report.rows.len(),
        rounds,
        report.input_hash
    );
    for row in &report.rows {
        println!(
            "  {:3} streams {:10} median={:.1}ms p95={:.1} MAD={:.1} throughput={:.1}MiB/s speedup={:.2}x",
            row.streams,
            row.mode,
            row.median_ms,
            row.p95_ms,
            row.mad_ms,
            row.throughput_mib_s,
            row.speedup
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn e2e_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/e2e".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() {
        return Err("e2e requires --validation-git-repo".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let chunker = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );

    let started = Instant::now();
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let extract_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let mut all_chunks: Vec<(Vec<u8>, Vec<cdc_lab::chunker::Chunk>)> = Vec::new();
    for pair in &pairs {
        all_chunks.push((pair.old.clone(), chunker.split(&pair.old)));
        all_chunks.push((pair.new.clone(), chunker.split(&pair.new)));
    }
    let chunk_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let mut seen: HashSet<([u8; 32], usize)> = HashSet::new();
    for (data, chunks) in &all_chunks {
        for chunk in chunks {
            seen.insert((content_hash(&data[chunk.offset..chunk.end()]), chunk.len));
        }
    }
    let hash_dedup_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let mut reused = 0u64;
    let mut new_bytes = 0u64;
    let mut recovery_count = 0usize;
    let mut recovery_distance = 0.0f64;
    for pair in &pairs {
        let stats = evaluate_pair(&chunker, pair);
        reused += stats.reused_bytes;
        new_bytes += stats.new_bytes;
        let recovery = diagnose_recovery(&chunker, pair);
        if recovery.chunk_reuse_recovered {
            recovery_count += 1;
            recovery_distance += recovery.chunk_reuse_distance_conditional;
        }
    }
    let metrics_ms = started.elapsed().as_secs_f64() * 1000.0;

    let mut digest = [0u8; 32];
    for pair in &pairs {
        let hash = content_hash(&pair.new);
        for (slot, byte) in digest.iter_mut().zip(hash) {
            *slot ^= byte;
        }
    }
    let input_hash: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let total = extract_ms + chunk_ms + hash_dedup_ms + metrics_ms;
    let rows = vec![
        E2ERow {
            stage: "pair extraction".to_string(),
            ms: extract_ms,
            share: extract_ms / total,
        },
        E2ERow {
            stage: "candidate generation + chunking".to_string(),
            ms: chunk_ms,
            share: chunk_ms / total,
        },
        E2ERow {
            stage: "BLAKE3 + dedup lookup".to_string(),
            ms: hash_dedup_ms,
            share: hash_dedup_ms / total,
        },
        E2ERow {
            stage: "reuse / recovery metrics".to_string(),
            ms: metrics_ms,
            share: metrics_ms / total,
        },
    ];
    let report = E2EReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        pairs: pairs.len(),
        bytes: pairs
            .iter()
            .map(|pair| (pair.old.len() + pair.new.len()) as u64)
            .sum(),
        input_hash,
        rows,
    };
    write_e2e_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} pairs, {:.1} ms total, G_data={:.4})",
        report.pairs,
        total,
        if new_bytes == 0 {
            0.0
        } else {
            reused as f64 / new_bytes as f64
        }
    );
    for row in &report.rows {
        println!(
            "  {:36} {:.1} ms ({:.1}%)",
            row.stage,
            row.ms,
            row.share * 100.0
        );
    }
    let _ = (recovery_count, recovery_distance);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing
fn pattern_eval_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/pattern-eval".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--test-git-repo" => test_repos.push(take_value(&args, &mut i, "--test-git-repo")?),
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }
    if validation_repos.is_empty() || test_repos.is_empty() {
        return Err("pattern-eval requires validation and test repos".to_string());
    }

    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let multiscale = CandidateChunker::new(
        CandidateGenerator::MultiScale {
            windows: windows.clone(),
            modulus_factor,
        },
        production_selection(),
        config,
    );
    let algorithms: Vec<(String, Box<dyn Chunker>)> = vec![
        ("multiscale".to_string(), Box::new(multiscale)),
        ("rabin".to_string(), ChunkerSpec::Rabin(config).build()),
        ("fastcdc".to_string(), ChunkerSpec::FastCdc(config).build()),
    ];

    let compressed_extensions = [
        "zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "zst", "jar", "rar", "png", "jpg", "jpeg",
        "gif", "webp", "ico", "bmp", "mp3", "wav", "ogg", "mp4", "webm", "pdf", "ttf", "otf",
        "woff", "woff2", "docx", "xlsx", "pptx",
    ];
    let is_compressed = |path: &str| -> bool {
        let lower = path.to_ascii_lowercase();
        lower
            .rsplit_once('.')
            .map(|(_, extension)| compressed_extensions.contains(&extension))
            .unwrap_or(false)
    };
    let compression_format = |path: &str| -> &'static str {
        let lower = path.to_ascii_lowercase();
        let extension = lower
            .rsplit_once('.')
            .map(|(_, extension)| extension)
            .unwrap_or("");
        match extension {
            "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "7z" | "zst" | "jar" | "rar" => "archive",
            "ttf" | "otf" | "woff" | "woff2" => "font",
            "png" | "jpg" | "jpeg" | "gif" | "webp" | "ico" | "bmp" => "image",
            "mp3" | "wav" | "ogg" | "mp4" | "webm" => "audio_video",
            "pdf" | "docx" | "xlsx" | "pptx" => "document",
            _ if is_compressed(path) => "other_compressed",
            _ => "uncompressed",
        }
    };
    let changed_bytes = |old: &[u8], new: &[u8]| -> u64 {
        let shared = old.len().min(new.len());
        let mut count =
            old.len().saturating_sub(shared) as u64 + new.len().saturating_sub(shared) as u64;
        for index in 0..shared {
            if old[index] != new[index] {
                count += 1;
            }
        }
        count
    };
    let mut pattern_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut repo_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut changed_bytes_total = 0u64;
    let mut changed_pair_count = 0usize;
    let mut unchanged_pair_count = 0usize;
    let mut compressed_pair_count = 0usize;
    let mut uncompressed_pair_count = 0usize;
    let mut splits: Vec<(&str, Vec<(String, cdc_lab::history::VersionPair)>)> = Vec::new();
    for (split, repos) in [("validation", &validation_repos), ("test", &test_repos)] {
        let mut pairs = Vec::new();
        for repo in repos {
            for pair in extract_version_pairs(Path::new(repo), &history)? {
                let pattern = classify_change(&pair.old, &pair.new);
                let category = classify_path(Path::new(&pair.path), pair.new.len() as u64)
                    .as_str()
                    .to_string();
                *pattern_counts
                    .entry(pattern.as_str().to_string())
                    .or_insert(0) += 1;
                *category_counts.entry(category).or_insert(0) += 1;
                *repo_counts.entry(repo.clone()).or_insert(0) += 1;
                let changed = changed_bytes(&pair.old, &pair.new);
                changed_bytes_total += changed;
                if changed == 0 {
                    unchanged_pair_count += 1;
                } else {
                    changed_pair_count += 1;
                }
                if is_compressed(&pair.path) {
                    compressed_pair_count += 1;
                } else {
                    uncompressed_pair_count += 1;
                }
                pairs.push((repo.clone(), pair));
            }
        }
        splits.push((split, pairs));
    }
    let total_pairs: usize = pattern_counts.values().sum();
    let max_repo_share =
        repo_counts.values().copied().max().unwrap_or(0) as f64 / total_pairs.max(1) as f64;

    let mut rows = Vec::new();
    let mut categories = Vec::new();
    let mut compressions = Vec::new();
    let mut compression_formats = Vec::new();
    for (split, pairs) in &splits {
        for (name, chunker) in &algorithms {
            let mut by_pattern: BTreeMap<String, (usize, u64, u64, usize, usize)> = BTreeMap::new();
            let mut by_category: BTreeMap<String, (usize, u64, u64, usize)> = BTreeMap::new();
            let mut by_compression: BTreeMap<String, (usize, u64, u64, usize)> = BTreeMap::new();
            let mut by_format: BTreeMap<String, (usize, u64, u64, usize)> = BTreeMap::new();
            for (_, pair) in pairs {
                let stats = evaluate_pair(chunker.as_ref(), pair);
                let pattern = classify_change(&pair.old, &pair.new).as_str().to_string();
                let category = classify_path(Path::new(&pair.path), pair.new.len() as u64)
                    .as_str()
                    .to_string();
                let entry = by_pattern.entry(pattern).or_insert((0, 0, 0, 0, 0));
                entry.0 += 1;
                entry.1 += stats.reused_bytes;
                entry.2 += stats.new_bytes;
                entry.3 += usize::from(stats.resync_distance.is_some());
                entry.4 += if stats.resync_distance.is_none() {
                    1
                } else {
                    0
                };
                let entry = by_category.entry(category).or_insert((0, 0, 0, 0));
                entry.0 += 1;
                entry.1 += stats.reused_bytes;
                entry.2 += stats.new_bytes;
                entry.3 += usize::from(stats.resync_distance.is_some());
                let compression = if is_compressed(&pair.path) {
                    "compressed"
                } else {
                    "uncompressed"
                };
                let entry = by_compression
                    .entry(compression.to_string())
                    .or_insert((0, 0, 0, 0));
                entry.0 += 1;
                entry.1 += stats.reused_bytes;
                entry.2 += stats.new_bytes;
                entry.3 += usize::from(stats.resync_distance.is_some());
                let format = compression_format(&pair.path).to_string();
                let entry = by_format.entry(format).or_insert((0, 0, 0, 0));
                entry.0 += 1;
                entry.1 += stats.reused_bytes;
                entry.2 += stats.new_bytes;
                entry.3 += usize::from(stats.resync_distance.is_some());
            }
            for (pattern, (count, reused, total, resync, none)) in by_pattern {
                rows.push(PatternRow {
                    generator: name.clone(),
                    split: split.to_string(),
                    pattern: pattern.clone(),
                    pairs: count,
                    g_data: if total == 0 {
                        0.0
                    } else {
                        reused as f64 / total as f64
                    },
                    resync_coverage: if count == 0 {
                        0.0
                    } else {
                        resync as f64 / count as f64
                    },
                    fragmentation_rate: 0.0,
                    no_resync_byte_share: if total == 0 {
                        0.0
                    } else {
                        none as f64 / total as f64
                    },
                });
            }
            for (category, (count, reused, total, resync)) in by_category {
                categories.push(CategoryRow {
                    generator: name.clone(),
                    split: split.to_string(),
                    category,
                    pairs: count,
                    g_data: if total == 0 {
                        0.0
                    } else {
                        reused as f64 / total as f64
                    },
                    resync_coverage: if count == 0 {
                        0.0
                    } else {
                        resync as f64 / count as f64
                    },
                });
            }
            for (class, (count, reused, total, resync)) in by_compression {
                compressions.push(CompressionRow {
                    generator: name.clone(),
                    split: split.to_string(),
                    class,
                    pairs: count,
                    g_data: if total == 0 {
                        0.0
                    } else {
                        reused as f64 / total as f64
                    },
                    resync_coverage: if count == 0 {
                        0.0
                    } else {
                        resync as f64 / count as f64
                    },
                });
            }
            for (format, (count, reused, total, resync)) in by_format {
                compression_formats.push(CompressionFormatRow {
                    generator: name.clone(),
                    split: split.to_string(),
                    format,
                    pairs: count,
                    g_data: if total == 0 {
                        0.0
                    } else {
                        reused as f64 / total as f64
                    },
                    resync_coverage: if count == 0 {
                        0.0
                    } else {
                        resync as f64 / count as f64
                    },
                });
            }
        }
    }

    let report = PatternReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        validation_repos,
        test_repos,
        pattern_distribution: pattern_counts.into_iter().collect(),
        category_distribution: category_counts.into_iter().collect(),
        repo_distribution: repo_counts.into_iter().collect(),
        max_repo_share,
        changed_bytes_total,
        changed_pair_count,
        unchanged_pair_count,
        compressed_pair_count,
        uncompressed_pair_count,
        rows,
        categories,
        compressions,
        compression_formats,
    };
    write_pattern_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} rows, {} categories, {} compressions, changed bytes {}, max repo share {:.1}%)",
        report.rows.len(),
        report.categories.len(),
        report.compressions.len(),
        report.changed_bytes_total,
        report.max_repo_share * 100.0
    );
    Ok(())
}

fn classifier_check_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/classifier-check".to_string();
    let mut seed = 42u64;
    let mut cases = 10usize;
    let mut base_size = 200_000usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--seed" => {
                let value = take_value(&args, &mut i, "--seed")?;
                seed = value.parse().map_err(|_| "invalid --seed")?;
            }
            "--cases" => {
                let value = take_value(&args, &mut i, "--cases")?;
                cases = value.parse().map_err(|_| "invalid --cases")?;
            }
            "--base-size" => {
                let value = take_value(&args, &mut i, "--base-size")?;
                base_size = value.parse().map_err(|_| "invalid --base-size")?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    let cases = cases.max(1);
    let mut random_state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_byte = || {
        random_state = random_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (random_state >> 33) as u8
    };
    let expected_patterns = [
        ChangePattern::Unchanged,
        ChangePattern::Append,
        ChangePattern::Prepend,
        ChangePattern::InsertDelete,
        ChangePattern::Overwrite,
        ChangePattern::LargeChange,
        ChangePattern::Repeat,
        ChangePattern::Relocated,
        ChangePattern::Compound,
    ];
    let mut confusion: Vec<Vec<usize>> =
        vec![vec![0usize; expected_patterns.len()]; expected_patterns.len()];

    for (pattern_index, expected) in expected_patterns.iter().enumerate() {
        for case in 0..cases {
            let base: Vec<u8> = (0..base_size + case).map(|_| next_byte()).collect();
            let new: Vec<u8> = match expected {
                ChangePattern::Unchanged => base.clone(),
                ChangePattern::Append => {
                    let mut value = base.clone();
                    value.extend((0..1000).map(|_| next_byte()));
                    value
                }
                ChangePattern::Prepend => {
                    let mut value: Vec<u8> = (0..1000).map(|_| next_byte()).collect();
                    value.extend_from_slice(&base);
                    value
                }
                ChangePattern::InsertDelete => {
                    let cut = base.len() * 6 / 10;
                    let mut value = base[..cut].to_vec();
                    value.extend((0..500).map(|_| next_byte()));
                    value.extend_from_slice(&base[cut + 300..]);
                    value
                }
                ChangePattern::Overwrite => {
                    let mut value = base.clone();
                    let start = base.len() * 3 / 10;
                    let end = base.len() * 7 / 10;
                    for byte in &mut value[start..end] {
                        *byte = next_byte();
                    }
                    value
                }
                ChangePattern::LargeChange => {
                    let mut value = base.clone();
                    let start = base.len() / 10;
                    let end = base.len() * 9 / 10;
                    for byte in &mut value[start..end] {
                        *byte = next_byte();
                    }
                    value
                }
                ChangePattern::Repeat => {
                    let mut value = base.clone();
                    let start = base.len() * 4 / 10;
                    let end = base.len() * 6 / 10;
                    for byte in &mut value[start..end] {
                        *byte = 0xab;
                    }
                    value
                }
                ChangePattern::Relocated => {
                    let split = (base.len() * 3 / 10 / 1024) * 1024;
                    let mut value = base[split..].to_vec();
                    value.extend_from_slice(&base[..split]);
                    value
                }
                ChangePattern::Compound => {
                    let mut value: Vec<u8> = (0..500).map(|_| next_byte()).collect();
                    value.extend_from_slice(&base);
                    value.extend((0..500).map(|_| next_byte()));
                    value
                }
                ChangePattern::Unknown => base.clone(),
            };
            let predicted = classify_change(&base, &new);
            let predicted_index = expected_patterns
                .iter()
                .position(|candidate| *candidate == predicted)
                .unwrap_or(expected_patterns.len() - 1);
            confusion[pattern_index][predicted_index] += 1;
        }
    }

    let rows: Vec<ClassifierCheckRow> = expected_patterns
        .iter()
        .enumerate()
        .map(|(index, expected)| {
            let correct = confusion[index][index];
            let predicted_total: usize = (0..expected_patterns.len())
                .map(|row| confusion[row][index])
                .sum();
            ClassifierCheckRow {
                expected: expected.as_str().to_string(),
                cases,
                correct,
                precision: if predicted_total == 0 {
                    0.0
                } else {
                    correct as f64 / predicted_total as f64
                },
                recall: correct as f64 / cases as f64,
                predicted: (0..expected_patterns.len())
                    .filter(|column| confusion[index][*column] > 0)
                    .map(|column| {
                        (
                            expected_patterns[column].as_str().to_string(),
                            confusion[index][column],
                        )
                    })
                    .collect(),
            }
        })
        .collect();
    let report = ClassifierCheckReport { seed, rows };
    write_classifier_check_report(&report, Path::new(&out_dir))?;
    println!("wrote {out_dir}");
    for row in &report.rows {
        println!(
            "  {:14} correct={:2}/{} precision={:.2} recall={:.2} predicted={:?}",
            row.expected, row.correct, row.cases, row.precision, row.recall, row.predicted
        );
    }
    Ok(())
}

fn params_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/params".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut selection = production_selection();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--selection" => {
                let value = take_value(&args, &mut i, "--selection")?;
                selection = Selection::parse(&value)
                    .ok_or_else(|| format!("unknown selection '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    let base = scale.chunk_config();
    let min = min.unwrap_or(base.min);
    let avg = avg.unwrap_or(base.avg);
    let max = max.unwrap_or(base.max);

    let mut params = Vec::new();
    for (index, width) in windows.iter().enumerate() {
        params.push(ParamSpec {
            name: format!("window_{index}"),
            value: width.to_string(),
            layer: "observation / scale".to_string(),
            role: "Width of one rolling fingerprint; generates boundary candidates".to_string(),
            range: "positive usize; independent per window".to_string(),
            depends_on: "candidate modulus is derived from window count and avg".to_string(),
        });
    }
    params.push(ParamSpec {
        name: "modulus_factor".to_string(),
        value: modulus_factor.to_string(),
        layer: "observation / density".to_string(),
        role: "Scales the modulo used to emit candidates; larger means sparser".to_string(),
        range: "positive usize; x1..x4 measured".to_string(),
        depends_on: "effective modulus = avg / window_count * factor".to_string(),
    });
    params.push(ParamSpec {
        name: "selection".to_string(),
        value: selection.as_str().to_string(),
        layer: "selection".to_string(),
        role: "Policy for choosing a candidate near the target offset".to_string(),
        range: "nearest, before, after, fingerprint, shuffled, inverse, combined, median, outlier, repetition"
            .to_string(),
        depends_on: "candidate set and avg".to_string(),
    });
    for (name, value, role) in [
        ("min", min, "Lower bound; no boundary before this size"),
        ("avg", avg, "Target offset for boundary selection"),
        ("max", max, "Upper bound; boundary forced here"),
    ] {
        params.push(ParamSpec {
            name: name.to_string(),
            value: value.to_string(),
            layer: "constraint".to_string(),
            role: role.to_string(),
            range: "0 < min <= avg <= max".to_string(),
            depends_on: "modulus derivation uses avg and window count".to_string(),
        });
    }
    let report = ParamsReport {
        schema_version: 1,
        algorithm_version: 2,
        config: format!(
            "min={min},avg={avg},max={max},windows={windows:?},modulus_x{modulus_factor},selection={}",
            selection.as_str()
        ),
        learned_weights: false,
        attention_module: false,
        params,
    };
    write_params_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} values, learned_weights={}, attention={})",
        report.params.len(),
        report.learned_weights,
        report.attention_module
    );
    Ok(())
}

fn feature_probe_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/feature-probe".to_string();
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut observation = 256usize;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --windows value '{value}'"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--observation" => {
                let value = take_value(&args, &mut i, "--observation")?;
                observation = value
                    .parse()
                    .map_err(|_| format!("invalid --observation value '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value.parse().map_err(|_| "invalid --max-commits")?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value.parse().map_err(|_| "invalid --max-pairs")?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| "invalid --history-max-file-bytes")?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    if validation_repos.is_empty() {
        return Err("feature-probe requires --validation-git-repo".to_string());
    }
    let base = Scale::Small.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let modulus = multiscale_modulus(&windows, config.avg, modulus_factor);
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }
    let mut raw_samples: Vec<Vec<f64>> = B1FeatureKind::ALL.iter().map(|_| Vec::new()).collect();
    let mut quantized: Vec<Vec<u8>> = B1FeatureKind::ALL.iter().map(|_| Vec::new()).collect();
    for pair in &pairs {
        for position in multiscale_candidates(&pair.new, &windows, config.avg, modulus_factor) {
            for (index, kind) in B1FeatureKind::ALL.iter().enumerate() {
                raw_samples[index].push(feature_raw(
                    *kind,
                    &pair.old,
                    &pair.new,
                    position,
                    observation,
                ));
                quantized[index].push(feature_value(
                    *kind,
                    &pair.old,
                    &pair.new,
                    position,
                    observation,
                ));
            }
        }
    }
    let rows: Vec<FeatureProbeRow> = B1FeatureKind::ALL
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let mut values = quantized[index].clone();
            values.sort_unstable();
            let len = values.len().max(1);
            let percentile =
                |fraction: f64| values[((len as f64 * fraction) as usize).min(len - 1)];
            let mut histogram = vec![0usize; 16];
            for value in &quantized[index] {
                histogram[((*value as usize) * 16 / 256).min(15)] += 1;
            }
            let adjacent = quantized[index]
                .windows(2)
                .map(|pair| (pair[0] as i32 - pair[1] as i32).unsigned_abs() as f64)
                .sum::<f64>()
                / quantized[index].len().saturating_sub(1).max(1) as f64;
            let distinct_raw = raw_samples[index]
                .iter()
                .map(|value| value.to_bits())
                .collect::<BTreeSet<_>>()
                .len();
            let distinct_q = values.iter().collect::<BTreeSet<_>>().len();
            FeatureProbeRow {
                feature: kind.as_str().to_string(),
                min: values[0],
                p50: percentile(0.5),
                p95: percentile(0.95),
                max: values[len - 1],
                saturation_high: values.iter().filter(|value| **value == 255).count() as f64
                    / len as f64,
                saturation_low: values.iter().filter(|value| **value == 0).count() as f64
                    / len as f64,
                unique_values: distinct_q,
                iqr: (percentile(0.75) as f64) - (percentile(0.25) as f64),
                histogram,
                mean_adjacent_diff: adjacent,
                quantization_collision: if distinct_raw == 0 {
                    0.0
                } else {
                    (distinct_raw.saturating_sub(distinct_q) as f64) / distinct_raw as f64
                },
            }
        })
        .collect();
    let mut correlations = Vec::new();
    for left in 0..B1FeatureKind::ALL.len() {
        for right in (left + 1)..B1FeatureKind::ALL.len() {
            let a = &raw_samples[left];
            let b = &raw_samples[right];
            let count = a.len().min(b.len());
            if count == 0 {
                continue;
            }
            let mean_a = a.iter().take(count).sum::<f64>() / count as f64;
            let mean_b = b.iter().take(count).sum::<f64>() / count as f64;
            let mut covariance = 0.0f64;
            let mut variance_a = 0.0f64;
            let mut variance_b = 0.0f64;
            for index in 0..count {
                let da = a[index] - mean_a;
                let db = b[index] - mean_b;
                covariance += da * db;
                variance_a += da * da;
                variance_b += db * db;
            }
            let denominator = (variance_a * variance_b).sqrt();
            correlations.push((
                B1FeatureKind::ALL[left].as_str().to_string(),
                B1FeatureKind::ALL[right].as_str().to_string(),
                if denominator == 0.0 {
                    0.0
                } else {
                    covariance / denominator
                },
            ));
        }
    }
    let report = FeatureProbeReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{},observation={}",
            config.min, config.avg, config.max, windows, modulus_factor, observation
        ),
        pairs: pairs.len(),
        window: observation,
        rows,
        correlations,
    };
    write_feature_probe_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} pairs, {} features)",
        report.pairs,
        report.rows.len()
    );
    for row in &report.rows {
        println!(
            "  {:20} min={:3} p50={:3} p95={:3} max={:3} sat255={:.3}",
            row.feature, row.min, row.p50, row.p95, row.max, row.saturation_high
        );
    }
    let _ = modulus;
    Ok(())
}

fn cross_scale_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/cross-scale".to_string();
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut observations = vec![32usize, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| "invalid --windows")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--observations" => {
                let value = take_value(&args, &mut i, "--observations")?;
                observations = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| "invalid --observations")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--max-commits" => {
                let v = take_value(&args, &mut i, "--max-commits")?;
                max_commits = v.parse().map_err(|_| "invalid --max-commits")?;
            }
            "--max-pairs" => {
                let v = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = v.parse().map_err(|_| "invalid --max-pairs")?;
            }
            "--history-max-file-bytes" => {
                let v = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes =
                    v.parse().map_err(|_| "invalid --history-max-file-bytes")?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    if validation_repos.is_empty() {
        return Err("cross-scale-probe requires --validation-git-repo".to_string());
    }
    let config = Scale::Small.chunk_config();
    let base_avg = config.avg;
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    for repo in &validation_repos {
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
    }

    let feature_count = B1FeatureKind::ALL.len();
    let mut samples: Vec<Vec<Vec<u8>>> = (0..feature_count)
        .map(|_| observations.iter().map(|_| Vec::new()).collect())
        .collect();
    for pair in &pairs {
        let positions = multiscale_candidates(&pair.new, &windows, base_avg, modulus_factor);
        for position in positions {
            for (feature_index, kind) in B1FeatureKind::ALL.iter().enumerate() {
                for (window_index, observation) in observations.iter().enumerate() {
                    samples[feature_index][window_index].push(feature_value(
                        *kind,
                        &pair.old,
                        &pair.new,
                        position,
                        *observation,
                    ));
                }
            }
        }
    }

    let correlation = |a: &[u8], b: &[u8]| -> f64 {
        let count = a.len().min(b.len());
        if count == 0 {
            return 0.0;
        }
        let mean_a = a.iter().take(count).map(|v| *v as f64).sum::<f64>() / count as f64;
        let mean_b = b.iter().take(count).map(|v| *v as f64).sum::<f64>() / count as f64;
        let mut cov = 0.0f64;
        let mut va = 0.0f64;
        let mut vb = 0.0f64;
        for index in 0..count {
            let da = a[index] as f64 - mean_a;
            let db = b[index] as f64 - mean_b;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
        let denominator = (va * vb).sqrt();
        if denominator == 0.0 {
            0.0
        } else {
            cov / denominator
        }
    };

    let mut rows = Vec::new();
    for (feature_index, kind) in B1FeatureKind::ALL.iter().enumerate() {
        for (window_index, observation) in observations.iter().enumerate() {
            let values = &samples[feature_index][window_index];
            let distinct = values.iter().collect::<BTreeSet<_>>().len();
            let adjacent = values
                .windows(2)
                .map(|pair| (pair[0] as i32 - pair[1] as i32).unsigned_abs() as f64)
                .sum::<f64>()
                / values.len().saturating_sub(1).max(1) as f64;
            rows.push(CrossScaleRow {
                feature: kind.as_str().to_string(),
                window: *observation,
                unique_values: distinct,
                saturation_high: values.iter().filter(|value| **value == 255).count() as f64
                    / values.len().max(1) as f64,
                adjacent_diff: adjacent,
            });
        }
    }
    let mut cross_scale = Vec::new();
    for (feature_index, kind) in B1FeatureKind::ALL.iter().enumerate() {
        for pair in observations.windows(2) {
            let left = observations
                .iter()
                .position(|value| *value == pair[0])
                .unwrap_or(0);
            let right = observations
                .iter()
                .position(|value| *value == pair[1])
                .unwrap_or(0);
            cross_scale.push((
                kind.as_str().to_string(),
                pair[0],
                pair[1],
                correlation(
                    &samples[feature_index][left],
                    &samples[feature_index][right],
                ),
            ));
        }
    }
    let mut info_gain = Vec::new();
    for (window_index, observation) in observations.iter().enumerate() {
        for left in 0..feature_count {
            for right in (left + 1)..feature_count {
                info_gain.push((
                    *observation,
                    B1FeatureKind::ALL[left].as_str().to_string(),
                    B1FeatureKind::ALL[right].as_str().to_string(),
                    conditional_information_gain(
                        &samples[left][window_index],
                        &samples[right][window_index],
                    ),
                ));
            }
        }
    }
    let report = CrossScaleReport {
        config: format!("candidate_windows={windows:?},modulus_x{modulus_factor}"),
        pairs: pairs.len(),
        windows: observations,
        rows,
        cross_scale,
        info_gain,
    };
    write_cross_scale_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} pairs, {} rows)",
        report.pairs,
        report.rows.len()
    );
    Ok(())
}

fn feature_ablation_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/feature-ablation".to_string();
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut validation_repos = Vec::new();
    let mut windows = vec![8usize, 32, 128, 512];
    let mut modulus_factor = 2usize;
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?)
            }
            "--windows" => {
                let value = take_value(&args, &mut i, "--windows")?;
                windows = value
                    .split(',')
                    .map(|part| {
                        part.trim()
                            .parse::<usize>()
                            .map_err(|_| "invalid --windows")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--modulus-factors" => {
                let value = take_value(&args, &mut i, "--modulus-factors")?;
                modulus_factor = value
                    .split(',')
                    .next()
                    .and_then(|part| part.trim().parse::<usize>().ok())
                    .unwrap_or(2);
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" => {
                let value = take_value(&args, &mut i, "--avg")?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--max-commits" => {
                let v = take_value(&args, &mut i, "--max-commits")?;
                max_commits = v.parse().map_err(|_| "invalid --max-commits")?;
            }
            "--max-pairs" => {
                let v = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = v.parse().map_err(|_| "invalid --max-pairs")?;
            }
            "--history-max-file-bytes" => {
                let v = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes =
                    v.parse().map_err(|_| "invalid --history-max-file-bytes")?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    if validation_repos.is_empty() {
        return Err("feature-ablation requires --validation-git-repo".to_string());
    }
    let base = Scale::Small.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let generator = CandidateGenerator::MultiScale {
        windows: windows.clone(),
        modulus_factor,
    };
    let history = HistoryOptions {
        max_commits,
        max_pairs,
        max_file_bytes: history_max_file_bytes,
    };
    let mut pairs = Vec::new();
    let mut pair_repos: Vec<String> = Vec::new();
    let mut pair_changes: Vec<String> = Vec::new();
    for repo in &validation_repos {
        let before = pairs.len();
        pairs.extend(extract_version_pairs(Path::new(repo), &history)?);
        for pair in pairs.iter().skip(before) {
            pair_repos.push(repo.clone());
            pair_changes.push(pair.change.as_str().to_string());
        }
    }

    let r = B1FeatureKind::Repetition;
    let f = B1FeatureKind::RollingFingerprint;
    let make = |kinds: Vec<B1FeatureKind>, scorer: Scorer| {
        Some(FeatureSelection {
            kinds,
            windows: vec![256],
            scorer,
        })
    };
    // Signal x Scorer factorial plus the B1-A.2 guard/tie-break variants.
    // Observation window and candidate set are fixed.
    let hybrid = |mode: HybridMode| {
        Some(HybridSelection {
            mode,
            repetition_window: 256,
            fingerprint_window: 32,
        })
    };
    let configs: Vec<(&str, Option<FeatureSelection>, Option<HybridSelection>)> = vec![
        ("S0_A0_production", None, None),
        ("S1_rep_raw", make(vec![r], Scorer::Raw), None),
        ("S2_fp_raw", make(vec![f], Scorer::Raw), None),
        ("S3_rep_minmax", make(vec![r], Scorer::PairNormalized), None),
        ("S4_fp_minmax", make(vec![f], Scorer::PairNormalized), None),
        ("S5_rep_hamming", make(vec![r], Scorer::HammingBits), None),
        ("S6_fp_hamming", make(vec![f], Scorer::HammingBits), None),
        ("S7_rep_rankmax", make(vec![r], Scorer::RankMax), None),
        ("S8_fp_rankmax", make(vec![f], Scorer::RankMax), None),
        ("G1_fp_guard", None, hybrid(HybridMode::FingerprintGuard)),
        (
            "G2_fp_tiebreak",
            None,
            hybrid(HybridMode::FingerprintTieBreak),
        ),
    ];
    let contents: Vec<Vec<u8>> = pairs.iter().map(|pair| pair.new.clone()).collect();
    let metadata = MetadataModel::default();
    let storage = |chunker: &dyn Chunker, data: &[Vec<u8>]| -> (u64, usize) {
        let mut unique: HashSet<([u8; 32], usize)> = HashSet::new();
        let mut references = 0u64;
        for bytes in data {
            for chunk in chunker.split(bytes) {
                references += 1;
                unique.insert((content_hash(&bytes[chunk.offset..chunk.end()]), chunk.len));
            }
        }
        let unique_bytes: u64 = unique.iter().map(|entry| entry.1 as u64).sum();
        let stored = unique_bytes
            + unique.len() as u64 * metadata.unique_record_bytes
            + references * metadata.reference_record_bytes;
        (stored, unique.len())
    };
    // Per-pair feature context, computed once over the same candidates every
    // config sees. Used only for failure analysis, never for selection.
    let pair_features: Vec<(f64, f64)> = pairs
        .iter()
        .map(|pair| {
            let positions = multiscale_candidates(&pair.new, &windows, config.avg, modulus_factor);
            if positions.is_empty() {
                return (0.0, 0.0);
            }
            let mut entropy = 0.0f64;
            let mut repetition = 0.0f64;
            for position in &positions {
                entropy +=
                    feature_value(B1FeatureKind::Entropy, &pair.old, &pair.new, *position, 256)
                        as f64;
                repetition += feature_value(
                    B1FeatureKind::Repetition,
                    &pair.old,
                    &pair.new,
                    *position,
                    256,
                ) as f64;
            }
            let count = positions.len() as f64;
            (entropy / count, repetition / count)
        })
        .collect();
    let mut rows = Vec::new();
    let mut per_pair_g: Vec<Vec<f64>> = Vec::new();
    let mut stored_bytes: Vec<u64> = Vec::new();
    for (id, feature_selection, hybrid_selection) in configs {
        let chunker = match (&feature_selection, &hybrid_selection) {
            (Some(selection), _) => CandidateChunker::with_features(
                generator.clone(),
                Selection::Fingerprint,
                config,
                selection.clone(),
            ),
            (None, Some(hybrid)) => CandidateChunker::with_hybrid(
                generator.clone(),
                Selection::Fingerprint,
                config,
                hybrid.clone(),
            ),
            (None, None) => {
                CandidateChunker::new(generator.clone(), Selection::Fingerprint, config)
            }
        };
        let started = Instant::now();
        let mut reused = 0u64;
        let mut new_bytes = 0u64;
        let mut resync = 0usize;
        let mut candidates_total = 0usize;
        let mut reused_chunks = 0u64;
        let mut new_chunks = 0u64;
        let mut sizes: Vec<usize> = Vec::new();
        let mut at_max = 0usize;
        let mut hybrid_stats = HybridStats::default();
        let mut pair_rates = Vec::with_capacity(pairs.len());
        for pair in &pairs {
            let candidates = chunker.candidates(&pair.new);
            candidates_total += candidates.len();
            if hybrid_selection.is_some() {
                let (_, hstats) = chunker.chunk_ends_stats(&pair.new, &candidates);
                hybrid_stats.chunks += hstats.chunks;
                hybrid_stats.pool_empty += hstats.pool_empty;
                hybrid_stats.tied_chunks += hstats.tied_chunks;
                hybrid_stats.tie_changed += hstats.tie_changed;
                hybrid_stats.guard_pool += hstats.guard_pool;
                hybrid_stats.guard_rejected += hstats.guard_rejected;
                hybrid_stats.g0_rejected += hstats.g0_rejected;
                hybrid_stats.changed += hstats.changed;
            }
            let stats = evaluate_pair(&chunker, pair);
            reused += stats.reused_bytes;
            new_bytes += stats.new_bytes;
            reused_chunks += stats.reused_chunks;
            new_chunks += stats.new_chunks;
            for size in &stats.new_chunk_sizes {
                sizes.push(*size);
                if *size >= config.max {
                    at_max += 1;
                }
            }
            pair_rates.push(if stats.new_bytes == 0 {
                0.0
            } else {
                stats.reused_bytes as f64 / stats.new_bytes as f64
            });
            if stats.resync_distance.is_some() {
                resync += 1;
            }
        }
        let elapsed = started.elapsed();
        let (stored, _) = storage(&chunker, &contents);
        sizes.sort_unstable();
        let size_at = |fraction: f64| {
            sizes
                .get(
                    ((sizes.len().max(1) as f64 * fraction) as usize)
                        .min(sizes.len().saturating_sub(1)),
                )
                .copied()
                .unwrap_or(0)
        };
        let description = if let Some(selection) = &feature_selection {
            format!(
                "features={:?}, windows={:?}, scorer={}",
                selection
                    .kinds
                    .iter()
                    .map(|kind| kind.as_str())
                    .collect::<Vec<_>>(),
                selection.windows,
                selection.scorer.as_str()
            )
        } else if let Some(hybrid) = &hybrid_selection {
            format!(
                "mode={}, repetition_window={}, fingerprint_window={}",
                hybrid.mode.as_str(),
                hybrid.repetition_window,
                hybrid.fingerprint_window
            )
        } else {
            "production fingerprint continuity".to_string()
        };
        rows.push(AblationRow {
            id: id.to_string(),
            config: description,
            pairs: pairs.len(),
            g_data: if new_bytes == 0 {
                0.0
            } else {
                reused as f64 / new_bytes as f64
            },
            resync_coverage: if pairs.is_empty() {
                0.0
            } else {
                resync as f64 / pairs.len() as f64
            },
            ns_per_candidate: elapsed.as_nanos() as f64 / candidates_total.max(1) as f64,
            throughput_mib_s: new_bytes as f64
                / elapsed.as_secs_f64().max(1e-9)
                / (1024.0 * 1024.0),
            delta_vs_a0: 0.0,
            delta_lcb: 0.0,
            delta_ucb: 0.0,
            g_storage: 0.0,
            chunk_match_rate: if new_chunks == 0 {
                0.0
            } else {
                reused_chunks as f64 / new_chunks as f64
            },
            chunk_min: size_at(0.0),
            chunk_p50: size_at(0.5),
            chunk_p95: size_at(0.95),
            chunk_max: size_at(1.0),
            at_max_rate: if sizes.is_empty() {
                0.0
            } else {
                at_max as f64 / sizes.len() as f64
            },
            guard_rejection_rate: if hybrid_stats.guard_pool == 0 {
                0.0
            } else {
                hybrid_stats.guard_rejected as f64 / hybrid_stats.guard_pool as f64
            },
            g0_rejected_rate: if hybrid_stats.chunks == 0 {
                0.0
            } else {
                hybrid_stats.g0_rejected as f64 / hybrid_stats.chunks as f64
            },
            tie_chunk_rate: if hybrid_stats.chunks == 0 {
                0.0
            } else {
                hybrid_stats.tied_chunks as f64 / hybrid_stats.chunks as f64
            },
            tie_changed_rate: if hybrid_stats.tied_chunks == 0 {
                0.0
            } else {
                hybrid_stats.tie_changed as f64 / hybrid_stats.tied_chunks as f64
            },
            boundary_change_rate: if hybrid_stats.chunks == 0 {
                0.0
            } else {
                hybrid_stats.changed as f64 / hybrid_stats.chunks as f64
            },
            delta_vs_g0: 0.0,
            g0_lcb: 0.0,
            g0_ucb: 0.0,
        });
        per_pair_g.push(pair_rates);
        stored_bytes.push(stored);
    }
    if let Some(baseline) = stored_bytes.first() {
        for (index, row) in rows.iter_mut().enumerate() {
            row.g_storage = if *baseline == 0 {
                0.0
            } else {
                (*baseline as f64 - stored_bytes[index] as f64) / *baseline as f64
            };
        }
    }
    if let Some(baseline) = per_pair_g.first() {
        for (index, row) in rows.iter_mut().enumerate() {
            let paired: Vec<(String, f64)> = pair_repos
                .iter()
                .zip(baseline.iter().zip(&per_pair_g[index]))
                .map(|(repo, (base, current))| (repo.clone(), current - base))
                .collect();
            let interval = bootstrap_cluster_ci(&paired, 2000, 0x4249_3131);
            row.delta_vs_a0 = interval.mean;
            row.delta_lcb = interval.lcb;
            row.delta_ucb = interval.ucb;
        }
    }
    if let Some(g0_index) = rows.iter().position(|row| row.id == "S1_rep_raw") {
        let g0 = per_pair_g[g0_index].clone();
        for (index, row) in rows.iter_mut().enumerate() {
            let paired: Vec<(String, f64)> = pair_repos
                .iter()
                .zip(g0.iter().zip(&per_pair_g[index]))
                .map(|(repo, (base, current))| (repo.clone(), current - base))
                .collect();
            let interval = bootstrap_cluster_ci(&paired, 2000, 0x4249_3131);
            row.delta_vs_g0 = interval.mean;
            row.g0_lcb = interval.lcb;
            row.g0_ucb = interval.ucb;
        }
    }
    let mut by_change: Vec<(String, String, usize, f64)> = Vec::new();
    let mut by_repo: Vec<(String, String, usize, f64)> = Vec::new();
    if let Some(baseline) = per_pair_g.first() {
        for (index, row) in rows.iter().enumerate() {
            let mut groups: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for (position, pattern) in pair_changes.iter().enumerate() {
                groups
                    .entry(pattern.clone())
                    .or_default()
                    .push(per_pair_g[index][position] - baseline[position]);
            }
            for (pattern, values) in groups {
                let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
                by_change.push((row.id.clone(), pattern, values.len(), mean));
            }
            let mut repos: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for (position, repo) in pair_repos.iter().enumerate() {
                repos
                    .entry(repo.clone())
                    .or_default()
                    .push(per_pair_g[index][position] - baseline[position]);
            }
            for (repo, values) in repos {
                let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
                by_repo.push((row.id.clone(), repo, values.len(), mean));
            }
        }
    }
    let config_ids: Vec<String> = rows.iter().map(|row| row.id.clone()).collect();
    let by_pair: Vec<PairDiagRow> = pairs
        .iter()
        .enumerate()
        .map(|(index, _)| PairDiagRow {
            repo: Path::new(&pair_repos[index])
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default(),
            change: pair_changes[index].clone(),
            mean_entropy: pair_features[index].0,
            mean_repetition: pair_features[index].1,
            rates: per_pair_g.iter().map(|rates| rates[index]).collect(),
        })
        .collect();
    let report = AblationReport {
        config: format!(
            "min={},avg={},max={},windows={:?},modulus_x{}",
            config.min, config.avg, config.max, windows, modulus_factor
        ),
        pairs: pairs.len(),
        rows,
        by_change,
        by_repo,
        config_ids,
        by_pair,
    };
    write_ablation_report(&report, Path::new(&out_dir))?;
    println!(
        "wrote {out_dir} ({} configs, {} pairs)",
        report.rows.len(),
        report.pairs
    );
    for row in &report.rows {
        println!(
            "  {:22} G_data={:.4} dG={:+.4} [{:+.4},{:+.4}] resync={:.4} ns/cand={:.0} throughput={:.1}MiB/s",
            row.id, row.g_data, row.delta_vs_a0, row.delta_lcb, row.delta_ucb,
            row.resync_coverage, row.ns_per_candidate, row.throughput_mib_s
        );
    }
    Ok(())
}

fn phase3_command(args: Vec<String>) -> Result<(), String> {
    let mut out_dir = "results/phase3".to_string();
    let mut scale = Scale::Small;
    let mut min = None;
    let mut avg = None;
    let mut max = None;
    let mut corpus_dirs = Vec::new();
    let mut git_repos = Vec::new();
    let mut git_max_total_bytes = 512 * 1024 * 1024;
    let mut git_max_blobs = 50_000usize;
    let mut max_file_bytes = 1024 * 1024u64;
    let mut include_git = false;
    let mut steps = 4usize;
    let mut max_rules = 512usize;
    let mut min_count = 2u64;
    let mut validation_repos = Vec::new();
    let mut test_repos = Vec::new();
    let mut gate_bootstrap = "pair".to_string();
    let mut max_commits = 500usize;
    let mut max_pairs = 500usize;
    let mut history_max_file_bytes = 1024 * 1024u64;
    let mut min_improvement = 0.0f64;
    let mut bootstrap = 200usize;
    let mut bootstrap_seed = 42u64;
    let mut max_resync_drop = 0.05f64;
    let mut max_frag_increase = 0.05f64;
    let mut max_unit_loss_increase = 0.05f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = take_value(&args, &mut i, "--out")?,
            "--scale" => {
                let value = take_value(&args, &mut i, "--scale")?;
                scale = Scale::parse(&value).ok_or_else(|| format!("unknown scale '{value}'"))?;
            }
            "--min" => {
                let value = take_value(&args, &mut i, "--min")?;
                min = Some(parse_size(&value).ok_or_else(|| format!("invalid --min '{value}'"))?);
            }
            "--avg" | "--target" => {
                let flag = args[i].clone();
                let value = take_value(&args, &mut i, &flag)?;
                avg = Some(parse_size(&value).ok_or_else(|| format!("invalid --avg '{value}'"))?);
            }
            "--max" => {
                let value = take_value(&args, &mut i, "--max")?;
                max = Some(parse_size(&value).ok_or_else(|| format!("invalid --max '{value}'"))?);
            }
            "--corpus" => corpus_dirs.push(take_value(&args, &mut i, "--corpus")?),
            "--git-repo" => git_repos.push(take_value(&args, &mut i, "--git-repo")?),
            "--git-max-total-bytes" => {
                let value = take_value(&args, &mut i, "--git-max-total-bytes")?;
                git_max_total_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-total-bytes value '{value}'"))?;
            }
            "--git-max-blobs" => {
                let value = take_value(&args, &mut i, "--git-max-blobs")?;
                git_max_blobs = value
                    .parse()
                    .map_err(|_| format!("invalid --git-max-blobs value '{value}'"))?;
            }
            "--max-file-bytes" => {
                let value = take_value(&args, &mut i, "--max-file-bytes")?;
                max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --max-file-bytes value '{value}'"))?;
            }
            "--include-git" => {
                include_git = true;
                i += 1;
            }
            "--validation-git-repo" => {
                validation_repos.push(take_value(&args, &mut i, "--validation-git-repo")?);
            }
            "--test-git-repo" => {
                test_repos.push(take_value(&args, &mut i, "--test-git-repo")?);
            }
            "--gate-bootstrap" => {
                gate_bootstrap = take_value(&args, &mut i, "--gate-bootstrap")?;
            }
            "--max-commits" => {
                let value = take_value(&args, &mut i, "--max-commits")?;
                max_commits = value
                    .parse()
                    .map_err(|_| format!("invalid --max-commits value '{value}'"))?;
            }
            "--max-pairs" => {
                let value = take_value(&args, &mut i, "--max-pairs")?;
                max_pairs = value
                    .parse()
                    .map_err(|_| format!("invalid --max-pairs value '{value}'"))?;
            }
            "--history-max-file-bytes" => {
                let value = take_value(&args, &mut i, "--history-max-file-bytes")?;
                history_max_file_bytes = value
                    .parse()
                    .map_err(|_| format!("invalid --history-max-file-bytes value '{value}'"))?;
            }
            "--min-improvement" => {
                let value = take_value(&args, &mut i, "--min-improvement")?;
                min_improvement = parse_f64(&value, "--min-improvement")?;
            }
            "--bootstrap" => {
                let value = take_value(&args, &mut i, "--bootstrap")?;
                bootstrap = value
                    .parse()
                    .map_err(|_| format!("invalid --bootstrap value '{value}'"))?;
            }
            "--bootstrap-seed" => {
                let value = take_value(&args, &mut i, "--bootstrap-seed")?;
                bootstrap_seed = value
                    .parse()
                    .map_err(|_| format!("invalid --bootstrap-seed value '{value}'"))?;
            }
            "--max-resync-drop" => {
                let value = take_value(&args, &mut i, "--max-resync-drop")?;
                max_resync_drop = parse_f64(&value, "--max-resync-drop")?;
            }
            "--max-frag-increase" => {
                let value = take_value(&args, &mut i, "--max-frag-increase")?;
                max_frag_increase = parse_f64(&value, "--max-frag-increase")?;
            }
            "--max-unit-loss-increase" => {
                let value = take_value(&args, &mut i, "--max-unit-loss-increase")?;
                max_unit_loss_increase = parse_f64(&value, "--max-unit-loss-increase")?;
            }
            "--steps" => {
                let value = take_value(&args, &mut i, "--steps")?;
                steps = value
                    .parse()
                    .map_err(|_| format!("invalid --steps value '{value}'"))?;
            }
            "--max-rules" => {
                let value = take_value(&args, &mut i, "--max-rules")?;
                max_rules = value
                    .parse()
                    .map_err(|_| format!("invalid --max-rules value '{value}'"))?;
            }
            "--min-count" => {
                let value = take_value(&args, &mut i, "--min-count")?;
                min_count = value
                    .parse()
                    .map_err(|_| format!("invalid --min-count value '{value}'"))?;
            }
            other => return Err(format!("unknown option '{other}'\n\n{}", usage())),
        }
    }

    if git_repos.is_empty() {
        return Err("--git-repo is required for phase3".to_string());
    }
    let base = scale.chunk_config();
    let config = ChunkConfig::new(
        min.unwrap_or(base.min),
        avg.unwrap_or(base.avg),
        max.unwrap_or(base.max),
    )?;
    let corpus = build_corpus(
        &corpus_dirs,
        &git_repos,
        false,
        42,
        scale,
        max_file_bytes,
        include_git,
        git_max_total_bytes,
        git_max_blobs,
    )?;

    if validation_repos.is_empty() {
        validation_repos.push(git_repos[0].clone());
    }
    let gate_bootstrap = GateBootstrap::parse(&gate_bootstrap)
        .ok_or_else(|| format!("unknown --gate-bootstrap value '{gate_bootstrap}'"))?;
    let report = Phase3Report::run(Phase3Config {
        scale,
        config,
        corpus,
        train_repos: git_repos.clone(),
        steps,
        max_rules,
        min_count,
        validation_repos,
        test_repos,
        history: HistoryOptions {
            max_commits,
            max_pairs,
            max_file_bytes: history_max_file_bytes,
        },
        min_improvement,
        bootstrap_iterations: bootstrap,
        bootstrap_seed,
        gate_bootstrap,
        max_resync_drop,
        max_fragmentation_increase: max_frag_increase,
        max_unit_loss_increase,
        source: git_repos[0].clone(),
    })?;
    write_phase3_report(&report, Path::new(&out_dir))?;

    println!(
        "wrote {out_dir} (train={}, validation={} pairs/{} repos, test={} repos, snapshots={}, rollbacks={})",
        report.train_files,
        report.validation_pairs,
        report.bootstrap.repo_count,
        report.test_repos.len(),
        report.journal.snapshots.len(),
        report.journal.rollbacks.len()
    );
    for step in &report.steps {
        println!(
            "  step {:2} model={} rules={:4}->{:4} dG={:+.4} LCBpair={:+.4} LCBrepo={:+.4} resync={:+.4} frag={:+.4} unit={:+.4} appl={:.3} match={:.3} chg={:.3} {}",
            step.step,
            step.model.0,
            step.rules,
            step.candidate_rules,
            step.delta_g,
            step.lcb_pair,
            step.lcb_repo,
            step.delta_resync,
            step.delta_fragmentation,
            step.delta_unit_loss,
            step.diagnostics.applicable_rule_ratio,
            step.diagnostics.matched_pair_ratio,
            step.diagnostics.changed_boundary_ratio,
            if step.accepted {
                "accepted"
            } else {
                "rejected"
            }
        );
    }
    if let Some(test) = &report.test {
        println!(
            "  test (held out): pairs={} G_data={:.4} resync={:.4} frag={:.4} unit={:.4} G_storage=unmeasured",
            test.overall.pairs,
            test.overall.g_data,
            test.overall.resync_coverage,
            test.overall.fragmentation_rate,
            test.overall.unit_loss
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // CLI plumbing; grouping would add more noise
fn build_corpus(
    corpus_dirs: &[String],
    git_repos: &[String],
    allow_synthetic: bool,
    seed: u64,
    scale: Scale,
    max_file_bytes: u64,
    include_git: bool,
    git_max_total_bytes: u64,
    git_max_blobs: usize,
) -> Result<Vec<CorpusFile>, String> {
    let mut corpus = Vec::new();
    if corpus_dirs.is_empty() && git_repos.is_empty() && allow_synthetic {
        corpus = synthetic_corpus(seed, scale);
    }
    for dir in corpus_dirs {
        corpus.extend(load_corpus_dir_with_options(
            Path::new(dir),
            max_file_bytes,
            include_git,
        )?);
    }
    if !git_repos.is_empty() {
        let options = GitCorpusOptions {
            max_file_bytes,
            max_total_bytes: git_max_total_bytes,
            max_blobs: git_max_blobs,
            max_versions_per_path: 16,
        };
        for repo in git_repos {
            corpus.extend(load_git_blobs(Path::new(repo), &options)?);
        }
    }
    if corpus.is_empty() {
        Err("corpus is empty".to_string())
    } else {
        Ok(corpus)
    }
}

fn build_chunkers(list: Option<&str>, config: ChunkConfig) -> Result<Vec<ChunkerSpec>, String> {
    let Some(list) = list else {
        return Ok(ChunkerSpec::all(config));
    };
    let mut chunkers = Vec::new();
    for name in list.split(',') {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        chunkers.push(match name {
            "fixed" => ChunkerSpec::Fixed { size: config.avg },
            "rabin" => ChunkerSpec::Rabin(config),
            "gear" => ChunkerSpec::Gear(config),
            "fastcdc" => ChunkerSpec::FastCdc(config),
            other => {
                return Err(format!(
                    "unknown algorithm '{other}' (fixed|rabin|gear|fastcdc)"
                ))
            }
        });
    }
    if chunkers.is_empty() {
        return Err("--algos selected no algorithms".to_string());
    }
    Ok(chunkers)
}
