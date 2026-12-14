//! Deterministic report writers (JSON, Markdown, CSV).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use hashpotato::Hex;

use crate::byte_bpe::{ByteBpeReport, EvaluationRow};
use crate::calibrate::CalibrationResult;
use crate::candidates::{
    AblationReport, BenchReport, BootstrapReport, BootstrapRow, CandidateReport, CandidateRow,
    ClassifierCheckReport, ControlReport, E2EReport, FinalReport, MicroReport, ParamsReport,
    PatternReport, ProfileReport, RecoveryReport, ResyncReport, ResyncRow, StreamReport,
};
use crate::feature_bpe::{FeatureBpeReport, FeatureRow};
use crate::features::{CrossScaleReport, FeatureProbeReport};
use crate::fragmentation::FragmentationStats;
use crate::harness::{AlgorithmReport, Experiment, FileResult};
use crate::history::{HistoryReport, PairAggregate, PairStats};
use crate::metrics::{DedupSummary, SizeStats, StabilityAggregate, StabilityStats};
use crate::pareto::ParetoReport;
use crate::phase3::{GroupRuleDiagnostics, MetricSet, Phase3Report, RuleDiagnostics};
use crate::sweep::{SweepReport, SweepRow};
use crate::timing::TimingStats;

/// Writes `run.json`, `summary.json`, `summary.md`, `dedup.csv`, and optionally
/// `boundaries.csv` under `out_dir`.
pub fn write_reports(
    experiment: &Experiment,
    out_dir: &Path,
    write_boundaries: bool,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;

    write_file(out_dir, "run.json", &run_json(experiment))?;
    write_file(out_dir, "summary.json", &summary_json(experiment))?;
    write_file(out_dir, "summary.md", &summary_markdown(experiment))?;
    write_file(out_dir, "dedup.csv", &dedup_csv(experiment))?;
    if write_boundaries {
        write_file(out_dir, "boundaries.csv", &boundaries_csv(experiment))?;
    }
    Ok(())
}

fn write_file(dir: &Path, name: &str, contents: &str) -> Result<(), String> {
    let path = dir.join(name);
    fs::write(&path, contents).map_err(|error| format!("{}: {error}", path.display()))
}

fn hex(bytes: &[u8]) -> String {
    format!("{}", Hex(bytes))
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn num(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "0.0".to_string()
    }
}

fn run_json(experiment: &Experiment) -> String {
    let mut out = String::new();
    let parallelism = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(0);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let git_commit = match git_commit() {
        Some(value) => format!("\"{}\"", json_escape(&value)),
        None => "null".to_string(),
    };
    out.push_str("{\n");
    out.push_str("  \"format_version\": 1,\n");
    let _ = writeln!(out, "  \"seed\": {},", experiment.seed);
    let _ = writeln!(out, "  \"scale\": \"{}\",", json_escape(&experiment.scale));
    let _ = writeln!(out, "  \"corpus_bytes\": {},", experiment.corpus_bytes);
    let _ = writeln!(
        out,
        "  \"corpus_hash\": \"{}\",",
        hex(&experiment.corpus_hash)
    );
    let _ = writeln!(
        out,
        "  \"metadata\": {{\"unique_record_bytes\": {}, \"reference_record_bytes\": {}}},",
        experiment.metadata.unique_record_bytes, experiment.metadata.reference_record_bytes
    );
    let _ = writeln!(
        out,
        "  \"environment\": {{\"os\": \"{}\", \"arch\": \"{}\", \"available_parallelism\": {}, \"profile\": \"{}\", \"package_version\": \"{}\", \"git_commit\": {}}},",
        std::env::consts::OS,
        std::env::consts::ARCH,
        parallelism,
        profile,
        env!("CARGO_PKG_VERSION"),
        git_commit
    );
    out.push_str("  \"timing\": {\"method\": \"single run per algorithm\", \"repeats\": 1},\n");
    out.push_str("  \"manifest\": [\n");
    for (index, entry) in experiment.manifest.iter().enumerate() {
        let comma = if index + 1 == experiment.manifest.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"id\": \"{}\", \"category\": \"{}\", \"size\": {}, \"blake3\": \"{}\"}}{}",
            json_escape(&entry.id),
            json_escape(&entry.category),
            entry.size,
            hex(&entry.hash),
            comma
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn git_commit() -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn summary_json(experiment: &Experiment) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"seed\": {},", experiment.seed);
    let _ = writeln!(out, "  \"scale\": \"{}\",", json_escape(&experiment.scale));
    let _ = writeln!(
        out,
        "  \"corpus_hash\": \"{}\",",
        hex(&experiment.corpus_hash)
    );
    out.push_str("  \"algorithms\": [\n");
    for (index, report) in experiment.reports.iter().enumerate() {
        let comma = if index + 1 == experiment.reports.len() {
            ""
        } else {
            ","
        };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"name\": \"{}\",", json_escape(&report.name));
        let _ = writeln!(
            out,
            "      \"params\": \"{}\",",
            json_escape(&report.params)
        );
        let _ = writeln!(out, "      \"min\": {},", report.min);
        let _ = writeln!(out, "      \"max\": {},", report.max);
        let _ = writeln!(out, "      \"elapsed_ms\": {},", report.elapsed_ms);
        let _ = writeln!(
            out,
            "      \"throughput_mib_s\": {},",
            num(report.throughput_mib_s)
        );
        let _ = writeln!(out, "      \"timing\": {},", timing_json(&report.timing, 6));
        let _ = writeln!(
            out,
            "      \"overall\": {},",
            dedup_json(&report.overall, 6)
        );
        let _ = writeln!(out, "      \"categories\": {},", categories_json(report, 6));
        let _ = writeln!(out, "      \"workloads\": {},", workloads_json(report, 6));
        let _ = writeln!(out, "      \"files\": {}", files_json(&report.files, 6));
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn indent(level: usize) -> String {
    " ".repeat(level * 2)
}

fn timing_json(timing: &TimingStats, level: usize) -> String {
    let pad = indent(level);
    format!(
        "{{\n{pad}  \"samples\": {},\n{pad}  \"min_ms\": {},\n{pad}  \"median_ms\": {},\n{pad}  \"mean_ms\": {},\n{pad}  \"p95_ms\": {},\n{pad}  \"stddev_ms\": {}\n{pad}}}",
        timing.samples,
        num(timing.min_ms),
        num(timing.median_ms),
        num(timing.mean_ms),
        num(timing.p95_ms),
        num(timing.stddev_ms)
    )
}

fn dedup_json(summary: &DedupSummary, level: usize) -> String {
    let pad = indent(level);
    let mut out = String::new();
    out.push_str("{\n");
    let fields = [
        ("input_bytes", summary.input_bytes.to_string()),
        ("input_chunks", summary.input_chunks.to_string()),
        ("unique_bytes", summary.unique_bytes.to_string()),
        ("unique_chunks", summary.unique_chunks.to_string()),
        ("reused_bytes", summary.reused_bytes.to_string()),
        ("reused_chunks", summary.reused_chunks.to_string()),
        ("unique_meta_bytes", summary.unique_meta_bytes.to_string()),
        (
            "reference_meta_bytes",
            summary.reference_meta_bytes.to_string(),
        ),
        (
            "total_storage_bytes",
            summary.total_storage_bytes.to_string(),
        ),
        ("storage_reduction", num(summary.storage_reduction)),
        ("reuse_rate", num(summary.reuse_rate)),
        ("chunk_match_rate", num(summary.chunk_match_rate)),
    ];
    for (index, (key, value)) in fields.iter().enumerate() {
        let _ = writeln!(out, "{pad}  \"{key}\": {value},");
        if index == fields.len() - 1 {
            let _ = writeln!(
                out,
                "{pad}  \"size\": {}",
                size_json(&summary.size, level + 1)
            );
        }
    }
    let _ = write!(out, "{pad}}}");
    out
}

fn size_json(size: &SizeStats, level: usize) -> String {
    let pad = indent(level);
    format!(
        "{{\n{pad}  \"count\": {},\n{pad}  \"mean\": {},\n{pad}  \"min\": {},\n{pad}  \"max\": {},\n{pad}  \"p05\": {},\n{pad}  \"p25\": {},\n{pad}  \"p50\": {},\n{pad}  \"p75\": {},\n{pad}  \"p95\": {},\n{pad}  \"p99\": {},\n{pad}  \"at_min\": {},\n{pad}  \"at_max\": {},\n{pad}  \"at_min_rate\": {},\n{pad}  \"at_max_rate\": {}\n{pad}}}",
        size.count,
        num(size.mean),
        size.min,
        size.max,
        size.p05,
        size.p25,
        size.p50,
        size.p75,
        size.p95,
        size.p99,
        size.at_min,
        size.at_max,
        num(size.at_min_rate),
        num(size.at_max_rate)
    )
}

fn categories_json(report: &AlgorithmReport, level: usize) -> String {
    categories_map_json(&report.categories, level)
}

fn categories_map_json(categories: &BTreeMap<String, DedupSummary>, level: usize) -> String {
    let pad = indent(level);
    let mut out = String::new();
    out.push_str("{\n");
    let keys: Vec<&String> = categories.keys().collect();
    for (index, key) in keys.iter().enumerate() {
        let comma = if index + 1 == keys.len() { "" } else { "," };
        let summary = categories.get(*key).expect("key came from the map");
        let _ = writeln!(
            out,
            "{pad}  \"{}\": {}{}",
            json_escape(key),
            dedup_json(summary, level + 2),
            comma
        );
    }
    let _ = write!(out, "{pad}}}");
    out
}

fn workloads_json(report: &AlgorithmReport, level: usize) -> String {
    let pad = indent(level);
    let mut out = String::new();
    out.push_str("{\n");
    let keys: Vec<&String> = report.workloads.keys().collect();
    for (index, key) in keys.iter().enumerate() {
        let comma = if index + 1 == keys.len() { "" } else { "," };
        let stats = report.workloads.get(*key).expect("key came from the map");
        let _ = writeln!(
            out,
            "{pad}  \"{}\": {}{}",
            json_escape(key),
            stability_json(stats, level + 2),
            comma
        );
    }
    let _ = write!(out, "{pad}}}");
    out
}

fn stability_json(stats: &StabilityAggregate, level: usize) -> String {
    let pad = indent(level);
    format!(
        "{{\n{pad}  \"variants\": {},\n{pad}  \"unchanged_bytes\": {},\n{pad}  \"reused_unchanged_bytes\": {},\n{pad}  \"lost_bytes\": {},\n{pad}  \"reuse_rate\": {},\n{pad}  \"resync_count\": {},\n{pad}  \"resync_none\": {},\n{pad}  \"mean_resync_distance\": {},\n{pad}  \"max_resync_distance\": {}\n{pad}}}",
        stats.variants,
        stats.unchanged_bytes,
        stats.reused_unchanged_bytes,
        stats.lost_bytes,
        num(stats.reuse_rate()),
        stats.resync_count,
        stats.resync_none,
        num(stats.mean_resync_distance()),
        stats.resync_max
    )
}

fn files_json(files: &[FileResult], level: usize) -> String {
    let pad = indent(level);
    let mut out = String::new();
    out.push_str("[\n");
    for (index, file) in files.iter().enumerate() {
        let comma = if index + 1 == files.len() { "" } else { "," };
        let stability = match &file.stability {
            Some(stats) => file_stability_json(stats, level + 2),
            None => "null".to_string(),
        };
        let _ = writeln!(
            out,
            "{pad}  {{\"file_id\": \"{}\", \"category\": \"{}\", \"variant\": \"{}\", \"summary\": {}, \"stability\": {}}}{comma}",
            json_escape(&file.file_id),
            json_escape(&file.category),
            json_escape(&file.variant),
            dedup_json(&file.summary, level + 2),
            stability
        );
    }
    let _ = write!(out, "{pad}]");
    out
}

fn file_stability_json(stats: &StabilityStats, level: usize) -> String {
    let pad = indent(level);
    let distance = match stats.resync_distance {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    };
    format!(
        "{{\n{pad}  \"unchanged_bytes\": {},\n{pad}  \"reused_unchanged_bytes\": {},\n{pad}  \"lost_bytes\": {},\n{pad}  \"chunks\": {},\n{pad}  \"matching_chunks\": {},\n{pad}  \"reuse_rate\": {},\n{pad}  \"resync_distance\": {}\n{pad}}}",
        stats.unchanged_bytes,
        stats.reused_unchanged_bytes,
        stats.lost_bytes,
        stats.chunks,
        stats.matching_chunks,
        num(stats.reuse_rate()),
        distance
    )
}

fn summary_markdown(experiment: &Experiment) -> String {
    let mut out = String::new();
    out.push_str("# CDC experiment summary\n\n");
    let _ = writeln!(out, "- seed: `{}`", experiment.seed);
    let _ = writeln!(out, "- scale: `{}`", experiment.scale);
    let _ = writeln!(
        out,
        "- corpus: {} files, {:.2} MiB",
        experiment.manifest.len(),
        experiment.corpus_bytes as f64 / (1024.0 * 1024.0)
    );
    let _ = writeln!(
        out,
        "- metadata: unique={} B/chunk, reference={} B/chunk",
        experiment.metadata.unique_record_bytes, experiment.metadata.reference_record_bytes
    );
    out.push_str(
        "- timings and throughput are informational; chunk boundaries and dedup metrics are deterministic.\n\n",
    );

    out.push_str("## Overall\n\n");
    out.push_str(
        "| algorithm | storage reduction | reuse rate | chunk match | chunks | unique | mean size | p95 | median ms | p95 ms | MiB/s |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for report in &experiment.reports {
        let summary = &report.overall;
        let _ = writeln!(
            out,
            "| {} | {:.2}% | {:.2}% | {:.2}% | {} | {} | {:.0} | {} | {:.2} | {:.2} | {:.2} |",
            report.name,
            summary.storage_reduction * 100.0,
            summary.reuse_rate * 100.0,
            summary.chunk_match_rate * 100.0,
            summary.input_chunks,
            summary.unique_chunks,
            summary.size.mean,
            summary.size.p95,
            report.timing.median_ms,
            report.timing.p95_ms,
            report.throughput_mib_s
        );
    }
    out.push('\n');

    let categories: BTreeSet<String> = experiment
        .reports
        .iter()
        .flat_map(|report| report.categories.keys().cloned())
        .collect();
    if !categories.is_empty() {
        out.push_str("## Category storage reduction\n\n| algorithm |");
        for category in &categories {
            let _ = write!(out, " {category} |");
        }
        out.push('\n');
        out.push_str("|---|");
        for _ in &categories {
            out.push_str("---:|");
        }
        out.push('\n');
        for report in &experiment.reports {
            let _ = write!(out, "| {} |", report.name);
            for category in &categories {
                match report.categories.get(category) {
                    Some(summary) => {
                        let _ = write!(out, " {:.2}% |", summary.storage_reduction * 100.0);
                    }
                    None => out.push_str(" - |"),
                }
            }
            out.push('\n');
        }
        out.push('\n');
    }

    let workloads: BTreeSet<String> = experiment
        .reports
        .iter()
        .flat_map(|report| report.workloads.keys().cloned())
        .collect();
    if !workloads.is_empty() {
        out.push_str("## Workload unchanged-byte reuse\n\n| algorithm |");
        for workload in &workloads {
            let _ = write!(out, " {workload} |");
        }
        out.push('\n');
        out.push_str("|---|");
        for _ in &workloads {
            out.push_str("---:|");
        }
        out.push('\n');
        for report in &experiment.reports {
            let _ = write!(out, "| {} |", report.name);
            for workload in &workloads {
                match report.workloads.get(workload) {
                    Some(stats) => {
                        let _ = write!(out, " {:.2}% |", stats.reuse_rate() * 100.0);
                    }
                    None => out.push_str(" - |"),
                }
            }
            out.push('\n');
        }
        out.push('\n');

        out.push_str("## Mean resync distance (bytes)\n\n| algorithm |");
        for workload in &workloads {
            let _ = write!(out, " {workload} |");
        }
        out.push('\n');
        out.push_str("|---|");
        for _ in &workloads {
            out.push_str("---:|");
        }
        out.push('\n');
        for report in &experiment.reports {
            let _ = write!(out, "| {} |", report.name);
            for workload in &workloads {
                match report.workloads.get(workload) {
                    Some(stats) => {
                        if stats.resync_count == 0 {
                            out.push_str(" - |");
                        } else {
                            let _ = write!(out, " {:.0} |", stats.mean_resync_distance());
                        }
                    }
                    None => out.push_str(" - |"),
                }
            }
            out.push('\n');
        }
        out.push('\n');
    }

    out.push_str("## Parameters\n\n");
    for report in &experiment.reports {
        let _ = writeln!(out, "- `{}`: {}", report.name, report.params);
    }
    out
}

/// Writes `sweep.json`, `sweep.md`, and `sweep.csv` under `out_dir`.
pub fn write_sweep_reports(report: &SweepReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "sweep.json", &sweep_json(report))?;
    write_file(out_dir, "sweep.md", &sweep_markdown(report))?;
    write_file(out_dir, "sweep.csv", &sweep_csv(report))?;
    Ok(())
}

fn sweep_json(report: &SweepReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"seed\": {},", report.seed);
    let _ = writeln!(out, "  \"scale\": \"{}\",", json_escape(&report.scale));
    let _ = writeln!(out, "  \"corpus_bytes\": {},", report.corpus_bytes);
    let _ = write!(out, "  \"sizes\": [");
    for (index, size) in report.sizes.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{size}");
    }
    out.push_str("],\n");
    out.push_str("  \"manifest\": [\n");
    for (index, entry) in report.manifest.iter().enumerate() {
        let comma = if index + 1 == report.manifest.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"id\": \"{}\", \"category\": \"{}\", \"size\": {}, \"blake3\": \"{}\"}}{}",
            json_escape(&entry.id),
            json_escape(&entry.category),
            entry.size,
            hex(&entry.hash),
            comma
        );
    }
    out.push_str("  ],\n  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"size\": {},", row.size);
        let _ = writeln!(
            out,
            "      \"algorithm\": \"{}\",",
            json_escape(&row.algorithm)
        );
        let _ = writeln!(out, "      \"min\": {},", row.min);
        let _ = writeln!(out, "      \"max\": {},", row.max);
        let _ = writeln!(out, "      \"elapsed_ms\": {},", row.elapsed_ms);
        let _ = writeln!(
            out,
            "      \"throughput_mib_s\": {},",
            num(row.throughput_mib_s)
        );
        let _ = writeln!(out, "      \"overall\": {},", dedup_json(&row.overall, 6));
        let _ = writeln!(
            out,
            "      \"categories\": {},",
            categories_map_json(&row.categories, 6)
        );
        out.push_str("      \"workloads\": {\n");
        let keys: Vec<&String> = row.workloads.keys().collect();
        for (key_index, key) in keys.iter().enumerate() {
            let key_comma = if key_index + 1 == keys.len() { "" } else { "," };
            let stats = row.workloads.get(*key).expect("key came from the map");
            let _ = writeln!(
                out,
                "        \"{}\": {}{}",
                json_escape(key),
                stability_json(stats, 5),
                key_comma
            );
        }
        out.push_str("      }\n");
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn workload_reuse(row: &SweepRow, name: &str) -> Option<f64> {
    row.workloads.get(name).map(|stats| stats.reuse_rate())
}

fn workload_resync(row: &SweepRow, name: &str) -> Option<f64> {
    row.workloads.get(name).and_then(|stats| {
        if stats.resync_count == 0 {
            None
        } else {
            Some(stats.mean_resync_distance())
        }
    })
}

fn sweep_markdown(report: &SweepReport) -> String {
    let mut out = String::new();
    out.push_str("# CDC chunk-size sweep\n\n");
    let _ = writeln!(out, "- seed: `{}`", report.seed);
    let _ = writeln!(out, "- scale: `{}`", report.scale);
    let _ = writeln!(
        out,
        "- corpus: {} files, {:.2} MiB",
        report.manifest.len(),
        report.corpus_bytes as f64 / (1024.0 * 1024.0)
    );
    let _ = writeln!(
        out,
        "- sizes: {}",
        report
            .sizes
            .iter()
            .map(|size| size.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    out.push_str(
        "- timings are informational; chunk boundaries and metrics are deterministic.\n\n",
    );
    out.push_str(
        "| size | algorithm | min | max | storage reduction | reuse | chunk match | chunks | mean | p95 | unchanged reuse | insert-mid reuse | insert-mid resync | MiB/s |\n",
    );
    out.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let unchanged = workload_reuse(row, "unchanged")
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let insert_mid = workload_reuse(row, "insert-mid")
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let resync = workload_resync(row, "insert-mid")
            .map(|value| format!("{value:.0}"))
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.2}% | {:.2}% | {:.2}% | {} | {:.0} | {} | {} | {} | {} | {:.2} |",
            row.size,
            row.algorithm,
            row.min,
            row.max,
            row.overall.storage_reduction * 100.0,
            row.overall.reuse_rate * 100.0,
            row.overall.chunk_match_rate * 100.0,
            row.overall.input_chunks,
            row.overall.size.mean,
            row.overall.size.p95,
            unchanged,
            insert_mid,
            resync,
            row.throughput_mib_s
        );
    }
    out
}

fn sweep_csv(report: &SweepReport) -> String {
    let mut out = String::new();
    out.push_str(
        "size,algorithm,min,max,storage_reduction,reuse_rate,chunk_match_rate,input_chunks,unique_chunks,mean_size,p50,p95,at_max_rate,unchanged_reuse,insert_mid_reuse,overwrite_reuse,insert_mid_resync,elapsed_ms,throughput_mib_s\n",
    );
    for row in &report.rows {
        let unchanged = workload_reuse(row, "unchanged")
            .map(|value| format!("{value:.6}"))
            .unwrap_or_default();
        let insert_mid = workload_reuse(row, "insert-mid")
            .map(|value| format!("{value:.6}"))
            .unwrap_or_default();
        let overwrite = workload_reuse(row, "overwrite")
            .map(|value| format!("{value:.6}"))
            .unwrap_or_default();
        let resync = workload_resync(row, "insert-mid")
            .map(|value| format!("{value:.0}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "{},{},{},{},{:.6},{:.6},{:.6},{},{},{:.0},{},{},{:.6},{},{},{},{},{},{}",
            row.size,
            csv_escape(&row.algorithm),
            row.min,
            row.max,
            row.overall.storage_reduction,
            row.overall.reuse_rate,
            row.overall.chunk_match_rate,
            row.overall.input_chunks,
            row.overall.unique_chunks,
            row.overall.size.mean,
            row.overall.size.p50,
            row.overall.size.p95,
            row.overall.size.at_max_rate,
            unchanged,
            insert_mid,
            overwrite,
            resync,
            row.elapsed_ms,
            num(row.throughput_mib_s)
        );
    }
    out
}

/// Writes `phase3.json`, `phase3.md`, and `phase3.csv` under `out_dir`.
pub fn write_phase3_report(report: &Phase3Report, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "phase3.json", &phase3_json(report))?;
    write_file(out_dir, "phase3.md", &phase3_markdown(report))?;
    write_file(out_dir, "phase3.csv", &phase3_csv(report))?;
    Ok(())
}

fn phase3_json(report: &Phase3Report) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"source\": \"{}\",", json_escape(&report.source));
    let write_repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    write_repo_array(&mut out, "train_repos", &report.train_repos);
    write_repo_array(&mut out, "validation_repos", &report.validation_repos);
    write_repo_array(&mut out, "test_repos", &report.test_repos);
    let _ = writeln!(out, "  \"train_files\": {},", report.train_files);
    let _ = writeln!(out, "  \"train_bytes\": {},", report.train_bytes);
    let _ = writeln!(out, "  \"validation_pairs\": {},", report.validation_pairs);
    let _ = writeln!(
        out,
        "  \"bootstrap\": {{\"seed\": {}, \"iterations\": {}, \"ci_method\": \"{}\", \"pair_count\": {}, \"unique_paths\": {}, \"repo_count\": {}, \"pair_extraction\": \"{}\", \"duplicate_policy\": \"{}\", \"gate_bootstrap\": \"{}\"}},",
        report.bootstrap.seed,
        report.bootstrap.iterations,
        json_escape(&report.bootstrap.ci_method),
        report.bootstrap.pair_count,
        report.bootstrap.unique_paths,
        report.bootstrap.repo_count,
        json_escape(&report.bootstrap.pair_extraction),
        json_escape(&report.bootstrap.duplicate_policy),
        json_escape(&report.bootstrap.gate_bootstrap)
    );
    out.push_str("  \"snapshots\": [\n");
    for (index, snapshot) in report.journal.snapshots.iter().enumerate() {
        let comma = if index + 1 == report.journal.snapshots.len() {
            ""
        } else {
            ","
        };
        let parent = snapshot
            .parent
            .map(|id| id.0.to_string())
            .unwrap_or_else(|| "null".to_string());
        let _ = writeln!(
            out,
            "    {{\"id\": {}, \"version\": {}, \"parent\": {}, \"base\": \"{}\", \"target_avg\": {}, \"rules\": {}, \"hash\": \"{}\"}}{comma}",
            snapshot.id.0,
            snapshot.version,
            parent,
            json_escape(&snapshot.base),
            snapshot.target_avg,
            snapshot.rules,
            hex(&snapshot.hash)
        );
    }
    out.push_str("  ],\n  \"steps\": [\n");
    for (index, step) in report.steps.iter().enumerate() {
        let comma = if index + 1 == report.steps.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"step\": {}, \"model\": {}, \"rules\": {}, \"candidate_rules\": {}, \"train_files\": {}, \"g_data_before\": {}, \"g_data_after\": {}, \"g_storage\": {}, \"delta_g\": {}, \"lcb_pair\": {}, \"lcb_repo\": {}, \"lcb_path\": {}, \"lcb\": {}, \"recent\": {}, \"historical\": {}, \"drift\": {}, \"delta_resync\": {}, \"delta_fragmentation\": {}, \"delta_unit_loss\": {}, \"diagnostics\": {}, \"accepted\": {}, \"reason\": \"{}\"}}{comma}",
            step.step,
            step.model.0,
            step.rules,
            step.candidate_rules,
            step.train_files,
            num(step.g_data_before),
            num(step.g_data_after),
            num_opt(step.g_storage),
            num(step.delta_g),
            num(step.lcb_pair),
            num(step.lcb_repo),
            num(step.lcb_path),
            num(step.lcb),
            num(step.recent),
            num(step.historical),
            num(step.drift),
            num(step.delta_resync),
            num(step.delta_fragmentation),
            num(step.delta_unit_loss),
            diagnostics_json(&step.diagnostics),
            step.accepted,
            json_escape(&step.reason)
        );
    }
    out.push_str("  ],\n  \"updates\": [\n");
    for (index, update) in report.journal.updates.iter().enumerate() {
        let comma = if index + 1 == report.journal.updates.len() {
            ""
        } else {
            ","
        };
        let to = update
            .to
            .map(|id| id.0.to_string())
            .unwrap_or_else(|| "null".to_string());
        let _ = writeln!(
            out,
            "    {{\"step\": {}, \"from\": {}, \"to\": {}, \"accepted\": {}, \"input\": \"{}\", \"recent_before\": {}, \"recent_after\": {}}}{comma}",
            update.step,
            update.from.0,
            to,
            update.accepted,
            json_escape(&update.input_id),
            num(update.recent_before),
            num(update.recent_after)
        );
    }
    out.push_str("  ],\n  \"prequential\": [\n");
    for (index, record) in report.journal.prequential.iter().enumerate() {
        let comma = if index + 1 == report.journal.prequential.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"step\": {}, \"model\": {}, \"recent\": {}, \"historical\": {}, \"drift\": {}}}{comma}",
            record.step,
            record.model.0,
            num(record.recent),
            num(record.historical),
            num(record.drift)
        );
    }
    out.push_str("  ],\n  \"rollbacks\": [\n");
    for (index, rollback) in report.journal.rollbacks.iter().enumerate() {
        let comma = if index + 1 == report.journal.rollbacks.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"step\": {}, \"from\": {}, \"to\": {}, \"reason\": \"{}\", \"recent_before\": {}, \"recent_after\": {}}}{comma}",
            rollback.step,
            rollback.from.0,
            rollback.to.0,
            json_escape(&rollback.reason),
            num(rollback.recent_before),
            num(rollback.recent_after)
        );
    }
    out.push_str("  ],\n  \"test\": ");
    if let Some(test) = &report.test {
        let _ = writeln!(
            out,
            "{{\"overall\": {}, \"g_storage\": {}, \"by_repo\": {}, \"by_category\": {}}}",
            metric_json(&test.overall),
            num_opt(test.g_storage),
            metrics_map_json(&test.by_repo),
            metrics_map_json(&test.by_category)
        );
    } else {
        out.push_str("null\n");
    }
    out.push_str("}\n");
    out
}

fn metric_json(metric: &MetricSet) -> String {
    format!(
        "{{\"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"fragmentation_rate\": {}, \"unit_loss\": {}}}",
        metric.pairs,
        num(metric.g_data),
        num(metric.resync_coverage),
        num(metric.fragmentation_rate),
        num(metric.unit_loss)
    )
}

fn metrics_map_json(map: &BTreeMap<String, MetricSet>) -> String {
    let entries = map
        .iter()
        .map(|(key, value)| format!("\"{}\": {}", json_escape(key), metric_json(value)))
        .collect::<Vec<_>>();
    format!("{{{}}}", entries.join(", "))
}

fn group_diagnostics_json(value: &GroupRuleDiagnostics) -> String {
    format!(
        "{{\"applicable_rule_ratio\": {}, \"matched_pair_ratio\": {}, \"changed_boundary_ratio\": {}}}",
        num(value.applicable_rule_ratio),
        num(value.matched_pair_ratio),
        num(value.changed_boundary_ratio)
    )
}

fn group_diagnostics_map_json(map: &BTreeMap<String, GroupRuleDiagnostics>) -> String {
    let entries = map
        .iter()
        .map(|(key, value)| {
            format!(
                "\"{}\": {}",
                json_escape(key),
                group_diagnostics_json(value)
            )
        })
        .collect::<Vec<_>>();
    format!("{{{}}}", entries.join(", "))
}

fn diagnostics_json(value: &RuleDiagnostics) -> String {
    format!(
        "{{\"rule_count\": {}, \"applicable_rule_count\": {}, \"applicable_rule_ratio\": {}, \"matched_pair_count\": {}, \"matched_pair_ratio\": {}, \"changed_boundary_count\": {}, \"changed_boundary_ratio\": {}, \"by_repo\": {}, \"by_category\": {}}}",
        value.rule_count,
        value.applicable_rule_count,
        num(value.applicable_rule_ratio),
        value.matched_pair_count,
        num(value.matched_pair_ratio),
        value.changed_boundary_count,
        num(value.changed_boundary_ratio),
        group_diagnostics_map_json(&value.by_repo),
        group_diagnostics_map_json(&value.by_category)
    )
}

fn phase3_markdown(report: &Phase3Report) -> String {
    let mut out = String::new();
    out.push_str("# Phase 3-A online journal\n\n");
    let _ = writeln!(out, "- source: `{}`", report.source);
    let _ = writeln!(
        out,
        "- train: {} files / {:.2} MiB (repos: {})",
        report.train_files,
        report.train_bytes as f64 / (1024.0 * 1024.0),
        repo_list(&report.train_repos)
    );
    let _ = writeln!(
        out,
        "- validation: {} change pairs from {} repos ({})",
        report.validation_pairs,
        report.bootstrap.repo_count,
        repo_list(&report.validation_repos)
    );
    let _ = writeln!(out, "- test: {}", repo_list(&report.test_repos));
    let _ = writeln!(
        out,
        "- bootstrap: seed={}, iterations={}, CI={}, unique_paths={}, gate={}",
        report.bootstrap.seed,
        report.bootstrap.iterations,
        report.bootstrap.ci_method,
        report.bootstrap.unique_paths,
        report.bootstrap.gate_bootstrap
    );
    let _ = writeln!(
        out,
        "- snapshots: {} / updates: {} / rollbacks: {}",
        report.journal.snapshots.len(),
        report.journal.updates.len(),
        report.journal.rollbacks.len()
    );
    out.push_str(
        "\nValidation is measured on real version pairs. `G_data` is data-only reuse; `G_storage` is not measured yet. The gate uses the selected bootstrap LCB plus per-metric degradation limits.\n\n",
    );
    out.push_str(
        "| step | model | rules | train files | G_data before | G_data after | ΔG | LCB pair | LCB repo | LCB path | recent | historical | drift | Δresync | Δfrag | Δunit | accepted |\n",
    );
    out.push_str(
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n",
    );
    for step in &report.steps {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} |",
            step.step,
            step.model.0,
            step.rules,
            step.train_files,
            step.g_data_before,
            step.g_data_after,
            step.delta_g,
            step.lcb_pair,
            step.lcb_repo,
            step.lcb_path,
            step.recent,
            step.historical,
            step.drift,
            step.delta_resync,
            step.delta_fragmentation,
            step.delta_unit_loss,
            if step.accepted { "yes" } else { "no" }
        );
    }
    out.push_str("\n## Candidate rule-application diagnostics\n\n");
    out.push_str(
        "| step | rules | applicable | applicable ratio | matched pairs | matched ratio | changed boundaries | changed ratio |\n",
    );
    out.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for step in &report.steps {
        let diagnostic = &step.diagnostics;
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.4} | {} | {:.4} | {} | {:.4} |",
            step.step,
            diagnostic.rule_count,
            diagnostic.applicable_rule_count,
            diagnostic.applicable_rule_ratio,
            diagnostic.matched_pair_count,
            diagnostic.matched_pair_ratio,
            diagnostic.changed_boundary_count,
            diagnostic.changed_boundary_ratio
        );
    }
    if let Some(test) = &report.test {
        out.push_str("\n## Held-out test evaluation\n\n");
        out.push_str(
            "| scope | pairs | G_data | G_storage | resync | fragmentation | unit loss |\n",
        );
        out.push_str("|:---|---:|---:|:---|---:|---:|---:|\n");
        let _ = writeln!(
            out,
            "| overall | {} | {:.4} | unmeasured | {:.4} | {:.4} | {:.4} |",
            test.overall.pairs,
            test.overall.g_data,
            test.overall.resync_coverage,
            test.overall.fragmentation_rate,
            test.overall.unit_loss
        );
        for (name, metric) in &test.by_repo {
            let _ = writeln!(
                out,
                "| repo:{} | {} | {:.4} | unmeasured | {:.4} | {:.4} | {:.4} |",
                name,
                metric.pairs,
                metric.g_data,
                metric.resync_coverage,
                metric.fragmentation_rate,
                metric.unit_loss
            );
        }
        for (name, metric) in &test.by_category {
            let _ = writeln!(
                out,
                "| category:{} | {} | {:.4} | unmeasured | {:.4} | {:.4} | {:.4} |",
                name,
                metric.pairs,
                metric.g_data,
                metric.resync_coverage,
                metric.fragmentation_rate,
                metric.unit_loss
            );
        }
    }
    out
}

fn repo_list(repos: &[String]) -> String {
    if repos.is_empty() {
        "none".to_string()
    } else {
        repos
            .iter()
            .map(|repo| format!("`{repo}`"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn phase3_csv(report: &Phase3Report) -> String {
    let mut out = String::new();
    out.push_str("step,model,rules,candidate_rules,train_files,g_data_before,g_data_after,g_storage,delta_g,lcb_pair,lcb_repo,lcb_path,recent,historical,drift,delta_resync,delta_fragmentation,delta_unit_loss,applicable_rule_ratio,matched_pair_ratio,changed_boundary_ratio,accepted,reason\n");
    for step in &report.steps {
        let g_storage = match step.g_storage {
            Some(value) => format!("{value:.6}"),
            None => "unmeasured".to_string(),
        };
        let _ = writeln!(
            out,
            "{},{},{},{},{},{:.6},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{}",
            step.step,
            step.model.0,
            step.rules,
            step.candidate_rules,
            step.train_files,
            step.g_data_before,
            step.g_data_after,
            g_storage,
            step.delta_g,
            step.lcb_pair,
            step.lcb_repo,
            step.lcb_path,
            step.recent,
            step.historical,
            step.drift,
            step.delta_resync,
            step.delta_fragmentation,
            step.delta_unit_loss,
            format!("{:.6}", step.diagnostics.applicable_rule_ratio),
            format!("{:.6}", step.diagnostics.matched_pair_ratio),
            format!("{:.6}", step.diagnostics.changed_boundary_ratio),
            step.accepted,
            csv_escape(&step.reason)
        );
    }
    out
}

/// Writes `phase2.json`, `phase2.md`, and `phase2.csv` under `out_dir`.
pub fn write_phase2_report(report: &ParetoReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "phase2.json", &pareto_json(report))?;
    write_file(out_dir, "phase2.md", &pareto_markdown(report))?;
    write_file(out_dir, "phase2.csv", &pareto_csv(report))?;
    Ok(())
}

/// Writes `pareto.json`, `pareto.md`, and `pareto.csv` under `out_dir`.
pub fn write_pareto_report(report: &ParetoReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "pareto.json", &pareto_json(report))?;
    write_file(out_dir, "pareto.md", &pareto_markdown(report))?;
    write_file(out_dir, "pareto.csv", &pareto_csv(report))?;
    Ok(())
}

fn fragmentation_json(stats: &FragmentationStats, level: usize) -> String {
    let pad = indent(level);
    format!(
        "{{\n{pad}  \"units\": {},\n{pad}  \"preserved\": {},\n{pad}  \"contained\": {},\n{pad}  \"fragmented\": {},\n{pad}  \"lost\": {},\n{pad}  \"old_bytes\": {},\n{pad}  \"fragmented_bytes\": {},\n{pad}  \"rate\": {},\n{pad}  \"severity\": {},\n{pad}  \"mf\": {}\n{pad}}}",
        stats.units,
        stats.preserved,
        stats.contained,
        stats.fragmented,
        stats.lost,
        stats.old_bytes,
        stats.fragmented_bytes,
        num(stats.rate()),
        num(stats.severity()),
        num(stats.mf)
    )
}

fn num_opt(value: Option<f64>) -> String {
    match value {
        Some(value) => num(value),
        None => "null".to_string(),
    }
}

fn pareto_json(report: &ParetoReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"seed\": {},", report.seed);
    let _ = writeln!(out, "  \"scale\": \"{}\",", json_escape(&report.scale));
    let _ = writeln!(out, "  \"corpus_bytes\": {},", report.corpus_bytes);
    let _ = writeln!(out, "  \"corpus_hash\": \"{}\",", hex(&report.corpus_hash));
    let _ = writeln!(out, "  \"pair_count\": {},", report.pair_count);
    let head = match &report.head {
        Some(value) => format!("\"{}\"", json_escape(value)),
        None => "null".to_string(),
    };
    let _ = writeln!(out, "  \"head\": {head},");
    let split = match &report.split {
        Some(split) => format!(
            "{{\"train_files\": {}, \"eval_files\": {}, \"train_bytes\": {}, \"eval_bytes\": {}}}",
            split.train_files, split.eval_files, split.train_bytes, split.eval_bytes
        ),
        None => "null".to_string(),
    };
    let _ = writeln!(out, "  \"split\": {split},");
    let _ = writeln!(
        out,
        "  \"baseline\": \"{}\",",
        json_escape(&report.baseline)
    );
    let _ = writeln!(
        out,
        "  \"weights\": {{\"alpha\": {}, \"beta\": {}, \"lambda\": {}, \"w_d\": {}, \"w_s\": {}, \"w_c\": {}}},",
        num_opt(report.scores.alpha),
        num_opt(report.scores.beta),
        num_opt(report.scores.lambda),
        num_opt(report.scores.weight_dedup),
        num_opt(report.scores.weight_stability),
        num_opt(report.scores.weight_efficiency)
    );
    let _ = writeln!(
        out,
        "  \"pareto\": [{}],",
        report
            .pareto
            .iter()
            .map(|&index| format!("\"{}\"", json_escape(&report.points[index].raw.algorithm)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    out.push_str("  \"fronts\": {\n");
    let keys: Vec<&String> = report.fronts.keys().collect();
    for (index, key) in keys.iter().enumerate() {
        let comma = if index + 1 == keys.len() { "" } else { "," };
        let names = report
            .fronts
            .get(*key)
            .expect("key came from the map")
            .iter()
            .map(|&point_index| {
                format!(
                    "\"{}\"",
                    json_escape(&report.points[point_index].raw.algorithm)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "    \"{}\": [{}]{}", json_escape(key), names, comma);
    }
    out.push_str("  },\n");
    out.push_str("  \"points\": [\n");
    for (index, point) in report.points.iter().enumerate() {
        let comma = if index + 1 == report.points.len() {
            ""
        } else {
            ","
        };
        let raw = &point.raw;
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "      \"algorithm\": \"{}\",",
            json_escape(&raw.algorithm)
        );
        let _ = writeln!(
            out,
            "      \"storage_reduction\": {},",
            num(raw.storage_reduction)
        );
        let _ = writeln!(out, "      \"stored_bytes\": {},", raw.stored_bytes);
        let _ = writeln!(
            out,
            "      \"dedup_mean_chunk\": {},",
            num(raw.dedup_mean_chunk)
        );
        let _ = writeln!(
            out,
            "      \"dedup_size\": {},",
            size_json(&raw.dedup_size, 6)
        );
        let _ = writeln!(out, "      \"reuse_rate\": {},", num(raw.reuse_rate));
        let _ = writeln!(
            out,
            "      \"history_mean_chunk\": {},",
            num(raw.history_mean_chunk)
        );
        let _ = writeln!(
            out,
            "      \"history_size\": {},",
            size_json(&raw.history_size, 6)
        );
        let _ = writeln!(
            out,
            "      \"resync_coverage\": {},",
            num(raw.resync_coverage)
        );
        let _ = writeln!(
            out,
            "      \"mean_resync_distance\": {},",
            num_opt(raw.mean_resync_distance)
        );
        let _ = writeln!(
            out,
            "      \"throughput_mib_s\": {},",
            num(raw.throughput_mib_s)
        );
        let _ = writeln!(out, "      \"timing\": {},", timing_json(&raw.timing, 6));
        let _ = writeln!(
            out,
            "      \"dedup_boundary_change\": {},",
            num_opt(raw.dedup_boundary_change)
        );
        let _ = writeln!(
            out,
            "      \"history_boundary_change\": {},",
            num_opt(raw.history_boundary_change)
        );
        let fragmentation = raw
            .fragmentation
            .as_ref()
            .map(|stats| fragmentation_json(stats, 6))
            .unwrap_or_else(|| "null".to_string());
        let _ = writeln!(out, "      \"fragmentation\": {fragmentation},");
        let _ = writeln!(out, "      \"dedup_gain\": {},", num(point.dedup_gain));
        let _ = writeln!(
            out,
            "      \"stability_score\": {},",
            num_opt(point.stability_score)
        );
        let _ = writeln!(
            out,
            "      \"efficiency_score\": {},",
            num_opt(point.efficiency_score)
        );
        let _ = writeln!(
            out,
            "      \"combined_score\": {},",
            num_opt(point.combined_score)
        );
        let _ = writeln!(out, "      \"pareto\": {}", report.pareto.contains(&index));
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn pareto_markdown(report: &ParetoReport) -> String {
    let mut out = String::new();
    out.push_str("# Phase 2 Pareto evaluation\n\n");
    let _ = writeln!(out, "- seed: `{}`", report.seed);
    let _ = writeln!(out, "- scale: `{}`", report.scale);
    let _ = writeln!(
        out,
        "- corpus: {:.2} MiB",
        report.corpus_bytes as f64 / (1024.0 * 1024.0)
    );
    let _ = writeln!(out, "- corpus hash: `{}`", hex(&report.corpus_hash));
    let _ = writeln!(
        out,
        "- history HEAD: `{}`",
        report.head.as_deref().unwrap_or("unknown")
    );
    if let Some(split) = &report.split {
        let _ = writeln!(
            out,
            "- split: train {} files / {:.2} MiB, eval {} files / {:.2} MiB",
            split.train_files,
            split.train_bytes as f64 / (1024.0 * 1024.0),
            split.eval_files,
            split.eval_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    let _ = writeln!(out, "- real-history pairs: {}", report.pair_count);
    let _ = writeln!(out, "- baseline for `G_d`: `{}`", report.baseline);
    out.push_str(
        "- `G_d` is relative to the baseline's stored bytes; `R_c` is real-change byte reuse; `R_r` is resync coverage.\n",
    );
    out.push_str(
        "- weighted scores are blank unless all weights were supplied; `all_axes` uses the deterministic axes (storage, reuse, resync coverage), while throughput is a separate informational front.\n\n",
    );

    out.push_str(
        "| algorithm | storage reduction | G_d | dedup mean | R_c | R_r | history mean | mean resync | MiB/s | median ms | p95 ms | G_s | G_c | score | Pareto |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n");
    for (index, point) in report.points.iter().enumerate() {
        let raw = &point.raw;
        let resync = raw
            .mean_resync_distance
            .map(|value| format!("{value:.0}"))
            .unwrap_or_else(|| "-".to_string());
        let stability = point
            .stability_score
            .map(|value| format!("{value:.4}"))
            .unwrap_or_else(|| "-".to_string());
        let efficiency = point
            .efficiency_score
            .map(|value| format!("{value:.4}"))
            .unwrap_or_else(|| "-".to_string());
        let score = point
            .combined_score
            .map(|value| format!("{value:.4}"))
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(
            out,
            "| {} | {:.2}% | {:.2}% | {:.0} | {:.2}% | {:.2}% | {:.0} | {} | {:.2} | {:.2} | {:.2} | {} | {} | {} | {} |",
            raw.algorithm,
            raw.storage_reduction * 100.0,
            point.dedup_gain * 100.0,
            raw.dedup_mean_chunk,
            raw.reuse_rate * 100.0,
            raw.resync_coverage * 100.0,
            raw.history_mean_chunk,
            resync,
            raw.throughput_mib_s,
            raw.timing.median_ms,
            raw.timing.p95_ms,
            stability,
            efficiency,
            score,
            if report.pareto.contains(&index) { "yes" } else { "" }
        );
    }
    out.push('\n');
    out.push_str("## Size distribution\n\n");
    out.push_str(
        "| algorithm | dedup p05 | dedup p50 | dedup p95 | history p05 | history p50 | history p95 |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|\n");
    for point in &report.points {
        let dedup = &point.raw.dedup_size;
        let history = &point.raw.history_size;
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} |",
            point.raw.algorithm,
            dedup.p05,
            dedup.p50,
            dedup.p95,
            history.p05,
            history.p50,
            history.p95
        );
    }
    out.push('\n');
    out.push_str("## Boundary change vs Rabin\n\n");
    out.push_str("| algorithm | dedup BCR | history BCR |\n|---|---:|---:|\n");
    for point in &report.points {
        let dedup = point
            .raw
            .dedup_boundary_change
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let history = point
            .raw
            .history_boundary_change
            .map(|value| format!("{:.2}%", value * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(out, "| {} | {} | {} |", point.raw.algorithm, dedup, history);
    }
    out.push('\n');
    out.push_str("## Merge-unit fragmentation\n\n");
    out.push_str(
        "| algorithm | units | preserved | contained | fragmented | lost | fragmentation rate | severity | MF |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for point in &report.points {
        match &point.raw.fragmentation {
            Some(stats) => {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {} | {} | {:.2}% | {:.2}% | {:.4} |",
                    point.raw.algorithm,
                    stats.units,
                    stats.preserved,
                    stats.contained,
                    stats.fragmented,
                    stats.lost,
                    stats.rate() * 100.0,
                    stats.severity() * 100.0,
                    stats.mf
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "| {} | - | - | - | - | - | - | - | - |",
                    point.raw.algorithm
                );
            }
        }
    }
    out.push('\n');
    out.push_str("## Pareto fronts\n\n");
    for (name, front) in &report.fronts {
        let _ = writeln!(out, "**{name}**");
        out.push('\n');
        for &index in front {
            let _ = writeln!(out, "- `{}`", report.points[index].raw.algorithm);
        }
        out.push('\n');
    }
    out
}

fn pareto_csv(report: &ParetoReport) -> String {
    let mut out = String::new();
    out.push_str(
        "algorithm,storage_reduction,stored_bytes,dedup_mean_chunk,dedup_p05,dedup_p50,dedup_p95,reuse_rate,history_mean_chunk,history_p05,history_p50,history_p95,resync_coverage,mean_resync_distance,throughput_mib_s,median_ms,p95_ms,dedup_boundary_change,history_boundary_change,fragmentation_rate,fragmentation_severity,mf,fragmented_units,dedup_gain,stability_score,efficiency_score,combined_score,pareto\n",
    );
    for (index, point) in report.points.iter().enumerate() {
        let raw = &point.raw;
        let _ = writeln!(
            out,
            "{},{:.6},{},{:.0},{},{},{},{:.6},{:.0},{},{},{},{:.6},{},{:.6},{:.2},{:.2},{},{},{},{},{},{},{:.6},{},{},{},{}",
            csv_escape(&raw.algorithm),
            raw.storage_reduction,
            raw.stored_bytes,
            raw.dedup_mean_chunk,
            raw.dedup_size.p05,
            raw.dedup_size.p50,
            raw.dedup_size.p95,
            raw.reuse_rate,
            raw.history_mean_chunk,
            raw.history_size.p05,
            raw.history_size.p50,
            raw.history_size.p95,
            raw.resync_coverage,
            raw.mean_resync_distance
                .map(|value| format!("{value:.0}"))
                .unwrap_or_default(),
            raw.throughput_mib_s,
            raw.timing.median_ms,
            raw.timing.p95_ms,
            raw.dedup_boundary_change
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            raw.history_boundary_change
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            raw.fragmentation
                .as_ref()
                .map(|stats| format!("{:.6}", stats.rate()))
                .unwrap_or_default(),
            raw.fragmentation
                .as_ref()
                .map(|stats| format!("{:.6}", stats.severity()))
                .unwrap_or_default(),
            raw.fragmentation
                .as_ref()
                .map(|stats| format!("{:.6}", stats.mf))
                .unwrap_or_default(),
            raw.fragmentation
                .as_ref()
                .map(|stats| stats.fragmented.to_string())
                .unwrap_or_default(),
            point.dedup_gain,
            point
                .stability_score
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            point
                .efficiency_score
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            point
                .combined_score
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            report.pareto.contains(&index)
        );
    }
    out
}

/// Writes `calibration.json` and `calibration.md` under `out_dir`.
pub fn write_calibration_report(
    results: &[CalibrationResult],
    target_mean: usize,
    out_dir: &Path,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(
        out_dir,
        "calibration.json",
        &calibration_json(results, target_mean),
    )?;
    write_file(
        out_dir,
        "calibration.md",
        &calibration_markdown(results, target_mean),
    )
}

fn calibration_json(results: &[CalibrationResult], target_mean: usize) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"target_mean\": {target_mean},");
    out.push_str("  \"algorithms\": [\n");
    for (index, result) in results.iter().enumerate() {
        let comma = if index + 1 == results.len() { "" } else { "," };
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "      \"name\": \"{}\",",
            json_escape(&result.algorithm)
        );
        let _ = writeln!(
            out,
            "      \"params\": \"{}\",",
            json_escape(&result.params)
        );
        let _ = writeln!(out, "      \"iterations\": {},", result.iterations);
        let _ = writeln!(
            out,
            "      \"achieved\": {}",
            size_json(&result.achieved, 6)
        );
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn calibration_markdown(results: &[CalibrationResult], target_mean: usize) -> String {
    let mut out = String::new();
    out.push_str("# Mean chunk-size calibration\n\n");
    let _ = writeln!(out, "- target mean: {target_mean} bytes");
    out.push_str("- CDC masks are powers of two; achieved means can differ from the target.\n\n");
    out.push_str(
        "| algorithm | params | achieved mean | p05 | p50 | p95 | min | max | iterations |\n",
    );
    out.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for result in results {
        let stats = &result.achieved;
        let _ = writeln!(
            out,
            "| {} | {} | {:.0} | {} | {} | {} | {} | {} | {} |",
            result.algorithm,
            result.params,
            stats.mean,
            stats.p05,
            stats.p50,
            stats.p95,
            stats.min,
            stats.max,
            result.iterations
        );
    }
    out
}

/// Writes `history.json`, `history.md`, and `history.csv` under `out_dir`.
pub fn write_history_reports(report: &HistoryReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "history.json", &history_json(report))?;
    write_file(out_dir, "history.md", &history_markdown(report))?;
    write_file(out_dir, "history.csv", &history_csv(report))?;
    Ok(())
}

fn history_json(report: &HistoryReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(
        out,
        "  \"repository\": \"{}\",",
        json_escape(&report.repository)
    );
    let _ = writeln!(out, "  \"pair_count\": {},", report.pair_count);
    let head = match &report.head {
        Some(value) => format!("\"{}\"", json_escape(value)),
        None => "null".to_string(),
    };
    let _ = writeln!(out, "  \"head\": {head},");
    out.push_str("  \"algorithms\": [\n");
    for (index, algorithm) in report.algorithms.iter().enumerate() {
        let comma = if index + 1 == report.algorithms.len() {
            ""
        } else {
            ","
        };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"name\": \"{}\",", json_escape(&algorithm.name));
        let _ = writeln!(
            out,
            "      \"params\": \"{}\",",
            json_escape(&algorithm.params)
        );
        let _ = writeln!(out, "      \"size\": {},", size_json(&algorithm.size, 6));
        let _ = writeln!(
            out,
            "      \"overall\": {},",
            aggregate_json(&algorithm.overall, 6)
        );
        let _ = writeln!(
            out,
            "      \"by_change\": {},",
            aggregate_map_json(&algorithm.by_change, 6)
        );
        let _ = writeln!(
            out,
            "      \"by_binary\": {},",
            aggregate_map_json(&algorithm.by_binary, 6)
        );
        out.push_str("      \"pairs\": [\n");
        for (pair_index, record) in algorithm.records.iter().enumerate() {
            let pair_comma = if pair_index + 1 == algorithm.records.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(
                out,
                "        {{\"pair_id\": \"{}\", \"path\": \"{}\", \"change\": \"{}\", \"binary\": {}, \"stats\": {}}}{pair_comma}",
                json_escape(&record.pair_id),
                json_escape(&record.path),
                json_escape(&record.change),
                record.binary,
                pair_stats_json(&record.stats, 5)
            );
        }
        out.push_str("      ]\n");
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

fn aggregate_json(aggregate: &PairAggregate, level: usize) -> String {
    let pad = indent(level);
    format!(
        "{{\n{pad}  \"pairs\": {},\n{pad}  \"old_bytes\": {},\n{pad}  \"new_bytes\": {},\n{pad}  \"old_chunks\": {},\n{pad}  \"new_chunks\": {},\n{pad}  \"reused_bytes\": {},\n{pad}  \"reuse_rate\": {},\n{pad}  \"new_mean_chunk\": {},\n{pad}  \"resync_count\": {},\n{pad}  \"resync_none\": {},\n{pad}  \"resync_coverage\": {},\n{pad}  \"mean_resync_distance\": {}\n{pad}}}",
        aggregate.pairs,
        aggregate.old_bytes,
        aggregate.new_bytes,
        aggregate.old_chunks,
        aggregate.new_chunks,
        aggregate.reused_bytes,
        num(aggregate.reuse_rate()),
        num(aggregate.new_mean_chunk()),
        aggregate.resync_count,
        aggregate.resync_none,
        num(aggregate.resync_coverage()),
        num(aggregate.mean_resync_distance())
    )
}

fn aggregate_map_json(map: &BTreeMap<String, PairAggregate>, level: usize) -> String {
    let pad = indent(level);
    let mut out = String::new();
    out.push_str("{\n");
    let keys: Vec<&String> = map.keys().collect();
    for (index, key) in keys.iter().enumerate() {
        let comma = if index + 1 == keys.len() { "" } else { "," };
        let aggregate = map.get(*key).expect("key came from the map");
        let _ = writeln!(
            out,
            "{pad}  \"{}\": {}{}",
            json_escape(key),
            aggregate_json(aggregate, level + 2),
            comma
        );
    }
    let _ = write!(out, "{pad}}}");
    out
}

fn pair_stats_json(stats: &PairStats, level: usize) -> String {
    let pad = indent(level);
    let divergence = match stats.first_divergence_offset {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    };
    let resync = match stats.resync_distance {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    };
    format!(
        "{{\n{pad}  \"old_bytes\": {},\n{pad}  \"new_bytes\": {},\n{pad}  \"old_chunks\": {},\n{pad}  \"new_chunks\": {},\n{pad}  \"reused_bytes\": {},\n{pad}  \"reused_chunks\": {},\n{pad}  \"reuse_rate\": {},\n{pad}  \"prefix_match_bytes\": {},\n{pad}  \"first_divergence_offset\": {},\n{pad}  \"resync_distance\": {}\n{pad}}}",
        stats.old_bytes,
        stats.new_bytes,
        stats.old_chunks,
        stats.new_chunks,
        stats.reused_bytes,
        stats.reused_chunks,
        num(stats.reuse_rate),
        stats.prefix_match_bytes,
        divergence,
        resync
    )
}

fn history_markdown(report: &HistoryReport) -> String {
    let mut out = String::new();
    out.push_str("# Real adjacent-version history\n\n");
    let _ = writeln!(out, "- repository: `{}`", report.repository);
    let _ = writeln!(
        out,
        "- HEAD: `{}`",
        report.head.as_deref().unwrap_or("unknown")
    );
    let _ = writeln!(out, "- pairs: {}", report.pair_count);
    out.push_str(
        "- reuse is measured over new-version bytes; resync distance runs from the first non-matching chunk to the next matching chunk.\n\n",
    );

    out.push_str("## Overall\n\n");
    out.push_str(
        "| algorithm | pairs | new bytes | new mean chunk | p05 | p50 | p95 | reused bytes | reuse | resync coverage | mean resync | no resync |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for algorithm in &report.algorithms {
        let aggregate = &algorithm.overall;
        let resync = if aggregate.resync_count == 0 {
            "-".to_string()
        } else {
            format!("{:.0}", aggregate.mean_resync_distance())
        };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.0} | {} | {} | {} | {} | {:.2}% | {:.2}% | {} | {} |",
            algorithm.name,
            aggregate.pairs,
            aggregate.new_bytes,
            aggregate.new_mean_chunk(),
            algorithm.size.p05,
            algorithm.size.p50,
            algorithm.size.p95,
            aggregate.reused_bytes,
            aggregate.reuse_rate() * 100.0,
            aggregate.resync_coverage() * 100.0,
            resync,
            aggregate.resync_none
        );
    }
    out.push('\n');

    out.push_str("## Reuse by change kind\n\n");
    out.push_str("| algorithm | modify | rename |\n|---|---:|---:|\n");
    for algorithm in &report.algorithms {
        let modify = algorithm
            .by_change
            .get("modify")
            .map(|aggregate| format!("{:.2}%", aggregate.reuse_rate() * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let rename = algorithm
            .by_change
            .get("rename")
            .map(|aggregate| format!("{:.2}%", aggregate.reuse_rate() * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(out, "| {} | {} | {} |", algorithm.name, modify, rename);
    }
    out.push('\n');

    out.push_str("## Reuse by content type\n\n");
    out.push_str("| algorithm | text | binary |\n|---|---:|---:|\n");
    for algorithm in &report.algorithms {
        let text = algorithm
            .by_binary
            .get("text")
            .map(|aggregate| format!("{:.2}%", aggregate.reuse_rate() * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let binary = algorithm
            .by_binary
            .get("binary")
            .map(|aggregate| format!("{:.2}%", aggregate.reuse_rate() * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(out, "| {} | {} | {} |", algorithm.name, text, binary);
    }
    out.push('\n');

    out.push_str("## Parameters\n\n");
    for algorithm in &report.algorithms {
        let _ = writeln!(out, "- `{}`: {}", algorithm.name, algorithm.params);
    }
    out
}

fn history_csv(report: &HistoryReport) -> String {
    let mut out = String::new();
    out.push_str(
        "algorithm,pair_id,path,change,binary,old_bytes,new_bytes,old_chunks,new_chunks,reused_bytes,reused_chunks,reuse_rate,prefix_match_bytes,first_divergence_offset,resync_distance\n",
    );
    for algorithm in &report.algorithms {
        for record in &algorithm.records {
            let stats = &record.stats;
            let divergence = stats
                .first_divergence_offset
                .map(|value| value.to_string())
                .unwrap_or_default();
            let resync = stats
                .resync_distance
                .map(|value| value.to_string())
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{},{:.6},{},{},{}",
                csv_escape(&algorithm.name),
                csv_escape(&record.pair_id),
                csv_escape(&record.path),
                csv_escape(&record.change),
                record.binary,
                stats.old_bytes,
                stats.new_bytes,
                stats.old_chunks,
                stats.new_chunks,
                stats.reused_bytes,
                stats.reused_chunks,
                stats.reuse_rate,
                stats.prefix_match_bytes,
                divergence,
                resync
            );
        }
    }
    out
}

fn dedup_csv(experiment: &Experiment) -> String {
    let mut out = String::new();
    out.push_str(
        "algorithm,file,category,variant,input_bytes,chunks,unique_chunks,reused_bytes,reuse_rate,storage_reduction,mean_size,p50,p95,unchanged_bytes,reused_unchanged_bytes,resync_distance\n",
    );
    for report in &experiment.reports {
        for file in &report.files {
            let (unchanged, reused_unchanged, resync) = match &file.stability {
                Some(stats) => (
                    stats.unchanged_bytes.to_string(),
                    stats.reused_unchanged_bytes.to_string(),
                    stats
                        .resync_distance
                        .map(|value| value.to_string())
                        .unwrap_or_default(),
                ),
                None => (String::new(), String::new(), String::new()),
            };
            let _ = writeln!(
                out,
                "{},{},{},{},{},{},{},{},{:.6},{:.6},{:.0},{},{},{},{},{}",
                csv_escape(&report.name),
                csv_escape(&file.file_id),
                csv_escape(&file.category),
                csv_escape(&file.variant),
                file.summary.input_bytes,
                file.summary.input_chunks,
                file.summary.unique_chunks,
                file.summary.reused_bytes,
                file.summary.reuse_rate,
                file.summary.storage_reduction,
                file.summary.size.mean,
                file.summary.size.p50,
                file.summary.size.p95,
                unchanged,
                reused_unchanged,
                resync
            );
        }
    }
    out
}

fn boundaries_csv(experiment: &Experiment) -> String {
    let mut out = String::new();
    out.push_str("algorithm,file,variant,index,offset,len,blake3\n");
    for report in &experiment.reports {
        for boundary in &report.boundaries {
            let _ = writeln!(
                out,
                "{},{},{},{},{},{},{}",
                csv_escape(&report.name),
                csv_escape(&boundary.file_id),
                csv_escape(&boundary.variant),
                boundary.index,
                boundary.offset,
                boundary.len,
                hex(&boundary.hash)
            );
        }
    }
    out
}

fn csv_escape(value: &str) -> String {
    let needs_quotes = value
        .chars()
        .any(|ch| matches!(ch, ',' | '"' | '\n' | '\r'));
    if needs_quotes {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// Writes `bytebpe.json` and `bytebpe.md` under `out_dir`.
pub fn write_byte_bpe_report(report: &ByteBpeReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "bytebpe.json", &bytebpe_json(report))?;
    write_file(out_dir, "bytebpe.md", &bytebpe_markdown(report))?;
    Ok(())
}

fn bytebpe_row_json(row: &EvaluationRow) -> String {
    format!(
        "{{\"generator\": \"{}\", \"rules\": {}, \"split\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"fragmentation_rate\": {}, \"unit_loss\": {}, \"applicable_rule_count\": {}, \"applicable_rule_ratio\": {}, \"matched_pair_ratio\": {}, \"changed_boundary_ratio\": {}, \"train_ms\": {}, \"evaluate_ms\": {}}}",
        json_escape(&row.generator),
        row.rules,
        json_escape(&row.split),
        row.pairs,
        num(row.g_data),
        num(row.resync_coverage),
        num(row.fragmentation_rate),
        num(row.unit_loss),
        row.applicable_rule_count,
        num(row.applicable_rule_ratio),
        num(row.matched_pair_ratio),
        num(row.changed_boundary_ratio),
        row.train_ms,
        row.evaluate_ms
    )
}

fn bytebpe_json(report: &ByteBpeReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    repo_array(&mut out, "train_repos", &report.train_repos);
    repo_array(&mut out, "validation_repos", &report.validation_repos);
    repo_array(&mut out, "test_repos", &report.test_repos);
    let counts = report
        .rule_counts
        .iter()
        .map(|count| count.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(out, "  \"rule_counts\": [{counts}],");
    let _ = writeln!(out, "  \"max_train_bytes\": {},", report.max_train_bytes);
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {}{comma}", bytebpe_row_json(row));
    }
    out.push_str("  ],\n  \"largest_rule_stats\": [\n");
    for (index, stat) in report.largest_rule_stats.iter().enumerate() {
        let comma = if index + 1 == report.largest_rule_stats.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"left\": {}, \"right\": {}, \"merged\": {}, \"frequency\": {}, \"file_count\": {}, \"repo_count\": {}, \"category_count\": {}}}{comma}",
            stat.left, stat.right, stat.merged, stat.frequency, stat.file_count, stat.repo_count,
            stat.category_count
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn bytebpe_markdown(report: &ByteBpeReport) -> String {
    let mut out = String::new();
    out.push_str("# Byte-level BPE comparison (3-A.2)\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- training byte budget: {}", report.max_train_bytes);
    let _ = writeln!(out, "- rule counts: {:?}", report.rule_counts);
    let _ = writeln!(out, "- train repos: {}", repo_list(&report.train_repos));
    let _ = writeln!(
        out,
        "- validation repos: {}",
        repo_list(&report.validation_repos)
    );
    let _ = writeln!(out, "- test repos: {}", repo_list(&report.test_repos));
    out.push_str("\nRules create boundary candidates only; chunks respect min/max bounds.\n");
    out.push_str("`G_data` is data-only reuse. `G_storage` is not measured in this report.\n\n");
    out.push_str(
        "| generator | rules | split | pairs | G_data | resync | fragmentation | unit loss | applicable | matched pairs | changed boundaries | train ms | eval ms |\n",
    );
    out.push_str("|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {} |",
            row.generator,
            row.rules,
            row.split,
            row.pairs,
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
    out
}

/// Writes `featurebpe.json` and `featurebpe.md` under `out_dir`.
pub fn write_feature_bpe_report(report: &FeatureBpeReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "featurebpe.json", &featurebpe_json(report))?;
    write_file(out_dir, "featurebpe.md", &featurebpe_markdown(report))?;
    Ok(())
}

fn featurebpe_row_json(row: &FeatureRow) -> String {
    format!(
        "{{\"generator\": \"{}\", \"rules\": {}, \"split\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"fragmentation_rate\": {}, \"unit_loss\": {}, \"symbol_kinds\": {}, \"top_symbol_share\": {}, \"collision_rate\": {}, \"applicable_rule_count\": {}, \"applicable_rule_ratio\": {}, \"matched_pair_ratio\": {}, \"changed_boundary_ratio\": {}, \"train_ms\": {}, \"evaluate_ms\": {}}}",
        json_escape(&row.generator),
        row.rules,
        json_escape(&row.split),
        row.pairs,
        num(row.g_data),
        num(row.resync_coverage),
        num(row.fragmentation_rate),
        num(row.unit_loss),
        row.symbol_kinds,
        num(row.top_symbol_share),
        num(row.collision_rate),
        row.applicable_rule_count,
        num(row.applicable_rule_ratio),
        num(row.matched_pair_ratio),
        num(row.changed_boundary_ratio),
        row.train_ms,
        row.evaluate_ms
    )
}

fn featurebpe_json(report: &FeatureBpeReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    repo_array(&mut out, "train_repos", &report.train_repos);
    repo_array(&mut out, "validation_repos", &report.validation_repos);
    repo_array(&mut out, "test_repos", &report.test_repos);
    let counts = report
        .rule_counts
        .iter()
        .map(|count| count.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(out, "  \"rule_counts\": [{counts}],");
    let _ = writeln!(out, "  \"max_train_bytes\": {},", report.max_train_bytes);
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {}{comma}", featurebpe_row_json(row));
    }
    out.push_str("  ]\n}\n");
    out
}

fn featurebpe_markdown(report: &FeatureBpeReport) -> String {
    let mut out = String::new();
    out.push_str("# Feature-based BPE comparison (3-A.3)\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- training byte budget: {}", report.max_train_bytes);
    let _ = writeln!(out, "- rule counts: {:?}", report.rule_counts);
    let _ = writeln!(out, "- train repos: {}", repo_list(&report.train_repos));
    let _ = writeln!(
        out,
        "- validation repos: {}",
        repo_list(&report.validation_repos)
    );
    let _ = writeln!(out, "- test repos: {}", repo_list(&report.test_repos));
    out.push_str("\nFeature tracks are evaluated separately; no hybrid is used.\n");
    out.push_str("`G_data` is data-only reuse; `G_storage` is not measured here.\n\n");
    out.push_str(
        "| generator | rules | split | pairs | G_data | resync | fragmentation | unit loss | symbols | collide | applicable | changed boundaries | train ms | eval ms |\n",
    );
    out.push_str("|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {} | {:.4} | {:.4} | {:.4} | {} | {} |",
            row.generator,
            row.rules,
            row.split,
            row.pairs,
            row.g_data,
            row.resync_coverage,
            row.fragmentation_rate,
            row.unit_loss,
            row.symbol_kinds,
            row.collision_rate,
            row.applicable_rule_ratio,
            row.changed_boundary_ratio,
            row.train_ms,
            row.evaluate_ms
        );
    }
    out
}

/// Writes `candidates.json` and `candidates.md` under `out_dir`.
pub fn write_candidates_report(report: &CandidateReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "candidates.json", &candidates_json(report))?;
    write_file(out_dir, "candidates.md", &candidates_markdown(report))?;
    Ok(())
}

fn candidates_row_json(row: &CandidateRow) -> String {
    format!(
        "{{\"generator\": \"{}\", \"split\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"fragmentation_rate\": {}, \"unit_loss\": {}, \"density\": {}, \"gap_mean\": {}, \"gap_p50\": {}, \"gap_p95\": {}, \"quartile_balance\": {}, \"selected_gap_mean\": {}, \"selected_gap_p50\": {}, \"selected_gap_p95\": {}, \"selected_bias\": {}, \"target_distance\": {}, \"selected_fingerprint\": {}, \"disagreement\": {}, \"old_new_shift\": {}, \"evaluate_ms\": {}}}",
        json_escape(&row.generator),
        json_escape(&row.split),
        row.pairs,
        num(row.g_data),
        num(row.resync_coverage),
        num(row.fragmentation_rate),
        num(row.unit_loss),
        num(row.density),
        num(row.gap_mean),
        num(row.gap_p50),
        num(row.gap_p95),
        num(row.quartile_balance),
        num(row.selected_gap_mean),
        num(row.selected_gap_p50),
        num(row.selected_gap_p95),
        num(row.selected_bias),
        num(row.target_distance),
        num(row.selected_fingerprint),
        num(row.disagreement),
        num(row.old_new_shift),
        row.evaluate_ms
    )
}

fn candidates_json(report: &CandidateReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    repo_array(&mut out, "validation_repos", &report.validation_repos);
    repo_array(&mut out, "test_repos", &report.test_repos);
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    out.push_str("  \"generators\": [\n");
    for (index, params) in report.generators.iter().enumerate() {
        let comma = if index + 1 == report.generators.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    \"{}\"{comma}", json_escape(params));
    }
    out.push_str("  ],\n  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {}{comma}", candidates_row_json(row));
    }
    out.push_str("  ]\n}\n");
    out
}

fn candidates_markdown(report: &CandidateReport) -> String {
    let mut out = String::new();
    out.push_str("# Boundary candidate generators\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(
        out,
        "- validation repos: {}",
        repo_list(&report.validation_repos)
    );
    let _ = writeln!(out, "- test repos: {}", repo_list(&report.test_repos));
    let _ = writeln!(out, "- generators: {:?}", report.generators);
    out.push_str("\nCandidate generators are evaluated without learning or merge rules.\n");
    out.push_str("`G_data` is data-only reuse; `G_storage` is not measured here.\n\n");
    out.push_str(
        "| generator | split | pairs | G_data | resync | fragmentation | unit loss | sel gap p50 | target dist | fingerprint | disagreement | old/new shift | eval ms |\n",
    );
    out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.0} | {:.0} | {:.3} | {:.3} | {:.3} | {} |",
            row.generator,
            row.split,
            row.pairs,
            row.g_data,
            row.resync_coverage,
            row.fragmentation_rate,
            row.unit_loss,
            row.selected_gap_p50,
            row.target_distance,
            row.selected_fingerprint,
            row.disagreement,
            row.old_new_shift,
            row.evaluate_ms
        );
    }
    out
}

/// Writes `bootstrap.json` and `bootstrap.md` under `out_dir`.
pub fn write_bootstrap_report(report: &BootstrapReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "bootstrap.json", &bootstrap_json(report))?;
    write_file(out_dir, "bootstrap.md", &bootstrap_markdown(report))?;
    Ok(())
}

fn bootstrap_row_json(row: &BootstrapRow) -> String {
    format!(
        "{{\"split\": \"{}\", \"estimator\": \"{}\", \"clusters\": {}, \"pairs\": {}, \"delta_mean\": {}, \"delta_lcb\": {}, \"delta_ucb\": {}, \"candidate_g\": {}, \"baseline_g\": {}}}",
        json_escape(&row.split),
        json_escape(&row.estimator),
        row.clusters,
        row.pairs,
        num(row.delta_mean),
        num(row.delta_lcb),
        num(row.delta_ucb),
        num(row.candidate_g),
        num(row.baseline_g)
    )
}

fn bootstrap_json(report: &BootstrapReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(out, "  \"iterations\": {},", report.iterations);
    let _ = writeln!(out, "  \"seed\": {},", report.seed);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {}{comma}", bootstrap_row_json(row));
    }
    out.push_str("  ]\n}\n");
    out
}

fn bootstrap_markdown(report: &BootstrapReport) -> String {
    let mut out = String::new();
    out.push_str("# Paired bootstrap\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(
        out,
        "- resamples: {}, seed: {}",
        report.iterations, report.seed
    );
    out.push_str(
        "\n`?G` is computed per version pair before resampling, so the pairing is preserved.\n\n",
    );
    out.push_str(
        "| split | estimator | clusters | pairs | ?G | 2.5% LCB | 97.5% UCB | candidate G_data | fastcdc G_data |\n",
    );
    out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:+.4} | {:+.4} | {:+.4} | {:.4} | {:.4} |",
            row.split,
            row.estimator,
            row.clusters,
            row.pairs,
            row.delta_mean,
            row.delta_lcb,
            row.delta_ucb,
            row.candidate_g,
            row.baseline_g
        );
    }
    out
}

/// Writes `resync.json` and `resync.md` under `out_dir`.
pub fn write_resync_report(report: &ResyncReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "resync.json", &resync_json(report))?;
    write_file(out_dir, "resync.md", &resync_markdown(report))?;
    Ok(())
}

fn resync_row_json(row: &ResyncRow) -> String {
    format!(
        "{{\"generator\": \"{}\", \"split\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"displacement_mean\": {}, \"displacement_p50\": {}, \"displacement_p95\": {}, \"sustained_delay\": {}, \"sustained_delay_conditional\": {}, \"sustained_resync_ratio\": {}, \"signed_offset_mean\": {}, \"signed_offset_abs_mean\": {}, \"consecutive_change_mean\": {}, \"accumulation_ratio\": {}, \"mismatch_boundary_ratio\": {}, \"class_a_ratio\": {}, \"class_b_ratio\": {}, \"class_c_ratio\": {}, \"class_d_ratio\": {}, \"changed_byte_ratio\": {}, \"changed_chunk_count\": {}, \"boundary_overlap\": {}, \"reuse_loss_near_change\": {}, \"density_change\": {}}}",
        json_escape(&row.generator),
        json_escape(&row.split),
        row.pairs,
        num(row.g_data),
        num(row.resync_coverage),
        num(row.displacement_mean),
        num(row.displacement_p50),
        num(row.displacement_p95),
        num(row.sustained_delay),
        num(row.sustained_delay_conditional),
        num(row.sustained_resync_ratio),
        num(row.signed_offset_mean),
        num(row.signed_offset_abs_mean),
        num(row.consecutive_change_mean),
        num(row.accumulation_ratio),
        num(row.mismatch_boundary_ratio),
        num(row.class_a_ratio),
        num(row.class_b_ratio),
        num(row.class_c_ratio),
        num(row.class_d_ratio),
        num(row.changed_byte_ratio),
        num(row.changed_chunk_count),
        num(row.boundary_overlap),
        num(row.reuse_loss_near_change),
        num(row.density_change)
    )
}

fn resync_json(report: &ResyncReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    let repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    repo_array(&mut out, "validation_repos", &report.validation_repos);
    repo_array(&mut out, "test_repos", &report.test_repos);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {}{comma}", resync_row_json(row));
    }
    out.push_str("  ]\n}\n");
    out
}

fn resync_markdown(report: &ResyncReport) -> String {
    let mut out = String::new();
    out.push_str("# Resync diagnostics\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(
        out,
        "- validation repos: {}",
        repo_list(&report.validation_repos)
    );
    let _ = writeln!(out, "- test repos: {}", repo_list(&report.test_repos));
    out.push_str("\nThese are diagnostic quantities, not a new composite score.\n\n");
    out.push_str(
        "| generator | split | pairs | G_data | resync | A | B | C | D | changed bytes | changed chunks | overlap | reuse loss near change | density change |\n",
    );
    out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.4} | {:.4} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1} | {:.3} | {:.3} | {:.3} |",
            row.generator,
            row.split,
            row.pairs,
            row.g_data,
            row.resync_coverage,
            row.class_a_ratio,
            row.class_b_ratio,
            row.class_c_ratio,
            row.class_d_ratio,
            row.changed_byte_ratio,
            row.changed_chunk_count,
            row.boundary_overlap,
            row.reuse_loss_near_change,
            row.density_change
        );
    }
    out
}

/// Writes `control.json` and `control.md` under `out_dir`.
pub fn write_control_report(report: &ControlReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "control.json", &control_json(report))?;
    write_file(out_dir, "control.md", &control_markdown(report))?;
    Ok(())
}

fn control_json(report: &ControlReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"scenario\": \"{}\", \"split\": \"{}\", \"pairs\": {}, \"reuse\": {}}}{comma}",
            json_escape(&row.scenario),
            json_escape(&row.split),
            row.pairs,
            num(row.reuse)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn control_markdown(report: &ControlReport) -> String {
    let mut out = String::new();
    out.push_str("# Boundary vs content control\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    out.push_str("\nNo algorithm change. `boundary-only` compares multiscale and fixed\n");
    out.push_str("boundaries on identical content; `content-only` keeps fixed boundaries\n");
    out.push_str("and changes the bytes.\n\n");
    out.push_str("| split | scenario | pairs | reuse |\n|:---|:---|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.4} |",
            row.split, row.scenario, row.pairs, row.reuse
        );
    }
    out
}

/// Writes `recovery.json` and `recovery.md` under `out_dir`.
pub fn write_recovery_report(report: &RecoveryReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "recovery.json", &recovery_json(report))?;
    write_file(out_dir, "recovery.md", &recovery_markdown(report))?;
    Ok(())
}

fn recovery_json(report: &RecoveryReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"generator\": \"{}\", \"split\": \"{}\", \"pairs\": {}, \"chunk_reuse_recovery_probability\": {}, \"boundary_resync_distance\": {}, \"chunk_reuse_distance\": {}, \"chunk_reuse_distance_conditional\": {}, \"byte_reuse_exact_distance\": {}, \"byte_reuse_partial_distance\": {}, \"boundary_only_ratio\": {}, \"reuse_only_ratio\": {}}}{comma}",
            json_escape(&row.generator),
            json_escape(&row.split),
            row.pairs,
            num(row.chunk_reuse_recovery_probability),
            num(row.boundary_resync_distance),
            num(row.chunk_reuse_distance),
            num(row.chunk_reuse_distance_conditional),
            num(row.byte_reuse_exact_distance),
            num(row.byte_reuse_partial_distance),
            num(row.boundary_only_ratio),
            num(row.reuse_only_ratio)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn recovery_markdown(report: &RecoveryReport) -> String {
    let mut out = String::new();
    out.push_str("# Recovery metric comparison\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    out.push_str("\nDistances are measured from the first divergence on the same pairs.\n");
    out.push_str("Byte recovery uses exact chunk reuse or >=50% byte overlap, reaching\n");
    out.push_str("half of the pair's reusable bytes. These are diagnostics, not a score.\n\n");
    out.push_str(
        "| generator | split | pairs | recovery probability | boundary resync | chunk reuse | chunk reuse (recovered) | byte exact | byte partial | boundary only | reuse only |\n",
    );
    out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.3} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.3} | {:.3} |",
            row.generator,
            row.split,
            row.pairs,
            row.chunk_reuse_recovery_probability,
            row.boundary_resync_distance,
            row.chunk_reuse_distance,
            row.chunk_reuse_distance_conditional,
            row.byte_reuse_exact_distance,
            row.byte_reuse_partial_distance,
            row.boundary_only_ratio,
            row.reuse_only_ratio
        );
    }
    out
}

/// Writes `final.json` and `final.md` under `out_dir`.
pub fn write_final_report(report: &FinalReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "final.json", &final_json(report))?;
    write_file(out_dir, "final.md", &final_markdown(report))?;
    Ok(())
}

fn final_json(report: &FinalReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(
        out,
        "  \"metadata\": \"{}\",",
        json_escape(&report.metadata)
    );
    let repo_array = |out: &mut String, key: &str, repos: &[String]| {
        out.push_str(&format!("  \"{key}\": [\n"));
        for (index, repo) in repos.iter().enumerate() {
            let comma = if index + 1 == repos.len() { "" } else { "," };
            let _ = writeln!(out, "    \"{}\"{comma}", json_escape(repo));
        }
        out.push_str("  ],\n");
    };
    repo_array(&mut out, "validation_repos", &report.validation_repos);
    repo_array(&mut out, "test_repos", &report.test_repos);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"generator\": \"{}\", \"split\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"g_storage\": {}, \"recovery_probability\": {}, \"recovery_distance_conditional\": {}, \"chunk_ms\": {}, \"throughput_mib_s\": {}, \"peak_memory_kib\": {}, \"unique_chunks\": {}}}{comma}",
            json_escape(&row.generator),
            json_escape(&row.split),
            row.pairs,
            num(row.g_data),
            num(row.g_storage),
            num(row.recovery_probability),
            num(row.recovery_distance_conditional),
            row.chunk_ms,
            num(row.throughput_mib_s),
            row.peak_memory_kib,
            row.unique_chunks
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn final_markdown(report: &FinalReport) -> String {
    let mut out = String::new();
    out.push_str("# Practical CDC evaluation\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- metadata model: `{}`", report.metadata);
    out.push_str("\n`G_data` is data-only reuse; `G_storage` includes chunk data,\n");
    out.push_str("unique-chunk records and file references, relative to a fixed-size\n");
    out.push_str("baseline. Recovery probability and conditional recovery distance are\n");
    out.push_str("reported separately. Memory is the process-wide peak working set on\n");
    out.push_str("Windows (reference only; it cannot be attributed per algorithm).\n\n");
    out.push_str(
        "| generator | split | pairs | G_data | G_storage | recovery probability | conditional distance | throughput MiB/s | peak KiB | unique chunks |\n",
    );
    out.push_str("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.4} | {:+.4} | {:.3} | {:.0} | {:.1} | {} | {} |",
            row.generator,
            row.split,
            row.pairs,
            row.g_data,
            row.g_storage,
            row.recovery_probability,
            row.recovery_distance_conditional,
            row.throughput_mib_s,
            row.peak_memory_kib,
            row.unique_chunks
        );
    }
    out
}

/// Writes `profile.json` and `profile.md` under `out_dir`.
pub fn write_profile_report(report: &ProfileReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "profile.json", &profile_json(report))?;
    write_file(out_dir, "profile.md", &profile_markdown(report))?;
    Ok(())
}

fn profile_json(report: &ProfileReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(out, "  \"split\": \"{}\",", json_escape(&report.split));
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let windows: Vec<String> = row
            .window_ms
            .iter()
            .map(|(width, ms)| format!("{{\"width\": {}, \"ms\": {}}}", width, num(*ms)))
            .collect();
        let total = row.candidate_ms
            + row.selection_ms
            + row.chunking_ms
            + row.hash_ms
            + row.dedup_ms
            + row.metadata_ms;
        let _ = writeln!(
            out,
            "    {{\"generator\": \"{}\", \"pairs\": {}, \"bytes\": {}, \"total_ms\": {}, \"candidate_ms\": {}, \"optimized_candidate_ms\": {}, \"windows\": [{}], \"selection_ms\": {}, \"chunking_ms\": {}, \"hash_ms\": {}, \"dedup_ms\": {}, \"metadata_ms\": {}}}{comma}",
            json_escape(&row.generator),
            row.pairs,
            row.bytes,
            num(total),
            num(row.candidate_ms),
            num(row.optimized_candidate_ms),
            windows.join(", "),
            num(row.selection_ms),
            num(row.chunking_ms),
            num(row.hash_ms),
            num(row.dedup_ms),
            num(row.metadata_ms)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn profile_markdown(report: &ProfileReport) -> String {
    let mut out = String::new();
    out.push_str("# Processing-time profile\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- split: {}", report.split);
    out.push_str("\nStages are measured separately; no algorithm behaviour is changed.\n\n");
    out.push_str(
        "| generator | pairs | bytes | total ms | candidates ms | single-pass ms | selection ms | chunking ms | hash ms | dedup ms | metadata ms |\n",
    );
    out.push_str("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let total = row.candidate_ms
            + row.selection_ms
            + row.chunking_ms
            + row.hash_ms
            + row.dedup_ms
            + row.metadata_ms;
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
            row.generator,
            row.pairs,
            row.bytes,
            total,
            row.candidate_ms,
            row.optimized_candidate_ms,
            row.selection_ms,
            row.chunking_ms,
            row.hash_ms,
            row.dedup_ms,
            row.metadata_ms
        );
    }
    out.push_str("\nPer-window fingerprint cost (multiscale only):\n\n");
    out.push_str("| window | ms |\n|---:|---:|\n");
    if let Some(row) = report.rows.first() {
        for (width, ms) in &row.window_ms {
            let _ = writeln!(out, "| {} | {:.1} |", width, ms);
        }
    }
    out
}

/// Writes `microprofile.json` and `microprofile.md` under `out_dir`.
pub fn write_micro_report(report: &MicroReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "microprofile.json", &micro_json(report))?;
    write_file(out_dir, "microprofile.md", &micro_markdown(report))?;
    Ok(())
}

fn micro_json(report: &MicroReport) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(out, "  \"bytes\": {},", report.bytes);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"stage\": \"{}\", \"iterations\": {}, \"median_ms\": {}, \"p95_ms\": {}}}{comma}",
            json_escape(&row.stage),
            row.iterations,
            num(row.stat.median_ms),
            num(row.stat.p95_ms)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn micro_markdown(report: &MicroReport) -> String {
    let mut out = String::new();
    out.push_str("# Candidate-generation microprofile\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- bytes: {}", report.bytes);
    out.push_str("\nRepeated timings with median and p95. All paths produce the\n");
    out.push_str("same candidate set (asserted each iteration). These are diagnostics.\n\n");
    out.push_str("| stage | iterations | median ms | p95 ms |\n|:---|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.1} |",
            row.stage, row.iterations, row.stat.median_ms, row.stat.p95_ms
        );
    }
    out
}

/// Writes `bench.json` and `bench.md` under `out_dir`.
pub fn write_bench_report(report: &BenchReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "bench.json", &bench_json(report))?;
    write_file(out_dir, "bench.md", &bench_markdown(report))?;
    Ok(())
}

fn bench_json(report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{{\n  \"config\": \"{}\",",
        json_escape(&report.config)
    );
    let _ = writeln!(out, "  \"os\": \"{}\",", json_escape(&report.os));
    let _ = writeln!(out, "  \"arch\": \"{}\",", json_escape(&report.arch));
    let _ = writeln!(out, "  \"cpu\": \"{}\",", json_escape(&report.cpu));
    let _ = writeln!(out, "  \"rustc\": \"{}\",", json_escape(&report.rustc));
    let _ = writeln!(out, "  \"profile\": \"{}\",", json_escape(&report.profile));
    let _ = writeln!(
        out,
        "  \"input_hash\": \"{}\",",
        json_escape(&report.input_hash)
    );
    let _ = writeln!(out, "  \"warmup\": {},", report.warmup);
    let _ = writeln!(out, "  \"rounds\": {},", report.rounds);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"variant\": \"{}\", \"median_ms\": {}, \"p95_ms\": {}, \"mad_ms\": {}}}{comma}",
            json_escape(&row.variant),
            num(row.median_ms),
            num(row.p95_ms),
            num(row.mad_ms)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn bench_markdown(report: &BenchReport) -> String {
    let mut out = String::new();
    out.push_str("# Interleaved candidate-generation benchmark\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- scope: {}", report.mode);
    let _ = writeln!(out, "- OS / arch: {} / {}", report.os, report.arch);
    let _ = writeln!(out, "- CPU: {}", report.cpu);
    let _ = writeln!(out, "- rustc: {}", report.rustc);
    let _ = writeln!(out, "- profile: {}", report.profile);
    let _ = writeln!(out, "- input hash: {}", report.input_hash);
    let _ = writeln!(
        out,
        "- warmup rounds: {}, measured rounds: {}",
        report.warmup, report.rounds
    );
    out.push_str("\nVariants run in alternating order each round; candidate sets are\n");
    out.push_str("asserted identical. MAD is median absolute deviation.\n\n");
    out.push_str("| variant | median ms | p95 ms | MAD ms |\n|:---|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {:.1} | {:.1} | {:.1} |",
            row.variant, row.median_ms, row.p95_ms, row.mad_ms
        );
    }
    out
}

/// Writes `streambench.json` and `streambench.md` under `out_dir`.
pub fn write_stream_report(report: &StreamReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "streambench.json", &stream_json(report))?;
    write_file(out_dir, "streambench.md", &stream_markdown(report))?;
    Ok(())
}

fn stream_json(report: &StreamReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{{\n  \"config\": \"{}\",",
        json_escape(&report.config)
    );
    let _ = writeln!(out, "  \"os\": \"{}\",", json_escape(&report.os));
    let _ = writeln!(out, "  \"arch\": \"{}\",", json_escape(&report.arch));
    let _ = writeln!(out, "  \"cpu\": \"{}\",", json_escape(&report.cpu));
    let _ = writeln!(out, "  \"rustc\": \"{}\",", json_escape(&report.rustc));
    let _ = writeln!(out, "  \"profile\": \"{}\",", json_escape(&report.profile));
    let _ = writeln!(
        out,
        "  \"input_hash\": \"{}\",",
        json_escape(&report.input_hash)
    );
    let _ = writeln!(out, "  \"warmup\": {},", report.warmup);
    let _ = writeln!(out, "  \"rounds\": {},", report.rounds);
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"streams\": {}, \"mode\": \"{}\", \"median_ms\": {}, \"p95_ms\": {}, \"mad_ms\": {}, \"throughput_mib_s\": {}, \"speedup\": {}}}{comma}",
            row.streams,
            json_escape(&row.mode),
            num(row.median_ms),
            num(row.p95_ms),
            num(row.mad_ms),
            num(row.throughput_mib_s),
            num(row.speedup)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn stream_markdown(report: &StreamReport) -> String {
    let mut out = String::new();
    out.push_str("# Independent-stream rolling benchmark\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- OS / arch: {} / {}", report.os, report.arch);
    let _ = writeln!(out, "- CPU: {}", report.cpu);
    let _ = writeln!(
        out,
        "- rustc / profile: {} / {}",
        report.rustc, report.profile
    );
    let _ = writeln!(out, "- input hash: {}", report.input_hash);
    let _ = writeln!(
        out,
        "- warmup / measured rounds: {} / {}",
        report.warmup, report.rounds
    );
    out.push_str("\nIndependent whole-file partitions; checksums are asserted equal.\n");
    out.push_str("This is the rolling update only, without candidate generation or SIMD.\n\n");
    out.push_str("| streams | mode | median ms | p95 ms | MAD ms | throughput MiB/s | speedup |\n");
    out.push_str("|---:|:---|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2}x |",
            row.streams,
            row.mode,
            row.median_ms,
            row.p95_ms,
            row.mad_ms,
            row.throughput_mib_s,
            row.speedup
        );
    }
    out
}

/// Writes `e2e.json` and `e2e.md` under `out_dir`.
pub fn write_e2e_report(report: &E2EReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "e2e.json", &e2e_json(report))?;
    write_file(out_dir, "e2e.md", &e2e_markdown(report))?;
    Ok(())
}

fn e2e_json(report: &E2EReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{{\n  \"config\": \"{}\",",
        json_escape(&report.config)
    );
    let _ = writeln!(out, "  \"pairs\": {},", report.pairs);
    let _ = writeln!(out, "  \"bytes\": {},", report.bytes);
    let _ = writeln!(
        out,
        "  \"input_hash\": \"{}\",",
        json_escape(&report.input_hash)
    );
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"stage\": \"{}\", \"ms\": {}, \"share\": {}}}{comma}",
            json_escape(&row.stage),
            num(row.ms),
            num(row.share)
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn e2e_markdown(report: &E2EReport) -> String {
    let mut out = String::new();
    out.push_str("# End-to-end timing\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(out, "- pairs: {}, bytes: {}", report.pairs, report.bytes);
    let _ = writeln!(out, "- input hash: {}", report.input_hash);
    out.push_str("\nSingle run on real version pairs; shares are of measured total.\n\n");
    out.push_str("| stage | ms | share |\n|:---|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {:.1} | {:.1}% |",
            row.stage,
            row.ms,
            row.share * 100.0
        );
    }
    out
}

/// Writes `pattern-eval.json` and `pattern-eval.md` under `out_dir`.
pub fn write_pattern_report(report: &PatternReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    write_file(out_dir, "pattern-eval.json", &pattern_json(report))?;
    write_file(out_dir, "pattern-eval.md", &pattern_markdown(report))?;
    Ok(())
}

fn pattern_json(report: &PatternReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{{\n  \"config\": \"{}\",",
        json_escape(&report.config)
    );
    let _ = writeln!(out, "  \"max_repo_share\": {},", num(report.max_repo_share));
    let _ = writeln!(
        out,
        "  \"changed_bytes_total\": {},",
        report.changed_bytes_total
    );
    let _ = writeln!(
        out,
        "  \"changed_pair_count\": {},",
        report.changed_pair_count
    );
    let _ = writeln!(
        out,
        "  \"unchanged_pair_count\": {},",
        report.unchanged_pair_count
    );
    let _ = writeln!(
        out,
        "  \"compressed_pair_count\": {},",
        report.compressed_pair_count
    );
    let _ = writeln!(
        out,
        "  \"uncompressed_pair_count\": {},",
        report.uncompressed_pair_count
    );
    let _ = writeln!(
        out,
        "  \"pattern_distribution\": {:?},",
        report.pattern_distribution
    );
    let _ = writeln!(
        out,
        "  \"category_distribution\": {:?},",
        report.category_distribution
    );
    out.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"generator\": \"{}\", \"split\": \"{}\", \"pattern\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}, \"fragmentation_rate\": {}, \"no_resync_byte_share\": {}}}{comma}",
            json_escape(&row.generator), json_escape(&row.split), json_escape(&row.pattern),
            row.pairs, num(row.g_data), num(row.resync_coverage), num(row.fragmentation_rate),
            num(row.no_resync_byte_share)
        );
    }
    out.push_str("  ],\n  \"categories\": [\n");
    for (index, row) in report.categories.iter().enumerate() {
        let comma = if index + 1 == report.categories.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"generator\": \"{}\", \"split\": \"{}\", \"category\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}}}{comma}",
            json_escape(&row.generator), json_escape(&row.split), json_escape(&row.category),
            row.pairs, num(row.g_data), num(row.resync_coverage)
        );
    }
    out.push_str("  ],\n  \"compressions\": [\n");
    for (index, row) in report.compressions.iter().enumerate() {
        let comma = if index + 1 == report.compressions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {{\"generator\": \"{}\", \"split\": \"{}\", \"class\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}}}{comma}", json_escape(&row.generator), json_escape(&row.split), json_escape(&row.class), row.pairs, num(row.g_data), num(row.resync_coverage));
    }
    out.push_str("  ],\n  \"compression_formats\": [\n");
    for (index, row) in report.compression_formats.iter().enumerate() {
        let comma = if index + 1 == report.compression_formats.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(out, "    {{\"generator\": \"{}\", \"split\": \"{}\", \"format\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"resync_coverage\": {}}}{comma}", json_escape(&row.generator), json_escape(&row.split), json_escape(&row.format), row.pairs, num(row.g_data), num(row.resync_coverage));
    }
    out.push_str("  ]\n}\n");
    out
}

fn pattern_markdown(report: &PatternReport) -> String {
    let mut out = String::new();
    out.push_str("# Change-pattern and category stratified evaluation\n\n");
    let _ = writeln!(out, "- config: `{}`", report.config);
    let _ = writeln!(
        out,
        "- max repository share: {:.1}%",
        report.max_repo_share * 100.0
    );
    let _ = writeln!(
        out,
        "- pattern distribution: {:?}",
        report.pattern_distribution
    );
    let _ = writeln!(
        out,
        "- category distribution: {:?}",
        report.category_distribution
    );
    out.push_str("\n| generator | split | pattern | pairs | G_data | resync | no-resync bytes |\n");
    out.push_str("|:---|:---|:---|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {:.4} |",
            row.generator,
            row.split,
            row.pattern,
            row.pairs,
            row.g_data,
            row.resync_coverage,
            row.no_resync_byte_share
        );
    }
    out.push_str("\n| generator | split | category | pairs | G_data | resync |\n");
    out.push_str("|:---|:---|:---|---:|---:|---:|\n");
    for row in &report.categories {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} |",
            row.generator, row.split, row.category, row.pairs, row.g_data, row.resync_coverage
        );
    }
    out.push_str("\n| generator | split | compression | pairs | G_data | resync |\n");
    out.push_str("|:---|:---|:---|---:|---:|---:|\n");
    for row in &report.compressions {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} |",
            row.generator, row.split, row.class, row.pairs, row.g_data, row.resync_coverage
        );
    }
    out.push_str("\n| generator | split | format | pairs | G_data | resync |\n");
    out.push_str("|:---|:---|:---|---:|---:|---:|\n");
    for row in &report.compression_formats {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.4} | {:.4} |",
            row.generator, row.split, row.format, row.pairs, row.g_data, row.resync_coverage
        );
    }
    out
}

/// Writes `classifier-check.json` and `classifier-check.md` under `out_dir`.
pub fn write_classifier_check_report(
    report: &ClassifierCheckReport,
    out_dir: &Path,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    let mut json = String::from("{\n");
    let _ = writeln!(json, "  \"seed\": {},", report.seed);
    json.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"expected\": \"{}\", \"cases\": {}, \"correct\": {}, \"precision\": {}, \"recall\": {}, \"predicted\": {:?}}}{comma}",
            json_escape(&row.expected), row.cases, row.correct, num(row.precision), num(row.recall), row.predicted
        );
    }
    json.push_str("  ]\n}\n");
    write_file(out_dir, "classifier-check.json", &json)?;
    let mut md = String::from("# Change-pattern classifier validation\n\n");
    let _ = writeln!(md, "- seed: {}", report.seed);
    md.push_str("\nSynthetic changes with known ground truth.\n\n");
    md.push_str(
        "| expected | cases | correct | precision | recall |\n|:---|---:|---:|---:|---:|\n",
    );
    for row in &report.rows {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.2} | {:.2} |",
            row.expected, row.cases, row.correct, row.precision, row.recall
        );
    }
    write_file(out_dir, "classifier-check.md", &md)
}

/// Writes `params.json` and `params.md` under `out_dir`.
pub fn write_params_report(report: &ParamsReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    let mut json = String::from("{\n");
    let _ = writeln!(json, "  \"schema_version\": {},", report.schema_version);
    let _ = writeln!(
        json,
        "  \"algorithm_version\": {},",
        report.algorithm_version
    );
    let _ = writeln!(json, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(json, "  \"learned_weights\": {},", report.learned_weights);
    let _ = writeln!(json, "  \"attention_module\": {},", report.attention_module);
    json.push_str("  \"params\": [\n");
    for (index, row) in report.params.iter().enumerate() {
        let comma = if index + 1 == report.params.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"name\": \"{}\", \"value\": \"{}\", \"layer\": \"{}\", \"role\": \"{}\", \"range\": \"{}\", \"depends_on\": \"{}\"}}{comma}",
            json_escape(&row.name), json_escape(&row.value), json_escape(&row.layer),
            json_escape(&row.role), json_escape(&row.range), json_escape(&row.depends_on)
        );
    }
    json.push_str("  ]\n}\n");
    write_file(out_dir, "params.json", &json)?;
    let mut md = String::from("# Frozen parameter specification\n\n");
    let _ = writeln!(md, "- schema_version: {}", report.schema_version);
    let _ = writeln!(md, "- algorithm_version: {}", report.algorithm_version);
    let _ = writeln!(md, "- config: `{}`", report.config);
    let _ = writeln!(md, "- learned weights: {}", report.learned_weights);
    let _ = writeln!(md, "- attention module: {}", report.attention_module);
    md.push_str("\nThese are configuration knobs, not model weights.\n\n");
    md.push_str("| name | value | layer | role | range | depends on |\n");
    md.push_str("|:---|:---|:---|:---|:---|:---|\n");
    for row in &report.params {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} |",
            row.name, row.value, row.layer, row.role, row.range, row.depends_on
        );
    }
    write_file(out_dir, "params.md", &md)
}

/// Writes `feature-probe.json` and `feature-probe.md` under `out_dir`.
pub fn write_feature_probe_report(
    report: &FeatureProbeReport,
    out_dir: &Path,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    let mut json = String::from("{\n");
    let _ = writeln!(json, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(json, "  \"pairs\": {},", report.pairs);
    let _ = writeln!(json, "  \"observation\": {},", report.window);
    json.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"feature\": \"{}\", \"min\": {}, \"p50\": {}, \"p95\": {}, \"max\": {}, \"saturation_high\": {}, \"saturation_low\": {}, \"unique_values\": {}, \"iqr\": {}, \"histogram\": {:?}, \"mean_adjacent_diff\": {}, \"quantization_collision\": {}}}{comma}",
            json_escape(&row.feature), row.min, row.p50, row.p95, row.max, num(row.saturation_high),
            num(row.saturation_low), row.unique_values, num(row.iqr), row.histogram,
            num(row.mean_adjacent_diff), num(row.quantization_collision)
        );
    }
    json.push_str("  ],\n  \"correlations\": [\n");
    for (index, (left, right, value)) in report.correlations.iter().enumerate() {
        let comma = if index + 1 == report.correlations.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"left\": \"{}\", \"right\": \"{}\", \"pearson\": {}}}{comma}",
            json_escape(left),
            json_escape(right),
            num(*value)
        );
    }
    json.push_str("  ]\n}\n");
    write_file(out_dir, "feature-probe.json", &json)?;
    let mut md = String::from("# B1 feature probe\n\n");
    let _ = writeln!(md, "- config: `{}`", report.config);
    let _ = writeln!(
        md,
        "- pairs: {}, observation window: {}",
        report.pairs, report.window
    );
    md.push_str("\nMeasured at candidate positions from the frozen candidate generator.\n\n");
    md.push_str(
        "| feature | min | p50 | p95 | max | unique | IQR | sat255 | sat0 | adj diff | collision |\n|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for row in &report.rows {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {:.1} | {:.3} | {:.3} | {:.1} | {:.3} |",
            row.feature,
            row.min,
            row.p50,
            row.p95,
            row.max,
            row.unique_values,
            row.iqr,
            row.saturation_high,
            row.saturation_low,
            row.mean_adjacent_diff,
            row.quantization_collision
        );
    }
    md.push_str("\n| left | right | pearson |\n|:---|:---|---:|\n");
    for (left, right, value) in &report.correlations {
        let _ = writeln!(md, "| {} | {} | {:.3} |", left, right, value);
    }
    write_file(out_dir, "feature-probe.md", &md)
}

/// Writes `cross-scale.json` and `cross-scale.md` under `out_dir`.
pub fn write_cross_scale_report(report: &CrossScaleReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    let mut json = String::from("{\n");
    let _ = writeln!(json, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(json, "  \"pairs\": {},", report.pairs);
    let _ = writeln!(json, "  \"windows\": {:?},", report.windows);
    json.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(json, "    {{\"feature\": \"{}\", \"window\": {}, \"unique_values\": {}, \"saturation_high\": {}, \"adjacent_diff\": {}}}{comma}", json_escape(&row.feature), row.window, row.unique_values, num(row.saturation_high), num(row.adjacent_diff));
    }
    json.push_str("  ],\n  \"cross_scale\": [\n");
    for (index, (feature, left, right, value)) in report.cross_scale.iter().enumerate() {
        let comma = if index + 1 == report.cross_scale.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"feature\": \"{}\", \"left\": {}, \"right\": {}, \"pearson\": {}}}{comma}",
            json_escape(feature),
            left,
            right,
            num(*value)
        );
    }
    json.push_str("  ],\n  \"info_gain\": [\n");
    for (index, (window, left, right, value)) in report.info_gain.iter().enumerate() {
        let comma = if index + 1 == report.info_gain.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"window\": {}, \"left\": \"{}\", \"right\": \"{}\", \"bits\": {}}}{comma}",
            window,
            json_escape(left),
            json_escape(right),
            num(*value)
        );
    }
    json.push_str("  ]\n}\n");
    write_file(out_dir, "cross-scale.json", &json)?;
    let mut md = String::from("# B1-B cross-scale feature observation\n\n");
    let _ = writeln!(md, "- config: `{}`", report.config);
    let _ = writeln!(md, "- pairs: {}", report.pairs);
    md.push_str(
        "\nSame candidate positions observed at several windows; candidate set unchanged.\n\n",
    );
    md.push_str(
        "| feature | window | unique | sat255 | adjacent diff |\n|:---|---:|---:|---:|---:|\n",
    );
    for row in &report.rows {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.3} | {:.1} |",
            row.feature, row.window, row.unique_values, row.saturation_high, row.adjacent_diff
        );
    }
    md.push_str("\n| feature | window A | window B | pearson |\n|:---|---:|---:|---:|\n");
    for (feature, left, right, value) in &report.cross_scale {
        let _ = writeln!(md, "| {} | {} | {} | {:.3} |", feature, left, right, value);
    }
    md.push_str("\n| window | left | right | I(bits) |\n|---:|:---|:---|---:|\n");
    for (window, left, right, value) in &report.info_gain {
        let _ = writeln!(md, "| {} | {} | {} | {:.3} |", window, left, right, value);
    }
    write_file(out_dir, "cross-scale.md", &md)
}

/// Writes `feature-ablation.json` and `feature-ablation.md` under `out_dir`.
pub fn write_ablation_report(report: &AblationReport, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|error| format!("{}: {error}", out_dir.display()))?;
    let mut json = String::from("{\n");
    let _ = writeln!(json, "  \"config\": \"{}\",", json_escape(&report.config));
    let _ = writeln!(json, "  \"pairs\": {},", report.pairs);
    json.push_str("  \"rows\": [\n");
    for (index, row) in report.rows.iter().enumerate() {
        let comma = if index + 1 == report.rows.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(json, "    {{\"id\": \"{}\", \"config\": \"{}\", \"pairs\": {}, \"g_data\": {}, \"g_storage\": {}, \"chunk_match_rate\": {}, \"chunk_min\": {}, \"chunk_p50\": {}, \"chunk_p95\": {}, \"chunk_max\": {}, \"at_max_rate\": {}, \"resync_coverage\": {}, \"ns_per_candidate\": {}, \"throughput_mib_s\": {}, \"delta_vs_a0\": {}, \"delta_lcb\": {}, \"delta_ucb\": {}, \"guard_rejection_rate\": {}, \"g0_rejected_rate\": {}, \"tie_chunk_rate\": {}, \"tie_changed_rate\": {}, \"boundary_change_rate\": {}, \"delta_vs_g0\": {}, \"g0_lcb\": {}, \"g0_ucb\": {}}}{comma}", json_escape(&row.id), json_escape(&row.config), row.pairs, num(row.g_data), num(row.g_storage), num(row.chunk_match_rate), row.chunk_min, row.chunk_p50, row.chunk_p95, row.chunk_max, num(row.at_max_rate), num(row.resync_coverage), num(row.ns_per_candidate), num(row.throughput_mib_s), num(row.delta_vs_a0), num(row.delta_lcb), num(row.delta_ucb), num(row.guard_rejection_rate), num(row.g0_rejected_rate), num(row.tie_chunk_rate), num(row.tie_changed_rate), num(row.boundary_change_rate), num(row.delta_vs_g0), num(row.g0_lcb), num(row.g0_ucb));
    }
    json.push_str("  ],\n  \"by_change\": [\n");
    for (index, (id, pattern, count, value)) in report.by_change.iter().enumerate() {
        let comma = if index + 1 == report.by_change.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"id\": \"{}\", \"pattern\": \"{}\", \"pairs\": {}, \"mean_delta\": {}}}{comma}",
            json_escape(id),
            json_escape(pattern),
            count,
            num(*value)
        );
    }
    json.push_str("  ],\n  \"config_ids\": [");
    for (index, id) in report.config_ids.iter().enumerate() {
        let comma = if index + 1 == report.config_ids.len() {
            ""
        } else {
            ","
        };
        let _ = write!(json, "\"{}\"{comma}", json_escape(id));
    }
    json.push_str("],\n  \"by_pair\": [\n");
    for (index, row) in report.by_pair.iter().enumerate() {
        let comma = if index + 1 == report.by_pair.len() {
            ""
        } else {
            ","
        };
        let rates = row
            .rates
            .iter()
            .map(|value| num(*value))
            .collect::<Vec<_>>()
            .join(",");
        let _ = writeln!(json, "    {{\"repo\": \"{}\", \"change\": \"{}\", \"mean_entropy\": {}, \"mean_repetition\": {}, \"rates\": [{}]}}{comma}", json_escape(&row.repo), json_escape(&row.change), num(row.mean_entropy), num(row.mean_repetition), rates);
    }
    json.push_str("  ],\n  \"by_repo\": [\n");
    for (index, (id, repo, count, value)) in report.by_repo.iter().enumerate() {
        let comma = if index + 1 == report.by_repo.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            json,
            "    {{\"id\": \"{}\", \"repo\": \"{}\", \"pairs\": {}, \"mean_delta\": {}}}{comma}",
            json_escape(id),
            json_escape(repo),
            count,
            num(*value)
        );
    }
    json.push_str("  ]\n}\n");
    write_file(out_dir, "feature-ablation.json", &json)?;
    let mut md = String::from("# Feature ablation\n\n");
    let _ = writeln!(md, "- config: `{}`", report.config);
    let _ = writeln!(md, "- pairs: {}", report.pairs);
    md.push_str(
        "\nCandidate set, chunk bounds and selection rule are fixed; only features change.\n\n",
    );
    md.push_str("\nAggregation: the `G_data` column is byte-weighted (pooled total reused bytes / pooled total new bytes over all pairs). The `dG` columns and CIs are pair-based: for each pair, per-pair G_data = reused/new bytes under that config; the paired difference is the unweighted mean over pairs of those per-pair differences, and the CI is a 2000-resample repo-cluster bootstrap (95% percentile, seed 0x42493131) over that paired difference. Therefore a `dG` value generally does NOT equal the difference of the two `G_data` column entries; large pairs dominate the pooled column but not the paired mean.\n\n");
    md.push_str("| id | config | pairs | G_data | G_storage | match | dG vs A0 | repo CI | chunk min/p50/p95/max | at max | resync | ns/cand | MiB/s |\n|:---|:---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.4} | {:+.4} | {:.4} | {:+.4} | [{:+.4},{:+.4}] | {}/{}/{}/{} | {:.3} | {:.4} | {:.0} | {:.1} |",
            row.id,
            row.config,
            row.pairs,
            row.g_data,
            row.g_storage,
            row.chunk_match_rate,
            row.delta_vs_a0,
            row.delta_lcb,
            row.delta_ucb,
            row.chunk_min,
            row.chunk_p50,
            row.chunk_p95,
            row.chunk_max,
            row.at_max_rate,
            row.resync_coverage,
            row.ns_per_candidate,
            row.throughput_mib_s
        );
    }
    md.push_str("\nHybrid metrics and paired comparison against G0 (S1_rep_raw):\n\n| id | guard reject | G0 rejected | tie chunks | tie changed | boundary changed | dG vs G0 | repo CI |\n|:---|---:|---:|---:|---:|---:|---:|:---:|\n");
    for row in &report.rows {
        if !row.config.starts_with("mode=") {
            continue;
        }
        let _ = writeln!(
            md,
            "| {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:+.4} | [{:+.4},{:+.4}] |",
            row.id,
            row.guard_rejection_rate,
            row.g0_rejected_rate,
            row.tie_chunk_rate,
            row.tie_changed_rate,
            row.boundary_change_rate,
            row.delta_vs_g0,
            row.g0_lcb,
            row.g0_ucb
        );
    }
    md.push_str("\n| config | change pattern | pairs | mean ΔG vs A0 |\n|:---|:---|---:|---:|\n");
    for (id, pattern, count, value) in &report.by_change {
        let _ = writeln!(md, "| {} | {} | {} | {:+.4} |", id, pattern, count, value);
    }
    md.push_str("\n| config | repo | pairs | mean ΔG vs A0 |\n|:---|:---|---:|---:|\n");
    for (id, repo, count, value) in &report.by_repo {
        let _ = writeln!(md, "| {} | {} | {} | {:+.4} |", id, repo, count, value);
    }
    write_file(out_dir, "feature-ablation.md", &md)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::Scale;
    use crate::harness::Experiment;
    use crate::store::MetadataModel;

    #[test]
    fn reports_are_written() {
        let config = crate::harness::ExperimentConfig {
            seed: 3,
            scale: Scale::Tiny,
            chunkers: vec![crate::chunker::ChunkerSpec::Fixed { size: 4096 }],
            corpus: crate::dataset::synthetic_corpus(3, Scale::Tiny),
            metadata: MetadataModel::default(),
            include_variants: false,
            collect_boundaries: true,
            repeats: 1,
        };
        let experiment = Experiment::run(config);
        let dir = std::env::temp_dir().join(format!("cdc-lab-report-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write_reports(&experiment, &dir, true).unwrap();
        for name in [
            "run.json",
            "summary.json",
            "summary.md",
            "dedup.csv",
            "boundaries.csv",
        ] {
            assert!(dir.join(name).exists(), "{name} missing");
        }
        let summary = fs::read_to_string(dir.join("summary.json")).unwrap();
        assert!(summary.contains("\"algorithms\""));
        let _ = fs::remove_dir_all(&dir);
    }
}
