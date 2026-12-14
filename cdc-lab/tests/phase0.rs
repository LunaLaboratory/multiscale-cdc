use std::collections::HashMap;
use std::fs;

use cdc_lab::dataset::{load_corpus_dir, synthetic_corpus, Category, Scale};
use cdc_lab::harness::{Experiment, ExperimentConfig};
use cdc_lab::store::MetadataModel;
use cdc_lab::ChunkerSpec;

fn tiny_config(seed: u64) -> ExperimentConfig {
    ExperimentConfig {
        seed,
        scale: Scale::Tiny,
        chunkers: ChunkerSpec::all(Scale::Tiny.chunk_config()),
        corpus: synthetic_corpus(seed, Scale::Tiny),
        metadata: MetadataModel::default(),
        include_variants: true,
        collect_boundaries: true,
        repeats: 1,
    }
}

#[test]
fn four_baselines_cover_inputs_and_respect_bounds() {
    let experiment = Experiment::run(tiny_config(21));
    assert_eq!(experiment.reports.len(), 4);

    for report in &experiment.reports {
        let summary = &report.overall;
        let expected_storage = summary.unique_bytes
            + summary.unique_chunks * experiment.metadata.unique_record_bytes
            + summary.input_chunks * experiment.metadata.reference_record_bytes;
        assert_eq!(summary.total_storage_bytes, expected_storage);

        let mut by_input: HashMap<(String, String), Vec<(u64, u64)>> = HashMap::new();
        for boundary in &report.boundaries {
            by_input
                .entry((boundary.file_id.clone(), boundary.variant.clone()))
                .or_default()
                .push((boundary.offset, boundary.len));
        }

        for ((file_id, variant), chunks) in by_input {
            let file = report
                .files
                .iter()
                .find(|file| file.file_id == file_id && file.variant == variant)
                .expect("file result exists for boundaries");
            let total: u64 = chunks.iter().map(|(_, len)| len).sum();
            assert_eq!(total, file.summary.input_bytes);

            let mut expected_offset = 0u64;
            let last_index = chunks.len() - 1;
            for (index, (offset, len)) in chunks.iter().enumerate() {
                assert_eq!(*offset, expected_offset, "gap or overlap");
                expected_offset += len;

                assert!(*len <= report.max as u64, "chunk exceeds max");
                if index != last_index {
                    if report.name == "fixed" {
                        assert_eq!(*len, report.max as u64);
                    } else {
                        assert!(*len >= report.min as u64, "non-final chunk below min");
                    }
                }
            }
        }
    }
}

#[test]
fn tiny_reports_are_reproducible() {
    let first = Experiment::run(tiny_config(22));
    let second = Experiment::run(tiny_config(22));
    assert_eq!(first.manifest, second.manifest);
    for (left, right) in first.reports.iter().zip(&second.reports) {
        assert_eq!(left.boundaries, right.boundaries);
        assert_eq!(left.overall, right.overall);
        assert_eq!(left.categories, right.categories);
        assert_eq!(left.workloads, right.workloads);
    }
}

#[test]
fn unchanged_variants_are_fully_reused() {
    let experiment = Experiment::run(tiny_config(23));
    for report in &experiment.reports {
        for file in &report.files {
            if file.variant == "unchanged" {
                let stability = file.stability.as_ref().expect("variant stability");
                assert_eq!(stability.unchanged_bytes, file.summary.input_bytes);
                assert_eq!(stability.reused_unchanged_bytes, stability.unchanged_bytes);
                assert_eq!(stability.resync_distance, Some(0));
            }
        }
    }
}

#[test]
fn external_corpus_is_sorted_and_categorised() {
    let dir = std::env::temp_dir().join(format!("cdc-lab-corpus-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("b.txt"), b"second").unwrap();
    fs::write(dir.join("a.txt"), b"first").unwrap();
    fs::write(dir.join(".hidden"), b"skip").unwrap();

    let files = load_corpus_dir(&dir, 1024).unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0].id, "a.txt");
    assert_eq!(files[1].id, "b.txt");
    assert_eq!(files[0].category, Category::Text);
    assert_eq!(files[0].data, b"first");
    let _ = fs::remove_dir_all(&dir);
}
