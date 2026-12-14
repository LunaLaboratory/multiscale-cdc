# B1-E freeze: repetition continuity as the production selection rule

- Status: **frozen** (2026-12-14, after the workspace migrated to `G:\monospace\central`)
- Owner: tsumugi
- Supersedes: the earlier "current baseline = fingerprint selection" statement
- Canonical parameter output: `cdc-lab params` (`schema_version=1`, `algorithm_version=2`)

This document fixes the B1 result so later work (B1-A, CMI, Attention) starts from a
reproducible state. It records what was adopted, the evidence, the exceptions, and
how to roll back.

## 1. Adopted rule (F2)

`Selection::Repetition` is the production selection policy:

| setting | value |
|:---|:---|
| selection | repetition continuity |
| observation window | 256 bytes |
| scorer | raw (magnitude of the quantized difference) |
| feature quantization | bounded `u8` in `0..=255` |
| candidate generator | multiscale, windows `[8, 32, 128, 512]`, modulus factor x2 |
| chunk bounds | `min=4096`, `avg=8192`, `max=65536` |
| learned weights | none |
| attention module | none |

For each chunk, the candidate pool is every generated candidate in
`[start+min, start+max]`. Each candidate `c` is scored by

```
| repetition(c-256, c) - repetition(c, c+256) |
```

where `repetition(a, b)` is the longest byte run inside `[a, b)`, normalized to a
bounded integer. The candidate with the smallest score wins; ties choose the
smaller offset. Everything is deterministic integer arithmetic with no training.

Production call sites use `production_selection()`: params, bootstrap, resync,
control, recovery, final, profile, microprofile, streambench and pattern-eval.

## 2. A0 vs F2: specification and scoring differences

| | A0 (previous baseline) | F2 (adopted) |
|:---|:---|:---|
| policy | `Selection::Fingerprint` | `Selection::Repetition` |
| signal | rolling 32-byte fingerprint | longest-run repetition over 256 bytes |
| score | popcount of XOR between the fingerprint before and at the candidate | absolute difference of quantized repetition before and at the candidate |
| direction | minimize | minimize |
| candidate set | unchanged | unchanged |
| chunk bounds | unchanged | unchanged |
| training | none | none |

The two rules therefore differ **only in the scoring function**. They are not the
same scorer applied to different signals; this is why the Signal × Scorer
factorial (B1-E.1) was needed and why "fingerprint is useless" is not the correct
reading of the result. Within the common-scorer experiments, every fingerprint
variant remained significantly negative.

## 3. Evaluation results

All numbers are paired ΔG_data against A0 on the same pairs, with repo-cluster
bootstrap intervals. Full per-config tables are in `FEATURE_SPEC_B1.md` and
`TEST4_DATASET.md`.

Aggregation (important): the `G_data` columns are **byte-weighted** (pooled
reused bytes / pooled new bytes), whereas every `ΔG` is the **unweighted mean
over pairs** of per-pair paired differences, with the CI bootstrapped over that
same statistic (section 4). The two therefore do not subtract exactly. Pooled
differences for the three splits above are +0.0226 (validation), +0.0210
(held-out test) and +0.0370 (test4) - same sign and conclusion as the paired
ΔG values +0.0260 / +0.0205 / +0.0382.

| split | pairs / repos | A0 G_data | F2 G_data | ΔG | repo 95% CI |
|:---|---:|---:|---:|---:|:---|
| validation | 810 / 27 | 0.6047 | 0.6273 | +0.0260 | [+0.0146,+0.0367] |
| held-out test (test3+nonsource+nonsource2) | 945 / 32 | 0.5275 | 0.5485 | +0.0205 | [+0.0117,+0.0297] |
| new independent test4 | 1491 / 50 | 0.6150 | 0.6520 | +0.0382 | [+0.0296,+0.0477] |

Supporting evidence on test4 (F2 vs A0):

- G_storage (metadata-inclusive): +0.0100
- chunk match rate: 0.6504 vs 0.5930
- resync coverage: 0.3870 vs 0.3622
- repo-level ΔG positive in 42/50 repos (median +0.036, worst -0.016)
- chunk sizes min/p50/p95/max: 5/5363/10336/23699 (A0: 5/7612/11949/16060)
- at-max rate: 0.000
- cost: 23411 vs 19594 ns/candidate (1.19x), 38.7 vs 46.3 MiB/s

Key negative results that remain part of the record:

- entropy-only: -0.0796 [-0.0998,-0.0602] (validation), -0.0584 on test4
- fingerprint raw: -0.1351 validation, -0.1054 test, -0.1138 test4
- fingerprint multi-window gets worse with more windows: w32 -0.1249,
  w32+128 -0.1380, all three -0.1524 (validation; same ordering on test4)
- every multi-feature combination was worse than the best single feature
- reversing the score direction (rank_max): repetition -0.1843

Cross-scale independence (fingerprint r = 0.006/0.030 between windows) did not
transfer to boundary quality. Statistical independence is not usefulness.

## 4. Bootstrap conditions

- Unit: version pair; statistic: per-pair G_data = reused bytes / new bytes.
  The reported ΔG is the unweighted mean over pairs of the per-pair paired
  difference; the displayed `G_data` aggregate is byte-weighted pooled, so ΔG
  is not the arithmetic difference of the two displayed `G_data` values.
- Clusters: repositories. Pairs from the same repository are resampled together.
- Resamples: 2000; interval: 95% percentile; seed: `0x42493131`.
- Comparison: paired differences against A0 on identical pairs and candidate sets.
- Validation of the estimator: the earlier bootstrap work also compared pair,
  path and repo clustering; repo clustering is the primary claim because it
  covers within-repository dependence.

## 5. Exception: criterion 4 (`min=5`)

The adoption criteria required valid chunk sizes. The observed minimum was 5
bytes for both A0 and F2. This is the final chunk of a file (or a whole file
shorter than `min`), which the chunker contract allows. Every non-final chunk is
inside `[min, max]`, proven by the unit test
`chunk_sizes_respect_bounds_except_the_final_chunk`. The user approved adopting
with criterion 4 read as "no constraint violation" rather than a strict
lower-bound check over final chunks. This exception applies to the size check
only; it does not relax the G_data criteria.

## 6. Why F2 was adopted, and its scope

Reasons:

1. It is the only B1 feature that improved reuse, and it did so on three
   independent splits with repo-cluster CIs strictly above zero.
2. It is a single deterministic integer rule with no learned weights, so it adds
   no model capacity and no training dependency.
3. Adding features was always worse than the best single feature, so the evidence
   supports a narrower rule rather than a larger one.

Applicability:

- Applies to the git-history CDC workload used for evaluation (source, text,
  external, mixed categories). Media pairs showed zero reuse for all algorithms,
  so media suitability remains unmeasured, not claimed.
- Does not apply to reference-based or cross-version chunk lookup experiments.
- The 1.19x cost is unoptimized on-the-fly feature computation; it is not a
  final performance number.

## 7. Version history

| algorithm_version | change | date |
|:---|:---|:---|
| 1 | multiscale fingerprint candidate generation + fingerprint continuity selection | earlier |
| 2 | selection changed to repetition continuity (B1-E freeze) | 2026-12-14 (decision 2026-12-09) |

`schema_version` stays 1 because the parameter report structure did not change.
`learned_weights` and `attention_module` stay `false`.

## 8. Rollback to A0

Two independent paths are kept:

1. Runtime: set `CDC_SELECTION=fingerprint` (any name accepted by
   `Selection::parse`, e.g. `nearest`, `fingerprint`, `median`). This is read by
   `production_selection()` at every production call site and requires no rebuild.
2. Per command: commands exposing `--selection` (params, bootstrap, resync)
   accept `--selection fingerprint` directly.

`cdc-lab feature-ablation` still evaluates A0 as its baseline row, so the A0
comparison can always be reproduced.

## 9. What reopens the freeze

- New independent data showing a significant regression of F2 against A0.
- A new feature that beats F2 under the same paired repo-cluster protocol.
- Any proposal to add attention heads or increase capacity (currently held).

Until then, B1 is closed. CMI is an auxiliary analysis only and does not reopen
it. Attention/Head expansion and 3-B remain on hold.

## 10. Artifact availability

The test4 repository archives (50 repositories) are kept at
`G:\cdc-lab-test4-archives`. The generated JSON/MD result directories from the
pre-migration machine were on a drive that is no longer present after the
2026-12-14 workspace migration; the decisive numbers are preserved in this
document, `FEATURE_SPEC_B1.md`, `TEST4_DATASET.md` and `PHASE3_ACTIVE_CDC.md`.
Regenerating them requires the archived repositories and the frozen settings
above.

## 11. Reproduction

```
cdc-lab feature-ablation --min 4k --avg 8k --max 64k \
  --windows 8,32,128,512 --modulus-factors 2 \
  --max-commits 80 --max-pairs 30 --history-max-file-bytes 131072 \
  --validation-git-repo <repo> ... --out <dir>
```

Rows: S0 = A0 production, S1 = repetition raw (adopted), S3/S5 = same ranking
under monotone normalizations, S7/S8 = reversed direction controls.
