# B1-E.2: independent test set (test4)

## Purpose

One-shot adoption test for the repetition-only selection rule (F2). The previous
held-out test (32 repos, 945 pairs) was consumed for confirmation; this set is
repository-disjoint from validation, test3, nonsource and nonsource2.

This document is written **before** any result is observed. Settings and criteria
below are frozen; no tuning is permitted on this set.

## Dataset construction

- Target: 50 upstream repositories, shallow clone (`--depth 80 --single-branch`).
- Clone destination: `E:\cdc-lab-test4-work` (temporary working copies only).
- Archive destination: `G:\cdc-lab-test4-archives\<short-name>.tar.gz`.
- Working copies are deleted immediately after archiving; they are restored from
  G: only for the duration of the single evaluation run.
- Clone log: `E:\cdc-lab-results\test4-clone\manifest.json`.
- Driver script: `.local/temp/test4_clone.py` (regenerable, gitignored).

Repository families are the bootstrap clusters. If two archives share an upstream
family, they are merged into one cluster before bootstrap.

### Categories (50 repos)

| category | repos |
|:---|:---|
| source / language runtime (18) | go, node, deno, bun, ruby, php-src, perl5, lua, Nim, crystal, scala, clojure, ocaml, otp, kotlin, dart sdk, rust-analyzer, pypy |
| web framework / app (12) | react, vue core, angular, svelte, express, fastify, rails, laravel, spring-boot, gin, actix-web, remix |
| infra / data (8) | grafana, spark, hadoop, influxdb, cockroach, ClickHouse, airflow, vault |
| audio (3) | libsndfile, flac, opus |
| document (2) | mupdf, poppler |
| image (2) | libwebp, libjpeg-turbo |
| font (2) | inter, Font-Awesome |
| compressed (1) | zlib-ng |
| high entropy (1) | openssl |
| repetitive (1) | stb |

## Frozen evaluation settings

```
cdc-lab feature-ablation
  --min 4k --avg 8k --max 64k
  --windows 8,32,128,512 --modulus-factors 2
  --max-commits 80 --max-pairs 30
  --history-max-file-bytes 131072
  --out E:\cdc-lab-results\test4-final
```

- Bootstrap: paired per-pair G_data, repo-cluster resampling, 2000 iterations,
  95% percentile interval, seed `0x42493131`.
- Evaluation count: **one**. No second run after seeing results.
- Configurations compared: S0 production baseline vs S1 repetition (raw scorer).

## Recorded metrics

G_data, G_storage (metadata-inclusive, relative to S0), reuse rate (identical to
G_data in this harness), chunk match rate, resync coverage, chunk size
min/p50/p95/max, at-max rate, ns per candidate, throughput, change-pattern
breakdown, paired ΔG with repo-cluster CI.

## Adoption criteria (all required)

1. Repo-cluster 95% CI lower bound of ΔG_data is above 0.
2. Effect size is comparable to the earlier test (+0.0205).
3. No major regression in any category or change pattern.
4. Chunk size distribution and min/max constraints remain valid.
5. Processing cost is acceptable relative to the baseline.

G_storage, reuse rate, chunk match rate, resync and timing are reported as
supporting evidence; a G_data gain alone does not force adoption.

## Result (single run, 1491 pairs from 50 repos)

| id | signal + scorer | G_data | ΔG vs A0 | repo 95% CI |
|:---|:---|---:|---:|:---|
| S0 | production fingerprint | 0.6150 | — | — |
| **S1** | **repetition + raw** | **0.6520** | **+0.0382** | **[+0.0296,+0.0477]** |
| S2 | fingerprint + raw | 0.3736 | -0.1138 | [-0.1333,-0.0947] |
| S3 | repetition + minmax | 0.6520 | +0.0382 | [+0.0296,+0.0477] |
| S4 | fingerprint + minmax | 0.3736 | -0.1138 | [-0.1333,-0.0947] |
| S5 | repetition + hamming | 0.6523 | +0.0386 | [+0.0299,+0.0482] |
| S6 | fingerprint + hamming | 0.4353 | -0.0793 | [-0.0950,-0.0642] |
| S7 | repetition + rank_max | 0.3058 | -0.1567 | [-0.1780,-0.1361] |
| S8 | fingerprint + rank_max | 0.3595 | -0.1236 | [-0.1446,-0.1038] |

Supporting metrics for S1 vs S0: G_storage +0.0100, chunk match rate 0.6504
(vs 0.5930), resync coverage 0.3870 (vs 0.3622), chunk sizes
5/5363/10336/23699 min-p50-p95-max (A0: 5/7612/11949/16060), at-max rate 0.000,
ns/candidate 23411 vs 19594 (1.19x), throughput 38.7 vs 46.3 MiB/s.
Repo-level ΔG is positive in 42/50 repos (p05 -0.01, median +0.036, p95 +0.107;
worst spring-boot -0.016, ruby -0.014, ocaml -0.010).

## Adoption criteria check

| # | criterion | result |
|:--|:---|:---|
| 1 | repo-cluster CI lower bound > 0 | **PASS** (+0.0382 [+0.0296,+0.0477]) |
| 2 | effect comparable to earlier test (+0.0205) | **PASS** (+0.0382) |
| 3 | no major category/repo regression | **PASS** (worst repo -0.016) |
| 4 | chunk size distribution and min/max valid | literal FAIL: min=5; max 23699 <= 65536, at-max 0 |
| 5 | processing cost acceptable | **PASS** (1.19x ns/candidate) |

Criterion 4 note: the only failing value is the minimum. The chunker contract
allows the final chunk of a file (or a whole file) to be shorter than `min`;
`chunk_sizes_respect_bounds_except_the_final_chunk` verifies that every
non-final chunk is within `[min,max]`. A0 has the same `min=5`, so this is not
caused by the repetition scorer.

## Decision

The user approved adoption with criterion 4 interpreted as "no constraint
violation" (the literal minimum is a final-chunk artifact). Repetition
continuity is now the production selection rule (`Selection::Repetition`,
window 256, raw scorer), and `algorithm_version` was bumped from 1 to 2.
`learned_weights` remains false and `attention_module` remains false.

## Status

Dataset complete: 50/50 repositories archived on G: and verified
(`.git/HEAD` present, gzip stream complete). The single evaluation has been run;
no further evaluation is permitted on this set. Archives are kept on G: and
working copies were deleted after the run.
