# Phase 2 evaluation design

Status: design fixed 2026-12-03. Weights are **not** fixed; the first Phase 2
step is a Pareto comparison on individual axes.

## Motivation

Phase 1 showed that the best algorithm depends on the axis:

- storage reduction favoured Rabin on the 64 MiB dedup subset,
- real-change reuse favoured FastCDC,
- resync coverage and mean resync distance favoured Rabin,
- fixed-size chunking rarely resynchronized after a change.

A single score would hide this. The evaluation therefore reports a metric
vector first and computes a weighted score only after the corpus and weights
are frozen on validation data.

## Objectives

### Deduplication Gain

```text
G_d = (D_before - D_after) / D_before
```

- `D_before`: stored bytes of the baseline algorithm (default `fixed`).
- `D_after`: stored bytes of the candidate.
- Positive means the candidate stores less. `D` includes unique data and the
  fixed metadata model, matching the dedup report.

Preconditions checked by the harness:

- `D_before` and `D_after` use the same corpus, file order, and input bytes.
- Both include the same metadata model: 36 B per unique chunk and 36 B per
  reference.
- Hash-table and allocator overhead are **not** modeled separately; the 36 B
  records are the fixed-cost proxy. If a future store has a different index
  cost, the metadata model must be changed for every algorithm at once.

### Boundary Stability

```text
G_s = alpha * R_c + beta * R_r
```

- `R_c`: real-change byte reuse (the `reuse` metric from `history`).
- `R_r`: resync coverage (fraction of pairs with a matching chunk after the
  first non-matching chunk).
- `alpha`, `beta`: optional weights. They are never defaulted.

`R_c` and `R_r` may correlate, so Phase 2 reports both separately and checks
whether the combined term adds information.

### Computational Efficiency

```text
G_c = 1 / (1 + lambda * T)
```

- `T`: seconds per MiB, computed as `1 / throughput_mib_s`.
- `lambda`: optional normalization coefficient.
- Throughput includes in-memory chunking and hashing, not disk I/O.
- `--repeat N` records median, p95, mean, and standard deviation. Throughput
  uses the median so a single slow run does not move the result.
- `G_c` is a monotone transform of throughput. Throughput itself is used in
  the Pareto table; `G_c` is only a convenience scalar.

### Combined score (optional)

```text
Score = w_d * G_d + w_s * G_s + w_c * G_c
```

All weights must be supplied explicitly. Without them, `score` is null and the
report shows only the axes.

## Pareto policy

The harness computes four fronts, all maximizing their axes:

| Front | Axes | Deterministic |
|---|---|---|
| `all_axes` | storage reduction, real-change reuse, resync coverage | yes |
| `storage_reuse` | storage reduction, real-change reuse | yes |
| `reuse_resync` | real-change reuse, resync coverage | yes |
| `storage_throughput` | storage reduction, throughput | no (single-run timing) |

The main `all_axes` front deliberately excludes throughput. Single-run timing
is too noisy to let it change the deterministic recommendation; throughput is
reported separately until repeated measurements are available.

Rules:

1. Report the fronts before selecting a winner.
2. If one algorithm dominates on all axes, it can be preferred directly.
3. If not, choose according to the target workload, not a hidden weight.
4. Fix weights only on validation data after the corpus is frozen.
5. Never tune weights on the test corpus.

`mean resync distance` is reported separately because lower is better; it is
not a Pareto axis.

## Comparison matrix

Phase 2 compares five tracks:

| Track | Purpose |
|---|---|
| BPE Frequency | unnormalized merge frequency baseline |
| WordPiece-type | normalized pair association |
| MDL | model + data description length |
| **Rabin + learned merge** | separates the value of merge evaluation from boundary detection |
| learned + content-dependent | the research hybrid |

The Rabin + merge track is required. It answers whether an improvement comes
from the merge score or from the boundary detector itself.

Ablations:

- learned rules on/off
- cross-file frequency on/off
- WordPiece normalization on/off
- MDL term on/off
- hierarchy on/off
- multiple candidate evaluation on/off
- Rabin boundary detector with/without merge evaluation

## Provisional Pareto snapshot

From a 64 MiB Git-history dedup subset and 1,000 real adjacent pairs, calibrated
to a 56 KiB mean on the history versions, with `--repeat 3`.

Run metadata:

- corpus fingerprint: `5f4baed855f78e9a8216fe1799058327c8f4deca1e3ac4b2cb59dad0cb94b555`
- history HEAD: `a27dac901672faa91ac2047d84d9d52f43f5a6d3`
- seed 42, 1,000 pairs

| algorithm | storage reduction | G_d | R_c | R_r | median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 24.57% | 0.00% | 39.60% | 1.90% | 124.5 | 132.2 |
| rabin | 27.31% | +3.62% | 51.39% | 15.50% | 428.0 | 535.4 |
| gear | 26.58% | +2.67% | 45.94% | 13.00% | 144.7 | 165.9 |
| fastcdc | 27.43% | +3.79% | 57.83% | 13.60% | 159.5 | 188.2 |

Provisional fronts:

- `all_axes` (deterministic): Rabin, FastCDC
- `storage_reuse`: FastCDC
- `reuse_resync`: Rabin, FastCDC
- `storage_throughput` (informational): fixed, Gear, FastCDC in this run

Interpretation:

- FastCDC is the storage + reuse leader.
- Rabin has slightly better storage reduction and resync coverage.
- Rabin is about 2.7x slower than FastCDC on this corpus (428.0 ms vs
  159.5 ms median).
- Gear is dominated by FastCDC on the deterministic axes in this run.
- Fixed is the fastest but has very low resync coverage (1.90%).

## Size distribution

Mean alone is misleading: the same mean can hide different p05/p50/p95 shapes.
The `pareto` report includes both axes.

| algorithm | dedup mean | dedup p05 / p50 / p95 | history mean | history p05 / p50 / p95 |
|---|---:|---|---:|---|
| fixed | 41,045 | 1,501 / 27,350 / 86,016 | 57,726 | 5,122 / 86,016 / 86,016 |
| rabin | 42,101 | 1,392 / 25,603 / 142,753 | 55,746 | 5,197 / 45,233 / 132,516 |
| gear | 39,639 | 1,514 / 27,055 / 103,229 | 58,564 | 4,551 / 37,913 / 194,666 |
| fastcdc | 41,969 | 1,380 / 25,104 / 124,094 | 58,389 | 4,395 / 58,998 / 148,337 |

The low p05 values come from small files and final chunks. Research reports
must include the distribution, not only the mean.

## Reproducibility

- The report records the corpus fingerprint and Git HEAD.
- The live repository adds commits during development, which changes the
  selected blob subset. The fingerprint is the authoritative identifier for a
  dedup run.
- A frozen evaluation corpus must be checkpointed before the official run.

This is a provisional single-repository result. It must not be generalized
before the independent hold-out corpus is measured.

## Fairness notes

- `--match-mean` in `pareto` calibrates on the **real history new versions**.
  The dedup corpus has a different size distribution, so its achieved mean is
  reported separately. In the provisional run, dedup means were 39.7–42.1 KiB
  and history means 56.3–60.3 KiB. Each axis is internally comparable, but
  `G_d` is not a 56 KiB result and must not be described as one.
- The clean solution is a single multi-category corpus whose file-size
  distribution is similar for both axes, or separate explicitly labelled
  per-axis calibrations.
- Every algorithm uses the same corpus, order, BLAKE3 chunk id, metadata model,
  and input list.
- The baseline for `G_d` is configurable with `--baseline`.
- Timings are single-run and informational.

## Next

1. Freeze the multi-category hold-out corpus and split (see `CORPUS_PLAN.md`).
2. Run `pareto` on the evaluation split with no weights.
3. Inspect the fronts and choose the workload-specific trade-off.
4. Phase 2-A prototype is implemented; see `PHASE2A_BPE.md`. Its first
   held-out split did **not** show BPE beating Rabin on reuse/resync, so the
   next step is independent-repository validation and tuning, not a victory
   claim.
