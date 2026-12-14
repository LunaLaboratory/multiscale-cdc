# B1-A.2: fingerprint guard and tie-break (pre-registration)

- Status: **frozen - rejected** (2026-12-15, after validation; see "Final decision")
- Production rule is unchanged: `Selection::Repetition` (F2)
- Code: `HybridMode` / `HybridSelection` in `src/candidates.rs`; rows
  `G1_fp_guard` and `G2_fp_tiebreak` in `feature-ablation`
- Algorithm name: Multiscale CDC (MSCDC); internal codename Robin

## Principle

Fingerprint never becomes the primary selection score again. B1-E showed its
continuity score is worse than repetition, but did not show that fingerprint
information is useless. It is therefore restricted to a supporting role.

| function | signal | role |
|:---|:---|:---|
| primary selection | repetition | choose the boundary |
| guard (G1) | fingerprint | reject repetition choices that look anomalous |
| tie-break (G2) | fingerprint | decide only when repetition scores are exactly equal |

G1 and G2 are separate experiments and are never mixed.

## Fixed definitions

Per chunk, the candidate pool `P` is every generated candidate in
`[start+min, start+max]`, exactly as in production. For a candidate `c`:

```
R(c) = | repetition_q(c - 256) - repetition_q(c) |      (primary, u8 quantized)
F(c) = popcount( fingerprint32(c - 32) XOR fingerprint32(c) )   (A0 score)
```

### G0: repetition only (reference)

`argmin_{c in P} (R(c), c)`. This is the current production rule.

### G1: fingerprint guard

1. Compute `F` for all candidates and its pool median `Fmed`.
2. Accept `A = { c in P : F(c) <= Fmed }`.
3. Choose `argmin_{c in A} (R(c), F(c), c)`.
4. Fallback: `A` is never empty because at least half the pool is at or below
   the median. If `P` is empty, the production forced boundary `start+max` is
   used. If numerical corner cases ever produce an empty `A`, fall back to G0.

The median rule is parameter-free. A guard quantile `q` (accept `F <= quantile(q)`)
is a possible later variant, but only `q = 0.5` is registered now. Any other
quantile must be chosen on validation and never on test.

### G2: fingerprint tie-break

1. `Rmin = min_{c in P} R(c)`.
2. `T = { c in P : R(c) == Rmin }` (exact integer equality).
3. Choose `argmin_{c in T} (F(c), c)`.

Fingerprint is consulted only inside an exact repetition tie. If the tie set is
a single candidate, G2 is identical to G0.

## Recorded metrics

`CandidateChunker::chunk_ends_stats` returns `HybridStats`, and
`feature-ablation` writes these per config:

| metric | meaning | applies to |
|:---|:---|:---|
| `guard_rejection_rate` | rejected candidates / pool candidates | G1 |
| `g0_rejected_rate` | chunks where the G0 choice was rejected / chunks | G1 |
| `tie_chunk_rate` | chunks with ≥2 candidates at the best R / chunks | G2 |
| `tie_changed_rate` | tie chunks where the choice changed / tie chunks | G2 |
| `boundary_change_rate` | chunks where the hybrid choice differs from G0 / chunks | G1, G2 |
| `g_data`, `resync_coverage`, chunk sizes, `ns_per_candidate` | as in every ablation row | G1, G2 |

If exact ties are rare, G2 is cheap to keep but unlikely to matter, and the
effort should go to G1. If ties are frequent but resolving them does not improve
reuse, the fingerprint tie-break is not useful even though it is active.

The smoke run on the local central repository (not evidence) shows the fields
are emitted and that ties do occur; it says nothing about their rate on the
evaluation set.

## Evaluation protocol

- Data: **new repository clusters only**, disjoint from test4 and from any
  earlier split. test4 was consumed by the B1-E freeze and cannot be used.
- Reference: G0, with paired per-pair comparison.
- Thresholds: none to tune for the registered G1/G2. If a quantile variant is
  tried, it is chosen on validation and frozen before test.
- Test is run once and never used for tuning.
- Metrics: G_data (primary), resync coverage, chunk-size distribution,
  G_storage, chunk match rate, processing cost.
- The final-chunk `min=5` is accepted as existing behaviour.
- Production F2 is not modified by these experiments.

## Adoption criterion

Adopt G1 or G2 only if it beats F2 (G0) significantly on a new independent
test, with a repo-cluster bootstrap interval whose lower bound is above zero.
If neither improves, fingerprint stays as auxiliary information only; no forced
integration.

## Expected failure modes to watch

- The guard may reject the candidate that gave the large reuse wins, trading a
  few catastrophes for many small losses.
- The guard may change almost every choice (median accepts half the pool), so
  it is a strong intervention, not a light one.
- Tie-break may be a no-op if ties are rare.
- Neither mode reads the old version, so any gain comes from boundary quality,
  not from old-chunk awareness.

## Smoke run (not evidence)

On the local central repository with 3 pairs, all rows executed:
G0 0.8444, G1 0.8461, G2 0.8461, A0 0.8822. This only proves the code path
works. It is not a comparison and must not be cited as a result.

## Validation result (12 clusters, 360 pairs) - REJECTED

Frozen settings, paired against G0 (`S1_rep_raw`, repetition only):

| id | G_data | ΔG vs G0 | repo 95% CI | guard reject | G0 rejected | tie chunks | tie changed | boundary changed |
|:---|---:|---:|:---:|---:|---:|---:|---:|---:|
| G0 | 0.6701 | — | — | — | — | — | — | — |
| G1 guard | 0.4054 | **-0.1496** | [-0.1778,-0.1198] | 0.4032 | 0.3267 | 0.8595 | 0.8028 | 0.7008 |
| G2 tie-break | 0.4055 | **-0.1495** | [-0.1777,-0.1198] | 0.0000 | 0.0000 | 0.8582 | 0.8028 | 0.6890 |

For context, A0 (fingerprint only) scored 0.6275 and fingerprint continuity
with the same feature scorer 0.3937. G1 and G2 both collapse to approximately
the fingerprint level, far below G0.

### Aggregation note (why ΔG is not the difference of the G_data columns)

The `G_data` column is **byte-weighted**: pooled reused bytes / pooled new
bytes over all pairs. Every `ΔG` in this project is instead the **unweighted
mean over pairs** of the per-pair paired difference (per-pair rate under the
config minus per-pair rate under the baseline), and the CI is a repo-cluster
bootstrap over that same per-pair difference statistic
(`bootstrap_cluster_ci`, 2000 resamples, seed `0x42493131`). Large pairs
therefore dominate `G_data` but carry the same weight as small pairs in `ΔG`,
so `ΔG` generally does not equal the difference of the two `G_data` entries.

For this validation run both aggregations were recomputed from `by_pair`:

| comparison | pooled (G_data column) difference | pair-mean ΔG (reported) |
|:---|---:|---:|
| G1 - G0 | 0.4054 - 0.6701 = **-0.2647** | **-0.1496** |
| G2 - G0 | 0.4055 - 0.6701 = **-0.2646** | **-0.1495** |
| G0 - A0 (context) | 0.6701 - 0.6275 = +0.0426 | +0.0374 |

Each validation repo contributes exactly 30 pairs, so here the pair-mean also
equals the mean of repo-mean differences. The rejection conclusion is unchanged
under either aggregation - in fact the pooled difference is more negative,
because byte-heavy pairs are hurt at least as much. Future reports state this
definition in their header (see `write_ablation_report`).

What the metrics say:

- **Ties are not rare.** 85.8% of chunks have at least two candidates at the
  best repetition score, so G2 is a strong intervention, not a no-op. Resolving
  those ties with fingerprint changed the choice in 80.3% of tie chunks and
  made reuse much worse. Repetition's offset tie-break is a better default than
  fingerprint continuity on this data.
- **The guard is also destructive.** The median rule rejected 40.3% of
  candidates and the repetition choice itself in 32.7% of chunks; the boundary
  changed in 70.1% of chunks and G_data fell by 0.1496.
- Neither mode is a candidate for adoption. A more conservative guard
  quantile `q` could be explored later as a separate preregistered experiment,
  but G2 has no such parameter and the direction of the result is strongly
  negative for both.

## Test split

Not run. The preregistered adoption rule requires G1 or G2 to beat G0 on the
held-out test, but both failed validation by a large, unambiguous margin with
non-overlapping confidence intervals, and no `q` change is justified. The 28
held-out clusters remain unused and available for a future design. Running the
test anyway would consume them without answering a new question.

Decision: keep G0 (repetition only) as production. Fingerprint stays auxiliary
information only, with no integration.

## Final decision (frozen 2026-12-15)

| item | final state |
|:---|:---|
| G0: repetition only | **adopted (production)** |
| G1: fingerprint guard | rejected |
| G2: fingerprint tie-break | rejected |
| fingerprint feature | kept as auxiliary information only |
| production rule | G0 |
| held-out test (28 clusters) | preserved unused |
| attention / head increase | on hold |
| 3-B | on hold |

Conclusion, scoped to exactly what was tested: in the current MSCDC, the
fingerprint guard and tie-break interventions tested here significantly worsened
performance on independent validation data, under both aggregations (pooled and
pair-mean), and are therefore not adopted. This does **not** establish that
heterogeneous feature fusion is generally ineffective.

Design rule carried forward: a new feature is admitted only after (1) measuring
its information independence from repetition, (2) measuring how much it changes
existing choices, (3) verifying that changed choices actually improve reuse, and
(4) reproducing the improvement on independent data. Until a candidate passes
that sequence, repetition-only selection stays.
