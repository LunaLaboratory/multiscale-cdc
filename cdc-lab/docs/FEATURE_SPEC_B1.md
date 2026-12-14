# B1 feature specification (numeric)

All features are computed at candidate positions from the frozen candidate
generator (windows 8/32/128/512, modulus x2, 4k/8k/64k). Outputs are bounded
integers `0..=255`; no floating-point state is exported. `cdc-lab params` now
carries `schema_version` and `algorithm_version` so format changes and
algorithm changes can be distinguished.

## Feature definitions

| feature | formula | range | quantum | saturation | needs old |
|:---|:---|:---:|:---|:---|:---:|
| entropy | `floor(-sum(p*log2(p)) * 32)` over window histogram | 0..255 | 1/255 | clamp | no |
| repetition | `floor(longest_run * 255 / window_len)` | 0..255 | 1/255 | clamp | no |
| change_density | `floor(changed_bytes(old,new) * 255 / window_len)` | 0..255 | 1/255 | clamp | yes |
| prefix_suffix | `floor((matched_first8 + matched_last8) * 255 / 16)` | 0..255 | 1/255 | clamp | yes |
| rolling_fingerprint | top 8 bits of the window's polynomial hash | 0..255 | 1/255 | inherent | no |

Normalization rule: each feature is scaled into `0..=255`, then clamped. With
one integer unit = 1/255, fixed-point comparison is possible without floating
point in the integration layer.

## Measured distributions (810 validation pairs, window 256)

`cdc-lab feature-probe` evaluates all five features at every candidate:

| feature | min | p50 | p95 | max | share at 255 |
|:---|---:|---:|---:|---:|---:|
| entropy | 37 | 149 | 167 | 186 | 0.000 |
| repetition | 0 | 3 | 17 | 127 | 0.000 |
| change_density | 0 | 226 | 248 | 255 | 0.018 |
| prefix_suffix | 0 | 31 | 255 | 255 | 0.379 |
| rolling_fingerprint | 0 | 128 | 243 | 255 | 0.005 |

Implications for normalization:

- entropy and repetition do not use the full range; a per-feature affine map
  should be fitted on a frozen calibration set before attention is introduced.
- change_density is strongly skewed high at candidate positions (p50 226);
  raw comparison would let it dominate other features.
- prefix_suffix saturates at 255 for 37.9% of candidates, so it currently has
  poor discrimination near the top. Its quantization or window length must be
  revised if it is used.
- rolling_fingerprint is approximately uniform and needs no rescaling.

## Extended probe: information content and redundancy

`feature-probe` now also reports unique values, IQR, a 16-bucket histogram,
mean difference between adjacent candidates, quantization collision, and
pairwise Pearson correlation (810 validation pairs, window 256):

| feature | unique | IQR | sat 0 | sat 255 | adjacent diff | quantization collision |
|:---|---:|---:|---:|---:|---:|---:|
| entropy | 125 | 16 | 0.000 | 0.000 | 6.2 | 0.992 |
| repetition | 63 | 6 | 0.107 | 0.000 | 2.4 | 0.804 |
| change_density | 223 | 241 | 0.377 | 0.018 | 14.5 | 0.562 |
| prefix_suffix | **17** | 255 | 0.271 | 0.379 | 23.8 | 0.000 |
| rolling_fingerprint | 256 | 127 | 0.004 | 0.005 | 86.3 | 0.000 |

Correlations: `change_density` vs `prefix_suffix` = **-0.982**; all other pairs
are within ±0.5 (entropy/repetition -0.473, rest near zero).

Interpretation and revised priorities:

1. `prefix_suffix` uses only **17 distinct values** out of 256. Its raw value
   is already coarse (matched bytes / 16), so quantization is not the cause;
   the formula collapses information. Splitting prefix and suffix into separate
   features (and/or log-compressing the match length) is the first priority.
2. `change_density` and `prefix_suffix` are almost perfectly anti-correlated,
   so they carry essentially the same signal. Adding attention over both would
   count one phenomenon twice. Compare inverse change_density and recomputed
   prefix/suffix as alternatives before keeping both.
3. Entropy and repetition have high quantization collision because their raw
   values are much finer than the 8-bit output. A per-feature affine map fitted
   on validation (test kept frozen) is needed to use the full range.
4. `rolling_fingerprint` is the only feature with 256 unique values and near-
   zero collision; keep it as the control and the reference for discrimination.

## P0–P3 prefix redesign measured

`features.rs` now implements four variants of the prefix/suffix family beside
the original: `prefix_direct` (P1, match bytes over the window), `prefix_match`
and `suffix_match` (P2, leading/trailing 8 bytes as separate features), and
`prefix_log` (P3, log-compressed match length). `feature-probe` measures all
nine features on the same 810 candidate pairs.

| feature | unique | sat 255 | adjacent diff |
|:---|---:|---:|---:|
| prefix_suffix (P0) | 17 | 0.379 | 23.8 |
| prefix_direct (P1) | **223** | 0.376 | 14.6 |
| prefix_match (P2) | 9 | 0.398 | 27.3 |
| suffix_match (P2) | 9 | 0.384 | 26.6 |
| prefix_log (P3) | 177 | 0.376 | 13.9 |

P1 recovers resolution (223 unique values vs 17) but does **not** remove
saturation. P2 splits the statistic into two even coarser features (9 unique
values each) whose correlation with each other is 0.912 — they largely repeat
one another. P3 compresses the distribution but still saturates.

### Critical result: the prefix family is not independent of change_density

Correlations with `change_density`: prefix_direct **-1.000**, prefix_suffix
-0.982, prefix_match -0.960, suffix_match -0.960, prefix_log -0.928. All other
feature pairs stay within ±0.5 except entropy/repetition (-0.473).

At a given candidate and window, "matched bytes" and "changed bytes" are
complementary measurements of the same byte range. Splitting prefix and suffix
does not create a new signal; it only re-expresses `1 - change_density`.
Therefore B1 must **choose one of the two**, not feed both into attention.
`prefix_direct` has better resolution than `prefix_suffix`, but it carries no
independent information beyond the change signal. The genuinely independent
features in the current set are entropy, repetition (partly), and
rolling_fingerprint. Any new independent signal must use a different comparison
basis (different window, different reference chunk, or a different scale), not
a re-quantization of the same bytes.

Feature-solo and feature-pair ablation against boundary-selection quality is
still required before attention is introduced; it is not implemented yet.

## B1-B: multi-window observation measured

`cdc-lab cross-scale-probe` observes the **same candidate positions** at three
feature windows (32, 128, 512) while keeping the candidate set unchanged.
Cross-window Pearson correlation for each feature:

| feature | 32 vs 128 | 128 vs 512 |
|:---|---:|---:|
| entropy | 0.737 | 0.852 |
| repetition | see report | see report |
| change_density | 0.994 | 0.995 |
| prefix_direct | 0.994 | 0.995 |
| rolling_fingerprint | **0.006** | **0.030** |

Conditional information gain (empirical mutual information, bits) at window
512: change_density↔prefix_direct 4.489, change_density↔prefix_log 4.275,
entropy↔rolling_fingerprint ~3.03. High MI between complementary features is
not additional information; MI must be read together with the correlation and
with ablation against boundary quality.

Implications:

- Multi-window observation is valuable for **rolling_fingerprint** (nearly
  independent across scales) and partly for **entropy** (0.74–0.85).
- It adds almost nothing for **change_density** and the prefix family: their
  cross-window correlations are >0.99, so B1-C (multi-scale change observation)
  has weak expected value in this form.
- The compact set that carries distinct information is entropy, repetition
  (partly correlated with entropy) and rolling_fingerprint at several windows.
- Change_density/prefix family should be disabled first, as recommended, then
  reintroduced only if an ablation shows boundary-selection value.

Feature-solo and feature-pair ablation against `G_data` is still not
implemented; that measurement, not MI alone, decides adoption. Incremental
cost (time/memory per added feature) is also not yet measured.

## B1-E: feature ablation against G_data (validation + held-out test)

`cdc-lab feature-ablation` replaces the boundary-selection score with a deterministic
feature-continuity score while holding the candidate set, chunk bounds and candidate
range fixed. Only the score changes. A0 is the production fingerprint-continuity
selection; F1–F7 use `feature_value` differences between the window ending at
`candidate - w` and the window ending at `candidate`. All runs use the frozen
`min=4096,avg=8192,max=65536,windows=[8,32,128,512],modulus_x2` config.

**Validation (810 pairs, 27 repos), paired repo-cluster bootstrap (2000 resamples, seed 0x42493131):**

| id | selection signal | G_data | ΔG vs A0 | repo 95% CI |
|:---|:---|---:|---:|:---|
| A0 | production fingerprint continuity | 0.6047 | — | — |
| F1 | entropy | 0.4598 | -0.0796 | [-0.0998,-0.0602] |
| **F2** | **repetition** | **0.6273** | **+0.0260** | **[+0.0146,+0.0367]** |
| F3a | fingerprint w32 | 0.3619 | -0.1249 | [-0.1499,-0.0995] |
| F3b | fingerprint w128 | 0.3424 | -0.1440 | [-0.1678,-0.1211] |
| F3c | fingerprint w512 | 0.3303 | -0.1467 | [-0.1701,-0.1242] |
| F3d | fingerprint w32+128 | 0.3415 | -0.1380 | [-0.1660,-0.1094] |
| F3e | fingerprint w32+128+512 | 0.3180 | -0.1524 | [-0.1793,-0.1260] |
| F4 | entropy+repetition | 0.4373 | -0.0907 | [-0.1136,-0.0692] |
| F5 | entropy+fingerprint | 0.3598 | -0.1344 | [-0.1584,-0.1100] |
| F6 | repetition+fingerprint | 0.3553 | -0.1335 | [-0.1577,-0.1093] |
| F7 | entropy+repetition+fingerprint | 0.3515 | -0.1376 | [-0.1620,-0.1117] |

**Held-out test (945 pairs, 32 repos), same protocol, no tuning:**

| id | G_data | ΔG vs A0 | repo 95% CI |
|:---|---:|---:|:---|
| A0 | 0.5275 | — | — |
| F2 | 0.5485 | **+0.0205** | **[+0.0117,+0.0297]** |
| F1 | 0.4015 | -0.0584 | [-0.0788,-0.0397] |
| F3e | 0.2542 | -0.1143 | [-0.1452,-0.0822] |
| F7 | 0.2855 | -0.1042 | [-0.1326,-0.0773] |

Interpretation:

1. **The multi-window independence result does not transfer to boundary quality.**
   `rolling_fingerprint` is nearly independent across scales (r = 0.006/0.030), but
   adding windows monotonically *lowers* G_data: -0.1249 (w32) → -0.1380 (w32+128)
   → -0.1524 (all three), replicated on test. Statistical independence is not
   predictive usefulness; this is the ablation result the design called for.
2. **Repetition is the only signal that beats production**, and it does so on both
   validation (+0.0260) and held-out test (+0.0205), with repo CIs strictly above 0.
   Entropy alone and every fingerprint variant are significantly worse.
3. Combining features is worse than the best single feature in every case; adding
   fingerprint to repetition flips +0.0260 into -0.1335. This argues against
   multiple heads over these features until each head's signal is justified.
4. Caveat: F1–F7 use a different scoring function (bounded `feature_value`
   difference) than A0 (rolling-hash XOR popcount), and the timing numbers include
   on-the-fly feature recomputation, so they are **not** an optimized incremental
   cost. "Fingerprint is bad" here means this continuity scorer is bad, not that
   fingerprint information is useless in general.
5. Adopting F2 as a selection rule is a **behavioral change**. The held-out test set
   has now been consumed for confirmation; a fresh independent test set is required
   before it can become the production baseline. No adoption is made in this step.

Conditional mutual information (known-feature-conditioned gain) is still not
implemented; the direct G_data ablation above is the deciding measurement.

## B1-E.1: Signal × Scorer factorial

The +0.0260 gain of repetition could previously have come from the signal or from
the different scoring function. `Scorer` is now an explicit experimental factor.
All configurations use observation window 256 and the same candidate set/bounds.
Normalization is computed only over candidates inside the current chunk interval.

| scorer | definition | changes ranking? |
|:---|:---|:---|
| `raw` | magnitude `abs_diff` of quantized feature values | baseline |
| `pair_minmax` | min-max normalization of raw scores in the chunk | no (monotonic) |
| `pair_rank` / `pair_zscore` | rank / z-score normalization | no (monotonic) |
| `hamming_bits` | popcount of XOR between quantized values | **yes** (non-monotonic) |
| `rank_max` | rank-normalized, but select the **largest** discontinuity | **yes** (reversed) |

**Validation (810 pairs / 27 repos), ΔG vs A0 with repo-cluster bootstrap:**

| id | signal + scorer | G_data | ΔG | repo 95% CI |
|:---|:---|---:|---:|:---|
| S0 | production fingerprint | 0.6047 | — | — |
| S1 | repetition + raw | 0.6273 | +0.0260 | [+0.0146,+0.0367] |
| S2 | fingerprint + raw | 0.3530 | -0.1351 | [-0.1599,-0.1102] |
| S3 | repetition + minmax | 0.6273 | +0.0260 | [+0.0146,+0.0367] |
| S4 | fingerprint + minmax | 0.3530 | -0.1351 | [-0.1599,-0.1102] |
| S5 | repetition + hamming | 0.6276 | +0.0261 | [+0.0148,+0.0369] |
| S6 | fingerprint + hamming | 0.4065 | -0.1003 | [-0.1206,-0.0813] |
| S7 | repetition + rank_max | 0.2806 | -0.1843 | [-0.2129,-0.1565] |
| S8 | fingerprint + rank_max | 0.3303 | -0.1470 | [-0.1694,-0.1250] |

**Held-out test (945 pairs / 32 repos):** S1/S3/S5 repetition 0.5485
(+0.0205 [+0.0117,+0.0297]); S2/S4 fingerprint 0.2861 (-0.1054); S6 fingerprint
hamming 0.3196 (-0.0854); S7 repetition rank_max 0.2225 (-0.1396);
S8 fingerprint rank_max 0.2637 (-0.1127). Same ordering as validation.

Reading the factorial:

1. **The gain is signal-driven.** Repetition wins by +0.0260/+0.0261 under raw,
   minmax and hamming on validation, and is identical (+0.0205) under all three on
   test. Scale alignment was therefore not the cause.
2. **Monotonic normalization cannot change this selection rule.** minmax/rank/zscore
   preserve the ordering, so they selected byte-identical boundaries. This closes
   the "values on different scales favour one signal" concern mechanically: the
   interface is common, but normalization is not an experimental factor here.
3. **No evidence that A0's scorer is merely suboptimal.** The non-monotonic hamming
   scorer improved fingerprint from -0.1351 to -0.1003 but left it significantly
   negative, and left repetition unchanged. Fingerprint did not win under any
   common scorer tested.
4. **Signal × Scorer interaction exists only when the ranking direction is
   reversed.** Selecting the *largest* discontinuity flips repetition from +0.0260
   to -0.1843; this is worse than fingerprint rank_max (-0.1470). The production
   direction (minimum discontinuity) is the correct one for both signals.
5. Change-pattern breakdown: 807/810 validation and 938/945 test pairs are
   `modify`, with repetition ΔG +0.0261/+0.0205 on that class. The benefit is
   spread over essentially the whole dataset, not a tiny category. However the
   classifier yields only `modify`/`rename` on real history, so concentration in
   `repeat`/insert/delete remains **unmeasured** — a data gap for B1-E.2.

## B1-E.2: one-shot confirmation on 50 independent repositories

A preregistered, repository-disjoint set (`docs/TEST4_DATASET.md`) was evaluated
once with frozen settings: 50 upstream repos across source, web, infra, audio,
document, image, font, compressed, high-entropy and repetitive categories,
1491 version pairs. Repo-cluster bootstrap, 2000 resamples, seed 0x42493131.

| id | signal + scorer | G_data | ΔG vs A0 | repo 95% CI |
|:---|:---|---:|---:|:---|
| S0 | production fingerprint | 0.6150 | — | — |
| **S1** | **repetition + raw** | **0.6520** | **+0.0382** | **[+0.0296,+0.0477]** |
| S2 | fingerprint + raw | 0.3736 | -0.1138 | [-0.1333,-0.0947] |
| S3 | repetition + minmax | 0.6520 | +0.0382 | [+0.0296,+0.0477] |
| S5 | repetition + hamming | 0.6523 | +0.0386 | [+0.0299,+0.0482] |
| S7 | repetition + rank_max | 0.3058 | -0.1567 | [-0.1780,-0.1361] |

The ranking from validation and the earlier test set is reproduced on a fully
independent set: repetition wins under every monotone scorer, the fingerprint
continuity scorer loses under every scorer, and reversing the direction is
worst. G_storage is +0.0100, chunk match rate 0.6504 vs 0.5930, resync 0.3870 vs
0.3622, and repo-level ΔG is positive in 42/50 repos. Cost is 1.19x
ns/candidate, which is unoptimized on-the-fly feature recomputation.

This is the third split in which the same ordering holds (+0.0260 validation,
+0.0205 test, +0.0382 test4), so the repetition signal is the only B1 feature
with consistent boundary-selection value.

**Adopted and frozen.** Repetition continuity (window 256, raw scorer) is the
production selection rule (`Selection::Repetition`), and `algorithm_version`
is 2. `learned_weights` and `attention_module` remain false. The consolidated
record, including the A0/F2 specification difference, bootstrap conditions,
the criterion-4 exception and the `CDC_SELECTION` rollback path, is
`docs/B1_FREEZE.md`.

## Attention output range (B2 design)

Each head output is restricted to `0..=255` before integration. This prevents a
single feature from dominating and makes head-to-head comparison meaningful.
Integration methods to be tested as independent variables: mean, weighted
mean, max, agreement-based selection, and disagreement-based correction. These
must not be mixed with head-count experiments.

## Candidate-set invariance (required)

Attention changes must not change the candidate set. The experiment fixes
`multiscale_candidates(...)` output and varies only the scoring/integration of
those candidates. Otherwise improvement cannot be attributed to scoring rather
than generation. The frozen baseline and its bootstrap CIs remain the
reference point.

## Normalization experiments (B1 continuation)

Feature transforms are compared individually before any attention layer is
introduced. The aim is to measure how much information each feature retains and
how well it discriminates between nearby candidates.

| experiment | change | purpose |
|:---|:---|:---|
| N0 | current values | baseline |
| N1 | entropy linear normalization | use full range |
| N2 | repetition log compression | reduce low-value concentration |
| N3 | change_density inverse | test meaning direction |
| N4 | change_density log compression | reduce high-value concentration |
| N5 | prefix_suffix recompute | remove saturation / collapse |
| N6 | rolling_fingerprint unchanged | control |
| N7 | integrate only validated transforms | combined evaluation |

First candidates: N5 (prefix_suffix recompute) and N3/N4 (change_density),
because their distribution problems are clearest. Entropy and repetition are
adjusted afterwards.

Selection-bias rule: normalization parameters are chosen using validation only;
the independent test repositories are used once for final confirmation and are
never used to fit a transform table. Quantile tables, if used at all, must be
built on the validation subset and frozen before test evaluation.

## Experiment grouping

| group | variable | purpose |
|:---|:---|:---|
| A0 | none | immutable baseline |
| F1–F5 | one feature at a time | effect of each feature |
| H1–H4 | head count/composition | attention capacity |
| M1–M5 | integration method | effect of combining heads |
| S1–S3 | scale policy | fixed vs adaptive |
| C1 | only validated components | combined performance |

Do not combine all groups at once. A component is integrated only after its
individual effect is measured. Research A (data expansion) and research B
(capacity expansion) stay separate: capacity is measured on the frozen
dataset, then any winner is revalidated on expanded data.
