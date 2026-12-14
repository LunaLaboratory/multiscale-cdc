# B1-A.1: where repetition selection helps and hurts

- Status: exploratory analysis (hypothesis generation), not adoption evidence
- Data: the frozen test4 set (50 independent repos, 1491 pairs), archived on G:
- Settings: the frozen B1 configuration; selection compared is S0 (A0 fingerprint)
  vs S1 (repetition, raw scorer)
- Instrumentation: `feature-ablation` now emits `config_ids` and `by_pair`
  (repo, change kind, mean entropy, mean repetition, per-config G_data)

test4 is already frozen and consumed. This analysis may suggest new designs, but
none of its findings can be used as confirmation; any candidate must be tested on
fresh data.

The run reproduced the frozen aggregate exactly (A0 0.6150, F2 0.6520,
ΔG +0.0382 [+0.0296,+0.0477]), which also validates the restored environment
after the workspace migration.

## 1. The advantage is a net of large wins and losses, not a uniform shift

| statistic | value |
|:---|---:|
| pairs better under F2 | 500 |
| pairs unchanged | 756 |
| pairs worse under F2 | 235 |
| sum of gains (better pairs) | +83.767 |
| sum of losses (worse pairs) | -26.810 |
| net over all pairs | +56.957 (mean +0.0382) |
| mean gain among winners | +0.168 |
| mean loss among losers | -0.114 |

The median ΔG is 0. The aggregate gain is driven by a minority of pairs with
large effects. A rule that looks better on average can still destroy reuse on
15.8% of pairs, so the tails matter more than the mean.

## 2. Coarse feature levels do not explain the outcome

Pair-level correlations with ΔG:

| variable | pearson | spearman |
|:---|---:|---:|
| mean entropy | +0.071 | +0.026 |
| mean repetition | -0.032 | +0.015 |

Entropy and repetition are themselves nearly uncorrelated across pairs
(+0.024). Neither the average entropy nor the average repetition of a pair
predicts whether F2 wins. The failure is not "high-entropy data" or "low
repetition data" in a simple sense.

## 3. Band summaries

ΔG by entropy band (mean over the pair's candidates):

| entropy | pairs | mean ΔG | worse |
|:---|---:|---:|---:|
| [0,64) | 131 | -0.002 | 2 |
| [64,128) | 34 | +0.078 | 4 |
| [128,192) | 1326 | +0.041 | 229 |
| [192,256) | 0 | — | — |

ΔG by repetition band:

| repetition | pairs | mean ΔG | worse |
|:---|---:|---:|---:|
| [0,2) | 656 | +0.040 | 66 |
| [2,8) | 715 | +0.041 | 139 |
| [8,32) | 113 | +0.010 | 27 |
| [32,128) | 7 | +0.046 | 3 |

The gain is roughly flat across repetition levels. Very low entropy
(`< 64`) is the one band with no benefit, consistent with both algorithms
already performing well (mean G_data 0.013: almost no reuse either way).

## 4. Shape of the failures

Of 1491 pairs:

- 86 pairs move from no reuse under A0 (G ≤ 0.05) to clear reuse under F2
  (G > 0.05).
- 17 pairs move the opposite way: A0 reuses (G > 0.05) but F2 collapses to
  almost none.
- 691 pairs reuse under both, 697 under neither.

Worst examples (repo, mean entropy, mean repetition, G_A0 → G_F2):
grafana (151, 2.8) 0.686 → 0.000; otp (144, 17.8) 0.646 → 0.039;
angular (144, 3.6) 0.597 → 0.000; ocaml (151, 7.3) 0.591 → 0.000;
rails (155, 3.6) 0.563 → 0.000.

Best examples: Nim (145, 4.9) 0.000 → 0.733; libwebp (133, 7.6)
0.000 → 0.679; perl5 (145, 2.2) 0.000 → 0.667; remix (148, 1.4)
0.000 → 0.661.

The two tails look symmetric in feature space; what differs is the outcome for
a given pair, not a visible feature level.

## 5. Working hypotheses (not confirmed)

1. **Boundary cascade.** A single different boundary shifts every later chunk
   boundary inside a file. If the first divergence is early, reuse can collapse
   from high to zero. This would explain the bimodal 0-or-high pattern and why
   mean feature levels do not predict it.
2. **Alignment versus natural runs.** Repetition continuity tends to place
   boundaries at ends of long runs, which are natural content positions but not
   necessarily positions that coincide with old chunk boundaries; fingerprint
   continuity may by chance align better with old boundaries on some files.
   Both rules are content-only, so this is a statistical alignment effect, not
   old-data access.
3. **Noise in low-repetition data.** Where repetition is near zero on both
   sides of a candidate, the score is dominated by small integer differences
   (quantization), so the rule may be arbitrarily choosing among candidates.
   The [0,64) entropy band showing no benefit is consistent with this, but the
   repetition bands do not show it directly.

## 6. Candidate designs for B1-A.2 (to be evaluated on new data)

1. **Fingerprint tie-break / guard.** Use repetition only when its score is
   decisive (for example when the best score is well below the pool median), and
   otherwise fall back to fingerprint. This targets the 235 loss pairs while
   keeping the 86 wins.
2. **Agreement rule.** Select the candidate where both signals agree, or the
   fingerprint candidate when the two rules disagree strongly.
3. **Cascade limit.** Prefer candidates close to the previous boundary, or
   penalize large deviations from the A0 choice, to limit downstream shift.
4. **Repetition at multiple half-widths** (for example 64, 256, 1024) as a
   robustness check on the score, not as extra features to sum.

These are design options only. B1-E stays frozen; F2 remains production until a
replacement is confirmed on fresh data.

## 7. What is still missing

- A direct measurement of the cascade hypothesis (first divergence offset and
  reuse loss after it) per pair.
- Old-version-aware diagnostics: the production score does not read the old
  version, but a diagnostic may, to explain failures without changing the rule.
- New independent repositories, because test4 cannot confirm anything.
