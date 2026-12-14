# Phase 3: Adaptive / Active Learning CDC (design proposal)

Status: **design hypothesis, not an implemented result.** No weights or final
score are fixed. Phase 3 is a separate research track after Phase 2-A.

## Motivation

Phase 2-A showed that a fixed BPE merge model trained in advance:

- changes most Rabin boundaries (BCR 93.94–97.42%),
- loses reuse and resync coverage on held-out data,
- and gains only ~0.5 pt storage reduction.

The next hypothesis is not "train BPE better." It is:

> While processing data, evaluate merge candidates; if the model is uncertain
> or validation performance degrades, request additional evidence, suppress
> the merge, or roll back the model.

## Evidence from Phase 2-A

- BCR against Rabin is 93.94% (dedup) / 97.30–97.42% (history) for Rabin+BPE.
- Storage improves by only ~0.5 pt, while reuse and resync fall.
- Fragmentation rate is only ~2.5%, but **44.7% of old units are lost**.
- Standalone BPE (fixed micro-base) does fragment (31.4% units / 24.5% bytes),
  but its boundary structure is not content-defined.

Therefore an online method must distinguish **unit loss** from **unit
splitting**. A rollback or update policy that only watches fragmentation would
miss the dominant failure mode.

## Terminology

These are different mechanisms and must not be conflated:

- **Online learning**: update the model as data arrives.
- **Active learning**: choose which unlabeled example or candidate is most
  informative to evaluate next.
- **Prequential evaluation**: record the model's prediction before each update,
  then update and compare. This measures generalization more honestly than
  training accuracy.

Phase 3 combines all three, but each needs independent measurement.

## Candidate utility (hypothesis)

For a merge candidate `m = (A, B)`:

```text
U(m) = G_hat_d(m) - lambda_s * L_s(m) - lambda_c * C(m) - lambda_o * O(m)
```

| Term | Meaning |
|---|---|
| `G_hat_d` | estimated storage-reduction gain |
| `L_s` | boundary-stability / reuse loss |
| `C` | merge processing cost |
| `O` | model complexity / overfit penalty |
| `lambda_*` | optional coefficients (not fixed) |

Frequency is only a feature for estimating `G_hat_d`; it is not the value of a
merge by itself.

### Stability loss

```text
L_s(m) = gamma_1 * L_reuse
       + gamma_2 * L_resync
       + gamma_3 * L_fragment
       + gamma_4 * L_unit
```

| Term | Measured loss |
|---|---|
| `L_reuse` | bytes that could not be reused |
| `L_resync` | failure/distance to resynchronize |
| `L_fragment` | reuse potential lost to unit splitting |
| `L_unit` | old merge units not detected in the new version |

`L_fragment` uses fragmentation rate/severity; `L_unit` uses the lost-unit
share. They overlap in information. **Do not add them blindly**; record all
four separately, measure correlation, then decide whether to combine them.
`lost` means "not detected by the evaluator", not "content disappeared":
relocation, partial changes, and search limitations can all produce a miss.

### Complexity penalty

```text
O(m) = a * log(1 + n_m) + b * K_m
```

- `n_m`: training occurrences of the candidate
- `K_m`: complexity added to the model
- This is an initial hypothesis; frequency alone is not evidence of overfit.

## Active-learning score (hypothesis)

```text
A(m) = (sigma_m * P_m) / Q_m
```

- `sigma_m`: uncertainty of the estimated merge effect
- `P_m`: estimated improvement potential
- `Q_m`: cost of additional evaluation

`A(m)` chooses **what to investigate next**. `U(m)` decides whether to **adopt**
a merge. They must remain separate.

## Anti-overfit controls

1. **Minimum evidence**
   ```text
   n_m >= n_min
   ```
   Do not adopt candidates with too few observations.

2. **Generalization gap**
   ```text
   G_overfit = max(0, G_train - G_validation)
   O'(m) = O(m) + mu * G_overfit
   ```
   This requires a validation split separate from training.

3. **Prequential evaluation**
   - Before each update, score the current model on the next validation
     example.
   - Then update.
   - Record the before/after score and whether the update was accepted.
   - The final test set is never used for updates or model selection.

## Model drift

Track recent vs historical validation performance:

```text
D_t = |G_recent - G_historical|
```

- A spike can indicate a new data format, a stale merge rule, or category
  overfit.
- Drift must be separated from measurement noise. Use repeated observations
  and confidence intervals before triggering an update or rollback.
- The current 3-A signal uses real version-pair reuse, split into recent and
  historical pairs. It is more meaningful than file-set dedup, but still needs
  repeated observations/confidence intervals before acting as a drift alarm.

## Safety and determinism

- Version every model update and store the version in the output manifest.
- Compare before/after validation performance before accepting an update.
- Roll back to the previous model on a configured degradation.
- Keep train / validation / test separated **by repository**, not only by file.
- Do not let input order silently change stored chunk boundaries: either fix
  the model version used for a stored file or record the version with it.
- Run repeated orderings to measure order sensitivity.

## Architecture

```text
input stream
  -> candidate boundaries / merge candidates (Rabin or Gear)
  -> active-learning selection A(m)
  -> merge evaluation U(m)
  -> adopt / reject / defer
  -> update model version
  -> prequential validation + rollback check
  -> next input
```

## Phase 3 stages

| Stage | Content | Status |
|---|---|---|
| 3-A | Online update and versioning infrastructure | **implemented**; change-pair validation, bootstrap LCB gate, rollback, drift; repo-level split pending |
| 3-B | Candidate uncertainty | design |
| 3-C | Overfit control | design |
| 3-D | Dynamic merge / boundary update | design |
| 3-E | Comparison | future |

## Measurement-first policy

Do not implement `U(m)` as a single weighted objective yet. First measure each
term separately on a frozen validation corpus:

- estimated vs actual storage gain,
- reuse loss,
- resync loss,
- fragmentation rate/severity,
- update cost,
- model complexity,
- train–validation gap.

Only after these are shown to be measurable and stable should weights be
selected, and only on validation data.

## Implemented 3-A infrastructure

`journal.rs` provides deterministic model snapshots (BLAKE3 hash), update
events, prequential records, validation gating, and rollback events.
`phase3.rs` runs a minimal online loop:

1. train an initial BPE model on the first training batch,
2. evaluate the current model on real version pairs (recent/historical by pair
   id),
3. train a candidate on the expanded training set,
4. compute per-pair reuse deltas and a bootstrap 2.5% lower bound (`LCB`),
5. accept only if `LCB > min_improvement` **and** resync/fragmentation/unit-loss
   do not exceed their allowed degradation,
6. record update / rollback and repeat.

The validation signal is now **change-pair reuse**, not file-set dedup. It also
carries resync coverage, fragmentation rate, and unit-loss rate. This removes
the earlier failure where a validation set of unique files produced score 0
regardless of chunk quality.

Smoke run (16 MiB Git subset, 151 training files, 200 validation pairs, 4
steps):

- 1 snapshot, 3 rejected updates / rollbacks,
- step 1: ΔG = -0.0063, LCB = -0.0157, Δresync = 0.0000,
  Δfragmentation = +0.0003, Δunit-loss = +0.0522,
- steps 2–3 also rejected (LCB negative, unit-loss increase +0.0875).

This is a meaningful 3-A gate demonstration: unlike the earlier file-dedup
signal, the change-pair validation rejects updates that degrade reuse and unit
loss. It is still a single-repository smoke test and not a research result.

Validation pairs come from the same repository in this smoke run. Repo-level
train/validation/test separation is required before the result can be
interpreted as generalization.

Phase 2-A infrastructure reused:

- BPE model training and application,
- real adjacent-version reuse/resync,
- BCR (Jaccard boundary change),
- fragmentation rate/severity/MF and unit loss,
- train/eval split by file id,
- deterministic corpus fingerprints and Git HEAD.

Phase 3-A is implemented: journal, prequential loop, change-pair validation,
bootstrap LCB gate, per-metric degradation limits, rollback, drift, repo-level
train/validation/test separation, and a held-out final evaluation.
Candidate uncertainty, positive control, and active selection remain unfinished.

## Open questions

1. What exactly is a "candidate" in an online stream: a Rabin unit pair, a
   region between anchors, or a byte n-gram?
2. How should `sigma_m` be estimated without a second model?
3. What validation signal is stable enough for rollback: reuse, resync, or a
   combination?
4. How quickly can the model adapt without changing boundaries of previously
   stored files?
5. What is the minimum evidence (`n_min`) before a merge is allowed?
6. How do we prevent repository-level leakage in a streaming setting?

## Next

1. Finish independent-repository evaluation of Phase 2-A.
2. Implement 3-A only: a deterministic model journal and prequential loop with
   a fixed candidate generator.
3. Add uncertainty/active selection (3-B) after the journal is trustworthy.
4. Keep WordPiece and MDL as independent comparison tracks (Phase 2-B/C).


## Canonical notation (sign conventions and metric identity)

The four stability quantities are recorded as losses; smaller is always better:

| quantity | definition | meaning |
|:---|:---|:---|
| `L_reuse` | `1 - G_data` | loss of old-data reuse |
| `L_resync` | `1 - R_resync` | loss of resynchronization performance |
| `L_fragment` | `fragmentation.rate()` | splitting of old chunks |
| `L_unit` | `lost / units` | old merge units not detected by the evaluator, **not** content loss |

The gate, in loss notation:

```
LCB_2.5%(?G_data) > ?
?L_resync        <= ?_r
?L_fragment      <= ?_f
?L_unit          <= ?_u
```

The implementation currently stores resync **coverage**, not a loss, and checks
`?R_resync >= -max_resync_drop`. This is algebraically the same as
`?L_resync <= ?_r` with `?_r = max_resync_drop`, so only the reporting notation
is canonicalized; no gate behavior changes. Likewise `?L_reuse = -?G_data`, so
the reuse clause is `LCB(?L_reuse) < -?`.

`G_data` and `G_storage` are distinct. The legacy `G_d` used by
`evaluate::dedup_gain` is computed from metadata-inclusive stored bytes, hence
`G_d` corresponds to `G_storage`, **not** `G_data`. New reports avoid a bare
`G_d`. `L_s = ? ?_i L_i` stays a future consolidation candidate: normalization
and weights are not introduced, and correlated losses would otherwise be
double-counted.

Bootstrap targets differ by construction: pair bootstrap estimates the mean
difference over change pairs, path bootstrap accounts for adjacent-version
dependence within one file, and repository-cluster bootstrap estimates
between-repository generalization. Independent-repo claims should rely on the
repository cluster result, with the pair result reported alongside because a
small repo count makes cluster intervals unstable. Drift remains
`D_t = |G_recent - G_historical|`; the SE-normalized variant is deferred because
a simple SE denominator ignores pair dependence.

Role separation is fixed as: `A(m) = ?_m P_m / Q_m` for investigation priority,
`Gate(m) ? {0,1}` for adoption eligibility (the four clauses above), and
`U(m) = ?_d - ?_s L_s - ?_c C - ?_o O` for adoption value among eligible
candidates. Weights, normalization, complexity and overhead penalties are
undefined until 3-B. No new loss functions are introduced for Byte-level BPE;
existing metrics must first prove sufficient.

## Repository-level split and bootstrap provenance

`phase3` now accepts repeatable `--validation-git-repo` and `--test-git-repo`.
Whole repositories are assigned to splits; a repository cannot appear in both
validation and test. Version pairs inherit their repository, path, and coarse
category. The test repositories are evaluated once, after every model decision,
and never enter the gate.

The journal records bootstrap provenance: seed, resample count, CI construction,
pair count, unique path count, repository count, pair extraction method, and the
duplicate-version policy. Three lower bounds are reported per step:

- `LCB pair`: resample individual pairs (current gate default),
- `LCB repo`: resample whole repositories,
- `LCB path`: resample whole file paths, grouping adjacent versions.

The gate can be switched between pair and repo bootstraps with `--gate-bootstrap`.
Both are reported first; changing the default awaits a stability comparison.

`G_data` names the data-only reuse used by the gate. `G_storage` is recorded as
unmeasured rather than estimated, because metadata accounting is not implemented.

## Independent-repository smoke (5 validation / 4 test repos)

Validation repos: ripgrep, bat, prometheus, django, redis. Test repos: starail,
metro, nekomakura.space, rail-id. Training corpus: 151 files from `main`.
300 validation pairs / 184 unique paths / 5 repos; 240 held-out test pairs.

- Held-out `G_data` = 0.4406, resync coverage = 0.0708,
  fragmentation = 0.0000, unit loss = 0.5989, `G_storage` unmeasured.
- Per-test-repo `G_data`: metro 0.595, starail 0.426, nekomakura.space 0,
  rail-id 0. Per-category: source 0.452 (210 pairs), structured 0 (19),
  other 0 (11).
- Candidate rule counts grew 69 -> 106 -> 124 -> 128, yet every reuse, resync,
  fragmentation, and unit-loss delta was **exactly zero**. All three updates
  were rejected only because the LCB was 0, not because degradation was detected.

This is a negative result about the candidate generator, not about the gate:
BPE rules learned from one repository do not change chunk boundaries on other
repositories. The learned symbols appear corpus-specific. Consequently the
current gate cannot yet be evaluated for either "reject degradation" or
"accept true improvement" on independent repos. A positive control (a candidate
known to improve validation metrics) and a transferable candidate generator are
required before interpreting any independent-repo gate decision.

## 3-A.1: rule-application diagnostics (Phase 3-A.1)

The candidate generator is instrumented with three deliberately separate
signals per step:

- `applicable_rule_ratio`: rules that fired at least once / total rules,
- `matched_pair_ratio`: pairs where at least one rule fired / total pairs,
- `changed_boundary_ratio`: symmetric-difference of chunk-end offsets versus a
  rule-free base chunker / the larger boundary-set size.

Per-repository and per-category ratios are also recorded. Rule usage is counted
by `BpeChunker::rule_usage`, which walks the same merge sequence as `split`.
The rule-free baseline shares the base micro-chunker and chunk config, so a
nonzero `changed_boundary_ratio` isolates the effect of learned rules.

Contrast (same config, max_rules=128, 4 steps, 200/300 validation pairs):

| validation source | applicable rules | matched pairs | changed boundaries | ?G |
|:---|---:|---:|---:|---:|
| training repo (`main`) | 0.066 -> 0.113 -> 0.109 | 0.245 -> 0.285 -> 0.285 | 0.089 -> 0.144 -> 0.144 | -0.0063 |
| 5 independent repos | 0.000 | 0.000 | 0.000 | 0.0000 |

This confirms the suspected cause from the previous smoke: initial symbols are
BLAKE3 prefixes of exact micro-chunk contents, so a learned rule requires byte
identical content in both halves. Unseen repositories produce different hashes,
and **no rule ever applies**. The earlier zero deltas were not "rules applied
but boundaries unchanged"; they were "rules never applied at all".

This is a property of the symbol design, not a gate defect and not a general
limitation of BPE. The three tracks below remain separate:

- **A. Content-based BPE** (current): exact-content reuse, useful within a
  repository, not expected to generalize.
- **B. Byte-level BPE** (next): 256 byte values as initial symbols, so common
  byte patterns can transfer to unseen repositories.
- **C. Feature-based BPE**: micro-chunk features (size class, entropy, prefix or
  suffix fingerprint, runs, repetition) as symbols.

3-A.2 implements track B as an independent candidate generator. A hybrid that
combines content, byte, and feature tracks is deferred until each is measured
alone, so attribution stays clear. 3-B remains on hold.

## 3-A.2: Byte-level BPE track

`byte_bpe.rs` is an independent candidate generator. Initial symbols are the
256 byte values (`0x00..0xFF`), assigned per file, so no pair crosses a file
boundary. Training selects the most frequent adjacent pair
(`m* = argmax f(a,b)`) and records, without weighting: occurrence frequency,
number of training files, number of training repositories, and number of
categories containing the pair. A sampled byte budget keeps rule-count sweeps
comparable and bounded.

Learned rules do **not** become chunks. They produce boundary candidates; the
chunker chooses the candidate nearest the target size within `[min, max]`,
falling back to `max` when no candidate exists. A rule-free chunker with the
same policy is the baseline for boundary-change diagnostics.

The `bytebpe` command sweeps rule counts (default 32, 64, 128, 256, 512, 1024)
and evaluates validation and test repositories separately. It also evaluates
Content-based BPE, Rabin, and FastCDC on the same pairs, and records training
and evaluation milliseconds. Rule applicability and boundary-change rate are
reported separately from reuse/resync/fragmentation/unit-loss, because a rule
firing does not imply a boundary move and neither implies better CDC.

Comparison is Pareto-based. No weighted total score is introduced, and no new
loss function is created for this track: existing metrics must first prove
sufficient. Feature-based BPE (3-A.3) follows after these results are read.

## 3-A.2 result: applicability is not quality

First run was degenerate: `min=32 KiB` with files capped at 64 KiB made every
pair a single chunk, so no boundary could move even though byte rules fired.
The comparable run used `min=4 KiB, avg=8 KiB, max=64 KiB`, files up to 128 KiB,
five training repos, five validation repos, and four held-out test repos. The
training byte budget is spread evenly across files; after that fix, 143 of 256
rules were seen in all five training repos (previous run had all 256 from a
single file).

| generator | rules | G_data (val/test) | resync (val/test) | fragmentation (val) | unit loss (val) | applicable | changed boundaries |
|:---|---:|---:|---:|---:|---:|---:|---:|
| byte-bpe | 32 | 0.285 / 0.505 | 0.033 / 0.000 | 0.343 | 0.307 | 1.000 | 0.664 |
| byte-bpe | 256 | 0.286 / 0.505 | 0.033 / 0.000 | 0.341 | 0.307 | 0.926 | 1.050 |
| content-bpe | 128 | 0.691 / 0.648 | 0.393 / 0.233 | 0.026 | 0.248 | n/a | n/a |
| rabin | 0 | 0.604 / 0.590 | 0.427 / 0.225 | 0.000 | 0.350 | n/a | n/a |
| fastcdc | 0 | 0.621 / 0.628 | 0.453 / 0.258 | 0.023 | 0.333 | n/a | n/a |

Byte-level rules **do** fire on independent repositories (matched pairs ~1.0,
applicable rules 0.90?1.00) and **do** move boundaries (0.66?1.05). Yet data
reuse and resync are far below Rabin and FastCDC, and fragmentation is high.
Increasing rules from 32 to 256 raises boundary churn but leaves `G_data`
unchanged. This is the cleanest available evidence for the distinction the
design called for: rule applicability and CDC quality are separate problems.

Caveats: `changed_boundary_ratio` is a symmetric-difference count divided by
the larger boundary set, so it may exceed 1. `applicable = 0.0000` for
content-bpe and the non-BPE baselines in this report means **not measured**,
not "zero rules". The byte-level boundary-selection policy (choose the nearest
learned candidate within min/max) is the prime suspect; the rules themselves
generalize in the narrow sense that they apply to unseen bytes.

Conclusion: keep Byte-level BPE as a negative result, do not adopt it, and do
not add a new loss function to explain it. Move to 3-A.3 Feature-based BPE,
where symbols encode micro-chunk properties rather than exact bytes or exact
content.

## 3-A.3 result: feature tracks stay below the baselines

Three independent tracks were evaluated with the same repo split, byte budget,
determinism and budget-per-file policy as 3-A.2. Config: `min=4 KiB, avg=8 KiB,
max=64 KiB`, 8 MiB training budget, 150 validation / 120 test pairs.

| track | rules | symbols | collision | applicable | changed boundaries | G_data (val/test) | resync (val/test) | frag (val) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| structural | 32 | 2109 | 0.724 | 0.250 | 0.024 | 0.260 / 0.215 | 0.020 / 0.000 | 0.368 |
| structural | 256 | 2109 | 0.724 | 0.066 | 0.027 | 0.260 / 0.215 | 0.020 / 0.000 | 0.368 |
| statistical | 32 | 62 | 0.992 | 0.906 | 0.988 | 0.259 / 0.215 | 0.020 / 0.000 | 0.366 |
| statistical | 256 | 62 | 0.992 | 0.613 | 1.120 | 0.255 / 0.214 | 0.013 / 0.000 | 0.363 |
| rolling | 32 | 7027 | 0.080 | 0.000 | 0.000 | 0.261 / 0.215 | 0.020 / 0.000 | 0.366 |
| rabin | - | - | - | - | - | 0.604 / 0.400 | 0.427 / 0.267 | 0.000 |
| fastcdc | - | - | - | - | - | 0.621 / 0.416 | 0.453 / 0.317 | 0.023 |

The rule-free feature chunker already sits at `G_data = 0.261 / 0.215`, far
below Rabin and FastCDC. Feature-symbol transitions do not provide
content-defined boundaries: most unit ends come from fixed micro-blocks, so
the chunker behaves close to fixed-size chunking. Rules then either almost
never apply (rolling: 7027 symbol kinds, collision 0.08, applicability 0) or
apply broadly but churn boundaries (statistical: collision 0.99, changed
boundary ratio ~1.0) without improving reuse. Structural sits in between with
very low applicability.

This closes the three independent BPE tracks as negative results. The shared
problem is now specific: the boundary candidate representation, not the merge
rule itself. Content-based fails to apply, Byte-level applies but moves
boundaries poorly, and Feature-based either cannot apply or loses the
content-defined property entirely. A hybrid is not justified by these data;
it would combine three mechanisms that each fail a different prerequisite.

No new loss functions were introduced, and `U(m)` / active selection remain
undefined. 3-B stays on hold.

## Boundary-candidate phase: multi-scale fingerprint and transition detection

BPE is set aside for this phase. `candidates.rs` generates candidate offsets
directly from input bytes; `CandidateChunker` only selects the candidate
nearest the target size within `[min, max]`. There are no rules, no training,
and no merging. Generators are evaluated **alone** first, as requested, so a
later learning layer can be judged against the candidate generator itself.

Two generators were compared on the same 5 validation / 4 test repos with
`min=4 KiB, avg=8 KiB, max=64 KiB` and files up to 128 KiB:

| generator | G_data (val/test) | resync (val/test) | frag (val/test) | unit loss (val/test) | density | gap p50 | positional bias |
|:---|---:|---:|---:|---:|---:|---:|---:|
| multiscale | 0.631 / 0.338 | 0.340 / 0.225 | 0.054 / 0.082 | 0.303 / 0.541 | 0.0011 | 655 | 0.405 |
| transition | 0.284 / 0.184 | 0.033 / 0.008 | 0.328 / 0.180 | 0.309 / 0.542 | 0.00035 | 2033 | 0.287 |
| rabin | 0.604 / 0.374 | 0.427 / 0.283 | 0.000 / 0.000 | 0.350 / 0.537 | n/a | n/a | n/a |
| fastcdc | 0.621 / 0.396 | 0.453 / 0.342 | 0.023 / 0.010 | 0.333 / 0.551 | n/a | n/a | n/a |

Multi-scale fingerprints are the first non-BPE candidate generator to approach
the classic baselines without any learning: it has the highest validation
`G_data` (0.631) and the lowest validation unit loss (0.303). It does **not**
dominate: test `G_data` (0.338) is below Rabin (0.374) and FastCDC (0.396),
resync is lower on both splits, and fragmentation is nonzero (0.054 / 0.082).
Candidates are dense relative to the target (median gap 655 bytes for an 8 KiB
target) and show a positional bias of about 0.41.

Content-transition detection remains weak (G_data 0.284 / 0.184, fragmentation
0.328), with sparse candidates (median gap ~2033 bytes). Its failures resemble
3-A.3: thresholded feature changes either fire too rarely or are badly placed.

Interpretation: the failure of 3-A.3 was indeed upstream of merging. A
candidate generator with input-anchored, multi-scale fingerprints already gets
close to Rabin/FastCDC with no learning at all. The next questions are whether
candidate density/bias can be tuned to close the test gap, and only after that
whether a learning or hierarchical layer adds value. Hierarchical candidates
(C) stay deferred until A/B candidate placement is understood. No new loss
function was introduced; `G_data`, `G_storage`, resync, fragmentation and
unit-loss definitions are unchanged.

## Multi-scale parameter sweep: window, modulus, selection

The four experimental axes were separated. Window sets
`16,64,256`, `32,128`, `8,32,128,512`; modulus factors `1,2,4` (larger means
sparser candidates); selection policies `nearest`, `before`, `after`,
`fingerprint`. Each configuration was evaluated on validation and test pairs
without learning. Candidate placement and post-selection boundary placement
are reported as separate distributions.

Configurations were chosen by **validation only**; test results below are a
held-out confirmation. The validation-best configuration was
`windows=8,32,128,512 / modulus x2 / fingerprint`:

| metric | chosen config (val/test) | rabin (val/test) | fastcdc (val/test) |
|:---|---:|---:|---:|
| G_data | 0.699 / 0.423 | 0.604 / 0.366 | 0.621 / 0.381 |
| resync | 0.407 / 0.308 | 0.427 / 0.325 | 0.453 / 0.375 |
| fragmentation | 0.003 / 0.012 | 0.000 / 0.000 | 0.023 / 0.010 |
| unit loss | 0.290 / 0.532 | 0.350 / 0.533 | 0.333 / 0.552 |

The earlier validation-only advantage has now generalized: test `G_data` rose
from 0.338 to 0.423, above both baselines. Another configuration
(`16,64,256 / x2 / before`) reached the highest test reuse (0.436) with
validation 0.666, so it is a nearby Pareto alternative rather than a selected
winner. The comparison remains Pareto-based; no weighted score and no new loss
function were introduced.

Two mechanisms explain the gain. First, modulus factors 2?4 reduce candidate
median gaps from 655 bytes to roughly 1300?1657 bytes; x1 is too dense and
its boundary choice becomes unstable. Second, selection policy matters more
than candidate density: `after` is consistently the worst (test reuse as low
as 0.24?0.29), while `before` and `fingerprint` keep selected median gaps near
6.5?7.2 KiB, close to the 8 KiB target. Candidate positional bias stays around
0.4?0.55 and selected boundary bias around 0.86?0.89, so bias is **not** the
main driver of the improvement; alignment between selection policy and target
spacing is.

This closes the parameter-search step recommended for A/B. Hierarchical
candidate generation (C) and any learning layer remain deferred until this
candidate generator is tested at additional chunk sizes and repository sets.

## 3-A.4-1/2: robustness across chunk sizes and unseen repositories

A **fresh final-evaluation repository set** was reserved before this round:
`git`, `ImageMagick`, `json`, `elasticsearch`, `kafka`. None of these appeared
in the earlier training, validation, or test sets. The validation-selected
configuration (`windows=8,32,128,512`, modulus x2, `fingerprint`) was applied
unchanged at four chunk sizes. `fingerprint` results (validation/test):

| min/avg/max | multiscale G_data | rabin G_data | fastcdc G_data | multiscale resync | rabin / fastcdc resync |
|:---|---:|---:|---:|---:|---:|
| 2 KiB / 4 KiB / 32 KiB | 0.694 / 0.638 | 0.566 / 0.598 | 0.603 / 0.601 | 0.478 / 0.517 | 0.511 / 0.583; 0.422 / 0.417 |
| 4 KiB / 8 KiB / 64 KiB | 0.526 / 0.495 | 0.440 / 0.452 | 0.460 / 0.481 | 0.322 / 0.317 | 0.400 / 0.467; 0.356 / 0.433 |
| 8 KiB / 16 KiB / 128 KiB | 0.413 / 0.420 | 0.259 / 0.259 | 0.330 / 0.408 | 0.211 / 0.267 | 0.211 / 0.217; 0.278 / 0.300 |
| 16 KiB / 32 KiB / 256 KiB | 0.193 / 0.240 | 0.175 / 0.162 | 0.223 / 0.076 | 0.089 / 0.133 | 0.089 / 0.133; 0.144 / 0.117 |

On repositories never used before, multiscale has the highest `G_data` at
**every** chunk size on both splits. Resync remains at or below Rabin and is
generally below FastCDC; fragmentation is small (0.000?0.018) and unit loss is
usually the best or tied. This is a materially stronger claim than the earlier
test result: the advantage is not tied to one repository set or one chunk
size.

`before` was also run at every size and was consistently worse than
`fingerprint`, so the selection-policy finding also reproduces on new repos.

Caveat: this fresh set is now also "seen". Further design changes must not keep
tuning against it; a third, untouched set should be reserved for any final
claim.

## 3-A.4-3: selection diagnostics

For the original repo set with the fixed candidate generator, four additional
measurements were recorded per pair: distance of selected ends from each
chunk's own `start + avg` target, mean normalized trailing-window fingerprint
of selected ends, boundary-set disagreement between `before` and `fingerprint`,
and normalized boundary shift between old and new versions.

| metric | before (val/test) | fingerprint (val/test) |
|:---|---:|---:|
| G_data | 0.634 / 0.377 | 0.699 / 0.405 |
| fragmentation | 0.071 / 0.039 | 0.003 / 0.013 |
| target distance (bytes) | 2367 / 2121 | 2945 / 2551 |
| mean selected fingerprint | 0.540 / 0.463 | 0.523 / 0.471 |
| before/fingerprint disagreement | 0.676 / 0.568 | 0.676 / 0.568 |
| old/new boundary shift | 0.018 / 0.024 | 0.018 / 0.032 |

The two policies select **different boundaries more than half the time**, yet
`fingerprint` is better on reuse and fragmentation. It is not simply closer to
the target ? its mean target distance is actually larger ? and the mean
fingerprint value is similar. The advantage therefore appears to come from the
local continuity criterion picking *different* candidate positions with better
content alignment, not from position bias or a shifted fingerprint
distribution. This supports the earlier hypothesis but does not yet prove the
mechanism; a controlled experiment with fixed candidate positions and varied
scoring is still needed.

No new loss function was introduced. Hierarchical generation (C) and any
learning layer remain deferred; `U(m)` and active selection are still undefined.

## 3-A.5: selection mechanism control and paired bootstrap

### Fixed-candidate selection control

The candidate set was held fixed (windows `8,32,128,512`, modulus x2) and only
the selection evaluation function was changed. All pairs came from the same
validation and test repositories.

| id | selection | G_data (val/test) | fragmentation (val/test) | resync (val/test) |
|:---|:---|---:|---:|---:|
| S0 | nearest | 0.636 / 0.339 | 0.040 / 0.054 | 0.340 / 0.258 |
| S1 | before | 0.634 / 0.377 | 0.071 / 0.039 | 0.353 / 0.233 |
| S2 | fingerprint | 0.699 / 0.405 | 0.003 / 0.013 | 0.407 / 0.292 |
| S3 | shuffled (position-only hash) | 0.271 / 0.141 | 0.309 / 0.149 | 0.067 / 0.083 |
| S4 | inverse continuity | 0.681 / 0.437 | 0.012 / 0.006 | 0.413 / 0.342 |
| S5 | fingerprint + distance | 0.672 / 0.388 | 0.022 / 0.020 | 0.407 / 0.317 |

S3 is decisive: replacing content-derived scores with a deterministic
position-only hash, while keeping the exact same candidate positions, collapses
reuse from 0.699 to 0.271 on validation and from 0.405 to 0.141 on test. The
fingerprint scoring therefore carries real content information; the apparent
gain is not an artifact of candidate positions or of the score distribution.

S4 is also informative: inverting the continuity preference still outperforms
distance-only policies (0.681 / 0.437). So it is not the *sign* of local
continuity that matters, but the fact that content-derived scores discriminate
among nearby candidates. The precise mechanism remains a hypothesis.

Configuration was not chosen from test: S2 is the validation-best among the
fingerprint family; S4 is a close Pareto alternative that happens to have the
best test reuse.

### Paired bootstrap

`bootstrap` computes `?G = G_multiscale - G_fastcdc` **per version pair** before
resampling, so the pairing is preserved. Percentile 2.5%/97.5% intervals were
computed with 160 resamples and seed 42 for pair, path, and repo units.

Original repo set:

| split | estimator | ?G | 95% interval |
|:---|:---|---:|:---|
| validation | pair / path / repo | +0.0414 | [+0.018,+0.067] / [+0.001,+0.077] / [+0.004,+0.071] |
| test | pair / path / repo | +0.0312 | [+0.004,+0.054] / [+0.004,+0.074] / [+0.018,+0.053] |

All intervals are above zero, including the repository-cluster interval.

Fresh repo set (reserved for final evaluation):

| split | estimator | ?G | 95% interval |
|:---|:---|---:|:---|
| validation | pair / path / repo | +0.0362 | [-0.003,+0.073] / [-0.006,+0.068] / [-0.008,+0.074] |
| test | pair / path / repo | -0.0187 | [-0.051,+0.014] / [-0.061,+0.012] / [-0.040,+0.002] |

This is an important correction to the earlier pointwise reading: on the fresh
repositories the point estimate is positive for validation but negative for
test, and every interval crosses zero. The repo bootstrap has only 3 and 2
clusters there, so its interval is not stable. The honest claim is therefore:
multiscale has a statistically supported advantage over FastCDC on the original
repo set, but that advantage is **not yet established** on the fresh set.
More independent repositories are required before a general claim, especially
for repo-cluster inference.

No new loss function was introduced. Hierarchical generation, learning layers,
and 3-B remain deferred.

## Relative-fingerprint selection control

To test whether the advantage comes from the *relative* structure of
fingerprint values among nearby candidates (rather than the absolute local
continuity score), two additional policies were added with the candidate set
fixed: `median` (choose the candidate whose continuity score is closest to the
median of the nearby pool) and `outlier` (choose the farthest from that median).

| selection | G_data (val/test) | fragmentation (val/test) | resync (val/test) |
|:---|---:|---:|---:|
| fingerprint | 0.699 / 0.397 | 0.003 / 0.010 | 0.407 / 0.258 |
| inverse | 0.681 / 0.416 | 0.012 / 0.006 | 0.413 / 0.292 |
| median | 0.664 / 0.365 | 0.024 / 0.031 | 0.367 / 0.275 |
| outlier | 0.660 / 0.378 | 0.013 / 0.010 | 0.393 / 0.267 |
| shuffled | 0.271 / 0.140 | 0.309 / 0.138 | 0.067 / 0.075 |

Relative-to-median policies are clearly worse than the absolute continuity
score in both signs, while the shuffled control still collapses. Therefore the
useful information is the **absolute content-derived continuity score at a
candidate**, not the candidate's rank or distance from the local median. This
narrows the mechanism hypothesis, though it does not yet identify which part
of the score (prefix/suffix hash agreement, local transition, or distribution
over the window) carries the signal.

## 3-A.6: independent-repository generalization test

A new final-evaluation set of **27 independent repositories** was cloned from
GitHub (`E:\cdc-lab-final`), stratified across eight domains: programming
languages, databases, compression, media, operating systems, scientific
computing, networking, and documents. Repositories used in earlier
training/validation/test/robustness rounds were excluded; four candidates that
failed to clone were dropped. Each repository yielded 30 version pairs under
the fixed extraction limits. Forks of the same codebase were not treated as
independent samples.

The algorithm configuration was frozen before evaluation: windows
`8,32,128,512`, modulus x2, `fingerprint` selection, `min=4 KiB, avg=8 KiB,
max=64 KiB`, fixed fingerprint computation and evaluator, with Rabin/FastCDC
under the same chunk bounds. Repositories were split deterministically into 18
validation and 9 test repositories; no tuning was performed on this set.

Paired bootstrap (`?G = G_multiscale - G_fastcdc`, 160 resamples, seed 42):

| split | estimator | clusters | ?G | 95% interval |
|:---|:---|---:|---:|:---|
| validation | pair / path / repo | 540 / 433 / 18 | +0.0363 | [+0.022,+0.051] / [+0.018,+0.053] / [+0.013,+0.055] |
| test | pair / path / repo | 270 / 232 / 9 | +0.0252 | [+0.003,+0.043] / [+0.003,+0.052] / [+0.003,+0.046] |

All six intervals are above zero. Unlike the earlier 2?3 repository subset,
the repository-cluster interval is now supported by 18 and 9 clusters. This is
the first statistically supported statement that the advantage generalizes to
repositories not used in selection.

Per-domain `G_data` (multiscale vs FastCDC, validation side): compression
0.632/0.611, databases 0.633/0.586, documents 0.499/0.463, languages
0.598/0.529, media 0.631/0.526, networking 0.604/0.584, operating systems
0.574/0.529, scientific 0.621/0.565. The reuse advantage appears in **all eight
domains**, while resync coverage remains lower in all of them. Fragmentation is
usually lower or equal, and unit loss is generally better. The consistent
trade-off is now well characterized: better storage reuse, weaker
resynchronization.

These 27 repositories must now be considered "seen" even though they were not
used for tuning. Any future algorithm change based on their results requires
moving them to development validation and reserving a new test set.

## 3-A.7: why resync is weak

The 27 repositories from 3-A.6 were moved to development validation. A fresh
set of 12 repositories (`E:\cdc-lab-test3`: cargo, tools, typeshed, hbase,
brotli, commons-compress, libvips, haproxy, httpd, pdfbox, commons-math,
tinygo) was reserved for this diagnosis. The algorithm configuration was kept
identical to the frozen control. Three diagnostic quantities were added; they
are **not** a new composite score:

- boundary displacement: distance from each unmatched new boundary to the
  nearest old boundary,
- sustained resync delay: bytes from first divergence until three consecutive
  chunks match again,
- boundary density change: new/old boundary count in an 8 KiB window around
  the divergence.

`min=4k, avg=8k, max=64k`, fixed windows/modulus/selection. Results
(validation / test):

| algorithm | G_data | disp mean | disp p95 | delay (all) | delay (resynced) | sustained ratio | density change |
|:---|---:|---:|---:|---:|---:|---:|---:|
| multiscale | 0.605 / 0.556 | 519 / 672 | 887 / 934 | 3360 / 2814 | 22124 / 22510 | 0.152 / 0.125 | 0.989 / 0.985 |
| rabin | 0.498 / 0.465 | 557 / 650 | 854 / 963 | 3244 / 2882 | 28255 / 29644 | 0.115 / 0.097 | 0.998 / 1.017 |
| fastcdc | 0.554 / 0.524 | 494 / 541 | 774 / 719 | 3489 / 2898 | 26170 / 26084 | 0.133 / 0.111 | 0.998 / 0.999 |

The results separate three plausible causes. Multiscale's boundaries move more
than FastCDC's (validation p95 887 vs 774; test 672 vs 541 mean), and its
boundary density changes slightly more. But it does **not** resume later:
unconditional delay is comparable or smaller than FastCDC (3360 vs 3489
validation; 2814 vs 2898 test), and among pairs that achieve sustained resync
the delay is actually shorter (22124 vs 26170; 22510 vs 26084). Its sustained
resync ratio is also higher than FastCDC's (0.152 vs 0.133; 0.125 vs 0.111).

Therefore the lower standard resync coverage is not caused by a longer wait
after divergence. It is caused by **fewer chunk hashes matching after a
change**: different boundary placement makes the new chunks different byte
ranges, so the evaluator finds fewer identical chunks. The standard resync
metric is hash-match based, so it conflates boundary displacement with true
resynchronization ability. This is a measurement-level finding and explains
why the trade-off with `G_data` was hard to remove by timing adjustments.

Note: the `resync` column in `resync.md` is the diagnostic "any matching chunk
after the first" criterion, not the standard `R_resync`; it is intentionally
reported separately from the sustained-resync quantities.

No algorithm change was made in this phase, so the 12 new repositories remain
available as test for a later controlled change. No new loss function was
introduced; hierarchical generation, learning layers, and 3-B stay deferred.

## 3-A.8: boundary alignment analysis

Three additional diagnostics were measured without changing the algorithm, on
the same 27 development-validation and 12 test repositories.

- boundary offset distribution: signed `new_end - old_end` for order-aligned
  boundaries (direction and bias),
- consecutive displacement: absolute change of the signed offset between
  adjacent boundaries, plus the fraction of adjacent offsets that keep the sign
  and grow (accumulation),
- hash mismatch attribution: mismatched new bytes classified as "boundary
  shift only" when the bytes at the same offsets were unchanged, otherwise
  "content change".

| metric (validation / test) | multiscale | rabin | fastcdc |
|:---|---:|---:|---:|
| signed offset mean | 74 / 70 | 110 / 74 | 54 / 309 |
| absolute offset mean | 581 / 697 | 663 / 849 | 469 / 501 |
| consecutive change | 293 / 351 | 401 / 427 | 243 / 229 |
| accumulation ratio | 0.086 / 0.059 | 0.080 / 0.065 | 0.092 / 0.064 |
| mismatch-bytes from boundary shift only | 0.012 / 0.013 | 0.000 | 0.000 |

Boundary offsets show a small positive bias and a magnitude between Rabin and
FastCDC. Consecutive displacement does not accumulate more than in the
baselines: the accumulation ratio is essentially the same for all three. The
hypothesis that boundaries drift progressively is therefore not supported.

The mismatch attribution is the important correction. Under a strict test ?
the mismatched chunk's bytes at the same offsets must be byte-identical to the
old version ? only **1.2?1.3%** of mismatched bytes are explained by boundary
shift alone; Rabin and FastCDC show 0%. Almost every mismatched chunk contains
bytes that actually differ at those offsets. The earlier claim that lower
resync coverage is mainly caused by unchanged bytes being re-cut at different
boundaries is therefore **only weakly supported** by this measurement.

The remaining explanation is narrower: multiscale places boundaries differently
around *modified* regions, so more chunks overlap changed bytes and fewer chunk
hashes match. That is still a boundary-placement effect, but it acts through
which chunks contain the change, not through misalignment of unchanged bytes.
A finer attribution that distinguishes "same boundary, different content" from
"different boundary, different content" is needed to settle this completely.

No algorithm change was made, so the 12 test repositories remain valid for a
later controlled change. No new loss function was introduced; hierarchical
generation, learning layers, and 3-B stay deferred.

## 3-A.9: A/B/C/D attribution and boundary-vs-content control

Four diagnostics were added under the frozen control (no algorithm change,
same 27 development-validation and 12 test repositories):

- `changed_byte_ratio`: fraction of new bytes that differ bytewise,
- `changed_chunk_count`: number of new chunks touching a changed byte,
- `boundary_overlap`: best byte-range overlap of each new chunk with an old
  chunk,
- `reuse_loss_near_change`: one minus the reuse ratio among chunks touching
  changed bytes.

Mismatched bytes are also classified into four strict categories: A (same
boundary, unchanged content), B (same boundary, changed content), C (different
boundary, unchanged content), and D (different boundary, changed content).

| metric (validation / test) | multiscale | rabin | fastcdc |
|:---|---:|---:|---:|
| A | 0.161 / 0.121 | 0.134 / 0.097 | 0.151 / 0.122 |
| B | 0.080 / 0.062 | 0.088 / 0.067 | 0.084 / 0.065 |
| C | 0.006 / 0.004 | 0.002 / 0.000 | 0.002 / 0.000 |
| D | 0.754 / 0.813 | 0.775 / 0.836 | 0.762 / 0.813 |
| changed bytes | 0.526 / 0.553 | 0.526 / 0.553 | 0.526 / 0.553 |
| changed chunks | 2.6 / 2.3 | 2.2 / 2.0 | 2.5 / 2.2 |
| boundary overlap | 0.944 / 0.932 | 0.950 / 0.942 | 0.948 / 0.939 |
| reuse loss near change | 0.787 / 0.833 | 0.838 / 0.866 | 0.816 / 0.845 |

Class C ? boundary changed while content stayed identical ? is at most 0.6% of
bytes, confirming 3-A.8. Class D dominates: almost every byte that matters is
in a chunk whose boundary moved *and* whose bytes changed. Multiscale touches
slightly more chunks around a change and has slightly lower boundary overlap,
but its reuse loss near a change is actually the lowest of the three, so a
simple "boundaries hurt reuse near changes" claim is not supported either.

### Controlled comparison

`cdc-lab control` isolates the two effects on the same pairs:

| scenario | validation reuse | test reuse |
|:---|---:|---:|
| combined (real change, multiscale boundaries) | 0.605 | 0.556 |
| content-only (real change, fixed boundaries) | 0.296 | 0.244 |
| boundary-only (identical content, fixed vs multiscale boundaries) | 0.041 | 0.070 |

Content change alone with fixed boundaries destroys far more reuse than the
combined CDC case. Boundary scheme alone on identical content shares almost no
chunk hashes across schemes, but that is largely by construction: fixed-size
and content-defined chunk sets have different length/offset distributions, so
cross-scheme hash overlap is naturally low and this number should not be read
as "boundary change destroys reuse".

Taken together, the data support a narrower statement than originally hoped:
reuse is dominated by whether content changed, CDC boundaries recover a large
part of it, and residual resync differences are not explained by cumulative
drift, by re-cutting unchanged bytes, or by a simple boundary-overlap loss.
The remaining mechanism is still unidentified. No algorithm change was made,
so the 12 test repositories stay valid. No new loss function was introduced;
hierarchical generation, learning, and 3-B remain deferred.

## 3-A.10: validity of the resync metric

Three recovery distances were measured from the same first divergence, with no
algorithm change and the frozen control config. Byte recovery is defined as the
distance until exact-reuse bytes (or bytes with >=50% overlap) reach half of the
pair's reusable bytes; it is deliberately kept separate from a composite score.

| metric (validation / test) | multiscale | rabin | fastcdc |
|:---|---:|---:|---:|
| boundary resync distance | 78 / 147 | 53 / 111 | 101 / 149 |
| chunk reuse distance (all pairs) | 7057 / 5892 | 9306 / 7377 | 9550 / 7292 |
| chunk reuse distance (recovered pairs only) | 18204 / 19459 | 24238 / 23712 | 21546 / 20671 |
| byte reuse recovery, exact | 12930 / 9747 | 13671 / 10320 | 14321 / 10814 |
| byte reuse recovery, partial | 11192 / 9861 | 10947 / 8623 | 10669 / 9778 |
| boundary recovered but reuse not | 0.000 | 0.000 | 0.000 |
| reuse recovered but boundary not | 0.379 / 0.292 | 0.378 / 0.300 | 0.433 / 0.342 |

The unconditional chunk-reuse distance looked much smaller for multiscale, but
that was an artifact: pairs with no recovered chunk contribute zero. Among
pairs that actually recovered, multiscale's distance is comparable to or
shorter than the baselines (18204 vs 21546/24238 validation; 19459 vs
20671/23712 test). So the difference is **whether** a matching chunk is found
at all, not how far away it is when found.

No pair in any algorithm had boundary alignment recover while chunk reuse did
not. The converse happens in 29?43% of pairs, and somewhat less often for
multiscale than for FastCDC. Boundary sequence agreement is therefore a
stricter event than reuse recovery in these data; they are related but not the
same quantity. The standard resync coverage metric measures the former, while
`G_data` measures actual byte reuse. Reading a lower coverage as lower actual
resynchronization ability is not justified by these measurements.

This closes the metric-validity question raised after 3-A.9. The algorithm was
not changed, the 12 test repositories remain available, and no new loss
function was introduced. Hierarchical generation, learning, and 3-B stay
deferred.

## Practical evaluation and 3-A series conclusion

The `final` command evaluates the frozen Multi-scale configuration without an
algorithm change, on 27 development-validation and 12 held-out test
repositories. `G_storage` includes chunk data, unique-chunk records (36 bytes)
and file references (36 bytes), relative to a fixed-size baseline. Recovery
probability and conditional recovery distance are reported as separate
quantities; non-recovered pairs are not assigned a zero distance in the
conditional column.

| metric (validation / test) | multiscale | rabin | fastcdc |
|:---|---:|---:|---:|
| G_data | 0.605 / 0.556 | 0.498 / 0.465 | 0.554 / 0.524 |
| G_storage | +0.082 / +0.081 | +0.056 / +0.069 | +0.071 / +0.080 |
| recovery probability | 0.388 / 0.303 | 0.384 / 0.311 | 0.443 / 0.353 |
| conditional recovery distance | 18204 / 19459 | 24238 / 23712 | 21546 / 20671 |
| throughput MiB/s | 17.6 / 19.7 | 22.8 / 25.3 | 48.8 / 53.7 |

Multi-scale leads both `G_data` and `G_storage`. Its recovery probability is
lower than FastCDC's, but conditional recovery distance is shorter. Throughput
is the clear cost: roughly 2.7x slower than FastCDC and about 23% slower than
Rabin, because multiple fingerprint windows are evaluated per position. The
process-wide peak working set (~472 MiB) cannot be attributed to one algorithm
in this harness, so per-algorithm memory remains unmeasured; it is recorded as
a reference only.

### General finding to keep in the research notes

> Boundary sequence synchronization and data reuse recovery are distinct
> events. Boundary synchronization is a stricter condition and is not a
> reliable standalone proxy for practical chunk reuse recovery.

### 3-A series status

The BPE tracks (content, byte, feature) are negative results. Multi-scale
candidate generation with fingerprint selection is supported by paired
bootstrap on 27 independent repositories and by practical `G_data`/`G_storage`
evaluation. Boundary drift, re-cutting of unchanged bytes, and simple overlap
loss are not supported as explanations of the resync gap. Recovery probability
and conditional recovery distance must remain separate. No new loss function
or weighted score was introduced; hierarchical generation, learning layers and
3-B remain deferred. The next work is evaluation of the current algorithm as a
practical CDC (throughput optimisation, metadata accounting), not another
boundary-generation mechanism.

## Phase P1/P2: first profiling and an exact optimization attempt

The `profile` command decomposes processing time into per-window fingerprint
generation, candidate selection, chunk-list construction, BLAKE3 hashing, dedup
lookup and metadata accounting. Same 22.6 MiB / 810 pairs as the validation
evaluation.

| stage (ms) | multiscale | rabin | fastcdc |
|:---|---:|---:|---:|
| candidates / chunking | 189 | 144 | 23 |
| selection | 9 | ? | ? |
| chunk construction | 0 | 0 | 0 |
| BLAKE3 hash | 74 | 76 | 73 |
| dedup lookup | 2 | 1 | 1 |
| metadata | 0 | 0 | 0 |
| total | 274 | 221 | 97 |

Per-window fingerprint cost is nearly uniform: 47.5 / 46.0 / 46.1 / 46.4 ms for
windows 8 / 32 / 128 / 512. Candidate generation is 69% of multiscale time;
BLAKE3 hashing (~74 ms) is common to all three algorithms and is not a
multiscale-specific cost. FastCDC is fast because its chunk-point search costs
only 23 ms.

An exact optimization was attempted: compute all four rolling fingerprints in
one byte scan instead of four separate scans, with `Vec` sorting/deduplication
instead of `BTreeSet`. A unit test verifies bit-for-bit identical candidate sets
for lengths 0, 9, 64, 513, 4096 and 20,000 bytes, and CLI evaluation reproduces
exactly the same `G_data`, `G_storage`, recovery and boundary numbers. However
the single-pass path measured **287.9 ms versus 189.1 ms** for the per-window
union ? it is slower, so the original path was restored. This is a negative
result for this particular optimization, not evidence against exact
optimization in general: the bottleneck is the per-position arithmetic over
four states and the candidate set operations, not the number of byte scans.

Because both paths are exact, the existing 27+12 repository evaluation remains
valid. No boundary or scoring behaviour changed. Next P2 candidates should be
measured before adoption; SIMD or lazy evaluation of candidate scores must be
checked against this same profile.

## P2 fine-grained candidate-generation profile

`microprofile` repeats each stage 9 times and reports median/p95. All paths are
asserted to produce the same candidate set on every iteration. Input: 22.6 MiB /
810 pairs / 4 windows.

| stage | median ms | p95 ms | share of full path |
|:---|---:|---:|---:|
| rolling fingerprint update only | 121.8 | 126.8 | ~68% |
| candidate condition + push (net) | 85.9 | 93.0 | ~48%* |
| union via BTreeSet | 1.9 | 2.8 | ~1% |
| union via Vec sort/dedup | 0.4 | 0.5 | <1% |
| full generation path | 179.3 | 185.3 | 100% |

*The condition stage is measured as the increment over the rolling-only loop,
so its share is not directly additive with the rolling stage.

This explains the earlier negative result. Candidate-set storage and dedup
costs 1?2 ms, about 1% of the generation path; replacing `BTreeSet` with a
sorted `Vec` cannot meaningfully help. The cost is concentrated in two places:
the rolling arithmetic (two 64-bit multiplies per byte per window) and the
`hash % modulus` division plus candidate push at every position (~90M
positions across four windows).

Implications for the next exact optimizations:
1. Replace the runtime-constant modulo with an exact fast-division (magic
   multiply) implementation, verified against `%` on random inputs. This keeps
   the candidate set identical.
2. Reduce the rolling update arithmetic, possibly with SIMD across independent
   byte streams or by precomputing more of the outgoing-term product.
3. Do not spend further effort on candidate-set data structures; the measured
   upper bound is ~2 ms.

SIMD across *positions* is not directly possible for a rolling fingerprint
because each position depends on the previous hash; it would require multiple
independent fingerprint streams. No behavioural change was made, so the
27+12 repository evaluation remains valid. No new loss function, no new
mechanism; 3-B remains deferred.

## P2-1: exact constant-division optimization

`FastMod` replaces `hash % modulus == 0` with a precomputed exact test:
powers of two use a bitmask; other divisors use `ceil(2^64 / divisor)` and a
128-bit multiply followed by a 64-bit shift, then `value - quotient*divisor ==
0`. Verification covered 0, 1, `u64::MAX`, `divisor-1`, `divisor`,
`divisor+1`, 2000 random u64 values for each of 18 divisors, both debug and
release tests, and a per-iteration assertion that fastmod candidates equal the
hardware-remainder candidates on real repository data. All matched.

Repeated microprofile (9 iterations, median/p95, ms):

| stage | hardware | fastmod |
|:---|---:|---:|
| remainder only | 217.3 / 220.6 | 147.2 / 147.8 |
| condition + push (net) | 102.9 / 126.7 | 28.2 / 31.5 |

So the remainder and its push account for roughly 75 ms of the earlier 85.9 ms
increment, and fastmod removes about 70?75 ms of it. The candidate-generation
path now uses `FastMod`. Final evaluation on 27+12 repositories reproduces
**exactly** the same `G_data` (0.605/0.556), `G_storage` (+0.082/+0.081),
recovery probability (0.388/0.303) and conditional recovery distance
(18204/19459), confirming bit-for-bit identical boundaries at CLI level.
Throughput moved from 17.6/19.7 to 19.6/20.5 MiB/s in a single comparison run;
stage-level medians are the more reliable evidence, and no repeated-run
median/p95 of full throughput was collected for this particular change.

Note on method: generated assembly was not inspected. The improvement is
asserted by measured stage timings and exact-output equality, not by an
assembly-level argument. The compiler does not fold a runtime divisor into a
magic multiply, which is why the manual precomputation helps.

Because output is unchanged, the 3-A evaluation remains reusable. Next exact
targets are the rolling arithmetic (independent streams / SIMD) and the
remaining comparison/branch cost; candidate-set data structures remain low
priority (~1?2 ms).

## P2-2: rolling arithmetic and the current baseline

With FastMod integrated, the candidate-generation full path measured
167.3 ms median (21 iterations, p95 317.0 ms) on the same 22.6 MiB / 810-pair
validation set. This is the new baseline; the earlier 189.1 ms figure came from
a different run with 9 iterations and should not be compared directly without
the matching invocation.

A 21-iteration decomposition gave: rolling update 162.1 ms, fastmod condition
and push 23.5 ms net (full condition loop 193.1 ms), BTreeSet union 2.3 ms,
Vec sort union 0.5 ms. Fastmod remainder alone measured 169.6 ms versus 255.2 ms
for hardware division in the same run.

An exact variant that separates warm-up and steady loops (removing the
per-byte `index >= width` check) was added and verified against the standard
loop on widths 1, 8, 32 and 128. It measured 182.5 ms median versus 193.1 ms
for the current fastmod full condition loop, but its p95 was worse (269.5 vs
241.9 ms) and the run was noisy (several stages had p95 above 250 ms due to
system load). It is therefore listed as pending in `OPTIMIZATION_LEDGER.md`
rather than adopted.

The remaining genuine target is the rolling arithmetic itself: each byte and
window requires a multiply-add, a subtraction of the outgoing byte times
`PRIME^width`, and one fastmod test. Independent streams (separate passes,
which is the current arrangement) were already faster than interleaving all
four states in one loop. SIMD would require multiple independent fingerprint
streams; adopting it must be checked bit-for-bit and with median/p95 repeated
timings. No new CDC mechanism, no new loss function, and 3-B remains deferred.

## P2-3: interleaved benchmark and rejection of the alternatives

`cdc-lab bench` runs candidate-generation variants in alternating order with
2 warm-up and 11 measured rounds, asserts identical candidate sets, and records
median, p95 and MAD together with environment provenance (OS, arch, CPU,
rustc, profile, input BLAKE3 digest).

Environment: Windows / x86_64, AMD64 Family 25 Model 120 Stepping 0, rustc
1.98.1, release. Input digest `187ad0d1...6ce`.

| variant | median ms | p95 ms | MAD ms |
|:---|---:|---:|---:|
| current (BTreeSet per window + FastMod) | 174.9 | 244.1 | 17.7 |
| independent per-window Vec streams | 224.3 | 375.0 | 32.8 |
| unrolled warm-up/steady loops | 235.0 | 315.2 | 55.4 |

The current path wins on median, p95 and MAD. Both alternatives are therefore
rejected in `OPTIMIZATION_LEDGER.md`, resolving the earlier pending status of
the unrolled variant: its apparent median advantage was an artefact of a noisier
run, not a real improvement when variants are compared within one invocation.

This also answers the earlier question about data structures: independent Vec
streams plus BTreeSet union are slower than the current per-window BTreeSet
generation, so neither the union structure nor the warm-up split is worth
changing. The remaining target is the rolling arithmetic itself, and SIMD would
need multiple independent fingerprint streams; such a change must be verified
bit-for-bit and with the same interleaved benchmark before adoption.

No algorithm behaviour changed, so the 27+12 repository evaluation is still
valid. Generated assembly has still not been inspected; all decisions are based
on measured statistics and exact-output verification. No new loss function, no
new CDC mechanism, 3-B remains deferred.

## P2-4: rolling-only benchmark and SIMD feasibility

`bench --mode rolling` measures the fingerprint update without candidate
generation, condition checks or BTreeSet, in the same interleaved order with
the same input digest and 2 warm-up / 11 measured rounds.

| variant | median ms | p95 ms | MAD ms |
|:---|---:|---:|---:|
| rolling per-window (current arrangement) | 149.1 | 198.0 | 10.1 |
| interleaved four rolling states | 233.2 | 284.0 | 9.2 |

Checksums are identical, so this is an exact comparison. The interleaved form
is ~56% slower: advancing four dependent rolling states in one byte scan creates
enough dependency and register pressure to outweigh any loop-overhead saving.
This is the same reason the earlier interleaved candidate-generation path was
slow, now isolated to the arithmetic itself.

Implication for SIMD: vectorising across the four windows of one position is
not promising. A useful SIMD experiment must instead process several
*independent fingerprint streams* (several byte positions or several files)
in parallel, and must be compared against the 149.1 ms per-window rolling
baseline and the 174.9 ms generation baseline with bit-for-bit candidate
verification. SIMD is not adopted by default; it must beat those baselines in
the interleaved bench.

The ledger now records the scope of each optimization (arithmetic, rolling,
candidate generation, union, full path, end-to-end), median/p95/MAD,
environment, input digest and adoption reason. No algorithm behaviour changed,
so the 27+12 evaluation remains valid. Generated assembly is still uninspected;
decisions rest on measured statistics and exact-output checks. No new loss
function or CDC mechanism; 3-B remains deferred.

## P2-5-A: independent-stream scaling of rolling updates

`cdc-lab streambench` partitions whole files into 1, 2, 4 and 8 independent
streams and compares sequential processing against `std::thread` execution.
Only the rolling update is measured; checksums are asserted equal across all
configurations. Same input digest as previous benchmarks, 2 warm-up + 11
measured rounds, interleaved order.

| streams | mode | median ms | p95 ms | MAD ms | throughput MiB/s | speedup |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | sequential | 212.5 | 257.1 | 33.6 | 101.4 | 1.00x |
| 1 | threads | 248.7 | 480.8 | 42.1 | 86.6 | 0.85x |
| 2 | sequential | 210.4 | 294.3 | 17.6 | 102.4 | 1.01x |
| 2 | threads | 240.2 | 402.2 | 43.7 | 89.7 | 0.88x |
| 4 | sequential | 190.9 | 274.7 | 24.9 | 112.8 | 1.11x |
| 4 | threads | 429.5 | 556.3 | 44.0 | 50.2 | 0.49x |
| 8 | sequential | 223.8 | 327.3 | 47.7 | 96.3 | 0.95x |
| 8 | threads | 550.2 | 949.6 | 84.9 | 39.1 | 0.39x |

Independent streams produce at most an ~11% median improvement at 4 streams;
p95 is worse than the single-stream baseline and 8 streams regress. Threading
is consistently slower (down to 0.39x) because the per-stream work is small
relative to thread overhead and the machine was loaded. There is no evidence
that partitioning the input helps enough to justify SIMD work.

Decision: do not proceed to P2-5-B (SIMD) on the current evidence. The
149.1 ms rolling and 174.9 ms generation baselines from the interleaved
`bench` remain the reference. Any future SIMD prototype must first beat these
baselines with bit-for-bit candidate verification. No algorithm behaviour
changed, so the 27+12 evaluation remains valid. No new loss function or CDC
mechanism; 3-B remains deferred.

## 3-A.1?3-A.3: real-data stratified quality evaluation

A deterministic change-pattern classifier (`change_pattern.rs`) and
`cdc-lab pattern-eval` now stratify the same frozen configuration on 27
development-validation and 12 held-out test repositories. Per-repo split is
preserved and the configuration (windows 8/32/128/512, modulus x2, fingerprint,
4k/8k/64k) is unchanged. Repeated runs of the same command reproduce the same
numbers (deterministic evaluation).

Dataset composition (1170 pairs):

- pattern: insert_delete 674, large_change 273, repeat 115, overwrite 92,
  append 16; no prepend / relocated / unchanged pairs were classified.
- category: source 905, external 211, text 53, media 1.
- largest share of pairs from one repository: 2.6%.

The repository distribution is healthy, but the **file-category distribution is
strongly biased toward source code** (~77%). Binary, archive, structured and
media behaviour is barely represented, so the current G_data advantage must be
read as a source-code-dominated result. The classifier's thresholds also mean
that "prepend", "relocated" and "unchanged" were not observed; this is a
limitation of the heuristic, not proof that such changes are absent.

Per-pattern G_data (validation, multiscale / rabin / fastcdc): append
0.377 / 0.252 / 0.422 (only 9 pairs), insert_delete 0.715 / 0.603 / 0.667,
large_change 0.369 / 0.267 / 0.312, overwrite 0.522 / 0.443 / 0.472, repeat
0.566 / 0.442 / 0.524. The multiscale advantage is largest for insert/delete
and repeat changes; the few append pairs favour FastCDC and are too few for a
claim. The column "no-resync bytes" is the share of new bytes in pairs with no
measured resync, explicitly **not** unit loss.

Next work should add non-source-heavy repositories and refine the classifier
before making broader change-type claims. No new loss function, no new CDC
mechanism, 3-B remains deferred.

## Dataset diversity and classifier validation

Eleven non-source repositories were added (structured: vega-datasets, plotly
datasets, rocksdb, leveldb, sqlite, parquet-java, commons-configuration;
archive: libarchive; media: opencv_extra; binary: noto-fonts; documents: poi),
all held out as test repositories. The frozen configuration was unchanged.

New composition (1485 pairs): source 1103 (74%), external 294 (20%), text 73
(5%), media 15 (1%). Repository max share fell to 2.0%. The source bias is
still present but reduced from 77% to 74%.

The classifier gained `Unknown` (ambiguous evidence) and `Compound` (multiple
strong signals), and `classifier-check` validates it against 9 synthetic
change types with known ground truth (12 cases each, seed 42). After fixing
signal priority (repeat and relocated take precedence over generic large-change)
and the relocated block-alignment threshold, all nine patterns reach precision
1.00 / recall 1.00. Caveat: synthetic relocated changes were block-aligned to
1024 bytes; unaligned real relocations may still be missed, and `Unknown` was
not generated as a ground-truth class.

Held-out category `G_data` (multiscale / rabin / fastcdc): source
0.593 / 0.504 / 0.560, external 0.584 / 0.405 / 0.470, text
0.470 / 0.401 / 0.325, media 0.000 / 0.000 / 0.000 (15 pairs). The multiscale
advantage therefore survives outside source code (external and text), but
media files in this set show no reuse for any algorithm, so no claim about
media can be made yet. Pattern distribution now includes compound 9 and
unchanged 5; relocated is still not observed in real pairs.

Next priority is genuinely versioned binary / media / archive data, not more
repositories of the same source-dominated kind. No new loss function, no new
CDC mechanism, 3-B remains deferred.

## Versioned non-source data and compression stratification

Nine additional repositories with real binary / font / archive / document
version histories (roboto, opensans, source-code-pro, Fira, noto-emoji,
material-design-icons, vscode, bootstrap, commons-compress) were added to the
held-out test set. `pattern-eval` now records changed-byte totals, unchanged
pairs, and a compressed/uncompressed split in addition to pattern and category
stratification. The frozen configuration was unchanged and all algorithms were
evaluated on the same pairs.

Composition: 1767 pairs, source 1219 (69%), external 396 (22%), text 95, media
45; max repository share 1.7%; total changed bytes 25,881,896. Patterns:
insert_delete 861, large_change 387, overwrite 346, repeat 122, append 22,
compound 9, unchanged 6, prepend 2; relocated still absent in real pairs.

Held-out `G_data` by category (multiscale / rabin / fastcdc): source
0.575 / 0.481 / 0.544, external 0.443 / 0.342 / 0.367, text
0.426 / 0.353 / 0.306, media 0.000 / 0.000 / 0.000. By compression:
compressed 0.416 / 0.299 / 0.365 (82 pairs), uncompressed
0.549 / 0.459 / 0.506 (863 pairs). Multiscale leads every class with nonzero
reuse, including compressed data. Media still shows no reuse for any algorithm,
so media suitability remains unmeasured rather than disproven.

This supports the narrower claim: on the current 1767-pair test set,
multiscale outperforms Rabin and FastCDC across source, external, text and
both compressed/uncompressed classes, with repo-level separation preserved.
It is not yet a universal claim: truly versioned media and archive pairs are
still scarce. No new loss function, no new CDC mechanism, 3-B deferred.

## Compression-format stratification and expanded repo bootstrap

`pattern-eval` now reports per-format classes (archive, font, image,
audio_video, document, other_compressed, uncompressed) on the same pairs. The
1767-pair held-out set actually contains only three populated format classes:
uncompressed 863, font 38, image 44. Archive, audio/video, document and other
compressed formats produced **no version pairs** in the current repositories,
so their behaviour remains unmeasured. Despite adding libarchive,
commons-compress and poi, their version histories did not yield pairs touching
archive/document file extensions under the extraction limits.

Held-out `G_data` by format (multiscale / rabin / fastcdc): uncompressed
0.549 / 0.459 / 0.506, font 0.452 / 0.325 / 0.397, image 0.000 / 0.000 / 0.000.
Font data therefore keeps the multiscale advantage and has high resync coverage
(0.711 vs 0.684/0.816). Image data shows no reuse for any algorithm, consistent
with the media observation.

Paired bootstrap against FastCDC on the expanded set (160 resamples, seed 42):
validation ?G=+0.0326 with repo-cluster CI [+0.0148,+0.0491] over 27 repos;
test ?G=+0.0170 with repo-cluster CI [+0.0022,+0.0345] over 32 repos. Pair and
path intervals are also positive on both splits. The repo-level advantage is
therefore supported with 27/32 independent clusters, not only with the earlier
smaller set.

Model capacity was deliberately not increased. All results come from the same
9-algorithm-parameter configuration (4 windows, modulus x2, selection, 3 chunk
bounds), so improvements from data diversity are not confounded with model size.
Next gaps: truly versioned archive, audio/video and document pairs, plus
non-block-aligned relocated changes. No new loss function, 3-B deferred.

## Baseline completeness: Rabin repo bootstrap

`bootstrap --baseline rabin` was added and run on the same expanded repo set
(27 validation, 32 test; 160 resamples, seed 42):

- validation: ?G=+0.0599, repo-cluster CI [+0.0416,+0.0757] (27 clusters)
- test: ?G=+0.0414, repo-cluster CI [+0.0225,+0.0600] (32 clusters)

Pair and path intervals are positive on both splits. Combined with the FastCDC
comparison ([+0.0148,+0.0491] validation, [+0.0022,+0.0345] test), the repo-level
advantage holds against both baselines. Against Rabin the margin is larger,
against FastCDC it is smaller and its test CI approaches zero; the honest
summary remains "supported", not "large established gap".

## Parameter structure and the proposed Attention Scaling series

Internal inspection confirms the current algorithm has **no learned weights
and no attention module**. The nine values are configuration knobs, not model
parameters: 4 window widths (observation scales), 1 modulus multiplier
(candidate density), 1 selection policy (categorical), and 3 chunk bounds
(min/avg/max). They are deliberately fixed across all 3-A evaluations.

Therefore "doubling attention parameters" is not yet a well-defined operation.
Before any scaling experiment the following must be specified: what constitutes
an attention parameter, how scores over candidates/features are represented,
and whether a new loss function is required (3-B remains deferred). The
proposed series is recorded as a design, not implemented:

| experiment | change | purpose |
|:---|:---|:---|
| A0 | current 9 config values | baseline |
| A1 | attention parameters x2 | capacity effect |
| A2 | attention parameters x4 | scaling effect |
| A3 | heads only | parallel feature evaluation |
| A4 | scales only | observation-scale expansion |
| A5 | features only | representational capacity |
| A6 | integrate useful axes | combined effect |

Adoption criteria: test G_data improves; repo-bootstrap CI is maintained or
improves; non-source categories hold; compressed and uncompressed do not
regress; resync and no-resync bytes do not worsen; time/memory cost is
acceptable. Report parameter count against gain to judge cost-effectiveness.

Two tracks must stay separate: **data expansion** (versioned archive, audio,
video, image metadata, unaligned relocated) and **capacity expansion** (A0?A6).
Measure capacity on the fixed dataset/model split first, then re-validate any
winner on expanded data. Do not mix the two in one comparison.

## B1 extended probe: feature information content

The extended `feature-probe` measured unique values, IQR, histogram, adjacent-
candidate differences, quantization collision and pairwise correlation on 810
validation pairs. Key results: `prefix_suffix` uses only 17 of 256 values and
saturates at 255 for 37.9% of candidates; `change_density` and `prefix_suffix`
have Pearson correlation -0.982, so they largely duplicate one signal.
`rolling_fingerprint` is the only feature with 256 unique values and near-zero
collision. Entropy and repetition have high quantization collision (0.992 and
0.804) because their raw values are much finer than the 8-bit output.

This changes the B1 priority: recompute or split `prefix_suffix` first, then
choose between inverse/log-transformed `change_density` and the recomputed
feature rather than keeping both. Affine normalization for entropy/repetition
comes later. Normalization parameters are fitted on validation only; test is
held out for final confirmation. No attention layer is implemented yet.

## B1-E: feature ablation decides the attention input question

Feature ablation was run on validation (810 pairs / 27 repos) and confirmed once on
held-out test (945 pairs / 32 repos), same candidate set and chunk bounds. Production
fingerprint continuity (A0) scored G_data 0.6047 / 0.5275. Repetition-only selection
beat it by +0.0260 [+0.0146,+0.0367] on validation and +0.0205 [+0.0117,+0.0297] on
test, both repo-cluster bootstrap CIs strictly positive. Entropy alone and every
fingerprint variant were significantly worse; multi-window fingerprint degraded
monotonically (w32 -0.1249, w32+128 -0.1380, all three -0.1524), replicated on test.

The key conclusion: independent information across scales (fingerprint cross-window
r = 0.006/0.030) does not imply boundary-selection usefulness. Adding features was
worse than the best single feature in all cases. No attention heads were added; no new
loss or weighted score. Adopting repetition-only would be a behavioral change, so a
fresh test set is required before it can replace the production baseline; not adopted.

## B1-E.1: signal vs scorer separated

An explicit `Scorer` factor (raw, pair_minmax, pair_rank, pair_zscore, hamming_bits,
rank_max) was added to feature-ablation. Repetition beats production and fingerprint
under raw, minmax and hamming on both validation and held-out test (+0.0260/+0.0261
and +0.0205), so the gain is signal-driven, not scorer-driven. Monotonic
normalizations select byte-identical boundaries; hamming changes the ranking but
leaves fingerprint significantly negative (-0.1003). Reversing the direction
(rank_max) turns repetition into -0.1843, the only observed Signal x Scorer
interaction. No common scorer makes fingerprint win. Attention/heads unchanged.

## B1-E.2: one-shot confirmation on 50 independent repos

Preregistered repository-disjoint set (50 upstream repos, 1491 pairs) evaluated
once with frozen settings. Repetition selection: G_data 0.6520 vs production 0.6150,
dG +0.0382 with repo-cluster CI [+0.0296,+0.0477]. All fingerprint variants were
significantly negative and the reversed direction was worst, reproducing the
validation ordering a third time. G_storage +0.0100, chunk match 0.6504 vs 0.5930,
resync 0.3870 vs 0.3622, positive dG in 42/50 repos, 1.19x ns/candidate. The
minimum chunk size (5 bytes, also present in A0) is a final-chunk artifact allowed
by the chunker contract; the literal min/max criterion check is the only open
interpretation. No attention heads added; 3-B remains deferred.

## B1 adoption: repetition continuity is the production rule

Following the preregistered test4 evaluation and an explicit decision on the
criterion-4 interpretation, repetition continuity (window 256, raw scorer) is now
`Selection::Repetition` and the default at every production call site (params,
bootstrap, resync, control, recovery, final, profile, microprofile, streambench,
pattern-eval). `algorithm_version` is 2; `learned_weights` and `attention_module`
remain false. The fingerprint selection policies stay available as comparison
baselines. No attention heads were added; 3-B remains deferred.

## B1 freeze and production integration

B1 is frozen: `docs/B1_FREEZE.md` records the adopted rule (repetition continuity,
window 256, raw scorer), the A0/F2 specification difference, all three split
results with repo-cluster CIs, bootstrap conditions, the criterion-4 final-chunk
exception, the algorithm_version history, and the rollback paths. Production call
sites use `production_selection()`, which defaults to repetition and can be
overridden with `CDC_SELECTION` (for example `CDC_SELECTION=fingerprint` for A0)
without rebuilding. `cdc-lab params` reports `algorithm_version=2`,
`schema_version=1`, `learned_weights=false`, `attention_module=false`.

Next: B1-A (feature/selection architecture design). CMI is an auxiliary analysis
only. Attention/Head expansion and 3-B remain on hold.

## B1-A.2 frozen as rejected (2026-12-15)

Fingerprint guard (G1) and tie-break (G2) were evaluated on 12 new validation clusters (360 pairs) against G0 repetition-only. Both collapsed reuse (pooled G_data about 0.405 vs G0 0.670; pair-mean delta about -0.150, repo-cluster CIs entirely negative), under both pooled and pair-mean aggregation. Ties are frequent (about 86% of chunks) but fingerprint resolves them badly. G1/G2 are rejected; the 28 held-out clusters were not consumed. Production remains repetition-only; fingerprint is auxiliary information only; attention/heads and 3-B remain on hold. See B1A2_GUARD_TIEBREAK.md and B1_FREEZE.md (aggregation definitions).
