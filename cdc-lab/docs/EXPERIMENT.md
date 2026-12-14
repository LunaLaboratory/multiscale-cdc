# Phase 0/1 experiment definitions

This document fixes the definitions used by `cdc-lab` before any comparison
result is interpreted. Changing a definition requires a new report and a note
in the change log.

## 1. Scope

Implemented:

- Phase 0: deterministic corpus and mutation workloads, a shared dedup store,
  shared chunk hashing, raw boundary logs, reproducible aggregate reports.
- Phase 1: fixed-size, Rabin, Gear, and FastCDC baselines under common size
  bounds.

Not implemented:

- BPE/WordPiece/MDL merge scoring (Phase 2).
- Offline training, merge-rule database, hybrid boundary resolution.
- Streaming input, parallel chunking, real storage backends.

## 2. Corpus

### Synthetic categories

The synthetic corpus is generated deterministically from the master seed.
Each scale uses one file per category.

| Category | Content |
|---|---|
| `text` | source-like lines, repeated helper block, per-line checksums |
| `binary` | ELF-like header plus sections of random/repeated/ascending bytes |
| `structured` | repeated JSON-like records with a small user vocabulary |
| `media` | 512-byte blocks, every fourth block repeated |
| `random` | SplitMix64 random bytes |
| `low-entropy` | zero runs, byte runs, occasional random patches |
| `archive` | high-entropy bytes with an archive-like header |
| `repetitive` | one 4096-byte block repeated, one byte changed every 7 copies |

| Scale | Base corpus | Chunk bounds (`min` / `avg` / `max`) |
|---|---:|---|
| `tiny` | 8 files, 560 KiB | 4 KiB / 8 KiB / 64 KiB |
| `small` | 8 files, 6 MiB | 32 KiB / 64 KiB / 4 MiB |
| `medium` | 8 files, 40 MiB | 32 KiB / 64 KiB / 4 MiB |

`tiny` is a test preset and intentionally ignores the research minimum. The
`small` and `medium` presets use the initial research bounds from the spec
(32 KiB minimum, 4 MiB maximum).

### External corpus

`--corpus DIR` loads every regular file under `DIR` in sorted path order,
skipping dotfiles and `target/`. Files larger than `--max-file-bytes` are
skipped. `--include-git` also includes `.git` contents.

Files are classified by extension and path:

| Category | Examples |
|---|---|
| `source` | `.rs`, `.ts`, `.js`, `.py`, `.c`, `.go`, `.json`, `.toml`, `.yaml` |
| `text` | `.md`, `.rst`, `.txt` |
| `binary` | `.exe`, `.dll`, `.so`, `.o`, `.wasm`, `.class` |
| `archive` | `.zip`, `.tar`, `.gz`, `.xz`, `.zst`, `.7z`, `.jar` |
| `media` | `.png`, `.jpg`, `.mp4`, `.wav`, `.svg` |
| `git` | paths containing `/.git/` |
| `large` | otherwise unclassified files of 4 MiB or more |
| `external` | everything else |

### Git history corpus

`--git-repo DIR` loads reachable blobs from the Git object database instead of
(or in addition to) a working tree.

- Paths are recovered with `git rev-list --objects --all`.
- Selection prioritises paths with the most stored versions, then takes up to
  16 versions per path (`max_versions_per_path`), under
  `--git-max-total-bytes` and `--git-max-blobs`.
- Version order within a path is object-id order, not commit-date order.
- Historical blobs are classified by original path; unknown paths become
  `git`.
- This measures real file versions without materializing each commit.

The synthetic corpus is only a harness check. Research conclusions must come
from hold-out data that never appeared in training.

### Chunk-size sweep

`sweep` runs the full experiment once per target size. Fixed-size runs use the
target directly. CDC runs use:

```text
min = max(32 KiB, size / 4)
avg = size
max = min(4 MiB, size * 4)
```

The requested target and the observed mean chunk size are both reported. The
sweep exists to choose a defensible average size before Phase 2, not to tune
the final algorithm on the test set.

### Real adjacent-version evaluation

`history` reads old/new blobs for the same path from recent commits and
evaluates real changes instead of generated variants. Definitions:

```text
reuse              = new bytes covered by chunks whose id exists in old
resync coverage    = pairs with a matching chunk after the first non-match / pairs
mean resync        = mean distance from first non-match to the next match,
                     over pairs that resynchronized
```

- A pair is a `modify` or `rename` with both blobs non-empty, at most the
  configured per-version size, and (for modify) different blob ids.
- Additions and deletions are skipped because they have no old/new pair.
- Submodule gitlinks (mode `160000`) are skipped.
- Binary is detected by a NUL byte in either version.
- `--match-mean N` calibrates on the new versions before evaluation.

### Phase 2-A BPE tracks

`phase2` trains BPE-style merge rules on a deterministic 75/25 file split and
evaluates the held-out 25% for dedup. Initial units are fixed micro-blocks
(standalone BPE) or Rabin micro-chunks (Rabin+merge); merge scores are raw
frequency or document frequency normalized by total frequency. Min/max are
enforced without an arbitrary target-size normalizer. Details and the first
provisional result are in `PHASE2A_BPE.md`.

Merge-unit fragmentation is measured on real version pairs: old chunks are
classified as preserved (exact id), contained (inside one new chunk),
fragmented (spanning multiple new chunks), or lost. Reports include
fragmentation rate, fragmentation severity (bytes), and a provisional
`MF = sum(Fi-1) / sum(max(Fi,1))`. Unit loss is reported separately because it
is the dominant failure mode in the current Rabin+BPE prototype.

## Metric definitions and sign conventions

All four stability quantities are expressed as losses (smaller is better):

| quantity | definition | good direction |
|:---|:---|:---:|
| `L_reuse` | `1 - G_data` | small |
| `L_resync` | `1 - R_resync` (`R_resync` = resync coverage) | small |
| `L_fragment` | `fragmentation.rate()` | small |
| `L_unit` | `lost / units` (evaluator non-detection, **not** content loss) | small |

The Phase 3-A gate in canonical loss notation:

```
LCB_2.5%(?G_data) > ?
?L_resync        <= ?_r
?L_fragment      <= ?_f
?L_unit          <= ?_u
```

Implementation note: the code stores resync **coverage** and checks
`after.resync_coverage() - before.resync_coverage() >= -max_resync_drop`. This is
algebraically identical to `?L_resync <= ?_r` with `?_r = max_resync_drop`.
Likewise `L_reuse = 1 - G_data` gives `?L_reuse = -?G_data`, so the reuse clause
is `LCB(?L_reuse) < -?`. No code change is needed to adopt the loss notation;
only the reporting notation is canonicalized.

### G_data, G_storage, and legacy G_d

- `G_data = (D_original - D_unique) / D_original`: data-only reuse. This is the
  pair-level quantity used by the Phase 3-A gate.
- `G_storage = 1 - S_after / S_before`: effective storage reduction including
  chunk data, unique-chunk records, file references, and indexes.
- The existing `evaluate::dedup_gain` (historically written `G_d`) is computed
  from `metrics::total_storage_bytes = unique_bytes + unique_meta +
  reference_meta`. Therefore **legacy `G_d` corresponds to `G_storage`, not to
  `G_data`**. New reports avoid a bare `G_d` and keep the two quantities
  separate. `G_storage` is still reported as unmeasured in the Phase 3-A pair
  report because that path has no metadata accounting.

### Bootstrap targets

- Pair bootstrap: mean difference over individual change pairs.
- Path bootstrap: accounts for dependence among adjacent versions of one file.
- Repository-cluster bootstrap: between-repository generalization; the primary
  evidence for independent-repo claims, reported together with pair bootstrap
  because a small repository count makes its interval unstable.

### A(m), Gate(m), U(m)

- `A(m) = ?_m P_m / Q_m` ? investigation priority: which candidate to inspect
  first.
- `Gate(m) ? {0,1}` ? adoption eligibility: the four clauses above.
- `U(m) = ?_d - ?_s L_s - ?_c C - ?_o O` ? adoption value among eligible
  candidates. Normalization, weights, complexity and overhead penalties remain
  hypotheses until work on 3-B begins.

### Drift

`D_t = |G_recent - G_historical|` is retained. The SE-normalized variant
`D_t* = |G_recent - G_historical| / sqrt(SE_recent? + SE_historical?)` is a
future candidate only: the simple denominator is insufficient when pairs are
dependent. Recent/historical values and intervals continue to be recorded
separately.

### Phase 3-A change-pair validation

`phase3` trains an initial BPE model, then repeatedly expands the training
corpus and evaluates a candidate on real version pairs. The gate uses the
bootstrap 2.5% lower bound of per-pair reuse deltas plus limits on resync,
fragmentation, and unit-loss degradation. Model snapshots, updates,
prequential records, and rollbacks are written to `phase3.json`.

Repositories are the split unit. `--validation-git-repo` and `--test-git-repo`
assign whole repositories; a repository cannot span splits, and the test split
is evaluated once after all decisions. Pairs carry repository, path, and coarse
category labels, so results can be aggregated at repo, pair, category, and
overall levels. Bootstrap provenance (seed, iterations, CI method, pair count,
unique paths, repo count, extraction method, duplicate policy) is recorded with
the run. Pair, repository-cluster, and path-cluster lower bounds are all
reported; the gate default remains pair bootstrap until a stability comparison
is made.

`G_data` is the data-only reuse used by the gate. `G_storage` denotes
metadata-inclusive storage reduction and is reported as unmeasured until a
metadata accounting implementation exists.

An independent-repo smoke produced zero deltas for every candidate despite
growing rule counts. The 3-A.1 rule-application diagnostics isolate the cause:
`applicable_rule_ratio`, `matched_pair_ratio`, and `changed_boundary_ratio` are
all 0.000 on independent repos, versus 0.066–0.113, 0.245–0.285, and
0.089–0.144 on the training repo. Rules never apply outside the training repo,
because initial symbols are exact BLAKE3 prefixes of micro-chunk contents.
The gate therefore cannot yet distinguish degradation from improvement on
held-out repos; see `PHASE3_ACTIVE_CDC.md`.

### Mean-size calibration

`calibrate` and `run --match-mean N` measure the corpus and choose the closest
available setting.

- Fixed size is found by binary search.
- CDC candidates are powers of two plus the target, 1.5x target, 2x target,
  and the original average.
- A relative tolerance of 2% stops the search early.
- The achieved mean, p05/p50/p95, min/max, and configured bounds are written to
  `calibration.json` / `calibration.md`.
- Because CDC masks are powers of two, the achieved mean can differ from the
  target. Reports always include the achieved mean, never only the request.

## 3. Workloads

For each base file, the harness derives the following variants. Inserted and
replacement bytes are deterministic from the file id and master seed.

| Workload | Operation | Unchanged regions |
|---|---|---|
| `unchanged` | same bytes | entire file |
| `prepend` | insert `unit` bytes at offset 0 | after the insertion |
| `insert-mid` | insert `unit` bytes at the middle | before and after the insertion |
| `append` | append `unit` bytes | the original prefix |
| `delete-head` | delete from the head | the remaining suffix |
| `delete-mid` | delete from the middle | before and after the deletion |
| `delete-tail` | delete from the tail | the remaining prefix |
| `overwrite` | replace a small range in place | both sides of the patch |
| `large-change` | replace a larger range in place | both sides of the patch |
| `repeat` | base file repeated twice | both copies |
| `relocated` | identical copy as a separate input | entire file |

`unit = clamp(n / 16, 64, 65536)`. Deletions always leave at least one byte.

## 4. Deduplication store

Every algorithm uses:

- chunk ID = BLAKE3-256 of the chunk bytes,
- store key = `(chunk ID, chunk length)`,
- unique-chunk record = 36 bytes (32-byte ID + 4-byte length),
- file reference record = 36 bytes (32-byte ID + 4-byte length).

Equal-length BLAKE3 collisions are treated as identical. The 256-bit digest is
the collision guard required by the spec. No content re-verification is done.

Input order is fixed: all base files in corpus order, then all variants grouped
by base file, in workload order. Every algorithm sees the same order.

## 5. Metrics

### Storage reduction

```text
unique_meta    = unique_chunks * 36
reference_meta = input_chunks  * 36
total_storage  = unique_bytes + unique_meta + reference_meta
storage_reduction = 1 - total_storage / input_bytes
```

`input_bytes` includes base files and all generated variants. Negative values
are possible when metadata exceeds the savings.

### Reuse

```text
reuse_rate       = reused_bytes / input_bytes
chunk_match_rate = reused_chunks / input_chunks
```

`reused_*` counts chunks already present in the store.

### Chunk size distribution

The report contains count, mean, min, max, p05/p25/p50/p75/p95/p99, and the
count/rate of chunks exactly at the configured minimum or maximum. Percentiles
use the nearest-rank index `ceil(n * p / 100) - 1` on the sorted lengths.

The final chunk of an input may be below the minimum. Only the configured
maximum is a hard bound for every chunk.

### Boundary stability

For a variant, a chunk counts as reused only when both hold:

1. the chunk lies entirely inside an `unchanged` region, and
2. its chunk ID exists in the base file's chunk set.

```text
unchanged_bytes          = sum of unchanged region lengths
reused_unchanged_bytes   = sum of fully-unchanged matching chunks
lost_bytes               = unchanged_bytes - reused_unchanged_bytes
resync_distance          = first matching, fully-unchanged chunk start
                           at or after mutation_end, minus mutation_end
```

`resync_distance` is `null` when no such chunk exists. A chunk that straddles a
changed region is not counted as reused even if its bytes happen to match.

Note that `lost_bytes` includes unchanged bytes covered by chunks that cross a
mutation boundary. This is intentional: the metric measures usable unchanged
coverage, not a byte-for-byte diff.

## 6. Fairness and reproducibility

- Every algorithm uses the same corpus bytes and input order.
- The hash function, store key, metadata model, and reference accounting are
  shared.
- CDC bounds are identical across CDC baselines. The fixed-size control uses
  `avg` as its chunk size.
- Seeds, files, variants, and algorithm parameters are written to `run.json`.
- Report bodies contain no timestamps. `elapsed_ms` and throughput are
  informational and excluded from determinism checks.
- The harness is single-threaded and in-memory. Peak memory is proportional to
  the largest file plus the per-algorithm store and report.

## 7. Baseline implementation details

- **Rabin**: polynomial `0x003DA3358B4DC173`, 48-byte window, low-bit mask from
  `ceil(log2(avg))`. The rolling hash has a unit test against a naive
  polynomial recomputation.
- **Gear**: 256-entry table generated by SplitMix64 with seed
  `0x123456789ABCDEF0`; `h = (h << 1) + table[byte]`.
- **FastCDC**: same Gear table; masks use `avg_bits + 2` below avg and
  `avg_bits - 2` at/above avg.
- **Fixed**: non-CDC control group.

These are deliberately simple baselines, not tuned reference
implementations. Phase 1 comparisons should note that tuned parameters can
change baseline results.

## 8. Known limitations

- Synthetic files are regular and overlap with workload patterns; fixed-size
  chunking can look unusually strong. Do not draw research conclusions from
  `--scale tiny` or `--scale small` synthetic runs.
- In-memory processing limits corpus size.
- Generated mutation variants are not adjacent real versions. Use `history`
  for real changes; generated workloads remain useful for controlled stress
  tests.
- Real-history resync is strict: it requires an exact chunk-id match after the
  first divergence. Pairs whose change reaches the end of a small file often
  have no resync point, so coverage must be reported with the mean.
- Additions and deletions are not represented in resync pairs; only modify and
  rename pairs are evaluated.
- Git blob selection is bounded and biased toward version-rich paths. It is
  deterministic but not a uniform sample of repository content.
- Version order within a Git path is object-id order, not commit chronology.
- The store assumes BLAKE3 collisions do not occur.
- No compression is applied; compression ratio and deduplication ratio remain
  separate.
- Timings include in-memory hashing and report construction, not disk I/O.
- `--repeat N` reports median/p95/mean/stddev and uses the median for
  throughput. Use at least 3 repeats for speed comparisons.
- Calibration selects the closest available setting; CDC means are not
  continuously tunable because masks are powers of two.
- Dedup reports record a corpus fingerprint; history reports record Git HEAD.
  A live repository changes between runs, so freeze the corpus/HEAD for final
  comparisons.

### 3-A.2 Byte-level BPE comparison

`cdc-lab bytebpe` sweeps rule counts on separately assigned train / validation
/ test repositories and reports `G_data`, resync coverage, fragmentation, unit
loss, rule applicability, boundary-change ratio, and timings for Byte-level
BPE, Content-based BPE, Rabin, and FastCDC. The training byte budget is spread
evenly across files so rule provenance covers multiple repositories.

Result: Byte-level rules apply on unseen repositories and move boundaries, but
`G_data` (0.285 validation / 0.505 test) and resync (0.033 / 0.000) are below
Rabin (0.604 / 0.590, 0.427 / 0.225) and FastCDC (0.621 / 0.628, 0.453 / 0.258).
More rules increase boundary churn without improving reuse. The comparison is
Pareto-based; no weighted total score was introduced.

### 3-A.3 Feature-based BPE comparison

`cdc-lab featurebpe` evaluates Structural, Statistical, and Rolling feature
tracks separately, with the same repo separation and training-budget policy as
`bytebpe`. It records `G_data`, resync, fragmentation, unit loss, feature
symbol kinds, top-symbol concentration, collision rate, rule applicability,
boundary-change ratio, and timings. These feature statistics are diagnostics,
not loss functions.

Result: all three tracks remain below Rabin and FastCDC. The rule-free feature
chunker itself achieves only `G_data = 0.261 / 0.215` versus Rabin
`0.604 / 0.400`, showing that the representation loses content-defined
boundaries before any rule is applied. Rolling produced 7027 symbol kinds with
0.08 collision and no applicable rules; Statistical collapsed to 62 symbols
with 0.99 collision and boundary churn near 1.0. The comparison is
Pareto-based and no weighted score was used.

### Boundary-candidate generator comparison

`cdc-lab candidates` evaluates boundary candidate generators without learning
or merging, then compares with Rabin and FastCDC under the same chunk bounds
and repo split. Besides the usual reuse/stability metrics it records candidate
density, gap distribution (mean/p50/p95), and positional quartile bias.

Multi-scale fingerprints reach `G_data = 0.631 / 0.338` (validation/test) with
no learning, above Rabin/FastCDC on validation but below them on test; resync
is lower and fragmentation nonzero. Transition detection stays far below both.
The comparison is Pareto-based; no weighted score and no new loss function was
added.

### Multi-scale candidate parameter sweep

`candidates` supports independent sweeps over window sets, modulus factors, and
selection policies, and reports candidate gap/bias separately from selected
boundary gap/bias. A validation-selected configuration
(`windows=8,32,128,512`, modulus x2, `fingerprint` selection) reached
`G_data = 0.699 / 0.423` (validation/test) versus Rabin `0.604 / 0.366` and
FastCDC `0.621 / 0.381`. Resync remains slightly below the baselines and
fragmentation is small but nonzero; the comparison is Pareto-based. Test was
used only for confirmation, not for choosing the configuration.

### Robustness and selection diagnostics

The validation-selected multi-scale configuration was applied unchanged to a
fresh repository set (`git`, `ImageMagick`, `json`, `elasticsearch`, `kafka`)
at four chunk-size triples. It had the highest `G_data` at every size on both
splits, while resync remained at or below Rabin/FastCDC and fragmentation was
small. Selection diagnostics record target distance, selected fingerprint
value, policy disagreement, and old/new boundary shift. `before` and
`fingerprint` disagree on more than half of boundaries; `fingerprint` is better
despite a larger mean target distance and a similar fingerprint distribution,
so position bias alone does not explain the gain.

### Selection mechanism control and paired bootstrap

`candidates` with fixed candidate positions and varied selection scoring gives
a decisive control: replacing fingerprint scores with a position-only hash
(S3) drops `G_data` from 0.699/0.405 to 0.271/0.141, so content-derived scoring
is doing real work. Inverting the continuity preference (S4) still beats
distance-only policies, so the sign of continuity is not the mechanism.

`bootstrap` computes paired `?G = G_multiscale - G_fastcdc` per pair and
reports percentile intervals for pair, path, and repository-cluster resampling
(160 resamples, seed 42). On the original repo set all intervals are above
zero. On the reserved fresh repo set the validation point estimate is positive
but all intervals cross zero, and the test point estimate is slightly negative;
with only 2?3 repo clusters the repo interval is unstable. Pointwise G_data
leadership alone is therefore not a statistically supported generalization
claim.

### Independent-repository generalization (3-A.6)

Twenty-seven new repositories across eight domains were evaluated with the
algorithm configuration frozen in advance. Paired bootstrap with 18 validation
and 9 test repositories gives positive `?G` against FastCDC for pair, path, and
repository bootstrap on both splits ([+0.013,+0.055] validation repo,
[+0.003,+0.046] test repo). `G_data` is higher than FastCDC in all eight
domains; resync coverage is lower in all of them. The advantage generalizes,
but the stability trade-off persists.

### Resync diagnostics (3-A.7)

`cdc-lab resync` records boundary displacement, sustained resync delay, and
boundary-density change against the same old/new pairs. Under the frozen
control, multiscale has larger boundary displacement than FastCDC but similar
or shorter delay and a higher sustained-resync ratio. The lower standard
resync coverage therefore reflects fewer matching chunk hashes after a change,
not a longer wait for resynchronization. These are diagnostic quantities only;
no new score was added.

### Boundary alignment analysis (3-A.8)

`resync` now also reports signed boundary offsets, consecutive displacement
change/accumulation, and hash-mismatch attribution. Under the frozen control,
multiscale's boundary offsets and accumulation are comparable to Rabin/FastCDC.
Only 1.2?1.3% of mismatched bytes are attributable to boundary shift over
unchanged content, versus 0% for the baselines, so the earlier explanation that
resync coverage falls mainly because unchanged bytes are re-cut is only weakly
supported; different placement around modified regions remains the more likely
mechanism. These are diagnostics, not a new score.

### A/B/C/D attribution and boundary-vs-content control (3-A.9)

`resync` reports four strict mismatch classes (A same boundary/unchanged,
B same boundary/changed, C different boundary/unchanged, D different
boundary/changed), changed-byte ratio, changed-chunk count, boundary overlap,
and reuse loss near changes. Class C is at most 0.6% of bytes; class D dominates.
`control` compares real pairs (reuse 0.605/0.556), fixed-boundary content change
(0.296/0.244), and cross-boundary identical content (0.041/0.070). These are
diagnostics, not scores; no algorithm change or new loss function was added.

### Recovery metric validity (3-A.10)

`cdc-lab recovery` measures boundary-resync distance, chunk-reuse recovery
distance (including a conditional value among recovered pairs), and byte-reuse
recovery distance for exact and >=50%-overlap reuse. The unconditional mean is
misleading because non-recovered pairs contribute zero; the conditional value
shows multiscale recovers at comparable or shorter distances than Rabin/FastCDC.
Boundary alignment never recovered without chunk reuse, while reuse recovered
without boundary alignment in 29?43% of pairs. Standard resync coverage and
actual reuse recovery are therefore distinct measurements.

### Practical evaluation (3-A conclusion)

`cdc-lab final` reports `G_data`, metadata-inclusive `G_storage`, recovery
probability, conditional recovery distance, throughput and process peak memory.
The frozen multi-scale configuration leads `G_data` (0.605/0.556) and
`G_storage` (+0.082/+0.081) but runs at 17.6/19.7 MiB/s versus FastCDC's
48.8/53.7. Memory reported is the process-wide peak and cannot be attributed
per algorithm. Recovery probability and conditional recovery distance are
separate metrics; non-recovered pairs are excluded from the latter.

### P1 profiling and first exact optimization

`cdc-lab profile` decomposes processing time: candidate generation 189 ms,
BLAKE3 74 ms, selection 9 ms for multiscale (total 274 ms); FastCDC totals 97 ms
because its chunk-point search costs 23 ms. A single-pass four-window rewrite
produced bit-for-bit identical candidates but measured 288 ms versus 189 ms and
was reverted. Profile numbers are diagnostics; no algorithm behaviour changed.

### Fine-grained candidate-generation profile

`cdc-lab microprofile` (9 repetitions, median/p95) decomposes the 179 ms full
generation path: rolling update 121.8 ms, condition+push increment 85.9 ms,
BTreeSet union 1.9 ms, Vec sort union 0.4 ms. All paths assert identical
candidate sets. Storage/dedup is ~1% of the path, so data-structure changes are
not worthwhile; the next exact targets are fast constant division and rolling
arithmetic.

### P2-1 exact fast division

`FastMod` replaces the runtime-divisor remainder with a verified
multiply-and-shift test (mask for powers of two). Edge and random u64 inputs,
debug/release builds and real candidate sets match `%` exactly. Microprofile
medians: remainder 217.3 -> 147.2 ms; condition+push increment 102.9 -> 28.2 ms.
Final `G_data`/`G_storage`/recovery/distance are unchanged on 27+12 repos, so
this is an exact optimization and the earlier evaluation stays valid.

### Dataset diversity and classifier validation

Eleven non-source repositories reduced source share from 77% to 74% on 1485
pairs (max repo share 2.0%). `classifier-check` validates the change-pattern
classifier on synthetic ground truth: all nine generated patterns reach
precision/recall 1.00 after fixing signal priority and block alignment.
Held-out category G_data keeps multiscale ahead on source (0.593), external
(0.584) and text (0.470); media shows zero reuse for all algorithms.

### Versioned non-source data and compression split

Nine more repos with binary/font/archive version histories raised the test set
to 1767 pairs (source 69%, max repo share 1.7%, 25.9M changed bytes). Multiscale
leads `G_data` in source (0.575), external (0.443), text (0.426), compressed
(0.416) and uncompressed (0.549). Media shows zero reuse for all algorithms.
Changed bytes, unchanged pairs and compressed/uncompressed class are recorded
per run; all algorithms see the same pairs.

### Compression-format and repo-level bootstrap

Per-format stratification finds only uncompressed (863 pairs), font (38) and
image (44) populated; archive/audio-video/document classes have zero version
pairs despite added repos. Held-out G_data: multiscale leads uncompressed 0.549
and font 0.452; image is 0 for all. Paired bootstrap vs FastCDC on 27 validation
and 32 test repos gives repo-cluster CIs [+0.0148,+0.0491] and [+0.0022,+0.0345]
respectively. The 9-parameter configuration was kept fixed; no model-size
increase was used to explain the gains.

### Rabin bootstrap and parameter structure

Paired bootstrap vs Rabin on 27/32 repos: repo-cluster CIs
[+0.0416,+0.0757] validation and [+0.0225,+0.0600] test; pair/path positive on
both splits. The current nine values are configuration knobs (4 windows,
modulus factor, selection policy, min/avg/max), not learned weights; there is
no attention module. A0?A6 attention-scaling experiments are recorded as a
design only, with two separate tracks for data expansion and capacity expansion.
