# B1-A.0: current production boundary-selection architecture

- Status: specification of the code as of the B1-E freeze (`algorithm_version=2`)
- Scope: the chunking pipeline used by production commands, not the whole CLI
- Source of truth: `src/candidates.rs`, `src/features.rs`, `src/chunker.rs`
- Related: `docs/B1_FREEZE.md` (adoption record), `docs/CDC_ARCHITECTURE.md` (B0-B4 design)

The user-facing description was:

```
Candidate Generator -> Feature Extractor -> Selection Scorer
                    -> Boundary Resolver -> Output
```

That abstraction is correct. The sections below add the exact contracts and point
out where the real implementation is more specific.

## 1. Pipeline overview

```
data: &[u8]
  |
  |-- generate_candidates(data) -> Vec<usize>        (sorted, unique offsets)
  |
  |-- chunk_ends(data, candidates) -> Vec<usize>      (boundaries under min/avg/max)
  |     for each start:
  |       pool = candidates in [start+min, start+max]
  |       score(c) = | repetition_q(c - w, c) - repetition_q(c, c + w) |
  |       choose argmin score, tie -> smaller offset
  |       if pool empty -> start + max (forced boundary)
  |     merge a final chunk shorter than min when the merge fits in max
  |
  |-- split -> Vec<Chunk>                             (offset, len; full coverage)
```

## 2. Candidate Generator

Production path: `multiscale_candidates(data, windows, avg, modulus_factor)`
(`CandidateGenerator::MultiScale`).

- Windows: `[8, 32, 128, 512]`.
- Each window runs its own rolling polynomial hash with prime `0x9e37_79b1`
  (const `ROLLING_PRIME`) over the raw bytes.
- Modulus: `max(avg / window_count, 64) * modulus_factor`
  (`multiscale_modulus`). With `avg=8192`, four windows and factor 2 this is 4096.
- A candidate is emitted at `index + 1` once a full window is available and
  `hash % modulus == 0`.
- The per-window results are unioned into a `BTreeSet`, so the output is sorted
  and duplicate-free.
- The production path uses the per-window loop with `FastMod`; the single-pass
  variant `multiscale_candidates_optimized` is kept as an exact-equivalence
  reference and is unit-tested to produce the identical set. The per-window path
  was measured faster on this workload.

Important: candidates depend only on `data`, `windows`, `avg` and
`modulus_factor`. They do not depend on the selection policy, so all policies in
a comparison see the same candidate set.

## 3. Feature Extractor

`feature_raw(kind, old, new, offset, window)` and
`feature_value(...) = clamp255(raw * 255)`.

Repetition (`FeatureKind::Repetition`):

```
slice = new[max(offset-window,0) .. min(offset+window,len)]
raw   = longest_run_of_equal_bytes(slice) / len(slice)
value = clamp(trunc(raw * 255), 0, 255)
```

Two details matter for later analysis:

1. `window` is a **half-width**. The observed slice is `2*window` bytes (512 for
   the adopted setting), not 256.
2. The slice is clamped to the data, so near the start or end it is shorter and
   the two sides are asymmetric.
3. In production continuity scoring `old == new == data`; the old version is not
   consulted. Reuse across versions arises only from the chunk boundaries, not
   from looking at the old content.

The extractor is stateless: every call rescans its slice. No feature state is
carried between candidates.

## 4. Selection Scorer

`feature_continuity(data, candidate, kinds, windows)` returns an integer:

```
sum over kinds and windows of |q(c - w) - q(c)|
```

where `q(x) = feature_value(kind, data, data, x, w)`.

With the adopted configuration (`kinds=[Repetition]`, `windows=[256]`,
`scorer=Raw`) this is exactly

```
| repetition_q(c - 256) - repetition_q(c) |
```

`Scorer` variants (`raw`, `pair_minmax`, `pair_rank`, `pair_zscore`,
`hamming_bits`, `rank_max`) were evaluated in B1-E.1. Only non-monotone
variants can change the ranking; the monotone normalizations select identical
boundaries. Production uses `raw`.

## 5. Boundary Resolver

`CandidateChunker::chunk_ends`:

```
start = 0
while start < len:
    min_end = min(start + min, len).max(start + 1)
    max_end = min(start + max, len)
    target  = min(start + avg, len)
    pool    = candidates in [min_end, max_end]
    if pool is empty:
        chosen = max_end                      # forced boundary
    else:
        chosen = argmin score(c), tie -> smaller c
    push chosen; start = chosen
if last chunk < min and merging it fits in max:
    merge into the previous chunk
```

The `avg` value does not enter the repetition score; it affects only the
candidate density through the modulus and the legacy target fallbacks.

## 6. Output

`Chunker::split` converts boundary ends into `Chunk { offset, len }` and asserts
full coverage of the input. Empty input yields no chunks.

## 7. Parameters in force

| parameter | evaluated/frozen value | notes |
|:---|:---|:---|
| candidate windows | 8, 32, 128, 512 | generator |
| modulus factor | 2 | generator |
| repetition window | 256 | half-width; 512-byte slices |
| scorer | raw | monotone variants equivalent |
| min / avg / max | 4096 / 8192 / 65536 | the values used for all B1 evidence |
| selection | repetition (`Selection::Repetition`) | production default |
| learned weights | none | |
| attention | none | |

CLI note: commands default their size bounds to `Scale::Small`
(32 KiB / 64 KiB / 4 MiB) unless `--min/--avg/--max` are given. The B1 evidence
was collected at 4 KiB / 8 KiB / 64 KiB, so any run that must reproduce the
freeze numbers has to pass the bounds explicitly. This is a configuration
default, not a property of the selection rule.

## 8. Invariants

- Deterministic: no randomness, no floating-point state exported, integer
  scoring after a bounded f64 computation.
- Same candidate set for every selection policy compared on the same data.
- Chunk bounds: every non-final chunk is in `[min, max]`; only a final chunk (or
  a whole file shorter than min) may be smaller (`min=5` exception in
  `B1_FREEZE.md`).
- Full coverage of the input.
- No training and no cross-pair state.

## 9. Cost structure

Per chunk: generate candidates once per file (O(n) rolling updates), then for
each candidate in the pool the repetition score scans two 512-byte slices.
Cost therefore grows with candidate density and pool size. The measured test4
cost was 23411 vs 19594 ns/candidate for A0 (1.19x), unoptimized on-the-fly
recomputation. Candidate generation and feature evaluation are separate
optimization targets.

## 10. What the architecture does not contain

- No learned weights or attention layer (`learned_weights=false`,
  `attention_module=false`).
- No reference to the old version in the production score.
- No multi-feature combination: B1-E showed every combination was worse than the
  best single feature.
- No head ensemble; a "Head" would be an independent scoring function over the
  same candidate set (B2 design), currently unimplemented.

## 11. Rollback

`production_selection()` returns `Selection::Repetition` unless
`CDC_SELECTION` names another policy (for example `fingerprint` for A0).
Commands exposing `--selection` accept the same names directly.
