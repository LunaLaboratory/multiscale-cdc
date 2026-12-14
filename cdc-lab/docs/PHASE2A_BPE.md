# Phase 2-A: BPE-style merge tracks

Status: first prototype implemented and evaluated on the provisional
single-repository split. **This is not a generalization result.**

## Tracks

| Track | Initial units | Merge score |
|---|---|---|
| Rabin | Rabin CDC (`min=32K, avg=56K, max=4M`) | — |
| BPE Frequency | fixed 4 KiB micro-blocks | raw adjacent-pair count |
| Rabin + BPE Frequency | Rabin micro-chunks (`min=4K, avg=7K, max=28K`) | raw adjacent-pair count |
| Rabin + BPE DocumentFrequency | Rabin micro-chunks | `docs / (1 + total)`; pairs must appear in ≥2 files |

The DocumentFrequency track is the first custom candidate. It rewards pairs
that are spread across files rather than pairs that are frequent inside one
file. It is not the final custom formula.

## Pair and merge definitions

- A pair is two adjacent micro-chunks with their current symbol ids.
- Initial symbol id = first 8 bytes of the BLAKE3 of the micro-chunk.
- Training is BPE-like: repeatedly choose the best pair, assign a new symbol,
  and replace non-overlapping occurrences in every training file.
- Rules are ordered. Online chunking applies them in order and stops when the
  target chunk count is reached.
- Final bounds are enforced (`min=32K`, `max=4M`). Undersized units are merged
  with their cheaper neighbor; there is **no arbitrary target-size
  normalizer**, so the learned boundaries are preserved where possible.
- `max_rules=1024`, `min_count=2`, target 56 KiB.
- Files are split deterministically 75/25 by file-id hash: models train on
  75%, dedup is evaluated on the held-out 25%. History uses the real Git
  pairs separately.

## Provisional result

Corpus: 64 MiB Git-history subset, 851 train files / 306 eval files
(52.1 MiB / 15.0 MiB), 1,000 real adjacent pairs, seed 42, `--repeat 3`.

- corpus fingerprint: `5d195bfd18b4ef19394fb62ea466e83ca5b88bad32330b54c8dd8fa320733dcd`
- history HEAD: `76992ac85b9f67d186e289c2eaf28ebf699a631f`

| track | storage reduction | R_c | R_r | median ms | dedup mean | history mean |
|---|---:|---:|---:|---:|---:|---:|
| Rabin | 12.96% | 50.96% | 14.30% | 156.9 | 37,709 | 55,221 |
| BPE Frequency | 3.38% | 22.42% | 1.90% | 90.7 | 30,740 | 42,980 |
| Rabin + BPE Frequency | 13.46% | 44.23% | 10.20% | 208.3 | 35,225 | 61,068 |
| Rabin + BPE DocumentFrequency | 13.46% | 44.37% | 10.20% | 242.8 | 35,225 | 58,234 |

Timing varies between runs (the earlier run measured Rabin+BPE at ~1.5–1.7x
Rabin); treat the median as a rough cost indicator, not a precise benchmark.

Pareto fronts:

- `all_axes`: Rabin, Rabin+BPE DocumentFrequency
- `storage_reuse`: Rabin, Rabin+BPE DocumentFrequency
- `reuse_resync`: Rabin only
- `storage_throughput` (informational): Rabin, BPE Frequency,
  Rabin+BPE Frequency

## Boundary change ablation (BCR)

`BCR` compares a candidate's internal chunk boundaries with Rabin's on the
same file:

```text
BCR = |R xor C| / |R union C|      (Jaccard distance, 0..1)
```

- `R` = Rabin internal boundary positions
- `C` = candidate internal boundary positions
- 0 means identical boundaries; 1 means no shared boundary.

Measured on the held-out dedup split and on history new versions:

| track | dedup BCR | history BCR |
|---|---:|---:|
| Rabin | 0% | 0% |
| BPE Frequency | 100.00% | 100.00% |
| Rabin+BPE Frequency | 93.94% | 97.30% |
| Rabin+BPE DocumentFrequency | 93.94% | 97.42% |

Interpretation:

- BPE Frequency replaces essentially every Rabin boundary (fixed micro-base
  is not content-defined).
- Rabin+BPE also changes ~94–97% of Rabin boundaries. The merge rules do not
  preserve the underlying Rabin resynchronization structure.
- The small storage gain (+0.50 pt) comes with a large boundary rewrite and
  lower reuse (-6.73 pt) / resync (-4.10 pt). This matches the hypothesis that
  merge units are fragile under local changes.

## Merge-unit fragmentation

For every old-version chunk (merge unit), the evaluator searches its content in
the new version and records:

- preserved: exact chunk id exists,
- contained: content exists inside one new chunk,
- fragmented: content exists but spans multiple new chunks,
- lost: content not found.

The table reports units, fragmentation rate (`fragmented / units`),
fragmentation severity (`fragmented bytes / old bytes`), and the provisional
`MF = sum(Fi-1) / sum(max(Fi,1))`.

| track | units | preserved | contained | fragmented | lost | frag rate | severity | MF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rabin | 2,052 | 935 | 336 | 1 | 780 | 0.05% | 0.04% | 0.0005 |
| BPE Frequency | 2,602 | 521 | 395 | 816 | 870 | 31.36% | 24.54% | 0.2429 |
| Rabin+BPE Frequency | 1,798 | 562 | 387 | 46 | 803 | 2.56% | 2.82% | 0.0255 |
| Rabin+BPE DocumentFrequency | 1,889 | 653 | 387 | 46 | 803 | 2.44% | 2.82% | 0.0243 |

Key distinction:

- Standalone BPE with fixed micro-blocks genuinely **fragments** 31% of units
  (24.5% of bytes).
- Rabin+BPE barely fragments units (2.5%), but **loses** 803 of 1,798 old units
  (44.7%). Its damage is unit loss, not splitting. BCR is high because the
  surviving boundary structure is different, while fragmentation stays low.
- This refines the earlier hypothesis: the problem is not only "merge units
  split"; Rabin+BPE replaces whole units and loses them on change.
- DocumentFrequency and Frequency have nearly identical fragmentation, again
  showing that the custom score does not yet change the practical behaviour.

## Interpretation

- On the held-out split, BPE merging does **not** beat Rabin on real-change
  reuse or resync. It buys only a small storage gain (13.46% vs 12.96%) and is
  slower.
- The custom document-frequency score narrowly beats BPE Frequency on reuse,
  but the difference is small (44.37% vs 44.23% R_c) and not yet meaningful.
- The earlier same-corpus (no split) run showed Rabin+BPE at 35% storage and
  62% reuse. That was optimistic because the merge model saw the evaluation
  content. The 75/25 split removes that specific leakage and reverses the
  conclusion. This is why train/eval separation is mandatory.
- BPE Frequency with fixed micro-blocks has almost no resync (1.9%), as
  expected: fixed micro-boundaries are not content-defined.

## Caveats

- The history pairs still come from the same repository as the training blobs.
  Independent-repository evaluation is required before any claim.
- The corpus is a Git-history subset, not the multi-category hold-out corpus.
- Only two merge scores are implemented. WordPiece and MDL remain Phase 2-B/C.
- `max_rules`, micro-unit size, and target size were not tuned on validation
  data; this is a first prototype.
- The prototype trains on file contents from the same repository family, so
  exact-content overlap with history is possible even with the file split.

## Formal negative result

Recorded 2026-12-03 as the first Phase 2-A held-out result.

**Condition:** 64 MiB Git-history subset, deterministic 75/25 file split,
1,000 real adjacent pairs, target 56 KiB, max_rules 1024, repeat 3.

**Observed:** Rabin+BPE improves storage by 0.50 pt over Rabin but loses
6.73 pt reuse and 4.10 pt resync coverage, and is slower. BCR is 93.94%
(dedup) / 97.30–97.42% (history). Merge-unit fragmentation is only 2.5%, but
44.7% of old units are lost. DocumentFrequency differs from Frequency by only
0.14 pt reuse.

**Conclusion:** the current BPE merge design is not a replacement for Rabin
CDC. The earlier same-corpus result (~35% storage / ~62% reuse) must be
treated as optimistic because the merge model saw evaluation content.

**Do not claim:** BPE merging improves deduplication or change tolerance, or
that DocumentFrequency is a validated custom score.

**Allowed claim:** the evaluation split exposed the optimistic bias and
produced a reproducible negative result on this provisional corpus.

## Next

1. Run the four tracks on independent repositories and the multi-category
   corpus.
2. Tune micro-unit size, `max_rules`, and merge-score normalization on a
   validation split.
3. Add WordPiece (Phase 2-B) and MDL (Phase 2-C).
4. Use the fragmentation result in the Phase 3 Active Learning design: the main
   failure mode to detect is unit loss, not only splitting.
