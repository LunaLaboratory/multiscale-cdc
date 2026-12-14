# Provisional Phase 1 baseline (2026-12-03)

> **Status: provisional.** This is a real-data smoke baseline on a 64 MiB
> subset of one repository's Git history, not the final hold-out corpus. It
> exists to validate the harness and to show the shape of the chunk-size
> trade-off. Do not treat the percentages as research conclusions.

## Corpus

- Source: Git object database of `D:\Workspace\main` (the repository this
  project lives in).
- Selection: reachable blobs, 64 MiB total cap, 10,000 blob cap, up to 16
  versions per path, paths with the most stored versions first.
- Selected: 1,149 blobs, 67,108,864 bytes.
- Categories in the report: `source`, `text`, `git` (unknown extensions).
- Selection is deterministic for a fixed Git object database. Version order
  within a path is object-id order, not commit date order.
- No working-tree files were mixed in.

Reproduce:

```bash
cd projects/software/cdc-lab
cargo run --release -- run \
  --git-repo D:/Workspace/main \
  --git-max-total-bytes 67108864 \
  --git-max-blobs 10000 \
  --no-variants \
  --out results/phase1-git-64m
```

## Chunk-size sweep (fixed-size)

Same corpus, seed 42, metadata 36 B per unique chunk / 36 B per reference.

| size | storage reduction | reuse | chunks | unique | mean chunk |
|---:|---:|---:|---:|---:|---:|
| 32 KiB | 31.28% | 31.54% | 2,740 | 2,094 | 24,492 |
| 64 KiB | 25.41% | 25.59% | 1,816 | 1,554 | 36,954 |
| 128 KiB | 19.77% | 19.92% | 1,421 | 1,319 | 47,227 |
| 256 KiB | 7.29% | 7.42% | 1,223 | 1,204 | 54,872 |
| 512 KiB | 0.66% | 0.78% | 1,164 | 1,163 | 57,654 |
| 1 MiB | -0.12% | 0.00% | 1,149 | 1,149 | 58,406 |
| 2 MiB | -0.12% | 0.00% | 1,149 | 1,149 | 58,406 |
| 4 MiB | -0.12% | 0.00% | 1,149 | 1,149 | 58,406 |

Observation: this corpus has a mean file size of about 58 KiB, so targets at
or above 1 MiB collapse to one chunk per file and deduplication disappears.
Within the tested range, 32 KiB is the best point. The sweep validates the
expected monotonic trade-off, not an optimum for all corpora.

## Algorithm comparison at 64 KiB target (standard settings)

| algorithm | params | storage reduction | reuse | chunks | unique | mean chunk | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed | `size=65536` | 25.41% | 25.59% | 1,816 | 1,554 | 36,954 | 65,536 |
| rabin | `min=32K,avg=64K,max=4M` | 27.25% | 27.41% | 1,595 | 1,335 | 42,075 | 141,731 |
| gear | `min=32K,avg=64K,max=4M` | 14.82% | 14.96% | 1,365 | 1,244 | 49,164 | 186,610 |
| fastcdc | `min=32K,avg=64K,max=4M` | 26.23% | 26.38% | 1,543 | 1,313 | 43,492 | 128,915 |

Average chunk sizes differ substantially. This table is the "standard
settings" comparison requested in the review, not a mean-matched comparison.

## Near-matched mean comparison

Each algorithm was run with a different target so that the observed mean chunk
sizes land in roughly the same band (36.5 KiB – 39.6 KiB).

| algorithm | target | mean chunk | storage reduction | reuse | chunks | unique |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 64 KiB | 36,954 | 25.41% | 25.59% | 1,816 | 1,554 |
| rabin | 32 KiB | 36,552 | 31.94% | 32.11% | 1,836 | 1,437 |
| gear | 32 KiB | 39,639 | 26.28% | 26.44% | 1,693 | 1,327 |
| fastcdc | 40 KiB | 38,414 | 29.85% | 30.02% | 1,747 | 1,379 |

At a comparable mean chunk size, Rabin is best on this subset, FastCDC is
second, fixed-size is third, and Gear is last. The spread is large enough to
warrant a proper corpus before drawing conclusions.

## Automatic calibration (37 KiB target)

`run --match-mean 37k` calibrates each algorithm against the corpus and writes
`calibration.json` / `calibration.md`. Fixed size is found by binary search;
CDC chooses among power-of-two and target-adjacent averages. Achieved means
land at 36.6–39.6 KiB.

| algorithm | chosen params | mean | p50 | p95 | storage reduction | reuse |
|---|---|---:|---:|---:|---:|---:|
| fixed | `size=71040` | 38,152 | 31,301 | 71,040 | 25.87% | 26.04% |
| rabin | `min=32K,avg=32K,max=4M` | 36,572 | 29,739 | 108,503 | 31.99% | 32.16% |
| gear | `min=32K,avg=32K,max=4M` | 39,616 | 26,795 | 102,613 | 26.58% | 26.75% |
| fastcdc | `min=32K,avg=37,888,max=4M` | 36,954 | 30,275 | 103,883 | 31.06% | 31.23% |

Rabin and FastCDC are within about 0.9 points; both clearly exceed Gear and
fixed-size on this subset.

## Real adjacent versions (1,000 pairs)

`history` extracts old/new blobs from the same path across commits and evaluates
them directly. This run used 1,000 recent commits, 1,000 unique pairs, a 1 MiB
per-version cap, and `--match-mean 56k` (observed means 56.5–60.6 KiB).

Reproduce:

```bash
cargo run --release -- history \
  --git-repo D:/Workspace/main \
  --max-commits 1000 --max-pairs 1000 --max-file-bytes 1048576 \
  --match-mean 56k --out results/history-1000-matched
```

Metrics:

- **reuse**: new-version bytes covered by chunks whose id exists in the old
  version (all positions, not just a prefix).
- **resync coverage**: fraction of pairs where a matching chunk reappears
  after the first non-matching chunk.
- **mean resync**: mean distance from the first non-matching chunk to that
  next matching chunk, over pairs that resynchronized.

| algorithm | mean new chunk | reuse | resync coverage | mean resync |
|---|---:|---:|---:|---:|
| fixed | 56,530 | 38.30% | 1.90% | 4,150 |
| rabin | 56,452 | 51.06% | 17.60% | 100,850 |
| gear | 60,634 | 43.68% | 14.40% | 214,444 |
| fastcdc | 59,778 | 57.09% | 15.90% | 123,808 |

Breakdown by content type (pairs: text 970, binary 30, rename 18):

| algorithm | text modify reuse | text modify resync cov | binary reuse | rename reuse |
|---|---:|---:|---:|---:|
| fixed | 27.27% | 1.96% | 91.24% | 100% |
| rabin | 42.10% | 18.14% | 94.09% | 100% |
| gear | 32.50% | 14.85% | 97.30% | 100% |
| fastcdc | 49.73% | 16.39% | 92.45% | 100% |

Observations from this subset:

- On text modifications (the dominant case), FastCDC reuses the most bytes;
  Rabin has slightly better resync coverage and a shorter mean resync distance.
- Fixed-size chunking preserves unchanged **prefixes** well on append-only
  files, but almost never resynchronizes after a change (1.9% coverage).
- Pure renames are 100% reused by every algorithm, as expected from
  content-defined chunk ids.
- Binary updates are a small sample (30 pairs) and are reused very highly by
  all methods; do not generalize from them yet.
- The ordering differs from the dedup-store baseline (where Rabin slightly
  led). Deduplication rate and boundary stability are not interchangeable.

## Phase 2 Pareto snapshot

The Phase 2 metric vector (`G_d`, `R_c`, `R_r`, throughput) and Pareto fronts
for the same 64 MiB / 1,000-pair setup are in
[`PHASE2_EVALUATION.md`](PHASE2_EVALUATION.md). The deterministic front is
Rabin + FastCDC; FastCDC leads storage+reuse, Rabin leads storage+resync.

## Caveats

- The 64 MiB subset is selected by version-rich paths, so it over-represents
  files with long histories and under-represents one-off files.
- Versions are capped at 16 per path and ordered by object id, not chronology.
- The history run uses 1,000 recent commits and a 1 MiB cap. It is not a
  repository-wide or multi-repository hold-out set.
- Resync coverage is strict: it requires an exact chunk-id match after the
  first divergence. Pairs whose change reaches the end of a small file often
  have no resync point.
- Additions and deletions are skipped for resync (they have no old/new pair),
  and only renames with content pairs are represented.
- The metadata model (36 B per unique chunk and per reference) is a fixed
  assumption, not a measured storage format.
- Timings are single-run and informational.
- The `git` category has negative storage reduction because many small
  unknown-extension blobs pay more metadata than they save. Category-level
  results need a larger and more balanced corpus.

## Next experiments

1. Build the agreed multi-category hold-out corpus (Git histories from
   independent repositories, source, large binaries, archives, structured
   data, media, random) and split training/evaluation by repository.
2. Add addition/deletion pair counts and a less strict resync definition for
   small files / end-of-file changes.
3. Then start Phase 2-A (BPE Frequency) against these baselines.
