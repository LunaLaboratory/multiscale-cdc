# cdc-lab

Content-defined chunking (CDC) experiment harness for **Phase 0/1** of the
CDC research plan.

## Naming

- Algorithm: **Multiscale CDC (MSCDC)**. The name is "Multiscale CDC"; the
  abbreviation is MSCDC.
- Internal development codename: **Robin**. It is a project nickname, not an
  algorithm name; do not write "Robin CDC", because it reads as Rabin CDC.
- Code identifiers keep `multiscale` (for example `CandidateGenerator::MultiScale`
  and the report name `multiscale`), so reports and past experiments stay
  comparable. The project itself is `cdc-lab`, and the hash library is
  `hashpotato`. It compares existing chunking baselines under identical
conditions so that later BPE/merge-rule experiments have a trustworthy
reference.

- The same corpus and mutation workloads are used for every algorithm.
- Every algorithm hashes chunks with the same BLAKE3 implementation
  ([`hashpotato`](../hashpotato)) and uses the same deduplication store model.
- Base files are inserted into the store first, then derived versions, so
  "reuse" always means reuse of already-stored content.
- Boundaries, chunk IDs, and aggregate metrics are deterministic for a given
  seed and configuration.

> The synthetic corpus is for harness validation and smoke runs. Numbers from
> it are **not** research evidence about real-world deduplication. Use
> `--corpus DIR` with a real, hold-out corpus for actual comparisons.

## Quick start

```bash
cargo run --release -- run --scale tiny  --out results/tiny
cargo run --release -- run --scale small --out results/small
cargo run --release -- run --corpus /path/to/corpus --out results/real

# Chunk-size sweep (fixed-size by default, 32 KiB .. 4 MiB)
cargo run --release -- sweep --out results/sweep

# Real version corpus from a Git object database
cargo run --release -- run \
  --git-repo /path/to/repo --git-max-total-bytes 67108864 --no-variants \
  --out results/git-history

# Real adjacent-version reuse and resync
cargo run --release -- history --git-repo /path/to/repo \
  --max-commits 1000 --max-pairs 1000 --match-mean 56k \
  --out results/history

# Mean-size calibration
cargo run --release -- calibrate --target 37k --corpus /path/to/corpus \
  --out results/calibration
cargo run --release -- run --corpus /path/to/corpus --match-mean 37k \
  --out results/matched

# Phase 2 Pareto evaluation (storage / reuse / resync / throughput)
cargo run --release -- pareto --git-repo /path/to/repo \
  --max-commits 1000 --max-pairs 1000 --match-mean 56k \
  --out results/pareto

# Phase 2-A: Rabin / BPE Frequency / Rabin+BPE / Rabin+custom
cargo run --release -- phase2 --git-repo /path/to/repo \
  --avg 56k --max-rules 1024 --train-ratio 0.75 --repeat 3 \
  --out results/phase2

# Phase 3-A: online model journal / prequential / rollback
cargo run --release -- phase3 --git-repo /path/to/repo \
  --steps 4 --train-ratio 0.75 --avg 56k \
  --out results/phase3
```

```bash
cdc-lab run [options]
  --out DIR             output directory (default: results/latest)
  --scale NAME          tiny | small | medium (default: small)
  --seed N              master seed (default: 42)
  --min/--avg/--max N   chunk-size overrides (32k, 1m, ... accepted)
  --algos LIST          fixed,rabin,gear,fastcdc (default: all)
  --corpus DIR          load files under DIR instead of the synthetic corpus
  --git-repo DIR        add historical Git blobs as a version corpus
  --git-max-total-bytes N  limit Git corpus bytes
  --git-max-blobs N     limit Git blob count
  --include-git         include .git contents from --corpus
  --max-file-bytes N    skip external files larger than N
  --match-mean N        calibrate each algorithm to this mean first
  --no-variants         skip mutation workloads / stability metrics
  --no-boundaries       do not write boundaries.csv

cdc-lab sweep [options]
  --out DIR             output directory (default: results/sweep)
  --sizes LIST          target sizes (default: 32k,64k,128k,256k,512k,1m,2m,4m)
  --algos LIST          fixed (default) or fixed,rabin,gear,fastcdc
  --seed N / --scale NAME
  --corpus DIR / --git-repo DIR / --git-max-* / --include-git
  --no-variants

cdc-lab history --git-repo DIR [options]
  --max-commits N       recent commits to scan (default: 500)
  --max-pairs N         old/new pairs to evaluate (default: 500)
  --max-file-bytes N    skip versions larger than N (default: 1 MiB)
  --match-mean N        calibrate on the new versions first
  --algos LIST / --scale / --min/--avg/--max
  --out DIR             output directory (default: results/history)

cdc-lab calibrate --target BYTES [options]
  --corpus DIR / --git-repo DIR / --git-max-* / --include-git
  --scale / --min/--avg/--max / --algos
  --out DIR             output directory (default: results/calibration)

cdc-lab pareto --git-repo DIR [options]
  --corpus DIR          additional dedup corpus
  --max-commits/--max-pairs/--history-max-file-bytes
  --match-mean N        calibrate on the history new versions
  --baseline NAME       baseline for G_d (default: fixed)
  --alpha/--beta N      optional G_s weights
  --lambda N            optional G_c coefficient
  --w-d/--w-s/--w-c N   optional combined-score weights
  --out DIR             output directory (default: results/pareto)

cdc-lab phase2 --git-repo DIR [options]
  --avg BYTES           target chunk size (default: scale)
  --max-rules N         learned merge rules (default: 512)
  --min-count N         minimum pair count (default: 2)
  --train-ratio F       train/eval file split (default: 0.75)
  --repeat N / --max-commits/--max-pairs/--max-file-bytes
  --out DIR             output directory (default: results/phase2)

cdc-lab phase3 --git-repo DIR [options]
  --validation-git-repo DIR  validation repo (repeatable)
  --test-git-repo DIR   held-out test repo (repeatable, never used for decisions)
  --gate-bootstrap pair|repo  which LCB drives the gate (default: pair)
  --steps N             online update steps (default: 4)
  --max-rules/--min-count
  --min-improvement/--bootstrap/--bootstrap-seed
  --max-resync-drop/--max-frag-increase/--max-unit-loss-increase
  --out DIR             output directory (default: results/phase3)

cdc-lab bytebpe [options]
  --train-git-repo DIR / --corpus DIR  training sources
  --validation-git-repo DIR / --test-git-repo DIR  held-out evaluation
  --rule-counts 32,64,128,...  rule sweep (default: 32,64,128,256,512,1024)
  --max-train-bytes N   training sample budget (default: 65536)
  --min/--avg/--max BYTES / --min-count N
  --out DIR             output directory (default: results/bytebpe)

cdc-lab candidates [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --generator multiscale|transition  repeatable (default: both)
  --windows / --window / --stride / --threshold / --min-gap
  --min/--avg/--max BYTES / --max-commits / --max-pairs / --out DIR

cdc-lab bootstrap [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --bootstrap N / --seed N / --min/--avg/--max BYTES
  --windows / --modulus-factors / --selection / --out DIR

cdc-lab resync [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --selection
  --max-commits / --max-pairs / --history-max-file-bytes / --out DIR

cdc-lab control [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab recovery [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab final [options]
  --validation-git-repo DIR / --test-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab profile [options]
  --validation-git-repo DIR  evaluation repos
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab microprofile [options]
  --validation-git-repo DIR / --iterations N
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab bench [options]
  --mode generation|rolling (default: generation)
  --validation-git-repo DIR / --rounds N / --warmup N

cdc-lab streambench [options]
  --validation-git-repo DIR / --stream-counts 1,2,4,8
  --rounds N / --warmup N / --windows / --out DIR

cdc-lab e2e [options]
  --validation-git-repo DIR / --windows / --min/--avg/--max BYTES / --out DIR

cdc-lab pattern-eval [options]
  --validation-git-repo DIR / --test-git-repo DIR
  --windows / --min/--avg/--max BYTES / --out DIR
  --min/--avg/--max BYTES / --windows / --modulus-factors / --out DIR

cdc-lab classifier-check [options]
  --seed / --cases / --base-size / --out DIR

cdc-lab params [options]
  --min/--avg/--max BYTES / --windows / --modulus-factors / --selection / --out DIR

cdc-lab feature-probe [options]
  --validation-git-repo DIR / --observation N / --windows / --out DIR
```

## Chunk-size sweep

`sweep` runs one full experiment per target size and writes `sweep.json`,
`sweep.md`, and `sweep.csv`. Fixed-size runs use the target directly. CDC runs
use `min = max(32 KiB, size/4)`, `avg = size`, `max = min(4 MiB, size*4)`, so
actual mean sizes are reported alongside the target. The sweep answers "where
in 32 KiB .. 4 MiB is the deduplication optimum?" before fixing the research
algorithm's average size.

## Real version corpus

`--git-repo` reads reachable blobs from the Git object database, groups them
by path, and selects up to 16 stored versions per path (version-rich paths
first) under a byte cap. Historical blobs are classified by their original
path (`source`, `text`, `binary`, `archive`, `media`, ...); unknown paths fall
back to `git`. This provides real changed versions without materializing a
working tree.

## Real adjacent versions

`history` reads old/new blobs for the same path from recent commits and
measures byte reuse plus resync behavior. It supports renames, binary updates,
and optional mean-size calibration on the new versions. Metrics are defined
in `docs/EXPERIMENT.md`.

## Mean-size calibration

`calibrate` and `run --match-mean N` measure the observed chunk distribution
and choose the closest available setting. CDC masks are powers of two, so the
achieved mean can differ from the request; `calibration.json` records the
achieved mean and p05/p50/p95.

## Phase 2 Pareto evaluation

`pareto` runs both the dedup experiment and the real adjacent-version
evaluation, then reports:

- `G_d`: storage gain relative to a baseline (default `fixed`),
- `R_c` / `R_r`: real-change reuse and resync coverage,
- throughput and optional `G_s` / `G_c` / combined score,
- non-dominated fronts for the deterministic axes (storage, reuse, resync),
  plus storage+reuse, reuse+resync, and an informational storage+throughput
  front.

Weights are never defaulted. `--repeat N` records median/p95/mean/stddev and
uses the median for throughput. Reports record the corpus fingerprint and Git
HEAD so results remain identifiable as the repository grows. The formulas,
comparison tracks (including Rabin + learned merge), size distribution policy,
and Pareto rules are in
[`docs/PHASE2_EVALUATION.md`](docs/PHASE2_EVALUATION.md).

A provisional baseline on a 64 MiB Git-history subset and 1,000 real adjacent
version pairs is recorded in
[`docs/BASELINE_20261203_git64m.md`](docs/BASELINE_20261203_git64m.md). It is a
harness validation, not a final research result.

## Baselines

| Name | Description | Boundary signal |
|---|---|---|
| `fixed` | Non-CDC control group | every `avg` bytes |
| `rabin` | 48-byte sliding Rabin fingerprint, polynomial `0x003DA3358B4DC173` | low `ceil(log2(avg))` bits are zero |
| `gear` | Gear hash `h = (h << 1) + table[byte]` | masked hash is zero |
| `fastcdc` | FastCDC normalized chunking | stricter mask below avg, looser mask above |

All CDC baselines enforce the configured minimum and maximum. The last chunk
of an input may be shorter than the minimum.

## Outputs

| File | Contents |
|---|---|
| `run.json` | seed, scale, metadata model, environment, corpus manifest |
| `summary.json` | per-algorithm overall, per-category, per-workload, per-file results |
| `summary.md` | human-readable tables |
| `dedup.csv` | one row per algorithm/file/variant |
| `boundaries.csv` | every chunk boundary and BLAKE3 chunk ID (optional) |

See [`docs/EXPERIMENT.md`](docs/EXPERIMENT.md) for the fixed metric
definitions, dataset categories, workload definitions, fairness rules, and
current limitations.

## Layout

```text
src/chunker.rs   Chunker trait, ChunkerSpec, size constraints
src/fixed.rs     fixed-size control group
src/rabin.rs     Rabin fingerprint CDC
src/gear.rs      Gear CDC + deterministic table
src/fastcdc.rs   FastCDC normalized chunking
src/store.rs     unified deduplication store and metadata model
src/dataset.rs   synthetic corpus + external corpus loader
src/workload.rs  mutation workloads and unchanged ranges
src/metrics.rs   dedup / size / stability metrics
src/harness.rs   experiment orchestration (base pass, then variants)
src/sweep.rs     chunk-size sweep across target sizes
src/git.rs       Git object-database blob loader
src/history.rs   real adjacent-version reuse / resync evaluation
src/calibrate.rs mean-size calibration
src/evaluate.rs  G_d / G_s / G_c and Pareto dominance
src/pareto.rs    combined storage/stability/efficiency experiment
src/bpe.rs       BPE merge-rule training and chunking
src/phase2.rs    Rabin / BPE / Rabin+BPE / Rabin+custom tracks
src/journal.rs   model snapshots, updates, prequential records, rollback
src/phase3.rs    3-A online update loop and model drift
src/report.rs    JSON / Markdown / CSV writers
src/bin/         `cdc-lab` CLI
```

## Status

Phase 0 (harness) and Phase 1 tooling (existing CDC baselines, chunk-size
sweep, real Git-history corpus, real adjacent-version resync, mean-size
calibration, category-separated reports) are implemented. A provisional
real-data baseline is in `docs/BASELINE_20261203_git64m.md`.

A multi-category hold-out corpus with repository-level train/evaluation
separation is still needed before final Phase 1 conclusions. The corpus plan
and split rules are in [`docs/CORPUS_PLAN.md`](docs/CORPUS_PLAN.md).

Phase 2 **evaluation** is implemented (metric vector and Pareto fronts).
Phase 2-A **prototype** is implemented: Rabin, BPE Frequency, Rabin+BPE, and a
document-frequency custom candidate, plus BCR and merge-unit fragmentation.
On the provisional held-out split, BPE merging does not yet beat Rabin; see
[`docs/PHASE2A_BPE.md`](docs/PHASE2A_BPE.md). WordPiece, MDL, and the learned
hybrid remain unimplemented. See
[`docs/PHASE2_EVALUATION.md`](docs/PHASE2_EVALUATION.md).

Phase 3-A (deterministic model journal, prequential evaluation, change-pair
validation, bootstrap LCB gate, per-metric degradation limits, rollback, model
drift, repo-level split, held-out test evaluation, bootstrap provenance) is
implemented. Independent-repo smoke found that BPE rules trained on one
repository do not change chunk boundaries on others, so all candidate deltas
were zero: the gate could not yet be tested for accepting true improvements.
A positive control and a transferable candidate generator are needed first.
Phase 3-B–E remain design only. See
[`docs/PHASE3_ACTIVE_CDC.md`](docs/PHASE3_ACTIVE_CDC.md).

## License

MIT. See [`LICENSE`](LICENSE).
