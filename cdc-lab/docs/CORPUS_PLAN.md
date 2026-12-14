# Phase 1 hold-out corpus plan

Status: **awaiting data paths**. The tooling now supports multiple
`--corpus DIR` and `--git-repo DIR` sources, but the final corpus must be chosen
and frozen before the official baseline.

## Goal

Build a multi-category corpus for CDC evaluation that is:

- broad enough to represent Metro / Compressor workloads,
- separated by repository/project between training and evaluation,
- reproducible from a manifest,
- free of the same repository's history on both sides of the split.

The provisional 64 MiB repository-history subset in
`BASELINE_20261203_git64m.md` is a harness validation, not the final corpus.

## Categories

| Category | Minimum target | Suggested source |
|---|---:|---|
| Git history | 2+ independent repositories, 100+ MiB each | local clones or mirrors |
| Source code | 64 MiB | working trees of repositories not used in Git-history training |
| Large binaries | 64 MiB | OS binaries, released executables, libraries |
| Archives | 32 MiB | `.tar`, `.zip`, `.gz`, package archives |
| Structured data | 16 MiB | database dumps, JSON/CSV exports |
| Media | 64 MiB | images, audio, video |
| Random | 32 MiB | deterministic generator with a recorded seed |
| Low entropy / repetitive | 32 MiB | zero padding, repeated blocks, generated logs |

Random and low-entropy data may be generated; they are worst-case checks, not
evidence about real content. Record the generator seed.

## Split rule

Split by **repository/project**, never by file alone.

```text
corpus/
  train/
    repos/          # clone paths or bare repositories
    files/          # source, binary, archive, structured, media
  eval/
    repos/
    files/
  manifest.csv
```

Rules:

1. A repository's Git history and its working tree must stay in the same split.
2. Do not put a fork, mirror, or near-copy of a training repository into eval.
3. Generated random/low-entropy data uses different seeds for train and eval.
4. Record every file/repository source and license in the manifest.
5. Before freezing, hash all eval files and check for exact duplicates against
   the training manifest.
6. Keep private data out of the repository; refer to it by local path only.

Suggested manifest columns:

```text
split,source_id,category,path_or_repo,bytes,sha256,license,notes
```

## Recommended initial split

Start with at least three independent repositories:

- `train`: repository A and repository B history + files
- `eval`: repository C history + files, never used for tuning

Add binary/archive/media categories to both sides from unrelated sources.
If only one repository is available, use its history for development and wait
for an independent repository before freezing eval. Do not report a
single-repository result as generalization.

## Commands

Multiple sources are appended into one corpus:

```bash
# Development / training-side measurement
cargo run --release -- run \
  --git-repo /data/repos/a --git-repo /data/repos/b \
  --corpus /data/files/train/source \
  --corpus /data/files/train/binary \
  --out results/train

# Hold-out evaluation
cargo run --release -- run \
  --git-repo /data/repos/c \
  --corpus /data/files/eval/source \
  --corpus /data/files/eval/binary \
  --out results/eval

# Mean-matched evaluation
cargo run --release -- run \
  --git-repo /data/repos/c --match-mean 37k \
  --out results/eval-37k

# Real adjacent-version evaluation
cargo run --release -- history \
  --git-repo /data/repos/c --max-commits 2000 --max-pairs 2000 \
  --match-mean 56k --out results/history-eval
```

`history` currently uses the first `--git-repo`; run it once per evaluation
repository.

## Sequence

1. Freeze the manifest, record the corpus fingerprint and Git HEAD, and record
   environment (OS, CPU, memory, storage).
2. Run fixed-size sweep on eval.
3. Run calibrated baseline at 37 KiB and 56 KiB targets.
4. Run real adjacent-version history on eval.
5. Report storage reduction, reuse, size distribution, resync coverage, and
   resync distance together.
6. Only then start Phase 2-A (BPE Frequency).

## Data still needed

- ~~Training/evaluation repository paths~~: resolved for Phase 3-A. Sixteen
  diverse OSS repos were cloned to `E:\cdc-lab-repos` with
  `--depth 300 --single-branch --no-tags`:
  git, cpython, TypeScript, ripgrep, bat, prometheus, redis, django, next.js,
  terraform, json, ImageMagick, pandas, protobuf, elasticsearch, kafka.
  Local independent repos also available: `D:\Workspace\main`, `E:\starail`,
  `E:\metro`, `E:\nekomakura.space`, `F:\rail-id`, `E:\Lang`.
- Binary/archive/media/structured sources with licenses: partially covered by
  ImageMagick, protobuf, json, and zip/png/pdf pairs in the cloned repos.
  A synthetic `random` category still comes from the generated corpus only.
- Confirmation that no private data may be committed (cloned repos are public;
  local repos are agent workspaces and must not be committed wholesale).
