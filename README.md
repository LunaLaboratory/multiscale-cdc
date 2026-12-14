# multiscale-cdc

Research repository for **Multiscale CDC (MSCDC)**, a content-defined
chunking (CDC) design that generates boundary candidates from multi-scale
fingerprints and selects among them with a repetition-continuity score.

- Development codename: **Robin** (project nickname, not an algorithm name;
  it is not "Robin CDC", which would read as Rabin CDC).
- Code identifiers keep the name `multiscale`.

## Layout

| path | contents |
|:---|:---|
| `cdc-lab/` | experiment harness, CLI and all reports |
| `hashpotato/` | dependency-free cryptographic hash functions (SHA-2, SHA-3/SHAKE, BLAKE3) used for chunk identity |

`cdc-lab` depends on `../hashpotato`, so both directories are kept side by side
and the repository builds as-is.

## Build and test

```bash
cd cdc-lab
cargo test
cargo run --release -- params --min 4k --avg 8k --max 64k
```

## Status

B1 is frozen: repetition continuity is the production selection rule
(`algorithm_version=2`, `schema_version=1`). See `cdc-lab/docs/B1_FREEZE.md`
for the adopted rule, the evidence across three independent splits, the
bootstrap conditions, the final-chunk exception and the rollback paths.
Attention/head expansion and 3-B remain on hold.

## License

MIT (see `cdc-lab/LICENSE` and `hashpotato/LICENSE`).
