# Exact-optimization ledger (3-A practical phase)

All rows below preserve candidate sets and chunk boundaries bit-for-bit unless
marked otherwise. Quality evaluation on 27 development-validation and 12 held-out
test repositories is reused across exact rows; it is not re-run for every entry.

Scope classification: `arithmetic` (one operation), `rolling` (fingerprint
update only), `candidate generation` (update + condition + candidate set),
`union` (merging streams), `full path` (all stages), `end-to-end` (CLI run).

| version | scope | candidate generation, median | quality | decision |
|:---|:---|---:|:---:|:---:|
| Baseline: per-window union, hardware `%` | candidate generation | 189.1 ms (9 iterations) | reference | adopted |
| Single-pass four windows + Vec sort/dedup | candidate generation + union | 287.9 ms (9 iterations) | identical | rejected |
| FastMod remainder in the per-window path | arithmetic / candidate generation | 167.3 ms full path (21 iterations) | identical | adopted |
| Unrolled warm-up/steady loops | rolling | 235.0 ms median (interleaved bench) | identical | rejected |
| Independent per-window Vec streams | candidate generation + union | 224.3 ms median (interleaved bench) | identical | rejected |
| Interleaved four rolling states | rolling only | 233.2 ms vs per-window 149.1 ms | checksum identical | rejected |
| Independent streams (1/2/4/8, sequential/threads) | rolling only | best 190.9 ms vs 212.5 ms baseline | checksum identical | rejected (no meaningful gain) |

### Interleaved bench environment and results

`cdc-lab bench` runs variants in alternating order each round with 2 warm-up
rounds and 11 measured rounds, asserting identical candidate sets. Environment:
Windows / x86_64, AMD64 Family 25 Model 120 Stepping 0 (AuthenticAMD), rustc
1.98.1 (48a229cea 2026-09-01), release profile. Input digest
`187ad0d1118b3797133007d7e4101f403e903addf8037e2d53494b6da4bed6ce`.

| variant | median ms | p95 ms | MAD ms |
|:---|---:|---:|---:|
| current (BTreeSet per window + FastMod) | 174.9 | 244.1 | 17.7 |
| independent per-window Vec streams | 224.3 | 375.0 | 32.8 |
| unrolled warm-up/steady loops | 235.0 | 315.2 | 55.4 |

The current path wins on all three statistics. Both alternatives were rejected
despite bit-for-bit identical output.

A separate `--mode rolling` bench isolates the fingerprint update from candidate
storage and union, with the same input digest and interleaved order:

| variant | median ms | p95 ms | MAD ms |
|:---|---:|---:|---:|
| rolling per-window | 149.1 | 198.0 | 10.1 |
| interleaved four rolling states | 233.2 | 284.0 | 9.2 |

Checksums are identical. Advancing four dependent states in one byte scan is
slower than separate passes, which is direct evidence against naively
interleaving the four windows for SIMD. A SIMD prototype should use independent
fingerprint streams and be judged against this per-window baseline.

Notes on comparability:

- Medians come from different runs and iteration counts; compare rows measured
  in the same `microprofile` invocation where possible.
- In the 21-iteration run, rolling-only was 162.1 ms and fastmod condition+push
  23.5 ms net; BTreeSet union 2.3 ms versus Vec-sort union 0.5 ms.
- The unrolled variant is marginally faster in median but has a worse p95
  (269.5 vs 241.9 ms) under machine load, so it is not adopted yet.
- Generated assembly has not been inspected. Findings are based on measured
  stage timings and exact-output verification, not on an assembly argument.

Rules for future entries:

1. Exact optimization: output boundaries unchanged; reuse the existing 27+12
   evaluation, verify candidate-set equality and report median/p95.
2. Behavioral optimization: boundaries may change; requires a new independent
   test set before any quality claim.
3. Never replace a slower optimization without recording its negative result.
