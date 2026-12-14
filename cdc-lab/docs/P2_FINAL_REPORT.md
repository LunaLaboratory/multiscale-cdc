# P2 practical-optimization phase: final report

P2 is frozen here. The goal was to improve the practical throughput of the
Multi-scale + fingerprint-selection CDC without changing its output. All rows
below were evaluated with bit-for-bit candidate/boundary equality checks.

## Adopted / rejected

| optimization | scope | result | decision |
|:---|:---|---:|:---:|
| FastMod remainder | arithmetic / candidate generation | remainder 217.3 -> 147.2 ms; condition+push 102.9 -> 28.2 ms | adopted |
| Single-pass four windows + Vec union | candidate generation + union | 287.9 ms vs 189.1 ms | rejected |
| Unrolled warm-up/steady loops | rolling | 235.0 vs 193.1 ms in interleaved bench, p95 worse | rejected |
| Independent per-window Vec streams | candidate generation + union | 224.3 vs 174.9 ms | rejected |
| Interleaved four rolling states | rolling | 233.2 vs 149.1 ms | rejected |
| Independent streams 1/2/4/8, sequential | rolling | best 190.9 vs 212.5 ms (1.11x), p95 worse | rejected |
| std::thread parallel streams | rolling | 0.85x down to 0.39x | rejected |
| SIMD | — | no evidence of benefit | not started |

Only FastMod was adopted. Rejecting the other candidates is a result, not a
failure: the measurable headroom of exact optimizations in this implementation
is now bounded.

## Measurement method

- `cdc-lab bench`: variants in alternating order within one RUN, 2 warm-up +
  11 measured rounds, median / p95 / MAD, CPU / OS / rustc / profile / input
  BLAKE3 digest recorded, candidate sets asserted identical every round.
- `cdc-lab microprofile`: stage decomposition, 9–21 repetitions, median/p95.
- `cdc-lab streambench`: whole-file partitions into 1/2/4/8 streams,
  sequential and `std::thread`, interleaved, checksum equality asserted.
- Environment for the interleaved results: Windows / x86_64, AMD64 Family 25
  Model 120, rustc 1.98.1, release. Input digest
  `187ad0d1118b3797133007d7e4101f403e903add567e096e386dcf20ec164e9b467c6e31ac0019`.

Current baselines from the interleaved bench: rolling 149.1 ms, candidate
generation full path 174.9 ms (22.6 MiB / 810 pairs).

### Benchmark comparability caveat

`bench --mode rolling` reports 149.1 ms, while `streambench` with one stream
reports 212.5 ms for a nominally similar rolling workload. These numbers come
from different measurement paths: streambench builds its partition vectors and
folds checksums inside the timed region, groups whole files differently, and
runs under a different load. Their absolute values must not be compared
directly. Only comparisons *within* one invocation are used for decisions.

## Generated assembly (inspected once)

`cargo rustc --release --lib -- --emit=asm` was inspected for
`single_window_candidates`. The hot loop contains `imulq` / `mulq` and XOR /
add / sub instructions but **no hardware `div`**, confirming that FastMod
removed the per-position division. There is one `callq __udivti3` per function
invocation: `FastMod::new` performs a 128-bit division to compute the magic
constant, and it is currently rebuilt for every window of every file. Hoisting
that precomputation to once per run is a concrete future exact candidate, but
it is not adopted in this frozen phase.

## End-to-end timing

`cdc-lab e2e` on the same 27 validation repositories (810 pairs, 44.8 MiB of
old+new content) measured, in one run:

| stage | ms | share |
|:---|---:|---:|
| pair extraction (git log + blobs) | 22201.0 | 92.4% |
| candidate generation + chunking | 374.1 | 1.6% |
| BLAKE3 + dedup lookup | 261.4 | 1.1% |
| reuse / recovery metrics | 1202.0 | 5.0% |

Candidate generation is ~1.6% of this pipeline's wall time. Further rolling
optimization cannot materially improve end-to-end latency here; pair extraction
dominates. This is the strongest reason to freeze P2.

## Conditions for reopening P2

1. End-to-end profiling shows candidate generation becoming a material share
   (e.g. >10%) after pair extraction or evaluator changes.
2. A new hardware instruction or algorithm gives a concrete theoretical reason
   to expect a gain, verified with the same interleaved bench.
3. FastMod magic precomputation is hoisted out of the per-file path and
   measured with bit-for-bit equality.
4. Any behavioral change (different boundaries) gets a new independent test
   set before a quality claim.

Until then the current configuration is kept. No new loss function, no new CDC
mechanism, and 3-B remains deferred.
