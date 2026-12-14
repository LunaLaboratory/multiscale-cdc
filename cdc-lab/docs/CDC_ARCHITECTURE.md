# CDC architecture: frozen baseline and proposed extension layers

## B0 — Frozen baseline specification

`cdc-lab params` emits the machine-readable specification (`params.json`,
`params.md`). The frozen configuration used for all 3-A quality results is:

| value | current | layer | role |
|:---|:---|:---|:---|
| window_0..3 | 8, 32, 128, 512 | observation / scale | rolling fingerprint widths generating candidates |
| modulus_factor | 2 | observation / density | scales modulo; larger = sparser candidates |
| selection | fingerprint | selection | policy for choosing a candidate near target |
| min / avg / max | 4096 / 8192 / 65536 | constraint | lower bound / target / forced upper bound |

Total: **9 configuration values**. The report records `learned_weights=false`
and `attention_module=false`: there is no trained weight and no attention
module in the current CDC. These are knobs, not model parameters, and they are
held fixed across every 3-A comparison. The baseline results are preserved as
an immutable reference point.

## B1 — Feature layer (design only, not implemented)

The feature layer would extract information from the input around a candidate.
Candidate features under consideration: local byte entropy, repetition density,
local change density, prefix/suffix structure, and quantized rolling
fingerprint. Requirements: deterministic integer or fixed-point computation,
no floating-point dependence, bounded cost per candidate, and validity on
binary data as well as text. Per-feature cost must be measured before adoption.

## B2 — Attention layer (design only, not implemented)

The attention layer would assign importance weights to features when choosing
a boundary. A neural network is not required: deterministic integer or
fixed-point weighting is preferable for reproducibility in Metro/Compressor
style integrations. "Head" would mean an independently parameterized scoring
function over the same candidate set; determinism and cost must be specified
before any experiment. No new loss function is introduced at this point (3-B
remains deferred), so attention weights must initially be derived from the
existing metrics rather than trained.

## B3 — Scale layer (design only, not implemented)

The scale layer would choose the temporal/spatial observation scale. Current
behavior is four fixed windows (8/32/128/512). Fixed versus adaptive scale
selection must be compared separately; adaptive scale must not silently change
the candidate set used by the baseline comparison.

## B4 — Planned scaling experiments (design only)

| experiment | change | purpose |
|:---|:---|:---|
| A0 | current 9 values | baseline |
| A1 | attention parameters x2 | capacity effect |
| A2 | attention parameters x4 | scaling effect |
| A3 | heads only | parallel feature evaluation |
| A4 | scales only | observation-scale expansion |
| A5 | features only | representational capacity |
| A6 | integrate useful axes | combined effect |

Adoption criteria: test `G_data` improves; repo-bootstrap CI is maintained or
improved; non-source categories hold; compressed and uncompressed do not
regress; resync and no-resync bytes do not worsen; time/memory increase is
acceptable. Report parameter count against gain to judge cost-effectiveness.

## Two-track rule

Research A (data expansion: ZIP/TAR, audio/video remux and re-encode, image
metadata, unaligned relocated) and research B (capacity expansion: B0–B4) are
kept separate. Capacity experiments run first on the frozen dataset; any winner
is then revalidated on expanded data. Do not mix the two in one comparison.
The central question is not "how many times to scale attention" but "how to
represent and integrate the information needed for boundary selection".
