# B1-A.2 dataset: 40 new repository clusters

- Status: 40/40 acquired and verified; validation run complete, test held out
- Purpose: evaluate G1 (fingerprint guard) and G2 (fingerprint tie-break)
  against G0 (repetition only) on repository clusters disjoint from test4 and
  every earlier split
- Archives: `G:\cdc-lab-b1a2-archives` (one `.tar.gz` per cluster)
- Temporary work copies: `G:\monospace\cache\b1a2-clone-work` (deleted after
  each use; no working tree checked out, history only)
- Acquisition manifest: `G:\monospace\cache\cdc-lab-results\b1a2-clone\manifest.json`

## Split

| split | clusters | use |
|:---|---:|:---|
| validation | 12 | behaviour analysis, tie frequency, optional q choice |
| held-out test | 28 | final adoption decision, run once |
| total | 40 | |

No threshold is tuned on the test split. The registered G1/G2 use `q=0.5` only;
any quantile change must be frozen after validation and before test.

## Repository list

Category counts follow the requested balance. Each entry is one upstream
project; no fork or derivative of another entry is counted separately.

### Validation (12)

| cluster | upstream | category |
|:---|:---|:---|
| cpython | python/cpython | OS / language |
| wasmtime | bytecodealliance/wasmtime | OS / language |
| django | django/django | web / application |
| fastapi | fastapi/fastapi | web / application |
| elasticsearch | elastic/elasticsearch | infrastructure |
| prometheus | prometheus/prometheus | infrastructure |
| TypeScript | microsoft/TypeScript | dev tools / library |
| cmake | Kitware/CMake | dev tools / library |
| pandas | pandas-dev/pandas | data / science |
| content | mdn/content | non-source / mixed |
| pdf.js | mozilla/pdf.js | non-source / mixed |
| fd | sharkdp/fd | other |

### Held-out test (28)

| cluster | upstream | category |
|:---|:---|:---|
| git | git/git | OS / language |
| llvm-project | llvm/llvm-project | OS / language |
| micropython | micropython/micropython | OS / language |
| runtime | dotnet/runtime | OS / language |
| next.js | vercel/next.js | web / application |
| nuxt | nuxt/nuxt | web / application |
| phoenix | phoenixframework/phoenix | web / application |
| flask | pallets/flask | web / application |
| kafka | apache/kafka | infrastructure |
| redis | redis/redis | infrastructure |
| terraform | hashicorp/terraform | infrastructure |
| etcd | etcd-io/etcd | infrastructure |
| bat | sharkdp/bat | dev tools / library |
| ripgrep | BurntSushi/ripgrep | dev tools / library |
| json | nlohmann/json | dev tools / library |
| webpack | webpack/webpack | dev tools / library |
| polars | pola-rs/polars | data / science |
| datafusion | apache/datafusion | data / science |
| scikit-learn | scikit-learn/scikit-learn | data / science |
| matplotlib | matplotlib/matplotlib | data / science |
| ImageMagick | ImageMagick/ImageMagick | non-source / mixed |
| material-design-icons | google/material-design-icons | non-source / mixed |
| pandoc | jgm/pandoc | non-source / mixed |
| asciidoctor | asciidoctor/asciidoctor | non-source / mixed |
| jq | jqlang/jq | other |
| minio | minio/minio | other |
| caddy | caddyserver/caddy | other |
| nushell | nushell/nushell | other |

## Disjointness

None of these projects appears in test4 (50 clusters) or in the earlier
validation/test3/nonsource sets recorded in the project history. Clones use
`--no-checkout --depth 80 --single-branch`; only history is needed.

## Evaluation settings

The frozen B1 configuration is used, with G0, G1 and G2 rows:

```
cdc-lab feature-ablation --min 4k --avg 8k --max 64k \
  --windows 8,32,128,512 --modulus-factors 2 \
  --max-commits 80 --max-pairs 30 --history-max-file-bytes 131072 \
  --validation-git-repo <cluster> ... --out <dir>
```

Paired comparison is against G0 (`S1_rep_raw`), not A0, for the G1/G2 decision.
A0 and the other rows remain in the report for context.
