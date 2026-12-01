## Speed

| Engine | Load (ms) | First call (ms) | Query p50 / p95 (ms) | Doc p50 / p95 (ms) | Batch-16 p50 (ms) | Cores busy (batch) | Corpus (docs/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| engram-burn-u8 | 94 | 7.2 | 1.10 / 5.46 | 10.9 / 21.0 | 169.2 | 3.4 | 102.7 |
| ort-u8 | 132 | 3.8 | 2.19 / 2.95 | 14.8 / 21.0 | 362.6 | 4.0 | 44.8 |
| ort-f32 | 333 | 17.2 | 3.79 / 6.67 | 29.6 / 46.9 | 636.3 | 3.9 | 24.9 |

## Memory and size

| Engine | RSS after load (MiB) | Peak RSS (MiB) | Weights file (MiB) | Binary (MiB) | Clean release build (s) |
|---|---:|---:|---:|---:|---:|
| engram-burn-u8 | 69 | 100 | 32.2 | – | – |
| ort-u8 | 87 | 503 | 32.2 | – | – |
| ort-f32 | 186 | 407 | 126.9 | – | – |

## Agreement and quality (reference: ort-f32)

| Engine | Mean cosine | Min cosine | P@1 | R@5 | MRR@10 | nDCG@10 | Determinism (distinct / trials) |
|---|---:|---:|---:|---:|---:|---:|---:|
| engram-burn-u8 | 0.979585 | 0.955743 | 0.896 | 0.858 | 0.910 | 0.902 | 1 / 30 |
| ort-u8 | 0.979920 | 0.960785 | 0.896 | 0.878 | 0.908 | 0.898 | 1 / 30 |
| ort-f32 | 1.000000 | 1.000000 | 0.896 | 0.889 | 0.908 | 0.900 | 1 / 30 |

4 threads available; mean document length 174 tokens (max 256).
