# Burn inference engine (`engram-burn`)

`crates/engram-burn` runs every local model of EngramDB: the uint8 MiniLM
embedding models, the NLI cross-encoder, the reranker and the T5 title
model. It is compiled in by the `burn` feature, which is on by default.
Since 0.11 it is the only local engine: ONNX Runtime, `ort` and `fastembed`
are gone from the build. The embedding backend is `burn` (or `auto`, which
uses it first); `onnx` is still accepted as an alias.

The engine reads the published ONNX model files (it parses the graph's
initializers; it does not run the graph). Phase 1 (#181) ported the embedding
models; phase 2 ported NLI, the reranker and T5 and removed ONNX Runtime.

## What it runs

| Provider string | Model file | Model id (fingerprint) |
|---|---|---|
| `all-minilm` / `onnx` / `all-minilm-l12` | `Xenova/all-MiniLM-L12-v2`, `onnx/model_uint8.onnx` | `onnx/all-MiniLM-L12-v2-u8` |
| `all-minilm-l6` | `Xenova/all-MiniLM-L6-v2`, `onnx/model_uint8.onnx` | `onnx/all-MiniLM-L6-v2-u8` |
| NLI (`[nli]`) | `Xenova/nli-deberta-v3-xsmall`, `onnx/model_quantized.onnx` | — |
| Reranker `jina-turbo-q` | `jinaai/jina-reranker-v1-turbo-en`, `onnx/model_uint8.onnx` | — |
| T5 titles | `Xenova/t5-small`, `onnx/{encoder,decoder}_model_quantized.onnx` | — |

An embedding provider with no local model (`nomic-embed-text`,
`mxbai-embed-large`) runs on Ollama; under `backend = "burn"` it disables
embeddings. An unknown reranker name falls back to `jina-turbo-q` with a
warning. 0.11 removed the models the engine does not run: the signed-int8
and fp32 MiniLM exports, the quantized 1024-dimension embedders, the fp32
NLI model and the other fastembed rerankers.

The engine reads the same files from the same model cache as the ONNX
Runtime path did, verifies them with `integrity::verify`, and records the same
model id. A store embedded by 0.10 needs no reindex.
Because the id (and so the embed digest) is the same, a plain `reindex`
after the upgrade re-embeds nothing. To make every vector of a store come from
one engine, run `engramdb reindex --embeddings-only --force`.
The reason: the id names the model, and the vectors differ from ONNX
Runtime's only by quantization rounding, by about as much as ONNX Runtime's
own vectors differ between batch sizes (see "Agreement" below).

## How it works

- **ONNX reader** (`onnx.rs`): reads the initializers (weights) of the ONNX
  file. The graph structure is fixed in code (`bert.rs`), in the graph's
  order of operations.
- **Integer matrix multiply** (`kernels/qgemm.rs`): the
  `DynamicQuantizeLinear` + `MatMulInteger` arithmetic of ONNX Runtime.
  Kernels: AMX (`tdpbusd`, through stable `asm!`), AVX-512 VNNI, AVX2,
  NEON (aarch64) and scalar. The fastest one the CPU supports is chosen
  once; `ENGRAMDB_BURN_ISA=scalar|avx2|vnni` forces a lower one (`scalar`
  and `avx2` apply to the float kernels on x86-64 too). AMX needs
  Linux's `arch_prctl(ARCH_REQ_XCOMP_PERM)`; without it the engine uses VNNI.
  Weights are packed once at load.
- **Thread team** (`team.rs`): a fixed group of threads runs the whole
  forward pass together. Each thread takes its share of each step and waits
  for the others at a barrier. One pass runs at a time per team.
- **Packed batches** (`bert/fast.rs`): the texts of a batch are packed
  without padding rows. Each text gets its own quantization range, so a
  text's vector is the same alone and in any batch, and the work grows with
  the total token count, not with batch size × longest text. A run holds at
  most `MAX_TOKENS_PER_RUN` (2048) tokens, about 18 MiB of buffers. The
  output stays packed: pooling reads each text's rows, so no
  `[batch, longest, hidden]` copy is made.
- **Shared run buffers**: Q, K, V, the attention context, the feed-forward
  activations and the residual inputs live in one area, because their lives
  do not overlap (see "Memory" below).
- **Streaming load** (`onnx.rs`): the file is read through a 64 KiB buffer.
  A tensor over 64 KiB stays in the file until its loader asks for it, so a
  load holds the packed weights plus one tensor, not the whole file and a
  decoded copy of it.
- **Shape checks**: every weight's shape is checked against `config.json`
  at load, because the kernels write through raw pointers into buffers
  sized from the config.
- **Float kernels** (`kernels/math.rs`, `kernels/attention.rs`): plain
  loops the compiler vectorizes, compiled once per x86-64 tier and chosen
  by `kernels::math::tier`. The AVX2 + FMA copy is a `fearless_simd`
  `kernel!`. The AVX-512 copy is a hand-written `#[target_feature]`
  function, because fearless_simd's `Avx512` level needs the whole Ice
  Lake feature set (VBMI, GFNI, SHA, ...) and Skylake-SP, Cascade Lake and
  Cooper Lake would drop to AVX2. Every other CPU, aarch64 included, runs
  the baseline copy without fused multiply-add, as it always has: FMA on
  aarch64 would change every vector it embeds, so it needs its own
  measurement and a reindex note. The int8 multiply keeps its own intrinsics: fearless_simd
  has no 4-way u8 dot product to i32 (VNNI `vpdpbusd`, NEON `udot`) and no
  AMX, and its u8 dot product returns u16, which 255 × 255 × 2 overflows.
- **Fused steps**: bias + GELU in the matrix multiply's epilogue,
  residual add + layer norm in one pass, attention per head with the
  softmax inside (`kernels/attention.rs`, register-blocked for head size 32).
- **fp32 path**: `model.onnx` runs on Burn's tensor API (Flex backend). It
  is the reference that checks the architecture against ONNX Runtime
  (cosine 1.000000). It is behind the crate's `fp32-reference` feature (on
  by default), and `engram-models` depends on the crate without it: Flex
  pulls in `gemm-f16`, which does not build for ARM Linux targets without
  the `fp16` CPU feature, and EngramDB only runs the uint8 models.

## Agreement with ONNX Runtime

Measured on the 31 documents and queries of `examples/data/embed_eval.json`
with ONNX Runtime 1.24.2 (Microsoft's release build).

| Comparison | Mean cosine | Min cosine |
|---|---:|---:|
| Burn vs ONNX Runtime, each text alone | 0.997569 | 0.990885 |
| ONNX Runtime batched (16) vs ONNX Runtime alone | 0.996117 | 0.989169 |
| Burn alone vs Burn in a batch | 1.0 (bit-identical) | 1.0 |
| Burn on 1 thread vs 3 threads | 1.0 (bit-identical) | 1.0 |

Retrieval quality against the fp32 reference (`ort-f32`), from the
`experiments/inference-engines` harness:

| Engine | Mean cosine to fp32 | P@1 | R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Burn uint8 | 0.979585 | 0.896 | 0.858 | 0.910 | 0.902 |
| ONNX Runtime uint8 | 0.979920 | 0.896 | 0.878 | 0.908 | 0.898 |

The plan's first gate was cosine ≥ 0.999 against ONNX Runtime. A quantized
model cannot meet that against an engine whose own vectors move by 0.99
when only the batch size changes. The gate used instead: agree with ONNX
Runtime as closely as ONNX Runtime agrees with itself, and keep the same
retrieval metrics. Until ONNX Runtime was removed,
`embeddings::burn::tests::burn_agrees_with_onnx_runtime` checked cosine >
0.985 per text.

The models ported in phase 2, against ONNX Runtime 1.24.2 on the same files
(the `*_parity` examples of `engram-burn` write the outputs a comparison
script reads):

| Model | Burn vs ONNX Runtime | ONNX Runtime vs itself | Speed (4 threads) |
|---|---|---|---|
| Reranker, 24 pairs | max score diff 0.022–0.035, Spearman 0.997–0.999, same top 5 | batch of 4 vs alone: max 0.058–0.084 | about 3.7× faster |
| NLI, 32 pairs (14–512 tokens) | max logit diff 0.56 (mean 0.12); 2 argmax changes, both near ties on 512-token pairs | graph optimizations on vs off: 0.44 (mean 0.10) | 1.56 s vs 3.64 s |
| T5 titles, 40 texts | 33 of 40 titles identical | 34 of 40 between two ONNX Runtime settings | 76 ms vs about 380 ms per title |

Each pair and each text is computed with its own quantization ranges, so a
score never depends on the other inputs of the call (Burn batch vs Burn
alone: identical).

## Speed and memory

4 vCPU Intel Xeon (Sapphire Rapids class: AVX-512 VNNI and AMX), 4
threads, release profile (fat LTO), `experiments/inference-engines`
harness, two rounds (`results-2026-11-30-r4`, `-r4b`). ONNX Runtime uses
AMX for its uint8 multiplies on this machine too.

| | Burn | ONNX Runtime |
|---|---:|---:|
| Load | 87–94 ms | 132–141 ms |
| First call | 1.8–7.2 ms | 2.8–3.8 ms |
| Query p50 / p95 | 1.05–1.10 / 1.4–5.5 ms | 2.03–2.19 / 2.9–3.0 ms |
| Document p50 / p95 | 10.9–12.0 / 21.0–23.7 ms | 14.7–14.8 / 20.5–21.0 ms |
| Batch of 16 documents p50 | 158–169 ms | 345–363 ms |
| Whole corpus, batches of 16 | 89–103 docs/s | 45–47 docs/s |
| RSS after load | 48 MiB | 87–88 MiB |
| Peak RSS | 80 MiB | 503–504 MiB |

So: about 2× faster for a query and for batches, about 1.3× faster for one
document, a quarter less memory after load, and a fifth of the peak. The
document p95 is the same within this host's noise: when both engines run
in turn in one process after a 200 ms pause, the p95 is 28.1 ms (Burn)
and 28.7 ms (ONNX Runtime). The first-call column is noisy for both: the
harness's own tokenizer starts rayon's global pool on its first call.

ARM (aarch64) was checked for correctness, not speed: the crate's tests
pass under QEMU (the NEON matrix kernel equals the integer reference), and
its vectors agree with the x86 build at cosine ≥ 0.9946 (mean 0.998 for
documents, 0.9998 for queries). They are not bit-identical: the integer
parts are exact on both, but the float steps round differently (no fused
multiply-add in the baseline copy), and quantization magnifies that.

Not measured: speed on AVX2-only and ARM CPUs. On this machine the forced AVX2
kernel takes about 2.6–3.1 ms per query, slower than ONNX Runtime with AMX;
an AVX2 host's ONNX Runtime would also use AVX2, so that comparison has to
be made on such a host.

## Memory

`examples/mem_profile.rs` prints RSS, its heap part and the peak after each
stage (`cargo run --release -p engram-burn --example mem_profile`; `DUMP=`
writes every vector, to check a change leaves them bit-identical). In MiB,
same 4 vCPU host:

| Stage | Before | After |
|---|---:|---:|
| Load: peak | 72 | 41 (encoder) / 46 (with tokenizer) |
| Embedder loaded (RSS) | 69–74 | 46–48 |
| Peak over the eval corpus and a 64-text call | 100 | 70–71 |
| Harness: RSS after load / peak | 69 / 100 | 48 / 80 |

Three changes, each measured alone, vectors bit-identical after each:

1. **One area for the run buffers.** The pass used ten `[tokens, hidden]`
   f32 tensors; now five. Q, K, V and the context take four slices of one
   area; the feed-forward activations (`[tokens, 4 × hidden]`) reuse the
   whole area, because Q, K, V and the context are dead by then and the
   context is already quantized into `qa`; the multiply output that feeds
   each residual LayerNorm (`tmp`) reuses the first slice. Peak over the
   corpus: 100.7 → 86.0. The views come from one raw pointer
   (`Shared::from_raw`), so no borrow of the area invalidates another.
2. **Streaming load.** Before, the whole 33 MB file was read, every
   initializer copied out of it, and each copied again before packing. Now
   large tensors are read on demand. Load peak: 72 → 41.
3. **Packed output.** `forward_rows` returns the packed rows and the pooling
   reads them, instead of a zero-padded `[batch, longest, hidden]` copy. On
   the eval corpus this changes little; it bounds the case the review found:
   one long text plus many short ones in one run.

What is left: the packed weights (~21 MiB) and the uint8 word table
(~11.7 MiB) are the encoder's 40 MiB; the tokenizer adds ~5 MiB. Between
calls, glibc keeps freed run buffers in the heap once its dynamic mmap
threshold has risen (RSS settles ~20 MiB above the loaded figure in a
long-lived process); the daemon fixes the threshold (`fix_mmap_threshold`),
which returns them.

## Changes that paid, in order

Starting point: the first working version took about 12 ms per query and
145 ms per document (ONNX Runtime: 2.2 and 15.8).

1. **Vectorized `exp`** (`kernels/math.rs`). The saturating `as i32` in
   `exp` kept the compiler from vectorizing it. The magic-number rounding
   trick (`x + 1.5·2²³`, then the float's bits) made GELU 4× faster
   (3.9 → 0.9 ns per value).
2. **Softmax rows padded with `-inf`** to a whole vector width, so no row
   has a scalar tail. A padded key's weight is exactly 0.
3. **Attention**: fixed-size arrays (no bounds checks), K transposed per
   head, multiply by 1/√d (as ONNX Runtime's fused attention does) instead
   of dividing.
4. **AMX kernel** for the uint8 multiplies: query 4.4 ms, document
   30.6 ms at that point.
5. **Thread team instead of a task per step** (`team.rs`). A 10-token query
   has 72 matrix multiplies of well under a millisecond; a rayon task per
   step cost a wake-up per step and was slower than one thread. With a team
   that meets at a barrier: query 1.1 ms, document 17.4 ms.
6. **Packed batches without padding**: batch of 16 376 → 194 ms, document
   11.9 ms.
7. **Named accumulators in attention**. With a 2-D accumulator array
   (`[[f32; 32]; 4]`) indexed in a loop, the fat-LTO release build kept the
   array on the stack; the `eval` profile (thin LTO) did not. Attention took
   1.5 ms in release and 0.92 ms in eval for 12 heads × 186 tokens. Four
   named arrays (`a0..a3`) fixed it: 0.94 ms in release. Measure kernels in
   the release profile, not only in `eval`.
8. **A barrier that sleeps after spinning**. The first call took 10–45 ms
   at random. A trace showed two team threads starting on one CPU in every
   slow run; `sched_yield` barely lets the other thread run. Now a member
   spins 5,000 times, then sleeps on a condition variable. First call:
   1.7–3.5 ms. 500 spins made a query 3× slower (members slept in ordinary
   steps).
9. **Tokenizing on the calling thread**. `Tokenizer::encode_batch` runs on
   rayon's global pool; its threads then spin on the cores the team needs.
   The engine calls `encode` per text (about 0.1 ms per document).

## Tried and rejected

- **Writing the float kernels in `fearless_simd` vector types** (`f32x16`
  and friends) instead of plain loops: GELU measured the same (0.90–0.94
  against 0.92–0.93 ns per value) with bit-identical output
  (`examples/fearless_gelu.rs`). The AVX2 dispatch moved to fearless_simd;
  the bodies stayed loops.
- **fearless_simd's `Avx512` level for the float kernels**: it is detected
  only on CPUs with the whole Ice Lake feature set, so pre-Ice Lake
  AVX-512 servers lost their AVX-512 copy. That copy stays hand-written.
- **fearless_simd's `dispatch!` for the float kernels**: it runs the body in
  a closure that reads the arguments from its captures, which lost the
  slice parameters' `noalias` facts. The attention tile then ran 11% slower
  (twice the instructions, 235 stack accesses instead of 36). `kernel!`
  makes an inner `#[target_feature]` function with the arguments as
  parameters and matches the old speed.

- **8 query rows per attention tile** (instead of 4): 12× slower on
  AVX-512; the tile no longer fits in registers.
- **Burn's own tensor ops for the uint8 path** (Flex backend): per-operation
  overhead and no integer matrix multiply. The earlier
  `experiments/inference-engines` runs measured Burn 0.21 at 8× slower per
  query and 11× slower per batch than ONNX Runtime.
- **Warming AMX on each thread at load** (`ldtilecfg` / `tdpbusd` once per
  thread): no effect on the first call. The cause was thread placement
  (item 8).
- **Flushing denormals to zero** (MXCSR FTZ/DAZ) during the pass: no
  change beyond noise. Same-length documents that seemed slower were host
  noise; their stage times all rose together.

## How to measure

```bash
# Engine alone: load, first call, query, document, batch of 16, per stage.
ENGRAMDB_BURN_PROFILE=1 cargo run --release -p engram-burn --example burn_bench
# Time per document by token count (deciles); ALL=1 prints each document.
ONLY=lengths cargo run --release -p engram-burn --example burn_bench
# Kernel timings (GELU, attention, softmax).
cargo run --release -p engram-burn --example kernel_bench

# Against ONNX Runtime (see experiments/inference-engines/README.md):
cd experiments/inference-engines
cargo build --release --target-dir target-engram-burn --features engram-burn
cargo build --release --target-dir target-ort --features ort
target-engram-burn/release/inference-engines bench engram-burn-u8 --out results-x
target-ort/release/inference-engines bench ort-u8 --out results-x
target-ort/release/inference-engines compare --out results-x
# Both engines in one process, called in turn on each input:
cargo build --release --target-dir target-ab --features ort,engram-burn
PAUSE_MS=200 target-ab/release/inference-engines ab engram-burn-u8 ort-u8
```

The cloud sandbox is a shared host: run each comparison at least twice, and
prefer the interleaved `ab` mode for tail latencies. With a pause under
about 100 ms, ONNX Runtime's threads are still spinning when the other
engine starts, which makes `ab` unfair to whichever engine runs second.
