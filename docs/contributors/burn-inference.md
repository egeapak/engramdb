# Burn inference engine (`engram-burn`)

`crates/engram-burn` runs every local model of EngramDB: the uint8 MiniLM
embedding models, the NLI cross-encoder, the reranker and the T5 title
model. It is compiled in by the `burn` feature, which is on by default.
Since 0.10 it is the only local engine: ONNX Runtime, `ort` and `fastembed`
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
warning. 0.10 removed the models the engine does not run: the signed-int8
and fp32 MiniLM exports, the quantized 1024-dimension embedders, the fp32
NLI model and the other fastembed rerankers.

The engine reads the same files from the same model cache as the ONNX
Runtime path did, verifies them with `integrity::verify`, and records the same
model id. A store embedded by 0.9 with the default model needs no reindex.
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
  Kernels on x86-64: AMX (`tdpbusd`, through stable `asm!`), AVX-512 VNNI
  (`vpdpbusd`), AVX-VNNI (the 256-bit `vpdpbusd` of Alder Lake and later,
  and of some AMD servers), AVX2 (`vpmaddwd` on rows widened to i16, so no
  `vpmaddubsw` saturation) and scalar. On aarch64: the int8 matrix multiply
  (`ummla`, through `asm!` because its intrinsic is unstable), the dot
  product (`udot`, `vdotq_laneq_u32`) and plain NEON. The fastest one the
  CPU supports is chosen once; `ENGRAMDB_BURN_ISA` forces a lower one:
  `scalar`, `avx2`, `avxvnni`, `vnni`, `neon`, `dotprod` or `i8mm` (`scalar` and
  `avx2` apply to the float kernels on x86-64 too). AMX needs Linux's
  `arch_prctl(ARCH_REQ_XCOMP_PERM)`; without it the engine uses VNNI.
  Every kernel gives the same integers, and the tests check each one the
  CPU has against the scalar reference. Weights are packed once at load
  (`ummla` reads 8 bytes of k per column, the others 4).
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
  Cooper Lake would drop to AVX2. aarch64 runs the baseline copy with
  fused multiply-add (NEON always has it); no released version stored
  vectors from the copy without it, so no store needs a reindex. x86-64
  CPUs without AVX2 run the baseline copy without FMA. Attention's
  register tiles are 32 keys wide on AVX-512 and 16 below it (`tile_keys`):
  a 32-key tile spilled registers on AVX2 and NEON. Each output follows the
  same chain of operations at either width, so the results are identical.
  The int8 multiply keeps its own intrinsics: fearless_simd
  has no 4-way u8 dot product to i32 (VNNI `vpdpbusd`, NEON `udot`) and no
  AMX, and its u8 dot product returns u16, which 255 × 255 × 2 overflows.
- **Fused steps**: bias + GELU in the matrix multiply's epilogue,
  residual add + layer norm in one pass, attention per head with the
  softmax inside (`kernels/attention.rs`, register-blocked for head size 32).
- **fp32 path**: `model.onnx` runs on Burn's tensor API (Flex backend). It
  is the reference that checks the architecture against ONNX Runtime
  (cosine 1.000000). It is behind the crate's `fp32-reference` feature
  (off by default; CI compiles it through `--all-features`; the examples
  need `--features fp32-reference` with `MODEL_FILE=onnx/model.onnx`), and
  `engram-models` depends on the crate without it: Flex pulls in `gemm-f16`, which does not build for ARM Linux targets without
  the `fp16` CPU feature, and EngramDB only runs the uint8 models. It must
  stay off by default: the release build compiles every workspace default
  member together, so a default feature of this crate reaches the shipped
  binary (it did before PR 246 and added 1.8 MB of Burn code;
  CI's "Release binary has no Burn" step fails if it comes back).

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

### Across CPUs

GitHub's hosted runners, 4 threads, ONNX Runtime 1.24.2 (the Python wheel)
on the same host and the same inputs, two rounds per runner
(`experiments/hw-check/run.sh`). Each cell is Burn / ONNX Runtime, in ms
except NLI and T5 (seconds). Rerank is 24 pairs: Burn in one call / ONNX
Runtime one pair at a time / ONNX Runtime in one call (padded, as
`fastembed` called it in 0.10).

| CPU (int8 kernel) | Query p50 | Document p50 | Batch of 16 | NLI, 32 pairs | Rerank, 24 pairs | T5, 40 titles |
|---|---:|---:|---:|---:|---:|---:|
| Intel Xeon 6975P (AMX) | 1.2 / 2.15 | 12.4–13.2 / 15.1–15.4 | 184 / 385–393 | 1.74 / 2.85–2.90 | 400 / 448 / 1382 | 2.4–2.5 / 18.0–20.9 |
| Intel Xeon 8370C (AVX-512 VNNI) | 1.56–1.61 / 2.6 | 20.7–21.2 / 22.0–22.5 | 296 / 563–570 | 2.9–3.0 / 3.7–3.9 | 615 / 635 / 1825 | 3.2–3.4 / 13.1–13.2 |
| AMD EPYC 9V74, Zen 4 (AVX-512 VNNI) | 1.18 / 1.83–1.87 | 16.4–16.5 / 19.7–20.0 | 235 / 477 | 2.04–2.05 / 2.92–2.94 | 453 / 456 / 1335 | 2.25 / 9.4 |
| AMD EPYC 9V45, Zen 5 (AVX-512 VNNI)¹ | 0.75–0.77 / 1.40–1.62 | 9.1–9.3 / 11.8–11.9 | 126 / 302–308 | 1.31–1.32 / 1.90–1.99 | 280 / 290 / 920 | 1.8–1.9 / 7.2–8.0 |
| AMD EPYC 7763, Zen 3 (AVX2) | 2.95–3.25 / 3.36–3.37 | 42.4–42.6 / 42.9 | 606 / 933 | 4.13–4.16 / 4.18–4.19 | 976 / 913 / 2277 | 4.2–4.4 / 12.2 |
| Arm Neoverse-N2 (`ummla`) | 1.76–2.06 / 2.21–2.55 | 22.1–22.6 / 21.6–22.7 | 324–327 / 437–455 | 2.51–2.56 / 3.02–3.19 | 493–517 / 440–464 / 1201–1235 | 2.2–2.4 / 6.6–7.4 |

¹ Measured before the 16-key attention tiles (only one round of runners
had this CPU); the change does not touch the AVX-512 path.

Burn is faster or equal on every model and CPU in the way EngramDB calls
it. One document on Zen 3 and ARM is equal within the runners' noise. The
reranker is 7–12% slower than ONNX Runtime fed one pair at a time on Zen 3
and ARM, but the engine reranks its candidates in one call, where ONNX
Runtime pads every pair to the longest and takes 2.3–2.5× as long. The
reranker's ALiBi bias is computed in place, not read from a matrix: no
speed change measured, but it removes a `len × len` scratch per thread.

Agreement on every runner: embedding cosine Burn vs ONNX Runtime mean
0.993 (documents) and 0.999 (queries), the same as ONNX Runtime batched vs
alone; NLI argmax 31–32 of 32, logit max diff ≤ 0.63; reranker top 5
identical, Spearman ≥ 0.996; T5 31–33 of 40 titles identical (ONNX Runtime
against itself: 34). ARM vectors are not bit-identical to x86 ones: the
integer parts are exact on both, but the float steps round differently and
quantization magnifies that. The ARM kernels were first checked under QEMU
(`cargo nextest run -p engram-burn --target aarch64-unknown-linux-gnu`).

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
10. **Kernels for the CPUs most users have** (measured on GitHub's runners,
    see "Across CPUs"). The AVX2 kernel widens each row to i16 once and
    uses `vpmaddwd` over 8 blocks of 8 columns: on Zen 3 a query went from
    slower than ONNX Runtime to faster. AVX-VNNI gets its own 256-bit
    kernel. On ARM, `udot` and then `ummla` replaced the widening NEON
    kernel (Neoverse-N2 query 8.6 → 1.8 ms, NLI 9.6 → 2.5 s).
11. **Attention tiles of 16 keys below AVX-512**: the 32-key tile spilled
    on AVX2 and NEON.
12. **FMA in the aarch64 float kernels.**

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

- **AVX2 weights stored widened to i16** (so the kernel widens only the
  rows): no speed change, twice the weight memory.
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
# int8 multiply per kernel the CPU has (GMAC/s).
cargo run --release -p engram-burn --example qgemm_bench
# Every model against ONNX Runtime on this host (needs Python and the staged models).
experiments/hw-check/run.sh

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


## Intrinsics & Kernel Audit (2026-12)

Interleaved A/B results on `engram-kernels` and `engram-infer` (`00_base → Phase 1`,
zero `unsafe` in `engram-infer`, 100% bit-identical):

- **Kept:**
  - `Linear::U8::forward` → explicit SIMD `math::quantize_rows_fast` (AVX-512 / AVX2 / NEON) + branchless `exp` clamp (`quantize_rows_fast`: **−14.7%**).
  - `qgemm`: 64B `Align64` + contiguous sub-panels (`8`/`16`/`64`), `MaybeUninit` AMX tile, 4×16 NEON (`qgemm Avx2`: **−6.9%**, `infer query`: **−20.0%**, `infer doc`: **−8.3%**).
  - `PackedWeights::pack`: SSE2 4×8 byte transpose + fast `pack_nt` (**−83.0%, 5.88×**).
  - T5: multiversioned 4-row LM-head SIMD, `head_general_safe`/`single_query_attention`, fused `Epilogue::Relu`, 3-pass `add_layer_norm`, delegated norms (`t5_encode`: **−34.5%**, `t5_generate`: **−30.2%**, `t5_lm_head`: **−32.1%**).
  - Memory: drop duplicate `weight_nt`/`col_sums` via `PackedWeights::unpack_nt` (**−30.0 MiB RSS**) + alias `PassBuffers` into one `work` arena (**−15.0 MiB RSS**); `infer_bench` Peak RSS `121.6 → 74.8 MiB` (**−38.5%, −45.7 MiB**).
- **Reverted (Rule Zero):**
  - `SpinBarrier` cache-line padding: in noise on 2 HT vCPUs (shared L1d); revisit on ≥4 physical cores.
  - `_mm_prefetch(w + 256)` in `x86::avx2` QGEMM K-loop: **+0.4% warm regression** once sub-panels became contiguous.
  - Direct `usize as f32` in `attention::fuse_score_epilogue` ALiBi loop: AVX2 has `vcvtdq2ps` (`i32 -> f32`) but no `u64 -> f32`, so converting `usize` directly scalarized the entire 16-wide division + ALiBi + max loop on x86-64 AVX2 (`head_general_alibi_d32_n200`: +19.0%, end-to-end reranker: +2.8–3.6% slower). Casting distances through `i32` before `f32` restores AVX2 vectorization while staying bit-identical.

### Intel Mac (Core i5-8600, 6 cores, AVX2) — `42b40ba2` vs `9677a24b` + ALiBi `i32` fix

Paired runs (`QUICK=1`, bit-identical hashes verified on AVX2 & scalar on Intel and scalar/NEON/`dotprod` on M1 Pro; median of `fix/old` across pairs):

| Model / Engine | 1T (3 pairs) | 4T (3 pairs) | 6T (2 pairs, best old → fix) |
|---|---:|---:|---:|
| `embed-burn` | 1039.6 → 1036.5 ms (**0.994×**, 3/3) | 297.2 → 295.7 ms (**0.988×**, 2/3) | 224.8 → 228.1 ms (1.012×) |
| `embed-engw` | 1040.2 → 1044.2 ms (**0.997×**, 2/3) | 295.5 → 295.5 ms (**1.004×**, 1/3) | 264.8 → 244.3 ms (0.786×) |
| `rerank-burn` | 1667.7 → 1598.7 ms (**0.957×**, 3/3) | 479.9 → 462.1 ms (**0.961×**, 3/3) | 370.4 → 345.6 ms (**0.943×**, 2/2) |
| `rerank-engw` | 1650.0 → 1559.2 ms (**0.951×**, 3/3) | 464.9 → 435.2 ms (**0.936×**, 3/3) | 352.2 → 330.5 ms (1/2) |
| `nli-burn` | 465.0 → 429.9 ms (**0.918×**, 3/3) | 131.1 → 125.1 ms (**0.954×**, 3/3) | 101.1 → 96.5 ms (**0.968×**, 2/2) |
| `nli-engw` | 469.1 → 425.3 ms (**0.907×**, 3/3) | 128.6 → 121.2 ms (**0.938×**, 3/3) | 97.4 → 92.6 ms (1/2) |
