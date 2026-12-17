# Inference benchmarks and CodSpeed

This page covers the Criterion benchmarks of the pure-Rust inference stack
(`engram-kernels`, `engram-burn`, `engram-infer`), the CodSpeed workflow that
runs them on every pull request, a baseline, and where the time goes.

For the rules on changing a hot path, read
[performance-conventions.md](./performance-conventions.md) first. For the
kernel history and the ideas already rejected there, read
[burn-inference.md](./burn-inference.md).

## The benches

| bench | what it times | needs models |
|---|---|---|
| `crates/engram-kernels/benches/kernels.rs` | int8 GEMM (the MiniLM projection and feed-forward shapes, plain and with GELU), weight packing, activation quantization, residual + layer norm and RMS norm, GELU, softmax, uint8 and f32 row dot products (T5's tied output layer), attention (head size 32, and the biased general kernel with heads of 64), and a whole MiniLM-L12 encoder pass (query of 16 tokens, document of 128, packed batch of 4 × 64) | no: synthetic weights and inputs |
| `crates/engram-burn/benches/models.rs` | every local model end to end, tokenization included: MiniLM-L12 query, document, batch of 16 and model load; NLI one pair and 8 pairs; reranker one query × 10 documents; T5 one title (up to 16 tokens) | yes |
| `crates/engram-infer/benches/encoder.rs` | the `engw` encoder on MiniLM-L12: query, document, batch of 16, and the ONNX conversion | yes |

Inputs come from `examples/data/embed_eval.json`, the corpus the inference
examples already use, so a number here can be compared with
`burn_bench` / `embed_bench`.

Every bench runs on **one thread** by default (`Team::new(1)` in the kernel
bench, `ENGRAMDB_BENCH_THREADS`, default 1, in the model benches). One thread
measures the kernels and not the scheduler. Set `ENGRAMDB_BENCH_THREADS=4`
to time the team.

The model benches read the EngramDB model cache
(`ENGRAMDB_MODEL_CACHE_DIR`, else `~/.cache/engramdb/models`) and download
nothing. A model that is not cached skips its benches with a note on stderr.
`ENGRAMDB_BENCH_REQUIRE_MODELS=1` makes a missing model a failure; CodSpeed
sets it.

```bash
cargo bench -p engram-kernels --bench kernels
cargo bench -p engram-burn --no-default-features --bench models
cargo bench -p engram-infer --bench encoder
# One group only, with a shorter run:
cargo bench -p engram-kernels --bench kernels -- attention --measurement-time 3
```

`--no-default-features` on `engram-burn` leaves out the fp32 Burn reference
path, as EngramDB builds the crate.

`cargo bench` and `cargo codspeed build` use `[profile.bench]`: `opt-level = 3`
like release, but no LTO and 16 codegen units (fat LTO takes too long to link
for iteration; see the comment in `Cargo.toml`). Fat LTO has changed how a
kernel keeps its tile in registers before (`.claude/CLAUDE.md`), so confirm a
result that depends on code generation (an attention tile, a GELU loop) with a
`--release` build, as `burn_bench` / `embed_bench` do, before you believe it.

## CodSpeed

The workspace's `criterion` dependency is `codspeed-criterion-compat`
(renamed to `criterion`). A plain `cargo bench` runs Criterion itself, so
nothing changes locally. `cargo codspeed build` builds the same benches for
CodSpeed.

`.github/workflows/codspeed.yml` builds and runs the three benches above in
CodSpeed's **CPU simulation** mode on every pull request and every push to
`master`, and uploads the results to the CodSpeed app installed on the
repository. The upload uses OIDC, so the repository needs no token secret.
Before this workflow, the app was installed but nothing uploaded, and the
CodSpeed check on every commit stayed queued.

What the simulation means for these numbers:

- It runs each benchmark under Valgrind and counts instructions and cache
  misses. A result does not depend on how busy the runner is, so a change of
  a few percent is visible.
- Valgrind offers no AVX-512, VNNI or AMX. The int8 kernels run their AVX2
  versions there. The faster levels are covered by CI's `simd-levels` job for
  correctness, and are measured by hand.
- The simulation runs threads one after another, so the workflow pins every
  team to one thread.
- The models come from CI's model cache (restored, never saved), with
  `.github/scripts/stage_bench_models.sh` downloading any repository the
  cache lacks.

To run the CodSpeed build locally:

```bash
cargo install --locked cargo-codspeed@6.1.0
cargo codspeed build -m simulation -p engram-kernels -p engram-infer
cargo codspeed build -m simulation -p engram-burn --no-default-features
```

The other Criterion benches in the workspace (`benches/*.rs`,
`engram-dashboard`'s `dashboard_graph`) also compile against the CodSpeed
layer but are not in the workflow: they build LanceDB stores in their setup,
which is slow under Valgrind, and much of what they time is file and index
I/O, which the simulation does not count. Add a pure-CPU group of them to the
workflow with a filter if one becomes worth tracking.

## Baseline (2026-12-17)

Intel Xeon (Sapphire Rapids, 4 vCPU cloud VM, AMX and AVX-512 VNNI active),
`cargo bench` (the bench profile, above), median of Criterion's samples. The hotspot shares below come from a `--release` build. The VM is noisy: treat
differences under 10% between runs as noise.

### Models, end to end

| bench | 1 thread | 4 threads |
|---|---|---|
| `embed_minilm_l12/query` | 1.27 ms | 0.95 ms |
| `embed_minilm_l12/doc` | 12.3 ms | 5.5 ms |
| `embed_minilm_l12/batch16` | 380 ms | 157 ms |
| `load/minilm_l12` | 33.7 ms | 34.8 ms |
| `nli_deberta_xsmall/pair` | 2.68 ms | 1.64 ms |
| `nli_deberta_xsmall/pairs8` | 917 ms | 295 ms |
| `rerank_jina_turbo/query_x10` | 352 ms | 101 ms |
| `t5_small/title16` | 104 ms | 38.7 ms |
| `engw_minilm_l12/query` | 1.26 ms | 0.73 ms |
| `engw_minilm_l12/doc` | 12.8 ms | 4.5 ms |
| `engw_minilm_l12/batch16` | 387 ms | 132 ms |
| `engw_minilm_l12/convert_onnx` | 94.8 ms | 91.6 ms |

On one thread `engram-infer` and `engram-burn` are now equal on MiniLM
(within 4%). The gap recorded after PR #192 (queries 10–20% slower) is gone.
On four threads `engram-infer` is 15–23% faster than `engram-burn` on the
same model: see "Hotspots" below.

### Kernels (one thread, MiniLM-L12 shapes)

| bench | time |
|---|---|
| `qgemm/proj_384x384` query16 / doc128 | 4.1 µs / 32 µs |
| `qgemm/ffn_up_384x1536` query16 / doc128 | 13.5 µs / 136 µs |
| `qgemm/ffn_down_1536x384` query16 / doc128 | 11.4 µs / 74 µs |
| `qgemm/ffn_up_gelu/doc128` | 290 µs |
| `pack/pack_384x1536` | 99 µs |
| `elementwise/quantize_rows/doc128x384` | 15 µs |
| `elementwise/add_layer_norm/doc128x384` | 18.6 µs |
| `elementwise/add_rms_norm/doc128x384` | 10.3 µs |
| `elementwise/gelu/doc128x1536` | 169–185 µs |
| `elementwise/softmax/12x128` | 1.1 µs |
| `elementwise/dot_u8_rows/t5_lm_head` (32,128 × 512) | 3.9 ms |
| `elementwise/dot_f32_rows/t5_lm_head` (32,128 × 512) | 3.5 ms |
| `attention/minilm_12x32` query16 / doc128 | 30 µs / 434 µs |
| `attention/biased_6x64` query16 / doc128 | 17 µs / 436 µs |
| `encoder_pass/minilm_l12/query16` | 1.85 ms |
| `encoder_pass/minilm_l12/doc128` | 13.8–14.5 ms |
| `encoder_pass/minilm_l12/batch4x64` | 26.7–27.4 ms |

## Hotspots

Where a MiniLM-L12 document's time goes on one thread
(`ENGRAMDB_BURN_PROFILE=1 ENGRAMDB_BURN_THREADS=1 burn_bench`, all 60 eval
documents, average 26 ms each):

| stage | share |
|---|---|
| attention | ~45% |
| GELU | ~20% |
| int8 GEMM | ~19% |
| activation quantization | ~8% |
| residual + layer norm | ~3% |

What each one is, and what is known about it:

1. **Attention** is the largest cost for documents, because it grows with
   the square of the token count. The head-size-32 kernel reaches about
   58 GFLOP/s on one core at 128 tokens, under half of the core's FMA peak.
   The tile is 4 query rows × 32 keys (8 accumulators), which is just enough
   to cover the FMA latency; softmax adds about 15% on top. Any change that
   keeps every output's chain of operations (tile shape, row count, K
   transpose) keeps the vectors bit-identical, but the comment in
   `attention.rs` records that 8 rows ran 12× slower on AVX-512 when the
   compiler spilled the tile. A rework needs the `attention` group of the
   kernel bench and an assembly check.
2. **GELU** costs more than the feed-forward multiply that produces it
   (`qgemm/ffn_up_gelu` is 290 µs against 136 µs without GELU). The loop is
   vectorized (AVX-512, one vector per step). Its cost is the exact-erf
   form: both erf polynomials and an `exp` for every value, then a select.
   Skipping a branch per vector would be bit-identical but only pays when all
   16 values fall in one branch, which feed-forward activations rarely do.
3. **int8 GEMM** runs at 550–980 GMAC/s on one core with AMX. It is no
   longer the main cost.
4. **Quantization** is bound by `vdivps`: the value is divided by the scale,
   not multiplied by its reciprocal, because that is what ONNX Runtime does
   and the result must match it bit for bit. A reciprocal with a correction
   step was not tried: proving it gives the same integer for every input is
   the hard part.
5. **NLI** (DeBERTa) is the slowest model per call: 8 pairs take 0.92 s on
   one thread, 0.3 s on four. `nli_parity`'s profile puts 34% in attention
   (with the relative-position bias) and 39% in stages the profile does not
   name yet. Naming those stages is the first step before optimizing it.
6. **T5's output layer.** Each generated token scores the decoder state
   against all 32,128 rows of the uint8 shared embedding table
   (`dot_u8_rows_f32`): 3.9 ms on one thread, so about 60% of a 16-token
   title (`t5_small/title16`, 104 ms). The uint8 kernel is slower than the
   f32 one on four times as much data (3.5 ms), so it is bound by the
   u8 → f32 conversions, not by memory. Its accumulators are 8 lanes wide
   even at the AVX-512 tier, and the lane count fixes the summation order:
   a wider or integer kernel changes the logits by rounding, which can flip a
   near-tie in the argmax and change a title. That needs
   `title::t5::tests::eval_titles_are_pinned` and `t5_parity` before and
   after, and a declared output change if any title moves.
7. **The team on four threads.** At four threads `engram-burn`'s MiniLM is
   15–23% slower than `engram-infer`'s on the same model and kernels (query
   0.95 vs 0.73 ms, document 5.5 vs 4.5 ms, batch of 16 157 vs 132 ms), while
   the two are equal on one thread. The difference is in how each crate
   splits the pass across the team. This is the most promising lead for the
   default build, which runs `engram-burn` on every core.

### Tried and rejected in this pass

| idea | result |
|---|---|
| GELU in blocks of 32 values (two AVX-512 vectors per step, to overlap the `erf`/`exp` chains) | 16% slower on `gelu/doc128x1536` (185 vs 169 µs); no change on `ffn_up_gelu`. Reverted. |
| Reranker runs of at most 512 tokens instead of 2048 (as `engram-infer`'s `embed_batch` does) | On one thread a batch of 24 pairs went from 15% slower than pair by pair to equal, but on four threads the batch got slower (≈330 vs ≈265 ms). Not kept: the default build runs on every core. Output was identical. |
