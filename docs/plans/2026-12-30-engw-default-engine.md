# One inference engine: `.engw` models by default

> **Status: IN PROGRESS** on `feat/engw-engine`. Target: 0.13. Phase 1 stands
> alone and can ship in a 0.12 patch, because `engramdb train` needs it.
>
> | Phase | State |
> |---|---|
> | 1 Model releases | open |
> | 2 Embeddings | open; the results are equal already |
> | 3 Reranker | engine done, bit-identical; the switch waits for phase 1 |
> | 4 Titles | open |
> | 5 NLI | engine done, bit-identical; the switch waits for phase 1 |
> | 6 Remove `engram-burn` | open |

## Goal

1. Publish the default models as `.engw` files.
2. Run them on `engram-infer`, and remove the `engram-burn` crate.
3. Keep every result the same, so that nobody has to reindex.
4. Keep Burn only in `engram-train`, where the LoRA training needs it.

## Where v0.12.1 stands

- **The release binary has no Burn in it.** #246 removed it, and CI fails when
  `burn` is back in the build graph. The crate `engram-burn` is still linked,
  but only its own kernels: the name is history.
- **The binary carries two engines.** `engram-burn` runs all four built-in
  models from their ONNX files. `engram-infer` runs `.engw` files, and only
  those that a user trained and activated. Both use `engram-kernels`.
- **`engram-train` ships with Burn**, for five platforms, in every release.
- **No base `.engw` is published.** `engramdb train embed`, `rerank` and `nli`
  all require `--base <model.engw>`. Only `cargo xtask engw` makes one, so a
  user who installs `engram-train` cannot train without a checkout.

## Could `engram-infer` replace `engram-burn` in v0.12.1?

Measured on 2026-12-30 with v0.12.1, on the default model files and the texts of
`examples/data/embed_eval.json` (60 memories, 48 queries).

| Model | Converts to `.engw` | Result against `engram-burn` |
|---|---|---|
| Embeddings, MiniLM-L12 | yes, 32.0 MiB | **Same.** Largest difference of a vector component 1.3e-7. The top 10 is the same, in the same order, for all 48 queries, also with new query vectors on old document vectors. |
| Titles, T5-small | yes, 230.8 MiB (f32) or 58.0 MiB (u8) | **Different.** 54 of 60 titles are the same with f32, 39 of 60 with u8. |
| Reranker, jina turbo | **no** | The converter expects position embeddings; this model has ALiBi biases and a gated GELU. |
| NLI, DeBERTa-v3-xsmall | **no** | The converter does not know the tensor names, and `engram-infer` has no disentangled attention. |

`format.rs` lists model kinds for JinaBERT and DeBERTa, and the crate docs name
both models. No conversion or forward pass for them exists.

Why T5 differs: the converter turns the quantized weights into f32 and, for u8,
quantizes them again with other ranges. The MiniLM converter keeps the
published integers.

Speed, median per text in the same run, on an Apple Silicon laptop under load,
so only large differences mean something:

| | `engram-burn` | `engram-infer` |
|---|---|---|
| Document | 50.3 ms | 48.6 ms |
| Query | 14.2 ms | 16.0 ms |
| Title, f32 | 157 ms | 116 ms |
| Title, u8 | 157 ms | 43 ms |

`docs/contributors/benchmarks.md` has the controlled numbers for MiniLM: equal
on one thread, `engram-infer` 15–23% faster on four.

## Decisions

**D1. Port the missing models to `engram-infer`; do not teach `engram-burn` to
read `.engw`.** Trained models already need `engram-infer`, so the other way
would keep two engines.

**D2. `unsafe` stays in `engram-kernels`.** That crate exists for this: it holds
every SIMD kernel and the thread team behind safe functions. New model shapes
extend `encoder_pass::run_u8_encoder_pass` there, and `engram-infer` stays
`#![forbid(unsafe_code)]`. (Ege, 2026-12-30: loosen the rule or use a kernel
crate with safe wrappers.)

**D3. The published integers stay.** A converter copies the uint8 / int8 weights,
scales and zero points of the ONNX file and does not quantize again. T5 is the
exception (D6).

**D4. The model ids stay** (`onnx/all-MiniLM-L12-v2-u8`). `EngwModelSpec` uses
the same id already, and the measurement above supports it. Changing the id
would make every store ask for a reindex for nothing.

**D5. The models have their own releases** (Ege, 2026-12-30), so that a model can
change without an EngramDB release, and the other way round:

- GitHub releases with tags `models-v<n>` carry the `.engw` files, their
  `tokenizer.json`, checksums and the licenses. `release.yml` runs on `v*` and
  ignores them. They are never marked "Latest".
- A small crate with its own version holds the catalog (name, release, file,
  size, SHA-256, source, license) and the download into the shared model cache.
  It is a crate of descriptions, not of weights: crates.io takes at most 10 MB
  per crate. The name `engram-models` belongs to the crate of the loaders, so
  this one is `engram-model-files`; the loaders depend on it.
- A CI job makes the files from the pinned ONNX files, so anyone can convert
  them and compare the bytes.

**D6. Titles need the same meaning, not the same words** (Ege, 2026-12-30). That
allows the u8 T5, which took 43 ms per title against 157 ms.

**D7. Each model switches alone, behind its gate.** A model that misses its gate
stays on `engram-burn`, and the crate stays until the last one has moved.

All upstream models (`all-MiniLM-L12-v2`, `ms-marco-MiniLM-L6-v2`,
`jina-reranker-v1-turbo-en`, `nli-deberta-v3-xsmall`, `t5-small`) are listed as
Apache-2.0 on Hugging Face. Each release names the source of each file and
carries the license.

## Phases

### Phase 1 — model releases, and base models for `engramdb train`

- The crate, the CI job and the first release `models-v1` of D5.
- Publish `minilm-l12.engw` (32.0 MiB) and `minilm-l6.engw` (21.7 MiB) with
  their `tokenizer.json`.
- Publish a MiniLM reranker base, `ms-marco-MiniLM-L-6-v2` (21.8 MiB). Training
  on the default jina reranker has to wait for phase 3.
- Checked on 2026-12-30: all three convert today, converting L6 twice gives the
  same bytes, and the released `engram-train` 0.12.1 trained an adapter on L6 and
  on the reranker (one epoch on a toy set, so this says nothing about quality).
- `engram-train`: `--base minilm-l12` takes a name as well as a path and finds
  the file in the model cache. `engram-train` stays offline, so
  `engramdb train` downloads a missing file before it starts it.
- `engramdb train` without the binary: name `brew install engram-train` in the
  error message. Drop the "make it from a checkout" note from the formula.

**Gate:** on a machine with only the two release binaries, `prepare`, `embed
--activate` and a reindex work from start to finish.

### Phase 2 — embeddings on `engram-infer`

- Turn the measurement above into a test in the `ml-models` group: L12 and L6,
  alone and in a batch, on every kernel level that CI covers.
- `[embeddings] backend = "burn"` and `"onnx"` keep parsing and mean "local".
- Load the published `.engw`. When it is missing but the ONNX file is cached
  (offline, an upgrade), convert that file in memory. `EngwEmbeddingProvider`
  can do this already.

**Gate:** each vector component within 1e-6 of `engram-burn`, the text-query
pins unchanged, no benchmark slower than noise, and
`cargo bench --bench memory_footprint -- --check` passes.

### Phase 3 — the reranker

- Kernel pass: ALiBi slopes and the gated feed-forward (`PassAttention::Alibi`,
  `PassFfn::GeGlu`).
- `.engw`: weights quantized per output (`<layer>.scales`,
  `<layer>.zero_points`), the slopes (`attn.alibi`) and the activation `GeGlu`.
  Version 1 stays: an older reader refuses such a file by its activation.
- `CrossEncoder::score_batch` packs pairs, with quantization ranges per pair.

**Gate:** the scores of `engram-burn`, and a batch gives the scores of single
pairs. **Result on an M1 Pro:** all 960 scores (48 queries × 20 documents) are
bit-identical, and 20 documents take 311 ms against 327 ms. The test is
`rerank::tests::engw_scores_equal_the_local_reranker`.

**Memory, M1 Pro** (macOS footprint of a process with only this model, idle after
hundreds of calls): reranker 107–114 MiB against 59–78 MiB, NLI 253–261 MiB
against 201–223 MiB. It does not grow with use. Most of the difference is there
right after loading, so load the tensors without a second copy of the file
before the switch, and run `cargo bench --bench memory_footprint -- --check`.

Left: switch the default loader when the file is published, and training on this
model (`engram-train` refuses it: Burn needs ALiBi and the gated feed-forward).

### Phase 4 — titles

- Convert T5 to u8 and use it.
- Measure the meaning, not the words: embed each old and new title and compare
  them with each other and with the memory they stand for.

**Gate:** over the 60 eval memories, the new titles are on average as close to
their memory as the old ones, and a person has read every pair that differs.
`eval_titles_are_pinned` gets new pins, as a declared change.

### Phase 5 — NLI

- Kernel pass: `PassAttention::Relative`, the disentangled attention with its two
  relative-position terms, on the existing `rel_bias` and `head_general`.
- `.engw`: the relative embeddings and the fp32 weights that project them
  (`rel.*`, `l<i>.rel_q`, `l<i>.rel_k`). Each machine computes the projections
  when it loads the model, as `engram-burn` does.
- Converter: DeBERTa's names, and int8 weights shifted to uint8 with their zero
  points. A GELU pooler in the scoring head.

**Gate:** as for the reranker. **Result on an M1 Pro:** all probabilities are
bit-identical, alone and in a batch, also for text that is too long or empty. The
fastest of 40 single pairs took 34 ms against 36 ms (the laptop was under load).
The test is `nli::local::tests::engw_probabilities_equal_the_local_provider`.

Left: switch the default loader when the file is published. LoRA adapters are
refused for this model.

### Phase 6 — remove `engram-burn`

- Delete the crate, the `burn` feature (keep the name as an alias of the new one
  for a release) and the ONNX files from the download list.
- Keep `ENGRAMDB_BURN_THREADS` and `ENGRAMDB_BURN_ISA` working under new names.
- Its Burn reference tests go with it. Before that, record their expected values
  as fixtures, so that the kernels keep an independent check.
- Update `burn-inference.md`, `CLAUDE.md`, `performance-conventions.md` and the
  user docs.

**Gate:** all of the above on one commit, the release binary is smaller, and an
upgrade from the last 0.12 needs no reindex.

## Risks

| Risk | Answer |
|---|---|
| A vector changes a little and search mixes two kinds | The gate of phase 2; old and new vectors gave the same top 10 in 48 of 48 queries |
| An offline machine cannot get the new file | It converts the cached ONNX file |
| Two downloads of each model after an upgrade | Convert the cached ONNX file first; download only when there is none |
| The model host is gone or changed | Pinned digests; the file can be made again from the ONNX file |
| Four ports, then the removal never happens | Each phase ships alone, and phase 1 is useful without the rest |

## Not in this plan

Trimmed models, new default models, GPU support, and training on the DeBERTa
model.
