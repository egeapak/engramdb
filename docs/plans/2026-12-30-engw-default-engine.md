# One inference engine: `.engw` models by default

> **Status: PROPOSED.** Target: 0.13. Phase 1 stands alone and can ship in a
> 0.12 patch, because `engramdb train` needs it.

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

## Can `engram-infer` replace `engram-burn` today?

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
would keep two engines. `engram-infer` is also `#![forbid(unsafe_code)]`.

**D2. The published integers stay.** A converter copies the uint8 / int8 weights,
scales and zero points of the ONNX file. It never quantizes again. That is what
makes MiniLM equal, and T5 must do the same.

**D3. The model ids stay** (`onnx/all-MiniLM-L12-v2-u8`). `EngwModelSpec` uses
the same id already, and the measurement above supports it. Changing the id
would make every store ask for a reindex for nothing.

**D4. Each model switches alone, behind its gate.** A model that misses its gate
stays on `engram-burn`, and the crate stays until the last one has moved.

**D5. Every published file is pinned** by its SHA-256 in `integrity::DIGESTS`,
like the ONNX files now, and is made by a CI job from the pinned ONNX file.
Anyone can then convert the ONNX file and compare the bytes.

## Open questions (for Ege)

1. **Where do the files live?** Recommended: a Hugging Face model repository.
   `hub::fetch` can download from it with no new code, and it keeps working in
   the shared model cache. The alternative, GitHub release assets, needs a second
   download path and copies well over 100 MB into every release.
2. **Does T5 have to give the same titles?** Recommended: yes for the switch,
   as `eval_titles_are_pinned` demands today. A faster u8 variant with other
   titles can follow as its own, declared change.

All upstream models (`all-MiniLM-L12-v2`, `jina-reranker-v1-turbo-en`,
`nli-deberta-v3-xsmall`, `t5-small`) are listed as Apache-2.0 on Hugging Face.
The repository must carry that license and name the source of each file.

## Phases

### Phase 1 — base models that `engramdb train` can use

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

- Converter: ALiBi instead of position embeddings, `GELU(a) · b` feed-forward,
  weights quantized per column. `alibi_bias` and the GEGLU kernel exist.
- `embed_batch`-style packing for pairs, with quantization ranges per pair.

**Gate:** the scores of `rerank_parity` within 1e-5, the same order for every
query, and a batch gives the scores of single pairs.

### Phase 4 — titles

- Keep the published integers in the T5 converter (D2).
- Match the order of operations of `engram-burn`'s decoder.

**Gate:** `title::t5::tests::eval_titles_are_pinned` passes unchanged, and all 60
eval titles are equal.

### Phase 5 — NLI

The largest part: disentangled attention with two relative-position terms.
`engram-kernels` has the kernels (`head_general`, `rel_bias`); the converter, the
layer and the packing are missing. NLI is off by default, so it comes last.

**Gate:** the probabilities of `nli_parity` within 1e-5 and the same label for
every pair.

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
