---
description: Fine-tune local EngramDB (.engw) models with LoRA over your indexed projects using `engramdb train`
argument-hint: "[status | prepare | embed | rerank | rollback]"
---

Run or inspect local, offline LoRA fine-tuning for EngramDB's `.engw` models via `engramdb train` (delegates to the optional `engram-train` binary).

Arguments (optional): $ARGUMENTS

## Privacy & safety rules

- **Never** write prepared `.jsonl` datasets or trained `.engw` weights inside a git repository. Always use a directory outside the repo (for example `~/.cache/engramdb/train/` or a temporary directory).
- **Never** paste raw private memory contents into git commits, PRs, or logs.

## Steps

1. **Check availability & current custom model status**
   ```bash
   engramdb train status
   ```
   If `engram-train` is not installed yet, tell the user how to install it (download `engram-train-*` from GitHub Releases or run `cargo install --locked --path tools/engram-train`) and stop.

2. **Prepare leakage-free train/val pairs** (skip if the user only asked for `status` or `rollback`)
   ```bash
   engramdb train prepare --all-projects --out ~/.cache/engramdb/train/dataset
   ```
   This reads `registry.json` and `.engramdb/memories/*.md` directly and writes disjoint `train.jsonl` / `val.jsonl`, readable by the user only. Handoffs and invalidated memories are left out; relay any warning about a file it could not read.

3. **Fine-tune with the built-in self-eval gate**
   - **Reranker (recommended first — zero reindex required):**
     ```bash
     engramdb train rerank \
       --base <path/to/rerank-minilm-l6.engw> \
       --tokenizer <path/to/tokenizer.json> \
       --train ~/.cache/engramdb/train/dataset/train.jsonl \
       --val ~/.cache/engramdb/train/dataset/val.jsonl \
       --out ~/.cache/engramdb/train/rerank-lora.engw \
       --activate
     ```
   - **Embeddings (requires `engramdb reindex --embeddings-only` in each project, plus `--global` for the global store, after activation and after a rollback):**
     ```bash
     engramdb train embed \
       --base <path/to/minilm-l6.engw> \
       --tokenizer <path/to/tokenizer.json> \
       --train ~/.cache/engramdb/train/dataset/train.jsonl \
       --val ~/.cache/engramdb/train/dataset/val.jsonl \
       --out ~/.cache/engramdb/train/embed-lora.engl \
       --activate
     ```
   If the self-eval gate reports `REJECT`, the model is registered as `"rejected"` and **not** activated unless the user explicitly passes `--force-activate`.

   **What activation does.** `engramdb` reads `<data dir>/models/custom/manifest.toml` on every model lookup (one `stat` while it is unchanged) and uses the active version of each role in place of the built-in model: the reranker when `[rerank].enabled`, the NLI model when `[nli].enabled`, and the embedding model when the project's embeddings run on the local engine (`backend = "burn"`, or `auto` with a local model) and the trained model's width equals `[embeddings].dimensions` (never an Ollama provider). A running daemon or MCP session picks up an activation or rollback on its next request; no daemon restart is needed. The custom embedding model has its own id (`engw/custom/<base>@<sha256 prefix>…`), so after an activation or rollback `engramdb doctor` and the store warn that the vectors were embedded by another model until `engramdb reindex --embeddings-only` re-embeds them; the reranker and NLI need no reindex. The reindex is per store: run it in each project, and `engramdb reindex --embeddings-only --global` for the global store. Group stores have no reindex command of their own; until their vectors are re-embedded, `doctor` reports the model drift and the cross-store rerank pass equalizes their scores. A version that does not verify (digest mismatch, missing file, marked `rejected`, failed smoke check) is skipped with a warning and the built-in model is used. A failure the same files would repeat (digest mismatch, unparseable weights, failed smoke check) is recorded (`<data dir>/models/custom/load-failed/<role>`), so every process, `doctor` included, treats the role as built-in from then on; replacing the files or any manifest rewrite (activating the version again) clears the record. A file-system error (a file that could not be opened or read) is not recorded: the next lookup tries again. The base `.engw` files can be converted from the cached ONNX models with `cargo xtask engw` in a source checkout.

4. **Roll back if needed**
   ```bash
   engramdb train rollback <embed|rerank|nli>          # previous version
   engramdb train rollback <embed|rerank|nli> --to-stock
   ```
