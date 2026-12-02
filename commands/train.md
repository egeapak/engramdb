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
   This reads `registry.json` and `.engramdb/memories/*.md` directly and writes disjoint `train.jsonl` / `val.jsonl`.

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
   - **Embeddings (improves retrieval recall; requires `engramdb daemon restart && engramdb reindex --embeddings-only` after activation):**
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

4. **Roll back if needed**
   ```bash
   engramdb train rollback <embed|rerank|nli>          # previous version
   engramdb train rollback <embed|rerank|nli> --to-stock
   ```
