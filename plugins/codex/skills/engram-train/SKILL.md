---
name: engram-train
description: Prepare leakage-free datasets and fine-tune local EngramDB (.engw) models with LoRA via `engramdb train`.
---

Run local, offline LoRA fine-tuning via `engramdb train` (delegates to the optional `engram-train` binary).

- **Privacy rule:** never write datasets or `.engw` weights inside a git repo; use `~/.cache/engramdb/train/` or a temporary directory.
- **Check status:** `engramdb train status`
- **Prepare data:** `engramdb train prepare --all-projects --out ~/.cache/engramdb/train/dataset`
- **Train reranker (zero reindex required):** `engramdb train rerank --base <rerank.engw> --tokenizer <tokenizer.json> --train <train.jsonl> --val <val.jsonl> --out ~/.cache/engramdb/train/rerank-lora.engl --activate`
- **Train embeddings (requires `engramdb daemon restart && engramdb reindex --embeddings-only` after activation):** `engramdb train embed --base <embed.engw> --tokenizer <tokenizer.json> --train <train.jsonl> --val <val.jsonl> --out ~/.cache/engramdb/train/embed-lora.engl --activate`
- **Rollback:** `engramdb train rollback <embed|rerank|nli>` (or `--to-stock` / `--version <id>`)
