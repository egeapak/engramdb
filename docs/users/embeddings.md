# Embedding Models

Every memory is embedded as one **metadata vector** (`"{title}. {summary}. tags: …"`) plus its content chunked into one or more content vectors, stored beside the metadata in the store's index; at query time the best-matching vector represents the memory (max-score aggregation). Set `embeddings.metadata_vector = false` to revert to the legacy single `summary + content` composition (then run `engramdb reindex --embeddings-only`). Embeddings are **optional** — with `--no-embeddings` or a failed model load, query degrades to relevance-only (keyword search still works).

## Available models

| Provider string | Backend | Dimensions | Notes |
|-----------------|---------|------------|-------|
| `all-minilm` (alias `onnx`) | local | 384 | **Default.** Tracks the shipped default — today all-MiniLM-**L12**-v2 **uint8**, ~33 MB. |
| `all-minilm-l12` | local | 384 | Pins the 12-layer uint8 model. Same as the default today. |
| `all-minilm-l6` | local | 384 | Pins the 6-layer uint8 model (~22 MB). ~2× faster to embed, measurably worse ranking. |
| `nomic-embed-text` | Ollama | 768 | Better quality, longer context support, slower. Needs a running Ollama. |
| `mxbai-embed-large` | Ollama | 1024 | Best quality, biggest model, slowest. Needs a running Ollama. |

0.10 removed the providers the local engine does not run: `all-minilm-l12-int8`, `all-minilm-l6-int8`, `all-minilm-l12-fp32`, `mxbai-embed-large-q`, `bge-large-en-q` and `gte-large-en-q`. A config that names one of them disables embeddings until you pick a provider above and run `engramdb reindex --embeddings-only`.

### Backends

- **auto** (default) — the local model when the provider has one, else Ollama. If the local model fails to load, it falls back to Ollama too.
- **burn** — the local engine only (`crates/engram-burn`): EngramDB's own Rust kernels, with nothing to install. Models cache to `<cache_dir>/engramdb/models/`; first use downloads them from Hugging Face. A provider with no local model disables embeddings rather than using a different model. `onnx`, the name of this backend in 0.9 and earlier, still works.
- **ollama** — calls a local Ollama instance on `http://localhost:11434`.

In 0.9 and earlier the local models ran on ONNX Runtime. The local engine reads the same model files from the same cache and records the same model fingerprint (`onnx/all-MiniLM-L12-v2-u8`), so a store embedded with that model needs no reindex. The vectors are the same model's vectors up to quantization rounding (cosine 0.99 or more against ONNX Runtime's). To make every stored vector come from the local engine anyway, run `engramdb reindex --embeddings-only --force`. Details and measurements: [burn-inference.md](../contributors/burn-inference.md).

Set `[embeddings]` in `config.toml` (see [configuration.md](./configuration.md)) or override per-invocation with `--embedding-backend` / `ENGRAMDB_EMBEDDING_BACKEND` (`auto` | `burn` | `ollama`).

> **Upgrading from the tract backend.** EngramDB used to select a pure-Rust `tract` backend on Intel Mac (fp32 6-layer, `tract/all-MiniLM-L6-v2-fp32`). Because it recorded a distinct model fingerprint, a store built under tract detects the change and prompts `engramdb reindex --embeddings-only` once. A `backend = "tract"` line left in `config.toml` still loads and behaves as `auto`.

## Model fingerprinting

Each store records the embedding model it was built with. The fingerprint includes:

- `model_id()` from the provider (e.g. `onnx/all-MiniLM-L12-v2-u8`, `onnx/all-MiniLM-L6-v2-u8` — the suffix names the quantization, and the layer count is part of the id),
- the dimensionality,

and lives in the store's `index_state.toml`, beside its index in the data directory (`<global_data_dir>/projects/<id>/index_state.toml` for a project). It describes this machine's vectors, so it is not committed: two developers on different embedding backends each keep their own. (Before 0.10 it was in `<project>/.engramdb/manifest.toml`; the first open with 0.10 moves it.)

When the MCP server (or any CLI command that opens a store) starts, it compares the stored fingerprint to the live provider's. The `[embeddings].reindex_on_model_change` setting decides what happens on a mismatch:

| Setting | Behavior |
|---------|----------|
| `off` | Silent. Vectors may be mismatched against queries — **don't use this.** |
| `warn` (default) | Surfaces a warning that says exactly which command to run. Operations continue, but search quality is degraded. |
| `auto` | Auto-runs the reindex on daemon startup. Can be expensive — every memory is re-embedded. |
| `error` | Refuses to serve until you reindex. Safest in shared / CI environments. |

## Reindexing

Reindexing is the recovery path for any embedding change. Three forms:

```bash
# Re-embed everything + rebuild the index (default)
engramdb reindex

# Re-embed only — index is fine, vectors are not
engramdb reindex --embeddings-only

# Rebuild index only — keep existing vectors
engramdb reindex --index-only

# Same flags work against the global store
engramdb reindex --global
```

Use `--embeddings-only` when you've changed `[embeddings].provider` or `[embeddings].dimensions`. Use `--index-only` when you suspect the index rows are stale but vectors are fine. A *damaged* index file loses its vectors too: use a plain `engramdb reindex` ([troubleshooting](./troubleshooting.md#data-and-migrations)).

After a successful reindex, the stored fingerprint is updated to match.

## Swapping models — full procedure

```bash
# 1. (Optional) Stop the daemon to free the old model's memory at once.
#    Otherwise the daemon unloads it after the idle timeout.
engramdb daemon stop

# 2. Edit config.toml — pick the new provider and matching dimensions
$EDITOR .engramdb/config.toml
# [embeddings]
# provider = "nomic-embed-text"
# dimensions = 768

# 3. Reindex
engramdb reindex --embeddings-only

# 4. (Optional) Restart the daemon to pre-load the new model
engramdb daemon restart

# 5. Verify
engramdb doctor
```

Each project's `config.toml` and manifest are independent — repeat in every project.

## Where models cache

All ML downloads (embeddings, reranker, NLI) cache to `~/Library/Caches/engramdb/models/` (macOS) or `~/.cache/engramdb/models/` (Linux). The layout mirrors the Hugging Face hub cache — restricted-egress environments can pre-stage models into this exact path. See the CLAUDE.md "web sandbox" section for the layout.

## Latency

Default model on a 4-core x86-64 machine: about 1 ms per query and 11 ms per document after warmup; loading it takes about 90 ms. The daemon keeps it loaded, so only the first call pays the load. Numbers: [burn-inference.md](../contributors/burn-inference.md).

## Troubleshooting

See [troubleshooting.md](./troubleshooting.md#embeddings).
