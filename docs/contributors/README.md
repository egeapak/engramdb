# Contributor Documentation

For developers hacking on EngramDB itself. To use EngramDB, go to [../users/](../users/) or [../agents/](../agents/).

## Pages

1. [architecture.md](./architecture.md) — layered design, invariants, retrieval pipeline.
2. [code-organization.md](./code-organization.md) — find files by task.
3. [testing.md](./testing.md) — nextest, isolation, the `ml-models` group.
4. [extending.md](./extending.md) — recipes: new embedding provider, MCP tool, memory type, config field, daemon RPC.
5. [embedding-analysis.md](./embedding-analysis.md) — benchmarked study of chunking, field composition, and aggregation.
6. [embedding-model-alternatives.md](./embedding-model-alternatives.md) — model-by-model sweep of the embedding / reranker / NLI / title stack, with latency and footprint.
7. [parallelization-simd.md](./parallelization-simd.md) — the CPU-bound bulk paths: what rayon bought, why an `f32` reduction never auto-vectorizes at any `opt-level`, and how `dot_unit` went from four hand-written `unsafe` backends to one safe `fearless_simd` kernel (with the profile change from `opt-level = "z"` to `3` that made it possible).
8. [turbovec-evaluation.md](./turbovec-evaluation.md) — why the TurboQuant quantized index was measured and rejected for memory vectors, with the harness in [turbovec-probe/](./turbovec-probe/).
9. [query-latency-profile.md](./query-latency-profile.md) — where a query's milliseconds actually go, and why LanceDB fragment count (not row count) sets it.
10. [embedding-dimension-eval.md](./embedding-dimension-eval.md) — 384 vs 1024 dims scored on this project's own memories: why width is the wrong axis, with the corpus and labels in [tools/eval-corpus/](../../tools/eval-corpus/).
11. [prompt-intent-eval.md](./prompt-intent-eval.md) — the embedding situation classifier the UserPromptSubmit hook now uses, and the parked context gate (zero-shot NLI and Laya, and trained classifiers), measured against the keyword tables.
12. [dashboard-performance.md](./dashboard-performance.md) — the dashboard graph view's budgets, the benchmark stores, the Criterion and browser benches, and the results against each budget.
13. [dashboard.md](./dashboard.md) — the dashboard crate: security model, read path, graph API, server-side layout, styles and surfaces, the one write path.
14. [allocation-audit.md](./allocation-audit.md) — allocation, heap, RSS and CPU audit of the hot paths: the `alloc_profile` harness, every change kept or rejected with its numbers, struct sizes.
15. [performance-conventions.md](./performance-conventions.md) — the performance rules for changing a hot path: what to do and not do, the ideas not to retry, how to measure, and a checklist.
16. [sync-performance.md](./sync-performance.md) — the sync and network server budgets (server plan Phase 5): the harnesses, the results, the changes that reached them, and the limits still open.
17. [benchmarks.md](./benchmarks.md) — the Criterion benches of the inference kernels and models, the CodSpeed workflow that runs them on every pull request, a baseline, and where inference time goes.
18. [harnesses.md](./harnesses.md) — the `Harness` trait, its adapter crates, and how to add a coding harness.
19. [lmdb-backend-benchmarks.md](./lmdb-backend-benchmarks.md) — the LMDB and LanceDB backends measured side by side: the Criterion storage, retrieval and hook benches, the memory footprint, and the crash tests.

The CI gate (`cargo fmt --all`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo nextest run --workspace --all-features`) is enforced — see [`.claude/CLAUDE.md`](../../.claude/CLAUDE.md) for the canonical version.

## Repo conventions

- Edition 2021. No nightly.
- Tokio + `async-trait`. `tracing` for logs, not `log`.
- Errors: `thiserror` at module boundaries, `anyhow::Result` at the CLI top level.
- Atomic file writes via `tempfile::NamedTempFile::persist`. Never overwrite in place. The one exception is the op log's HLC clock file, written in place on every append (see [sync-performance.md](./sync-performance.md)).
- Comments sparse: document `why`, not `what`.
