# Code Organization

For the conceptual layering see [architecture.md](./architecture.md).

## Top-level layout

```
engramdb/
  Cargo.toml             # workspace root + the `engramdb` core lib crate
  src/                   # the core lib: daemon, ops, retrieval, scope, scoring, search
  crates/                # the extracted per-layer crates (workspace members)
  benches/               # criterion benches (benchmarks.rs, daemon_lifecycle.rs)
  examples/              # standalone runnable examples
  fuzz/                  # cargo-fuzz targets (own workspace, excluded from builds)
  .config/nextest.toml   # test-group config (ml-models max-threads=1)
  .github/workflows/     # CI: ci.yml (fmt+clippy+nextest), release.yml, fuzz.yml
  .claude/CLAUDE.md      # repo-level guidance for Claude Code
  .claude-plugin/        # the Claude Code marketplace plugin
  docs/                  # what you're reading
```

This is a **Cargo workspace** (`[workspace] members = ["crates/*"]`). The single
`engramdb` binary lives in `crates/engram-cli/src/main.rs` (a thin `tokio::main`
wrapper around `engram_cli::run`). The root crate is the **core library**
(`engramdb`, `src/lib.rs`), which re-exports the extracted crates under their
historical module paths (`engramdb::storage`, `::embeddings`, `::types`, …) so
`crate::<module>` / `engramdb::<module>` references keep resolving unchanged.

## The crates, in dependency order

Dependency edges only point inward — the leaf crates never `use` the core, and
`engram-cli`, `engram-mcp` and `engram-dashboard` are front-ends that depend on the core (never
re-exported from it).

| Crate | Lib name | What lives there |
|-------|----------|------------------|
| `engram-types` | `engram_types` | Config + shared domain types. Leaf, no heavy deps — `cargo check -p engram-types` is ~seconds. |
| `engram-burn` | `engram_burn` | The local inference engine: reads the ONNX model files and runs the MiniLM embedders, the NLI and reranker cross-encoders and T5 on its own kernels. Leaf; depends on no EngramDB crate. |
| `engram-harness` | `engram_harness` | The `Harness` trait, the neutral session types and the shared log reader. Leaf; depends on no EngramDB crate. See [harnesses.md](./harnesses.md). |
| `engram-harness-claude-code` | `engram_harness_claude_code` | The Claude Code adapter. Depends on `engram-harness` only. |
| `engram-harness-antigravity` | `engram_harness_antigravity` | The Antigravity CLI (`agy`) adapter, with its hook protocol. Depends on `engram-harness` and SQLite (`rusqlite`). |
| `engram-harness-pi` | `engram_harness_pi` | The pi adapter. Depends on `engram-harness` only. |
| `engram-storage` | `engram_storage` | `MemoryStore`, the LMDB index, paths/registry, telemetry. Re-exported as `engramdb::storage` / `::telemetry`. |
| `engram-models` | `engram_models` | `embeddings` / `nli` / `rerank` / `title` providers over `engram-burn` and Ollama, model download and integrity. Re-exported as `engramdb::embeddings` etc. |
| `engram-test-support` | `engram_test_support` | The `#[ctor]` test-isolation arm (dev-only). |
| `engramdb` (root) | `engramdb` | The core: `daemon`, `ops`, `retrieval`, `scope`, `scoring`, `search`. |
| `engram-mcp` | `engram_mcp` | The `rmcp` MCP server surface. Depends on the core. |
| `engram-dashboard` | `engram_dashboard` | The local web dashboard (`engramdb dashboard`, axum). Depends on the core. |
| `engram-cli` | `engram_cli` | Clap CLI + the `engramdb` binary. Depends on the core, `engram-mcp` and `engram-dashboard`. |

## Module map

### `crates/engram-types/src/` — data model

```
├── lib.rs
├── config.rs            # EngramConfig + every sub-config; defaults
├── memory.rs            # Memory, MemoryType, Status, Visibility, MemoryUpdate
├── epistemic.rs         # Epistemic, Generality, Validity, Situation
├── decay.rs             # Decay, DecayStrategy
├── provenance.rs        # Provenance, ProvenanceSource
├── challenge.rs         # Challenge
├── title_strategy.rs    # TitleStrategy (config value; `title` re-exports it)
└── env.rs               # env-var helpers (truthy parsing etc.)
```

### `crates/engram-storage/src/` — disk + LMDB

```
├── lib.rs               # public re-exports
├── store/               # MemoryStore orchestrator (the central type)
├── index/               # backend-neutral index rows: IndexEntry, IndexForFiltering, VectorMatch, ...
│   ├── edges.rs         # EdgeRow, EdgeField, edges_of, dedupe (the derived edges table's rows)
│   ├── conversations.rs # ConversationRow, ConversationHit, MatchedOn; re-exports ConversationIndex
│   └── decode.rs        # stored-name parsers and vector-match ranking
├── backend/mod.rs       # MemoryIndex (= LmdbIndex) and index_dir
├── backend/lmdb/        # the LMDB backend (crate-private; the only code that names heed)
│   ├── env.rs           # the environment registry (the one unsafe open), read/write transactions,
│   │                    #   map growth, layout versions, the generation counter
│   ├── spec.rs          # the db/index, db/conversations and db/telemetry environments
│   ├── codec.rs         # the value encoding (version byte + postcard) and time keys
│   ├── rows.rs          # a memory row split over `filter` (query columns, stems) and `memories`
│   ├── vectors.rs       # int8 chunk values (scale + norm² + i8 per chunk), top-k, the resident set
│   ├── memories.rs      # LmdbIndex: the memory rows and their chunk vectors
│   ├── edges.rs         # the derived edges table: rows per owner + an `edge_ends` index by end
│   ├── conversations.rs # LmdbConversationIndex: the harvest index (two int8 vectors, model id, width)
│   ├── telemetry.rs     # LmdbTelemetry: usage events + rollup, hook, stats, daemon metrics
│   ├── store_api.rs     # calls kept from LanceDB that MemoryStore still makes (no-ops, SQL refused)
│   ├── telemetry_api.rs # the functions `telemetry/` calls, over LmdbTelemetry; handle cache
│   ├── export.rs        # the logical export of the tables, for backups
│   └── *_tests.rs       # memories, harvest (edges, conversations), telemetry, export, processes
├── manifest.rs          # manifest.toml (committed, project identity): Manifest, EmbeddingFingerprint
├── index_state.rs       # index_state.toml beside lancedb/ (per machine): stamps, fingerprint, stats
├── memory_file/         # markdown with YAML frontmatter (v2; v1, all fields in it, for `rollback`)
├── paths.rs             # platform paths (project, global, cache, the store's index folder, ...)
├── project_id.rs        # SHA-256-derived 16-char IDs, the hosted-id rule, detect_worktree_main
├── registry.rs          # FileRegistry/InMemoryRegistry, parent-child
├── task_state.rs        # session→task association (.engramdb/state/, flock-serialized)
├── worktree.rs          # resolve_project_root, consolidate_worktree_into_main
├── write_lock.rs        # per-project advisory flock
├── config.rs            # load_config from config.toml
├── telemetry/           # StatsCollector, JSONL logs, usage policy; table I/O in backend/lmdb/telemetry.rs
├── error.rs             # storage::Result, StorageError
└── test_support.rs      # cfg(test) helpers
```

### `crates/engram-models/src/` — model providers

```
├── lib.rs
├── embeddings/          # EmbeddingProvider trait + EmbeddingError
│   ├── burn.rs          # BurnProvider (local engine) + the model specs
│   ├── ollama.rs        # OllamaProvider via reqwest (gated by `ollama` feature)
│   ├── pool.rs          # provider session pooling
│   └── chunking.rs      # chunk_text (sentence-boundary splitting with overlap)
├── nli/                 # NLI for contradiction detection
│   ├── local.rs         # LocalNliProvider (local engine)
│   └── challenge.rs     # challenge_memory, challenge_for_contradictions
├── rerank.rs            # Reranker trait, RerankScore, LocalReranker (jina turbo, local engine)
├── hub.rs               # hub::fetch: offline check, model cache, integrity::verify
├── integrity.rs         # SHA-256 digests of every built-in model file
└── title/               # automatic memory title generation
    ├── keyword.rs       # RAKE keyword titles
    ├── t5.rs            # T5-based titles
    └── pool.rs          # pooled T5 sessions
```

### `src/` — the core lib (`engramdb`)

```
├── lib.rs               # module declarations + re-exports + test-isolation ctor hook
│
├── ops/                 # the shared operations layer
│   ├── mod.rs           # provider_specs, ProviderCache, embedding_model_report
│   ├── create.rs        # CreateParams, create_memory, validate_summary
│   ├── query.rs         # query_memories, merge_scored_memories
│   ├── update.rs        # UpdateParams, update_memory
│   ├── delete.rs        # delete_memory
│   ├── get.rs           # get_memory
│   ├── list.rs          # ListParams, list_memories, parse_sort_field
│   ├── challenge.rs     # thin re-export of engram-models' nli::challenge (keeps ops::challenge_* stable)
│   ├── resolve.rs       # ResolveParams, resolve_memory
│   ├── review.rs        # ReviewParams, review_memories
│   ├── verify.rs        # verify_memory (stamps verified_at, clears doctor findings)
│   ├── task.rs          # task_current / task_complete lifecycle
│   ├── gc.rs            # gc_memories
│   ├── compress.rs      # compress_candidates, compress_apply
│   ├── reindex.rs       # reindex
│   ├── stats.rs         # compute_stats
│   ├── doctor.rs        # doctor, doctor_environment (the heavy one)
│   ├── maintenance.rs   # automatic main-worktree maintenance pass
│   ├── projects.rs      # registry CRUD: list/info/link/unlink/prune/delete
│   └── parsing.rs       # shared enum/value parsers
│
├── retrieval/           # query pipeline
│   ├── engine/          # RetrievalEngine, RetrievalQuery, ScoredMemory (mod.rs) + test modules
│   ├── filters.rs       # apply_index_filters, SearchFilters
│   └── reranker.rs      # thin re-export of engram-models' rerank (Reranker, LocalReranker)
│
├── scoring/             # composite scoring
│   ├── mod.rs           # docs of the formula
│   ├── composite.rs     # composite_score, ScoringContext, ScoreBreakdown
│   ├── decay.rs         # decay_factor, effective_relevance
│   └── trust.rs         # trust_weight (Provenance.source → weight)
│
├── scope/               # physical/logical proximity
│   ├── mod.rs           # scope_proximity helper
│   ├── physical.rs      # file-path + glob proximity with depth decay
│   └── logical.rs       # dot-notation hierarchy bonus
│
├── search/              # keyword search
│   └── keyword.rs       # simple weighted tokenized search over summary/content/tags
│
└── daemon/              # shared embedding daemon
    ├── mod.rs           # socket-path resolution
    ├── resolve.rs       # DaemonPolicy, re-resolvable DaemonCell, resolve_providers (CLI+MCP)
    ├── server.rs        # daemon event loop
    ├── client.rs        # DaemonHandle, query_status, request_shutdown
    ├── protocol.rs      # wire protocol enums + PROTOCOL_VERSION
    ├── transport.rs     # framed Unix-socket transport
    ├── remote.rs        # remote_providers: trait impls calling the daemon
    ├── metrics.rs       # request counters (persisted by engram-storage's telemetry::daemon_metrics)
    ├── doctor.rs        # check_daemon health probe (injected into ops::doctor_environment)
    └── tests.rs         # daemon integration tests
```

### `crates/engram-mcp/src/` — MCP server surface

```
├── lib.rs
├── server.rs            # EngramDbServer: struct, rmcp #[tool] bodies, ServerHandler (large)
├── server/
│   ├── inputs.rs        # the tools' `*Input` parameter structs (their JSON schemas)
│   ├── outputs.rs       # result payloads, trusted_payload / defang_json
│   ├── startup.rs       # deferred startup: StartupStatus, StartupNotice, run_startup
│   ├── targets.rs       # `project` → directory / store, and the security gates
│   └── transport.rs     # run_stdio, DiscoverProbeFilter, finish_session, run_http
├── server_tests.rs      # the server's test module (same `server::tests` path, own file)
└── error.rs             # MCP-specific error mapping
```

### `crates/engram-dashboard/` — local web dashboard

```
├── build.rs             # embeds web/ as a (path, bytes, mime, etag) table
├── src/lib.rs           # crate docs, router, server start, LaunchPage
├── src/security.rs      # request guard + response headers (token, Host, Origin, CSRF, CSP)
├── src/stores.rs        # ReadStore: read-only store handles in a small LRU
├── src/projects.rs      # every store on the machine; off_runtime probes
├── src/api.rs           # the JSON API: memories, stats, colour slots, JSON helpers
├── src/graph.rs         # GET /api/projects/{id}/graph
├── src/relations.rs     # GET /api/projects/{id}/relations
├── src/writes.rs        # the only writes: confirm / reject a proposed edge
├── src/assets.rs        # serves the embedded web/ files, or --assets-dir
├── src/error.rs         # the API's one error shape
├── src/layout/          # server-side layouts (scope_force, grid, overview, labels), cache, property tests
├── src/tests.rs         # router tests: security guard, no writes on GET, frontend scans
├── web/                 # the frontend: vanilla ES modules, no bundler
├── benches/             # Criterion: the /graph and /relations handlers
└── bench/               # Node and browser benches, run by hand (not embedded)
```

The crate is described in [dashboard.md](./dashboard.md). Read it before you change the crate.
Budgets and measurements are in [dashboard-performance.md](./dashboard-performance.md).

### `crates/engram-cli/src/` — CLI surface + the binary

```
├── main.rs              # tokio main, calls engram_cli::run
├── lib.rs               # run(): dispatch from parsed Cli into command handlers
├── app.rs               # all Clap structs (Cli, Command, sub-commands)
├── commands/            # one file per subcommand handler
│   ├── add.rs, get.rs, query.rs, list.rs, update.rs, delete.rs,
│   ├── challenge.rs, review.rs, stats.rs, doctor.rs, gc.rs,
│   ├── compress.rs, reindex.rs, migrate.rs, rollback.rs,
│   ├── init.rs, serve.rs, daemon.rs, completions.rs,
│   ├── setup.rs, hook/, projects.rs, task.rs, verify.rs
│   └── mod.rs           # re-exports
├── output.rs            # OutputFormatter: pretty / json / plain rendering
├── prompter.rs          # InquirePrompter for interactive flows
└── validation.rs        # shared validation helpers
```

Black-box CLI integration tests live in `crates/engram-cli/tests/cli/` (see
[testing.md](./testing.md)).

## Where to make changes (by what you want to do)

| You want to… | Edit |
|--------------|------|
| Add a new CLI subcommand | `crates/engram-cli/src/app.rs` (Clap), `crates/engram-cli/src/commands/<new>.rs`, `crates/engram-cli/src/lib.rs` (dispatch), and the `src/ops/<new>.rs` it calls |
| Add a new MCP tool | `crates/engram-mcp/src/server.rs` (the `#[tool]` macro) calling into the same `src/ops/<new>.rs` |
| Change a memory field | `crates/engram-types/src/memory.rs` + `crates/engram-storage/src/index/mod.rs` (row) + `crates/engram-storage/src/backend/lmdb/rows.rs` (the stored row; see "Change the index layout") + `crates/engram-storage/src/oplog/convert.rs` (`KNOWN_FIELDS`) + `crates/engram-storage/src/memory_file/` (serializer) + `crates/engram-types/src/config.rs` if it has a default |
| Add a new memory type variant | `crates/engram-types/src/memory.rs::MemoryType` + the default_decay and default_epistemic matches + `src/ops/parsing.rs::parse_memory_type` |
| Add a new embedding provider | `crates/engram-models/src/embeddings/<provider>.rs` + extend `provider_specs` in `src/ops/mod.rs` (see [extending.md](./extending.md)) |
| Add a new config field | `crates/engram-types/src/config.rs` (with `#[serde(default)]` + a `default_*` fn) + extend `provider_cache_key` if it affects model loading |
| Change scoring | `src/scoring/composite.rs` (formula) or `src/scoring/decay.rs`, `src/scoring/trust.rs` (the multipliers) |
| Change the retrieval pipeline | `src/retrieval/engine/mod.rs` (stages) or `src/retrieval/filters.rs` (the `IndexFilter` it builds; the scan in `crates/engram-storage/src/backend/lmdb/memories.rs` applies it) |
| Add a hook | `crates/engram-cli/src/commands/hook/` (`events.rs` + `execute_hook` in `mod.rs`) + `crates/engram-cli/src/app.rs::HookCommand` + plugin manifest `.claude-plugin/plugin.json` + setup writer `crates/engram-cli/src/commands/setup.rs` |
| Add a daemon RPC | `src/daemon/protocol.rs` (wire) + `src/daemon/server.rs` (handler) + `src/daemon/remote.rs` (client) + bump `PROTOCOL_VERSION` if breaking |
| Add a dashboard API endpoint | `crates/engram-dashboard/src/api.rs` (or a new module beside `graph.rs`) + the route in `src/lib.rs` + a test in `src/tests.rs`. A GET must write nothing. Read [dashboard.md](./dashboard.md) first. |
| Change a dashboard layout | `crates/engram-dashboard/src/layout/` + bump `LAYOUT_VERSION` when the output changes + `src/layout/tests.rs`. See [dashboard.md](./dashboard.md#server-side-layout-and-cache). |
| Add a graph style | See "Add a graph style" in [extending.md](./extending.md) |
| Change the index layout | The key or value format in `crates/engram-storage/src/backend/lmdb/` + bump `layout` and add a `Step` in `spec.rs`. A new column of the memories index also bumps `CURRENT_SCHEMA_VERSION` in `manifest.rs`, so stores rebuild their rows from the files. |

## Keep the DAG a DAG

Lower layers must never `use` a higher layer. Three back-edges were removed to
enforce this and must not be reintroduced:

- The NLI-contradiction challenge flow lives in
  `crates/engram-models/src/nli/challenge.rs`, not in `ops` — `retrieval::engine`
  drives it without depending up on `ops`. `src/ops/challenge.rs` is a thin
  re-export.
- `TitleStrategy` and `DEFAULT_NLI_MODEL_REPO` live in `crates/engram-types/src/`
  (they're config values), not in `title`/`nli`.
- The daemon health probe is `src/daemon/doctor.rs::check_daemon` (daemon may
  depend on `ops`, not vice-versa); the CLI injects it into
  `ops::doctor_environment`.

## Intentionally big files

`crates/engram-mcp/src/server.rs` (the tool bodies), `crates/engram-cli/src/app.rs`,
`src/retrieval/engine/mod.rs`, `src/ops/doctor.rs`, `crates/engram-types/src/config.rs`
are large by design — macros, connected algorithms, or `default_*` schemas that
lose cohesion when split. If a split is unavoidable, split along invariants
(e.g. config section), not line count.
