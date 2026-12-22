# Architecture

## The layered design

```
       ┌────────────────────────────────────────┐
       │                                        │
       │  Claude Code (or another MCP client)   │
       │                                        │
       └────────────────┬───────────────────────┘
                        │ stdio MCP
                        ▼
   ┌────────────────────┴────────────────────┐    ┌───────────────────┐
   │  crates/engram-cli/  (Clap + dispatch   │    │  engram-cli/src/  │
   │  ─────► src/commands/ handlers)     ◄── │    │  commands/hook/   │
   │                                         │    └────────┬──────────┘
   └─────────────────┬───────────────────────┘             │
                     │                                     │
   ┌─────────────────┴────────────────┐                   │
   │  crates/engram-mcp/src/server.rs │ ◄─────────────────┘
   │  (rmcp tool surface)             │
   └─────────────────┬────────────────┘
                     │
   ┌─────────────────▼────────────────────────┐
   │  src/ops/  (the engramdb core lib)       │  Typed ops: create/query/update/
   │   - typed Params/Result for every op     │  delete/challenge/resolve/gc/
   │   - no formatting, no serialization      │  compress/reindex/doctor/stats/
   │   - one place each op lives              │  projects/...
   └────────┬─────────────────┬────────┬──────┘
            │                 │        │
            ▼                 ▼        ▼
   ┌────────────────┐ ┌─────────────┐ ┌────────────────────┐
   │ src/retrieval/ │ │ src/scoring/│ │ src/scope/         │
   │ - engine       │ │ - composite │ │ - physical/logical │
   │ - filters      │ │ - decay     │ │   proximity        │
   │ - reranker     │ │ - trust     │ └────────────────────┘
   └────────┬───────┘ └──────┬──────┘
            │                │
            └────────┬───────┘
                     ▼
   ┌──────────────────────────────────────────┐
   │  crates/engram-storage/                  │
   │   - MemoryStore (orchestrator)           │
   │   - LanceDB index (metadata + vectors)   │
   │   - registry, manifest, paths            │
   │   - worktree routing, write locks        │
   └──────────────────────────────────────────┘

           Shared model providers (optional, gated by config):

   ┌────────────────────┐ ┌──────────────────┐ ┌───────────────────────────┐
   │ engram-models/src/ │ │ engram-models/   │ │ src/retrieval/reranker.rs │
   │ embeddings/        │ │ src/nli/local.rs │ │ - Jina cross-encoder      │
   │ - local (default)  │ │ - NLI for        │ └───────────────────────────┘
   │ - Ollama (opt.)    │ │   challenges     │
   └────────┬───────────┘ └────────┬─────────┘
            │                    │
            ▼                    ▼
   ┌──────────────────────────────────────────┐
   │  src/daemon/  (auto-spawned shared host) │
   │   - server (Unix socket)                 │
   │   - remote providers wired into MCP via  │
   │     the same EmbeddingProvider / Nli /   │
   │     Reranker trait seams                 │
   └──────────────────────────────────────────┘
```

The arrows are dependency direction. The layers above only depend on the layers below.

The layers are real Cargo workspace crates: `engram-cli`, `engram-mcp` and
`engram-dashboard` (the local web dashboard, a third front end that the
diagram does not show) are front-ends over the `engramdb` core lib (the root crate, `src/`), and the core
re-exports the extracted leaf crates (`engram-storage`, `engram-models`,
`engram-types`) under their historical module paths
(`engramdb::storage`, `::embeddings`, `::types`, …). See
[code-organization.md](./code-organization.md) for the full crate map.

## The one big rule: ops is shared

The CLI and the MCP server are **two surfaces over the same operations**. Every memory operation lives in `src/ops/<name>.rs` with typed input/output structs. The CLI parses Clap args, builds the typed params, calls ops, formats the result via `OutputFormatter`. The MCP server parses MCP tool arguments, builds the typed params, calls ops, serializes the result as MCP tool output.

Concretely, for a single operation like `create`:

```
crates/engram-cli/src/app.rs           # Clap struct for `add`
crates/engram-cli/src/commands/add.rs  # parses args, builds CreateParams, calls ops, formats
crates/engram-mcp/src/server.rs        # parses MCP args, builds CreateParams, calls ops, serializes
src/ops/create.rs                      # the actual logic: validate, embed, persist
```

If you put logic in `crates/engram-cli/src/commands/add.rs` instead of `src/ops/create.rs`, the MCP tool will diverge from the CLI command. This has happened — don't repeat it. The single-ops-impl rule prevents silent skew.

## Storage and the index

`MemoryStore` (in `crates/engram-storage/src/store/`) is the orchestrator. It owns:

- the project's `.engramdb/` directory,
- the index: since 0.11 LMDB environments in a `db/` folder beside the
  store's `lancedb/` (rows, vectors, edges, conversations, telemetry;
  `crates/engram-storage/src/backend/lmdb/`), before that LanceDB tables in
  `lancedb/`, which the first writable open of 0.11 copies
  (`backend/lmdb/lance_import.rs`) and never writes,
- the committed manifest (project identity only) and this machine's index
  state beside the index (`index_state.toml`: schema and normalizer stamps,
  the embedding fingerprint, the stats; `crate::index_state`),
- the advisory file lock for per-project write serialization.

### One index, not two

There is no separate metadata DB. On LMDB a row is split over two
databases (`filter`: the query columns; `memories`: the rest) and a memory's
vectors are a third (`vectors`: int8 with a scale per chunk and f32 norm²),
all in one environment. A write of a row commits its two halves together;
the synchronous create writes the row, then the vectors with the row's flag,
in two transactions (a crash between them leaves a row with no vectors,
which `doctor`'s "Memory vectors" check reports and `reindex` embeds).
What follows describes the LanceDB layout of 0.10, which the LMDB backend
keeps to through the same API (`parity_tests.rs`). The LanceDB table has both the columns we filter on (`type`, `tags`, `criticality`, `physical`, `logical`, `status`, …) and the vector column. Filtering happens at the LanceDB layer; vector search is the same table with an ANN query. The `IndexFilterable` / `VectorMatch` / `IndexSummary` row types are the API into that one table. They live in `crates/engram-storage/src/index/` and name no LanceDB type; the LanceDB code that reads and writes them is `crates/engram-storage/src/backend/lance/memories.rs`, private to the crate.

### Concurrency model

Mutating ops (`create`, `update`, `delete`, `reindex`, `upsert_chunks`, `delete_chunks`) take a **per-project** advisory `flock(2)` from `crates/engram-storage/src/write_lock.rs`. This serializes concurrent writes across processes — multiple Claude Code sessions can safely write to the same store.

Reads are lock-free. LMDB's read transactions (and LanceDB's MVCC before 0.11) see one committed state each.

File writes use atomic temp-then-rename to prevent partial reads — even a hard kill mid-write leaves either the old file or the new file, never half of each.

### Worktree routing

When you run a memory command inside a git worktree, the CLI dispatch (`engram_cli::run`) checks `storage::worktree::resolve_project_root` first. If the cwd is a linked worktree, it:

1. Locates the main worktree's project.
2. Ensures the main project is initialized (init it if needed).
3. Registers the current worktree as a sub-project linked to the main.
4. Consolidates any memories the user accidentally wrote to a stray worktree-local `.engramdb/`.
5. Routes the op to the main project.

Five commands are exempt: `init`, `serve`, `completions`, `setup`, `daemon`. They have their own working-directory semantics; auto-routing would silently target the wrong place.

## Memory file format

A memory is one markdown file (`memory_file/v2.rs`): a small YAML frontmatter
(`version: 2`, `id`, `type`, `status`, and the epistemic fields when they
differ from the type default), a human-readable body (`## Content`,
`## Details`, `## Scope`, `## Provenance`), and a trailing **hidden block**
that carries the machine fields a reader does not need to see:

```markdown
<!-- engramdb
visibility: Shared
accessed_at: 2026-01-15T10:00:00Z
supersedes:
- 018f2a1b-…-0011
source_sessions: [...]
challenges: [...]
links:
- to: 018f2a1b-…-0012      # full id, never a prefix
  kind: contradicts         # contradicts|supersedes|supports|derived_from|related_to|duplicates
  store: null               # null = same store; else a project id, `__g_…` group id or `__global_store__`
  confidence: 0.87          # default 1.0
  origin: nli               # human|agent|nli|similarity|compress (default human)
  status: proposed          # proposed|confirmed|rejected (default confirmed)
  at: 2026-11-02T10:00:00Z  # optional
  note: "…"                 # optional
-->
```

Two rules govern the block:

- **Lenient per field, strict per block.** Every `links` field but `to` and
  `kind` has a default, and an unknown `kind` / `origin` / `status` parses into
  an `Other(String)` variant that round-trips verbatim (`engram_types::link`),
  so a newer binary's link kinds, origins and statuses survive an `update`
  here (as do a newer memory type and unknown `HandoffMeta` keys). Unknown
  *keys* do not: a hidden-block or frontmatter field this binary does not
  know is parsed away and is not written back, so an `update`, `challenge`,
  `verify`, `link` or `harvest mark` by an older binary erases a field a
  newer one added (declared for downgrades in
  `docs/release-notes-epistemic.md`; keeping them would need a catch-all on
  `Memory` itself, which every writer and the op log carry). But a block
  that is unclosed, unparseable, or contains a merge-conflict marker is an
  **error**, not a default: a conflicted block used to parse silently as
  "no hidden fields", and the next rewrite erased visibility, supersession,
  challenges and links. Now `get`/`update` refuse the file, `reindex` skips it
  with a warning, and `doctor`'s store check lists it under `unparseable`.
  Conflict markers in the *body* are content and parse as before.
- **Outbound only.** A file records the edges it declares. Inbound edges are
  answered by the derived `edges` table, below.

### The `edges` table

`crates/engram-storage/src/backend/lance/edges.rs` keeps one LanceDB table per
store (its rows are in `index/edges.rs`), derived from the files exactly like the memories table: rebuilt by `reindex`
(and by the 0.9.0 schema migration), maintained on every write path under the
write lock (`sync_edges_locked`, `delete_edges_locked`). Each row is owned by
the file that declares it (`owner_id`), so a rewrite replaces precisely that
file's rows in one `merge_insert`. `supersedes` / `superseded_by` are mirrored
in as edges of kind `supersedes` (the fields stay canonical); a pair declared
from both ends is folded into one edge at read time. Symmetric kinds are
stored once and queried from both ends. Reads (`list_edges`, `edges_touching`)
never create the table — a store that has never been linked has none, and a
missing table means "no edges". The policy — the personal-id rule, dangling
vs unknown, compress carrying edges, the contradiction verdicts — is in
`src/ops/links.rs`'s module docs; phase-4 consumers use its read-only
`links_of` / `load_graph` / `edge_health`.

## The model-fingerprint invariant

Every store records a fingerprint of the embedding model it was built with: `model_id()` + `dimensions`, stored in the store's `index_state.toml` beside `lancedb/` (per machine, never committed; before 0.10 it was in `.engramdb/manifest.toml`). The fingerprint table and the provider resolver **both derive from one map**, `provider_specs(provider_str)` in `src/ops/mod.rs`. Adding a new provider requires updating exactly one place — see [`.claude/CLAUDE.md`](../../.claude/CLAUDE.md) for the silent-vector-corruption footgun this prevents.

## Provider caching

`ProviderCache` (`src/ops/provider_cache.rs`) caches each **model** separately, keyed by what identifies that model alone (`ModelKey`): the embedding model by resolved backend, provider and dimensions; NLI and the reranker by model name; T5 by itself. A project's providers are assembled from the shared entries, so projects that differ in one model setting (say `[nli].enabled`) still share every other model. Pooled models (embeddings, T5) are shared at one size: the largest `pool_size` any live project asks for, rounded up to a power of two and capped at the core count (`pool_class`). A pool grows in the background and shrinks when its largest request expires; a resize rebuilds the pool, because every session is built with `cores / pool_size` threads. Daemon settings are not in the project config at all (they live in the global config file), so they cannot affect any key. The daemon builds keys from the model sections each request carries (`daemon::ModelSelection`). **If you add a model-affecting config field**, decide in `model_demands` (which destructures every model section exhaustively, so the build fails until you do) whether it is part of a model's identity, a pool-size demand, or neither.

## Shared embedding daemon

See [`.claude/CLAUDE.md`](../../.claude/CLAUDE.md) ("Shared embedding daemon" section) for the full design. The contract you must not break: **daemon failures never break operations** — when disabled or unreachable, the MCP process loads models in-process. Every client/server site uses `daemon::resolve_socket` so they agree on the socket path.

The daemon's settings (`[daemon]`) come only from the **global** config file (`engram_storage::paths::global_config_path`, loaded by `engram_storage::config::load_global_config_or_default`), never from a project's `.engramdb/config.toml`: one daemon serves every project. A project `[daemon]` table still parses (`EngramConfig::legacy_daemon`, raw TOML) so old configs load, but nothing reads it as settings; the loader warns and `doctor` reports it. Model selection stays per project and travels in each request (`daemon::ModelSelection`); the daemon never reads a project directory.

## Dashboard

`engramdb dashboard` (`crates/engram-dashboard/`) is a local web view of every store on the machine. It runs as its own process, never inside the daemon, and it loads no model. It opens stores read-only, so a GET writes nothing: no migration, no usage event. The server computes every graph layout; the page has no layout code. The one write path is the review of a proposed relation, and it works only with `--allow-writes`. The full description is [dashboard.md](./dashboard.md); the rules that guard known defects are also listed in [`.claude/CLAUDE.md`](../../.claude/CLAUDE.md). Budgets and measurements are in [dashboard-performance.md](./dashboard-performance.md).

## Retrieval pipeline

`RetrievalEngine::run` (in `src/retrieval/engine/mod.rs`) is the query pipeline:

1. **Filter** — `apply_index_filters` applies hard filters (`types`, `tags`, `min_criticality`, `status`, `include_expired`) at the LanceDB layer.
2. **Vector search** — if a query is present and embeddings are enabled, fetch top-K candidates by vector similarity from LanceDB.
3. **Scope scoring** — for each candidate, compute physical + logical proximity to the query context.
4. **Composite scoring** — `composite_score` blends semantic similarity, scope proximity, criticality × decay, trust weight, and challenge penalty according to which scoring mode is active (`with_query`, `with_keyword`, `scope_only`, `degraded`).
5. **Rerank (optional)** — if `[rerank].enabled`, the top-`top_n` results are re-scored by a cross-encoder model and blended with the original score.
6. **Threshold + truncate** — apply `relevance_threshold` (filter mode only) and `max_results`.

Two modes, `Filter` and `Rank`, gate stage 1's signal requirement: `Filter` requires at least one of `query`/`path`/`logical`/`tags`; `Rank` does not. Downstream stages are identical.

## Epistemic classes and bi-temporal validity

Every memory carries an **epistemic class** (`Epistemic { Fact, Observation, Decision }`, in `crates/engram-types/src/epistemic.rs`) orthogonal to its `MemoryType`. The class answers "what kind of claim is this?" — a fact about the world, an observation of behavior at a point in time, or a choice someone made — and it shapes decay anchoring, challenge penalties, situation weighting, and conflict routing.

Two rules keep this backward compatible:

- **Type-derived defaults are frozen.** `MemoryType::default_epistemic()` (context/convention/relationship/hazard → Fact, debug → Observation, decision/intent/preference → Decision) is the compatibility anchor: pre-epistemic files parse to exactly these classes.
- **Off-diagonal-only emission.** The file writer only emits `epistemic:` (and the validity fields) when they differ from the type-derived default. A memory that never uses the new fields round-trips **byte-identical** to its pre-epistemic form — golden tests in `crates/engram-storage/src/memory_file/tests.rs` enforce this.

Validity is **bi-temporal** (`valid_from`, `invalidated_at`, `superseded_by` in the hidden frontmatter): a memory's window can be closed without deleting it. Windows close via supersession (`create`/`update` with `supersedes`), `resolve --action invalidate`, or consolidation (`compress` invalidates its sources). `update --clear-invalidated` reopens a window. Deleting the memory that superseded another reopens it one step, unless the deleted memory was itself superseded: then its successor takes over the target (rule: `src/ops/links.rs`, "A supersession chain"). Retrieval and `list` exclude closed-window memories by default (`include_invalidated: true` opts back in); GC reaps them only after `invalidated_retention_days`. A **future-dated** `invalidated_at` is still valid until that instant, mirroring `expires_at`.

The `Validity` struct (`premise`, `invalidated_by`, `origin_task`, `generality`, `derived_from`) records *why* a claim holds and when to re-check it. It normalizes to `None` when empty so the off-diagonal rule above stays byte-exact.

Downstream effects, each in its own layer:

- **Scoring** (`src/scoring/composite.rs`) — a situation multiplier `floor + (1 − floor) × profile[situation][class]` applied after trust; per-class challenge penalties (`ChallengePenalty` in config); facts decay from `verified_at.unwrap_or(created_at)` so re-verification refreshes them.
- **Conflict routing** (`crates/engram-models/src/nli/challenge.rs::route_contradiction`) — the (new, existing) class pair decides whether a detected contradiction challenges the existing memory, the new one, or flags a decision-vs-decision supersession candidate; entrenchment order is trust class → anchor age → confidence.
- **Lifecycle** (`src/ops/task.rs`, `src/ops/compress.rs`) — `task_complete` demotes task-scoped memories to fast decay; telemetry-driven promotion clears `origin_task` for memories re-retrieved across distinct later sessions; consolidation clusters near-duplicate observations (cosine ≥ 0.85 + NLI gate) into a derived Fact and demotes the sources.
- **Doctor** (`src/ops/doctor.rs`) — flags observations whose `watch_paths` changed on disk and facts whose `derived_from` sources were invalidated, using machine-readable origin tags that `ops::verify` clears.

## Open invariants worth knowing

| Invariant | Where it lives | Why |
|-----------|---------------|-----|
| One map for `provider_str → (local spec, ollama spec)` | `src/ops/mod.rs::provider_specs` | Fingerprint and resolver can't disagree about which model a config selects. |
| `model_demands` maps every model-affecting config field to a model key or a pool-size demand; daemon settings are global and never part of it | `src/ops/provider_cache.rs::model_demands` | Avoid serving a stale model after a config change. |
| Daemon failures never break operations | `src/daemon/remote.rs` falls back to local providers | Daemon is a perf optimization, not a dependency. |
| All model downloads cache to `dirs::cache_dir() / "engramdb" / "models"` | `crates/engram-storage/src/paths.rs::model_cache_dir` | Restricted-egress environments pre-stage models into one known location. |
| `provider_specs` keys are stable on disk via `model_id()` | `EmbeddingProvider::model_id` | Manifests written today must keep meaning the same model tomorrow. |
| Mutating ops take `flock`, reads are lock-free | `crates/engram-storage/src/write_lock.rs`, `MemoryStore` impls | Cross-process write safety without read penalty. |
| `MemoryType::default_epistemic()` mapping is frozen | `crates/engram-types/src/epistemic.rs` | Pre-epistemic files must keep parsing to the same classes forever. |
| Diagonal memories serialize byte-identical to pre-epistemic files | `memory_file/v2.rs` writer + golden tests | Files untouched by the new fields never churn on rewrite. |
| A memory's evidence link lives in the `.md` file, not a join table | `Memory::source_sessions`, `memory_file/v2.rs` hidden block | The schema migration rebuilds the memories table *from* those files, so a LanceDB-only relation would be destroyed by the mechanism that adds columns — silently unpinning every transcript copy. Memory files are also committed and travel with a clone; `lancedb/` does not. |
| A caller that cannot enumerate pins does not evict | `transcript_archive::prune_archives(.., pinned)`, `ops::harvest_pin::evidence_links` | An unknown pin is indistinguishable from an absent one until the transcript is gone. Storage takes the set as a parameter (it may not depend on `ops`), and the unattended SessionEnd sweep skips the pass rather than guessing. "Cannot enumerate" includes a scope path that will not *stat*: `MemoryStore::open` reports `NotInitialized` both for a git worktree with no `.engramdb/` of its own (a real answer) and for a linked sub-project that was moved, deleted, or lives on an unmounted volume (no answer at all), and `session_scope` deliberately keeps registered paths that no longer exist. The directory's own readability is what separates them. |
| Nothing under `.engramdb/state/` is listed, opened, renamed or deleted through a linked directory | `state_file.rs::refuse_links`, `prune_state_dir`, `remove_state_file`, `rename_state_file` | `O_NOFOLLOW` checks the last component only. A committed `state/bash_retry -> ~/.ssh` made the SessionEnd prune delete the target's files. `the_state_modules_go_through_this_one` refuses a bare `std::fs` call in the modules that keep files there. |
| The project config, the manifest and memory files are read through `bounded_read` | `crates/engram-storage/src/bounded_read.rs` | A clone chooses what these paths are. A plain read follows a link to `/dev/zero` until memory runs out, in a hook or in the shared daemon. |
| A project store whose `.engramdb` or `memories` is a link is refused | `store::refuse_linked_store` (`crates/engram-storage/src/store/open.rs`) | A committed link could make this project's queries, updates and deletes work on another project's memories, past the cross-project gate. |
| State files are read with `O_NOFOLLOW`, not only written with it | `crates/engram-storage/src/state_file.rs::read_state_file` | `.engramdb/` is committed and `git` checks a symlink out verbatim, so a planted ledger path is an arbitrary-file **read** whose bytes `adopt_ledger` then copies into the root project's log and the harvest tools hand to a model. Every open is also `O_NONBLOCK` + a regular-file check, because `O_NOFOLLOW` does not stop a FIFO and a `read` on one wedges the unattended SessionEnd hook. |
| Reads under `.engramdb/state/` have a size limit, and a file over it is kept as it is | `state_file.rs::{MAX_RECORD_BYTES, MAX_LOG_BYTES, is_too_large}`; the op log and index state in the data dir have none | A clone can hold a file of gigabytes in a few megabytes of git. The reader sees an empty record, so a write, a compaction or an adoption that goes on would destroy what was refused: `append_ledger`, `maybe_compact`, `adopt_ledger` and `task_state` check first |
| One directory pass of a rebuild or a scan holds at most `MAX_SCAN_BYTES` of memory files | `store/mod.rs::within_scan_budget` | It parses every file before it writes a row. What is left out is reported as `UnparseableMemoryFile`, so its row and vectors stay and it is not read as deleted |
| The archive size budget is measured over *unpinned* copies | `transcript_archive::prune_archives` | Counting pinned bytes toward the cap would evict every unpinned copy to make room for files the sweep may not touch. Over-budget pinned bytes are reported, never enforced. |
| Plugin manifest and settings fallback register the same hooks | `setup.rs::test_plugin_manifest_hooks_match_settings_fallback` | Both install paths must wire identical hook events. |
