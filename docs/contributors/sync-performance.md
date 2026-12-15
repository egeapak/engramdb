# Sync and server performance (Phase 5)

This document holds the measurements of the self-hosted server plan's
Phase 5 (server plan §14): the budgets, the harness for each one, the
results, the changes that reached the results, and the limits that are
still open. Read [sync-oplog.md](./sync-oplog.md) first for the design.

All numbers are from the cloud sandbox (x86-64, 4 cores, shared), in the
`eval` profile unless the row says otherwise. Runs vary by about 10 %;
the all-stores query varies by up to 20 %.

## Results

| Budget | Bound | Result | Harness |
|---|---|---|---|
| Local write overhead | p50 ≤ 1 ms, p95 ≤ 3 ms | create 0.66 / 1.29 ms, update 0.66 / 1.60 ms | `sync_budgets` `write_overhead` |
| SessionStart with a daemon spawn | ≤ +3 ms | 18.5 → 19.1 ms p50 (+0.6 ms) | `session_start_spawn_cost` |
| Push latency | p95 ≤ 3 s | 1.36 s (5 s interval), 1.46 s (60 s) | `sync_latency` |
| Sync latency, no SessionStart | p50 ≤ i/2 + 3 s, p95 ≤ i + 5 s | i = 5 s: 3.59 / 6.56 s; i = 60 s: 27.2 / 54.3 s | `sync_latency` |
| Sync latency with SessionStart | p50 ≤ 3 s | 0.14 s (5 s), 0.18 s (60 s) | `sync_latency` |
| Idle pull | 1 request per interval, ≤ 1 ms CPU per heads | 1 heads per cycle; 0.065 ms CPU, 0.071 ms wall over 20 stores | `idle_heads_cost` |
| Op-log compression | ≥ 4× | 11.8× | `sync_budgets` `oplog_soak` |
| Snapshot size | ≤ 1 KB per live memory, ≤ 40 B per marker | 68 B, 1.6 B | `sync_budgets` `oplog_soak` |
| Initial sync | 1k ≤ 30 s, 10k ≤ 5 min | 1k: 0.6 s; 10k: 8.9 s (apply only, no network) | `sync_budgets` `apply_<n>` |
| Apply | ≥ 500 ops/s | 1,602 ops/s (1k), 1,117 ops/s (10k) | `sync_budgets` `apply_<n>` |
| Initial embed | ~100 docs/s (estimate) | 47 docs/s (1,000 in 21.3 s, `bench` profile; 3 docs/s before the batching below) | `sync_budgets` `initial_embed_<n>` |
| Re-bootstrap of 10k | ≤ 2 min | 6.0 s (1k: 0.7 s) | `sync_budgets` `rebootstrap_<n>` |
| Server RSS idle | ≤ 400 MiB | 54–130 MiB after start | `server_query_and_memory_budgets` |
| Server RSS after load | ≤ 800 MiB | ~770–830 MiB (see "Open limits") | `server_query_and_memory_budgets` |
| `/mcp` all-stores query, 20 × 1,000 | p50 ≤ 80 ms, p95 ≤ 200 ms | p50 161–191 ms, p95 177–217 ms (see "Open limits") | `server_query_and_memory_budgets` |
| Convergence soak | 4 devices, 1 h | PASS: 3,600 s, 3,060 creates, 2,545 edits, 901 deletes, 2,119 syncs; settled in 3 rounds; 2,167 memories byte-equal on every device, `sync verify` equal | `cargo xtask sync-soak` |
| Property tests | no counterexample in 100,000 cases | the two fold properties: 100,000 cases each, no counterexample (17–21 s); convergence: 250 whole-system scenarios (it scales the count by 1/400, because each case runs whole logs on disk), no counterexample | `ENGRAMDB_SYNC_PROP_CASES=100000` |

## Harnesses

- `benches/sync_budgets.rs` (not Criterion). `cargo bench --bench
  sync_budgets [-- --large] [-- --check]`. Its module docs list every
  scenario and bound.
- `crates/engram-cli/tests/cli/sync.rs`, ignored tests, run by hand:
  - `sync_latency`: a server and two devices with real daemons. It
    measures the push, the time until the other device sees a write, and
    the time with a SessionStart poke. `SYNC_PULL_INTERVAL` sets the
    interval.
  - `session_start_spawn_cost`: the SessionStart hook with sync off, and
    with sync on when it must start a daemon.
  - `sync_soak`: the convergence soak. `SYNC_SOAK_SECS` sets its length
    (default 120). `cargo xtask sync-soak [secs]` runs it (default 3,600).
- `crates/engram-server/src/tests/sync_routes.rs` `idle_heads_cost`
  (ignored): heads over 20 stores, CPU time per call.
- `crates/engram-server/src/tests/server_budgets.rs`
  `server_query_and_memory_budgets` (ignored): a real `serve --listen`
  child, 20 stores of 1,000 memories, all-stores queries, a load loop and
  RSS. It needs `ENGRAMDB_BIN` (its module docs show the command).
  `BUDGET_STORES`, `BUDGET_PER_STORE`, `BUDGET_CREATE_EVERY` (default 2;
  0 = queries only) and `BUDGET_DIR` (reuse a filled data dir) set it.
- `crates/engram-storage/src/oplog/tests.rs`: the three properties
  (`any_order_with_duplicates_folds_equal`,
  `compaction_at_any_cut_preserves_the_fold`,
  `every_device_converges_to_the_server_state`) read
  `ENGRAMDB_SYNC_PROP_CASES`. CI runs 400 cases.

## Changes that reached the budgets

- **Apply: one directory listing per batch** (`store::Listings`). Before,
  each applied op listed the memory directories to find the file of an
  id. 172 → 829 ops/s, then 1,602 ops/s with the clock change below.
  `a_listing_finds_what_a_fresh_listing_finds` pins the result.
- **The HLC clock file is written in place.** `save_clock_locked` writes
  a fixed-width line over the old one with `sync_data`, under the log's
  lock. This is the one exception to "atomic writes, never overwrite in
  place" ([README](./README.md)): a temp file, rename and directory fsync
  per write cost more than the whole budget. The line holds the reading
  twice, so a torn write (new bytes, then old ones) gives two different
  readings and reads as "no clock"; one torn copy alone could parse as a
  valid reading behind both. The log then takes its clock from its
  newest op, which is the same rule as for a new log.
  `a_torn_clock_line_reads_as_no_clock` pins it.
- **Applied memories are embedded in batches.** `spawn_embed_applied`
  embedded one memory at a time, and each memory cost a write lock, a
  directory scan and two LanceDB commits: 3 docs/s on an initial sync of
  1,000. It now embeds 64 memories per batch (`embed_applied_batch`: one
  inference stream, one guarded chunk write), 47 docs/s. The guard is the
  same as before (the memory must still embed to the same texts), and the
  vectors are the same, because each text is embedded on its own
  quantization ranges. 47 docs/s is below the plan's estimate of ~100; it
  was not profiled further.
- **Device log compaction.** A device compacts each log at most once an
  hour from its sync cycle (`compact_when_due`), so the log stays small
  on a machine that never runs the maintenance pass.
- **All-stores query** (851 ms → ~200 ms p50 before the row cache):
  - The reranker runs once over the merged direct hits, not once per
    store (`query_memories_with_extra_stores_reranked_once`). Per-store
    `[rerank]` settings are therefore not used in the all-stores query:
    the global store's settings decide. Expansions are re-attached after
    the rerank (`reattach_expansions`).
    `reranked_once_reranks_the_merged_answer_once` pins it. This is a
    declared ranking change, not only a speed-up: only the merged top
    `top_n` (by the score before the rerank) is reranked, where each store
    used to rerank its own top `top_n`, so a memory a store's rerank would
    have lifted from below the merged top `top_n` is no longer lifted. No
    quality evaluation was run. When the stores need equalization
    (different embedding models), every store keeps its own rerank as
    before and the union is equalized on top.
  - Each extra store runs on its own tokio task. A task that panics puts
    its store in `stores_unreadable`.
  - The query is embedded while the stores open (prefetch).
  - The store tasks and the prefetch are aborted when the query's future
    is dropped (a client that went away), so they do not run on detached.
  - Read-only store handles are kept for 30 s (`READ_STORE_TTL`). This
    made no measurable change, but it removes repeated opens on a busy
    server.
- **Index-row cache** (`engram_storage::row_cache`, `[server]
  index_row_cache`, default on in the server, off everywhere else). It
  keeps each memories table's full filtering projection in memory, keyed
  by the table URI, the table directory's inode and the table
  **version**. Every Lance write makes a new version, so a cached entry
  is never stale: a read whose version differs scans again. The inode is
  in the key because a store deleted and created again at the same path
  starts its versions at 1 again; without it, the deleted table's rows
  came back once the new table reached the cached version. Without an
  inode (not unix) the cache is not used. Entries unused for 10 minutes are dropped on the
  next put. With the cache the engine filters in Rust only, with no
  pushdown predicate; the Rust filters were always authoritative, so the
  output is the same: `text_query_output_is_pinned_with_the_row_cache`
  runs the pinned queries through the cache against the same golden. Measured:
  ~205 → 161–191 ms p50, CPU per query 612 → 484–574 ms. Memory: about
  1 KB per memory (20 × 1,000 memories ≈ 20 MiB).
  `the_row_cache_follows_the_table_version` pins freshness.
- **Periodic heap trim** (`[server] heap_trim_interval_secs`, default 10,
  0 = off; `daemon::server::spawn_heap_trimmer`). glibc keeps freed
  memory after a burst of queries and embeds. A trim every 10 s brought
  RSS after the load loop from 1,081 to 831 MiB (60 s: 932 MiB). One trim
  costs 14–80 ms on a blocking thread, not on the request path.

Rejected:

- `MALLOC_ARENA_MAX=2`: CPU per query 612 → 833 ms.
- A KNN in Rust over cached vectors: it would change float bits and so
  the ranking output. Not done.

## Open limits

- **All-stores query p50 is ~160–190 ms, above the 80 ms budget.** p95 is
  at about the 200 ms budget. Profile before the row cache (gdb samples
  of the server child): Lance scan 38 %, reranker 21 %, the
  `keyword_stems` JSON parse 14 %, DataFusion planning 11 %. The row
  cache removed the scan and the parse from the steady state. What stays
  is the reranker over the merged hits and one Lance vector search per
  store (20 searches). A single store's query is 70–90 ms p50.
- **RSS after one hour of load is ~800 MiB, at the budget.** It
  depends on the moment of the sample. The loaded models (embedding
  pool, reranker, NLI, T5) are most of it; they are unloaded after
  `[daemon] idle_timeout_secs` with no use, and RSS then falls.
- **The soak does not compact on the wall clock.** Compaction folds only
  ops older than `[sync] keep_ops_days` (at least a day), so a one-hour
  soak compacts nothing. The property tests cover the fold across
  compaction at every cut.
- **Initial sync is measured without the network.** `apply_<n>` and
  `rebootstrap_<n>` measure the device's work. The push of 10,000
  memories and the pull pages add the network round trips.
