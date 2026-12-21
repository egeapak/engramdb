# LMDB and LanceDB backends: measured side by side

This page holds the Phase 2 measurements of the LMDB backend (`store-lmdb`)
against LanceDB, the backend the default build still used then. Both builds
came from one commit; only the `engram-storage/store-lmdb` feature differed.
The last section compares the 0.12 release with 0.10.0. The
`store-lmdb` feature and the LanceDB backend are gone since 0.12, so the
commands below no longer build; they record how the Phase 2 numbers were
taken.

## How the numbers were taken

- Machine: a 4-core Intel Xeon at 2.30 GHz, 15 GiB of memory, Linux.
- Profile: `eval` (the release settings with thin LTO). Both builds use the
  same profile, so the ratio is fair; the absolute numbers of a fat-LTO
  release build may differ a little.
- Criterion: `cargo bench --profile eval --bench benchmarks [--features
  engram-storage/store-lmdb] -- --sample-size 10 --warm-up-time 1
  --measurement-time 3 'storage|retrieval|hook_path|ops|scale_1k'`. The
  short sampling keeps the run under an hour; the median is shown.
- Memory: `cargo bench --profile eval --bench memory_footprint
  [--features engram-storage/store-lmdb] -- --check`. Every bound holds on
  both backends.

## Time (Criterion median)

| Bench | LanceDB | LMDB | LMDB is |
|---|---:|---:|---:|
| `storage/store_open` | 2.53 ms | 1.72 ms | 1.5× faster |
| `storage/store_get` | 335 µs | 271 µs | 1.2× faster |
| `storage/store_list/10` | 3.25 ms | 51 µs | 63× faster |
| `storage/store_list/100` | 25.8 ms | 210 µs | 123× faster |
| `storage/store_list_for_filtering/10` | 5.06 ms | 72 µs | 71× faster |
| `storage/store_list_for_filtering/100` | 33.0 ms | 393 µs | 84× faster |
| `storage/store_create` | 11.2 ms | 2.28 ms | 4.9× faster |
| `storage/store_get_batch/100` | 2.52 ms | 2.52 ms | equal (file reads) |
| `storage/store_batch_exists/100` | 320 µs | 314 µs | equal (file stats) |
| `retrieval/retrieve_scope_only/10` | 6.15 ms | 246 µs | 25× faster |
| `retrieval/retrieve_scope_only/100` | 41.3 ms | 619 µs | 67× faster |
| `retrieval/index_filters/50` | 6.8 µs | 7.9 µs | 16 % slower |
| `retrieval/index_filters/100` | 13.2 µs | 16.4 µs | 24 % slower |
| `hook_path/hook_inprocess/10` | 9.37 ms | 745 µs | 13× faster |
| `hook_path/hook_inprocess/100` | 54.3 ms | 1.87 ms | 29× faster |
| `ops/doctor/100` | 35.1 ms | 7.64 ms | 4.6× faster |
| `ops/compress_candidates/100` | 27.5 ms | 296 µs | 93× faster |
| `scale_1k/query_rank` | 10.7 ms | 2.57 ms | 4.1× faster |
| `scale_1k/query_semantic` | 23.4 ms | 5.41 ms | 4.3× faster |
| `scale_1k/query_filtered` | 8.58 ms | 2.39 ms | 3.6× faster |
| `scale_1k/vector_search` | 3.73 ms | 242 µs | 15× faster |
| `scale_1k/create_one` | 23.3 ms | 1.73 ms | 13× faster |
| `scale_1k/reindex` | 87.1 ms | 57.6 ms | 1.5× faster |

`retrieval/index_filters` builds the filter expression and applies it to
rows already in memory; it reads no index. The two builds compile that code
the same way, so the difference is most likely code layout. It is a few
microseconds in a path that costs milliseconds in total, and the queries
that use it (`scale_1k/query_*`) are 3.6 to 4.3 times faster.

## Memory (`memory_footprint`)

| Scenario | LanceDB | LMDB |
|---|---:|---:|
| Daemon started, nothing loaded (RSS) | 35.6 to 66.6 MiB | 9.9 to 11.5 MiB |
| Daemon, open/close cycle 8, after the close (RSS) | 75.1 MiB | 18.8 MiB |
| Daemon, 2,000 embed requests after warm-up | +0.1 MiB | +0.1 MiB |
| MCP store path, 6 projects, cycle 5 (RSS) | 116.4 MiB | 59.5 MiB |
| MCP store path, growth from cycle 1 to cycle 5 | +2.8 MiB | +14.7 MiB |

The MCP store path grows more on LMDB in the first cycles. Run for 20
cycles (the same 6 projects, 5 new memories each per cycle), its heap rises
from 30 MiB to 56 MiB by cycle 12 and then stays there (56.7 MiB at
cycle 20). It is allocator growth that settles, not a leak, and the total
stays below the LanceDB figure. The bench's bound (64 MiB) holds.

## Crash and platform tests

- `backend::lmdb::process_tests` kills writers and readers in other
  processes: a writer killed inside a transaction, readers killed with a
  transaction open, map growth while another process reads, compaction
  while another process holds the environment, and (from this PR) a store
  index writer killed at random points over 8 rounds, with an index reader
  killed every other round. Every committed batch is whole, no row lacks
  its vectors flag or has vectors it does not own, and the next open frees
  the dead readers' slots.
- `check-cross` runs those tests on macOS and Windows. In Phase 2 it ran
  its platform filter on both backends.
- In Phase 2 a `Test (LanceDB backend)` job ran clippy and the whole suite
  on the default features (LanceDB), and the other test jobs ran on LMDB,
  because `--all-features` turned `store-lmdb` on. Since 0.12 every job runs
  on LMDB, the only index.

## Release-build gates (phase 4.3, 0.12 against 0.10.0)

Phase 2 left the gates below for a release build. They were measured in
phase 4.3 on the same machine, with the fat-LTO release binary of 0.12
(commit a6db935c) and the published 0.10.0 binary (LanceDB). Both binaries
read the same memory files.

**Binary size** (x86_64 Linux): 42.5 MB, against 118.9 MB for 0.10.0. The
plan's gate is 55 MB. `Cargo.lock` went from 1,076 to 886 packages
(PR #271).

**CLI and hooks** (`tools/cli-latency-bench/bench.py`): each binary indexes
the same files, then each command runs 30 times. The time is wall-clock p50
with process start-up, no model loaded, hooks in-process. `reindex` and
`add` are one run each.

| Measure | 100: 0.12 | 100: 0.10 | 1,000: 0.12 | 1,000: 0.10 | 5,000: 0.12 | 5,000: 0.10 |
|---|---:|---:|---:|---:|---:|---:|
| `query` (filter, text) | 12.9 ms | 22.6 ms | 48.3 ms | 64.3 ms | 232 ms | 250 ms |
| `query --mode rank` (path) | 10.5 ms | 21.9 ms | 43.9 ms | 60.3 ms | 200 ms | 193 ms |
| `list` | 9.6 ms | 18.5 ms | 43.2 ms | 58.1 ms | 183 ms | 201 ms |
| hook `pre-tool-use` | 6.1 ms | 16.6 ms | 9.4 ms | 20.5 ms | 18.0 ms | 27.4 ms |
| hook `post-tool-use` | 5.3 ms | 10.8 ms | 5.3 ms | 10.9 ms | 8.9 ms | 10.7 ms |
| hook `session-start` | 7.8 ms | 16.4 ms | 11.0 ms | 20.2 ms | 23.5 ms | 29.6 ms |
| hook `user-prompt-submit` | 8.2 ms | 15.1 ms | 14.2 ms | 26.8 ms | 47.3 ms | 60.9 ms |
| `add` one memory | 8.3 ms | 21.3 ms | 8.6 ms | 23.7 ms | 8.4 ms | 26.1 ms |

The one-run `reindex` and the 5,000-memory queries were noisy, so they were
measured again, 8 `reindex` runs and 40 queries per binary, alternating
the binaries:

| Measure (p50) | 0.12 | 0.10 |
|---|---:|---:|
| `reindex`, 1,000 memories | 72 ms | 113 ms |
| `reindex`, 5,000 memories | 320 ms | 343 ms |
| `query --mode rank`, 5,000 | 194 ms | 196 ms |
| `query` (filter), 5,000 | 228 ms | 219 ms |

At 5,000 memories a query takes the same time on both: within the noise of
this machine, and most of the time is outside the index (the staleness
check, the scoring of every row, the file reads after the cut). Every other
command is faster on 0.12.

**Server** (`crates/engram-server/src/tests/server_budgets.rs`, 20 stores
of 1,000 memories, models staged):

| Measure | 0.12 | 0.10 | Budget |
|---|---:|---:|---:|
| Fill: 20,000 ops pushed and applied | 36.3 s | 46.6 s | |
| One-store query p50 | 56.3 ms | 64.8 ms | |
| All-stores query p50 / p95 | 78.9 / 104.6 ms | 79.5 / 97.8 ms | 80 / 200 |
| RSS at start | 64 MiB | 96 MiB | |
| RSS after 101 queries | 457 MiB | 470 MiB | 400 |
| RSS after 1,000 queries and 500 creates | 670 MiB | 707 MiB | 800 |
| Time and CPU of that load | 110 s, 265 s CPU | 184 s, 493 s CPU | |

The all-stores query is not slower and meets its 80 ms target on both (the
0.10 number already includes the server performance pass). The load with
writes takes 40% less time and 46% less CPU. RSS is a little lower, under
the plan's 800 MiB gate, but both releases are over the test's 400 MiB
bound after 101 queries, so the test fails on both: most of that memory is
the models and their pools, not the index. This is not new in 0.12 and is
left open.

**Not measured again here:** `memory_footprint` (Phase 2 above: every bound
holds on LMDB) and `examples/reindex_incremental_bench.rs`.
