# LMDB and LanceDB backends: measured side by side

This page holds the Phase 2 measurements of the LMDB backend (`store-lmdb`)
against LanceDB, the backend the default build still uses. Both builds come
from one commit; only the `engram-storage/store-lmdb` feature differs.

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
- `check-cross` runs those tests on macOS and Windows, and runs its
  platform filter on both backends.
- The `Test (LanceDB backend)` job runs clippy and the whole suite on the
  default features (LanceDB); the other test jobs run on LMDB, because
  `--all-features` turns `store-lmdb` on.

## Not measured here

The plan's other gates need a release build or a server and are measured
in phase 3, before the release that switches the default: hook latency
through the daemon, CLI query latency at 5,000 memories, the server's
all-stores query and RSS, `examples/reindex_incremental_bench.rs`, and the
release binary size.
