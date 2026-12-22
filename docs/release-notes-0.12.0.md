# Release notes — 0.12.0

Changes since 0.11.0. 0.12 removes LanceDB, Arrow and DataFusion. The
index is LMDB only, as it has been by default since 0.11. The release
binary is 42.5 MB (x86_64 Linux; 0.10.0's was 118.9 MB), and building from
source no longer needs `protoc`. This page gives the upgrade steps, the breaking changes and
what you can notice.

## Upgrade checklist

1. **Upgrade from 0.11 if you can.** 0.11 copies a store's LanceDB data
   (vectors, the conversation index with its curated summaries, usage
   counts and statistics) into the LMDB index the first time it opens the
   store. 0.12 does not read `lancedb/` at all. If you upgrade from 0.10 or
   older, first install 0.11 and run any command in each project once
   (`engramdb doctor` is enough), and `engramdb doctor --global` once for
   the global store, then install 0.12. A group store is copied when 0.11
   opens it: run a query in a project that subscribes to the group.
2. **Stop every older `engramdb` process, then upgrade.** That is the MCP
   servers of open Claude Code sessions (restart the sessions), the daemon
   (`engramdb daemon stop`) and the dashboard.
3. **Run `engramdb doctor` in each project.** Its "Old LanceDB data" check
   says what the old folder holds:
   - **Info:** 0.11 copied everything the index needs. Run
     `engramdb doctor --fix` in a terminal to delete the folder. The fix
     asks first, the default answer is no, and `--fix --yes` never deletes it.
   - **Warn:** the store skipped 0.11, or an older engramdb wrote to the
     folder after the copy. The message names what is lost. See
     [A store that skipped 0.11](#a-store-that-skipped-011).
4. **Restore old backups with 0.11 first.** See [Breaking](#breaking).

## Breaking

- **LanceDB is removed.** 0.12 never reads or writes a store's `lancedb/`
  folder. A store that 0.11 never opened is rebuilt from its memory files
  on its first open (see below).
- **A backup from 0.10 or older is refused.** Those backups hold LanceDB
  tables as Arrow files, which 0.12 cannot read. The message names 0.11:
  restore the backup with 0.11, run a writable command in every store until
  `engramdb doctor` reports no storage migration left, then take a new
  backup with 0.11 or 0.12. Backups written by 0.11 restore on 0.12.

## A store that skipped 0.11

When 0.12 opens a store whose data is only in `lancedb/`:

- The memories and their relations are rebuilt from the memory files. No
  memory is lost.
- The first open prints one warning that names what was not copied: the
  memory vectors, the conversation index with its curated summaries, and
  usage counts and hook and tool statistics.
- **Vectors:** an MCP session embeds the memories again when it starts, in
  the background, for its project, the global store and the groups the
  project subscribes to. It does this once per store; a session that ends
  first leaves the rest to the next one. To do it now, run
  `engramdb reindex --embeddings-only` in the project, or
  `engramdb reindex --global --embeddings-only` for the global store (no
  command reindexes a group store). Until then, semantic search finds
  nothing in that store and keyword search works as before.
- **Conversations:** run `engramdb reindex --archive-only` to index the
  stored transcript copies again. Curated summaries are lost.
- **Usage counts and statistics** start again from zero.

To keep all of it, install 0.11, run any command in that store once, and
upgrade again. `doctor` never deletes a `lancedb/` folder that still holds
data 0.11 did not copy.

`engramdb doctor --global` reports the global store's old folder the same
way. Group stores are rebuilt the same way, but `doctor` does not report
their old folders.

The old folder stays until you delete it. Once you accept the loss, delete
it by hand; `doctor` then stops warning. If you delete the store's `db/`
folder, the record that 0.11 copied `lancedb/` goes with it, and `doctor`
then reports the folder as not copied and never deletes it.

## Other changes you may notice

- **Smaller binary.** The x86_64 Linux release binary is 42.5 MB (0.10.0:
  118.9 MB; 0.11 still linked LanceDB for its import). The workspace's
  lockfile has 886 packages instead of 0.11's 1,076.
- **Faster than 0.10.** Measured on the same files with 0.10.0 and 0.12
  (release builds, no embedding model; p50 of 30 runs, 40 for the
  5,000-memory queries; `add` is one run). Most of the query speedup came
  with the LMDB index in 0.11; 0.11 was not measured here:

  | | 100 memories | 1,000 | 5,000 |
  |---|---|---|---|
  | `query` (filter) | 12.9 ms (0.10: 22.6) | 48.3 (64.3) | 228 (219) |
  | `query --mode rank` | 10.5 ms (21.9) | 43.9 (60.3) | 194 (196) |
  | hook `pre-tool-use` | 6.1 ms (16.6) | 9.4 (20.5) | 18.0 (27.4) |
  | hook `user-prompt-submit` | 8.2 ms (15.1) | 14.2 (26.8) | 47.3 (60.9) |
  | `add` one memory | 8.3 ms (21.3) | 8.6 (23.7) | 8.4 (26.1) |

  At 5,000 memories a query takes the same time as in 0.10; most of it is
  outside the index. The full numbers are in
  [docs/contributors/lmdb-backend-benchmarks.md](./contributors/lmdb-backend-benchmarks.md).

- **No fragment check.** `[maintenance] compaction_fragment_threshold` and
  `compaction_min_interval_secs` are still accepted in a config file but do
  nothing. The check they configured looked for LanceDB fragments; LMDB has
  none, yet the check still opened the store after each command, MCP
  `query` and daemon-served hook. LMDB's own compaction (`optimize`, run by
  the maintenance pass) is unchanged.

- **Sync sends fewer deletes.** A memory file that is missing from a git
  checkout is sent as a delete only when git shows that you removed it: you
  deleted the file by hand, or you committed its removal. Before, a commit
  followed by a checkout, a reset, a stash or a rebase could delete the memory
  on every device. When git gives no answer, no delete is sent and the command
  warns. When git cannot tell who removed a file, the memory stays on your
  other devices: delete it with `engramdb delete` on one that still has it.
- **An unreadable memory file is kept.** Sync and `reindex` no longer take a
  file they cannot read, or one that is not UTF-8, for a deleted memory.
  `doctor` names such files.
- **`sync restore` leaves checkouts alone.** A checkout that already has its own
  `.engramdb/` is not rewound and not reindexed, so a backup can be tried on
  the machine that made it. On a machine that replaces the old one, where the
  repositories were cloned first, run `engramdb reindex` in the checkout or
  restore with `--rewrite-checkouts`.
- **Other sync fixes.** The first sync stamps every memory with its own edit
  time. An edit by hand in an ignored `.engramdb/` is sent after a checkout. A
  removed conversation leaves no uploaded copy on the server. A device limits
  how much it reads from the server.

## For contributors

- Building no longer needs `protoc`. CI checks that no crate depends on
  LanceDB, Lance, Arrow or DataFusion.
- `crates/engram-storage/src/legacy_lance.rs` classifies an old `lancedb/`
  folder from the `lance_import` stamp 0.11 wrote in the index meta, without
  reading any LanceDB file.
- The "Upgrade from 0.10.0" CI job is back. It builds a store with the
  released 0.10.0 binary and checks that this build rebuilds it, warns once,
  and embeds it again (`crates/engram-cli/tests/cli/upgrade.rs`).
  The upgrade from 0.11 has no CI job yet: it needs a released 0.11.0
  binary.
