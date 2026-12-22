# Release notes — 0.11.0

Changes since 0.10.0. EngramDB stores its index in LMDB instead of LanceDB.
The first command that opens a store copies what LanceDB held, so nothing is
embedded again and no data is lost. This page gives the upgrade steps, the
breaking changes and what you can notice.

## Upgrade checklist

1. **Stop every older `engramdb` process, then upgrade.** That is the MCP
   servers of open Claude Code sessions (restart the sessions), the daemon
   (`engramdb daemon stop`) and the dashboard. An older process that keeps
   running still writes to the old LanceDB index. 0.11 copies most of what
   it adds on its next open (see [Mixed versions](#mixed-versions)), but not
   everything: stop it to be sure.
2. **Run any command in each project once,** for example `engramdb doctor`,
   and in each clone when you have two clones of one repository.
   The first command that opens a store for writing copies its data. The
   network server copies every store it hosts at start-up, before `/readyz`
   answers 200.
3. **Check `engramdb doctor`.** Its new "Storage migration" check says
   `Migrated from LanceDB: N records copied`. A Warn names a table that could
   not be read, with the remedy.
4. **Keep `lancedb/` while you may go back to 0.10.** 0.11 never writes it.
   0.12 removes LanceDB support, and after that you can delete the folder.
5. **The store must be on a local disk.** See [Breaking](#breaking).

## Security fixes

- **Linked state folders.** A cloned repository could commit
  `.engramdb/state/bash_retry` (or `hook_seen`, `handoff`, `state` itself) as
  a symlink to any directory; the SessionEnd hook then deleted the files older
  than two days in it. Nothing under `.engramdb/state/` is reached through a
  link any more: the hooks warn and leave it alone. Remove the link to get
  session records back.
- **Edit warnings.** The "this edit may invalidate memory" hook text put a
  memory's summary into the agent's context as it was written, so a committed
  memory could imitate a harness instruction. It is now escaped, cut to one
  line of 200 characters, marked as stored data, and limited to five memories
  per edit. One edit reads at most 20 memory files for it.
- **Links to devices.** `.engramdb/config.toml` or a memory file linked to
  `/dev/zero` made a hook, or the daemon serving it, read until memory ran
  out. These files must now be regular files of at most 1 MiB (settings) or 64
  MiB (a memory). A linked settings file is still followed.
- **Oversized files.** A few megabytes in git can check out as gigabytes, and
  hooks read the files under `.engramdb/state/` on every tool call. Session
  records are now read up to 4 MiB, the harvest ledger and the stats logs up
  to 32 MiB; a larger ledger reads as empty and refuses new entries, and a
  larger stats log is moved aside as `too_large.*`. An index rebuild reads at
  most 256 MiB of memory files per directory, smallest first; `reindex` lists
  the files it left out, and their index rows and vectors are kept.
- **Linked stores.** A project whose `.engramdb` or `.engramdb/memories` is a
  symlink (on Windows also a junction) is no longer opened: a cloned
  repository could point it at another project's memories, and queries,
  updates and deletes then worked on that project. If you made such a link
  yourself, replace it with a real directory, and share memories with
  `engramdb groups subscribe` or `engramdb projects link`. A link above
  `.engramdb` (a linked checkout) still works. `engramdb doctor` fails and
  names the link, and the SessionStart hook tells the agent each time it runs
  (start, resume, `/clear`, compaction).
- **Linked worktree stores.** A git worktree with such a link is left alone
  and uses the main checkout's store. Before, a link to that store was taken
  for a stray store of the worktree, and any command run there deleted the
  main checkout's memories.
- **Linked memory files.** A symlink in the place of a memory file
  (`.engramdb/memories/*.md`) is no longer read: a cloned repository could
  link any file of yours there, and its text then reached the agent, the
  index and the sync server. Such a memory is treated like a file that does
  not parse: its index row and vectors stay, sync sends no delete and no edit,
  and `reindex` and `doctor` name it. If you made such a link yourself,
  replace it with the file.
- **Files made through links.** Opening a store could create a small file
  wherever a dangling `.engramdb/.gitignore` or `config.toml` link pointed. It
  no longer does. `update -e` refuses a memory file that is a symlink, because
  the editor would have changed the file it points to.
- **MCP maintenance tools.** `doctor`, `projects_info`, `reindex` and `gc`
  returned stored text (memory summaries, the committed project name, quoted
  parse errors) as it was. They now start with a `trust` field and escape
  harness tags, and so do `projects_list` paths and all error messages.
- **Terminal escapes.** `engramdb get`, `list`, `query`, `review` and the
  other commands printed control sequences found in a memory file, so a cloned
  repository could clear the screen or set the window title. Such characters,
  and the ones that reverse the order of the text around them, are now shown
  as `�`, also in error messages, prompts and log lines. Text in any script
  is printed as written. `get --raw` writes the exact file when its output is
  redirected. JSON is unchanged when piped; on a terminal the same characters
  are written as `\uXXXX`.
- **Sync answers.** A device read a sync server's answer whole before it
  looked at its size, so a broken or hostile server could fill the memory of
  the daemon. Each answer now has a limit.

## Breaking

- **A store on a network or FUSE file system does not open.** LMDB maps
  its file into memory and its locks do not work across machines, so an
  open refuses a data directory on NFS, SMB, CIFS, 9P, Ceph, AFS, Lustre,
  GPFS or any FUSE file system (Linux and macOS; Windows has no such
  check). FUSE includes local ones such as sshfs, rclone and gocryptfs, and
  Docker Desktop's file sharing; 9P includes a Windows drive seen from WSL2
  (`/mnt/c`). Move the data directory to a local disk, or point
  `ENGRAMDB_DATA_DIR` at one (in WSL2, a folder in the Linux file system).
  The memory files in a checkout can stay where they are. 0.10 only warned
  about this on the network server.
- **A 0.11 backup does not restore on 0.10.** `sync backup` now writes each
  store's tables as JSON Lines compressed with zstd
  (`tables/<store>/<table>.jsonl.zst`), not as Arrow files, and the backup's
  manifest records the index backend. 0.11 restores a 0.10 backup: its
  tables are copied in by the same import as an upgrade. A 0.10 backup holds
  no vectors, so the restore embeds the memories again; for a checkout that
  the restore leaves alone (next point), the first `engramdb reindex` there
  does. 0.10 refuses a 0.11 backup.
- **`sync restore` leaves checkouts alone.** A checkout that already has its
  own `.engramdb/` is not rewound and not reindexed, so a backup can be tried
  on the machine that made it. On a machine that replaces the old one, where
  the repositories were cloned first, run `engramdb reindex` in the checkout or
  restore with `--rewrite-checkouts`.
- **Search scores change slightly.** Vectors are stored as 8-bit integers
  with a scale per chunk (392 bytes per chunk at 384 dimensions instead of
  1,536). A similarity score can differ from 0.10's in the second decimal,
  so two results with nearly equal scores can swap places. Recall at 10
  stays at 0.99 or better against the exact vectors.

## What the upgrade copies

The new index is in a `db/` folder beside `lancedb/` in each store's data
directory (`<global_data_dir>/projects/<id>/db/` for a project). On the first
writable open, 0.11:

- Rebuilds the memory rows and the relations (`edges`) from the memory
  files. This takes seconds. Rows and vectors of memories that this checkout
  does not have are kept, because another clone may have them.
- Copies every memory's vectors, so the upgrade embeds nothing. The record of
  the model that made them comes too, also from a store last opened by 0.9,
  which kept it in `manifest.toml`. Vectors that 0.10 made have a digest of
  the text they were made from, so a later `reindex` sees them as current.
  Vectors that 0.9 or earlier made have none: they work as they are, but the
  first `engramdb reindex` embeds those memories again, once.
- Copies the harvest index (`conversations`): the curated summaries and both
  vectors of each indexed session, with the model that made them. When the
  new conversation index already belongs to another model, only the summaries
  of sessions it holds are copied, and `doctor` says that the table was not.
- Copies the telemetry: usage events and each memory's usage counts, hook
  call stats, tool call stats and the newest daemon metrics.

The copy is recorded in the new index, per table. A table that could not be
read is reported by `doctor`, which names what is missing. `engramdb reindex`
reads it again, and so does an ordinary command, at most once an hour. A
write that failed is tried again on the next open. Neither stops the command.

## Mixed versions

- **An older process still running** (an MCP server of a session opened
  before the upgrade) keeps writing to `lancedb/`. Each later writable open
  of 0.11 copies what is new there: the vectors of memories created since
  the last copy, conversations indexed since, and new telemetry rows.
  `doctor` counts those as `copied later`. The same open adds the memories
  that the older process created or edited to the index. Any command, hook or
  MCP call that opens the store for writing does this. It removes nothing: a
  memory that the older process deleted keeps its index row until you run
  `engramdb reindex`, and queries leave it out because it has no file. When
  the pass fails, an open tries it again an hour later, and
  `engramdb reindex` does it at once. A later copy takes no vectors of a
  memory that existed at the first copy: one the older process embeds again
  keeps its 0.11 vectors, and `engramdb reindex` brings it up to date.
- **Two clones of one repository** on one machine have the same project id
  and share one index. The first clone that you use after the upgrade
  rebuilds the index from its own files. The vectors, conversations and
  transcript copies of memories that only the other clone has are kept, but
  queries do not find those memories yet. So **run one command in each
  clone**, for example `engramdb doctor`: it adds that clone's memories and
  removes none. As in 0.10, a full `engramdb reindex` in the registered clone
  (the one that `engramdb projects list` shows) keeps only that clone's
  memories, vectors included. In another clone it only adds, and says so. Do
  not run it in the registered clone while the clones hold different
  memories: commit and pull the memory files first.
- **Going back to 0.10** works: `lancedb/` is as 0.10 left it. 0.10 does not
  see what 0.11 wrote to its own index: vectors of memories created with
  0.11, newly indexed conversations and new telemetry, and its memory rows
  miss what 0.11 created, changed or deleted. Run `engramdb reindex` on
  0.10: it rebuilds the rows from the memory files and embeds the memories
  that have no vectors.
- **A conversation deleted with `harvest ledger rm`** is deleted from the new
  index, and later copies leave it out. `lancedb/` is never written, so if
  the session was indexed before the upgrade, its first prompt and summary
  can still be read there, and deleting `db/` copies them back. The command
  says so. To remove them for good, delete `lancedb/` once
  `doctor` says that everything is copied.
- **Sync** between 0.10 and 0.11 devices and servers works as before. The
  op log and the protocol did not change. But upgrade every device: a 0.10
  device still sends a delete for a memory file that it cannot read, or that
  git took away, and that delete reaches the 0.11 devices.

## Known limit

- **A network server with many stores needs a high limit on open files.**
  Each open store takes 4 file descriptors, 8 when it has telemetry, and the
  copy from LanceDB opens more. `serve --listen`, the daemon and the dashboard
  raise their soft limit to the hard one at start, and the systemd unit sets
  `LimitNOFILE=65536`. If you wrote the unit yourself, or a container or shell
  has a low hard limit (`ulimit -Hn`), raise it **before the first start of
  0.11**: 8 times the number of stores and some spare. `/readyz` answers 200
  also when some stores did not open, so read its `failed` list after that
  start: it must be empty. If it is not, raise the limit and restart; the
  start opens and copies those stores again. A table that could not be read is
  tried again an hour later, or at once by `engramdb reindex` (see
  `engramdb doctor`). Over the limit, a query names the stores it left out in
  `stores_unreadable`.

## Other changes you may notice

- **`doctor` has two new checks.** "Storage migration" (above) and "Index
  files", which reports the free space in an index file that is due for
  compaction.
- **Compaction is different.** LMDB reuses freed pages, so there are no
  fragments to compact. `[maintenance] compaction_fragment_threshold` and
  `compaction_min_interval_secs` have no effect. When an index file is
  4 MiB or more and a quarter of it is free, maintenance marks it, and the
  next ordinary CLI command rewrites it compacted (never a hook, `serve`,
  the daemon or the dashboard). A daemon or a server that keeps the store
  open delays this until it exits.
- **Less memory and faster reads.** A daemon starts at about 10 MiB instead
  of 35 to 66 MiB. Listing, filtering and hook paths are 13 to 120 times
  faster, and a query on 1,000 memories is about 4 times faster. Numbers:
  [docs/contributors/lmdb-backend-benchmarks.md](./contributors/lmdb-backend-benchmarks.md).
- **The dashboard shows a store only after a command opened it.** The
  dashboard opens stores read-only. A store that 0.11 never opened has no
  new index yet and answers `409 unavailable`; one whose index is still
  owed its rebuild answers `409 schema_behind`. Both clear after any
  command opens the store for writing.
- **`projects prune` keeps both harvest indexes.** A data directory with a
  `lancedb/conversations.lance` or a `db/conversations` folder holds data
  that exists nowhere else and is kept.

- **A memory file that cannot be read is kept.** A file with a byte that is
  not UTF-8, without read permission or with an I/O error was taken for a
  deleted memory, and with sync on it was then deleted on every device. It is
  now reported, keeps its index row and vectors, and sends nothing.
- **Sync sends fewer deletes.** A memory file that is missing from a git
  checkout is sent as a delete only when git shows that you removed it: you
  deleted the file by hand, or you committed its removal. Before, a commit
  followed by a checkout, a reset, a stash or a rebase could delete the memory
  on every device. When git gives no answer, no delete is sent and the command
  warns. When git cannot tell who removed a file, the memory stays on your
  other devices. `sync status` and `doctor` name such memories, and
  `engramdb delete` with their id deletes them everywhere.
  Some git commands remove a file and leave no trace of it, so they can still
  send a delete: `git clean`, `git restore --source=<old commit>`, and
  `git revert -n` followed by a commit with your own message. The full list
  is in [docs/contributors/sync-oplog.md](./contributors/sync-oplog.md).
- **Other sync fixes.** The first sync stamps every memory with its own edit
  time. An edit by hand in an ignored `.engramdb/` is sent after a checkout. A
  removed conversation leaves no uploaded copy on the server.

## For contributors

- `store-lmdb` is a default feature of the root crate and `engram-cli`.
  `--all-features` builds the same backend.
- The LanceDB build is the default features without `store-lmdb`, for the
  whole workspace: `cargo nextest run --workspace --no-default-features
  --features
  engram-cli/ollama,engram-cli/burn,engram-cli/custom-models,engram-infer/parallel`.
  With `-p`, cargo accepts `engram-infer/parallel` only when engram-infer is
  among the packages; leave it out otherwise.
  CI's "Test (LanceDB backend)" job runs the whole suite on it, and
  `check-cross` runs its platform filter on it. Phase 4 (0.12) removes it.
- The "Upgrade from 0.10.0" CI job runs `upgrade::` in engram-cli's tier 2
  against the released 0.10.0 binary (`ENGRAMDB_UPGRADE_FROM`).
- The import is `crates/engram-storage/src/backend/lmdb/lance_import.rs`;
  its tests are `store::lance_import_tests`.
