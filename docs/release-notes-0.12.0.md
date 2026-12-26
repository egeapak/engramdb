# Release notes — 0.12.0

Changes since 0.11.0. 0.12 removes LanceDB, Arrow and DataFusion. The
index is LMDB only, as it has been by default since 0.11. The release
binary is 42.5 MB (x86_64 Linux; 0.10.0's was 118.9 MB), and building from
source no longer needs `protoc`. This page gives the upgrade steps, the breaking changes and
what you can notice. Most of the security, sync and storage fixes are also in
0.11.0.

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

- **Two clones of one repository.** They share one index. An upgrade or a
  `reindex` in one clone removed the other's memories from it, and with them
  the marks that keep their transcript copies from being deleted. Now each
  clone's memories stay, and a clone whose memories are missing adds them
  the first time a command opens it. Run a command in each clone once after
  the upgrade, before `engramdb reindex` in either. A query finds only the
  memories of the clone it runs in. `engramdb projects forget-checkout <path>`
  forgets a clone deleted from a folder that looks like an unmounted drive.
- **An interrupted `reindex`** leaves the old index whole.
- **A damaged index file** is an error that names the file, not a crash.
  `engramdb reindex` or `doctor --fix` moves it aside and builds a new index
  from the memory files. `doctor` reported such a store as healthy before, and
  a new session now says so too. The
  conversations and usage counts are in other files, which no repair touches.
  When the damage ends the process before any error (`Bus error`, `Aborted`),
  run `engramdb reindex --discard-index`: it moves the file aside unread.
- **Two files with one id.** A copy of a memory file made by hand, with the id
  still in it, made the next `reindex` or sync scan delete the older file, even
  when its text was different. Now the file whose name carries the id stays,
  only an identical copy is deleted, and any other copy is renamed to
  `<name>.md.duplicate` beside it. To keep both, give the copy a new id and a
  `.md` name. A delete still removes every file with the id.
- **A project that is not registered keeps its index.** Automatic maintenance
  and `projects prune` treated the data of such a project as left over. Now
  automatic maintenance keeps it while a checkout exists or may exist, and for
  30 days after the last use when every checkout is gone, such as after you
  rename the folder. `projects prune` asks first. It keeps the data while a
  checkout that 0.12 recorded exists; 0.11 and older recorded none, and it says
  how many directories that is. Run one command in each project you still use
  before the first `projects prune`. That command also registers the project.
  `doctor --fix` leaves those directories alone.
- **No circles of supersession.** Two memories that superseded each other were
  both hidden. The call that would close a circle is refused, and `doctor`
  names a circle an older version made.
- **Scripts:** `groups subscribe`, `groups unsubscribe` and `rollback` need
  `--yes` when there is no terminal or the output is JSON, and exit 1 without
  it. The `groups`
  commands printed "Aborted." and exited 0; `rollback` did not ask.
- **MCP groups:** a tool other than `create` that names a group nobody created
  gets `PROJECT_NOT_FOUND` with the known groups. It made an empty store.
- **`sync backup` fails** when a conversation index does not read, instead of
  leaving its summaries out without a word.
- **More open files.** The server, the daemon and the dashboard raise their
  limit of open files at start, and the systemd unit sets `LimitNOFILE`.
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
  other devices. `sync status` and `doctor` name such memories, and
  `engramdb delete` with their id deletes them everywhere. Some git commands
  still look like a delete of your own: `git clean` of memory files that were
  never committed, and commands that put an older version of the directory
  back, such as `git restore --source=<old>`. Put the files back before the
  next sync if you did not mean to delete the memories. The
  full list is in
  [docs/contributors/sync-oplog.md](./contributors/sync-oplog.md).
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
- **`engramdb train`.** `prepare` puts only memory text in the dataset, leaves
  out handoffs and invalidated memories, and writes private files.
  Prepare a dataset made with an older version again.
- **`OLLAMA_HOST`** may be `host` or `host:port` without a scheme, as Ollama
  itself accepts it.
- **Deleting in a supersession chain.** For A replaced by B replaced by C,
  deleting B now hands A to C instead of bringing A back beside C, and
  deleting an invalidated memory that nothing replaced reopens nothing.
  `resolve` and `review` delete like `delete`: what the memory superseded is
  reopened.
- **`resolve` and `review` update like `update`.** The corrected memory is
  embedded again (it kept the old text's vectors), and the summary and
  handoff rules apply. An update whose embedding fails is saved with a
  warning instead of ending in an error.
- **A blank id is refused** by every command and MCP tool. It matched the only
  memory of a store, so `delete` with an empty id deleted it.
- **Settled contradictions stay settled.** An MCP `update` looks for
  contradictions only when the summary or the content changed, never
  challenges a pair a reviewer rejected or confirmed, and never writes the
  same challenge twice. An invalidated memory challenges nothing.
- **A challenge that quotes a personal memory stays out of git.** Making such
  a memory shared, or the quoted one personal, is refused until the
  challenge is settled, and the background contradiction check no longer
  writes one. `doctor` reports a file that already has one.
- **CLI flags that were dropped now apply:** `update -e` with `--invalidate`,
  `--premise` and the other flags when the file did not change, and
  `add -e` / `add -i` with `--supersedes` and the decay flags.
  `update --invalidate` alone needs no embedding model. When `add -e` or
  `add -i` cannot save the memory, it keeps your text and prints the path.
- **`setup` and `doctor` find Claude Code's files** through
  `CLAUDE_CONFIG_DIR`, and count the plugin only when it is installed and
  enabled for this project or for the user.
- **`serve` finishes embeddings on SIGTERM and Ctrl-C** (up to 5 seconds), so a memory
  created just before keeps its vectors. The exit code is 143 or 130, and a
  second signal exits at once.
- **Dashboard:** names such as `ENGRAMDB_DATA_DIR` and globs such as `*.rs`
  keep every character on a memory's page, a new sign-in URL works in an open
  tab, "Last write" is current, and the graph's banner gives the store's
  total beside the number drawn.

## Security fixes

- **Linked state folders.** A cloned repository could commit `.engramdb/state/bash_retry` (or `hook_seen`, `handoff`, `state` itself) as a symlink to any directory; the SessionEnd hook then deleted the files older than two days in it. Nothing under `.engramdb/state/` is reached through a link any more: the hooks warn and leave it alone. Remove the link to get session records back.
- **Edit warnings.** The "this edit may invalidate memory" hook text put a memory's summary into the agent's context as it was written, so a committed memory could imitate a harness instruction. It is now escaped, cut to one line of 200 characters, marked as stored data, and limited to five memories per edit.
- **Links to devices.** `.engramdb/config.toml` or a memory file linked to `/dev/zero` made a hook, or the daemon serving it, read until memory ran out. These files must now be regular files of at most 1 MiB (settings) or 64 MiB (a memory). A linked settings file is still followed.
- **Linked memory files.** A symlink in the place of a memory file (`.engramdb/memories/*.md`) is no longer read: a cloned repository could link any file of yours there, and its text then reached the agent, the index and the sync server. Such a memory is treated like a file that does not parse. Its index row and vectors stay, sync sends no delete and no edit, reading or updating it fails with the reason, and `reindex` and `doctor` name it. If you made such a link yourself, replace it with the file.
- **Oversized files.** A few megabytes in git can check out as gigabytes, and hooks read the files under `.engramdb/state/` on every tool call. Session records are now read up to 4 MiB, the harvest ledger and the stats logs up to 32 MiB; a larger ledger reads as empty and refuses new entries, and a larger stats log is moved aside as `too_large.*`. An index rebuild reads at most 256 MiB of memory files per directory, smallest first; `reindex` lists the files it left out, and their index rows and vectors are kept.
- **Linked stores.** A project whose `.engramdb` or `.engramdb/memories` is a symlink (on Windows also a junction) is no longer opened: a cloned repository could point it at another project's memories, and queries, updates and deletes then worked on that project. If you made such a link yourself, replace it with a real directory, and share memories with `engramdb groups subscribe` or `engramdb projects link`. A link above `.engramdb` (a linked checkout) still works, and a git worktree with such a link keeps using the main checkout's store. `engramdb doctor` fails and names the link (as it now does for any store that exists and does not open), and the SessionStart hook tells the agent at every session start.
- **MCP maintenance tools.** `doctor`, `projects_info`, `reindex` and `gc` returned stored text (memory summaries, the committed project name, quoted parse errors) as it was. They now start with a `trust` field and escape harness tags, and so do `projects_list` paths and all error messages.
- **Terminal escapes.** `engramdb get`, `list`, `query`, `review` and the other commands printed control sequences found in a memory file, so a cloned repository could clear the screen or set the window title. Such characters, and the ones that reverse the order of the text around them, are now shown as `�`, also in error messages. Joiners, direction marks and emoji selectors stay, so text in any script is printed as written. `get --raw` writes the exact file when its output is redirected. Piped JSON is unchanged; on a terminal it holds these characters as `\uXXXX`.
- **Files made through links.** Opening a store could create a small file wherever a dangling `.engramdb/.gitignore` or `config.toml` link pointed. It no longer does. `update -e` refuses a memory file that is a symlink, because the editor would have changed the file it points to.

## For contributors

- Building no longer needs `protoc`. CI checks that no crate depends on
  LanceDB, Lance, Arrow or DataFusion.
- `crates/engram-storage/src/legacy_lance.rs` classifies an old `lancedb/`
  folder from the `lance_import` stamp 0.11 wrote in the index meta, without
  reading any LanceDB file.
- The "Upgrade from 0.10.0" CI job is back. It builds a store with the
  released 0.10.0 binary and checks that this build rebuilds it, warns once,
  and embeds it again (`crates/engram-cli/tests/cli/upgrade.rs`).
  Once 0.11.0 is published it also runs the recommended way, 0.10.0 to
  0.11.0 to this build, and expects every vector, summary and usage count.
