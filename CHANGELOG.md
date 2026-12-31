# Changelog

This file lists the notable changes of each release. Each release also has a
page with the upgrade steps and the full detail. Numbers in parentheses are
pull requests.

## [Unreleased]

## [0.13.0] - 2026-12-31

The full detail:
[docs/release-notes-0.13.0.md](./docs/release-notes-0.13.0.md).

### Added

- `harvest`, conversation search and the transcript copies cover the
  conversations of the Antigravity CLI (`agy`). Each session is matched to a
  project by the workspace agy recorded (#292).
- `harvest`, conversation search and the transcript copies cover pi sessions,
  and `plugins/pi/` is a pi package with the MCP server, hooks and skills
  (#293).
- `engramdb hook --harness <id>` speaks another harness's hook protocol
  (#292).

### Changed

- On Apple Silicon a model that runs alone uses the performance cores only. The
  efficiency cores held up every step: with 6 threads instead of 8 an M1 Pro
  embeds a text in about half the time. `ENGRAMDB_BURN_THREADS` still sets the
  number. The shared daemon's pooled embedding sessions are not affected (#289).

### Fixed

- The Antigravity plugin works. agy skipped its whole `hooks.json`, never
  applied its rule, and ran its MCP server in the plugin's folder (#292).
- `harvest` no longer matches a session to a project when the log records a
  relative directory or one with `..` in it (#291).

## [0.12.1] - 2026-12-30

The full detail:
[docs/release-notes-0.12.1.md](./docs/release-notes-0.12.1.md).

### Changed

- `doctor` looks for changed watch paths only where they can match: a file by
  its name, a directory or a glob in its own folder. It read every file of the
  project before, which a pattern such as `**/*.rs` still needs (#286).
- A memory that watches one file is no longer reported by `doctor`, or by the
  warning after an edit, when another file in the same directory changes
  (#286).
- `doctor` checks a watched file in a dotted directory, `target` or
  `node_modules` when the memory gives its exact path, such as
  `.claude/CLAUDE.md`. It ignored it before (#286).

### Fixed

- `doctor` no longer follows a link out of the project when it looks for
  changed watch paths. A link to `/Applications` made it read that folder too,
  for minutes. Inside the project it follows at most two links on one path,
  and no circle (#285).

## [0.12.0] - 2026-12-22

Upgrade steps and the full detail:
[docs/release-notes-0.12.0.md](./docs/release-notes-0.12.0.md).
Most of the security, sync and storage fixes below are also in 0.11.0.

### Breaking

- LanceDB, Arrow and DataFusion are removed. 0.12 no longer reads a store's
  `lancedb/` folder: open each store once with 0.11 first, which copies its
  data into the LMDB index. A store that 0.11 never opened is rebuilt from
  its memory files.
- A backup written by 0.10 or older (LanceDB tables) is refused, with a
  message. Restore it with 0.11, open every store there once with a writable
  command until `engramdb doctor` reports no storage migration left, then take a
  new backup there.

### Added

- `doctor` reports an old `lancedb/` folder ("Old LanceDB data"): Info when
  0.11 copied everything, with `doctor --fix` to delete it; Warn naming what
  is lost when the store skipped 0.11 (#272).
- An MCP session embeds the memories of a store that skipped 0.11 again
  when it starts, in the background: its project, the global store and its
  subscribed groups (#272).
- `engramdb projects forget-checkout <path>` forgets a clone that was deleted
  from a folder that looks like an unmounted drive.
- `engramdb reindex --discard-index` rebuilds an index so damaged that every
  command ends before it can report the damage. It moves the old file aside
  without reading it.
- `doctor` reports memory files moved aside ("Files moved aside"), memories
  that supersede each other in a circle, and, also in a fresh clone, live
  memories with no vectors.

### Changed

- `groups subscribe`, `groups unsubscribe` and `rollback` exit 1 when they need
  confirmation and there is no terminal, or the output is JSON; pass `--yes`.
  `rollback` did not ask before.
- An ordinary command registers a project whose store the registry does not
  know, as the session start already did.
- MCP: a `group:<name>` that nobody created is an error for every tool but
  `create`. It made an empty store before.
- Building from source no longer needs `protoc`.
- The release binary is 42.5 MB (x86_64 Linux; 0.10.0's was 118.9 MB).
  Commands and hooks are 1.3 to 3 times faster than in 0.10.0 at 100 and
  1,000 memories, most of it from the LMDB index 0.11 brought (#271).
- `[maintenance] compaction_fragment_threshold` and
  `compaction_min_interval_secs` are still read but do nothing: the check
  they configured is gone. It looked for LanceDB fragments, and still opened
  the store for writing on every command, an MCP `query` and every
  daemon-served hook.
- `sync restore` no longer rewinds or reindexes a checkout that has its own
  `.engramdb/`. `--rewrite-checkouts` does, for a machine that replaces the
  old one.
- Deleting the middle of a supersession chain hands what it replaced to its
  successor; deleting an invalidated memory with no successor reopens nothing.
- An update whose embedding fails is saved with a warning, not an error.
- `serve` over stdio finishes embeddings on SIGTERM and Ctrl-C before it exits,
  with code 143 or 130; a second signal exits at once.
- `add -e` and `add -i` keep the text in a private file when the memory is
  refused, and check every flag before they ask for anything.

### Fixed

- Two memory files with one id (a copy made by hand) no longer cost you the
  older one. A reindex and a sync scan keep the file whose name carries the id,
  delete a copy only when it is identical, and move any other copy aside as
  `<name>.md.duplicate`. A warning and `doctor` name it. An update does the
  same with a file of that id in the other visibility directory. A delete
  still removes every file with the id.
- Automatic maintenance keeps the index, vectors and usage counts of a project
  that is not in the registry (a clone used only from the command line) while
  one of its checkouts exists or none is recorded, and for 30 days after the
  last use when they are all gone (a renamed folder). `projects prune` keeps
  them while a recorded checkout exists, and before it asks says how many of
  the directories it would remove record none (0.11 and older recorded none). `doctor` neither
  counts nor removes those.
- A memory file copied by hand from the shared to the personal directory is a
  personal memory, whatever its hidden block says. An update of it overwrote
  the shared file, and sync sent its text as shared.
- A memory can no longer supersede one that supersedes it, directly or through
  others: both were hidden from every query. `doctor` names a circle made by an
  older version.
- With two clones of one repository, `list`, `review`, `stats`, `compress` and
  `gc` no longer act on memories only the other clone has.
- A very large `[thresholds]` or `[handoff]` number of days no longer ends the
  process.
- A transcript path that is not a regular file no longer blocks `harvest` and
  the SessionEnd hook.
- `doctor --global` no longer creates a project store for the global folder,
  leaves out the checks that only a project has, and names `--global` in the
  commands it suggests.
- MCP error codes: `create`, `list` and a filter query with no signal say what
  the caller did wrong. `resolve` refuses an `update` that changes nothing, and
  `challenge` refuses empty evidence.
- `handoff tidy` no longer calls a branch with no commit yet gone.
- Sync: work in git (a commit, then a checkout, a reset, a stash, a rebase or
  a deleted branch) no longer deletes memories on your other devices. A
  missing file is sent as a delete only when git shows that you removed it.
  `git clean` and `git restore --source=<old>` still count as that.
  `sync status` and `doctor` name the memories that are live in sync and have
  no file in this checkout, and `delete` accepts their ids.
- Sync: deleting a memory that replaced another one opens the replaced one
  again on every device, also from a branch that has neither. `doctor` names a
  memory that is open although another one supersedes it.
- Sync and `reindex`: a memory file that cannot be read, or is not UTF-8, no
  longer counts as deleted. `doctor` names it.
- Sync: the first sync of a store gives every memory its own edit time, so an
  older copy no longer wins over a newer one from another device.
- Sync: `sync restore` into another data directory no longer changes the live
  stores of the machine that made the backup.
- Sync: with `.engramdb/` in `.gitignore`, an edit by hand before a checkout
  or a pull is sent.
- Sync: `harvest ledger rm` deletes every uploaded copy of the conversation on
  the server, not only the newest.
- Sync: a received change whose file could not be written is no longer undone
  by the next local edit, and a server feed that cannot be read after a failed
  write no longer uses sequence numbers twice.
- `update -e` never opens an editor's backup (`.md~`, `.bak`) instead of the
  memory.
- A memory file saved as "UTF-8 with BOM" is read like any other.
- A linked sub-project's harvest ledger is not lost when moving its entries
  to the root project fails part-way.
- An index file that was cut short (an interrupted copy or restore) is an
  error that names the file, not a crash with `SIGBUS`. One such store no
  longer stops the network server. A damaged file's error names it too.
- `engramdb reindex` and `doctor --fix` repair a damaged index file: it is
  moved aside and a new index built from the memory files. They failed with
  the same error before, and `doctor` reported the store as healthy.
- `sync backup` fails when a conversation index does not read. It left the
  curated summaries out without a word. A machine-wide harvest search names
  such a project as skipped.
- A command in a second container on the server's data volume says why it is
  refused ("Resource temporarily unavailable" before) and names `docker exec`.
- `serve --listen`, the daemon and the dashboard raise their limit of open
  files, and the systemd unit sets `LimitNOFILE`. A server with more than
  about 250 stores (60 on macOS) could not open the rest.
- With two clones of one repository on a machine, an upgrade or a `reindex` in
  one clone keeps the other's memories in the index they share. They were
  removed without a word.
- Transcript copies that a memory cites are not deleted when the memory is
  missing from the index: the memory files are checked too, and the cleanup
  is skipped when a file cannot be read.
- A `reindex` that is killed leaves the old index whole. It left an empty one
  that no later command repaired, and lost the index rows of files that do
  not parse.
- `engram-train prepare` reads memory files by their real format (hidden
  blocks, provenance and escapes no longer reach the dataset) and leaves out
  handoffs and invalidated memories.
- `engram-train` writes datasets and models with mode 0600, checks its output
  paths before it trains, and copies no memory files into a staging folder.
- `engram-train prepare --all-projects` skips only real git worktrees and names
  them; commands that change the model manifest wait for each other.
- `OLLAMA_HOST` works in every form Ollama accepts (`host`, `host:port`,
  `0.0.0.0`, a URL with a path), and messages never show its password.
- `resolve` and `review` delete and update like `delete` and `update`: a
  delete reopens what the memory superseded, an update embeds the new text.
- A change that could name a personal memory in a committed file is refused
  while a memory file it has to check cannot be read. It was allowed.
- A blank memory or session id is refused; it matched the only memory of a
  store, and `delete` deleted it.
- An MCP update no longer brings back a contradiction a reviewer settled, nor
  repeats a challenge.
- Neither a visibility change nor a background contradiction check writes a
  challenge that quotes a personal memory into a committed file; `doctor`
  reports one that got there by hand or by sync.
- `doctor` says when the plugin is disabled, or installed for another project
  only, instead of "not found".
- `delete` removes a memory whose file does not parse, as the MCP tool does.
- Opening a store while another process creates it waits for it instead of
  failing with "No such file or directory".
- MCP `get` and `update` answer a blank id with `VALIDATION_ERROR`.
- `update -e` applies every flag when the file did not change, `add -e` and
  `add -i` apply `--supersedes` and the decay flags, and
  `update --invalidate` needs no embedding model.
- `doctor` no longer reports the socket of a stopped daemon as a failure.
- `setup` and `doctor` honour `CLAUDE_CONFIG_DIR`, and a plugin installed for
  another project no longer stops `setup` from writing the hooks.
- `get --raw` and `get --path` find a memory whose title was edited by hand,
  and `memory://context/{path}` accepts an escaped path.
- Dashboard: underscores and asterisks in names and globs are kept, a new
  sign-in URL works in an open tab and the sign-in messages say how to get
  one, a project whose id changed is read from its new index, an index that
  must be rebuilt is described as such, "Last write" is current, and the
  graph's contradiction banner gives the store's total.

### Security

- Hooks no longer read, write or delete anything through a symlink at `.engramdb`, `.engramdb/state` or a folder in it. SessionEnd deleted files older than two days in whatever directory a cloned repository linked there.
- The PostToolUse warning shows a memory's summary defanged, on one line of at most 200 characters, under a trust note, and names at most five memories. One edit reads at most 20 memory files for it.
- `config.toml`, `manifest.toml` and memory files are read only when they are regular files, up to 1 MiB (settings) or 64 MiB (memories). A link to `/dev/zero` in a cloned repository made every hook read until memory ran out.
- Files under `.engramdb/state/` are read up to 4 MiB (session records) or 32 MiB (the harvest ledger and the stats logs), and one index rebuild reads at most 256 MiB of memory files per directory. What is over a limit is reported and kept, never replaced or dropped from the index.
- A project store whose `.engramdb` or `.engramdb/memories` is a symlink is refused. A cloned repository could link another project's memories there, and `query` and `delete` then worked on them. A git worktree with such a link still uses the main checkout's store. `doctor` fails with the reason, and SessionStart tells the agent.
- MCP `doctor`, `projects_info`, `reindex` and `gc` mark their payload as stored text (`trust` first) and escape it, and so do `projects_list` paths and every error message.
- CLI output neutralizes terminal escapes in stored text (summary, content, tags, challenges, …) and in error messages. Text in any script and emoji sequences are printed as written. `get --raw` still writes the exact file when its output is not a terminal. JSON is unchanged when piped; on a terminal the same characters are written as `\uXXXX`. Prompts, progress bars and log lines go through the same filter.
- Opening a store no longer creates a file through a dangling link at `.engramdb/.gitignore` or `config.toml`, and `init --template` replaces a linked `config.toml` instead of writing to its target.
- A memory file that is a symlink is no longer read. It counts as a file that does not parse: its index row and vectors stay, sync sends no delete, and `reindex` and `doctor` name it. Before, a cloned repository could link any file of yours into its memories.
- `update -e` no longer opens a memory file that is a symlink, or a file of a linked store, in the editor.
- A device reads the sync server's answers only up to a size limit.

## [0.11.0] - 2026-12-22

Upgrade steps and the full detail of the index change:
[docs/release-notes-0.11.0.md](./docs/release-notes-0.11.0.md).

### Security

- Hooks no longer read, write or delete anything through a symlink at
  `.engramdb`, `.engramdb/state` or a folder in it. SessionEnd deleted files
  older than two days in whatever directory a cloned repository linked there.
- The PostToolUse warning shows a memory's summary defanged, on one line of at
  most 200 characters, under a trust note, and names at most five memories.
  One edit reads at most 20 memory files for it.
- `config.toml`, `manifest.toml` and memory files are read only when they are
  regular files, up to 1 MiB (settings) or 64 MiB (memories). A link to
  `/dev/zero` in a cloned repository made every hook read until memory ran
  out.
- Files under `.engramdb/state/` are read up to 4 MiB (session records) or 32
  MiB (the harvest ledger and the stats logs), and one index rebuild reads at
  most 256 MiB of memory files per directory. What is over a limit is reported
  and kept, never replaced or dropped from the index.
- A project store whose `.engramdb` or `.engramdb/memories` is a symlink is
  refused. A cloned repository could link another project's memories there,
  and `query` and `delete` then worked on them. A git worktree with such a
  link uses the main checkout's store. `doctor` fails with the reason.
- A memory file that is a symlink is no longer read; it counts as a file that
  does not parse. A cloned repository could link any file of yours into its
  memories.
- Opening a store no longer creates a file through a dangling link at
  `.engramdb/.gitignore` or `config.toml`, and `update -e` does not open a
  linked memory file in the editor.
- MCP `doctor`, `projects_info`, `reindex` and `gc` mark their payload as
  stored text (`trust` first) and escape it, and so do `projects_list` paths
  and every error message.
- CLI output, prompts, progress bars and log lines neutralize terminal escapes
  in stored text. `get --raw` still writes the exact file when its output is
  not a terminal, and piped JSON is unchanged.
- A device reads a sync server's answers only up to a limit.

### Breaking

- The index is LMDB instead of LanceDB, in a `db/` folder beside `lancedb/`.
  The first command that opens a store for writing copies its vectors,
  conversations and telemetry from `lancedb/`, so nothing is embedded again.
  `lancedb/` is never written; keep it while you may go back to 0.10. Search
  scores can differ in the second decimal (8-bit vectors) (#256-#265).
- A store on a network file system does not open (Linux and macOS): LMDB's
  locks do not work across machines (#256).
- `sync backup` writes backup format 2: tables as JSON Lines with zstd, and
  the memory vectors, so a restore embeds nothing again. 0.11 restores a
  0.10 backup; 0.10 refuses a 0.11 one (#260, #267).
- `sync restore` no longer rewinds or reindexes a checkout that has its own
  `.engramdb/`. `--rewrite-checkouts` does, for a machine that replaces the
  old one.

### Added

- `engramdb health` asks a network server's `/readyz` and exits 0 when it is
  ready. The Docker image's health check runs it.
- `doctor` reports the copy from LanceDB ("Storage migration") and index
  files due for compaction ("Index files") (#262, #266).

### Fixed

- A git worktree whose `.engramdb` or `.engramdb/memories` is a symlink is
  left alone. A link to the main checkout's own store was taken for a stray
  store, and moving it into the main checkout deleted the main checkout's
  memories.
- A store upgraded from 0.9 straight to 0.11 keeps the record of the model
  that made its vectors.
- A table that could not be read from `lancedb/` is tried again, at once by
  `engramdb reindex` and at most once an hour by other commands. Before, it
  was left out for good. `doctor` names what is missing.
- Conversations that another embedding model made are reported as not copied,
  and their summaries are kept for the sessions that are indexed here.
- Memories that an older process creates or edits after the upgrade are added
  to the index by the next command, which removes nothing.
- Two clones of one repository keep each other's index rows and vectors in the
  upgrade. Run one command in each clone to index its memories.
- A memory file that cannot be read (not UTF-8, no permission, an I/O error)
  is reported and kept. It was taken for a deleted memory, and sync deleted it
  on every device.
- Sync: work in git (a commit, then a checkout, a reset, a stash, a rebase or
  a deleted branch) no longer deletes memories on your other devices. A
  missing file is sent as a delete only when git shows that you removed it.
  `sync status` and `doctor` name the memories that are live in sync and have
  no file in this checkout, and `delete` accepts their ids. `git clean`,
  `git restore --source=<old commit>`, and `git revert -n` with a commit of
  your own can still send a delete. Upgrade every device: a 0.10 device still
  sends a delete for a file that it cannot read.
- Sync: deleting a memory that replaced another one opens the replaced one
  again on every device, also from a branch that has neither. `doctor` names a
  memory that is open although another one supersedes it.
- Deleting the middle of a supersession chain (A replaced by B, B by C) hands
  what it replaced to its successor: A stays closed, now replaced by C.
  Deleting a memory that was invalidated with no successor reopens nothing.
  `resolve` with `delete` follows the same rules.
- An empty memory or session id is refused everywhere (CLI and MCP). It
  matched the only memory of a store, or the only session of the ledger, so
  `delete ''` and `harvest ledger rm '' --force` deleted it.
- Sync: the first sync of a store gives every memory its own edit time, so an
  older copy no longer wins over a newer one from another device.
- Sync: `sync restore` into another data directory no longer changes the live
  stores of the machine that made the backup.
- Sync: with `.engramdb/` in `.gitignore`, an edit by hand before a checkout
  or a pull is sent.
- Sync: `harvest ledger rm` deletes every uploaded copy of the conversation on
  the server, not only the newest.
- Sync: a received change whose file could not be written is no longer undone
  by the next local edit, and a server feed that cannot be read after a failed
  write no longer uses sequence numbers twice.
- A conversation removed with `harvest ledger rm` does not come back from
  `lancedb/`.
- `harvest ledger rm` says when the conversation can still be read in the
  `lancedb/` folder of 0.10, which no command changes.
- `serve --listen`, the daemon and the dashboard raise their limit of open
  files, and the systemd unit sets `LimitNOFILE`. A server with many stores
  could not open, or not copy, the rest.

### Changed

- Reads are faster and use less memory: a daemon starts at about 10 MiB
  instead of 35 to 66 MiB, and a query on 1,000 memories is about 4 times
  faster (#263).
- `[maintenance] compaction_fragment_threshold` and
  `compaction_min_interval_secs` have no effect on the LMDB index (#262).

- The Docker image is distroless (`gcr.io/distroless/cc-debian13`): no shell
  or package manager, about 60 MB compressed instead of 80 MB. It still runs
  as uid 10001 with the same volumes, so existing volumes keep working.

## [0.10.0] - 2026-12-18

Upgrade steps, breaking changes and the full detail:
[docs/release-notes-0.10.0.md](./docs/release-notes-0.10.0.md). The November
code-review fixes are described in
[release-notes-review-fixes.md](./docs/release-notes-review-fixes.md) and
[release-notes-security.md](./docs/release-notes-security.md).

### Breaking

- ONNX Runtime is no longer used. Every local model runs on EngramDB's own
  inference engine, and only the models that engine runs are offered. A
  config that names a removed model turns that model off, and `doctor`
  reports it (#181, #184).
- `[daemon]` and `[security]` are read only from the global config file. The
  new `[server]`, `[remote]`, `[sync]` and `[dashboard]` sections are global
  too. A copy in a project config is ignored, with a warning (#132, #154,
  #201).
- `allow_cross_project_writes` defaults to `false`. MCP `projects_link` and
  `projects_unlink` outside the session's own project need the cross-project
  gates (#154).
- `[nli].model` must be the built-in model, unless the global config sets
  `[security] allow_custom_model_repos = true` (#154).
- A `supersedes` id must name exactly one memory, and a decay above 1,000
  years is refused (#154).
- `manifest.toml` now holds only the project's identity. The schema stamp,
  the embedding fingerprint and the counts move to `index_state.toml` in the
  data directory. The first open moves them; commit that one-time change
  (#236, #238).
- A store that holds a handoff cannot be opened by an older EngramDB.
  Upgrade every copy, the server included, before the first handoff is
  saved. A session that ends with edits and no handoff gets an automatic
  draft, which is a handoff too: set `[handoff] auto_draft = false` until
  every copy is upgraded. A device and a server on different sides of this
  release refuse to sync (`409 upgrade_required`). Restart open Claude Code
  sessions after the upgrade (#224, #225, #232).
- When nothing clears the threshold, `rank` mode returns the best 3
  results, marked `below_threshold`, instead of an empty list. Set `[retrieval] rank_fallback = 0` for the old behavior
  (#133).
- The dashboard API returns 400 for `layout_width` below 40 (#154).
- If you run `engramdb setup` by hand instead of the plugin, run it again
  to get the new `Stop` and `PostToolUseFailure` hooks and matchers (#133,
  #231).
- `--format json` output and MCP results keep the field order instead of
  sorting keys (#160, #162).

### Added

- **Handoffs.** A session saves a note for the next one (`handoff save`,
  `load`, `list`, `close`, `reopen`, `tidy`, `import`), with MCP tools, a
  resource, a prompt and the `/engram:handoff` and `/engram:resume`
  commands. Hooks steer saves and loads, the `Stop` hook asks once to save,
  and a session that ends with edits and no handoff gets an automatic draft
  (#224–#234).
- **Self-hosted server.** `engramdb serve --listen <addr>` runs one MCP
  server for every store on the machine, with `/healthz`, `/readyz`, an
  all-stores query and a maintenance timer (#203, #207, #222, #223).
- **Sync between machines.** `remote attach` / `detach`, `sync`,
  `sync status`, `sync verify` and `sync attach-project`. The daemon syncs in
  the background. Memories, harvest reviews, usage counts, hook statistics,
  transcript copies, curated summaries, group subscriptions and project
  aliases replicate (#204, #206, #208–#217).
- **Backup and restore.** `sync backup --out`, `sync restore --from` and
  `sync restore --until <time>` (#219–#221).
- **Packaging.** A Docker image (`ghcr.io/egeapak/engramdb`, amd64 and
  arm64), a systemd unit and reverse-proxy guides (#218, #237, #238).
- **Global settings layer.** Every global key can be set by a flag, an
  `ENGRAMDB_*` variable or the global file, and `doctor` shows where each
  value came from (#201).
- **Dashboard.** `engramdb dashboard` shows every store on the machine, with
  a memory graph, usage metrics and an opt-in review of proposed relations.
  `--public-origin` runs it behind a reverse proxy (#147, #205).
- **Memory relations.** Typed edges between memories (`contradicts`,
  `supports`, `related_to`, `duplicates`, `derived_from`, `supersedes`,
  `continues`, `learned`), automatic proposals from NLI and similarity, and
  `--expand-links` on queries (#147).
- **Per-memory usage metrics.** `stats --memory <id>` and
  `stats --top N --by fetched|injected|returned` (#147).
- **Harvest.** Mine, keep, index and search past Claude Code sessions
  (`engramdb harvest`, `/engram:harvest`) (#95).
- **`engramdb train`.** Local LoRA fine-tuning of the embedding, reranker and
  NLI models with the optional `engram-train` binary. An activated model is
  used at runtime (#191, #236).
- **Plugins for other agents:** Antigravity, Cursor, Codex CLI, Gemini CLI,
  OpenCode, VS Code / GitHub Copilot and Windsurf (#191, #233).
- `projects discover` (#105) and content-addressed index currency checks in
  `doctor`, `stats` and `reindex --dry-run` (#116).
- Hooks run in the shared daemon when one is running, and hook call
  statistics are kept (#141). UserPromptSubmit classifies the prompt with an
  embedding model and also searches the agent's previous message (#136).

### Changed

- The reranker (`jina-turbo-q`, quantized) is on by default at `top_n = 10`
  (#80).
- The daemon unloads models that no session uses, keeps its files in one
  private folder, and starts with a minimal environment (#132, #139, #141, #154).
- Daemon protocol 7. An older daemon is replaced; a newer one is left alone
  (#141, #211).
- Projects on unplugged drives stay registered, and a missing registration
  is restored at session start (#149).
- YAML memory files are read with `serde-saphyr` (#142).
- Faster bulk paths, queries, hooks and all-stores queries (#102, #110,
  #115, #167, #168, #200, #222, #223).
- The release binary leaves out Burn (#246).
- LanceDB 0.42 (Lance 15, Arrow 59), rmcp 3, Rust 1.100.1 pinned in
  `rust-toolchain.toml` (#124, #148, #154, #160, #162, #186, #240).

### Fixed

- `engramdb serve` answers Claude Code's handshake before its slow startup
  work, so a cold start no longer leaves a session without MCP tools (#128).
- An unknown hook name or unknown hook flags exit 0 instead of blocking every
  prompt (#101, #154).
- A stale daemon heals itself, and a failed daemon start is logged (#79,
  #92).
- Two memory-file round-trip bugs found by fuzzing (#82).
- A malformed memory file is reported and never loses its index row or
  vectors (#154).
- Sync never deletes memories after an interrupted apply, from a second
  clone, or after a re-clone or restore onto a fresh checkout (#236, #241).
- A Windows race when two processes rewrite the registry (#238).
- Many fixes from the November and December code reviews (#154, #163–#174,
  #234, #236, #238, #241).

### Security

- Memory text that MCP returns is marked and escaped, so stored text cannot
  pose as harness instructions (#154).
- Model files are checked against SHA-256 digests (#154).
- The HTTP transport refuses browser requests (#124).
- Sync checks every received id before it becomes a file name (#236).
- Per-store data folders and the daemon folder are owner-only (#132, #154).

## Earlier releases

See the GitHub releases:
[0.9.0](https://github.com/egeapak/engramdb/releases/tag/v0.9.0),
[0.8.0](https://github.com/egeapak/engramdb/releases/tag/v0.8.0),
[0.7.0](https://github.com/egeapak/engramdb/releases/tag/v0.7.0), and
[all releases](https://github.com/egeapak/engramdb/releases).

[0.13.0]: https://github.com/egeapak/engramdb/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/egeapak/engramdb/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/egeapak/engramdb/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/egeapak/engramdb/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/egeapak/engramdb/compare/v0.9.0...v0.10.0
