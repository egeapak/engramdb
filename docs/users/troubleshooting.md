# Troubleshooting

When something's off, start with:

```bash
engramdb doctor
```

It runs a full environment check: platform paths, embedding backend, model files, daemon reachability, and store consistency. Most problems below are diagnosed by `doctor` already; this page is the index from symptom to fix.

## Build / install

**`cargo install` of 0.11 or older fails with `protoc not found`.**
0.11 and older compile LanceDB, which needs the Protocol Buffers compiler. macOS: `brew install protobuf`. Debian/Ubuntu: `sudo apt-get install -y protobuf-compiler`. 0.12 and later need no `protoc`.

**Embeddings stopped working after the upgrade to 0.10.**
0.10 runs every model on EngramDB's own engine and removed the embedding providers that engine does not run: `all-minilm-l12-int8`, `all-minilm-l6-int8`, `all-minilm-l12-fp32`, `mxbai-embed-large-q`, `bge-large-en-q` and `gte-large-en-q`. A config that names one of them now disables embeddings, and `engramdb doctor` reports the unknown provider. Set `[embeddings].provider` to `all-minilm` (the default) or `all-minilm-l6`, or to an Ollama provider, then run `engramdb reindex --embeddings-only`. ONNX Runtime is no longer used; you can uninstall it if nothing else needs it.

**Long compile times on first build.**
The first build compiles every dependency, with link-time optimization in the release profile. Subsequent builds are cached. Use `cargo build --release` for the production binary; debug builds are slower at runtime but compile faster.

## CLI

**"No EngramDB store found."**
You haven't run `engramdb init` in this directory (or any ancestor). Either init, or pass `--dir` to point at a project that exists, or use `--global` for cross-project memories.

**"Ambiguous ID prefix"** when running `get`/`update`/`delete`/`challenge`.
Add more characters to disambiguate, or use `engramdb list` to find the full ID.

**`add` succeeded but `query` doesn't find the memory.**
Three common causes:

1. The query filters drop it (wrong `--type`, `--min-criticality` too high, etc.).
2. Embeddings aren't enabled, so semantic search is degraded — try `--mode filter --query "<keyword>"` instead.
3. You're in a different project than you think (worktree routing, wrong CWD). Run `engramdb projects info` to see which project ID is in scope.

**Search results look stale or wrong.**
Run `engramdb reindex`. Then run `engramdb doctor` to see if there's a stored embedding fingerprint mismatch.

**A memory disappeared from `list` / `query` but the file is still on disk.**
It was probably invalidated — its validity window was closed by a superseding memory, an explicit invalidation (`engramdb update <id> --invalidate`, the "Invalidate" choice in `engramdb review`, or the MCP `resolve` tool), or compression (which invalidates its sources instead of deleting them). Invalidated memories are excluded by default; confirm with `engramdb list --include-invalidated` (also available on `query`). If it was closed by mistake, reopen it with `engramdb update <id> --clear-invalidated`. GC purges invalidated memories only after `[epistemic].invalidated_retention_days` (default 180; `0` = keep forever).

## Embeddings

**"Embedding model unavailable" on every command.**
First-run model download is failing. Check:
- Network connectivity to `huggingface.co`.
- That `~/.cache/engramdb/models/` is writable.
- Delete the cache dir and retry: `rm -rf ~/.cache/engramdb/models && engramdb add ...`.
- In a sandboxed environment, pre-stage models manually (see [embeddings.md](./embeddings.md) and the CLAUDE.md web-sandbox section).

**"embedding model changed" warning.**
The store's recorded fingerprint doesn't match the live provider. Run the exact command in the warning (typically `engramdb reindex --embeddings-only`). This is harmless to ignore short-term but means semantic search quality is degraded until you reindex.

**Want to disable embeddings entirely.**
Pass `--no-embeddings` at init, or set `[embeddings].provider = "none"` in `config.toml` (any other unrecognized name has the same effect, but the loader and `doctor` warn about it as a likely typo). Queries fall back to keyword and relevance scoring.

## Daemon

**`daemon status` says "not running" but I see a process.**
The visible process is bound to a different socket. Use `--socket` or set `ENGRAMDB_DAEMON_SOCKET`. The socket-resolution order is `--socket` > env > the global `[daemon].socket_path` > default.

**Daemon won't start; `sun_path too long`.**
Your default socket path exceeds the OS limit (~104 bytes). Put the socket in a short private folder: `mkdir -m 700 /tmp/engramdb-$USER`, then set `ENGRAMDB_DAEMON_SOCKET=/tmp/engramdb-$USER/daemon.sock`, or put `socket_path = "/tmp/engramdb-<you>/daemon.sock"` under `[daemon]` in the **global** config file. A socket placed directly in `/tmp` is refused.

**Daemon won't start; "daemon folder … must be private" or "is owned by uid …".**
The folder that holds the socket also holds the daemon's lock and log, so the daemon requires it to be yours with mode `0700`. It never changes the mode of a folder that already exists. Run `chmod 700 <folder>` for a folder you own, or point the socket into a folder you own. Until then, models load in-process. `engramdb doctor` reports this as a failure on the "Embedding daemon" check and names the folder.

**Warning: "… sets daemon.… which is ignored".**
A project's `.engramdb/config.toml` still has a `[daemon]` section. Daemon settings now come only from the global config file (`~/.config/engramdb/config.toml` on Linux, `~/Library/Application Support/engramdb/config.toml` on macOS). Move the keys there and delete the section from the project config. `engramdb doctor` lists the keys.

**Daemon keeps using the old embedding model after a config change.**
It should not: a changed model setting is a different model for the daemon, and it loads on the next request. The old model is unloaded after it has been unused for the idle timeout. If results still look wrong, run `engramdb doctor`; a fingerprint mismatch means the store needs `engramdb reindex --embeddings-only`. `engramdb daemon restart` is safe but rarely needed.

**Auto-spawn races.** Two MCP processes spawn the daemon at the same time and one fails.
This is expected and self-recovering — only one process binds the socket. The other(s) get a `connection refused`, retry with backoff, and connect to the winner. If you see persistent errors, run `engramdb daemon status` to confirm a daemon is up.

**A CLI command is slow / doesn't seem to use the daemon.**
Model-needing CLI commands use a daemon only if one is *already running* (connect-only); they don't spawn one. Start one with `engramdb --spawn-daemon <command> …`, or just let your MCP session's daemon stay up. To force local loading instead, use `--in-process` (or `ENGRAMDB_IN_PROCESS=1`, or `use_for_cli = false` under `[daemon]` in the global config file).

**The daemon stays running longer than `idle_timeout_secs`.**
That's intended. Each MCP `serve` session sends a heartbeat that keeps the daemon resident while the session is connected; it reaps `idle_timeout_secs` after the **last** session disconnects, not after the last inference. `engramdb daemon status` shows a `pings: N (last Xs ago)` line so you can see the heartbeat. If the daemon dies mid-session it is re-spawned automatically on the next request.

## Claude Code

**MCP tools not appearing.**
- Run `engramdb serve --dir <project>` manually — if it errors, that's your problem.
- Restart the Claude Code session after install/setup.
- Confirm `engramdb` is on Claude Code's `PATH` (`which engramdb`; `engramdb --version`).

**Tools prompt for approval every time.**
Run `engramdb setup --global` to write `mcp__*` permissions to `~/.claude/settings.json`.

**Duplicate hook output.**
The plugin and `engramdb setup` both wrote hooks. Remove the manual hook entries from `~/.claude/settings.json` and the `engramdb` entry from `~/.claude.json` (project scope: `<project>/.claude/settings.json` and `<project>/.mcp.json`). The plugin manages both.

**Hooks fire but produce no output.**
- Check that the project has memories: `engramdb list`.
- Check working directory: hooks pass `--dir .`, so Claude Code's CWD matters.
- For `pre-tool-use`, only `Read`/`Write`/`Edit` events fire, and only when `tool_input.file_path` is present.
- For `session-start`, only memories with `criticality >= 0.6` (default) appear. Lower the threshold with `--min-criticality`.
- Task-scoped memories (`--generality task`) are hidden from hook injection until the session declares the matching task (`engramdb task current <NAME>` or the MCP `task_current` tool).

**Hooks keep warning "this edit may invalidate memory ...".**
The edited file matches a memory's watch paths (`--invalidated-by`). Act on it once: `engramdb verify <id>` if the memory still holds, `engramdb update <id>` if it needs amending, or `engramdb update <id> --invalidate` if it no longer applies — an invalidated memory stops warning.

## Projects and worktrees

**Memory written in one worktree doesn't show up in another.**
It should. Worktrees auto-route to the main project. If they're not, run:
- `engramdb projects info` in both — they should report the same project ID,
- `engramdb projects list` — confirm both worktrees are registered (one root + one or more linked sub-projects).

If a worktree was init'd before this routing was added, you may have a stray `.engramdb/` in the worktree. EngramDB will auto-consolidate it on the next memory op; otherwise run any memory command in the worktree to trigger consolidation.

**`projects prune` lists projects I want to keep.**
Those projects' on-disk paths no longer exist. Either restore the path, or accept the prune. Memories aren't lost: prune keeps any data directory still holding personal memories, transcript copies or conversation summaries, whole — those it lists as `retained_irreplaceable` — and reclaims only the ones that hold nothing but rebuildable data. Shared memories live in the project tree and are never touched.

Automatic maintenance removes less than `projects prune`: it also keeps a data directory that records no project folder (engramdb 0.11 and older recorded none), and one that was used in the last 30 days. `projects prune` removes both kinds, and says how many record no folder. To keep the index of a project you still use, run any command in that project first. `doctor` counts only directories whose recorded folders are all gone.

If `doctor` keeps reporting the same reclaimable orphan after a prune, check
prune's `failed_to_reclaim` — a directory it could not unlink (owned by another
user after a `sudo` run, a busy or read-only mount, an immutable file) stays on
disk and stays counted. The listed error is the thing to fix; prune exits 0
either way, since the rest of the sweep succeeded.

**All my memories vanished after I added a git remote.**
The project's ID is derived from the git remote when it has one, so adding a
remote after `engramdb init` re-keys the project: the registry still points at
the old ID, and the new one's index is empty. Nothing is lost — the `.md` files
are untouched. Run `engramdb projects repair` (not `engramdb init`, which adds
a second registry entry for the same path). `engramdb doctor` flags the same
condition as a `Project identity` warning. See
[projects-and-worktrees.md](./projects-and-worktrees.md#project-identity-drift).

**`projects list` is missing a project I know has memories.**
The registry is machine-local: it only records projects `init`'d or opened on
this machine. A repo cloned with its `.engramdb/memories/` already committed, a
restored backup, or a lost `registry.json` leaves the project on disk but
unregistered. Run `engramdb projects discover <dir> --dry-run` to find them, then
without `--dry-run` to register and reindex the ones you want.

**Want this worktree to be its own project, not a sub-project of main.**
After init: `engramdb projects unlink <worktree_id>`. It becomes a root project.

## Performance

**Queries are slow.**
- First call in a process is ~240 ms (cold model load). Subsequent calls should be <20 ms. If they're not, run `engramdb stats --daemon` to see latencies and figure out which stage is slow.
- For very large stores (>10k memories): the reranker is on by default with `top_n = 10`. If queries are slow, `engramdb stats --daemon` shows which stage costs the time. Setting `[rerank].enabled = false` removes the reranker's cost (about 150 ms per query) and lowers ranking quality.

**Reindex is slow.**
O(N × embedding-cost) where N = memory count. Expect minutes for thousands of memories. Run with the daemon up — batches share an open model session.

**MCP server uses a lot of RAM.**
Per-process model load. Use the daemon (the global `[daemon].enabled = true`, the default) to share one copy across all sessions.

## Data and migrations

**Migrating from a previous EngramDB version.**
`engramdb migrate --dry-run` first to see what would change. Then `engramdb migrate`. To revert, `engramdb rollback --target-version <N> --dry-run` then `engramdb rollback --target-version <N>` (it asks first; `--yes` skips the question).

**Lost / corrupted manifest.**
`.engramdb/manifest.toml` holds only the project's name, description, creation time and parent link (a merge conflict in it is safe to resolve by hand). Or delete it and re-init. Memory files themselves are the source of truth.

**Lost / corrupted index state.**
`index_state.toml`, beside the store's index in the data directory, records this machine's index: schema version, embedding fingerprint, counts. If it is deleted or unreadable, the next command rebuilds the index from the memory files (seconds, no re-embed) and writes it again; `doctor` may then report the embedding model as untracked until you run `engramdb reindex --embeddings-only`.

**"No recorded embedding model" after upgrading to 0.10.**
0.10 keeps the embedding fingerprint on each machine instead of in the committed `manifest.toml`, and copies it from the manifest the first time it opens a store. If a teammate on 0.10 committed the new manifest before you upgraded (you pulled it while still on 0.9), there is nothing left to copy: the store holds vectors, but nothing records which model made them. EngramDB does not guess. The store stays untracked (a new memory's embed does not stamp it), and the open warning and `doctor` ask you to run `engramdb reindex --embeddings-only`, which embeds every memory with the current model and records it. Until then search works, but older vectors may come from another model.

**"data.mdb is damaged".**
A disk error or a partial copy broke an index file. The error names the file.
- `db/index/data.mdb` holds only what the memory files and the model can give back. `engramdb reindex` (or `engramdb doctor --fix`) moves it to `data.mdb.damaged` (then `-2`, `-3`, … while an earlier one is there) beside it, builds a new index and embeds every memory again. If it says that another process still has the file open, run `engramdb daemon stop`, close the agent sessions, the dashboard and the server, then run it again. Delete `data.mdb.damaged` when you like. In a repository with several clones on this machine, run any command in each of the others once afterwards, so that their own memories are indexed again.
- If every command, `reindex` too, ends with `Bus error`, `Aborted` or `Segmentation fault` (exit code 134, 135 or 139), then the damage ends the process before EngramDB can name it. Run `engramdb reindex --discard-index` (with `--global` for the global store). It moves the file aside without reading it and does the same rebuild.
- `db/conversations/data.mdb` and `db/telemetry/data.mdb` hold curated summaries and usage counts that are stored nowhere else. No command moves or rebuilds them: restore the file from a backup, or move it away by hand to start an empty one.

**Lost / corrupted index.**
Run `engramdb reindex`. It rebuilds the index rows from the memory files and embeds every memory again, because the vectors were stored in the same place. `--index-only` rebuilds the rows without embedding: use it only when the vectors are intact. Since 0.11 the index is the `db/` folder in the store's data directory. 0.12 never reads a `lancedb/` folder an older version left, so a deleted `db/` is rebuilt from the memory files only: run `engramdb reindex --embeddings-only` afterwards. `db/` also held the record that 0.11 copied `lancedb/`: after it is deleted, `doctor` reports that folder as not copied (Warn) and never offers to delete it.

**"Old LanceDB data" in `doctor` after the upgrade to 0.12.**
0.12 no longer reads LanceDB. 0.11 copied each store's `lancedb/` folder into the LMDB index the first time a command opened it for writing.
- An **Info** line means the folder lost nothing: 0.11 copied what it holds, or it holds nothing the index needs. `engramdb doctor --fix`, run in a terminal, offers to delete it (the default answer is no). `--fix --yes` never deletes it. Keep it while you may go back to 0.10.
- A **Warn** line means the store skipped 0.11, or something changed after its copy (an older engramdb kept writing). The memories were rebuilt from their files, and the message names what was lost: the memory vectors (an MCP session embeds them again in the background when it starts, for its project, the global store and its subscribed groups; to do it now, run `engramdb reindex --embeddings-only`, or `engramdb reindex --global --embeddings-only` for the global store), the conversation index and its curated summaries (`engramdb reindex --archive-only` indexes the conversations again, without the summaries), and usage counts and hook and tool statistics. To keep all of it, install 0.11, run any command in that store once, then upgrade again. `doctor --fix` never deletes a folder that holds data 0.11 did not copy. Once you accept the loss, delete it by hand, and the warning stops. A folder named `lancedb.deleting-<number>` is what an interrupted `doctor --fix` left: if `lancedb/` is gone and 0.11 should still copy it, rename it back to `lancedb`; otherwise delete it.

**"Storage migration" in `doctor` after the upgrade to 0.11** (0.11 only; 0.12 reports "Old LanceDB data" instead, above).
0.11 keeps the index in LMDB (`db/`) and copies what 0.10 kept in LanceDB (`lancedb/`) the first time a command opens the store for writing. `Not migrated` means no command has done that yet: run any command, for example `engramdb reindex`. A table that `could not be read` is read again when it changes; without it the store still works (`engramdb reindex --embeddings-only` embeds memories that have no vectors). `changed or are new since the copy` means an older engramdb is still writing to `lancedb/`: stop it (restart the Claude Code sessions opened before the upgrade, `engramdb daemon stop`). Keep `lancedb/` while you may go back to 0.10.

**"is on a network file system" after the upgrade to 0.11.**
The index maps its file into memory and its locks do not work across machines, so 0.11 does not open a store whose data directory is on NFS, SMB, CIFS, 9P, Ceph, AFS, Lustre, GPFS or any FUSE file system (Linux and macOS). FUSE includes local ones such as sshfs, rclone and gocryptfs, and Docker Desktop's file sharing. 9P includes a Windows drive seen from WSL2 (`/mnt/c`). Move the data directory to a local disk, or set `ENGRAMDB_DATA_DIR` to one (in WSL2, a folder in the Linux file system).

## Getting help

When asking for help, include:

```bash
engramdb --version
engramdb doctor
```

and (if relevant) `engramdb stats` and the output of the failing command with `-v` / `--verbose`. Set `RUST_LOG=engramdb=debug` to capture detailed logs from CLI / MCP / daemon.
