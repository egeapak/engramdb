# Release notes — 0.10.0

Changes since 0.9.0. EngramDB no longer uses ONNX Runtime: there is nothing
to install besides the `engramdb` binary.

Two pages give the full detail of the November 2026 code-review fixes, which
are part of this release:

- [release-notes-review-fixes.md](./release-notes-review-fixes.md): every
  change that a user, an agent or a contributor can notice.
- [release-notes-security.md](./release-notes-security.md): the security
  settings and hardening.

This page gives the upgrade steps, the breaking changes and the highlights.

## Upgrade checklist

1. **Move `[daemon]` and `[security]` to the global config file.** A
   `[daemon]` or `[security]` section in a project's `.engramdb/config.toml`
   is now ignored, with a warning. See [Breaking](#breaking) for the path of
   the global file.
2. **If an MCP agent writes to other projects, allow it in the global file.**
   `allow_cross_project_writes` now defaults to `false`. See
   [release-notes-security.md](./release-notes-security.md).
3. **Manual `engramdb setup` users: run `engramdb setup` again.** It adds the
   new `PostToolUseFailure` and `Stop` hooks, the `Bash` matcher on
   `PostToolUse`, and the handoff tool names on the `PreToolUse` and
   `PostToolUse` matchers, and it removes the automatic approval of
   `projects_link` / `projects_unlink`. Plugin users get the hooks
   automatically.
4. **Expect one question at the end of long sessions.** The new `Stop` hook
   asks the agent once per session to save a handoff (see
   [Handoffs](#handoffs)). To turn it off, set `nudge = false` under
   `[handoff]` in the project's `.engramdb/config.toml`.
5. **You can uninstall ONNX Runtime.** If you installed it only for EngramDB
   (`brew install onnxruntime`, `scoop install onnxruntime`, a
   `libonnxruntime` package), remove it. `ORT_DYLIB_PATH` is no longer read.
   Package maintainers: drop the `onnxruntime` dependency.
6. **Check your embedding provider** if `[embeddings].provider` names one of
   the [removed models](#removed-model-options). Such a config now turns
   embeddings off, and `engramdb doctor` reports it. With the default model
   nothing changes: a store keeps its vectors.
7. **Offline machines with a hand-staged model cache:** the NLI and T5
   models now also need the repository's `config.json`. Under
   `ENGRAMDB_OFFLINE` a missing file is reported by name.
8. **Nothing else is manual.**
   - Each store migrates its schema (0.5.0 → 0.9.0) on first open. This
     rebuilds the index from the memory files in seconds and keeps vectors.
   - **`manifest.toml` no longer records this machine's index.** The schema
     stamp, the embedding fingerprint and the memory count (which included
     personal memories) move to `index_state.toml` beside the store's
     `lancedb/` in the data directory, which is not committed. The first open
     moves them (no reindex) and removes them from `.engramdb/manifest.toml`:
     commit that one-time change. A pulled manifest can no longer skip this
     machine's schema migration, teammates on different embedding backends no
     longer see "model changed, reindex" after every pull, and personal writes
     no longer change a committed file. An older EngramDB still reads the new
     manifest; it rebuilds its index once (seconds) and writes its fields back,
     which 0.10 ignores.
     **Restart your Claude Code sessions after upgrading.** A 0.9 MCP
     server that is still running (one per open session) writes `schema_version =
     "0.1.0"` and its counts back into `manifest.toml` on every memory write
     until it exits, and the next 0.9 command that opens the store rebuilds
     its index once more. 0.10 ignores those fields and does not remove them
     again, so after the restart discard that change
     (`git checkout .engramdb/manifest.toml`) rather than committing it.
     If the store has no recorded embedding model after the upgrade (a
     teammate committed the new manifest before you upgraded), run
     `engramdb reindex --embeddings-only` once; see the troubleshooting
     guide.
   - A running 0.9.0 daemon is asked to shut down and is replaced.
   - The first query downloads the reranker model (see below).

## Breaking

| Change | What to do |
|--------|------------|
| ONNX Runtime is no longer used; only the models the new engine runs are offered. | See [Removed model options](#removed-model-options). |
| `[daemon]` is read only from the global config file. | Move the section. Use `--in-process` or `ENGRAMDB_IN_PROCESS=1` to skip the daemon for one command or session. |
| `[security]` is read only from the global config file. | Move the section. A project file can no longer grant itself access. |
| `[server]`, `[remote]`, `[sync]` and `[dashboard]` (new) are read only from the global config file too. | A copy in a project config is ignored, with a warning. |
| `allow_cross_project_writes` defaults to `false`. | Set it to `true` in the global file if an MCP agent must write to another registered project. The CLI is not affected. |
| MCP `projects_link` / `projects_unlink` outside the session's own project hierarchy need the cross-project gates. | Set the gates in the global file, or use the CLI. |
| `[nli].model` must be a built-in model. | Set `[security] allow_custom_model_repos = true` in the global file, then run `engramdb daemon restart`. |
| A `supersedes` id must name exactly one existing memory. | Use a full id or a unique prefix. An unknown or ambiguous entry now fails `create` / `update` before anything is written. |
| A `decay_ttl` or `decay_half_life` above 1,000 years is refused. | Use a smaller value. |
| The dashboard returns 400 for `layout_width` below 40. | Only scripts that call the dashboard API are affected. |
| Upgrade every copy of EngramDB before the first handoff is saved. A session that ends with file edits and no handoff gets an **automatic draft**, which is a handoff too: set `[handoff] auto_draft = false` in each project until every copy is upgraded. | Sync: upgrade the server and every device first; a device and a server on different sides of this release refuse to sync (`409 upgrade_required`) instead of losing data. Restart open sessions: an `engramdb serve` started before the upgrade runs the old code, which fails every `query` and `list` on a store that holds a handoff. |
| No downgrade once a store holds a handoff. | An older EngramDB cannot read such a store. Delete the handoffs first if you must go back. |

The global config file:

| Platform | Global config file |
|----------|--------------------|
| Linux | `~/.config/engramdb/config.toml` (or `$XDG_CONFIG_HOME/engramdb/config.toml`) |
| macOS | `~/Library/Application Support/engramdb/config.toml` |
| Any | `$ENGRAMDB_CONFIG_DIR/config.toml` when `ENGRAMDB_CONFIG_DIR` is set |

A missing file means the defaults. Model settings (`[embeddings]`, `[nli]`,
`[rerank]`, `[title]`) and `[handoff]` stay in each project's config.

Why `[daemon]` moved: the daemon is one process shared by every project and
session of a user. When `[daemon]` was per project, the first project to
spawn the daemon decided the idle timeout for everyone, and two `socket_path`
values meant two daemons, each loading every model. Why `[security]` moved: a
project config is committed with its repository, so a cloned repository could
grant its own agent access to other projects.

## Highlights

### No more ONNX Runtime: EngramDB's own inference engine

Every local model now runs on EngramDB's own engine (`crates/engram-burn`):
the embedding model, the NLI model for contradiction detection, the reranker
and the T5 title model. ONNX Runtime, `ort` and `fastembed` are no longer part
of the build, and nothing is linked or loaded at run time, on any platform.

- **No reindex for the default models.** The engine reads the same model
  files from the same cache and records the same model ids
  (`onnx/all-MiniLM-L12-v2-u8`), so a store embedded with the default model
  keeps its vectors. The vectors agree with ONNX Runtime's up to quantization
  rounding. To make every vector come from the new engine anyway, run
  `engramdb reindex --embeddings-only --force`.
- **Faster, on every CPU measured.** On Intel (AMX, AVX-512), AMD (Zen 3,
  Zen 4, Zen 5) and ARM (Neoverse-N2) servers at 4 threads, against ONNX
  Runtime 1.24.2 on the same host: a query embeds 1.1–2× faster, a document
  as fast or up to 1.3× faster, a batch of 16 1.4–2.4× faster; the reranker
  scores its candidates 2.3–3.5× faster, NLI is up to 1.6× faster (equal on
  Zen 3), and a T5 title takes a third to an eighth of the time. Int8 kernels
  for AVX2, AVX-VNNI and ARM (`udot`, `ummla`) make the AVX2 and ARM machines
  as fast as the AVX-512 ones relative to ONNX Runtime. Memory after load is
  lower too. Numbers: `docs/contributors/burn-inference.md`.
- The engine picks the fastest kernels the CPU supports. The choice changes
  speed, never results. `ENGRAMDB_BURN_THREADS` sets the thread count of a
  model that runs alone; `ENGRAMDB_BURN_ISA` forces a lower kernel family.

#### Removed model options

The engine runs only the default model family, so these options are gone:

| Setting | Removed values | What happens now |
|---|---|---|
| `[embeddings].provider` | `all-minilm-l12-int8`, `all-minilm-l6-int8`, `all-minilm-l12-fp32`, `mxbai-embed-large-q`, `bge-large-en-q`, `gte-large-en-q` | Unknown provider: embeddings are disabled and `doctor` reports it. Pick `all-minilm` (default) or `all-minilm-l6`, or an Ollama provider, then run `engramdb reindex --embeddings-only`. |
| `[embeddings].provider` | `nomic-embed-text`, `mxbai-embed-large` on the local backend | These now run on Ollama only. Under `backend = "auto"` a store embedded locally by 0.9 (fingerprint `onnx/<model>`) reports a model change: start Ollama and run `engramdb reindex --embeddings-only`. Without a running Ollama, embeddings are unavailable. Under `backend = "burn"` (or `"onnx"`) they are disabled. |
| `[nli].model` | `cross-encoder/nli-deberta-v3-xsmall` (fp32) | Use the default `Xenova/nli-deberta-v3-xsmall`. A custom repository (with `allow_custom_model_repos`) must ship `onnx/model_quantized.onnx` in the same architecture. |
| `[rerank].model` | every name except `jina-turbo-q` | Falls back to `jina-turbo-q` with a warning. |
| `[embeddings].backend` | `onnx` | Still accepted, as an alias of the new `burn` backend. |
| Environment | `ORT_DYLIB_PATH`, `ENGRAMDB_ONNX_INTRA_THREADS` | Ignored. `ENGRAMDB_BURN_THREADS` sets the thread count of a model that runs alone. |
| Cargo features | `onnxruntime`, `load-dynamic`, `bundled-onnxruntime`, `coreml`, `xnnpack` | Removed. `burn` (default) is the local-model feature. |

`engramdb doctor` no longer has an "ONNX Runtime" check.

### Handoffs

A handoff is a note one session leaves for the next: what was worked on,
what is next, what was decided and learned, and what is still open. It is a
new memory type, `handoff`, personal by default (`[handoff] visibility`), and
left out of `query` unless `types` names it.

- **Slash commands** (Claude Code plugin): `/engram:handoff` reflects on the
  session and saves a handoff; `/engram:resume` loads the open handoff of
  the current branch and shows what changed since.
- **CLI:** `engramdb handoff save | load | list | tidy | import | close |
  reopen`. Handoffs form chains: a new one continues the ones the session
  loaded, and a handoff is open until another continues it or it is closed.
  `handoff tidy` lists open handoffs that look done; `handoff list
  --all-projects` shows every project's. `handoff import` brings in the files
  of the separate handoff plugin (`/handoff:save`) once.
- **MCP:** new tools `handoff_save`, `handoff_load`, `handoff_list` and
  `handoff_close`, the `memory://handoff` resource and the `handoff` prompt.
- **Hooks:**
  - SessionStart shows a short digest of the branch's open handoffs.
  - A prompt such as "wrap up" or "where were we" (`[handoff] save_phrases`
    / `load_phrases`) gets a reminder.
  - PreToolUse and PostToolUse now also match the handoff tools: they pass
    the session id to a save or load and count the session's file edits.
  - The new **`Stop`** hook asks the agent once per session to save a
    handoff, when the session saved none and made at least 5 file edits or
    is at least 30 minutes old (`nudge_min_edits`, `nudge_min_minutes`). This
    makes Claude Code take one extra turn, also in headless runs
    (`claude -p`, the Agent SDK). **Turn it off with `[handoff] nudge = false`.**
  - PreCompact asks the compaction summary to keep what was done, what is
    next and the handoffs in play.
  - A session that really ended with file edits and no handoff gets an
    **automatic draft** (personal, labelled as not reviewed), built later
    from its transcript copy. `[handoff] auto_draft = false` turns it off.
  A load without a name leaves out drafts nobody loaded within
  `[handoff] max_age_days` (30), and `gc` deletes a draft that is still
  open and was never loaded after `keep_closed_days`.
- **Relations:** two new directed kinds, `continues` (the handoff chain) and
  `learned` (a handoff to a memory its session learned).
- **gc** deletes a continued or closed handoff after `[handoff]
  keep_closed_days` (90), never one whose successor is still open.
- With sync on, `handoff save` pushes the store at once and `handoff load`
  pulls first (2 s and 1 s at most; `--no-pull` skips the pull).

New config section: `[handoff]`. See [claude-code.md](./users/claude-code.md)
and [cli-reference.md](./users/cli-reference.md).

### A self-hosted server, and sync between your machines

- **`engramdb serve --listen <addr>`** runs one MCP server for every store
  on the machine, over streamable HTTP. See
  [The network server](#the-network-server) below and
  [server.md](./users/server.md) (systemd, Docker, Tailscale and Cloudflare
  examples).
- **Device sync.** `engramdb remote attach <url>` replicates this machine's
  memories with such a server; the shared daemon then syncs in the
  background. `engramdb sync` (`status`, `verify`, `attach-project`) and
  `engramdb remote detach` complete the set. See
  [Sync](#sync-with-a-server).
- **Backup and restore.** `engramdb sync backup --out <dir>` copies every
  store on the machine (memories, op logs, harvest ledgers, transcript
  copies, usage tables, the registry, the global config and each checkout's
  `.engramdb/`), each store under its write lock, so a running server can be
  backed up. `engramdb sync restore --from <dir>` restores it onto an empty
  machine and rebuilds the indexes. Devices then push back what the restored
  server lacks. `--until <RFC 3339 time>` rewinds every store's memories to
  that time. See [server.md](./users/server.md#back-up).
- **Docker image** `ghcr.io/egeapak/engramdb` (amd64 and arm64) and a
  systemd unit, under `packaging/`.

### Global settings: one layer, flags and `ENGRAMDB_*` variables

`[daemon]`, `[security]`, `[server]`, `[remote]`, `[sync]` and `[dashboard]`
are global-only sections. Every key in them can now also be set with an
environment variable, `ENGRAMDB_<SECTION>_<KEY>` (for example
`ENGRAMDB_DAEMON_IDLE_TIMEOUT_SECS`), and most with a flag of the command
that uses it. Precedence: flag > variable > global config file > default.
A variable that does not parse is ignored with a warning; `doctor` reports
it as a failure, and `serve --listen` and `dashboard` refuse to start.
`doctor` has a new "Global settings" check that prints each `[security]`
switch and where its value came from. The `ENGRAMDB_SECURITY_*` variables and
the `serve --allow-*` flags apply only to `serve --listen`. Every key, its
variable and its flag: the [Global settings
reference](./users/configuration.md#global-settings-reference).

### `engramdb dashboard`

A local web page that shows every store on this machine: memories, a graph
of their relations, a Relations tab that works as a review queue, usage, and
store health. It is read-only. With `--allow-writes`, it can confirm or
reject proposed relations. With `--public-origin <url>` it runs behind a
reverse proxy under its own host name (`[dashboard] public_origin`). See
[dashboard.md](./users/dashboard.md).

### `engramdb train`: fine-tune the local models on your memories

`engramdb train` fine-tunes the local embedding, reranker and NLI models on
your own memories with LoRA, offline, on the CPU. It runs the separate
`engram-train` binary, shipped as the optional `engram-train-*` release
archives, so `engramdb` itself stays small. `train prepare` builds
leakage-free training and validation sets from your stores; `train embed`,
`train rerank` and `train nli` train an adapter and, with `--val`, check it
against the base model before activating it; `train status`, `activate` and
`rollback` manage the versions. An activated model is used at once by
every front end (no daemon restart), machine-wide: every project whose
model runs on the local engine, and the global and group stores, use it.
Activating or rolling back an embedding model changes each store's
fingerprint, so run `engramdb reindex --embeddings-only` in every project
(and `engramdb reindex --embeddings-only --global` for the global store)
when `doctor` asks. Group stores keep their old vectors until reindexed;
`doctor` reports the drift. A build without the new default `custom-models` feature ignores
activated models. Plugins get the `/engram:train` command. See
[cli-reference.md](./users/cli-reference.md#train--fine-tune-local-engw-models-with-lora).

### Memory relations

Memories can now be linked with typed relations: `contradicts`,
`related_to`, `duplicates`, `supports`, `derived_from` and `supersedes`. New
commands `link`, `unlink` and `links` (CLI and MCP). A relation is stored in
the memory file, so it travels with the repository. EngramDB proposes
relations on its own: NLI contradictions as `contradicts`, close neighbours as
`related_to` or `duplicates`. A proposed relation changes no score until
someone confirms it. See [links.md](./users/links.md).

### More

- **Per-memory usage.** EngramDB counts how often each memory is returned by a
  query, injected by a hook, and fetched by `get`. These are three separate
  counts, never added together. New: `stats --memory <id>` and
  `stats --top N --by fetched|injected|returned` (CLI and MCP `stats`).
  Promotion reads these counts.
- **Opt-in ranking from relations and usage.** New settings, all off by
  default: `contradicts_penalty`, `supports_boost`, `usage_weight` and
  `expand_links`. With every setting off, ranking is unchanged to the bit.
- **Session harvest.** The `SessionEnd` hook keeps a zstd copy of each Claude
  Code transcript, outside the repository. `/engram:harvest` (or
  `engramdb harvest`) reviews past sessions and saves what they settled as
  memories. `harvest search` finds past conversations by meaning. New MCP
  tools: `harvest_list`, `harvest_show`, `harvest_mark`, `harvest_search`,
  `harvest_ledger`. A memory records the sessions it came from, and that link
  keeps the transcript copy from being pruned. New config sections:
  `[harvest]`, plus `[security] allow_all_projects_harvest` (default `false`).
- **Reranking is on by default.** A quantized cross-encoder
  (`jina-turbo-q`) re-scores the top 10 results. To turn it off, set
  `[rerank] enabled = false`.
- **Faster text queries.** A text query is 3.4 to 3.9 times faster (p50:
  1,000 memories 26.9 → 8.1 ms; 10,000 memories 233 → 60 ms), with the same
  results.
- **Hooks run in the daemon when one is running.** `user-prompt-submit` drops
  from about 340 ms to about 80 ms; the other hooks gain 4–10 ms. A hook never
  starts a daemon. `engramdb stats` now shows hook call counts, errors and
  p50/p95/p99 times.
- **Better prompt context.** `UserPromptSubmit` infers the situation
  (debugging, design choice) with an embedding classifier, and also searches
  the end of the agent's previous message, so a short reply such as "yes"
  surfaces the right memories. New `[hooks]` keys: `situation_classifier`,
  `previous_message_chars`.
- **Agents use memory better** (measured by a new eval, `evals/memory-tool-use/`).
  Hooks inject each memory once per session, in full
  (`[hooks].preview_chars` 160 → 1000, `prompt_context_budget` 1500 → 3000).
  Core tools are always loaded instead of deferred behind ToolSearch
  (`[mcp].always_load`). The file hook picks memories by nearest enclosing
  scope.
- **Bash retry prompt.** When a Bash command fails and a later run of the same
  command succeeds, the hook asks once to save the cause.
- **Index currency.** Every index row records a digest of the file it was
  built from, and every memory's vectors record what they were embedded from.
  `reindex` now skips memories whose vectors are current. New:
  `reindex --dry-run`, `reindex --force`, `reindex --incremental`, and
  `[index] staleness_check` (`counts` | `size` | `content`, default `size`).
- **`projects discover`** walks a directory tree for `.engramdb/` stores that
  the registry does not know, and offers to register and index each one.
  This helps after a clone, a restore, or a lost `registry.json`.
- **Projects on removable drives are kept.** While a drive is unplugged,
  maintenance in another project no longer removes the drive's projects from
  the registry. When a store is found without a registry entry, the
  SessionStart hook and the MCP server register it again and tell the agent.
- **Daemon memory is bounded.** Models that no open project uses are unloaded
  after the idle timeout, and freed memory goes back to the OS. Model runs
  are split into batches of at most 2,048 tokens, so one large request no
  longer grows the daemon to several GiB.

## The network server

`engramdb serve --listen <addr>` runs one MCP server for every store on the
machine, over streamable HTTP, on every address you give: an IP with a port
(`127.0.0.1:7443`, `[::]:7443`), an IP alone (port 7443), a network interface
name (`tailscale0`, every address of that interface) or a host name. Names
are resolved once, at start. A bare `--listen` reads the addresses from
`ENGRAMDB_SERVER_LISTEN`, then `[server] listen` in the global config file.
Only the flag turns network mode on, so the stdio sessions that agents start
are never affected. **The server has no authentication of its own**: put an
authenticating proxy in front of it or bind a private address; see
[server.md](./users/server.md).

With `--listen`, the process runs under the server security profile: an unset
`[security] allow_cross_project_writes` or `allow_all_projects_harvest` means
allow, and `allow_custom_model_repos` stays off. Set a switch to `false` to
close it. The global settings load strictly: an invalid `ENGRAMDB_*` variable
or config value stops the server at start instead of falling back to a
default.

At `/mcp`, a write with no `project` goes to the global store, and `query`
or `get` with no `project` reads every store (each result names its
`store`). At `/mcp/p/<project>`, a call with no `project` uses that project.
A project is named by its id, git remote URL or directory name, never by a
path. `GET /healthz` and `GET /readyz` report the process and the opening of
the stores at start. The server loads the models once, embeds at most
`server.max_concurrent_ingests` memories at a time, and runs every store's
housekeeping on a timer.

`serve --transport sse [--port <N>]` still works for this release, as an alias
of `--listen 127.0.0.1:<N>`, and prints a deprecation warning. The alias keeps
its old behaviour: the local security profile, loopback only, and no
network-server flags (giving one is an error).

## Sync with a server

The server also serves the replication routes under `/sync/v1`. A device
pushes the changes it made and pulls everyone else's; the server applies a
push to its own stores (creating a hosted store, under `<data>/hosted/<id>`,
for a project it has no checkout of) and numbers each change once, so a
retried push is safe. Its own writes, and files changed while it was down,
reach devices too. `server.max_sync_body_bytes` caps a push.

`engramdb remote attach <url>` writes `[remote] url` to the global config and
runs the first sync (every memory the device has is pushed, the server's are
pulled). `engramdb sync` runs one push and pull, `engramdb sync status` shows
each store's pending changes and cursor, and `engramdb remote detach` stops
syncing and keeps every memory. A device that was away longer than
`[sync] keep_ops_days` re-bootstraps from the server's snapshot and keeps the
changes it had not sent. Proxy headers go in a 0600 file (`--headers-file`),
never on the command line.

While a server is attached, the shared daemon syncs in the background: a full
sync when it starts and every `[remote] pull_interval_secs`, a pull when a
Claude Code session starts, and a push shortly after any `engramdb` process
writes a memory. When sync is on and no daemon runs, the SessionStart hook
starts one. `engramdb sync attach-project <id>` replicates a project that has
no checkout on this machine (into the data directory's `hosted/<id>`), and
`engramdb sync verify` compares each store with the server's copy. `sync` and
`daemon run` take every `[remote]` and `[sync]` setting as a flag.

What replicates besides memories:

- **Transcript copies.** The verbatim conversation copies the SessionEnd hook
  keeps are uploaded to the server, which keeps every copy, and another
  device downloads one when a harvest command needs it
  (`[sync] transcripts_fetch = "eager"` downloads each one as it is
  announced). A transcript copy holds the whole conversation, including
  anything pasted into it. **To keep copies on the machine, set
  `[sync] transcripts = false` in the global config before
  `remote attach`.**
- **Harvest reviews.** A session marked on one device (decision, memories,
  note) shows the same review on every device. Each device keeps its own
  index state.
- **Usage counts and hook statistics.** `stats` on one device counts the
  reads and hook calls of every device. A device that joins later gets the
  last `[sync] keep_ops_days` (30) days of them.
- **Curated conversation summaries.** A summary written or cleared on one
  device after sync is on reaches every device that has the conversation
  indexed, and a device that indexes the conversation later picks it up then.
  Forgetting a conversation (`harvest ledger rm`) clears its summary
  everywhere. A summary written before sync was on replicates once it is
  written again.
- **Group subscriptions** replicate through the global store: `groups
  subscribe` or `unsubscribe` on one device changes every device that has the
  project. The server also learns each project's directory name, so a client
  can name a project the server hosts without a checkout.

A folder with no git remote gets an id from its path, so the same folder on
two machines is two projects on the server. `engramdb projects alias <from>
<to>` joins them: the server merges what it holds of `<from>` into `<to>`
once, and from then on serves `<from>` from `<to>`. Both machines then share
one memory set, and no local file moves. An alias cannot be removed.

What does not sync, on purpose:

- **Only one clone of a project syncs per machine.** Two clones of one
  repository on the same machine share one project id. Only the clone that
  the registry names for that id syncs; the other one opens with sync off,
  and `engramdb doctor` warns about it under "Checkout identity". A project
  with no registry entry does not sync until `init` or a session start
  registers it. See [server.md](./users/server.md).
- **A project syncs all of its memories or none.** A project store holds its
  shared and personal memories in one log. So a project syncs only when
  `[sync] shared` and `[sync] personal` are both on and its
  `[sync.projects."<id>"] shared` is not `"git-only"`. Otherwise the project
  does not sync at all (warned once). The global store and groups are not
  affected.
- **Only the server applies `auto_promote` and `auto_consolidate`.** With a
  remote attached, a device's maintenance only suggests, so two devices never
  merge the same memories into two facts. The server reads these settings
  from its own copy of the project's config
  (`hosted/<id>/.engramdb/config.toml` in its data directory).

## Other changes you may notice

- **Memory types from a newer version are kept.** A memory whose type this
  version does not know (one a newer EngramDB wrote) is kept as it is: it is
  read, listed and filtered by name, never deleted by `gc`, compressed,
  consolidated, challenged or linked automatically, and never rewritten here
  (`update` and the other write commands refuse it). New memories still need
  a known type.
- **`rank` mode no longer returns an empty result** when nothing clears the
  threshold. It returns the best 3, marked `below_threshold: true`, with a
  hint. Scripts that relied on an empty list: set
  `[retrieval] rank_fallback = 0`.
- **Retired config keys warn.** `[scope_proximity]`, `[logical_bonus]`,
  `[thresholds].needs_review` and `[search].semantic_weight` were never read.
  They still parse, but EngramDB warns once per file and `doctor` reports
  them. `[thresholds].compress` is now read.
- **Per-store data directories are owner-only** (mode `0700`).
- **Model files are checked against SHA-256 digests.**
- **MCP text is marked and escaped.** Memory read tools start with a `trust`
  field, and harness-style tags in stored text come back escaped.
- **A git-tracked `.engramdb/` in a worktree is left alone.** Earlier versions
  could copy its files into the main worktree and delete the directory.
- **Daemon folder.** The socket, the reclaim lock and `daemon.log` now share
  one folder: the socket's folder. The log moved from
  `<data dir>/logs/daemon.log` to `<daemon folder>/daemon.log`.
- **The daemon folder must be private.** On Unix it is created with mode
  `0700`. If it exists with another owner or a looser mode, then the daemon
  refuses to start (models load in-process), and `doctor` reports a failure
  that names the fix. The client also refuses a socket or pipe that another
  user serves.
- **New default folder without `$XDG_RUNTIME_DIR`:**
  `<cache dir>/engramdb/daemon/` (was `<cache dir>/engramdb/`). A daemon that an
  older version started at the old path exits on its own after its idle
  timeout.
- **Daemon protocol 7.** An older daemon (protocol or build) is asked to shut
  down and is replaced. A newer daemon is left alone, and the client loads
  models in-process.
- **A spawned daemon starts with a minimal environment**, not the environment
  of the session that started it. See
  [daemon.md](./users/daemon.md#hooks) for the variables it keeps.
- **MCP tools are available on a cold start.** `engramdb serve` now answers
  Claude Code's handshake before its slow startup work. Before, a cold start
  could leave a session with hooks but no MCP tools.
- **The HTTP transport refuses browser requests.** `serve --transport sse`
  returns 403 for any request with an `Origin`
  header. MCP clients send none.
- **Hooks fail open.** An unknown hook name, or flags this binary does not
  know, exit 0 instead of 2, so a binary older than the plugin's hook wiring
  no longer blocks every prompt. `doctor` reports the mismatch.
- **Binary size.** The release profile moved from `opt-level = "z"` to `3`,
  which makes bulk paths about 11% faster. The LanceDB / DataFusion / Arrow
  crates stay built for size, so the binary grows by about a third, not
  double.
- **JSON keys are no longer sorted alphabetically.** `--format json` output
  and MCP tool results list an object's keys in the order the fields are
  defined (for example `session_id` first in a harvest listing). Key names
  and values are unchanged, so a script that parses the JSON is not affected;
  one that compares the raw text is. This comes from LanceDB 0.41, which
  turns on `serde_json`'s `preserve_order` feature for the whole build.
- **YAML memory files are read with `serde-saphyr`**, a pure-Rust parser that
  does not panic on malformed input. Existing files keep the same bytes.
- **Faster bulk paths.** Batched updates and reads in `task complete`,
  compression, consolidation and `gc`; cross-project `stats` is about 2× faster.

## Dependencies

- ONNX Runtime, `ort` and `fastembed` are gone. The local models run on
  EngramDB's own kernels; `engram-train` (optional, separate binary) uses
  Burn 0.22.
- LanceDB 0.31 → 0.42 (Lance 15, Arrow 59, DataFusion 55).
- rmcp 3.
- Rust toolchain pinned in `rust-toolchain.toml` (1.100.1).

## For contributors

- New crates: `engram-burn` and `engram-kernels` (the inference engine),
  `engram-infer` (the `.engw` weight format), `engram-dashboard` and
  `engram-server` (front ends like `engram-mcp`), and the optional
  `tools/engram-train`.
- CI builds the test binaries once and runs them in shards; caches are saved
  only on `master`. The `CI result` job is the one check to require.
- The dashboard description is in
  [contributors/dashboard.md](./contributors/dashboard.md); the server's sync
  design in [contributors/sync-oplog.md](./contributors/sync-oplog.md); the
  engine's measurements in
  [contributors/burn-inference.md](./contributors/burn-inference.md).
