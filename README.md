# EngramDB

[![CI](https://github.com/egeapak/engramdb/actions/workflows/ci.yml/badge.svg)](https://github.com/egeapak/engramdb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Project-scoped persistent memory for coding agents. Stores decisions, hazards, conventions, and context about your codebase so your agent remembers across sessions.

EngramDB gives your AI coding agent a memory layer that persists between conversations. It stores what the agent learns about your project — architectural decisions, known hazards, team conventions, debugging context — and surfaces relevant memories automatically when the agent reads or edits files.

## Features

- **Semantic search** — vector similarity search powered by an LMDB index and all-MiniLM-L12-v2 embeddings
- **Automatic context injection** — hooks surface relevant memories when your agent touches files
- **Contradiction detection** — NLI-based challenge system flags conflicting information
- **Epistemic classes** — every memory is a `fact`, `observation`, or `decision`, orthogonal to its type; retrieval reweights classes by situation (observations surface while debugging, decisions while designing)
- **Bi-temporal validity** — outdated memories are invalidated instead of deleted; superseded and consolidated memories stay queryable as history
- **Task-scoped memories** — declare the task a session works on; completing it demotes its task-scoped memories, re-confirmed ones get promoted, and `verify`/`doctor` re-check what's still accurate
- **Memory lifecycle** — criticality scoring, garbage collection, compression of stale memories
- **Handoffs** — a session leaves a note for the next one (`/engram:handoff`, `/engram:resume`, `engramdb handoff`); hooks show the open handoffs of your branch at session start and ask once to save one before a long session stops
- **MCP server** — full Model Context Protocol integration (stdio, and a network server with `serve --listen`)
- **Self-hosted server and device sync** — `serve --listen` runs one server for every store; `remote attach` replicates memories (and, by default, transcript copies) between your machines; `sync backup` / `sync restore` back the whole machine up
- **Shared embedding daemon** — auto-spawned and self-healing; loads models once machine-wide instead of once per agent session, stays resident while sessions are connected, and is usable from the CLI too, with graceful in-process fallback
- **Claude Code plugin** — one-command install with hooks, MCP, and permissions
- **Offline-first** — every model (embeddings, contradiction detection, reranking, titles) runs locally on EngramDB's own inference engine, with nothing else to install (Ollama is optional)
- **Multiple output formats** — pretty, JSON, or plain text for scripting

## Quick Start

### Install

EngramDB runs its models on its own inference engine, so it needs no other
library on the machine. The models download on first use (about 33 MB for the
default embedding model).

Build from source (needs a recent stable Rust toolchain):

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
```

### Set up Claude Code integration

The recommended way is via the plugin:

```bash
# Add the marketplace
/plugin marketplace add egeapak/engramdb

# Install the plugin
/plugin install engram@engramdb
```

Or let `engramdb setup` write the hooks (to `~/.claude/settings.json`) and the MCP entry (to `~/.claude.json`):

```bash
engramdb setup --global
```

For project scope (writes `<project>/.claude/settings.json` and `<project>/.mcp.json`):

```bash
engramdb setup
```

### Use the CLI directly

```bash
# Initialize a store in the current project
engramdb init

# Add a memory (summary is required; omit it and a terminal will prompt for one)
engramdb add --type decision --title "Use PostgreSQL for persistence" \
  --summary "Chose PostgreSQL over SQLite for concurrent write support" \
  "The app needs many concurrent writers and SQLite serializes all writes."

# Find memories by keyword (filter mode requires a query signal)
engramdb query --mode filter "concurrent writes"

# Rank memories relevant to a file (rank mode browses by context)
engramdb query --mode rank --path src/db/connection.rs
```

## How It Works

EngramDB stores memories as structured files (markdown with YAML frontmatter) in `.engramdb/memories/` within your project. Each memory has:

- **Type** — decision, convention, hazard, context, intent, relationship, debug, preference
- **Epistemic class** — fact, observation, or decision (defaults from the type), with a bi-temporal validity window: memories are invalidated, not deleted
- **Visibility** — `shared` (committed with the project) or `personal` (kept outside the repository)
- **Criticality** — 0.0 to 1.0 score that decays over time
- **Embeddings** — vector representations stored in the store's LMDB index for semantic search

When integrated with Claude Code:

1. **SessionStart hook** — injects high-criticality memories into the conversation at startup
2. **PreToolUse hook** — when the agent reads/writes/edits a file, relevant memories are surfaced as context
3. **UserPromptSubmit hook** — surfaces memories relevant to the prompt, inferring the situation (e.g. debugging vs. design)
4. **PostToolUse hook** — warns when an edit touches paths a memory's validity depends on; after a Bash command that failed and later succeeded, asks once to save the cause
5. **SessionEnd / PreCompact hooks** — task housekeeping, a compressed copy of the session transcript, and a store-your-memories reminder before compaction
6. **Stop hook** — asks the agent once per session to save a handoff after enough work (`[handoff] nudge = false` turns it off)
7. **MCP server** — the agent can search, create, update, and manage memories through tool calls

## CLI Reference

| Command | Description |
|---------|-------------|
| `init` | Initialize a new EngramDB store |
| `add` | Add a new memory |
| `get` | Get a memory by ID |
| `query` | Unified search: `--mode filter` requires a query signal; `--mode rank` browses by context |
| `list` | List all memories |
| `update` | Update an existing memory |
| `delete` | Delete a memory |
| `challenge` | Challenge a memory's validity |
| `review` | Interactive review of challenged/stale memories |
| `verify` | Confirm a memory is still accurate (stamps `verified_at`, clears doctor-flagged reviews) |
| `link` / `unlink` / `links` | Add, remove and list typed edges between memories (contradicts, supports, supersedes, …) |
| `task` | Declare or complete the task this session works on (`current`/`complete`) |
| `handoff` | Notes one session leaves for the next (`save`/`load`/`list`/`tidy`/`import`/`close`/`reopen`) |
| `stats` | Show store statistics |
| `config` | Show effective config values, thresholds, and the store's top tags |
| `doctor` | Check environment and store health (`--fix` to repair, `validate` to test models) |
| `gc` | Garbage collect low-relevance memories |
| `compress` | List compression candidates |
| `reindex` | Rebuild the index and embed memories whose vectors are not current |
| `migrate` | Migrate memory files to latest format |
| `rollback` | Roll back memory files to previous format |
| `serve` | Start the MCP server |
| `dashboard` | Open a local, read-only web dashboard of every store on this machine |
| `daemon` | Manage the shared embedding daemon (`run`/`status`/`stop`/`restart`) |
| `setup` | Set up Claude Code integration |
| `hook` | Claude Code plugin hook handler |
| `projects` | Manage registered EngramDB projects |
| `groups` | Manage multi-project memory groups and this project's subscriptions |
| `harvest` | Inspect past Claude Code sessions for knowledge worth remembering |
| `remote` | Attach this machine to an EngramDB server, or detach it (`attach`/`detach`) |
| `sync` | Sync with the attached server, and back up or restore every store (`status`/`verify`/`attach-project`/`backup`/`restore`) |
| `train` | Fine-tune the local models on your memories with LoRA (needs the optional `engram-train` binary) |
| `completions` | Generate shell completions |

`stats --daemon` shows the embedding daemon's cumulative request metrics
(falling back to the last persisted snapshot when no daemon is running). `doctor`
groups its report into **Project** (current project health), **Projects** (all
registered projects), **Global settings & models** (binaries, integration, the
active models with a short description of what each is for, and whether the
embedding daemon is enabled and running), and **Stats** (global disk usage). When
the current directory isn't an EngramDB project, the report collapses to just the
"not set up" notice.

`engramdb doctor --fix` offers to repair the issues it finds (reindex, download
the embedding model, prune stale projects, re-key a project whose ID drifted,
or initialize the project) — it
prompts on a terminal and applies non-interactively with `--fix --yes`. A run
that applies fixes re-checks afterwards and exits on the post-fix state, and a
run where nothing was fixable — or where you declined every fix — still exits on
the checks themselves. The one deliberate exception is the non-interactive
listing path (`--fix` without `--yes` off a terminal), which only reports the
available fixes and exits 0. Flagging memories for review (the epistemic checks)
is asked for separately, since it is the one part of `--fix` that edits
memories.
`engramdb doctor validate` loads each downloaded model and runs a test inference
to confirm it actually works.

Use `engramdb <command> --help` for detailed options.

## MCP Tools

When running as an MCP server (`engramdb serve`), the following tools are available:

| Tool | Description |
|------|-------------|
| `query` | Unified search/retrieve. `mode: "filter"` narrows by query/logical/path/tags; `mode: "rank"` ranks memories by relevance to a context |
| `create` | Store a new memory |
| `get` | Fetch a specific memory by ID |
| `list` | List all memories with optional filters |
| `update` | Modify an existing memory |
| `delete` | Remove a memory |
| `challenge` | Flag a memory as potentially incorrect |
| `review` | List memories needing review |
| `resolve` | Accept, update, invalidate, or delete a challenged memory |
| `verify` | Re-confirm a memory is still accurate, refreshing fact decay |
| `link` / `unlink` | Add or remove a typed edge between two memories |
| `link_status` | Confirm, reject, or resolve the direction of an edge (e.g. a proposed contradiction) |
| `task_current` | Declare (or read) the task this session is working on |
| `task_complete` | Mark a task finished, demoting its task-scoped memories |
| `stats` | Store statistics and health info |
| `config` | Effective config values and the store's most-used tags |
| `doctor` | Environment and store diagnostics |
| `gc` | Garbage collect low-relevance memories |
| `reindex` | Rebuild the vector index |
| `compress_candidates` | List memories eligible for compression |
| `compress_apply` | Merge multiple memories into a summary |
| `projects_list` | List all registered projects, including hierarchy |
| `projects_info` | Info about a specific project (id, name, path, memory count, scopes) |
| `projects_link` | Link a registered project as a sub-project of another |
| `projects_unlink` | Remove a project's parent link, promoting it back to a root project |
| `harvest_list` | List past Claude Code sessions that may hold knowledge worth saving |
| `harvest_show` | Digest one past session |
| `harvest_mark` | Record what was decided about a session, so it is not offered again |
| `harvest_search` | Search past conversations by meaning |
| `harvest_ledger` | Read the review record of past sessions |
| `handoff_save` | Save a handoff: what this session did and what the next one does |
| `handoff_load` | Load the handoff an earlier session left, with what changed since |
| `handoff_list` | List the project's handoffs and their status |
| `handoff_close` | Close a handoff whose work is finished |

## Configuration

EngramDB reads configuration from `.engramdb/config.toml`:

Every section and every field is optional: a missing one takes its default.
Write only what you change. Leave `[embeddings].dimensions` out: it then follows
the provider, while a written value is kept even after you switch to a provider
of another width. See [`docs/users/configuration.md`](docs/users/configuration.md)
for the complete, copy-pasteable schema with every field and its default.

```toml
[embeddings]
backend = "auto"         # "auto" (default), "burn", or "ollama"
provider = "all-minilm"  # the default local model
max_tokens = 256

```

The shared daemon's settings are per user, not per project. They live in the
**global** config file — `~/.config/engramdb/config.toml` on Linux,
`~/Library/Application Support/engramdb/config.toml` on macOS — and EngramDB
ignores (and warns about) a `[daemon]` section in a project config:

```toml
# <global config dir>/config.toml
[daemon]
enabled = true            # Delegate embedding/NLI/rerank to the shared daemon
use_for_cli = true        # Also use the daemon from model-needing CLI commands
idle_timeout_secs = 900   # Daemon reaps this long after the last session disconnects
# socket_path = "/run/user/1000/engramdb/daemon.sock"  # optional override
```

### Embedding backends

- **auto** (default) — the local model first, falls back to Ollama
- **burn** — local inference on EngramDB's own engine with all-MiniLM-L12-v2 (uint8). `onnx`, the backend's name in 0.9 and earlier, still works.
- **ollama** — uses a local Ollama instance for embeddings (requires `ollama` running)

Models are cached in the system cache directory (`~/Library/Caches/engramdb/models` on macOS).

## Embedding daemon

Each `engramdb serve` (stdio MCP) process is one-per-agent-session, so without
coordination every concurrent session loads its own copy of the embedding (and
optional NLI/reranker) models — hundreds of MB and a model load each.

When the global `[daemon].enabled` is `true` (the default), MCP processes delegate **all**
model work to a single long-lived **daemon** over a per-user Unix domain
socket, so each model loads exactly once machine-wide. Storage stays in the MCP
process (it is already cross-process safe), so only inference is delegated.

- **Auto-spawned on demand.** You never start it manually. When an MCP process
  needs the daemon and none is reachable, it spawns one (`engramdb daemon run`)
  detached, waits briefly, and connects. Concurrent spawns are race-safe (only
  one binds the socket).
- **Stays alive while sessions are connected, then reaps.** Each `serve` process
  runs a background heartbeat that pings the daemon every `idle_timeout_secs / 3`
  (min 30 s), keeping it resident as long as any session is running. It exits
  `idle_timeout_secs` after the **last** session disconnects.
- **Self-healing.** If the daemon idle-exits, crashes, or is replaced, the
  heartbeat re-spawns a fresh one and live sessions route to it on their next
  request — no agent restart needed.
- **Usable from the CLI.** Model-needing CLI commands use a *running* daemon when
  reachable (connect-only by default — they don't spawn one). Override with
  `--in-process` / `ENGRAMDB_IN_PROCESS=1` / the global `[daemon].use_for_cli = false`, or
  let the CLI spawn one with `--spawn-daemon`.
- **Graceful fallback.** If the daemon is disabled or unreachable, MCP and the
  CLI load models in-process exactly as before — operations never fail because
  of the daemon.
- **Manage it directly** (rarely needed):

  ```bash
  engramdb daemon status     # running? pid, uptime, request metrics
  engramdb daemon stop       # graceful shutdown (next MCP run respawns it)
  engramdb daemon restart    # stop + start a fresh one
  engramdb daemon run        # run the loop in the foreground (debugging)
  engramdb stats --daemon    # cumulative request metrics (persisted)
  ```

  The socket path resolves with precedence `--socket` flag >
  `ENGRAMDB_DAEMON_SOCKET` env > the global `[daemon].socket_path` > the
  default per-user runtime path. `status`/`stop`/`restart`/`run` all
  accept `--socket` to target a non-default daemon. The socket's folder
  also holds the daemon's lock and log, and must be yours with mode 0700.

Daemon request metrics are persisted to the global store's index, so
`stats --daemon` reports figures even when no daemon is currently running, and
counts stay cumulative across daemon restarts.

## Building from Source

```bash
git clone https://github.com/egeapak/engramdb
cd engramdb
cargo build --release
```

Run tests:

```bash
cargo nextest run --workspace --all-features
```

## Documentation

Comprehensive docs live in [`docs/`](./docs/), organized by audience:

- [`docs/users/`](./docs/users/) — install, CLI reference, configuration, Claude Code integration, projects/worktrees, embeddings, daemon, troubleshooting.
- [`docs/agents/`](./docs/agents/) — MCP tool reference and workflows for AI agents using engramdb.
- [`docs/contributors/`](./docs/contributors/) — architecture, code organization, testing conventions, extension recipes.

What changed in each release: [`CHANGELOG.md`](./CHANGELOG.md).

## Contributing

Contributions are welcome. Please open an issue to discuss significant changes before submitting a PR.

1. Fork the repository
2. Create a feature branch
3. Ensure `cargo fmt --all` and `cargo clippy --workspace --all-targets --all-features -- -D warnings` pass
4. Submit a pull request

## License

MIT License — see [LICENSE](LICENSE) for details.
