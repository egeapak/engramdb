# EngramDB Plugin for Claude Code

Persistent memory for your coding agent. This plugin gives Claude Code the ability to remember decisions, hazards, conventions, and context about your codebase across sessions.

## Prerequisites

EngramDB must be installed and available on your PATH:

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
```

(The `engramdb` binary ships in the `engram-cli` workspace crate.)

Verify with:

```bash
engramdb --version
```

## Installation

### From the marketplace

```bash
# Add the marketplace (once)
/plugin marketplace add egeapak/engramdb

# Install
/plugin install engram@engramdb
```

### Update

```bash
/plugin update engram@engramdb
```

## What You Get

### MCP Server

A full MCP server (`engramdb serve`) starts automatically, providing these tools for memory and project management:

`query`, `create`, `get`, `list`, `update`, `delete`, `challenge`, `review`, `resolve`, `verify`, `link`, `unlink`, `link_status`, `task_current`, `task_complete`, `stats`, `config`, `doctor`, `gc`, `reindex`, `compress_candidates`, `compress_apply`, `projects_list`, `projects_info`, `harvest_list`, `harvest_show`, `harvest_search`, `harvest_mark`, `harvest_ledger`, `handoff_save`, `handoff_load`, `handoff_list`, `handoff_close`

### Shared embedding daemon

Each Claude Code session runs its own `engramdb serve` process. Rather than
every session loading its own copy of the embedding (and optional NLI /
reranker) models, EngramDB **auto-spawns a single shared daemon** that loads
each model once machine-wide and serves inference over a per-user Unix socket.
It is fully automatic — no setup, nothing to run — and self-exits when idle; the
next session that needs it spawns a fresh one. If it can't start, sessions fall
back to loading models in-process, so nothing ever fails because of it.

You normally never touch it, but `engramdb daemon status|stop|restart` and
`engramdb stats --daemon` are available, `engramdb doctor` reports its state,
and it can be disabled with `enabled = false` under `[daemon]` in the
**global** config file (`~/.config/engramdb/config.toml` on Linux,
`~/Library/Application Support/engramdb/config.toml` on macOS) — not in a
project's `.engramdb/config.toml`, where `[daemon]` is ignored.

### Hooks

- **SessionStart** — injects high-criticality memories (hazards, active decisions) into the conversation when a session begins, grouped by epistemic class
- **PreToolUse (Read/Write/Edit)** — surfaces relevant memories as context when the agent touches files
- **UserPromptSubmit** — surfaces prompt-relevant memories, inferring your situation (debugging vs. design) to reweight what appears
- **PostToolUse (Write/Edit/MultiEdit)** — warns when an edit touches a path some memory declared as its invalidation trigger
- **PostToolUse / PostToolUseFailure (Bash)** — notices a command that failed and later succeeded in the same session, and asks once to save the cause
- **SessionEnd** — housekeeping: clears the session's task mapping (and optionally demotes task-scoped memories), and keeps a compressed copy of the session transcript so it can still be read after Claude Code prunes its own. Like the other hooks it does nothing at all in a directory where EngramDB was never initialized — the plugin registers hooks machine-wide, and a project with no store gets no transcript copy

> **What the transcript copy holds.** Claude Code prunes its own
> transcripts, so a session becomes unharvestable once its file is gone.
> SessionEnd therefore keeps a zstd-compressed copy at
> `<engramdb data dir>/projects/<root-project-id>/transcripts/` — deliberately
> **outside** your repository, never under `.engramdb/`, which gets committed.
> The id is the **root** of the project's hierarchy, so a git worktree's
> transcript copies land beside the main checkout's rather than in a directory of
> their own.
>
> It is a verbatim copy of the whole conversation: your prompts, the
> assistant's replies, and full tool output — in practice that includes
> command output, file contents, and anything pasted into the chat. It is
> kept owner-readable only. Without sync it never leaves your machine; when
> the machine syncs with a server (`engramdb remote attach`), every copy is
> uploaded to that server unless the global config sets
> `[sync] transcripts = false` (the default is `true`). Bounded by
> age (365 days), total size (2 GiB, oldest evicted first), and per-file size
> (16 MiB).
>
> Turn it off with `archive = false` under `[harvest]` in
> `.engramdb/config.toml`. `engramdb harvest ledger prune --apply` deletes
> what has accumulated; `engramdb harvest ledger export <session-id>`
> restores one.
- **PreCompact** — asks the compaction summary to keep durable discoveries and handoff notes
- **Stop** — asks the agent once per session to save a handoff, after enough work

### Slash commands

- **`/engram:reflect`** — reflect on the session you are *in* and persist
  durable project / environment / preference learnings.
- **`/engram:harvest`** — mine sessions that are already *over*. Reads past
  transcripts, proposes what is worth remembering, lists every candidate for
  your approval, and saves only what you accept. Covers the root of this
  project's hierarchy and everything registered under it by default — from a
  worktree, that includes the main checkout and its siblings.
- **`/engram:handoff`** — save a handoff for the next session: reflect, then
  write what was done, what is open and what is next, and save it with
  `handoff_save`.
- **`/engram:resume`** — load the open handoff of this branch with
  `handoff_load`, report what changed since, and ask before continuing.
- **`/engram:train`** — run local, offline LoRA fine-tuning over your indexed
  projects via `engramdb train` (requires the optional `engram-train` binary).

Use `harvest` to backfill a project whose earlier sessions were never
captured; use `reflect` at the end of the session you are in.

### Permissions

Run `engramdb setup --global` to auto-configure MCP tool permissions in your `settings.json`. If the plugin is detected, it writes the correct `mcp__plugin_engram_memory__*` permission entries.

## Usage

Once installed, the plugin works automatically. Your agent will:

- **Query in filter mode** before answering project questions about conventions, architecture, or workflows
- **Query in rank mode** before modifying files, surfacing memories relevant to the current path or scope
- **Store after discovering** important patterns, decisions, or conventions
- **Challenge contradictions** when it finds information that conflicts with existing memories

### Storing memories manually

You can also use the CLI directly:

```bash
engramdb add --type hazard --title "Vector store needs reindex after schema changes" \
  --summary "Schema changes require a reindex to rebuild embeddings" \
  "Changing memory schema requires running engramdb reindex to rebuild embeddings."

engramdb query --mode filter "schema migration"
```

### Agent directives

For best results, add `@ENGRAM.md` to your project's `CLAUDE.md`. The setup command does this automatically:

```bash
engramdb setup        # project-scoped
engramdb setup --global  # global
```

## Troubleshooting

**Plugin not loading:** Ensure `engramdb` is on your PATH. Run `engramdb doctor` to check.

**Duplicate hooks:** If you previously used `engramdb setup` to write hooks to `settings.json` and then installed the plugin, remove the engramdb `hooks` entries from `~/.claude/settings.json` and the `engramdb` server from `~/.claude.json` (project scope: `<project>/.claude/settings.json` and `<project>/.mcp.json`) to avoid duplicates.

**Stale permissions:** After updating the plugin, run `engramdb setup --global` to refresh permission entries.
