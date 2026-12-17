# EngramDB

This project uses EngramDB (`engramdb` MCP server) for persistent agent memory across sessions.

- **Query before answering or modifying** — call `query` with `mode: "filter"` for conventions, architecture, or specific keywords, and `mode: "rank"` with the target `path` before editing files. Pass `situation: "debugging"` or `"design_choice"` when it fits.
- **Expand truncated previews** — call `get` with a surfaced memory's `id` before acting on or updating it.
- **Store durable discoveries** — call `create` after discovering non-obvious decisions, hazards, conventions, or hard-won fixes (include `premise` and `invalidated_by` for decisions).
- **Keep memories honest** — call `challenge` (with `source_file`) when code or the user contradicts a memory; `update` or `create` with `supersedes` when replacing it; `verify` when confirmed.
- **Cross-project scopes** — pass `project: "group:<name>"` for related repos or `project: "global"` for machine-wide preferences.
- **Task boundaries** — call `task_current` when starting focused work and `task_complete` when it ships.
- **Slash commands** — `/engram:reflect` (capture session learnings), `/engram:harvest` (mine past transcripts), `/engram:handoff` and `/engram:resume` (leave and pick up a handoff for the next session), and `/engram:train` (local LoRA fine-tuning via `engramdb train`).
- **Handoffs** — when you stop work another session will continue (the user says to wrap up, or before the context is cleared), save a handoff with `handoff_save` (pass `predecessors` with the handoff you loaded, or `no_predecessor: true`). When you pick up earlier work, load it with `handoff_load`, brief the user and ask before you continue. Close finished work with `handoff_close`.
