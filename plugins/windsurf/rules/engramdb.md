---
trigger: always_on
---

# EngramDB

This project uses EngramDB (`engramdb` MCP server) for persistent agent memory.

- **Query before answering or editing** — call `query` (`mode: "filter"` for conventions/architecture/keywords; `mode: "rank"` with `path` before modifying files). Pass `situation: "debugging"` or `"design_choice"` when it fits.
- **Expand truncated previews** — call `get` with a memory's `id` for the full text before acting on or updating it.
- **Store durable discoveries** — call `create` for non-obvious decisions (`premise`, `invalidated_by`), hazards, conventions, or hard-won fixes.
- **Keep memories honest** — call `challenge` (with `source_file`) when code or the user contradicts a memory; `update` or `create` with `supersedes` when replacing it; `verify` when confirmed.
- **Cross-project scopes** — pass `project: "group:<name>"` for related repos or `project: "global"` for machine-wide preferences.
- **Local LoRA training** — run `engramdb train status|prepare|rerank|embed|rollback` (requires the optional `engram-train` binary). Never store datasets or `.engw` weights inside a git repo.
- **Handoffs** — when you stop work another session will continue (the user says to wrap up, or before the context is cleared), save a handoff with `handoff_save` (pass `predecessors` with the handoff you loaded, or `no_predecessor: true`). When you pick up earlier work, load it with `handoff_load`, brief the user and ask before you continue. Close finished work with `handoff_close`.
