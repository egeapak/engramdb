# Release notes — 0.13.0

Changes since 0.12.1. EngramDB now reads the conversations of two more coding
agents, the Antigravity CLI (`agy`) and pi, and runs its models faster on Apple
Silicon. The storage format is the same, so there is nothing to migrate from
0.12.

**Coming from 0.10 or older?** Open every project once with 0.11 first, as for
0.12.0. The steps are in the
[0.12.0 release notes](./release-notes-0.12.0.md#upgrade-checklist).

## Added

- **Antigravity CLI and pi conversations.** `harvest`, conversation search and
  the saved conversation copies cover them, next to Claude Code's. A session of
  another agent shows its name in `harvest list`. Subagents' own sessions are
  left out.
- **A pi package**, in [`plugins/pi/`](../plugins/pi/README.md): the MCP server,
  hooks and skills.
- **`engramdb hook --harness <id>`** reads and answers hooks in another agent's
  format. The Antigravity plugin uses it.

## Changed

- **Faster models on Apple Silicon.** A model that runs alone uses the
  performance cores only: with 6 threads instead of 8, an M1 Pro embeds a text
  in about half the time. `ENGRAMDB_BURN_THREADS` still sets the number. The
  shared daemon's pooled embedding sessions are not affected.

## Fixed

- **The Antigravity plugin works.** `agy` skipped the plugin's hooks, never
  applied its rule and started its MCP server in the wrong folder. Install the
  plugin again to get the new files, and upgrade `engramdb` first: the new hooks
  need 0.13. See its [README](../plugins/antigravity/README.md).
- **Sessions with an unclear directory are not matched to a project.** A log
  that recorded a relative path, or one with `..` in it, could count for the
  wrong project.

## Limits

- `agy` has no event for the end of a session, so its conversation is copied
  after every turn. With sync on, the copy is uploaded once the conversation has
  been quiet for an hour.
- `agy` cannot take memories when it reads or edits a file, only at the start of
  a session and with a prompt.
- Neither agent records the git branch, so `harvest` shows none for them.
