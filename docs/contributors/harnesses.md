# Coding harnesses

EngramDB reads the session logs of coding harnesses: `harvest` lists and
digests them, conversation search indexes them, and the SessionEnd hook keeps
a copy. Each harness writes its own format in its own place. That knowledge
is in one adapter crate per harness, behind one trait.

| Crate | What it is |
|---|---|
| `crates/engram-harness` | The `Harness` trait, the neutral types, the shared log reader, the conformance checks. Depends on no EngramDB crate. |
| `crates/engram-harness-<name>` | One adapter. Depends on `engram-harness` only. |
| `crates/engram-storage/src/harnesses.rs` | The list of adapters. The only place that names them. |

`engram_storage::transcripts` asks every listed adapter and merges the
answers. Code above it handles a `SessionSummary` and a stream of `Event`s and
never asks which harness wrote them.

## Rules

- **The recorded working directory decides which project a session belongs
  to.** An encoded directory name may only skip files. A wrong guess puts one
  project's conversations into another project's store.
- **Subagents' own logs are not listed.** What they found is in the session
  that started them.
- **Bounded reads only.** Use `log::for_each_record` and `log::newest_in_tail`;
  a log can hold a pasted image of many megabytes.
- **Drop what the harness wrote in the user's name** (reminders, hook output,
  metadata wrapped around a prompt). It is not what the person said.
- **A stored copy is the log's bytes, unchanged**, named `<session id>.jsonl`.
  `recognizes` must know it by its first bytes, and `parse` must give the same
  session id and events as for the live file.
- **An id never changes once released.** Ids are stored and synced. An id this
  build does not know is kept as it is.
- **An adapter only reads.** It never writes in a harness's directories.

## Adding a harness

1. Look at real logs and at the harness's own documentation. Find the session
   id, the working directory, the timestamps, how a tool result names its
   call, how a failure is marked, and what marks a subagent.
2. Create `crates/engram-harness-<name>` with `engram-harness` as its only
   EngramDB dependency, and implement `Harness`.
3. Write a test that lays out the conversation of `conformance::PROMPTS` /
   `REPLIES` in the harness's format and calls `conformance::check`. Invent
   every fixture. Never copy from a real log: they are private conversations
   and this repository is public.
4. Add the adapter to `HARNESSES` in `crates/engram-storage/src/harnesses.rs`,
   before Claude Code, whose adapter accepts any log.
5. If an environment variable moves the harness's log directory, point it at a
   temp directory in `crates/engram-test-support` and in
   `helpers::isolation_env` (so no test reads a developer's sessions), and add
   it to `DAEMON_ENV_KEEP` and `HOOK_ENV_KEYS` in `src/daemon/`.
6. Add the crate to `LIB_ROOTS` in `.github/scripts/check_print_macros.py`, to
   the crate lists in `.claude/CLAUDE.md` and
   [code-organization.md](./code-organization.md). Update the fuzz workspace's
   lockfile: `cargo metadata --manifest-path fuzz/Cargo.toml > /dev/null`.
7. For MCP, hooks and commands, add a plugin under `plugins/<name>/`.
8. If the harness's hook JSON differs from Claude Code's and its plugin cannot
   translate it, implement `HookProtocol` and return it from `hooks()`. The
   plugin then runs `engramdb hook --harness <id> <event>`.

## Antigravity CLI (`agy`)

Checked against agy 1.6.6, its bundled documentation and
`agy plugin validate`.

- The log names no working directory. It is in `conversation_summaries.db`
  (`workspace_uris`, first entry), so a stored copy on its own has none.
- Tool results name no call. They follow the response in the order of its
  `tool_calls`.
- `transcript.jsonl` has long fields cut; `transcript_full.jsonl` does not.
  Hooks may be given the first, the adapter always reads the second.
- A subagent has `parent_conversation_id` set in the database, and its log has
  no `USER_INPUT`.
- Hooks can add context only at `SessionStart` and `PreInvocation`. Tool hooks
  can allow, deny or rewrite a call, so memories about a file cannot be shown
  when it is read or edited.
- There is no session-end event. `Stop` runs at the end of every turn.

## pi

Checked against pi 1.12.0 (session format 3), its bundled documentation, and
a run of the extension in pi's RPC mode against a scripted local model server.

- The first record is a header with `id` and `cwd`.
- A file is a tree: `/tree` starts a new branch in it. The adapter reads every
  branch, in the order it was written.
- `/fork` and `/clone` copy the earlier records into a new file with its own
  id, so the shared part shows up in both sessions.
- `/skill:name` puts the whole skill file into the prompt. The adapter keeps
  only what was typed after it.
- Subagent extensions store their sessions in deeper directories. pi does not
  list those, and neither does the adapter.
- An extension can add text to a tool's result but not before the tool runs,
  so memories about a file arrive with the result.
