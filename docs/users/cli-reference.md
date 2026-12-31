# CLI Reference

`engramdb <command> --help` produces the same info inline.

## Global flags

These apply to every subcommand. They may appear before or after it (`engramdb --json stats` and `engramdb stats --json` are the same).

| Flag | Default | Description |
|------|---------|-------------|
| `--dir <DIR>` | current working dir | Project directory to operate on. |
| `--format <pretty\|json\|plain>` | `pretty` on a terminal, `json` when stdout is not a terminal (a pipe, a file, a script) | Output format. |
| `--json` | off | Shorthand for `--format json`. |
| `--no-color` | off | Disable ANSI colors. |
| `-q, --quiet` | off | Suppress non-essential output. |
| `-v, --verbose` | off | Verbose output. |
| `--embedding-backend <auto\|burn\|ollama>` | (from config) | Override the embedding backend for this invocation. |
| `--in-process` | off | Force in-process model loading — never contact the shared embedding daemon. Equivalent to `ENGRAMDB_IN_PROCESS=1`. |
| `--spawn-daemon` | off | Spawn the shared embedding daemon if it isn't already running, then route through it (by default the CLI is connect-only). |
| `--no-maintenance` | off | Skip the automatic main-worktree maintenance pass (orphan-project cleanup + quick store health check). Equivalent to `ENGRAMDB_DISABLE_AUTO_MAINTENANCE=1`. |

## Exit codes

All commands exit `0` on success and non-zero on error, so they can gate scripts and CI:

- `doctor` (and `doctor store` / `doctor validate`) exits non-zero when any check fails — advisory findings render as warnings and don't affect the exit code.
- `health` exits non-zero when the server is not ready or does not answer.
- `migrate` and `rollback` exit non-zero when the store is missing or when any per-file migration error occurred.

## `init` — initialize a store

```bash
engramdb init [--no-embeddings] [--template <path>]
```

Creates `<dir>/.engramdb/` and registers the project. Embeddings download on first use unless `--no-embeddings`.

## `add` — create a memory

```bash
engramdb add -t <type> [content] [flags...]
```

Positional argument: content. Alternatively `-c, --content <text>`, or `-i, --interactive`, or `-e, --editor`.

| Flag | Description |
|------|-------------|
| `-t, --type <T>` | `decision`, `convention`, `hazard`, `context`, `intent`, `relationship`, `debug`, `preference`. Required. |
| `-s, --summary <text>` | One-line summary (≤200 chars by default, configurable via `[content].summary_max_chars`). Required — if omitted, you're prompted for it interactively in a terminal; non-interactive runs fail without it. |
| `-T, --title <text>` | Short title used in the on-disk filename. |
| `-c, --content <text>` | Content body. Alternative to positional. |
| `-p, --physical <glob>` | File path or glob. Repeatable. Default `/`. |
| `-l, --logical <dot.path>` | Logical scope. Repeatable. |
| `--tags <a,b,c>` | Tags. Comma-separated or repeated. |
| `--criticality <0..1>` | Importance score. Default 0.5. |
| `--confidence <0..1>` | Confidence. Default 0.8. |
| `--details <text>` | Extended details (lazy-loaded by default). |
| `--details-file <path>` | Read details from a file. |
| `--visibility <shared\|personal>` | Default `shared`. |
| `--supersedes <id,id>` | IDs this memory supersedes (closes their validity windows). |
| `--epistemic <fact\|observation\|decision>` | Epistemic class. Defaults from the type (context/convention/relationship/hazard → fact, debug → observation, decision/intent/preference → decision). |
| `--premise <text>` | Premise this memory depends on (e.g. "while we pin ort rc.12"). |
| `--invalidated-by <glob>` | File, directory or glob, relative to the project, whose change invalidates this memory. Repeatable. The edit hook warns on a change; `doctor` reports files changed since the last verification; in dotted directories, `target` and `node_modules` it checks only a file given by its exact path. |
| `--origin-task <name>` | Task/feature this memory was created for. |
| `--generality <project\|task>` | Default `project`. `task`-scoped memories are hidden from hook injection unless the session declared the matching task (see `task`). |
| `--valid-from <RFC3339>` | Backdate when the claim became true. |
| `--decay-strategy <none\|linear\|exponential\|step>` | Decay strategy. |
| `--decay-half-life <secs>` | Half-life for exponential decay. |
| `--decay-ttl <secs>` | TTL for any strategy. |
| `--decay-floor <0..1>` | Minimum decay factor. |
| `-i, --interactive` | Launch interactive prompts. |
| `-e, --editor` | Open `$EDITOR` for the content. When the memory is refused, the text is kept in a private file and the error names it (also with `-i`). |
| `--global` | Write to the global cross-project store instead of this project. |
| `--group <name>` | Write to a named group store instead of this project. Not with `--global`. See [`groups`](#groups--memory-shared-by-a-set-of-projects). |
| `--audience <id,id,…>` | With `--group` or `--global` only: show the memory only to the listed project ids or group ids. See [`groups`](#groups--memory-shared-by-a-set-of-projects). |

## `get` — fetch a memory

```bash
engramdb get <id> [--full] [--raw] [--path] [--global]
```

`<id>` supports prefix matching. `--raw` emits the raw markdown file; `--path` prints the file path on disk.

A memory with links lists them after its fields (outbound and inbound; dangling, invalidated and rejected ones are counted but hidden). `--format json` adds them as an `edges` object; a memory without links prints exactly as before. See [links.md](./links.md).

## `query` — unified search

```bash
engramdb query --mode <rank|filter> [query] [flags...]
```

**Modes:**
- `--mode rank` — return memories sorted by composite score against the given context. No query signal required.
- `--mode filter` — require a positive signal: at least one of `--query`, `--logical`, `--path`, or `--tags`.

| Flag | Description |
|------|-------------|
| `--mode <rank\|filter>` | Required. |
| `[QUERY]` or `--query <text>` | Search text. Explicit flag wins over positional. |
| `-p, --path <path>` | Physical context for proximity scoring. |
| `-l, --logical <dot.path>` | Logical context (dot-notation). Repeatable. Scoring signal in `rank` mode; hard hierarchical filter in `filter` mode (`auth` matches `auth.oauth` and vice versa; siblings don't match). |
| `-t, --type <T>` | Filter by type. Repeatable. |
| `--tags <a,b,c>` | Filter by tags (OR within the list). |
| `--min-criticality <0..1>` | Drop memories below this. |
| `-n, --max-results <N>` | Default 10. |
| `--detail-level <summary\|content\|full>` | Output verbosity. |
| `--include-expired` | Include decayed/expired memories. |
| `--epistemic <fact\|observation\|decision>` | Filter by epistemic class. Repeatable. |
| `--situation <session_start\|file_edit\|debugging\|design_choice>` | Your situation — reweights classes via `[retrieval.scoring.situation]` (see [configuration.md](./configuration.md)). |
| `--include-invalidated` | Include invalidated memories (closed validity windows). |
| `--show-scores` | Print composite score per result, plus any link/usage component that moved it (`contradicts -0.10 from <id>`, `supports x1.05 from <id>`, `usage x1.12`; only when those [settings](./configuration.md#links-and-usage-in-scoring) are on). |
| `--expand-links[=N]` | Add up to N one-hop neighbours of the results over confirmed `supports` / `derived_from` / `related_to` links (bare flag: 5; give another N as `--expand-links=N` — the `=` is required, so a word after the bare flag stays the query; `0` = off; max 20 per query, across every fanned-in store; default `[retrieval].expand_links`, 0). Each is marked `via <id> (<kind>)`. A neighbour passes every filter a direct result would. See [links.md](./links.md#following-links-from-results). |
| `--include-global` | Merge global-store memories into results. |
| `--global` | Search the global store instead of the current project. |
| `--group <name>` | Search only the named group store. Not with `--global`. Subscribed groups are already part of a project query. See [`groups`](#groups--memory-shared-by-a-set-of-projects). |

See [agents/query-modes.md](../agents/query-modes.md) for when to use which.

## `list` — list memories

```bash
engramdb list [flags...]
```

| Flag | Description |
|------|-------------|
| `-t, --type <T>` | Filter by type. Repeatable. |
| `--epistemic <fact\|observation\|decision>` | Filter by epistemic class. Repeatable. |
| `--tags <a,b,c>` | Filter by tags. |
| `-s, --status <active\|needsreview\|challenged>` | Filter by status. |
| `--scope <text>` | Filter by physical or logical scope match. |
| `--sort <criticality\|created\|updated\|type>` | Sort field. Default `criticality`. |
| `-r, --reverse` | Reverse sort. |
| `-n, --limit <N>` | Cap output. |
| `--include-invalidated` | Include invalidated memories (closed validity windows). |
| `--global` | List the global store. |

## `update` — modify a memory

```bash
engramdb update <id> [flags...]
```

Same flags as `add`, plus:

| Flag | Description |
|------|-------------|
| `--tags-add <a,b>` | Add to existing tags. |
| `--tags-remove <a,b>` | Remove from existing tags. |
| `--status <active\|needsreview\|challenged>` | Set status manually. |
| `--clear-validity` | Clear the whole validity condition (premise / invalidated-by / origin-task / generality). |
| `--invalidate` | Close the validity window now: the memory *was* true but no longer is. Preferred over `delete` — history stays queryable via `--include-invalidated`. |
| `--superseded-by <id>` | Record which memory supersedes this one (only with `--invalidate`). |
| `--clear-invalidated` | Reopen a closed validity window (clears `invalidated_at` + `superseded_by`). |
| `-e, --editor` | Open the memory file in `$EDITOR`. |
| `--group <name>` | Update a memory that lives in the named group store. Not with `--global`. |
| `--audience <id,id,…>` | Replace the audience of a group or global memory. See [`groups`](#groups--memory-shared-by-a-set-of-projects). |
| `--clear-audience` | Remove the audience, so every subscriber sees the memory. Wins over `--audience`. |

For type/content/summary/scope/tags, the value **replaces** existing. Use `--tags-add` / `--tags-remove` for incremental tag changes.

## `delete` — remove a memory

```bash
engramdb delete <id> [-f] [--global]
```

`-f, --force` skips the confirmation prompt. For a memory that *was* true but no longer is, prefer `engramdb update <id> --invalidate` — it keeps the history queryable.

With [sync](#remote--sync--replicate-with-a-self-hosted-server) on, `delete` also accepts the id of a memory that is live in sync but has no file in this checkout, for example because it is on another branch. It is then deleted on every device. `sync status` and `doctor` name such memories.

## `verify` — confirm a memory is still accurate

```bash
engramdb verify <id> [--global]
```

Stamps `verified_at = now` and clears a doctor-flagged needs-review status. Fact-class memories decay from their last verification, so verifying a fact refreshes its score; `doctor` suggests verification for observations unverified longer than `[epistemic].observation_review_days`.

## `link` / `unlink` / `links` — typed edges between memories

```bash
engramdb link <src> <kind> <dst> [--note <text>] [--confidence <0-1>] [--status proposed|confirmed|rejected] [--store <spec>] [--global]
engramdb link <a> contradicts <b> --winner <id> [--note <text>]
engramdb unlink <src> <kind> <dst> [--store <spec>] [--global]
engramdb links <id> [--all] [--kind <kind>]... [--global]
```

Kinds: `contradicts`, `related_to`, `duplicates` (symmetric, stored once and listed on both memories), `supports`, `derived_from`, `supersedes` (directed). Re-linking the same pair and kind updates only the fields you pass (`--status rejected` keeps the note and confidence); a `proposed` link never changes an existing one; `supersedes` takes no `--status` (unlink to reject it). `--store` names the target's store (`global`, `group:<name>`, a project id) when it is not this one. `--winner` resolves a `contradicts` link as `<winner> supersedes <loser>` and invalidates the loser. `links --all` also shows dangling, invalidated and rejected links. Full rules: [links.md](./links.md).

## `task` — session task lifecycle

```bash
engramdb task current [NAME] [--session-id <id>] [--global]
engramdb task complete <NAME> [--global]
```

`task current NAME` declares the task this session is working on; with no `NAME` it reads the current declaration back. The session id comes from `--session-id` or the `CLAUDE_SESSION_ID` / `MCP_SESSION_ID` env vars. Declaring a task lets task-scoped memories (created with `--generality task` and a matching `--origin-task`) surface in hook injections; without a declaration they stay hidden from hooks (but remain reachable by explicit query).

`task complete NAME` marks the task finished and demotes its task-scoped memories to fast decay (memories with custom decay are left alone and reported separately).

## `handoff` — notes one session leaves for the next

```bash
engramdb handoff save [--file <path>|-e|--section "NAME=TEXT"...] [--title <t>] [--predecessor <name-or-id>...|--no-predecessor] [--learned <text>... [--learned-type <type>]] [--task <t>] [--visibility personal|shared] [--session-id <id>]
engramdb handoff load [<name-or-id>] [--branch <b>|--all-branches] [--ancestry <N>] [--session-id <id>] [--no-pull]
engramdb handoff list [--branch <b>] [--open] [--tree|--all-projects]
engramdb handoff tidy [--apply <name-or-id>... [--reason finished|merged|superseded|abandoned]]
engramdb handoff import [<dir>] [--dry-run]
engramdb handoff close <name-or-id> [--reason finished|merged|superseded|abandoned] [--complete-task]
engramdb handoff reopen <name-or-id>
```

A handoff is a memory of type `handoff`: markdown with one `## <section>` heading per part (`[handoff] sections` in [configuration.md](./configuration.md); "What Was Worked On" is required). `save` reads the body from `--file` (`-` for stdin), from `$EDITOR` with the section template (`-e`), from `--section` flags, or from stdin. It records the branch, base branch, HEAD and working-tree status from git, gives the handoff a name such as `fuzzy-sleeping-peach`, and refuses a body over `max_lines`. A Current State section in the body is dropped: it is rendered from the recorded values.

Handoffs form chains. A new handoff names the handoffs it continues (its predecessors), and each of them gets a successor marker. A handoff is **open** until a live handoff continues it or `close` closes it. Without `--predecessor` or `--no-predecessor`, `save` continues this session's last save, else the handoffs this session loaded; that needs a session id (`--session-id`, or `CLAUDE_SESSION_ID` / `MCP_SESSION_ID`). A predecessor must have the same visibility. Each `--learned` text becomes its own memory (tag `from-handoff`, type `hazard` by default), linked from the handoff with a `learned` link.

`load` with no name loads the open handoff of the current branch; when the branch has several it lists them, and when it has none it loads the project's newest open handoff. It prints what changed since the save (age over 24 hours, another branch, commits since the saved HEAD, uncommitted changes, Important Files that are gone) and, with a session id, records the session in the handoff's `loaded_by_sessions`. `--ancestry N` adds the Pending Items and Lessons Learned of up to N predecessors.

When this machine syncs with a server (`remote attach`), `save` pushes the project's store at once (2 seconds at most) and `load` pulls it first (1 second at most, `--no-pull` to skip), so a handoff saved on one device can be loaded on another right away. Each prints a `Sync:` line: `synced`, `queued (…)` when another sync holds the store or the server is slow (the daemon's sync loop finishes it), or `not synced (…)` when the server cannot be reached. A store the server reset is left to a full `engramdb sync`.

`list --all-projects` lists the handoffs of every registered project on this machine (a git worktree's are in its main checkout's store; a linked sub-project has its own), with flags: `stale` when an open handoff is older than `[handoff] max_age_days` (session start no longer loads it), then the `tidy` signals below. Each store is opened read-only. A project whose store cannot be read is listed with the error.

`tidy` lists the open handoffs that look done, each with its signals and the close reason they suggest. Age is shown, never a signal.

- `finished`: Open Task List, In Progress and Pending Items are all present, no task is `[ ]` or `[~]`, and In Progress and Pending Items say nothing. A missing section means unknown, never finished.
- `merged`: the saved HEAD is in the base branch (the saved base when it is a local branch, else the remote's default, `main`, `master`, `develop` or `dev`), and the branch had commits of its own (an unknown count gives no signal). It is checked before `branch-gone`, so a merged and deleted branch suggests `merged`.
- `branch-gone`: the saved branch is in no local or remote ref. Not raised for a handoff saved on another device, whose branch may never have been pushed or fetched here.
- `superseded` / `superseded-base`: a newer open handoff of the same visibility was saved on the same branch (`-base`: on the base branch, or with no branch). Automatic drafts do not count. Confirm that it continues the same work before you close.

Each candidate also lists its Key Decisions, Lessons Learned and User Preferences items. Save the ones worth keeping as memories (`add`, preferences with `add --global`; over MCP, `create` with `project: "global"`), then close with `tidy --apply <name>...` (the suggested reason, or `--reason`). `--apply` closes only open handoffs. `merged` and `branch-gone` need a git checkout; outside one, only `finished`, `superseded` and `superseded-base` fire. The plugin's `worktree-gone` signal has no counterpart: a handoff records no worktree path.

`import` brings in the files of the handoff plugin (`/handoff:save`): `<dir>/.claude/handoffs/*.md` (open), every `.md` in a subfolder of it (archived: imported closed, reason `archived`) and the legacy `<dir>/.claude/handoff.md`. `<dir>` defaults to where the command runs. Each file keeps its name (a taken name gets a number), its sections, its `saved-by-session` and `loaded-by-sessions` frontmatter and its Current State (branch, base branch, HEAD, status, commits since base, Saved at); the origin is `import`. A missing or empty required section reads "Unknown". A file imported before is skipped: its SHA-256 (of the text after the frontmatter, which the plugin rewrites on each load) is kept in `.engramdb/state/handoff/imported`, so running `import` again adds nothing, also after gc deleted the handoff. An archived file counts as closed from the import, so gc keeps it `keep_closed_days` from then. Symlinks are not followed (`.claude` included); files over 1 MiB, files over `max_lines`, folders more than 3 levels deep and files past the first 2000 are skipped and listed. The files stay where they are.

`close` keeps the file; `reopen` undoes it. gc deletes a continued or closed handoff `[handoff] keep_closed_days` after it was continued or closed, never one whose successor is still open, and an automatic draft (origin `auto`) that is still open and was never loaded `keep_closed_days` after it was drafted. `load` without a name leaves out open drafts nobody loaded within `max_age_days`; they still load by name. Handoffs are left out of `query` and of what the hooks inject unless `--type handoff` names them.

## `challenge` — flag a memory

```bash
engramdb challenge <id> --evidence <text> [--source-file <path>] [--against <other-id>] [--global]
```

Sets the memory's status to `Challenged` and records the evidence. Surface it later with `engramdb review --challenged-only`.

`--against` names the memory this one contradicts: a `proposed` `contradicts` link between the two is added, with the evidence as its note, for a reviewer to confirm, reject or resolve with `engramdb link … --winner` ([links.md](./links.md)). The link is separate from the challenge — `review`'s keep clears the challenge and leaves the link.

## `review` — interactive review

```bash
engramdb review [--challenged-only|--stale-only] [--stale-after-days [N]] [-t <type>] [--scope <text>] [--global]
```

Walks through memories one at a time and lets you keep, update, or delete each.

By default it lists flagged memories (challenged / needs-review). `--stale-after-days` adds the **recency trigger**: active memories not updated in more than `N` days are folded in too (a bare `--stale-after-days` uses the 90-day default). Every keep/update resets a memory's clock, so this surfaces knowledge nobody has revisited in a while for you to confirm or retire.

## `stats` — store statistics

```bash
engramdb stats [--all-projects] [--global] [--daemon]
engramdb stats --memory <ID>
engramdb stats --top <N> [--by fetched|injected|returned]
```

| Flag | What you see |
|------|---------------|
| (no flag) | Counts by type/scope/status for the current project. |
| `--all-projects` | Cross-project runtime telemetry breakdown. |
| `--global` | Stats for the global store. |
| `--daemon` | Embedding-daemon request metrics (see [daemon.md](./daemon.md)). |
| `--memory <ID>` | One memory's usage instead of store stats (a unique id prefix works). |
| `--top <N>` | Appends the N most-used memories (N ≥ 1), ordered by `--by` (default `fetched`). Not with `--daemon` or `--all-projects`. |

Without `--global` or `--daemon`, the output also has a **Hook calls** section: for each `engramdb hook <event>`, how many times it ran in this project, how many returned an error, the average, and the p50 / p95 / p99 wall time in milliseconds. When a hook ran both through the daemon and in its own process, a per-path breakdown follows (`daemon` / `in-process`); with one path, the path is named on the hook's line.

- **Where the data comes from.** Hooks the daemon runs are stored in the project's `hook_events` table (written every 60 s and when the daemon stops). Hooks that run in their own process append a line to `.engramdb/state/hook_stats.jsonl` (gitignored, machine-local), which the daemon, `gc` and the automatic maintenance pass move into `hook_events`. `stats` reads both, and counts nothing twice.
- **Window.** Counts, errors and averages cover the last `[stats].retention_days` (90 by default). Percentiles use the newest 10,000 calls per hook and path.
- **What the time measures.** For an in-process hook, from command start to handler return. For a daemon hook, the handler inside the daemon. Process start-up (about 6 ms on a release build) is not included in either.
- Set `[stats].enabled = false` to stop recording. In `--json` output the section is the `hooks` key.

**Per-memory usage.** Every memory keeps three read counts, reported side by side and never added together, because they measure different things:

- **returned** — it was in the answer to a `query` (CLI or MCP), or handed to the agent by the MCP `memory://context/<path>` resource or the `memory-session-start` prompt, with its rank and score;
- **injected** — a hook put it into an agent's context (only what fit the hook's character budget);
- **fetched** — someone opened it by id (`get`, CLI or MCP).

Returned and injected also count distinct sessions. Writes are counted too (updates, challenges, and the last write of any kind, including create, resolve, verify, promote, merge and delete); `reindex` and `migrate` record nothing. `--memory` shows all of this plus the active days of the last 30; `--top` sorts by one signal and breaks ties with the others (a memory that was never read is left out; a deleted one is listed without a summary). `--memory` counts exactly; `--top` reads the per-memory rollup plus the not-yet-drained log, so it is cheap on a large store but its *session* counts are an upper bound. The JSON field names are `returned`, `injected`, `fetched`, `returned_sessions`, `injected_sessions`, `updated`, `challenged` and the `last_*_at` instants. In `--json` output they are the whole document (`--memory`) and the `top_used` key; the MCP `stats` tool takes `memory_id`, `top` and `by` and answers with `memory_usage` and `top_used`.

- **Where the data comes from.** The CLI, the MCP server and hooks in their own process append a line to `.engramdb/state/memory_events.jsonl` of the store that owns the memory — a group or global memory's events land in that store, not in the project that found it. Hooks the daemon runs are buffered and written every 60 s and when the daemon stops. The daemon, `gc` and the automatic maintenance pass move the log into the store's `memory_events` table and its `memory_usage` rollup, for the project and every group and global store it reads. `stats` reads table and log, and counts nothing twice.
- **Window.** Raw events are kept for `[stats].retention_days`; lifetime counts survive in the rollup after the events are pruned. The 30-day series reads raw events, so a shorter retention zeroes its oldest days.
- **Sessions.** A CLI `query` or `get` records the session in `CLAUDE_SESSION_ID` (or `MCP_SESSION_ID`) when set, the variables `task current` and the MCP server already use, and no session otherwise. Only events with a session count toward promoting a task-bound memory, so a query typed in a plain terminal does not re-confirm one.
- **What is lost.** A group store's log is drained by its subscribers' maintenance (or `gc` on the group itself); a query into a group nobody subscribed to writes a log that only rotation bounds. A line written by a newer engramdb, with a kind this version does not know, is kept and stored but not counted. A daemon killed with `SIGKILL` loses up to 60 s of buffered hook events; a hook whose daemon reply was lost records nothing; uninitialized directories and `[stats].enabled = false` record nothing. Counts are machine-local: they do not travel with a clone, and deleting a store's `db/` directory deletes them (since 0.11; before, `lancedb/`).

## `config` — show the settings in effect

```bash
engramdb config [--top-tags <N>] [--global]
```

Prints the values EngramDB is using for this store: content limits, retrieval
thresholds, which optional features are on (reranker, contradiction
detection, title strategy), the embedding provider and dimensions, and the
most-used tags. It reads; it changes nothing. To change a setting, edit
`.engramdb/config.toml` ([configuration.md](./configuration.md)).

| Flag | Meaning |
|------|---------|
| `--top-tags <N>` | How many tags to list, most used first. Default 20. |
| `--global` | Show the global store's settings. |

## `doctor` — health check

```bash
engramdb doctor [store|validate] [--fix] [--yes] [--global]
```

Without a subcommand: full environment diagnostics (paths, embedding backend, daemon, model files, store consistency).

| Flag / subcommand | Description |
|-------------------|-------------|
| `store` | Fast project-scoped check (index vs disk only). Use it as a CI/script smoke test. |
| `validate` | Load each downloaded model and run a test inference to confirm it works. |
| `--fix` | Offer to fix detected issues (reindex, download the embedding model, prune the registry, re-key a project whose ID drifted, init). Prompts on a terminal; in non-interactive contexts pair with `--yes`, which is also what lets the epistemic checks flag memories for review. Exits on the post-fix state; declining every fix, or finding none, still exits on the checks. Without `--yes` off a terminal it only lists the fixes and exits 0. |
| `--yes` | Apply fixes without prompting (use with `--fix`; required to fix in non-TTY contexts). |
| `--global` | Check the global cross-project store instead of the current project. |

`doctor` exits non-zero when any check fails (see [Exit codes](#exit-codes)).

Two store checks concern memory files and links. A memory file whose hidden `<!-- engramdb -->` block does not parse — typically an unresolved merge conflict — is listed by name under the store check: such a file is refused by `get`/`update` rather than read with its hidden fields silently reset, and `reindex` keeps its existing row, vectors and edges (and warns, naming it) instead of dropping it — resolve the conflict by hand, then reindex. **Memory edges** (shown only once the store has links) warns about dangling links (into a deleted memory), about a committed memory that names a personal one, about a memory that is still open although another one supersedes it (two devices changed them between two syncs, or you reopened it), and about an edges table out of step with the files (rebuilt by `reindex`); none of these changes the exit code.

## `gc` — garbage collect

```bash
engramdb gc [--confirm] [--threshold <N>] [--global]
```

Default is dry-run. Add `--confirm` to actually delete. `--threshold` overrides the config-driven default (`thresholds.gc`).

## `compress` — list compression candidates

```bash
engramdb compress [--scope <text>] [--threshold <0..1>] [--global]
```

Reports candidates only. The actual merge happens via the MCP `compress_apply` tool (it needs an agent to write the summary).

## `reindex` — rebuild vectors and index

```bash
engramdb reindex [--embeddings-only | --index-only] [--force] [--incremental] [--dry-run] [--global]
engramdb reindex --discard-index [--index-only] [--global]
engramdb reindex --archive-only
```

| Flag | What runs |
|------|-----------|
| (no flag) | Rebuild the index rows and embed every memory whose vectors are not current. |
| `--embeddings-only` | Re-embed only. |
| `--index-only` | Rebuild the index without re-embedding. |
| `--dry-run` | Change nothing; report what a rebuild would fix. Names the memories whose file changed since it was indexed, whose vectors no longer match their text, and which are not indexed or not embedded at all. `--index-only` is ignored here: it narrows what a *rebuild* touches, not what the report may look at. |
| `--force` | Re-embed every memory, including ones whose vectors are provably current. The repair-grade rebuild — see below. |
| `--incremental` | Rebuild only the index rows whose file changed. Opt-in; 56–72% faster on an unchanged store — see below. |
| `--discard-index` | Move the index file aside **without reading it** (it stays beside the new one as `data.mdb.damaged`, or `data.mdb.damaged-2` when that name is taken), then rebuild the rows and embed every memory again. For an index so damaged that every command, a plain `reindex` too, ends with `Bus error`, `Aborted` or `Segmentation fault`. Refused while another process has the index open. Skips the automatic maintenance pass, which would read the file. |
| `--archive-only` | Rebuild the **conversation** search rows from the stored transcript copies — the copies, not the live transcripts, even where Claude Code still has one. Touches no memory; see [`harvest search`](#harvest--mine-past-claude-code-sessions). Curated summaries are preserved — they are the one thing a rebuild cannot recreate. This is also the remediation when `[embeddings].dimensions` changed under an existing conversation index: the table's vector width is fixed at creation, so it is recreated at the new width (carrying the summaries across) before the rows are rebuilt. The same holds after a switch to another embedding model of the same width (`all-minilm-l12` → `all-minilm-l6`): the table records the model its vectors came from, `harvest search` refuses a table written by another model and names this command, a machine-wide search skips (and names) such a project, and this command recreates the table. Rejected alongside any other flag, `--global` included: conversation rows live in the **root project's** index, which has no global-store counterpart. |

Flags that cannot be combined: `--embeddings-only` with `--index-only`;
`--force` with `--dry-run`; `--incremental` with `--dry-run` or
`--embeddings-only`; `--discard-index` with `--dry-run`, `--embeddings-only`
or `--incremental`; `--archive-only` with any other flag.

### Reused embeddings, and when to override

A reindex re-embeds only what it has to. Each memory's vectors are stored with
a digest of everything that determines them — the chunk texts, the model id,
the vector width, the composition and the chunk window — so a memory whose
digest still matches would embed to byte-identical vectors and is left alone:

```
Done. Rebuilt index with 900 entries.
Embedded 3 memories.
Reused 897 up-to-date embeddings (pass --force to re-embed everything).
```

The metadata rows are always rebuilt; only the embedding step is skipped. Any
change that would alter the vectors also alters the digest, so switching
models, retuning `[embeddings].max_tokens`, flipping `metadata_vector`, or
editing a memory all re-embed on their own without anyone having to remember
to force it. A `[embeddings].dimensions` change is stronger still: the chunks
table is recreated and nothing is skipped.

Reach for `--force` when the vectors may be wrong in a way the digest cannot
see — a chunk row damaged by something other than EngramDB, or a suspected bug
in the embedding path. `engramdb doctor --fix` and `engramdb projects repair`
always force, because a repair that trusts the stamp it is repairing is not a
repair.

### `--incremental`

`--incremental` rebuilds only the index rows whose file changed since it was
indexed, reusing the rest:

```
Done. Rebuilt index with 2000 entries.
Reused 2000 unchanged index rows.
```

Measured on this repo's benchmark
(`cargo run --release --example reindex_incremental_bench`), rebuilding a store
where nothing has changed:

| memories | full | `--incremental` | saved |
|---------:|-----:|----------------:|------:|
| 100 | 14.1 ms | 6.3 ms | 56% |
| 500 | 77.5 ms | 21.8 ms | 72% |
| 2000 | 314.5 ms | 134.7 ms | 57% |

Those are best-case figures — a steady state where every row is reused. The
saving scales down with the proportion of files that actually changed, and it
can never reach 100%: deciding whether a file changed means reading and hashing
it, so both paths enumerate, read, hash and deduplicate every file identically.
What `--incremental` removes is the frontmatter parse, the keyword-stem
derivation and the row write.

It stays opt-in rather than becoming the default because the plain rebuild is
the simpler thing to reason about and reindex is not usually on a hot path.
Reach for it on large, mostly-static stores. Both produce the same index, which
a test asserts directly by rebuilding the same store each way and comparing
every row.

Three things it deliberately does not do:

- **It never skips enumeration or deduplication.** Reindex resolves two files
  claiming one memory id by keeping the newer and deleting the loser; skipping
  the walk would leave stale files on disk indefinitely.
- **It falls back to a full rebuild** when the store's schema version or
  keyword-normalizer stamp is behind this binary's. Those mean the row
  *derivation* changed even where the bytes did not, so an unchanged file is
  exactly the case that needs rebuilding.
- **It is not exposed over MCP.** The flag is a performance trade on a specific
  store, not a semantic choice an agent should be making remotely.

`--force` implies a full row rebuild and overrides this.

### Checking currency without rebuilding

`--dry-run` is the exact, unbudgeted currency check, and the only surface that
reports stale **vectors**:

```bash
engramdb reindex --dry-run                  # human summary, ids named
engramdb --format json reindex --dry-run    # one JSON document for scripts
```

Two different kinds of staleness, both invisible to the counts:

- **Changed since indexing** — the `.md` file no longer hashes to what its
  index row was built from. Queries match the old summary and the old keyword
  stems. `engramdb doctor` reports this too.
- **Vectors out of date** — the file and its row agree, but the text, the
  embedding model or the chunk width has changed since the vectors were
  written, so semantic search is scoring against a stale representation.
  `doctor` cannot report this: computing the expected digest needs a live
  embedding provider, and no `doctor` path builds one.

Memories with no vectors yet are reported as **not embedded**, never as stale —
`add` returns before its background embedding finishes, so a memory created
moments ago is not a fault. Rows written before EngramDB recorded content
digests are counted separately and do not make a store non-current; a reindex
backfills them.

The cheap version of the same question runs automatically on every
`query` / `list` / `get`, at the tier `[index].staleness_check` selects — see
[configuration.md](./configuration.md).

## `migrate` / `rollback` — memory format migrations

```bash
engramdb migrate [--dry-run] [--global]
engramdb rollback [--target-version <N>] [--dry-run] [-y|--yes] [--global]
```

Move memory files between format versions. `--target-version` defaults to `1`. `rollback` rewrites every memory file, so it asks first; `--yes` skips the question, and without a terminal it is required. Both exit non-zero when the store is missing or when any per-file error occurred, so they can gate scripts (see [Exit codes](#exit-codes)).

## `serve` — start the MCP server

```bash
engramdb serve                                  # stdio, one agent session
engramdb serve --listen[=<addr>[,<addr>...]]    # network server
```

Without `--listen`, `serve` speaks MCP over stdio for one agent session. This is what Claude Code uses; the plugin's `mcpServers` entry runs `engramdb serve --dir .`.

With `--listen`, `serve` runs a long-lived network MCP server for every store on the machine. `--dir` does not choose a project there. Only the flag turns network mode on. The addresses come from the first of these that is set:

1. the flag's value: `--listen 127.0.0.1:7443`, `--listen=a,b`, or `--listen` repeated;
2. the `ENGRAMDB_SERVER_LISTEN` environment variable (comma-separated), for a bare `--listen`;
3. `listen = [...]` under `[server]` in the global config file, for a bare `--listen`.

A bare `--listen` with none of them set is an error. An address is one of:

| Form | Example | Binds |
|---|---|---|
| IP and port | `127.0.0.1:7443`, `[::1]:7443`, `0.0.0.0:7443`, `[::]:7443` | that address |
| IP alone | `0.0.0.0`, `::1`, `[::1]` | that address on `[server] default_port` (7443; `ENGRAMDB_SERVER_DEFAULT_PORT`) |
| Interface name | `tailscale0`, `tailscale0:7443` | every IP address of the interface (Unix only) |
| Host name | `localhost:7443` | every address the name resolves to |

Names are resolved once, when the server starts. If an interface gets a new address later, restart the server. Every listed address binds, `0.0.0.0` and `[::]` included. An IPv6 address accepts IPv6 only, so list `0.0.0.0` and `[::]` both to accept both families. An unspecified address already covers every address of its family on that port, so `0.0.0.0:7443` together with `100.101.2.3:7443` fails with an error that names the overlap. Once startup has finished, the server prints one line with its addresses. Ctrl-C or SIGTERM stops it after in-flight embeddings finish (bounded) and usage statistics are written.

The server answers on these routes:

| Route | Purpose |
|---|---|
| `/mcp` | The MCP endpoint for every project. A tool call with no `project` writes to the **global** store. `query` and `get` with no `project` read every store: `query` names each result's `store`, and `get` finds a memory by id in any store. |
| `/mcp/p/<project>` | The same endpoint with `<project>` as the default for a tool call with no `project`. |
| `GET /healthz` | `200` while the process runs. |
| `GET /readyz` | `503` with `{"status":"starting",...}` while the server opens (and migrates) every store at start, then `200` with `{"status":"ready","stores":N,"failed":[...]}`, where `failed` lists the stores that did not open (or did not open within 2 minutes). |

A `project` (in a tool call or in `/mcp/p/<project>`) can be a project id, its git remote URL, the name of its directory (for a project the server hosts without a checkout, the directory name a synced device recorded), `global`, or `group:<name>`. A path on the server is refused, because the client's paths mean nothing on the server. An unknown name is an error that lists close matches. A `query` on `/mcp` with no `project` searches at most `server.fan_in_max_stores` stores (the global store first, then the stores changed most recently). It reports how many stores it searched, how many it skipped, and which ones it could not read.

The MCP client can send an `X-EngramDB-Session` header (or the standard `Mcp-Session-Id`). Its value is the session id that usage events record. A call with neither header records no session, so repeated calls do not count as separate sessions for promotion; `task_current` needs one of the headers.

The server loads the models itself, once for every store, and unloads one after `[daemon] idle_timeout_secs` unused. At most `server.max_concurrent_ingests` new or changed memories are embedded at once. Each store's housekeeping runs on a timer, because a server has no CLI commands or hooks to start it: a full pass (health check, event drain, compaction, promotion, consolidation, conversation indexing) after the store's own `[maintenance] interval_secs`, a compaction check between passes, and the registry cleanup on the global store's interval. `[maintenance] enabled = false` in a project's config turns its timer off.

**The server has no authentication of its own.** Anyone who can reach a listen address can read, change and delete your memories. Bind only addresses that nobody else reaches (loopback, a tailnet address), or put an authenticating proxy in front of it.

The server refuses two kinds of request with `403`:

- a request whose `Host` header is not `localhost`, `127.0.0.1`, `::1`, a host name given to `--listen` or `--allowed-host` (`server.allowed_hosts`), or a bound IP address (for `0.0.0.0` or `[::]`, any address of this machine's interfaces). This blocks DNS-rebinding attacks. A reverse proxy that forwards the client's `Host` unchanged must either rewrite it to the address it connects to, or the name must be listed with `--allowed-host`;
- a request that carries an `Origin` header not listed in `server.allowed_origins` (`--allowed-origin`). Browsers always send one on a cross-site request, so a web page you visit cannot read or change your memories. MCP clients such as Claude Code send no `Origin` header and are not affected. A browser-based MCP client therefore cannot connect to this server.

`--transport sse [--port <N>]` is deprecated and will be removed in the next release. It is the same as `--listen 127.0.0.1:<N>` (`<N>` defaults to `3100`) and prints a warning. The alias keeps the local security profile and refuses the network-server flags below. `--listen` cannot be combined with `--transport` or `--port`.

**Security switches under `--listen`.** The network server runs under the server security profile. An unset `[security] allow_cross_project_writes` or `allow_all_projects_harvest` means allow there, because the server's single user reaches every project through it; set the switch to `false` (or pass `--allow-cross-project-writes=false`) to close it. `allow_custom_model_repos` stays off unless you turn it on. The global settings load strictly: an invalid `ENGRAMDB_*` variable or config value stops the server at start.

**Network-server settings.** These flags set the `[server]` and `[security]` settings of the network server (`serve --listen`). Each also has a key in the global config file and an `ENGRAMDB_*` variable; a flag wins over both. See the [Global settings reference](./configuration.md#global-settings-reference). Giving any of them to a stdio `serve` (no `--listen`) is an error, so none is ignored silently.

| Flag | Setting |
|---|---|
| `--default-port <PORT>` | `server.default_port` (default `7443`): the port of a listen address that names none. |
| `--allowed-host <NAME>` | `server.allowed_hosts`: a host name accepted besides loopback names and the bound addresses, such as the proxy's public name. Repeatable, or comma-separated. |
| `--allowed-origin <ORIGIN>` | `server.allowed_origins`: a browser origin let through, written as scheme, host and port (`http://localhost:5173`). An origin without a port matches that host on any port today; a later rmcp release will match only the default port of its scheme, so give the port. Repeatable, or comma-separated. |
| `--max-body-bytes <BYTES>` | `server.max_body_bytes` (default 16 MiB). |
| `--max-sync-body-bytes <BYTES>` | `server.max_sync_body_bytes` (default 64 MiB): the largest body of a sync push (`/sync/v1`). |
| `--max-blob-bytes <BYTES>` | `server.max_blob_bytes` (default 64 MiB): the largest transcript copy a device uploads (`PUT /sync/v1/blobs/…`). |
| `--mcp-session-keep-alive-secs <SECS>` | `server.mcp_session_keep_alive_secs` (default `1800`): how long an idle MCP session (2025 protocol) stays open. |
| `--max-concurrent-ingests <N>` | `server.max_concurrent_ingests` (default `2`): how many memories are embedded at once. |
| `--fan-in-max-stores <N>` | `server.fan_in_max_stores` (default `1000`): the most stores one all-projects query searches. |
| `--index-row-cache[=BOOL]` | `server.index_row_cache` (default `true`): keep each store's parsed index rows in memory between queries, rebuilt after any write. Same results either way. |
| `--vector-cache[=BOOL]` | `server.vector_cache` (default `true`): keep each store's chunk vectors in memory for the vector search, same results as the index's own search. Costs about 400 bytes per chunk (384 dimensions); turn it off on a server short of memory. |
| `--heap-trim-interval-secs <SECS>` | `server.heap_trim_interval_secs` (default `10`): seconds between returns of freed heap memory to the OS (glibc `malloc_trim`), after caches unused for 10 minutes are dropped; `0` turns it off. |
| `--keep-all-transcripts[=BOOL]` | `server.keep_all_transcripts` (default `true`): keep every transcript copy devices upload. With `false`, each project's maintenance pass applies its own `[harvest] archive_retention_days` and `archive_max_bytes`, as SessionEnd does on a device; copies a memory cites are kept. |
| `--local-daemon[=BOOL]` | `server.local_daemon` (default `false`): also serve the daemon socket, so `engramdb` commands and hooks on this host use the server's models (and the server runs their hooks) instead of starting a daemon of their own. Only useful when the server runs as your own user: the socket admits only its own uid. When a daemon already serves the socket, it keeps serving and the server warns. |
| `--allow-cross-project-writes[=BOOL]` | `security.allow_cross_project_writes` (default on the server `true`). |
| `--allow-all-projects-harvest[=BOOL]` | `security.allow_all_projects_harvest` (default on the server `true`). |
| `--allow-custom-model-repos[=BOOL]` | `security.allow_custom_model_repos` (default `false`). |

A bare boolean flag means `true`; `=false` (or `0`, `no`, `off`) turns it off.

## `health` — is a network server ready

```bash
engramdb health                         # asks 127.0.0.1:7443
engramdb health --host 10.0.0.5 --port 8443
```

Sends `GET /readyz` to a server started with `serve --listen` and exits `0`
when it answers `200` (it prints `ready`), `1` otherwise: no connection, a
`503` while the server is still opening its stores, or an answer that is not
HTTP. It reads no config file, registry or store. The Docker image's
`HEALTHCHECK` runs it, so the image needs no shell or HTTP client.

| Flag | Meaning |
|------|---------|
| `--host <HOST>` | Host name or IP address of the server (default `127.0.0.1`). |
| `--port <PORT>` | Port of the server. Default: `ENGRAMDB_HEALTH_PORT`, else `7443`. |
| `--timeout-secs <SECS>` | Seconds to wait for the connection and for the answer (default `5`). |

## `dashboard` — local web dashboard

```bash
engramdb dashboard [--port <N>] [--bind <addr>] [--no-open] [--assets-dir <dir>] [--allow-writes[=BOOL]] [--public-origin <url>]
```

`--port`, `--bind`, `--allow-writes` and `--public-origin` can also come from the global config file's `[dashboard]` section or from `ENGRAMDB_DASHBOARD_PORT`, `ENGRAMDB_DASHBOARD_BIND`, `ENGRAMDB_DASHBOARD_ALLOW_WRITES` and `ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN`; a flag wins (see the [Global settings reference](./configuration.md#global-settings-reference)). An invalid variable stops the command with an error that names it.

Serves a read-only (unless `--allow-writes`) web view of every store on this machine and opens it in your browser, printing only the bare address (no token). With `--no-open` it launches nothing and prints the sign-in URL (with the token) instead; if the browser cannot be launched, it prints the sign-in URL as a fallback. The project of the directory you ran it in is selected. See [dashboard.md](./dashboard.md).

| Flag | Meaning |
|---|---|
| `--port <N>` | Port to listen on. Default `7341`, or a free port when that one is taken; `0` asks for any free port. An explicit port that is taken is an error. |
| `--bind <addr>` | Address to listen on (default `127.0.0.1`). Any other address prints a warning: the dashboard is then reachable from the network, unencrypted, guarded only by the URL's token. |
| `--no-open` | Print the sign-in URL (with its token), do not launch a browser. Without it the token is never printed unless the launch fails. |
| `--assets-dir <dir>` | Serve the web files from `<dir>` (e.g. `crates/engram-dashboard/web`) instead of the copy built into the binary, uncached, so a frontend edit needs only a reload. |
| `--allow-writes[=BOOL]` | Allow the dashboard's one write: confirming or rejecting *proposed* relations between memories ([reviewing proposed relations](./dashboard.md#reviewing-proposed-relations)). Without it the review buttons are disabled and the server answers such a request with `403`. `--allow-writes=false` keeps the dashboard read-only even when the config file or `ENGRAMDB_DASHBOARD_ALLOW_WRITES` turns writes on. |
| `--public-origin <url>` | The origin a reverse proxy serves the dashboard at, such as `https://dash.example.com`: `http` or `https`, a host, an optional port, no path. The dashboard then also answers requests for that host (with its port, or the scheme's default port), accepts exactly that `Origin` on a review, and the printed sign-in URL starts with it. A launched browser still opens the local address. `localhost` and loopback addresses are refused, since the dashboard already answers to them. See [behind a reverse proxy](./dashboard.md#behind-a-reverse-proxy). |

The URL carries a token that is new on every run, after `#` (`http://127.0.0.1:7341/#token=…`), so it is never sent to a server. The page keeps it for its tab, removes it from the address bar, and sends it as `Authorization: Bearer` on every `/api` request; one without it is refused with `401`. The page's own static files need no token. Unless `--no-open` is given, the browser is opened through a private temporary file, so the token never appears on a command line. With `--format json` the command prints `{"address", "address_url", "opened_browser", "current_project", "allow_writes", "public_origin"}` (`public_origin` is `null` when not set; `address_url` is always the local address, and `url` is on the public origin when one is set) once, plus `"url"` (the sign-in URL with the token) only when it would be printed in text mode — with `--no-open` or after a failed launch — and keeps serving.

## `daemon` — shared embedding daemon

```bash
engramdb daemon run     [--socket <path>] [--idle-timeout <secs>] [<[remote]/[sync] flags>]
engramdb daemon status  [--socket <path>]
engramdb daemon stop    [--socket <path>]
engramdb daemon restart [--socket <path>] [--idle-timeout <secs>]
```

Normally auto-spawned by MCP. See [daemon.md](./daemon.md). While a server is
attached, `daemon run` also runs the background sync (see
[`remote` / `sync`](#remote--sync--replicate-with-a-self-hosted-server)).

## `setup` — Claude Code integration

```bash
engramdb setup [--global] [--no-plugin] [--dry-run]
```

| Flag | Effect |
|------|--------|
| (none) | Writes `<project>/.claude/settings.json` (hooks, permissions), `<project>/.mcp.json` (MCP entry), and `ENGRAM.md` + `CLAUDE.md` in `<project>/.claude/`. |
| `--global` | Writes `~/.claude/settings.json`, `~/.claude.json` (MCP entry), and `ENGRAM.md` + `CLAUDE.md` in `~/.claude/`. First tries `claude plugin marketplace add egeapak/engramdb` + `claude plugin install engram@engramdb`; when that fails (or Claude Code does not list the plugin afterwards), writes the hooks and the MCP entry itself. |
| `--no-plugin` | Global only. Does not try the plugin; writes the hooks and the MCP entry directly. |
| `--dry-run` | Prints what would change, and writes nothing. |

When the plugin is already installed and enabled for this scope, `setup` writes only the plugin's permission entries, `ENGRAM.md` and `CLAUDE.md`. `setup` does not create a store; run `engramdb init` for that. Details: [claude-code.md](./claude-code.md#option-b-engramdb-setup-no-plugin).

## `hook` — hook handlers

```bash
engramdb hook pre-tool-use                            # PreToolUse for Read/Write/Edit
engramdb hook session-start [--min-criticality <0..1>] # SessionStart, default 0.6
engramdb hook user-prompt-submit                      # UserPromptSubmit: prompt-relevant memories
engramdb hook post-tool-use                           # PostToolUse for Write/Edit/MultiEdit (watch-path warnings) and Bash; also PostToolUseFailure for Bash (the retry prompt)
engramdb hook session-end                             # SessionEnd: housekeeping + transcript copy, no output
engramdb hook pre-compact                             # PreCompact: instructions for the compaction summary
engramdb hook stop                                    # Stop: asks once per session to save a handoff (never in the daemon)
```

`--harness <id>` before the event reads and prints another harness's hook
protocol: `engramdb hook --harness antigravity session-start`. It also takes
the project directory from the event when `--dir` is not given. The Antigravity
CLI plugin uses it.

Invoked by the harness, not manually. See [claude-code.md](./claude-code.md#how-the-hooks-behave) for what each hook does.

## `projects` — registry management

```bash
engramdb projects info                          # current project info (default)
engramdb projects list [--group auto|always|none]  # all registered projects as a tree
engramdb projects discover [PATH] [--yes] [--dry-run]  # adopt unregistered projects
engramdb projects repair [-f] [--no-index]      # re-key a project whose ID drifted
engramdb projects stats                         # cross-project aggregate stats
engramdb projects delete <project_id> [-f] [--cascade] [--purge]
engramdb projects link <child_id> --parent <parent_id>
engramdb projects unlink <project_id>
engramdb projects forget-checkout <path> [-y]   # a clone that is gone for good
engramdb projects alias <from_id> <to_id>          # one project, two ids (sync server)
engramdb projects prune [-f]
```

`projects forget-checkout` is for a clone of this repository that you deleted
from a folder that looks like an unmounted drive (under `/mnt`, `/media` or
`/Volumes`). Clones share one index, and EngramDB cannot tell that clone from
one on a drive you will plug in again, so `reindex` removes no memory and
`harvest ledger prune` can refuse to run. Both messages name the command. It
removes the record only, no file. From then on the transcript copies that only
that clone's memories cite can be deleted, and `reindex` drops the memories
only it had from the index. When the index does not hold all its memories, the
next session end can already delete those copies, so the command asks first
(`--yes` answers it; required with `--json`). Do not use it for a drive that is
only unplugged. A path that
is not recorded, or a clone that can be read, is refused.

`projects alias` is for a project that has two ids on two machines (a
folder with no git remote gets an id from its path). It needs sync on for
the global store (`engramdb remote attach`). The sync server merges what it
holds of `<from_id>` into `<to_id>` once, then serves `<from_id>` from
`<to_id>`, so every machine sees one memory set; no local file moves, and
the network server resolves `<from_id>` to `<to_id>`. An alias cannot be
removed, `<to_id>` may not itself be an alias, and a project that others
are aliases of cannot become one.

`projects list` renders a directory tree: projects are grouped under
filesystem-folder headers and worktree sub-projects nest under their real
parent (marked `↳`). `--group` sets the grouping for one run, overriding the
`[cli].project_list_grouping` config default:

- `auto` (default) — a folder header only for directories with two or more
  projects; a lone project renders inline on a full-path line.
- `always` — a header above every folder; project rows show just the basename.
- `none` — a flat list of full-path rows, no headers.

Worktree nesting and path sorting apply in every mode. `--json` output is
unaffected by `--group`: it stays a flat array carrying `parent_project_id`.

`projects delete` removes a *registration* and reclaims the data directory
behind it. It keeps that directory whole whenever it still holds anything with no other
copy — personal memories, transcript copies, or curated conversation
summaries — unless `--purge` is passed — a project ID derived from a git remote is
shared by every clone of that remote on the machine, and the registry records
only one of them, so deleting one checkout's registration can otherwise destroy
another checkout's only copy. `--purge` is the explicit "I mean it"; without
`-f` the prompt spells out which of the two you are about to do.

`--force` is required in JSON mode (the command never prompts there), and it
emits one object: `{deleted, project_id, project_path, purge,
global_data_removed, retained_irreplaceable[], failed_to_reclaim[],
cascaded_ids[]}`. `failed_to_reclaim` holds `{project_id, error}` objects for
directories the command tried to remove and could not — an unlink failure is
reported as a failure, never folded in with the directories kept on purpose. Refusing to act
— a project with sub-projects and no `--cascade` — exits non-zero rather than
reporting a delete that did not happen.

`projects prune` drops registry entries whose project directory is gone and
reclaims data directories no registration answers to. It never deletes what has no
other copy: a data directory holding `personal/memories/*.md`,
`transcripts/*.jsonl.zst`, or a harvest index (`db/conversations`, or a
0.10 store's `lancedb/conversations.lance`) is left
whole, index included — it is being kept precisely because something unregistered may still
be using it, and wiping that copy's index would leave a healthy project silently
unsearchable. Those directories are
listed as `retained_irreplaceable` (in JSON and in the human summary) so a clean
run is not mistaken for "everything was reclaimed". The same rule applies to the
unattended maintenance pass, which runs prune for you.

`--force` is required in JSON mode whether or not there is anything to prune —
JSON is machine-consumed and never prompts, so the contract depends on the flags
alone. The one emitted object carries `stale_removed`, `stale_ids[]`,
`orphans_removed`, `orphan_ids[]`, `hierarchy_cleared[]`,
`retained_irreplaceable[]`, and `failed_to_reclaim[]`, at their zero values when
nothing was pruned.

`failed_to_reclaim[]` holds `{project_id, error}` objects for directories prune
tried to remove and could not — a permission problem, a busy mount, an
immutable file. These are **not** retention: nothing chose to keep them, and
`doctor` will go on counting them as reclaimable, because in principle they
are. Prune still exits 0, because the rest of the sweep did its job; the
failures are named so the cause can be cleared.

### `projects discover`

Walks a directory tree for `.engramdb/` projects the registry doesn't know
about and offers to register and index each one. Useful after cloning a repo
that carries its memories, restoring from a backup, or losing `registry.json` —
those projects exist on disk but are invisible to `projects list`, `projects
stats`, and every cross-project surface until they are registered.

| Flag | Behavior |
| --- | --- |
| `PATH` | Directory to scan. Defaults to the project directory this invocation resolved to — note that inside a linked git worktree that is the **main** checkout, not the cwd. |
| `--max-depth <N>` | Maximum depth to descend below the scan root (default 6). The summary says when a subtree was cut off. |
| `--hidden` | Also descend into dot-directories. |
| `--follow-symlinks` | Follow directory symlinks (the walk visits each canonical path once either way). |
| `-y`, `--yes` | Register everything found without prompting. Required in JSON mode unless `--dry-run` is passed (JSON is machine-consumed, so the command never prompts). |
| `--dry-run` | Report what would be registered without registering anything. (The usual automatic maintenance pass still runs, as it does for every command.) |
| `--no-index` | Register only. Memories stay unsearchable until you run `engramdb reindex`. |

Without `--yes` you are asked once per project, so a scratch clone can be
declined while a real checkout is adopted. Accepting registers the project
(idempotent — an existing `manifest.toml` / `config.toml` is never overwritten)
and rebuilds its index from the on-disk `.md` files, with an indicatif progress
bar over the batch.

Directories that can't hold a project root are never descended into
(`node_modules`, `target`, `.git`, `vendor`, `dist`, `build`, virtualenvs, …),
and engramdb's own global/group stores are never offered. Three kinds of project
are reported but never registered — as a warning in human output, and in the
`skipped[]` array in JSON:

- **Shared project ID** — the ID is already claimed by a different checkout
  that still exists, either in the registry or earlier in the same scan. Two
  clones of one git remote hash to the same ID and would share a single index.
- **Linked git worktree** — worktrees are sub-projects, not roots: engramdb
  routes their memory operations to the main checkout automatically. Adopting
  one would create a second owner of the same memory files. A worktree already
  linked as a sub-project (the steady state) reports as registered, not here.
- **Stale project ID** — the path *is* registered, but under an ID it no
  longer hashes to. Adopting would leave two registry entries for one path; the
  fix is `projects repair` (below).

Exit status is non-zero if any project failed to register; the report is still
emitted first, so you can see which ones. Directories that can't be read
(permissions, dead mounts) are skipped and counted, and the summary says so —
"no unregistered projects found" after a partial scan is not the same claim as
"there are none".

JSON mode emits exactly one of two objects, both carrying `root`,
`scanned_dirs`, `depth_limited`, `dry_run`, and `skipped[]`
(each `{path, project_id, reason, owner}` where `reason` is
`shared_project_id`, `git_worktree`, or `stale_project_id`; `owner` is the
conflicting checkout for the first two and `null` for the third, which carries
`registered_id` — the stale ID — instead).

- `--dry-run` adds `candidates[]` (each `{path, project_id, memory_count}`) and
  `already_registered[]`.
- A real run adds `unreadable_dirs`, `no_index`, `found_unregistered`,
  `registered[]` (each
  `{path, project_id, indexed, embedded, warnings[]}`), `declined[]`, and
  `errors[]` (each `{path, error}`).

Arrays are empty rather than absent when nothing was found or everything was
declined, so the shape never varies with the outcome. Under `--no-index`,
`indexed` and `embedded` are `null` — "not rebuilt", as distinct from `0`,
which means the rebuild ran and found nothing.

### `projects repair`

Re-keys a project whose ID drifted out from under its registry entry.

`compute_project_id` hashes the git remote when there is one and falls back to
the path when there isn't, so running `engramdb init` **before**
`git remote add origin …` permanently changes the project's ID. The registry
keeps the old one; every live operation uses the new one. The symptoms are all
silent — memories vanish from `list`/`query` (the live ID's index is empty even
though the `.md` files are untouched), group subscriptions detach, and personal
memories become invisible.

```bash
engramdb projects repair            # show the blast radius, then confirm
engramdb projects repair -f         # skip the prompt (required in JSON mode)
engramdb projects repair --no-index # re-key only; run `engramdb reindex` later
```

It migrates the registry entry in place — preserving group subscriptions and
worktree parent links, which a re-registration would silently drop — carries
the personal memories over to the live data directory, re-points any
sub-projects at the new ID, and rebuilds the index. Running it on a consistent
project is a no-op, so it is safe to re-run.

A project that drifted more than once (`init` → add a remote → change the
remote) has several stale IDs. Every one of them is collapsed into a single
entry, and every one's personal memories are carried across — the directory you
were writing into just before the last drift is not the first stale ID.

It **never deletes anything**: personal memories are *copied* to the live data
directory and the old one is left in place. An unregistered sibling clone of the
same remote shares that directory and is structurally invisible to the registry,
so no check can prove it is yours alone. `projects prune` leaves that directory alone
entirely for as long as it holds personal memories, transcript copies or
conversation summaries — it is kept whole, index included. Files that can't
be read or parsed — on either side — are left alone and counted in
`personal_skipped`; that includes a live file carrying the same memory ID that
this binary can't parse, which is never replaced by an older copy.

It refuses outright when a registry row at **another path** already holds the
live ID (two rows sharing one ID resolve to whichever comes first, so the repair
would report success while the symptom persisted). Run inside a *linked* git
worktree it repairs the main checkout, not the worktree — every project command
resolves to the main root first, and a worktree is registered as a sub-project
rather than re-keyed. The op-level worktree refusal only fires for a worktree
that has not been linked, where no resolution happened. A
sibling clone still answering to the *old* ID is fine: that is the normal state
for two clones of one remote, and nothing here writes to or deletes the shared
directory.

JSON mode emits one object: `{"repaired": false, "reason": "nothing_to_repair"}`
when the registration is consistent, otherwise `{repaired, path, old_id,
old_ids[], new_id, personal_migrated, personal_superseded, personal_skipped,
removed_duplicate_entry, reparented_children[], old_data_dir, old_data_dirs[],
no_index, indexed, embedded, warnings[], index_error}`. `--force` is required in JSON mode
regardless of whether this project is drifted. If the re-key succeeds but the
index rebuild fails, the document is still emitted (with `index_error` set) and
the command then exits non-zero — retrying `repair` would report nothing to do,
so run `engramdb reindex`.

`engramdb doctor` reports the same condition as a `Project identity` warning,
and `doctor --fix` offers this repair.

See [projects-and-worktrees.md](./projects-and-worktrees.md).

## `groups` — memory shared by a set of projects

```bash
engramdb groups create <name>
engramdb groups subscribe <name> [-y|--yes]
engramdb groups unsubscribe <name> [-y|--yes]
engramdb groups list
engramdb groups members <name>
```

A group is a named memory store on this machine that several projects share.
It sits between one project's store and the global store. A project that
subscribes to a group sees the group's memories in its own queries, and may
write to the group.

| Subcommand | What it does |
|------------|--------------|
| `create <name>` | Creates the group store and prints its group id. Safe to repeat. |
| `subscribe <name>` | Subscribes the current project. Creates the group if needed. Shows how many memories the group holds and which projects share it, then asks to confirm. |
| `unsubscribe <name>` | Unsubscribes the current project. Shows how many memories the project will stop seeing, then asks to confirm. The group's memories are kept. Not an error if the project was not subscribed. |

`subscribe` and `unsubscribe` ask before they change anything. Without a
terminal (a script, an agent) they need `--yes`; without it they change nothing
and exit 1.

| `list` | Lists every group and marks the ones this project subscribes to. |
| `members <name>` | Lists the projects subscribed to the group and the group's memory count. |

`--yes` skips the confirmation. It is required with `--json` / `--format json`,
because JSON mode never prompts.

A group name is trimmed and lowercased, so `Backend Family` and
`backend family` are the same group. The group id is `__g_` followed by twelve
hex digits. Subscriptions are stored in the registry (`registry.json`). The
group's memories are stored under the global data directory, not in any
repository, so a group is local to this machine. In a git worktree the
subscription belongs to the main checkout's project.

### Reading and writing a group

| Command | Flag | Effect |
|---------|------|--------|
| `add` | `--group <name>` | Write the memory to the group store instead of the project. Repository-relative file scope is removed, because paths differ between projects. Cannot be combined with `--global`. |
| `add` | `--audience <id,id,…>` | With `--group` or `--global` only: show this memory only to the listed project ids or group ids. Without it, every subscriber sees the memory. Ignored (with a warning) on a project memory. |
| `query` | `--group <name>` | Query only that group store. Not needed for normal use: subscribed groups are already part of a project query. Cannot be combined with `--global`. |
| `update` | `--group <name>` | Update a memory that lives in the group store. Cannot be combined with `--global`. |
| `update` | `--audience <id,id,…>` | Replace the audience of a group or global memory. |
| `update` | `--clear-audience` | Remove the audience, so every subscriber sees the memory. Wins over `--audience`. |

`--audience` narrows which projects a memory is shown to when group and global
results are merged into a project's query. It is not access control: a direct
query of the shared store (`query --group <name>`, `query --global`) still
returns the memory.

Only `add`, `query` and `update` take `--group`. `link … --store group:<name>`
names a group as the far end of a link.

## `remote` / `sync` — replicate with a self-hosted server

```bash
engramdb remote attach <url> [--headers-file <path>] [--no-sync]
engramdb remote detach
engramdb sync
engramdb sync status
engramdb sync attach-project <id>
engramdb sync verify
engramdb sync backup --out <dir>
engramdb sync restore --from <dir> [--until <time>] [--rewrite-checkouts]
```

A device replicates its memories with a server that runs
`engramdb serve --listen` (see [`serve`](#serve--start-the-mcp-server)).

| Command | What it does |
|---------|--------------|
| `remote attach <url>` | Checks that the server answers, writes `[remote] url` (and `headers_file`) to the global config, then runs the first sync. Every memory this device already has is pushed, and the server's memories are pulled. With `[sync] transcripts = true` (the default) the transcript copies the SessionEnd hook keeps (whole conversations, verbatim) are uploaded too, and the server keeps them; set `[sync] transcripts = false` in the global config first to keep them on this machine. `--no-sync` writes the settings only. |
| `remote detach` | Removes `[remote] url` (`headers_file` stays). Sync stops; every memory stays on this device. While `ENGRAMDB_REMOTE_URL` is set, it still names the server; the command warns. |
| `sync` | One push and pull with the server, in the foreground. Exits 1 when a store fails. |
| `sync status` | Per store: local changes not sent yet, the last server sequence pulled, when this device last pushed and pulled, and the memories that are live in sync but have no file in this checkout (up to 10 by name). Reads the local op logs only; no network. |
| `sync attach-project <id>` | Replicates a project that has no checkout on this machine. The project's memories go to `hosted/<id>` in the data directory, and `engramdb --dir <data dir>/hosted/<id> …` opens them. Fails when the server does not hold the project. |
| `sync verify` | Syncs, then compares each store with the server's copy, memory by memory. Exits 1 when a store differs; the output names the memories. A store whose server copy changed during the check is reported as "not compared": run it again. |
| `sync backup --out <dir>` | Copies every store on this machine into a new directory: memory files, op logs, harvest ledgers, transcript copies, uploaded blobs, the usage, hook and conversation tables, the registry, the global config and each checkout's `.engramdb/`. Each store is copied under its write lock, so it can run while the server runs. The search index, a server's numbered feed and lock files are left out. The backup holds the device id: restore it only onto the machine it came from or a replacement. Fails when the directory is not empty. |
| `sync restore --from <dir>` | Restores a backup into an empty data and config directory (it refuses a machine that already has stores, a registry or any file of the backup, before it writes anything; a `config.toml` that exists is kept). A checkout's `.engramdb/` is written back only into a checkout that is there and has none; one that has its own is not rewound or reindexed, unless you pass `--rewrite-checkouts` (for a machine that replaces the old one). A restore that stops partway leaves a partial copy: empty the data directory and delete the registry, then run it again. Then rebuilds every store's index from the memory files. A backup made by 0.11 or later holds the memory vectors, so nothing is embedded again. A 0.10 backup (LanceDB tables) is refused: restore it with 0.11, open every store there once, then take a new backup there. A restored server starts a new feed, so every device takes a full copy from it on its next sync and pushes back the changes the restored server lacks; a change only the server had is lost. `--until <time>` (RFC 3339) rewinds each store's memories to that time: the time must not be after the backup was taken nor before the last compaction of the backup's op logs, or the restore refuses before writing anything. Only memories are rewound, and devices then follow the server's rewound state instead of pushing back. See [server.md](./server.md#back-up). |

The stores a device replicates are the global store, every group in its
registry, and every registered project whose store is on this machine. A
memory is identified by its id on every device, so the same project in two
checkouts (the same git remote) is one store.

To pass a proxy in front of the server (for example Cloudflare Access), put
its headers in a file, one `Name: value` per line, with mode 0600, and give
it with `--headers-file`. The values never appear on the command line, in a
URL or in a log. Use `https`: the client warns when the headers would go
over plain `http` to another machine. The server URL cannot hold a user name
or password, and the client follows no redirect.

**Background sync.** While a server is attached, the shared daemon (see
[`daemon`](#daemon--shared-embedding-daemon)) syncs on its own: a full
sync when it starts and every `[remote] pull_interval_secs`, a pull when a
Claude Code session starts, and a push `[remote] push_debounce_ms` after any
`engramdb` process writes a memory. When sync is on and no daemon runs, the
SessionStart hook starts one. With `[remote] keep_daemon_for_sync`, the daemon
does not exit on idle while a server is attached. `sync` is still there for a
sync in the foreground.

`sync`, its subcommands and `daemon run` take every `[remote]` and `[sync]`
setting as a flag (`--url`, `--pull-interval-secs`, `--sync-kinds`, …); see
the [Global settings reference](./configuration.md#global-settings-reference).

Memories pulled from the server get their vectors in the background, like an
edit. `sync` waits up to two minutes for them before it exits.

When the server no longer has the ops this device last pulled (this device
was away longer than `[sync] keep_ops_days`, or the server was restored from
a backup), `sync` re-bootstraps the store from the server's snapshot. Changes
this device made and had not sent are kept and sent after it.

## `harvest` — mine past Claude Code sessions

```bash
engramdb harvest list [--since 7d] [-n N] [--include-harvested]
                      [--include-empty] [--all-projects] [--exclude-session ID]
engramdb harvest show <session_id> [--max-chars N] [--include-thinking]
                      [--include-sidechains] [--no-tools] [--all-projects]
engramdb harvest mark <session_id> [[--memory <id>]... | --defer] [--note <text>]
                      [--all-projects] [--summary "<text>"]
engramdb harvest index [<session_id> | --all] [--force]
engramdb harvest search <query> [-n N] [--since 30d] [--all-projects]
engramdb harvest summary <session_id> [<text> | --editor | --from-file <path>]
engramdb harvest reset <session_id>
engramdb harvest ledger list [--decision harvested|skipped|deferred|unreviewed]
                             [--stage collected|indexed|compressed] [--with-archive]
engramdb harvest ledger show <session_id>
engramdb harvest ledger export <session_id> [-o <path>]
engramdb harvest ledger rm <session_id> [--archive-only] [--unpin] [--force]
engramdb harvest ledger prune [--older-than 90d] [--max-bytes N] [--apply]
```

Reads the session logs coding harnesses keep and presents them for review:

| Harness | Id | Where its logs are |
|---|---|---|
| Claude Code | `claude-code` | `~/.claude/projects/` (`CLAUDE_CONFIG_DIR` moves it) |
| Antigravity CLI (`agy`) | `antigravity` | `~/.gemini/antigravity-cli/` (`ENGRAMDB_ANTIGRAVITY_DIR` points EngramDB elsewhere) |
| pi | `pi` | `~/.pi/agent/sessions/` (`PI_CODING_AGENT_DIR` or `PI_CODING_AGENT_SESSION_DIR` moves it) |

A session of a harness other than Claude Code shows its id. This command only *presents* sessions — it never writes a memory.
The `/engram:harvest` slash command drives it and does the saving.

**Scope.** `list` and `show` cover the **root** of the current project's
hierarchy and every project registered under it — so running from a git
worktree also covers the main checkout and the sibling worktrees, not just
this one. A worktree files its transcripts under its own path but shares the
main checkout's memory store, so its sessions are harvested alongside the main
ones. Attribution uses the working directory the harness recorded, never a
directory name — that name is a lossy encoding of the path and can collide.
The Antigravity CLI records it only in its summary database, so without that
file its sessions show up with `--all-projects` alone. `--all-projects` ignores scoping entirely.

**Digests, not raw transcripts.** `show` prints a budgeted digest: prompts
and assistant prose verbatim, each tool call as a single line with its
target and success/failure, results as a one-line preview. A raw transcript
is ~99% tool payload, so digesting is what makes review affordable — a
1.2 MB transcript renders to ~63 KB, and a 2.9 MB one to ~60 KB — the
default budget is a ceiling against a pathological session, not a routine
constraint. When content had
to be dropped to fit, the header says `partial digest` and names what went;
raise `--max-chars` to see more. One entry there does *not* respond to a larger
budget: a single event is capped at 1,500 characters before the budget is even
consulted, so one pasted stack trace cannot cost a whole session its slot. The
digest reports those separately as `N long events each cut to 1500 chars`
(`capped_events` in `--json`); `harvest ledger export` is the route to the full
text.

A second entry is beyond any budget's reach: a single JSONL record larger than
4 MiB — in practice a pasted screenshot, which Claude Code embeds as base64 —
is dropped by the parser before the digest is assembled. The header reports
`N records over 4 MiB dropped by the parser` (`skipped_records` in `--json`)
and the turn counts printed above it are then lower bounds, since the dropped
records never became turns. Re-running with a larger `--max-chars` returns the
identical text; `harvest ledger export` is again the only route to the
original.

Session ids accept unique prefixes. `--json` (or any non-TTY invocation)
emits the structured event list alongside the rendered markdown.

**Searching past conversations.** `harvest search` answers "did we ever
discuss X" and "why did the build break in July" over the conversations that
have been indexed.

Indexing rides the throttled maintenance pass, which runs at most once per
`[maintenance] interval_secs` (**21600**, six hours). Two things become due: a
session a human settled with `mark`, at once, and a session **nobody** reviewed,
once it is older than `[harvest] index_after_hours` (**24**). That second
trigger is the point — if search only found what you had already read, it would
only find what you no longer need. One pass embeds at most
`[harvest] index_batch` (**25**) conversations, newest first, so a machine with
years of history fills in over successive passes.

**The pass only indexes where an embedding provider is already loaded, which
means the MCP server** — running the CLI does not build one, and its maintenance
pass skips indexing entirely (the same way it skips consolidation). So on a
machine that has never run `engramdb serve`, nothing is indexed until you ask:
`harvest index <session_id>` or `harvest index --all` does it by hand, and is
the only route on a CLI-only setup. `[harvest] index = false` turns the
automatic pass off altogether.

Each conversation gets two vectors. `digest_vec` is always present and is
embedded from the deterministic, code-generated reduction of the session:
prompts and assistant prose, plus every **failed** tool call and its error
text, with successful tool calls dropped because they dilute the vector.
`summary_vec` is present only once someone has written a curated summary
(`harvest summary`, or `mark --summary`). Both are queried and the better score
wins, with an exact tie broken toward the summary — a human wrote it, so a
match there is higher precision. Editing a summary re-embeds only the summary;
the digest vector is untouched.

Search returns session ids and metadata, not conversation text — pass an id to
`harvest show` to read one. A hit marked `partial` is a session whose tail was
never embedded (the indexed text is budgeted to what the embedding model can
actually read), so a *miss* against it is not evidence the topic was absent.
`--since` narrows the candidates *before* the nearest-neighbour cut rather than
trimming its output, so a window still returns its best `-n` matches however
many older conversations rank above them. A session with no recorded end time
is excluded by `--since`, the same rule `harvest list` applies: it cannot be
shown to fall inside the window.

`harvest index` is idempotent: each row records the checksum of the exact text
behind its vector, so re-running costs one hash and no embedding call.
`--force` re-embeds anyway. `reindex --archive-only` rebuilds every row from
the stored transcript copies — the payoff of keeping those copies verbatim, and
the reason the digest vector is never derived from an agent's prose: an
agent-authored summary is not regenerable by code, so it is stored and
separately embedded but never what recall depends on. A rebuild preserves it.

**The ledger.** `mark` records that a session was reviewed so it is not
offered again, and *must* be used even when a session yielded nothing —
a zero-yield session leaves no other trace, so without a mark it is re-read
on every future harvest. `reset` clears the review. When the session has an
transcript copy the entry is **kept** and set back to `unreviewed` rather
than deleted: that entry is the only route to the copy, so removing it would
strand the file — unreachable by `harvest show`, `ledger export` and
`ledger list` alike, while still counting against the copies' size budget. With no
copy behind it the entry is removed outright, and the session is offered
again only while Claude Code still holds the live transcript; the success
message says which of the two happened. To delete an entry *and* its transcript copy,
use `harvest ledger rm`. The ledger lives in
`.engramdb/state/harvest_ledger.jsonl` under the root project, shared by
all its worktrees and by any sub-project linked to it with
`engramdb projects link` — the same root the transcript copies are keyed by, since
those projects are offered each other's sessions and prune each other's
transcript copies. A ledger found at a sub-project's own path (written before it was
linked) is appended to the root's the next time a harvest command runs there,
and the old file is kept alongside as `harvest_ledger.jsonl.adopted`. Moving
it aside is what commits the adoption, so a sub-project directory that cannot
be written to adopts nothing (with a warning naming the path) rather than
re-appending the same entries on every command — which would undo a
`harvest reset` each time. An adoption cut short (a full disk) leaves
`harvest_ledger.jsonl.adopting`; the next harvest command finishes it.

**The ledger is an append-only log.** Every state change is one JSON line, and
a line records only the fields that change — so the SessionEnd hook writing
where a transcript ended up cannot disturb a decision you recorded, and vice
versa, without either side reading the file first. Reading folds the lines
together in clock order (a hybrid logical clock, so a write made after a read wins even if the wall clock is behind), last write wins. A partial line left by a crash
costs that line and nothing else. The file is also only ever read and written
as a **plain file** in plain folders: if `harvest_ledger.jsonl` is a symlink, a named pipe or
anything else, or `.engramdb/state` is itself a symlink — which a repository you cloned can arrange, since `.engramdb/`
is meant to be committed — every read folds as empty and every write is
refused, each with a warning naming the path. Nothing is deleted for you;
remove the planted path and the ledger works again. The file is rewritten from scratch once it
holds more than **four** lines per live entry, which is what drops entries that
have been removed or aged out.

Upgrading from an earlier version converts `harvested_sessions.json` the first
time any harvest command runs, and keeps the original next to it as
`harvested_sessions.json.migrated`. No review decision is lost; a record the
converter cannot read is skipped with a warning naming the session, and the
original file is your copy of it.

Entries are dropped once they are **365 days** old — a fixed window, with no
config knob — but only ones that hold no transcript copy; an entry naming a
transcript copy is exempt however old it is, because it is the only route to that
file. So a `skipped` session with no copy behind it is eventually forgotten,
and is offered once more if Claude Code somehow still holds the live
transcript. The transcript copy (on by default) is what makes a review permanent.

Each entry carries two independent fields. A **decision** — what you concluded:
`harvested` (memories saved), `skipped` (reviewed and passed over), `deferred`
(a human looked at it and postponed the call — `--defer` records this), or
`unreviewed` (nobody has looked at it yet). The last is written for every
session the SessionEnd hook collects, so it is by far the most common; keeping
it out of `deferred` is what makes a real deferral findable. Neither settles a
session, so both keep appearing in `harvest list`.

And a **stage** — where the conversation's bytes are: `collected` (a transcript
is reachable), `indexed` (a search row exists for it), or `compressed`. The two
never move each other: a session can be `indexed` while `skipped`, or
`compressed` while `deferred`. `harvest ledger list --stage <stage>` filters on
it, alongside `--decision`. An entry that reaches `compressed` is dropped from
the ledger on the next read, on the premise that something else carries it from
then on. Conversation search now ships, but its row is not that something: it
holds the session's first prompt, curated summary and vectors — not the
decision, the memory ids or the note. Dropping an entry therefore still destroys
its review record, so **nothing in this version writes `compressed`**; the stage
exists only so the format does not have to change later. If something else ever
writes it, the drain says so loudly in the log, naming every session it dropped.

**Transcript copies.** With `[harvest] archive = true` (the default; the flags
and config keys still say `archive`), the SessionEnd hook keeps a compressed
copy of each ending session's transcript so it can still be read later.
`harvest show <id>` falls back to the copy automatically
once the live transcript is gone — but a pruned session no longer appears in
`harvest list`, which reads live transcripts only, so find it with
`harvest ledger list` first. This matters because Claude Code prunes its own
transcripts: copying at *harvest* time would protect nothing, since you
necessarily still hold the file then.

Transcript copies live at `<global_data_dir>/projects/<root_id>/transcripts/` —
deliberately **not** under `.engramdb/`, which is repo-adjacent and gets
committed. Transcripts routinely contain environment variables echoed by
commands and keys pasted into chat; committing them to a shared repository
would be a serious leak.

Real transcripts compress about 4.5x (less than one might assume — most of a
transcript is high-entropy tool output), so a typical session lands around
650 KB. `archive_retention_days` (365) and `archive_max_bytes` (2 GiB, with
oldest-first eviction) bound the total; `harvest ledger prune` reclaims space
on demand and, like `gc` and `compress`, is a dry run until `--apply`. These
budgets are what expire a transcript copy: the ledger's own entry-retention window
never does, because an entry is the only route to the file it names, so a
session whose copy is still held keeps its record however old it is. That
exemption is checked against the copies' directory rather than against what the
entry claims — an entry naming a file that `projects delete --cascade`, a
restored backup, or an eviction on another machine took away loses the
reference, and with it the exemption, on the next harvest command.
`harvest ledger rm` deletes one — it confirms first, since once Claude Code has pruned its own transcript the stored copy is the only one left; `--force` skips the prompt and is **required** under `--format json`, which never prompts. `harvest ledger export` restores one, verifying it against the SHA-256
recorded when it was written.

A conversation lives in **three** places, and `harvest ledger rm <id>` (without
`--archive-only`) removes all three: the ledger entry, the transcript copy,
and the conversation **search row** — which stores the session's first prompt
and its curated summary verbatim, so leaving it would keep the conversation
findable by `harvest search` after you were told the only copy was gone, with
nothing left for `harvest show` to open. `--archive-only` deliberately keeps the
search row, because it retracts nothing: it reclaims bytes while the review
record stands, and dropping the row would destroy a curated summary that no
rebuild can recreate. A session that is searchable but no longer readable is an
ordinary state either way — it is what any indexed session becomes once Claude
Code prunes its transcript and no copy was taken.

**Provenance and pinning.** `harvest mark <session> --memory <id>` records the
session on each named memory as the conversation it was extracted from, so a
memory that is later challenged resolves back to what was actually said
(`harvest show <session>`). The agent does nothing extra for this — `mark` is
already the one call that names both halves. The link is stored in the memory
file itself, so it is committed and travels with a clone; `engramdb get <id>
--format json` shows it as `source_sessions`.

A cited conversation's transcript copy is **pinned**: neither
`archive_retention_days` nor `archive_max_bytes` evicts it, and neither does
the unattended SessionEnd sweep. The budget is measured over the *unpinned*
copies only — counting pinned bytes toward the cap would quietly evict every
unpinned copy to make room for files it is not allowed to touch. Pinned bytes
beyond the budget are therefore reported rather than enforced, by
`harvest ledger prune` and by `doctor`.

Releasing a pin is deliberate: `harvest ledger rm <id>` refuses to delete a
cited copy and names the memories citing it. `--unpin` is the decision to
delete it anyway; `--force` only skips the prompt, so a scripted cleanup can
never strand a memory's evidence by accident. Once the copy is gone the memory
keeps its citation and `doctor` reports it as **evidence expired** — the same
thing that happens naturally when a copy reaches the end of its retention
window. Nothing is broken and nothing needs repairing; the claim still holds,
it just can no longer be traced back.

`doctor` reports up to four harvest facts under **Project → Harvest**, none of
which affects the exit code: sessions due for indexing and ledger lines against
live entries (compaction is opportunistic, so a long log is normal) are always
shown; expired evidence and pinned bytes appear only when there is any. The
whole subsection is omitted for a project that has never harvested.

## `train` — fine-tune local `.engw` models with LoRA

```bash
engramdb train <subcommand> [args...]
engramdb train prepare --out <dir> [--all-projects|--project <path-or-id>...|--source <path>] [--include-personal] [--include-groups] [--val-ratio <r>]
engramdb train embed  --base <model.engw> --tokenizer <tokenizer.json> --train <train.jsonl> --out <adapter.engl|model.engw> [--val <val.jsonl>] [--activate [--force-activate]] [--rank <N>] [--config <train.toml>]
engramdb train rerank --base <model.engw> --tokenizer <tokenizer.json> --train <train.jsonl> --out <adapter.engl|model.engw> [--val <val.jsonl>] [--activate [--force-activate]] [--rank <N>] [--config <train.toml>]
engramdb train nli    --base <model.engw> --tokenizer <tokenizer.json> --train <train.jsonl> --out <adapter.engl|model.engw> [--activate] [--rank <N>] [--config <train.toml>]
engramdb train status [--json]
engramdb train activate <embed|rerank|nli> <version>
engramdb train rollback <embed|rerank|nli> [--to-stock|--version <version>]
```

Delegates verbatim to the optional standalone `engram-train` binary so `engramdb` stays lightweight and Burn-free while exposing local LoRA fine-tuning under a single CLI. All training runs locally on CPU and writes standalone `.engl` LoRA adapter files (applied at load time on top of a deduplicated base `.engw` model) outside the repository so adapters can be reverted or scaled cleanly.

**Binary lookup order:**

1. `ENGRAM_TRAIN_BIN` environment variable (if set and non-empty).
2. Sibling `engram-train` executable next to `engramdb`.
3. `engram-train` on `PATH`.

Install `engram-train` from the release assets (`engram-train-*`) or build it from source with `cargo build --release -p engram-train`. `prepare` reads the memory files of each store in place. It leaves out handoffs, memories of a type it does not know, invalidated memories, and git worktrees of a project it already reads, and prints a warning for each file it cannot read: a damaged memory file (an unclosed frontmatter or metadata block, a merge conflict), a link, or a file over 64 MiB. A project whose `.engramdb` or `.engramdb/memories` is a link is skipped with a warning too. Files it writes are readable by you only (mode 0600). Commands that change the model manifest wait for each other.

Run `engramdb train --help` for the full set of training flags and `--config` options.

**Using an activated model.** `activate` (and `--activate`) records the version in `<data dir>/models/custom/manifest.toml` (`ENGRAMDB_CUSTOM_MODELS_DIR` overrides the directory). `engramdb` reads that manifest on every model lookup and, for each role with an active version that verifies, uses it instead of the built-in model:

- `rerank` replaces `[rerank].model` whenever reranking is enabled.
- `nli` replaces `[nli].model` whenever NLI is enabled (and the configured model passes the `[security]` model policy).
- `embed` replaces the local embedding model when the project's embeddings run on the local engine (`backend = "burn"`, or `auto` with a local model) and the trained model's width equals `[embeddings].dimensions`. An Ollama provider is never replaced. The custom model has its own id (`engw/custom/<base>@<first 8 hex digits of the .engw SHA-256>[+<adapter digits>]`), recorded as the store's embedding fingerprint, so after an activation or a rollback `doctor` reports the model change until `engramdb reindex --embeddings-only` re-embeds the store. Vectors of the two models are never compared silently. The reindex is per store: run it in each project, and `engramdb reindex --embeddings-only --global` for the global store. Group stores have no reindex command of their own; until their vectors are re-embedded, `doctor` reports the model drift and the cross-store rerank pass equalizes their scores.

A running daemon or MCP session sees an activation or rollback on its next request (the model is cached under the custom id, so the newly active one loads and the old one is unloaded when idle); no restart is needed. A version that does not verify (SHA-256 mismatch, missing or symlinked file, marked `rejected`, wrong width, failed smoke check) is skipped with a warning and the built-in model is used. A failure the same files would repeat (digest mismatch, unparseable weights, failed smoke check) is recorded (`<data dir>/models/custom/load-failed/<role>`), so every process, `doctor` included, treats the role as built-in from then on; replacing the files or any manifest rewrite (activating the version again) clears the record. A file-system error (a file that could not be opened or read) is not recorded: the next lookup tries again. The custom models run on the pure-Rust `engram-infer` engine; the `custom-models` build feature (on by default) compiles this in.

## `completions` — shell completions

```bash
engramdb completions <bash|zsh|fish|powershell|elvish>
```

Emits the completion script on stdout.
