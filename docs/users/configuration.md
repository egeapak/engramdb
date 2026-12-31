# Configuration

EngramDB reads per-project config from `<project>/.engramdb/config.toml`. Each section is optional — omit any section to take its defaults — and a section you write may be partial: every field you leave out keeps its default (`[embeddings].dimensions` defaults to the width of the `provider` you name). One exception remains: a weight sub-table you write (`[retrieval.scoring.with_query]` and its siblings) requires `relevance`, because the weights must sum to 1 and a default for the missing ones would break that sum. The full schema below lists every field.

Six sections are the exception: `[daemon]`, `[security]`, `[server]`, `[remote]`, `[sync]` and `[dashboard]` are read only from the **global** config file, `<global config dir>/config.toml` (Linux: `~/.config/engramdb/config.toml`; macOS: `~/Library/Application Support/engramdb/config.toml`; `$ENGRAMDB_CONFIG_DIR/config.toml` when that variable is set). The daemon is one process shared by every project, so its settings cannot come from a project. `[security]` decides what a project's agent may do outside that project, and a project config is committed with the repository, so a cloned repository must not be able to grant itself anything. `[server]`, `[remote]`, `[sync]` and `[dashboard]` belong to the network server, replication and the dashboard, which serve every project of the user. The global file holds only these six sections; a missing file means the defaults. Every key in them can also be set by an `ENGRAMDB_*` environment variable, and most by a flag: see [Global settings reference](#global-settings-reference). A project config that still has one of these sections loads, but EngramDB ignores the keys, warns once naming each one, and `engramdb doctor` reports them. A `[security]` key set to `true` in a project config grants nothing. See [daemon.md](./daemon.md#configuration) and [`[security]`](#security) below.

## Override precedence

| Layer | Source |
|-------|--------|
| Built-in defaults | `crates/engram-types/src/config.rs` |
| `config.toml` | `<project>/.engramdb/config.toml` — every section except the six global ones |
| Global `config.toml` | `<global config dir>/config.toml` — `[daemon]`, `[security]`, `[server]`, `[remote]`, `[sync]` and `[dashboard]` only |
| Environment | See [Environment variables](#environment-variables) and [Global settings reference](#global-settings-reference) |
| CLI flag | `--embedding-backend`, `--socket`, etc. |

Higher rows lose to lower rows: a flag wins over an environment variable, which wins over the config file, which wins over the default.

## Full schema

Every field with its default. All sections go in `<project>/.engramdb/config.toml`, except the six global sections (`[daemon]`, `[security]`, `[server]`, `[remote]`, `[sync]`, `[dashboard]`), which go in the global config file:

```toml
[retrieval]
relevance_threshold = 0.45     # minimum score to return (rank mode: after the reranker)
rank_fallback = 3              # rank mode: weak matches returned, marked, when nothing clears it
max_results = 10
include_expired = false        # set true to surface decayed memories
expand_links = 0               # default for query --expand-links: one-hop neighbours added (0 = off, max 20)
expand_links_decay = 0.5       # an added neighbour scores hit score x this, in (0, 1]

[retrieval.scoring.with_query]
semantic = 0.55
relevance = 0.45

[retrieval.scoring.with_keyword]
keyword = 0.45
semantic = 0.30
relevance = 0.25

[retrieval.scoring.scope_only]
relevance = 1.0                # semantic = none

[retrieval.scoring.degraded]
relevance = 1.0                # fallback when embeddings unavailable

[retrieval.scoring]
trust_multiplier_floor = 0.5   # ceiling on how much low-trust memories are suppressed
challenge_penalty = { fact = 0.15, observation = 0.20, decision = 0.05 }
                               # per-epistemic-class subtraction for challenged memories;
                               # a scalar (challenge_penalty = 0.10) is the legacy flat
                               # form, still accepted and applied to every class
depth_decay_base = 0.82        # base for exponential scope-depth decay
depth_decay_floor = 0.3        # minimum scope score regardless of depth
scope_multiplier_floor = 0.5   # neutral base for logical-only scope context
contradicts_penalty = 0.0      # subtracted for a confirmed contradiction with a live memory (0 = off)
supports_boost = 0.0           # x(1 + b*min(n,3)) for n live confirmed supporters (0 = off, max 0.1)
usage_weight = 0.0             # usage boost weight (0 = off, max 0.2); see below

[retrieval.scoring.situation]
floor = 0.6                    # multiplier floor; 1.0 disables situation weighting

[retrieval.scoring.situation.session_start]
fact = 1.0
observation = 0.5
decision = 0.8

[retrieval.scoring.situation.file_edit]
fact = 0.7
observation = 0.7
decision = 1.0

[retrieval.scoring.situation.debugging]
fact = 0.6
observation = 1.0
decision = 0.7

[retrieval.scoring.situation.design_choice]
fact = 0.8
observation = 0.7
decision = 1.0

[search]
threshold = 0.2                # minimum keyword-search score in filter mode

[embeddings]
backend = "auto"               # "auto" | "burn" | "ollama" ("onnx" is accepted as "burn")
provider = "onnx"              # "onnx" / "all-minilm" (384d, tracks the default) | "all-minilm-l12" | "all-minilm-l6" (local, uint8) | "nomic-embed-text" (768d, Ollama) | "mxbai-embed-large" (1024d, Ollama)
# dimensions = 384             # omit to use the provider's width; a different value is reported
max_tokens = 256               # truncate inputs longer than this
reindex_on_model_change = "warn"   # "off" | "warn" | "auto" | "error"
metadata_vector = true         # embed "{title}. {summary}. tags: ..." as an extra vector per memory
                               # (toggling changes vector composition: run `engramdb reindex --embeddings-only`)
# pool_size = 2                # independent embedding sessions; omit to auto-size (cores/2) in daemon/MCP, 1 in one-shot CLI.
#                               # Each pooled session gets cores/pool_size threads, so the pool never oversubscribes the CPU.
#                               # The daemon shares one pool per embedding model between projects, sized to the largest
#                               # pool_size an open project asks for, rounded up to a power of two (3 -> 4) and capped at cores.

[trust_weights]
human = 1.0
agent = 0.85
inferred = 0.6
imported = 0.7

[thresholds]
gc = 0.05                      # score below this → eligible for gc
compress = 0.4                 # criticality below this → eligible for compression
                               # (default of `engramdb compress --threshold` and of
                               # the MCP `compress_candidates` tool's `threshold`)

[review]
recency_days = 90              # active memories not updated in > N days are suggested
                               # for review (recency trigger). Omit the field to keep
                               # the 90-day default; set to a large value to soften it.

[nli]
enabled = false
model = "Xenova/nli-deberta-v3-xsmall"
contradiction_threshold = 0.7
max_comparisons = 10
similarity_threshold = 0.3

[links]                        # automatic edge proposals (see links.md)
propose_contradictions = true  # NLI contradictions → proposed `contradicts` (needs [nli].enabled)
propose_similar = true         # embedding neighbours → proposed `related_to` / `duplicates`
related_threshold = 0.80       # similarity at or above → `related_to`
duplicate_threshold = 0.92     # at or above, and NLI found no contradiction → `duplicates` (>= related_threshold)
similar_candidates = 5         # neighbours considered per memory (max 50)
max_proposals_per_memory = 3   # unreviewed automatic proposals a memory may carry (max 32; 0 = off)

[handoff]                      # handoff memories: notes one session leaves for the next
visibility = "personal"        # or "shared" to commit them with the repository
max_age_days = 30              # an open handoff older than this is not loaded at session start, nor an unloaded draft by `load` without a name (0 = no limit)
keep_closed_days = 90          # gc deletes a continued or closed handoff, or an open never-loaded draft, after this many days (0 = keep)
max_loaded = 3                 # handoffs loaded at session start
digest_chars = 800             # characters the session-start digest may take
soft_max_lines = 300           # a longer handoff is warned
max_lines = 800                # a longer handoff is refused
nudge = true                   # the Stop hook asks for a handoff once per session…
nudge_min_edits = 5            # …after this many file edits (0 = not by edits)
nudge_min_minutes = 30         # …or this many minutes since the session started (0 = not by time)
auto_draft = true              # draft one from the transcript of a session that ended without one
save_phrases = ["wrap up", "hand off", "handoff", "end of session"]   # a prompt with one gets a save reminder
load_phrases = ["where were we", "pick up where", "what's next", "what is next"]  # …gets the digest once per session
# sections, required and never_trim list the `##` sections (default: the 12 sections
# of the handoff template, "What Was Worked On" required).

[rerank]
enabled = true
model = "jina-turbo-q"  # the only reranker since 0.10; any other name falls back to it with a warning
top_n = 10
weight = 0.5                   # 0.0 = ignore reranker, 1.0 = trust it fully

[stats]
enabled = true
histogram_capacity = 256
retention_days = 90            # prune events older than N days (default 90, max 3650)
flush_interval_secs = 60
followup_window_secs = 60
max_sessions_per_project = 10000

[maintenance]
enabled = true
interval_secs = 21600               # 6h throttle on the full housekeeping pass
compaction_fragment_threshold = 32  # no effect since 0.11 (LanceDB only)
compaction_min_interval_secs = 120  # no effect since 0.11 (LanceDB only)

# [daemon] and [security] go in the GLOBAL config file
# (<global config dir>/config.toml), never in a project config — see daemon.md.
[daemon]
enabled = true
idle_timeout_secs = 900        # 15 min idle → daemon exits
use_for_cli = true             # route model-needing CLI commands through a running daemon
# socket_path = "/run/user/1000/engramdb/daemon.sock"   # optional override; the folder must be yours, mode 0700

[security]                          # GLOBAL config file only. Unset = the process mode's default:
allow_cross_project_writes = false  # allow MCP tools to write to (or link) a different registered project (serve --listen: true)
allow_all_projects_harvest = false  # allow MCP harvest tools to read other projects' transcripts (serve --listen: true)
allow_custom_model_repos = false    # allow [nli].model to name a repository that is not built in (every mode: false)

# [server], [remote], [sync] and [dashboard]: GLOBAL config file only.
[server]                       # the network server, `engramdb serve --listen`
listen = []                    # addresses: "127.0.0.1:7443", "[::1]:7443", "tailscale0", "tailscale0:7443"
default_port = 7443            # for an address without a port
allowed_hosts = []             # host names accepted besides loopback and the bound addresses
allowed_origins = []           # browser origins let through
max_body_bytes = 16777216      # 16 MiB, MCP request body
max_sync_body_bytes = 67108864 # 64 MiB, sync push batch
max_blob_bytes = 67108864      # 64 MiB, compressed transcript blob
mcp_session_keep_alive_secs = 1800
max_concurrent_ingests = 2
fan_in_max_stores = 1000
index_row_cache = true         # keep parsed index rows in memory between queries
vector_cache = true            # keep chunk vectors in memory (~400 bytes per chunk)
heap_trim_interval_secs = 10   # return freed heap to the OS this often; 0 = off
keep_all_transcripts = true
local_daemon = false           # also bind the daemon socket

[remote]                       # the server this device replicates with
# url = "https://memory.example.com"   # sync is on when this is set
# headers_file = "/home/you/.config/engramdb/remote-headers"   # proxy credentials, mode 0600; a full path (`~` is not expanded)
pull_interval_secs = 60
push_debounce_ms = 1000
request_timeout_secs = 30
keep_daemon_for_sync = false

[sync]
# enabled = true               # default: on exactly when [remote] url is set
keep_ops_days = 30
segment_bytes = 4194304        # 4 MiB; at most 64 MiB
# device_label = "work-laptop" # default: the host name
shared = true                  # per store kind; all default true
personal = true                # a project store syncs only with both on (see below)
global = true
groups = true
transcripts = true
usage = true
hook_stats = true
ledger = true
summaries = true
# transcripts_fetch = "lazy"   # "lazy" | "eager"; default lazy on a device, eager on the server
# [sync.projects."0123456789abcdef"]   # config file only
# enabled = true
# shared = "replicate"                 # "replicate" | "git-only" (git-only: this project does not sync, see below)

[dashboard]
# public_origin = "https://dash.example.com"   # when behind a reverse proxy
bind = "127.0.0.1"
# port = 7341                  # default: 7341, or a free port when taken; 0 = any free port
allow_writes = false

[title]
strategy = "t5"                # "t5" (default) | "keyword" | "none"
# pool_size = 2                # T5 sessions to pool when strategy = "t5"; omit to auto-size (2, clamped to cores).
#                               # Shared between projects like the embedding pool: largest request, rounded up to a power of two.

[epistemic]
observation_review_days = 90        # observations unverified for longer than this get a
                                    # "re-verify or delete" doctor suggestion
observation_half_life_days = 90     # default decay half-life applied when an
                                    # observation-class memory gets no explicit decay
observation_decay_floor = 0.2       # floor for that default observation decay
demote_on_session_end = false       # SessionEnd hook demotes the session's task-scoped memories
promotion_min_sessions = 3          # distinct later sessions retrieving a task-bound decision
                                    # before promotion is suggested
auto_promote = false                # maintenance auto-promotes instead of suggesting
consolidation_min_sources = 3       # min mutually-consistent observations to merge into a fact
consolidation_similarity = 0.85     # pairwise embedding similarity for consolidation clusters
auto_consolidate = false            # maintenance auto-consolidates instead of suggesting
invalidated_retention_days = 180    # days before gc may purge invalidated memories; 0 = keep forever

[hooks]
prompt_context_budget = 3000        # char budget for UserPromptSubmit / PreToolUse hook injection
preview_chars = 1000                # chars of each memory's body shown under its summary
                                    # (top entry gets 2.5x); 0 = summaries only
# class_order = ["decision", "fact", "observation"]
                                    # optional uniform epistemic-class ordering for hook
                                    # injection; unset = per-situation defaults
situation_classifier = true         # UserPromptSubmit: embedding-based situation (running
                                    # daemon, else in-process); false = keyword tables
previous_message_chars = 300        # UserPromptSubmit: tail of the agent's previous message
                                    # searched to fill free slots; 0 = off

[mcp]
always_load = ["query", "get", "create", "update", "challenge"]
                                    # tools Claude Code keeps loaded instead of deferring
                                    # behind ToolSearch; [] defers every tool

[content]
summary_max_chars = 200             # max length (chars) of a memory summary on create/update/resolve

[cli]
project_list_grouping = "auto"      # projects-list layout: auto | always | none

[harvest]
digest_budget = 200000              # char budget for one `harvest show`; 0 = unlimited
include_thinking = false            # include assistant reasoning blocks in digests
include_sidechains = false          # include subagent turns in digests
archive = true                      # keep a copy of each session's transcript at SessionEnd
archive_retention_days = 365        # drop copies older than this (1–3650); 3650 ≈ keep until the size cap
archive_max_bytes = 2147483648      # 2 GiB total, oldest-first eviction; 0 = no size limit
archive_max_transcript_bytes = 16777216  # skip a transcript larger than this; 0 = no limit
index = true                        # build the `harvest search` conversation index during maintenance
index_after_hours = 24              # index a session nobody reviewed once it is this old
index_batch = 25                    # most conversations one automatic pass will embed

[index]
staleness_check = "size"            # index-currency tier on every read: counts | size | content
staleness_max_bytes = 8388608       # 8 MiB budget for the "content" tier's hashing
```

## Notes on selected sections

- **Retired keys.** `[scope_proximity]` (all four keys), `[logical_bonus]` (all three keys), `[thresholds].needs_review` and `[search].semantic_weight` change nothing. No code ever read them. EngramDB still accepts them so that old config files load, also when a section sets only some of its keys. When your config sets one, EngramDB warns once per file, naming each key, and `engramdb doctor` reports them as a warning under "Config file". Delete them from your config to stop the warning. To tune scope scoring, use `[retrieval.scoring]` `depth_decay_base`, `depth_decay_floor` and `scope_multiplier_floor`.

- **`[thresholds]`** — `gc` is the default of `engramdb gc --threshold`. `compress` is the default criticality threshold of `engramdb compress` and of the MCP `compress_candidates` tool; an explicit `--threshold` / `threshold` wins. Before this release `compress` was read by nothing and the threshold was always 0.4, which is still the default.

- **`[retrieval.scoring]`** — composite formula: `score = base * scope_multiplier * trust_multiplier * situation_multiplier - challenge_penalty`, clamped to `[0, 1]`. `base` comes from whichever weight set applies (`with_query` / `with_keyword` / `scope_only` / `degraded`). The scope multiplier is the depth-decayed `path` match plus a logical bonus (≤ 0.3) when a `path` is supplied; with only `logical` context it is `scope_multiplier_floor + bonus` for related memories (bare floor for unscoped memories, 0 for unrelated ones); 1.0 (neutral) when no scope context is given. The situation multiplier is 1.0 (neutral) when the query carries no situation.
- **`challenge_penalty`** — per-epistemic-class by default: a contradicted observation is cheap to re-measure (0.20, suppressed hardest), a contradicted fact is probably stale (0.15), a contested decision must remain visible together with its dispute (0.05, mildest). The legacy scalar form (`challenge_penalty = 0.10`) still parses and applies flat to every class. All values must be in `[0, 1]`.
- **`[retrieval.scoring.situation]`** — situation-conditioned class weighting, applied as a post-multiplier when a query (or hook) declares a situation (`session_start`, `file_edit`, `debugging`, `design_choice`): `multiplier = floor + (1 - floor) * profile[situation][class]`. Each profile value is in `[0, 1]`; with the default `floor = 0.6` a class can be down-weighted at most 40%. Set `floor = 1.0` to disable situation weighting entirely. Defaults per situation: session start favors facts, file edits favor decisions, debugging favors observations, design choices favor decisions.
- **`[epistemic]`** — lifecycle knobs for epistemic classes. `observation_review_days` drives a `doctor` suggestion to re-verify (or delete) old unverified observations. `observation_half_life_days` / `observation_decay_floor` set the default decay for observation-class memories that don't specify one. `promotion_min_sessions` + `auto_promote` control when a task-scoped decision retrieved across distinct later sessions is promoted to project-wide (suggest by default, apply when `auto_promote = true`). `consolidation_min_sources` + `consolidation_similarity` + `auto_consolidate` control merging clusters of near-duplicate observations into a derived fact. When a project syncs to a server, only the server applies `auto_promote` and `auto_consolidate`; a device's maintenance only suggests, so two devices never consolidate the same cluster into two facts. The server reads them from its own copy of the project's config (`hosted/<id>/.engramdb/config.toml` in its data directory), not from the devices' config, so set them there. `invalidated_retention_days` (default **180**, `0` = keep forever) is how long invalidated memories stay on disk before `gc` may purge them; until then they are also exempt from low-score GC. `demote_on_session_end = true` makes the SessionEnd hook demote the session's declared task's memories (same effect as `engramdb task complete`).
- **`[hooks]`** — rendering knobs for the Claude Code hooks. `prompt_context_budget` (default **3000** chars) caps the UserPromptSubmit and PreToolUse injections (SessionStart has its own fixed 2000-char budget). `preview_chars` (default **1000**, enough for most bodies in full) is how much of each injected memory's body appears under its summary line; the top-ranked memory gets 2.5x that. Within one session the hooks inject each memory once: a memory the conversation already holds is skipped, and the record is cleared on SessionStart and PreCompact (`.engramdb/state/hook_seen/`). A body cut short costs Claude a `get` round-trip, and a repeat is re-read on every later turn, so full bodies once are cheaper than previews every time. A body cut at the limit ends with `(truncated; full text: get the id above)`, and every injected line carries the memory's `id` so the agent can `get`, `challenge` or `update` it. Under budget pressure every summary line is placed first; then each memory gets a body preview in score order, shortened rather than dropped when it does not fit whole, and the top-scoring memory gets the longer preview only if room is left. `0` shows summaries only. `class_order` optionally replaces the per-situation epistemic-class ordering of injected memories (SessionStart: fact → decision → observation; file edits: decision → fact → observation) with one uniform list. `situation_classifier` (default **true**) lets UserPromptSubmit infer the prompt's situation with an embedding classifier instead of keyword tables. It uses the shared daemon's embedding model when a daemon is already running (it never starts one, asks it for the embedding model alone, and does not ask it at all with `[daemon] use_for_cli = false` or when the daemon refused the hook because this session's environment differs from the daemon's), and otherwise loads the embedding model alone inside the hook process, which adds about 300 ms per prompt (about 55 ms with a running daemon); `--in-process` / `ENGRAMDB_IN_PROCESS` always loads it in-process. Nothing is cached between prompts. When no embedding model loads, the keyword tables decide; `false` always uses them. `previous_message_chars` (default **300**, `0` = off) is how much of the end of the agent's previous message UserPromptSubmit searches when the prompt's own matches leave room, so a short reply such as "push it" or "yes" finds memories about what it answers; the prompt's own matches always rank first.
- **`[retrieval]`** — `relevance_threshold` (default **0.45**) is the minimum score a memory needs to be returned. In `rank` mode with query text it is applied to the score **after** the cross-encoder reranker blends in (when the reranker is enabled), because the pre-rerank composite is not on the scale the threshold was set for. When nothing clears it, `rank` mode returns the best `rank_fallback` (default **3**) candidates marked `below_threshold: true`, with a `hint`, instead of an empty result; `0` restores the empty result. Every rank result reports `dropped_below_threshold`, the number of candidates the threshold removed. `filter` mode is unchanged: it keeps its own `[search].threshold` and keyword-match requirement, and an empty filter result carries a `hint`. A `[retrieval]` or `[retrieval.scoring]` section may name only the fields it changes; the rest keep their defaults. Hooks and the MCP `memory://context/` resources never use the fallback: they present memories as relevant, and a weak match is not.
- **`[mcp]`** — the MCP tool surface. `always_load` (default `["query", "get", "create", "update", "challenge"]`) lists the tools the server marks with `_meta["anthropic/alwaysLoad"] = true`. Claude Code defers MCP tools behind ToolSearch by default: the model sees only their names and must load a schema before it can call one, and in practice it often skips that step and reads `.engramdb/memories/` directly. A listed tool's schema is sent with every request instead, which costs tokens. The list replaces the default; `[]` defers every tool, and an unknown name is ignored with a warning. Other MCP clients ignore the key.
- **`[content]`** — memory-content constraints. `summary_max_chars` (default **200**) is the maximum length, in characters, of a memory's one-line summary; it is enforced on every `create`, `update` and `resolve` (action `update`) path and bounds the auto-generated summary of a `compress`/consolidate merge. Measured in characters (not bytes), so multibyte summaries are not penalized.
- **`[cli]`** — human-readable CLI output preferences (ignored by the MCP surface and every `--json` path). `project_list_grouping` controls how `engramdb projects list` lays out its directory tree: `auto` (default) prints a folder header only for directories holding two or more projects and renders a lone project inline on a full-path line; `always` prints a header above every project (rows show just the basename); `none` prints a flat list of full-path rows with no headers. In all three modes worktree sub-projects nest under their real parent and rows are sorted by path. A single run can override the configured default with `engramdb projects list --group auto|always|none`.
- **`[harvest]`** — mining past Claude Code sessions. `digest_budget` (default **200000** chars, `0` = unlimited) caps a single `harvest show` and is sized so a typical session digests completely — a 2.9 MB transcript renders to roughly 60 KB, so the budget is a ceiling against a pathological session rather than a routine constraint. Both the CLI and the `harvest_show` MCP tool use it; a caller scanning several sessions at once should pass an explicit smaller `--max-chars` / `max_chars`. `archive` (default **true**) has the SessionEnd hook keep a compressed copy of each ending session's transcript — so `harvest show` can still read it after Claude Code prunes its own, via `harvest ledger list` to find the id — into `<global_data_dir>/projects/<root_id>/transcripts/`, never into the repo-adjacent `.engramdb/` — transcripts routinely contain echoed environment variables and pasted keys, and `.engramdb/` gets committed. The copy is taken at session end rather than at harvest time because Claude Code prunes its own transcripts; copying something you already hold would protect nothing. (The config keys and flags still say `archive`.) `archive_retention_days` (365) and `archive_max_bytes` (2 GiB, oldest-first) bound the total, and `archive_max_transcript_bytes` (16 MiB) skips any single transcript above it — compression is synchronous on the session-teardown path, so an unbounded one delays every exit in proportion to file size. Skipping still runs the retention sweep. Neither budget applies to a copy some memory cites as its source (`harvest mark --memory` records that link): those are **pinned**, the budget is measured over the unpinned copies only, and pinned bytes past the cap are reported by `harvest ledger prune` and `doctor` rather than enforced. `harvest ledger rm <id> --unpin` is the deliberate, confirmed way to release one. A retention sweep that cannot determine which copies are cited — an unreadable store, an unresolvable project scope — evicts nothing that run rather than guessing, because an unknown pin and an absent one are indistinguishable right up until the transcript is gone.

- **`[maintenance]`** — `interval_secs` (default **21600**, six hours) throttles the full housekeeping pass: an orphan/stale-project sweep plus a store health check. `compaction_fragment_threshold` and `compaction_min_interval_secs` configured an early compaction trigger for the LanceDB index of 0.10 and earlier, whose query latency tracked fragment count. The index is LMDB since 0.11 and has no fragments; 0.12 removed the trigger, and the two keys are still accepted but have no effect. LMDB reuses freed pages; when an index file is 4 MiB or more and a quarter of it is free, the full pass marks it and the next ordinary CLI command rewrites it compacted (`doctor`'s "Index files" check reports such a file).

  `index` (default **true**) builds the conversation index `harvest search` reads, during the throttled maintenance pass. A session settled with `harvest mark` is indexed on the next pass; one **nobody** reviewed is indexed once it is older than `index_after_hours` (default **24**) — that timeout is the point, since a search that only found what you had already read would only find what you no longer need. `index_batch` (default **25**) caps how many conversations one pass will embed, so a first run on a machine with years of history spreads over successive passes (newest first) instead of embedding thousands inside one MCP startup; it must be at least 1 when `index = true` (set `index = false` to turn indexing off instead). Indexing needs an embedding provider, so it runs where one is available — the MCP server's maintenance pass — and gracefully skips where none is, exactly like the consolidation pass. None of these fields affect the provider cache key: harvesting itself loads no model, and the index uses whatever provider the engine already resolved.
- **`[index]`** — how hard the read path works to notice that the index has fallen behind the files on disk. A memory's index row and its vectors are *derived* from its `.md` file, so a file changed outside EngramDB — a hand edit, a `git checkout`, a merge, a restore from backup — leaves the index serving the old summary, the old keyword stems and the old vectors. `staleness_check` picks what `query` / `list` / `get` compare before answering:

  | tier | compares | misses |
  |------|----------|--------|
  | `counts` | row count vs `.md` count | any in-place edit; a delete paired with a create |
  | `size` (default) | plus id sets and per-file length | an edit that preserves the file's length exactly |
  | `content` | plus SHA-256 of the length-matched files | nothing (but is budget-bounded) |

  The default is `size`, not exact hashing, because the tiers differ enormously in cost: the count comparison reads the index's row count and touches no memory file, while `content` reads and hashes **every memory file on every read operation**. `size` costs one `stat` per file and catches every drift that changes a file's length, which in practice is all of them. Choose `content` when a length-preserving edit is a real risk and the latency is acceptable; `staleness_max_bytes` (default 8 MiB) bounds its hashing, and a check that hits the budget says so rather than reporting a clean store it did not finish verifying.

  A warning from this check always names the tier that produced it, because a clean `size` result is not proof of currency. For the exact, unbudgeted answer use `engramdb doctor` (content drift) or `engramdb reindex --dry-run` (content drift **and** stale vectors). Neither of these fields affects the provider cache key — index-currency checking loads no model.
- **`[embeddings]`** — changing `provider` or `dimensions` requires `engramdb reindex --embeddings-only`. Leave `dimensions` out and it follows the provider. A provider name EngramDB does not know turns embeddings off (search is keyword-only), and a `dimensions` that is not the provider's width makes vector writes fail; both still load, but the loader warns once and `engramdb doctor`'s "Config file" check reports a warning naming the key. `provider = "none"` turns embeddings off on purpose and is not reported. See [embeddings.md](./embeddings.md) for fingerprinting and the model-change policy.
- **`[trust_weights]`** — `Provenance` source maps to a trust weight (`human` highest, `inferred` lowest). The multiplier is `floor + (1 - floor) * weight`, so even fully `inferred` memories keep ≥50% of their raw score.
- **`[nli]`** — off by default. Downloads ~50 MB and adds latency to `create`. When enabled, every `create` checks the top-`max_comparisons` similar memories and auto-challenges contradictions above `contradiction_threshold`. `model` must be the built-in NLI model (`Xenova/nli-deberta-v3-xsmall`, the default; the fp32 `cross-encoder/nli-deberta-v3-xsmall` was removed in 0.10). Any other repository is refused and NLI stays off for that project, unless the global config sets `[security] allow_custom_model_repos = true`. A project config is committed with the repository, so without this rule a cloned repository could make EngramDB download and parse any model its author chose. `model` must look like `owner/name`. The daemon reads the opt-in once at start, so after you change it run `engramdb daemon restart`.
- **`[links]`** — the automatic edge proposers ([links.md](./links.md#automatic-proposals)). They run when a memory is created (and when an MCP `update` or `resolve` changes its summary or content), never in a hook, and only *propose*: a proposed edge changes no score until someone confirms it (`engramdb link … --status confirmed`, or the dashboard with `--allow-writes`). Defaults are conservative: a neighbour must reach `related_threshold` (0.80) to be proposed at all, and `max_proposals_per_memory` (3) caps the unreviewed proposals on each end of an edge, contradictions first. Similarity is the vector index's score, `1 / (1 + d²)` over the embeddings' squared L2 distance — for the default normalized MiniLM vectors, 0.80 is a cosine of about 0.88 and 0.92 about 0.96. Contradiction proposals ride `[nli]` and need it enabled; similarity proposals need only embeddings, but a neighbour is proposed as `duplicates` only when NLI also ran on the pair and found no contradiction (without NLI it is `related_to`). Proposing makes no extra model call: the search reuses the vectors `create` just computed. An existing edge of any kind or status between two memories — including a rejected one — blocks every proposal for that pair. Every field is optional; set `max_proposals_per_memory = 0`, or both `propose_*` to `false`, to switch proposals off. Validation requires both thresholds in `[0, 1]` with `duplicate_threshold >= related_threshold`.
- **`[rerank]`** — on by default since the quantized cross-encoder (`jina-turbo-q`, ~36.5 MB, uint8) never lost to the unreranked baseline on any measured corpus, at an estimated ~150 ms/query on ONNX Runtime (the local engine, since 0.10, is about 3.7× faster; see burn-inference.md). `top_n = 10` is both cheaper and more accurate than the historical default of 50 — reranking is deep-or-not-at-all, so there is no partial/gated mode. Final score blends original and reranker: `(1 - weight) * original + weight * rerank_score`. Set `enabled = false` to opt back out. This never affects the Claude Code hook handlers (`PreToolUse` / `SessionStart` / `UserPromptSubmit`): they build their retrieval engine with no model providers at all, so they cannot pay reranker latency regardless of this config. See [embedding-model-alternatives.md](../contributors/embedding-model-alternatives.md) for the measured evidence.
- **`[review]`** — the recency trigger for reviewing old memories. `recency_days` (default **90**) is the age past which an *active* memory that hasn't been updated (every edit and every `resolve`/keep/update bumps `updated_at`) is suggested for review. It never deletes or hides anything — it only surfaces a suggestion: the MCP `review` tool folds these stale memories in alongside flagged (challenged / needs-review) ones by default, and the MCP `memory-session-end` prompt reports how many are due so an agent can offer to revisit them. Stale memories are ranked by criticality so the ones most worth re-verifying come first. Omit the field to keep the 90-day default; validation accepts 1–3650. On the CLI, `engramdb review --stale-after-days [N]` opts a single run into the trigger (bare flag = 90).
- **`[stats]`** — telemetry events persist to a per-project table in the store's index. `retention_days` defaults to **90** so the event log cannot grow without bound; events older than the window are pruned periodically (by the background flush task and by `engramdb gc`). Set up to the maximum of 3650 (10 years) to effectively retain forever. `0` is rejected by validation — older versions documented it as "retain forever" but actually deleted everything, so an explicit positive value is now required. Lifetime counters in `engramdb stats` cover "since the oldest non-pruned event". Hook call stats (the per-project `hook_events` table and `.engramdb/state/hook_stats.jsonl`) honor the same switch and window: `enabled = false` stops hooks from recording, and rows older than `retention_days` are pruned and left out of the summary. Per-memory usage events (`memory_events` / `memory_usage`, `.engramdb/state/memory_events.jsonl`; see `stats --memory` in the [CLI reference](./cli-reference.md)) follow the same switch; raw events are pruned at `retention_days`, but each memory's lifetime counts are kept in the rollup.
- **`[title]`** — how a memory's title is generated when the caller doesn't supply one. `t5` (default) is abstractive T5-small summarization; the shared daemon / MCP server loads (and pools) the encoder+decoder **once machine-wide**, so the per-`create` cost is amortized. `keyword` is in-process RAKE extraction (no model); `none` skips automatic titling. The one-shot CLI's `engramdb add` always uses `keyword` so a single command never pays a cold T5 load. The MCP `create` tool's per-call `title_strategy` overrides this.
- **`[daemon]`** — **global config file only**; see [daemon.md](./daemon.md#configuration). `use_for_cli` (default `true`) lets model-needing CLI commands route through a *running* daemon; `--in-process` / `ENGRAMDB_IN_PROCESS` / `use_for_cli = false` force in-process loading. `enabled` and `use_for_cli` are per user, so the daemon is used the same way in every project; for a one-off opt-out use `--in-process` or `ENGRAMDB_IN_PROCESS=1`.
- **`[security]`** — **global config file only.** <a id="security"></a> A project config is committed with its repository, so it cannot open these gates; a project-level `[security]` is ignored, warned about once and reported by `doctor`.

  `allow_cross_project_writes` (default **`false`**) gates the MCP server's confused-deputy surface. Nearly every MCP tool takes an optional `project` override that resolves to *any* project in the global registry, so a steered agent working in project A could otherwise change project B on the same machine. Unless it is `true`, the MCP mutating tools (`create`, `update`, `delete`, `challenge`, `resolve`, `verify`, `link`, `unlink`, `link_status`, `task_complete`, `task_current` with a `task`, `compress_apply`, `gc`, `reindex`, `harvest_mark`, `handoff_save`, `handoff_close`, and `handoff_load`, which records the load on the handoff) refuse to write to a **different** registered project. `doctor` is gated only with `fix: true`: reading the diagnosis is not a write, flipping memories to `needs_review` is. The session's own project (`project` omitted), its own linked worktrees, group stores and the global store are always allowed. Read-only tools (`query`, `get`, `list`, `stats`, `review`, `compress_candidates`, `projects_list`, `projects_info`, `doctor` without `fix`) are never gated.

  `projects_link` and `projects_unlink` change the registry's hierarchy, and a project's harvest scope is its root plus everything linked under it. Re-parenting inside the session's own hierarchy is always allowed. Linking anything else needs both `allow_cross_project_writes` and `allow_all_projects_harvest`; unlinking a project outside the session's hierarchy needs `allow_cross_project_writes`. `engramdb setup` no longer auto-approves these two tools, and removes an old approval. The CLI `engramdb projects link` is not gated: it is the user's own request.

  `allow_all_projects_harvest` (default **`false`**) gates a *read*: the harvest tools' `all_projects` option reads every Claude Code conversation on the machine, and naming another `project` reads that project's raw transcripts. It gates `harvest_list`, `harvest_show`, `harvest_ledger` and `harvest_search` (search returns conversation-derived text, and even a result count says something about a project you may not read). `harvest_mark` needs **both** flags for another project: it is a write, but it resolves a session-id prefix against the target's transcripts and names every match in its error. Cross-project *memory* reads are not gated: memories are curated, a transcript is the raw conversation.

  `allow_custom_model_repos` (default **`false`**) lets `[nli].model` name a repository that is not built in (see `[nli]` above).

  **Defaults by mode.** A switch you do not set takes the default of the process mode. In every local process (stdio MCP sessions, CLI runs and the daemon, also on a server host) all three default to `false`. In a `serve --listen` process `allow_cross_project_writes` and `allow_all_projects_harvest` default to `true`, because its `/mcp` endpoint has no own project; `allow_custom_model_repos` stays `false`. A value you set wins in both modes. Only in a `serve --listen` process do the `ENGRAMDB_SECURITY_*` variables and the `serve --allow-*` flags apply; elsewhere `[security]` comes from the global file alone. `engramdb doctor` prints each switch's value in force and where it came from (default, config file, environment, flag). In a `serve --listen` process a `[security]` section that cannot be read (the global file is not valid TOML or cannot be read, or a switch has a wrong type, such as `"false"` as a string) does not fall back to those allow defaults: every switch is then `false` until the file is fixed, and the server log says so. A read that finds the file missing or empty (deleted, or caught mid-save by an editor) keeps the `[security]` values the server last read from it, until the file has content again or the server restarts.

  **Upgrading:** cross-project MCP writes used to be allowed by default and were read from the session's own project config. They now stop until you set `allow_cross_project_writes = true` in the global file. The refusal message names that file.

## Environment variables

"Truthy" means one of `1`, `true`, `yes`, `on`.

| Variable | Effect |
|----------|--------|
| `ENGRAMDB_DATA_DIR` | Global data directory. Overrides the platform default. Tests use it for isolation. |
| `ENGRAMDB_CONFIG_DIR` | Global config directory (the registry and the global `config.toml` with `[daemon]` and `[security]`). Overrides the platform default. Tests use it. |
| `ENGRAMDB_REGISTRY_PATH` | Path of the registry file itself. Overrides `<config dir>/registry.json`. Meant for tests. |
| `ENGRAMDB_MODEL_CACHE_DIR` | Model cache directory (used verbatim). Separate from the data directory. |
| `ENGRAMDB_OFFLINE` | Truthy: the embedding, NLI and T5 loaders never download a model that is not cached. They fail at once instead. |
| `ENGRAMDB_EMBEDDING_BACKEND` | Overrides `[embeddings].backend` (`auto` / `burn` / `ollama`; `onnx` means `burn`). The `--embedding-backend` flag wins. |
| `ENGRAMDB_IN_PROCESS` | Truthy: the CLI loads models in its own process and never uses the daemon. The same as `--in-process`. |
| `ENGRAMDB_DAEMON_SOCKET` | Daemon socket path. Outranks the global `[daemon].socket_path`; the `--socket` flag wins. The socket's folder (which also holds the daemon's lock and log) must be yours with mode 0700. |
| `ENGRAMDB_DISABLE_AUTO_MAINTENANCE` | Truthy: skip the automatic maintenance pass. The same as `--no-maintenance`. |
| `ENGRAMDB_AUTO_MAINTENANCE_INTERVAL_SECS` | Seconds between automatic maintenance passes. Overrides `[maintenance].interval_secs`. `0` makes a pass due on every command. A value that is not a whole number is ignored. |
| `ENGRAMDB_BURN_THREADS` | Thread count of a model that runs alone (a single embedding session, the reranker, NLI, T5). Unset uses every CPU, or on Apple Silicon every performance core. Pooled embedding sessions (daemon / MCP) always get `cores / pool_size` threads each. Does not change any result. |
| `ENGRAMDB_BURN_ISA` | Forces a lower kernel family than the CPU supports, for example to rule out a CPU-specific crash: `scalar`, or on x86-64 `avx2`, `avxvnni`, `vnni`; on ARM `neon`, `dotprod`, `i8mm`. A family the CPU lacks, or any other value, is ignored. Every family gives the same integer results. |
| `ENGRAMDB_CUSTOM_MODELS_DIR` | Directory of the models `engramdb train` registers and activates, with their `manifest.toml`. Default `<data dir>/models/custom`. |
| `ENGRAM_TRAIN_BIN` | Path of the `engram-train` binary that `engramdb train` runs. Default: the `engram-train` beside `engramdb`, then the one on `PATH`. |
| `ENGRAMDB_DASHBOARD_CACHE_DIR` | Where `engramdb dashboard` keeps its layout cache (default `<cache dir>/engramdb/dashboard/layouts/`; must be yours with mode 0700). See [dashboard.md](./dashboard.md#what-it-reads-and-what-it-never-does). |
| `ENGRAMDB_DASHBOARD_LAYOUT_CACHE` | `0` turns the dashboard's layout cache off (memory and disk). |
| `OLLAMA_HOST` | Address of the Ollama server, in any form Ollama accepts: `host`, `host:port` or a URL. Without a scheme it is `http`; without both a scheme and a port the port is 11434. `0.0.0.0` means this machine. A port that is not a number is replaced by the default port, with a warning. Default `http://localhost:11434`. |
| `ENGRAMDB_ANTIGRAVITY_DIR` | The Antigravity CLI's data directory (default `~/.gemini/antigravity-cli`), where `harvest` reads its conversations. EngramDB only reads it. |
| `PI_CODING_AGENT_DIR`, `PI_CODING_AGENT_SESSION_DIR` | pi's own variables for its config directory (default `~/.pi/agent`) and its session directory (default `sessions` in it). `harvest` reads pi sessions there. pi's `sessionDir` setting is not read: set the variable too. |
| `CLAUDE_CONFIG_DIR` | Claude Code's own config directory (default `~/.claude`). `harvest` reads session transcripts there, `doctor` and `setup` look for the plugin there, and `setup --global` writes its hooks and MCP entry there. |
| `CLAUDE_SESSION_ID`, `MCP_SESSION_ID` | The session id. The first one that is set and not empty wins. The MCP server and `engramdb task` use it, and the CLI attaches it to the usage events of `query` and `get`. Without one, the MCP server makes a new id per process, and CLI usage events have no session. |
| `EDITOR` | Editor for `add -e`, `update -e` and the `harvest` editor flow. Default `vi`. |
| `HF_ENDPOINT` | Hugging Face mirror for model downloads. The download library reads it, not EngramDB. A daemon that EngramDB starts keeps it. |
| `XDG_RUNTIME_DIR` | On Linux, the daemon folder is `$XDG_RUNTIME_DIR/engramdb` when this is set. |
| `RUST_LOG` | Standard `tracing` filter (e.g. `RUST_LOG=engramdb=debug`). |

Every key of the six global sections also has a variable, `ENGRAMDB_<SECTION>_<KEY>`; they are listed in the [Global settings reference](#global-settings-reference).

Variables read only by benches and examples are not listed.

## Global settings reference

Every key of the global sections, its environment variable and its flag. Precedence: flag > environment variable > global config file > default. Lists in a variable are comma-separated; booleans take `1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`; an empty value clears an optional setting, except an optional switch (`[security]`, `sync.enabled`), where it is an error. A variable whose value does not parse is ignored with a warning, `engramdb doctor` reports it as a failure, and `serve --listen` and `dashboard` refuse to start. `[sync.projects."<id>"]` tables are config-file only.

- `ENGRAMDB_SECURITY_*` and the `serve --allow-*` flags apply only in a `serve --listen` process.
- A daemon that EngramDB starts for you does not inherit `ENGRAMDB_REMOTE_*`, `ENGRAMDB_SYNC_*`, `ENGRAMDB_DAEMON_ENABLED`, `ENGRAMDB_DAEMON_IDLE_TIMEOUT_SECS` or `ENGRAMDB_DAEMON_USE_FOR_CLI`: it reads those settings from the global config file only, because it serves every session and one session's value must not decide them for the others. A daemon you start yourself with `engramdb daemon run` keeps its environment.
- The `[remote]` and `[sync]` flags are taken by `sync` (and its subcommands) and `daemon run`. They apply to everything that process does: the stores it opens and the sync it runs. `--sync-kinds` names the kinds to replicate; every kind it does not name is off.
- A project store's op log carries its shared and personal memories together, and this version cannot replicate only one of them. So on a device a project store syncs only when `sync.shared` and `sync.personal` are both on and its `[sync.projects."<id>"] shared` is not `"git-only"`. When only one of them is on, or with `git-only`, the project does not sync at all (warned once), so no memory you asked to keep reaches the server. `sync.global` and `sync.groups` are not affected.

| Key | Environment variable | Flag | Default |
|-----|----------------------|------|---------|
| `daemon.enabled` | `ENGRAMDB_DAEMON_ENABLED` | — | `true` |
| `daemon.idle_timeout_secs` | `ENGRAMDB_DAEMON_IDLE_TIMEOUT_SECS` | `daemon run --idle-timeout` | `900` |
| `daemon.socket_path` | `ENGRAMDB_DAEMON_SOCKET` | `daemon --socket` | per-user default |
| `daemon.use_for_cli` | `ENGRAMDB_DAEMON_USE_FOR_CLI` | — (`--in-process` forces in-process) | `true` |
| `security.allow_cross_project_writes` | `ENGRAMDB_SECURITY_ALLOW_CROSS_PROJECT_WRITES` | `serve --allow-cross-project-writes` | by mode: see [`[security]`](#security) |
| `security.allow_all_projects_harvest` | `ENGRAMDB_SECURITY_ALLOW_ALL_PROJECTS_HARVEST` | `serve --allow-all-projects-harvest` | by mode: see [`[security]`](#security) |
| `security.allow_custom_model_repos` | `ENGRAMDB_SECURITY_ALLOW_CUSTOM_MODEL_REPOS` | `serve --allow-custom-model-repos` | by mode: see [`[security]`](#security) |
| `server.listen` | `ENGRAMDB_SERVER_LISTEN` | `serve --listen` | empty |
| `server.default_port` | `ENGRAMDB_SERVER_DEFAULT_PORT` | `serve --default-port` | `7443` |
| `server.allowed_hosts` | `ENGRAMDB_SERVER_ALLOWED_HOSTS` | `serve --allowed-host` | empty |
| `server.allowed_origins` | `ENGRAMDB_SERVER_ALLOWED_ORIGINS` | `serve --allowed-origin` | empty |
| `server.max_body_bytes` | `ENGRAMDB_SERVER_MAX_BODY_BYTES` | `serve --max-body-bytes` | 16 MiB |
| `server.max_sync_body_bytes` | `ENGRAMDB_SERVER_MAX_SYNC_BODY_BYTES` | `serve --max-sync-body-bytes` | 64 MiB |
| `server.max_blob_bytes` | `ENGRAMDB_SERVER_MAX_BLOB_BYTES` | `serve --max-blob-bytes` | 64 MiB |
| `server.mcp_session_keep_alive_secs` | `ENGRAMDB_SERVER_MCP_SESSION_KEEP_ALIVE_SECS` | `serve --mcp-session-keep-alive-secs` | `1800` |
| `server.max_concurrent_ingests` | `ENGRAMDB_SERVER_MAX_CONCURRENT_INGESTS` | `serve --max-concurrent-ingests` | `2` |
| `server.fan_in_max_stores` | `ENGRAMDB_SERVER_FAN_IN_MAX_STORES` | `serve --fan-in-max-stores` | `1000` |
| `server.index_row_cache` | `ENGRAMDB_SERVER_INDEX_ROW_CACHE` | `serve --index-row-cache` | `true` |
| `server.vector_cache` | `ENGRAMDB_SERVER_VECTOR_CACHE` | `serve --vector-cache` | `true` |
| `server.heap_trim_interval_secs` | `ENGRAMDB_SERVER_HEAP_TRIM_INTERVAL_SECS` | `serve --heap-trim-interval-secs` | `10` |
| `server.keep_all_transcripts` | `ENGRAMDB_SERVER_KEEP_ALL_TRANSCRIPTS` | `serve --keep-all-transcripts` | `true` |
| `server.local_daemon` | `ENGRAMDB_SERVER_LOCAL_DAEMON` | `serve --local-daemon` | `false` |
| `remote.url` | `ENGRAMDB_REMOTE_URL` | `remote attach <url>`; `sync` / `daemon run --url` | unset |
| `remote.headers_file` | `ENGRAMDB_REMOTE_HEADERS_FILE` | `remote attach --headers-file`; `sync` / `daemon run --headers-file` | unset |
| `remote.pull_interval_secs` | `ENGRAMDB_REMOTE_PULL_INTERVAL_SECS` | `sync` / `daemon run --pull-interval-secs` | `60` |
| `remote.push_debounce_ms` | `ENGRAMDB_REMOTE_PUSH_DEBOUNCE_MS` | `sync` / `daemon run --push-debounce-ms` | `1000` |
| `remote.request_timeout_secs` | `ENGRAMDB_REMOTE_REQUEST_TIMEOUT_SECS` | `sync` / `daemon run --request-timeout-secs` | `30` |
| `remote.keep_daemon_for_sync` | `ENGRAMDB_REMOTE_KEEP_DAEMON_FOR_SYNC` | `sync` / `daemon run --keep-for-sync` | `false` |
| `sync.enabled` | `ENGRAMDB_SYNC_ENABLED` | `sync` / `daemon run --sync / --no-sync` | on when `remote.url` is set |
| `sync.keep_ops_days` | `ENGRAMDB_SYNC_KEEP_OPS_DAYS` | `sync` / `daemon run --keep-ops-days` | `30` |
| `sync.segment_bytes` | `ENGRAMDB_SYNC_SEGMENT_BYTES` | `sync` / `daemon run --segment-bytes` | 4 MiB |
| `sync.device_label` | `ENGRAMDB_SYNC_DEVICE_LABEL` | `sync` / `daemon run --device-label` | host name |
| `sync.shared` | `ENGRAMDB_SYNC_SHARED` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.personal` | `ENGRAMDB_SYNC_PERSONAL` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.global` | `ENGRAMDB_SYNC_GLOBAL` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.groups` | `ENGRAMDB_SYNC_GROUPS` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.transcripts` | `ENGRAMDB_SYNC_TRANSCRIPTS` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.usage` | `ENGRAMDB_SYNC_USAGE` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.hook_stats` | `ENGRAMDB_SYNC_HOOK_STATS` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.ledger` | `ENGRAMDB_SYNC_LEDGER` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.summaries` | `ENGRAMDB_SYNC_SUMMARIES` | `sync` / `daemon run --sync-kinds` | `true` |
| `sync.transcripts_fetch` | `ENGRAMDB_SYNC_TRANSCRIPTS_FETCH` | `sync` / `daemon run --transcripts-fetch` | lazy (server: eager) |
| `dashboard.public_origin` | `ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN` | `dashboard --public-origin` | unset |
| `dashboard.bind` | `ENGRAMDB_DASHBOARD_BIND` | `dashboard --bind` | 127.0.0.1 |
| `dashboard.port` | `ENGRAMDB_DASHBOARD_PORT` | `dashboard --port` | 7341, or a free port |
| `dashboard.allow_writes` | `ENGRAMDB_DASHBOARD_ALLOW_WRITES` | `dashboard --allow-writes` | `false` |

## Links and usage in scoring

Four settings let [links](./links.md#links-in-retrieval-opt-in) and recorded
usage take part in retrieval. All are off by default, and off means exactly
off: no extra lookup runs and every score is bit-for-bit what it was without
them. The full formula is

```text
score = base × scope × trust × situation × supports_multiplier × usage_multiplier
        − challenge_penalty − contradicts_penalty        (clamped to [0, 1])
```

**`usage_weight`** (α) boosts memories agents actually open:

```text
usage_multiplier = 1 + α × min(3, ρ × ln(1 + fetched + 0.3 × injected_sessions))
ρ                = min(1, (fetched + 1) / (injected + returned + 1))
```

`fetched` counts explicit opens by id (`get`), `injected` the times a hook put
the memory into an agent's context, `injected_sessions` the distinct sessions
it was injected into, `returned` the times a `query` answer carried it (direct
results only; a result reached through `--expand-links` is not counted). The
exposure ratio ρ is what stops a feedback loop: a memory is shown *because* it
already ranks well, so counting exposure as reward would let it reward itself
— and an agent that opens whatever `query` hands back would otherwise keep
ρ = 1 for exactly the memories ranking already favours. A memory that is shown
but never opened keeps ρ = 1/(injected + returned + 1), and its term stays
below about 0.17 however often it is shown; one that agents open as often as
they are shown it keeps ρ = 1. Usage is read from the store's usage tables and
log (see `engramdb stats --memory`), at most once every 30 seconds per store
per process — a long-running MCP server or the daemon (which runs the hooks)
reads it once per 30 seconds, while each one-shot CLI command pays one read;
a failed read means no boost, never a failed query. Usage is recorded only
when `[stats].enabled` is on.

**`contradicts_penalty` and the hooks.** The penalty counts against the
relevance test a file-scoped memory uses to clear the rank threshold, so with
it on, a memory whose criticality × freshness is below `relevance_threshold +
contradicts_penalty` stops clearing it — and both ends of a contradiction pay.
The SessionStart and PreToolUse hooks then inject *neither* memory, on the
very file the conflict is about. That is a consequence of turning the knob
on, not something the hooks are exempted from; resolve the contradiction
(`engramdb link <a> contradicts <b> --winner <id>`, or reject it) rather than
leaving a confirmed one standing, or keep the penalty small. See
[links](./links.md#links-in-retrieval-opt-in).

With any of these on, `query --show-scores` lists what moved each score
(`contradicts -0.10 from <id>`, `supports x1.05 from <id>`, `usage x1.12`),
and the JSON breakdown (CLI `--show-scores`, MCP `score_breakdown`) carries
`contradicts_penalty` / `contradicted_by`, `supports_multiplier` /
`supported_by` and `usage_multiplier`, present only when they changed the
score.

Cost: each edge knob adds one `edges` query per query, over the whole
candidate set after the hard filters (an `IN` list up to 500 memories, one
scan of the edges table above that — hooks included, since only expansion is
off for them), plus one index lookup for linked memories outside the
candidate set; usage one read per store per process, cached for 30 seconds;
and expansion one `edges` query when the scoring knobs did not already load
it. Measured with `examples/graph_scoring_eval.rs` (`--profile eval`, 1,000
memories, ~400 edges, no embedding model, p50, on a shared and noisy
machine — read the deltas as ±3 ms): the no-query rank shape the hooks use
goes from 11.6 ms to 15.6 ms with the edge knobs, 13.9 ms with usage, and
16.4 ms with everything plus `expand_links 5`; keyword queries (~30 ms) gain
2–9 ms. A *cold* query — a fresh engine and no cached usage view, which is
what each one-shot CLI command pays — goes from 13.2 ms to 17.5 ms with
usage and 19.6 ms with everything on. When a reranker is on, it blends over
the composite score, so a penalty shown in the breakdown is scaled by
`1 − [rerank].weight` in the final score, exactly like the challenge
penalty. With every knob off nothing is looked up.
