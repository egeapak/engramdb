# EngramDB 0.11.0 (unreleased): no more ONNX Runtime

EngramDB now runs every local model on its own inference engine,
`crates/engram-burn`: the embedding model, the NLI model for contradiction
detection, the reranker and the T5 title model. ONNX Runtime, `ort` and
`fastembed` are no longer part of the build.

## What this means for you

- **Nothing to install.** You no longer need ONNX Runtime on the machine, and
  `ORT_DYLIB_PATH` is no longer read. If you installed ONNX Runtime only for
  EngramDB (`brew install onnxruntime`, `scoop install onnxruntime`, a
  `libonnxruntime` package), you can uninstall it. Package maintainers: remove
  the `onnxruntime` dependency.
- **Offline machines: one more file per model.** The NLI and T5 loaders now
  also read the repository's `config.json`. A cache staged by hand for 0.10
  needs it added; under `ENGRAMDB_OFFLINE` a missing file is reported by name
  instead of downloaded.
- **No reindex for the default models.** The engine reads the same model files
  from the same cache and records the same model ids
  (`onnx/all-MiniLM-L12-v2-u8`), so stores built with 0.10 keep their vectors.
  The vectors agree with ONNX Runtime's up to quantization rounding. To make
  every vector come from the new engine anyway, run
  `engramdb reindex --embeddings-only --force`.
- **Faster, on every CPU measured.** On Intel (AMX, AVX-512), AMD (Zen 3,
  Zen 4, Zen 5) and ARM (Neoverse-N2) servers at 4 threads, against ONNX
  Runtime 1.24.2 on the same host: a query embeds 1.1–2× faster, a
  document as fast or up to 1.3× faster, a batch of 16 1.4–2.4× faster; the
  reranker scores its candidates 2.3–3.5× faster, NLI is up to 1.6× faster
  (equal on Zen 3), and a T5 title takes a third to an eighth of the time.
  New int8 kernels for AVX2, AVX-VNNI and ARM (`udot`, `ummla`) made the
  AVX2 and ARM machines as fast as the AVX-512 ones relative to ONNX
  Runtime. Memory after load is lower too. Numbers:
  `docs/contributors/burn-inference.md`.

## Removed options

The engine runs only the default model family, so these options are gone:

| Setting | Removed values | What happens now |
|---|---|---|
| `[embeddings].provider` | `all-minilm-l12-int8`, `all-minilm-l6-int8`, `all-minilm-l12-fp32`, `mxbai-embed-large-q`, `bge-large-en-q`, `gte-large-en-q` | Unknown provider: embeddings are disabled and `doctor` reports it. Pick `all-minilm` (default) or `all-minilm-l6`, or an Ollama provider, then run `engramdb reindex --embeddings-only`. |
| `[embeddings].provider` | `nomic-embed-text`, `mxbai-embed-large` on the local backend | These now run on Ollama only. Under `backend = "auto"` a store embedded locally by 0.10 (fingerprint `onnx/<model>`) reports a model change: start Ollama and run `engramdb reindex --embeddings-only`. Without a running Ollama, embeddings are unavailable. Under `backend = "burn"` (or `"onnx"`) they are disabled. |
| `[nli].model` | `cross-encoder/nli-deberta-v3-xsmall` (fp32) | Use the default `Xenova/nli-deberta-v3-xsmall`. A custom repository (with `allow_custom_model_repos`) must ship `onnx/model_quantized.onnx` in the same architecture. |
| `[rerank].model` | every name except `jina-turbo-q` | Falls back to `jina-turbo-q` with a warning. |
| `[embeddings].backend` | `onnx` | Still accepted, as an alias of the new `burn` backend. |
| Environment | `ORT_DYLIB_PATH`, `ENGRAMDB_ONNX_INTRA_THREADS` | Ignored. `ENGRAMDB_BURN_THREADS` sets the thread count of a model that runs alone. |
| Cargo features | `onnxruntime`, `load-dynamic`, `bundled-onnxruntime`, `coreml`, `xnnpack` | Removed. `burn` (default) is the local-model feature. |

`engramdb doctor` no longer has an "ONNX Runtime" check.

## `serve --listen`: the network server

`engramdb serve --listen <addr>` runs one MCP server for every store on the
machine, over streamable HTTP, on every address you give: an IP with a port (`127.0.0.1:7443`,
`[::]:7443`), an IP alone (port 7443), a network interface name
(`tailscale0`, every address of that interface) or a host name. Names are
resolved once, at start. A bare `--listen` reads the addresses from
`ENGRAMDB_SERVER_LISTEN`, then `[server] listen` in the global config file.
Only the flag turns network mode on, so the stdio sessions that agents start
are never affected. The server has no authentication of its own; see the
`serve` section of `docs/users/cli-reference.md`.

With `--listen`, the process runs under the server security profile: an unset
`[security] allow_cross_project_writes` or `allow_all_projects_harvest` means
allow, and `allow_custom_model_repos` stays off. Set a switch to `false` to
close it. The global settings load strictly: an invalid `ENGRAMDB_*` variable
or config value stops the server at start instead of falling back to a
default. A network-server flag that this release does not read yet prints a
warning.

At `/mcp`, a write with no `project` goes to the global store, and `query`
or `get` with no `project` reads every store (each result names its
`store`). At `/mcp/p/<project>`, a call with no `project` uses that project.
A project is named by its id, git remote URL or directory name, never by a
path. `GET /healthz` and
`GET /readyz` report the process and the opening of the stores at start. The
server loads the models once, embeds at most `server.max_concurrent_ingests`
memories at a time, and runs every store's housekeeping on a timer.

The server also serves the replication routes under `/sync/v1` (hello,
heads, push, pull, snapshot). A device pushes the ops it made and pulls
everyone else's; the server applies a push to its own stores (creating a
hosted store, under `<data>/hosted/<id>`, for a project it has no checkout
of) and numbers each op once, so a retried push is safe. Its own writes, and
files changed while it was down, reach devices too. `server.max_sync_body_bytes`
caps a push.

A device replicates with such a server: `engramdb remote attach <url>`
writes `[remote] url` to the global config and runs the first sync (every
memory the device has is pushed, the server's are pulled), `engramdb sync`
runs one push and pull, `engramdb sync status` shows each store's pending
changes and cursor, and `engramdb remote detach` stops syncing and keeps every
memory. A device that was away longer than `[sync] keep_ops_days` re-bootstraps
from the server's snapshot and keeps the changes it had not sent. Proxy
headers go in a 0600 file (`--headers-file`), never on the command line.

While a server is attached, the shared daemon syncs in the background: a full
sync when it starts and every `[remote] pull_interval_secs`, a pull when a
Claude Code session starts, and a push shortly after any `engramdb` process
writes a memory. When sync is on and no daemon runs, the SessionStart hook
starts one. `engramdb sync attach-project <id>` replicates a project that has
no checkout on this machine (into the data directory's `hosted/<id>`), and
`engramdb sync verify` compares each store with the server's copy. `sync` and
`daemon run` take every `[remote]` and `[sync]` setting as a flag. The daemon
protocol is now 7: an older daemon is replaced as before.

Harvest reviews replicate too: a session marked on one device (decision,
memories, note) shows the same review on every device. Each device keeps its own
transcript copies and index state.

Usage counts and hook statistics replicate as well: `stats` on one device counts
the reads and hook calls of every device. A device that joins later gets the
last `[sync] keep_ops_days` (30) days of them.

Transcript copies replicate too. The device that took a copy uploads it with
its record, the server keeps every copy, and another device downloads a copy
when a harvest command needs it (`[sync] transcripts_fetch = "eager"` downloads
each one as it is announced).

Curated conversation summaries replicate as well. A summary written or cleared
on one device after sync is on reaches every device that has the conversation
indexed, and a device that indexes the conversation later picks it up then.
Forgetting a conversation (`harvest ledger rm`) clears its summary everywhere.
A summary written before sync was on replicates once it is written again.

Group subscriptions replicate through the global store: `groups subscribe` or
`unsubscribe` on one device changes every device that has the project. The
server also learns each project's directory name, so a client can name a
project the server hosts without a checkout.

A folder with no git remote gets an id from its path, so the same folder on
two machines is two projects on the server. `engramdb projects alias <from>
<to>` joins them: the server merges what it holds of `<from>` into `<to>`
once, and from then on serves `<from>` from `<to>`. Both machines then share
one memory set, and no local file moves. An alias cannot be removed.

`serve --transport sse [--port <N>]` still works for this release, as an alias
of `--listen 127.0.0.1:<N>`, and prints a deprecation warning. The alias keeps
its old behaviour: the local security profile, loopback only, and no
network-server flags (giving one is an error).

## Handoff memories

A new memory type, `handoff`: a note one session writes for the next (what
was done, what is open, what was learned). `engramdb handoff save | load |
list | close | reopen | tidy | import`, the MCP tools `handoff_save`,
`handoff_load`, `handoff_list` and `handoff_close`, and the slash commands
`/engram:handoff` and `/engram:resume`. Hooks remind the agent to save one
and show the open ones at session start; a session that ends without one
gets an automatic draft. `engramdb handoff import` brings in the files of
the handoff plugin once. Guide: `docs/users/cli-reference.md` (`handoff`)
and `docs/users/claude-code.md`.

**Upgrade every copy of EngramDB before the first handoff is saved.**

- **Sync:** upgrade the server and every device first. A device and a
  server on different sides of this release refuse to sync (`409
  upgrade_required`) instead of losing data.
- **Restart open sessions.** An `engramdb serve` started by a session before
  the upgrade keeps running the old code, and the old code fails every
  `query` and `list` on a store that holds a handoff, until that session is
  restarted.
- **No downgrade.** Once a store holds a handoff, an older EngramDB cannot
  read the store. Delete the handoffs first if you must go back.

From this release on, a memory of a type this version does not know (one a
newer EngramDB wrote) is kept as it is: it is read and listed, never deleted
by `gc`, compressed, consolidated, challenged or linked automatically, and
never rewritten here (`update` and the other write commands refuse it).
