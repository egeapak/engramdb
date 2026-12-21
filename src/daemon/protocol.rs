//! Wire protocol for the embedding daemon.
//!
//! One request and one response per line, each a JSON object (`serde_json`
//! emits no embedded newlines, so a line is a frame). The connection stays
//! open for multiple request/response round-trips.

use crate::types::config::{EmbeddingsConfig, NliConfig, RerankConfig, TitleConfig};
use crate::types::{EmbeddingBackend, EngramConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWrite, AsyncWriteExt};

/// Bumped on any incompatible wire change. A client that gets a mismatched
/// `Pong.version` treats the daemon as unusable and falls back in-process
/// rather than risk decoding garbage from a stale daemon binary.
///
/// `4` added `Pong.build` and `DaemonStatus::{build, model_ids}`.
///
/// **Also bump on a model-default change, not just a wire change.** The daemon
/// keeps a model loaded for as long as any session uses or leases it — days,
/// with heartbeats — so one started before an
/// upgrade keeps serving the *old* embedding model while the upgraded client
/// fingerprints the new one. The wire was unchanged across 0.8.0 → 0.9.0, so
/// nothing evicted the stale daemon: `reindex` re-embedded with the old model
/// and stamped its id, `doctor` demanded the new one, and repeating the
/// suggested command could never converge. `Pong.build` now catches this
/// automatically; bumping here is the explicit lever.
///
/// `5` replaced the request's `dir` + `backend` with [`ModelSelection`]: the
/// client sends the model-affecting config itself, and the daemon no longer
/// reads `<dir>/.engramdb/config.toml` for a path named over the socket.
///
/// `6` added [`DaemonOp::Hook`]: the daemon now runs Claude Code hooks, and
/// for that one op it does read the named project (see `daemon::hooks`). A
/// v5 daemon cannot parse the op, so a client must know it speaks to `6`
/// before it sends one.
///
/// `7` added [`DaemonOp::SyncHint`]: a process that wrote memories tells the
/// daemon's sync loop to push. A v6 daemon cannot parse it and closes the
/// connection; the hint is dropped, and the next pull interval pushes.
pub const PROTOCOL_VERSION: &str = "7";

/// A request frame: which models to use (for model ops) and the operation.
///
/// Serialized by hand (see the `Serialize` impl) to keep one v4 field on the
/// wire; deserialized normally, so that field is ignored when read.
#[derive(Debug, Clone, Deserialize)]
pub struct DaemonRequest {
    /// The client's model selection. Required for the model ops (`Meta`,
    /// `Embed`, `Classify`, `Rerank`, `Title`); `None` for `Status` and
    /// `Shutdown`, which load no models. Optional on `Ping`: a heartbeat sends
    /// its session's selection there to renew its lease on each model that
    /// selection uses (the daemon never loads a model for a `Ping`).
    pub models: Option<ModelSelection>,
    /// The operation to perform.
    pub op: DaemonOp,
}

impl Serialize for DaemonRequest {
    /// Writes an always-empty `dir` beside the real fields.
    ///
    /// A v4 daemon's request type has a required `dir: String`. Without it,
    /// that daemon cannot parse even our `Ping`, so it never answers with its
    /// `Pong { version: "4" }` — and the client never learns the daemon is
    /// older and never asks it to shut down. Every session would then fall
    /// back to in-process models until the old daemon idled out, which the
    /// heartbeats of old sessions can postpone indefinitely. The field is
    /// never read: a v5 daemon ignores it, and it is always empty.
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            dir: &'static str,
            models: &'a Option<ModelSelection>,
            op: &'a DaemonOp,
        }
        Wire {
            dir: "",
            models: &self.models,
            op: &self.op,
        }
        .serialize(serializer)
    }
}

/// The model-affecting part of a project's config, sent with every model
/// request.
///
/// Model selection is legitimately per project — vectors are stored per
/// project and checked against that project's manifest fingerprint — but the
/// daemon is shared, so it must not decide it by reading a project directory
/// named over the socket. The client has already loaded its project config;
/// it sends these sections, and the daemon builds its per-model cache keys
/// and pool-size demands (`ops::provider_cache::model_demands`) from them.
/// They are exactly the sections those keys read; fields the keys ignore
/// travel along and stay ignored, so two projects that differ only there
/// still share every model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSelection {
    /// The embedding backend the client resolved (config + its own
    /// `ENGRAMDB_EMBEDDING_BACKEND` + CLI override), so the daemon's provider
    /// key matches the client's regardless of the daemon's own environment.
    pub backend: EmbeddingBackend,
    pub embeddings: EmbeddingsConfig,
    pub nli: NliConfig,
    pub rerank: RerankConfig,
    pub title: TitleConfig,
}

impl ModelSelection {
    /// Take the model sections out of a client's project `config`, resolving
    /// the backend against `backend_override` and this process's
    /// environment.
    pub fn from_config(config: &EngramConfig, backend_override: Option<EmbeddingBackend>) -> Self {
        Self {
            backend: crate::ops::resolve_backend(config.embeddings.backend, backend_override),
            embeddings: config.embeddings.clone(),
            nli: config.nli.clone(),
            rerank: config.rerank.clone(),
            title: config.title.clone(),
        }
    }

    /// The config the daemon resolves providers from: these sections on top
    /// of defaults. Only the model sections matter to `ProviderCache`, so the
    /// defaults elsewhere are inert.
    pub fn to_config(&self) -> EngramConfig {
        EngramConfig {
            embeddings: self.embeddings.clone(),
            nli: self.nli.clone(),
            rerank: self.rerank.clone(),
            title: self.title.clone(),
            ..EngramConfig::default()
        }
    }
}

/// A Claude Code hook invocation, as the client sends it to the daemon.
///
/// One variant per `engramdb hook <event>` subcommand, carrying that
/// subcommand's arguments. `HookCommand::Unknown` has no counterpart: an
/// unknown hook never leaves the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "hook", rename_all = "kebab-case")]
pub enum HookCall {
    PreToolUse,
    SessionStart {
        min_criticality: f64,
    },
    UserPromptSubmit,
    PostToolUse,
    SessionEnd,
    PreCompact,
    /// The Stop hook's handoff nudge. Never sent to a daemon: it reads one
    /// small file, so the round trip would cost more than it saves, and an
    /// older daemon could not parse it (no protocol bump needed).
    Stop,
}

impl HookCall {
    /// Whether this hook may be offered to a running daemon.
    pub fn delegable(&self) -> bool {
        !matches!(self, Self::Stop)
    }

    /// The subcommand name, which is also the name hook stats are kept under.
    pub fn name(&self) -> &'static str {
        match self {
            Self::PreToolUse => "pre-tool-use",
            Self::SessionStart { .. } => "session-start",
            Self::UserPromptSubmit => "user-prompt-submit",
            Self::PostToolUse => "post-tool-use",
            Self::SessionEnd => "session-end",
            Self::PreCompact => "pre-compact",
            Self::Stop => "stop",
        }
    }
}

/// The model operation a request is asking the daemon to perform.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonOp {
    /// Liveness + protocol-version handshake. Loads no models.
    Ping,
    /// Report the embedding model's dimensionality and token limit. Used by
    /// the remote embedding provider, which needs these synchronously for
    /// chunking and vector-store schema agreement.
    Meta,
    /// Embed each text; response preserves order.
    Embed { texts: Vec<String> },
    /// Classify each `(premise, hypothesis)` pair for contradiction detection.
    Classify { pairs: Vec<(String, String)> },
    /// Cross-encoder score `documents` against `query`.
    Rerank {
        query: String,
        documents: Vec<String>,
    },
    /// Generate an abstractive (T5) title for `text`. Delegated so the
    /// dominant create-path model loads once machine-wide (and is pooled)
    /// instead of being rebuilt per `create`.
    Title { text: String },
    /// Report daemon status + cumulative request metrics. Loads no models.
    Status,
    /// Report the protocol and build, answered with a `Pong`. Unlike `Ping`
    /// it is not a heartbeat: it is not counted in `ping_count` and renews
    /// no lease. The hook client sends it before every `Hook`, which would
    /// otherwise make `stats --daemon` count one heartbeat per hook. A daemon
    /// older than protocol 6 cannot parse it and closes the connection, which
    /// the client reads as `NotSent`.
    Version,
    /// Run a Claude Code hook against the daemon's warm store for the
    /// project. `dir` is the absolute directory the client was invoked in;
    /// `stdin` is the hook event JSON. Loads the embedding model only for
    /// `user-prompt-submit`'s situation classifier. `env` is the client's
    /// value of each [`HOOK_ENV_KEYS`](super::hooks::HOOK_ENV_KEYS) variable
    /// that is set; the daemon refuses the hook when its own differ.
    Hook {
        call: HookCall,
        dir: std::path::PathBuf,
        stdin: String,
        #[serde(default)]
        env: std::collections::BTreeMap<String, String>,
    },
    /// Tell the daemon's sync loop that these stores (`global`, `p:<id>`,
    /// `g:<id>`) have new local ops to push. Answered with `Pong`; never
    /// waits for the push. An empty list means every store.
    SyncHint {
        #[serde(default)]
        stores: Vec<String>,
    },
    /// Ask the daemon to exit. It acks, finishes flushing the response, then
    /// terminates (a fresh one is auto-spawned by the next MCP run).
    Shutdown,
}

/// A response frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DaemonResponse {
    /// Reply to [`DaemonOp::Ping`] and [`DaemonOp::Version`].
    Pong {
        /// Wire-protocol version ([`PROTOCOL_VERSION`]).
        version: String,
        /// Daemon binary's crate version. Separate from `version` because a
        /// release can change which models load without changing the wire.
        /// `None` from a pre-protocol-4 daemon.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        build: Option<String>,
    },
    /// Reply to [`DaemonOp::Meta`].
    Meta {
        dimensions: usize,
        max_tokens: usize,
        /// Stable id of the embedding model the daemon actually loaded
        /// (`EmbeddingProvider::model_id`), so remote providers report the
        /// daemon's true model identity for model-change detection.
        model_id: String,
    },
    /// Reply to [`DaemonOp::Embed`], one vector per input text in order.
    Embedded {
        vectors: Vec<Vec<f32>>,
        /// `model_id()` of the model that produced `vectors`. The daemon
        /// picks the model per request (a model activated with `engramdb
        /// train` can change between a client's `Meta` and its `Embed`), so
        /// the client checks it against the id it stamps vectors with and
        /// refuses vectors of another model. `None` from a daemon older than
        /// this field (no check: the declared residue for old daemons).
        /// Optional on the wire, so neither side needs a protocol bump.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_id: Option<String>,
    },
    /// Reply to [`DaemonOp::Classify`], one result per input pair in order.
    Classified { results: Vec<NliWire> },
    /// Reply to [`DaemonOp::Rerank`]: `(original_index, raw_score)` pairs.
    Reranked { scores: Vec<(usize, f32)> },
    /// Reply to [`DaemonOp::Title`]: the generated title.
    Title { title: String },
    /// Reply to [`DaemonOp::Hook`]: what the hook prints, and whether its
    /// handler succeeded.
    HookOutput { stdout: Option<String>, ok: bool },
    /// Reply to [`DaemonOp::Status`].
    Status(DaemonStatus),
    /// Reply to [`DaemonOp::Shutdown`] — sent immediately before the daemon
    /// exits.
    ShuttingDown,
    /// The daemon could not satisfy the request (e.g. model unavailable). The
    /// caller falls back to in-process handling.
    Error { message: String },
}

/// Cumulative per-op request counts, nested inside [`DaemonStatus`].
///
/// Distinct from the internal `MetricsSnapshot`, which is an in-memory counter
/// view with `total` as a computed method: `total` is an explicit field here so
/// consumers read it rather than re-deriving it.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RequestCounts {
    pub embed: u64,
    pub classify: u64,
    pub rerank: u64,
    pub meta: u64,
    pub status: u64,
    pub title: u64,
    pub total: u64,
}

impl From<crate::daemon::metrics::MetricsSnapshot> for RequestCounts {
    fn from(s: crate::daemon::metrics::MetricsSnapshot) -> Self {
        Self {
            embed: s.embed,
            classify: s.classify,
            rerank: s.rerank,
            meta: s.meta,
            status: s.status,
            title: s.title,
            total: s.total(),
        }
    }
}

/// Daemon status + cumulative request metrics. [`RequestCounts`] is cumulative
/// across daemon restarts (persisted to the global store's index).
///
/// The field layout deliberately matches what the CLI prints, so
/// `engram_cli::output` can `#[serde(flatten)]` this straight into its own
/// shape instead of unpacking and re-nesting it. That is why `version`
/// serializes as `protocol` (there is now also a `build` version, so the bare
/// name is ambiguous) and why the counters are grouped rather than seven flat
/// `requests_*` fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    #[serde(rename = "protocol")]
    pub version: String,
    /// Daemon binary's crate version — tells you it is running an older build
    /// than the CLI querying it, hence possibly stale cached models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
    pub pid: u32,
    /// Seconds since *this* daemon process started.
    pub uptime_secs: u64,
    /// Seconds since the daemon last served a request.
    pub idle_secs: u64,
    /// Models currently loaded (each embedding, NLI, reranker or T5 model
    /// counts once, however many projects share it). The name predates the
    /// per-model cache, when this counted whole per-config bundles; it stays
    /// so older clients still parse `Status`.
    pub bundles_loaded: usize,
    /// Model ids currently resident, with the pool size of a pooled model,
    /// e.g. `["embed=onnx/all-MiniLM-L12-v2-u8 x4", "title=t5 x2"]`.
    /// Answers "which models is this daemon actually serving?".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_ids: Vec<String>,
    /// Number of `Ping` requests received since this daemon process started.
    /// In-memory only — not persisted across restarts.
    pub ping_count: u64,
    /// Seconds since the last `Ping` was received, or `None` if no ping has
    /// arrived yet in this daemon's lifetime. In-memory only.
    pub last_ping_secs_ago: Option<u64>,
    pub requests: RequestCounts,
}

/// NLI class probabilities. The dominant label is recomputed client-side via
/// `NliResult::from_probs`, so it isn't transmitted.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NliWire {
    pub entailment: f32,
    pub neutral: f32,
    pub contradiction: f32,
}

/// Serialize `msg` as a single newline-terminated JSON frame and flush it.
pub async fn write_msg<W, T>(w: &mut W, msg: &T) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let mut bytes = serde_json::to_vec(msg)?;
    bytes.push(b'\n');
    w.write_all(&bytes).await?;
    w.flush().await
}

/// Hard cap on a single frame. The socket is a local IPC trust boundary; a
/// buggy or hostile peer that never sends `\n` must not be able to drive the
/// daemon (or a client) to OOM. 64 MiB is far above any legitimate frame —
/// requests carry short texts and responses carry per-memory chunk vectors.
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Read one newline-delimited JSON frame, bounded by [`MAX_FRAME_BYTES`].
///
/// Returns `Ok(None)` on a clean EOF or an empty/blank frame (peer closed
/// without sending data). Errors with `InvalidData` if a frame exceeds the
/// cap or isn't valid JSON.
pub async fn read_msg<R, T>(r: &mut R) -> std::io::Result<Option<T>>
where
    R: AsyncBufReadExt + Unpin,
    T: DeserializeOwned,
{
    read_msg_capped(r, MAX_FRAME_BYTES).await
}

/// [`read_msg`] with an explicit byte cap. Split out so the cap behavior is
/// unit-testable without allocating the 64 MiB production limit.
pub(crate) async fn read_msg_capped<R, T>(r: &mut R, max: usize) -> std::io::Result<Option<T>>
where
    R: AsyncBufReadExt + Unpin,
    T: DeserializeOwned,
{
    let too_big = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "daemon frame exceeds maximum size",
        )
    };
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let chunk = r.fill_buf().await?;
        if chunk.is_empty() {
            // EOF. A partial (newline-less) frame here is a truncated peer;
            // treat it as a clean close rather than feeding junk to serde.
            return Ok(None);
        }
        if let Some(pos) = memchr::memchr(b'\n', chunk) {
            if buf.is_empty() {
                if pos > max {
                    return Err(too_big());
                }
                let line = &chunk[..pos];
                let res = if line.iter().all(|b| b.is_ascii_whitespace()) {
                    Ok(None)
                } else {
                    serde_json::from_slice(line)
                        .map(Some)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                };
                r.consume(pos + 1);
                return res;
            }
            buf.extend_from_slice(&chunk[..pos]);
            r.consume(pos + 1);
            break;
        }
        let n = chunk.len();
        buf.extend_from_slice(chunk);
        r.consume(n);
        if buf.len() > max {
            return Err(too_big());
        }
    }
    if buf.len() > max {
        return Err(too_big());
    }
    if buf.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(None);
    }
    let msg = serde_json::from_slice(&buf)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(Some(msg))
}
