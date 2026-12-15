//! The EngramDB network server: `engramdb serve --listen`.
//!
//! One process serves every store on the machine to the person who owns it,
//! over HTTP:
//!
//! | Route | Purpose |
//! |---|---|
//! | `GET /healthz` | The process is up. |
//! | `GET /readyz` | 200 once every store was opened (and migrated) at start; 503 before. |
//! | `/mcp` | The MCP endpoint for all projects ([`engram_mcp::server::network`]). |
//! | `/mcp/p/{project}` | The same endpoint with a default project. |
//! | `/sync/v1/…` | Replication with devices ([`sync`]). |
//!
//! The process hosts its own models (one [`ProviderCache`], unloaded by the
//! sweeper after `[daemon] idle_timeout_secs` unused) and runs every store's
//! housekeeping on a schedule ([`maintenance`]). It has no authentication
//! of its own: the reverse proxy in front of it is the boundary. The `Host`
//! and `Origin` checks below exist so a browser on the same machine cannot
//! drive it; they are not access control.

pub mod maintenance;
pub mod sync;

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use engram_mcp::server::NetworkState;
use engram_mcp::EngramDbServer;
use engramdb::ops::ProviderCache;
use engramdb::storage::{FileRegistry, OpenMode, RegistryBackend};

/// What the network server lets through and how it runs, from `[server]`
/// (and `[daemon] idle_timeout_secs` for the model window).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// `Host` header allowlist: loopback names, the bound addresses and
    /// `[server] allowed_hosts`.
    pub allowed_hosts: Vec<String>,
    /// Browser origins let through. Any other request with an `Origin`
    /// header is refused.
    pub allowed_origins: Vec<String>,
    /// Largest MCP request body, in bytes.
    pub max_body_bytes: usize,
    /// Largest sync push body, in bytes.
    pub max_sync_body_bytes: usize,
    /// Largest transcript blob upload (`PUT /sync/v1/blobs/…`), in bytes.
    pub max_blob_bytes: usize,
    /// Keep every transcript copy (`[server] keep_all_transcripts`). When
    /// off, each project's maintenance pass runs its `[harvest]` retention
    /// sweep.
    pub keep_all_transcripts: bool,
    /// Also serve the daemon socket from this process
    /// (`[server] local_daemon`), so CLI runs and hooks on this host use the
    /// server's models.
    pub local_daemon: Option<LocalDaemon>,
    /// The op log settings (`[sync] segment_bytes`, `keep_ops_days`).
    pub sync: engramdb::types::SyncConfig,
    /// How long a legacy (pre-2026-07-28) MCP session may stay idle.
    pub session_keep_alive: Duration,
    /// Most stores one all-projects query fans into.
    pub fan_in_max_stores: usize,
    /// Keep each store's parsed index rows in memory (`[server]
    /// index_row_cache`).
    pub index_row_cache: bool,
    /// Keep each store's chunk vectors in memory (`[server] vector_cache`).
    pub vector_cache: bool,
    /// Return freed heap to the OS this often (`[server]
    /// heap_trim_interval_secs`); `None` turns it off.
    pub heap_trim: Option<Duration>,
    /// Embedding ingests that may run at once.
    pub max_concurrent_ingests: usize,
    /// Unload a model nobody used for this long.
    pub model_idle: Duration,
    /// Run the maintenance schedule. Off only in tests.
    pub maintenance: bool,
}

impl ServerOptions {
    /// The options `[server]` and `[daemon]` describe, with `allowed_hosts`
    /// the complete list the caller computed from the bound addresses.
    pub fn from_config(
        config: &engramdb::types::config::GlobalConfig,
        allowed_hosts: Vec<String>,
    ) -> Self {
        let s = &config.server;
        Self {
            allowed_hosts,
            allowed_origins: s.allowed_origins.clone(),
            max_body_bytes: usize::try_from(s.max_body_bytes).unwrap_or(usize::MAX),
            max_sync_body_bytes: usize::try_from(s.max_sync_body_bytes).unwrap_or(usize::MAX),
            max_blob_bytes: usize::try_from(s.max_blob_bytes).unwrap_or(usize::MAX),
            keep_all_transcripts: s.keep_all_transcripts,
            local_daemon: s.local_daemon.then(|| LocalDaemon {
                socket: engramdb::daemon::resolve_socket(None, &config.daemon),
                hooks: None,
            }),
            sync: config.sync.clone(),
            session_keep_alive: Duration::from_secs(s.mcp_session_keep_alive_secs),
            fan_in_max_stores: s.fan_in_max_stores,
            index_row_cache: s.index_row_cache,
            vector_cache: s.vector_cache,
            heap_trim: (s.heap_trim_interval_secs > 0)
                .then(|| Duration::from_secs(s.heap_trim_interval_secs)),
            max_concurrent_ingests: s.max_concurrent_ingests,
            model_idle: Duration::from_secs(config.daemon.idle_timeout_secs),
            maintenance: true,
        }
    }
}

/// The daemon socket the server also serves (`[server] local_daemon`).
#[derive(Clone)]
pub struct LocalDaemon {
    /// The socket path, resolved like every daemon client resolves it.
    pub socket: std::path::PathBuf,
    /// Runs hooks for clients on this host. The CLI crate implements it;
    /// without it, hooks run in their own process and only models are
    /// shared.
    pub hooks: Option<Arc<dyn engramdb::daemon::HookExecutor>>,
}

impl std::fmt::Debug for LocalDaemon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalDaemon")
            .field("socket", &self.socket)
            .field("hooks", &self.hooks.is_some())
            .finish()
    }
}

/// Progress of the start-up pass that opens every store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Readiness {
    /// Stores are still being opened (`done` of `total`).
    Starting { done: usize, total: usize },
    /// Every store was opened once. `failed` names the ones that would not
    /// open; the server serves the others.
    Ready { stores: usize, failed: Vec<String> },
}

/// State the non-MCP routes share.
struct AppState {
    readiness: tokio::sync::watch::Receiver<Readiness>,
    guard: RequestGuard,
}

/// The `Host` and `Origin` checks of the non-MCP routes. rmcp makes the
/// same checks for `/mcp` from the same lists.
#[derive(Debug, Clone)]
struct RequestGuard {
    hosts: Vec<(String, Option<u16>)>,
    origins: Vec<String>,
}

impl RequestGuard {
    fn new(options: &ServerOptions) -> Self {
        Self {
            hosts: options
                .allowed_hosts
                .iter()
                .filter_map(|h| split_authority(h))
                .collect(),
            origins: options
                .allowed_origins
                .iter()
                .map(|o| normalize_origin(o))
                .collect(),
        }
    }

    /// Whether `headers` pass. The refusal reason otherwise.
    fn check(&self, headers: &HeaderMap) -> Result<(), &'static str> {
        let host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(split_authority)
            .ok_or("Forbidden: missing or malformed Host header")?;
        let allowed = self.hosts.iter().any(|(h, port)| {
            *h == host.0
                && match port {
                    Some(p) => host.1 == Some(*p),
                    None => true,
                }
        });
        if !allowed {
            return Err("Forbidden: Host header is not allowed");
        }
        if let Some(origin) = headers.get(header::ORIGIN) {
            let origin = origin
                .to_str()
                .map_err(|_| "Forbidden: invalid Origin header")?;
            if !self.origins.contains(&normalize_origin(origin)) {
                return Err("Forbidden: Origin header is not allowed");
            }
        }
        Ok(())
    }
}

/// `host[:port]` → lower-case host without brackets, and the port.
fn split_authority(s: &str) -> Option<(String, Option<u16>)> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (host, port) = if let Some(rest) = s.strip_prefix('[') {
        // `[v6]` or `[v6]:port`
        let (h, after) = rest.split_once(']')?;
        let port = match after.strip_prefix(':') {
            Some(p) => Some(p.parse().ok()?),
            None if after.is_empty() => None,
            None => return None,
        };
        (h.to_string(), port)
    } else if s.matches(':').count() > 1 {
        // A bare IPv6 address, no port.
        (s.to_string(), None)
    } else if let Some((h, p)) = s.rsplit_once(':') {
        (h.to_string(), Some(p.parse().ok()?))
    } else {
        (s.to_string(), None)
    };
    Some((host.to_ascii_lowercase(), port))
}

fn normalize_origin(o: &str) -> String {
    o.trim().trim_end_matches('/').to_ascii_lowercase()
}

async fn guard_layer(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    match state.guard.check(request.headers()) {
        Ok(()) => next.run(request).await,
        Err(reason) => (StatusCode::FORBIDDEN, reason).into_response(),
    }
}

/// `GET /healthz`: the process answers.
async fn healthz() -> Response {
    json_response(StatusCode::OK, serde_json::json!({ "status": "ok" }))
}

/// `GET /readyz`: 200 once the start-up pass opened every store, with the
/// stores that failed; 503 with progress before.
async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    let readiness = state.readiness.borrow().clone();
    match readiness {
        Readiness::Starting { done, total } => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({
                "status": "starting",
                "reason": "opening_stores",
                "done": done,
                "total": total,
            }),
        ),
        Readiness::Ready { stores, failed } => json_response(
            StatusCode::OK,
            serde_json::json!({ "status": "ready", "stores": stores, "failed": failed }),
        ),
    }
}

fn json_response(status: StatusCode, body: serde_json::Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// Open every store once, so each is migrated before a request needs it and
/// `/readyz` can say when that is done. Stores open one at a time: a
/// migration rewrites a table, and the server is not ready until all are
/// done anyway.
/// How long readiness waits for one store to open (and migrate) at start.
const READY_OPEN_TIMEOUT: Duration = Duration::from_secs(120);

fn spawn_readiness(
    state: Arc<NetworkState>,
    cache: ProviderCache,
    tx: tokio::sync::watch::Sender<Readiness>,
    stop: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let stores = match state.all_stores().await {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("engramdb server: cannot list stores: {e}");
                Vec::new()
            }
        };
        let total = stores.len();
        let _ = tx.send(Readiness::Starting { done: 0, total });
        let mut failed = Vec::new();
        let mut to_scan = Vec::new();
        for (i, key) in stores.iter().enumerate() {
            // Its own task, so a store on a stalled mount cannot hold the
            // server at "starting" forever: after READY_OPEN_TIMEOUT it counts
            // as failed and the next store goes on. The open itself is left
            // running, never cancelled, because it may be inside a migration.
            let k = key.clone();
            let open = tokio::spawn(async move { k.open(OpenMode::ReadWrite).await });
            match tokio::time::timeout(READY_OPEN_TIMEOUT, open).await {
                Ok(Ok(Ok(store))) => {
                    if store.sync().is_some() {
                        to_scan.push((key.spec(), store));
                    }
                }
                Ok(Ok(Err(e))) => {
                    tracing::warn!("engramdb server: store {} did not open: {e}", key.spec());
                    failed.push(key.spec());
                }
                Ok(Err(e)) => {
                    tracing::warn!("engramdb server: store {} did not open: {e}", key.spec());
                    failed.push(key.spec());
                }
                Err(_) => {
                    tracing::warn!(
                        "engramdb server: store {} did not open within {}s; counted as failed",
                        key.spec(),
                        READY_OPEN_TIMEOUT.as_secs()
                    );
                    failed.push(key.spec());
                }
            }
            let _ = tx.send(Readiness::Starting { done: i + 1, total });
        }
        let _ = tx.send(Readiness::Ready {
            stores: total,
            failed,
        });
        // After readiness, one store at a time: memories written before
        // sync was on, or while the server was down (an editor, a CLI),
        // become ops, so devices receive them, and are embedded like an
        // edit. Not part of readiness: a scan of a large store with an
        // embed per change must not hold the server at "starting", and an
        // unscanned change replicates at the store's next maintenance pass.
        for (spec, store) in to_scan {
            if *stop.borrow() {
                break;
            }
            let engine = engramdb::sync::stores::engine_for(store, &cache).await;
            if let Err(e) = engramdb::ops::sync_apply::scan_external(&engine).await {
                tracing::warn!("engramdb server: the external-change scan of {spec} failed: {e}");
            }
        }
    })
}

/// A built server: the router and the background work behind it. Built by
/// [`Server::build`]; [`Server::serve`] runs it on listeners, and tests can
/// drive [`Server::router`] directly.
pub struct Server {
    router: axum::Router,
    cancel: tokio_util::sync::CancellationToken,
    stats: Arc<engramdb::telemetry::StatsCollector>,
    flush: Option<tokio::task::JoinHandle<()>>,
    stop_background: tokio::sync::watch::Sender<bool>,
    background: Vec<tokio::task::JoinHandle<()>>,
}

impl Server {
    /// Build the server over the global registry.
    pub async fn build(options: ServerOptions) -> anyhow::Result<Self> {
        warn_on_network_filesystem();
        let registry: Arc<dyn RegistryBackend> = Arc::new(
            FileRegistry::global()
                .map_err(|e| anyhow::anyhow!("Failed to initialize registry: {e}"))?,
        );
        Self::build_with_registry(options, registry).await
    }

    /// Build the server over `registry`.
    pub async fn build_with_registry(
        options: ServerOptions,
        registry: Arc<dyn RegistryBackend>,
    ) -> anyhow::Result<Self> {
        use rmcp::transport::streamable_http_server::{
            session::local::LocalSessionManager, StreamableHttpService,
        };

        // One stats collector and flush task for every request.
        let stats_cfg = engramdb::types::EngramConfig::default().stats;
        let stats = engramdb::telemetry::StatsCollector::new(stats_cfg.clone());
        let flush = stats.take_receiver().map(|rx| {
            engramdb::telemetry::persistence::spawn_flush_task(
                rx,
                stats_cfg.flush_interval_secs,
                stats_cfg.retention_days,
                Arc::downgrade(&stats),
            )
        });

        let (stop_background, stop_rx) = tokio::sync::watch::channel(false);
        let mut background = Vec::new();

        // The models: this process hosts them, and unloads what nobody uses.
        let provider_cache = ProviderCache::new();
        background.push(engramdb::daemon::server::spawn_model_sweeper(
            provider_cache.clone(),
            options.model_idle,
            stop_rx.clone(),
        ));
        if !engramdb::retrieval::limit_concurrent_ingests(options.max_concurrent_ingests) {
            tracing::debug!("engramdb server: the ingest limit was already set");
        }

        engramdb::storage::row_cache::set_enabled(options.index_row_cache);
        engramdb::storage::vector_cache::set_enabled(options.vector_cache);
        if let Some(interval) = options.heap_trim {
            background.push(engramdb::daemon::server::spawn_heap_trimmer(
                interval,
                stop_rx.clone(),
            ));
        }
        let state = Arc::new(NetworkState::new(registry, options.fan_in_max_stores));
        let hub = sync::SyncHub::new(state.clone(), provider_cache.clone(), &options.sync)?;
        let (ready_tx, ready_rx) =
            tokio::sync::watch::channel(Readiness::Starting { done: 0, total: 0 });
        background.push(spawn_readiness(
            state.clone(),
            provider_cache.clone(),
            ready_tx,
            stop_rx.clone(),
        ));
        if options.maintenance {
            background.push(maintenance::spawn(
                state.clone(),
                provider_cache.clone(),
                Some(hub.clone()),
                !options.keep_all_transcripts,
                stop_rx.clone(),
            ));
        }
        if let Some(local) = options.local_daemon.clone() {
            let cache = provider_cache.clone();
            let stop = stop_rx.clone();
            background.push(tokio::spawn(async move {
                tracing::info!(
                    "EngramDB: also serving the daemon socket {}",
                    local.socket.display()
                );
                if let Err(e) =
                    engramdb::daemon::serve_socket_for(local.socket, cache, local.hooks, stop).await
                {
                    tracing::warn!("EngramDB: the daemon socket is not served: {e}");
                }
            }));
        }

        let mut config = engram_mcp::server::http_server_config()
            .with_allowed_hosts(options.allowed_hosts.clone())
            .with_max_request_body_bytes(options.max_body_bytes);
        if !options.allowed_origins.is_empty() {
            config = config.with_allowed_origins(options.allowed_origins.clone());
        }
        let cancel = config.cancellation_token.clone();
        let mut sessions = LocalSessionManager::default();
        sessions.session_config.keep_alive = Some(options.session_keep_alive);
        let service = StreamableHttpService::new(
            {
                let state = state.clone();
                let stats = stats.clone();
                let provider_cache = provider_cache.clone();
                move || {
                    EngramDbServer::for_network(
                        state.clone(),
                        stats.clone(),
                        provider_cache.clone(),
                    )
                    .map_err(|e| std::io::Error::other(e.to_string()))
                }
            },
            Arc::new(sessions),
            config,
        );

        let app = Arc::new(AppState {
            readiness: ready_rx,
            guard: RequestGuard::new(&options),
        });
        let plain = axum::Router::new()
            .route("/healthz", axum::routing::get(healthz))
            .route("/readyz", axum::routing::get(readyz))
            .with_state(app.clone())
            .merge(sync::router(
                hub,
                options.max_sync_body_bytes,
                options.max_blob_bytes,
            ))
            .route_layer(axum::middleware::from_fn_with_state(app, guard_layer));
        let router = plain.nest_service("/mcp", service);

        Ok(Self {
            router,
            cancel,
            stats,
            flush,
            stop_background,
            background,
        })
    }

    /// The router, for tests that serve it themselves.
    pub fn router(&self) -> axum::Router {
        self.router.clone()
    }

    /// Serve on every listener until a signal (Ctrl-C, SIGTERM) or an
    /// accept loop fails, then shut down: stop accepting, let requests
    /// finish (bounded), stop the background work, drain the embedding
    /// ingests (bounded) and flush the stats.
    pub async fn serve(
        self,
        listeners: Vec<tokio::net::TcpListener>,
        on_ready: impl FnOnce(),
    ) -> anyhow::Result<()> {
        let ct = self.cancel.clone();
        {
            let ct = ct.clone();
            tokio::spawn(async move {
                engram_mcp::server::shutdown_signal().await;
                tracing::info!("EngramDB: shutting down (a second Ctrl-C stops at once)");
                ct.cancel();
                // The handlers replaced the default action of the signal, so
                // a second one must still be able to stop a shutdown that
                // hangs.
                engram_mcp::server::shutdown_signal().await;
                std::process::exit(130);
            });
        }
        on_ready();

        let mut loops = tokio::task::JoinSet::new();
        for listener in listeners {
            let router = self.router.clone();
            let ct = ct.clone();
            loops.spawn(async move {
                axum::serve(listener, router)
                    .with_graceful_shutdown(async move { ct.cancelled().await })
                    .await
            });
        }
        let mut first_err: Option<anyhow::Error> = None;
        let mut stopping: Option<std::pin::Pin<Box<tokio::time::Sleep>>> = None;
        loop {
            let joined = tokio::select! {
                joined = loops.join_next() => match joined {
                    Some(j) => j,
                    None => break,
                },
                () = ct.cancelled(), if stopping.is_none() => {
                    // Graceful shutdown waits for in-flight requests; a
                    // stalled client or a long tool call must not hold it
                    // forever.
                    stopping = Some(Box::pin(tokio::time::sleep(
                        engram_mcp::server::SHUTDOWN_STARTUP_WAIT,
                    )));
                    continue;
                }
                () = async { stopping.as_mut().unwrap().as_mut().await }, if stopping.is_some() => {
                    tracing::warn!(
                        "EngramDB: requests still running {}s after shutdown began; stopping them",
                        engram_mcp::server::SHUTDOWN_STARTUP_WAIT.as_secs()
                    );
                    loops.abort_all();
                    while loops.join_next().await.is_some() {}
                    break;
                }
            };
            let result = match joined {
                Ok(r) => r.map_err(anyhow::Error::from),
                Err(e) => Err(anyhow::Error::from(e)),
            };
            if let Err(e) = result {
                ct.cancel();
                first_err.get_or_insert(e);
            }
        }
        self.shutdown().await;
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// The shutdown steps after the listeners stopped: background work
    /// (maintenance finishes the store it is on, bounded), ingests (bounded),
    /// stats.
    pub async fn shutdown(self) {
        self.cancel.cancel();
        let _ = self.stop_background.send(true);
        for handle in self.background {
            let mut handle = handle;
            if tokio::time::timeout(engram_mcp::server::SHUTDOWN_STARTUP_WAIT, &mut handle)
                .await
                .is_err()
            {
                handle.abort();
            }
        }
        let left =
            engramdb::retrieval::drain_ingests(engram_mcp::server::SHUTDOWN_DRAIN_WAIT).await;
        if left > 0 {
            tracing::warn!(
                "EngramDB: {left} memory embedding(s) still running at shutdown; those memories \
                 have no vectors yet — run `engramdb reindex --embeddings-only`"
            );
        }
        // Dropping the collector closes its channel, so the flush task
        // drains and exits. Bounded: a request's server that outlives the
        // listeners keeps a clone, and the channel would never close.
        drop(self.router);
        drop(self.stats);
        if let Some(h) = self.flush {
            let _ = tokio::time::timeout(Duration::from_secs(5), h).await;
        }
    }
}

/// Warn when the data directory is on a network filesystem. The write lock
/// (`flock`), the op log (fsync, rename) and the atomic file writes need a
/// local one. A warning, not a refusal: the user owns the machine.
fn warn_on_network_filesystem() {
    let Ok(dir) = engramdb::storage::paths::global_data_dir() else {
        return;
    };
    if let Some(kind) = engramdb::storage::volume::network_filesystem(&dir) {
        tracing::warn!(
            "EngramDB: the data directory {} is on a network filesystem ({kind}). \
             Locks, the op log and atomic writes need a local filesystem; \
             move it (ENGRAMDB_DATA_DIR) to a local disk.",
            dir.display()
        );
    }
}

/// Build and run the network server on `listeners`.
pub async fn run(
    listeners: Vec<tokio::net::TcpListener>,
    options: ServerOptions,
    on_ready: impl FnOnce(),
) -> anyhow::Result<()> {
    Server::build(options)
        .await?
        .serve(listeners, on_ready)
        .await
}

#[cfg(test)]
mod tests;

// Test isolation: point the data and config dirs at per-process temp dirs
// before any test runs (see `engram-test-support`).
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn arm_test_isolation() {
    engram_test_support::arm();
}

/// The `#[ctor]` above really ran in this test binary.
#[cfg(test)]
#[test]
fn the_data_and_config_dirs_are_isolated() {
    engram_test_support::assert_isolated(
        &engramdb::storage::paths::global_data_dir().unwrap(),
        &engramdb::storage::paths::global_config_dir().unwrap(),
    );
}
