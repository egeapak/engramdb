//! The transports: stdio (`run_stdio`, with deferred startup and the
//! abandoned-probe filter), streamable HTTP (`run_http`), and the shutdown
//! sequence they share.

use super::*;

// ---------------------------------------------------------------------------
// Server startup helpers
// ---------------------------------------------------------------------------

/// Start the MCP server with stdio transport.
///
/// **The handshake is answered before any startup work runs.** Claude Code
/// opens a stdio server with a `server/discover` probe and a short timeout.
/// The startup work in [`EngramDbServer::run_startup`] resolves the embedding
/// providers, which on a cold start spawns the shared daemon or loads ONNX
/// in-process — about 3 s. When that ran before `serve`, nothing read stdin
/// for those seconds, the probe timed out, and the session lost every tool
/// (see [`DiscoverProbeFilter`] for why the retry failed too). Now the work
/// runs in a background task, and tool calls and resource reads wait for it
/// (see [`serve_with_deferred_startup`]).
///
/// A Ctrl-C or SIGTERM ends the session the way a closed stdin does, with
/// shorter waits ([`ShutdownLimits::SIGNAL`]): the memory created just before
/// still gets its vectors. That also holds for one that arrives while the
/// session is already ending, and a second one exits at once
/// ([`watch_signals`]). It returns
/// `Some(exit code)` after a signal, and the caller
/// must leave through [`std::process::exit`]: the read of the still-open
/// stdin blocks a runtime thread, so returning from `main` would hang.
pub async fn run_stdio(
    dir: PathBuf,
    embedding_backend: Option<EmbeddingBackend>,
) -> anyhow::Result<Option<i32>> {
    let signalled = watch_signals();
    let stats_cfg = engramdb::types::EngramConfig::default().stats;
    let stats = engramdb::telemetry::StatsCollector::new(stats_cfg.clone());

    // Drain the collector's persistence channel into the per-project
    // index tables in the background. Capture the JoinHandle so we can
    // await it on shutdown — without this, tokio runtime teardown
    // cancels mid-`append_events` and tail events are lost.
    let flush_handle = stats.take_receiver().map(|rx| {
        engramdb::telemetry::persistence::spawn_flush_task(
            rx,
            stats_cfg.flush_interval_secs,
            stats_cfg.retention_days,
            Arc::downgrade(&stats),
        )
    });

    let mut server = EngramDbServer::new_with_stats(dir, embedding_backend, stats.clone())?;
    // Before the handshake, so the first `tools/list` already carries the
    // alwaysLoad `_meta`. Reading config.toml is cheap; the slow startup work
    // stays deferred.
    let always_load = server.configured_always_load().await;
    server.set_always_load(&always_load);
    let (stdin, stdout) = rmcp::transport::io::stdio();
    let transport = DiscoverProbeFilter::new(rmcp::transport::async_rw::AsyncRwTransport::<
        rmcp::RoleServer,
        _,
        _,
    >::new(stdin, stdout));
    let reembed = server.legacy_reembed_task();
    let serving = serve_with_deferred_startup(server, transport, |server| async move {
        server.run_startup().await
    });
    let (service, startup) = tokio::select! {
        served = serving => served?,
        // No handshake yet, so no call has been answered: nothing to finish.
        code = signal_seen(signalled.clone()) => return Ok(Some(code)),
    };
    // `serve` consumes the server; the running service owns the remaining
    // `Arc<StatsCollector>` baked into it. `waiting` takes ownership and
    // consumes `service` on completion, so by the time it returns the rmcp
    // service has already dropped its clone; `finish_session` handles the
    // rest.
    // A `JoinError` (the rmcp service task panicked or was cancelled) still
    // runs the shutdown sequence: the ingest drain and the stats flush must
    // not depend on how the session ended. The error is returned after.
    let stop = service.cancellation_token();
    let mut waiting = std::pin::pin!(service.waiting());
    let waited = tokio::select! {
        waited = &mut waiting => waited.map(drop),
        _ = signal_seen(signalled.clone()) => {
            tracing::info!("EngramDB: stopped by a signal; finishing background work");
            stop.cancel();
            let _ = tokio::time::timeout(ShutdownLimits::SIGNAL.startup, waiting).await;
            Ok(())
        }
    };
    finish_session_or_signal(&signalled, startup, &[&reembed], stats, flush_handle).await;
    let code = *signalled.borrow();
    if code.is_none() {
        waited?;
    }
    Ok(code)
}

/// How long the shutdown sequence lets unfinished deferred startup work run.
///
/// Startup can be inside a schema migration (`reindex_with` carries an
/// unparseable file's row across the table clear in memory), and cancelling
/// it at an arbitrary await could lose that row; a bounded wait is cheap.
pub const SHUTDOWN_STARTUP_WAIT: std::time::Duration = std::time::Duration::from_secs(15);

/// How long the shutdown sequence waits for background work tool calls
/// started (the startup re-embed and in-flight ingests).
pub const SHUTDOWN_DRAIN_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// How long the shutdown sequence waits for the stats flush task.
const SHUTDOWN_FLUSH_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// The bound of each step of [`finish_session`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShutdownLimits {
    startup: std::time::Duration,
    drain: std::time::Duration,
    flush: std::time::Duration,
}

impl ShutdownLimits {
    /// After the client closed the session.
    const SESSION: Self = Self {
        startup: SHUTDOWN_STARTUP_WAIT,
        drain: SHUTDOWN_DRAIN_WAIT,
        flush: SHUTDOWN_FLUSH_WAIT,
    };
    /// After a signal: whoever sent it expects the process to be gone soon,
    /// and may follow it with a SIGKILL. A second signal in this time exits
    /// at once ([`watch_signals`]).
    const SIGNAL: Self = Self {
        startup: std::time::Duration::from_secs(1),
        drain: std::time::Duration::from_secs(5),
        flush: std::time::Duration::from_secs(1),
    };
}

/// The shutdown sequence after the MCP session ended, in this order:
///
/// 1. **Startup** (≤ [`SHUTDOWN_STARTUP_WAIT`]): let unfinished deferred
///    startup finish; abort it only past the bound.
/// 2. **Drain** (≤ [`SHUTDOWN_DRAIN_WAIT`]): background work — the
///    startup re-embed of stores that
///    skipped 0.11 (stopped past the bound, it runs again at the next
///    start) and the detached ingest tasks
///    (`engramdb::retrieval::drain_ingests`), waited for together. This is the
///    one place further drains belong.
/// 3. **Stats flush** (≤ [`SHUTDOWN_FLUSH_WAIT`]): close the collector's
///    channel, then await the flush task. Closed, not only dropped: a call
///    or an ingest that outlived step 2 still holds a stats `Arc`.
///
/// [`finish_session_or_signal`] is the same with the shorter limits once a
/// signal arrives.
#[cfg(test)]
pub(crate) async fn finish_session(
    startup: tokio::task::JoinHandle<()>,
    background: &[&BackgroundTask],
    stats: Arc<engramdb::telemetry::StatsCollector>,
    flush_handle: Option<tokio::task::JoinHandle<()>>,
) {
    let (_never, signalled) = tokio::sync::watch::channel(None);
    finish_session_or_signal(&signalled, startup, background, stats, flush_handle).await
}

/// Ends when a shutdown step has used up its time: its [`ShutdownLimits::SESSION`]
/// limit, or its [`ShutdownLimits::SIGNAL`] limit counted from the signal,
/// whichever comes first.
async fn step_limit(
    signalled: tokio::sync::watch::Receiver<Option<i32>>,
    step: fn(&ShutdownLimits) -> std::time::Duration,
) {
    tokio::select! {
        () = tokio::time::sleep(step(&ShutdownLimits::SESSION)) => {}
        () = async {
            signal_seen(signalled).await;
            tokio::time::sleep(step(&ShutdownLimits::SIGNAL)).await;
        } => {}
    }
}

/// The steps of [`finish_session`], each cut to the signal's limit when one
/// arrived before it or arrives during it.
async fn finish_session_or_signal(
    signalled: &tokio::sync::watch::Receiver<Option<i32>>,
    mut startup: tokio::task::JoinHandle<()>,
    background: &[&BackgroundTask],
    stats: Arc<engramdb::telemetry::StatsCollector>,
    flush_handle: Option<tokio::task::JoinHandle<()>>,
) {
    let limit =
        |step: fn(&ShutdownLimits) -> std::time::Duration| step_limit(signalled.clone(), step);
    // 1. Startup.
    tokio::select! {
        biased;
        _ = &mut startup => {}
        () = limit(|l| l.startup) => {
            tracing::warn!(
                "EngramDB: startup work still running after the session ended; stopping it"
            );
            startup.abort();
            let _ = startup.await;
        }
    }

    // 2. Drain: background work. The startup re-embed and the detached
    // ingests (`create`/`update` with `embed_async`) run concurrently, so
    // both share the one bound.
    let (_, left) = tokio::join!(
        futures_util::future::join_all(background.iter().map(|t| t.wait_until(limit(|l| l.drain)))),
        async {
            tokio::select! {
                left = engramdb::retrieval::drain_ingests(ShutdownLimits::SESSION.drain) => left,
                // Asks only how many are left.
                () = limit(|l| l.drain) => {
                    engramdb::retrieval::drain_ingests(std::time::Duration::ZERO).await
                }
            }
        },
    );
    if left > 0 {
        tracing::warn!(
            "EngramDB: {left} memory embedding(s) still running after the session ended; \
             those memories have no vectors yet — run `engramdb reindex --embeddings-only`"
        );
    }

    // 3. Stats flush.
    stats.close();
    drop(stats);
    if let Some(h) = flush_handle {
        // Bounded, so a write that hangs cannot keep the process; legitimate
        // flushes complete in milliseconds.
        tokio::select! {
            biased;
            _ = h => {}
            () = limit(|l| l.flush) => {}
        }
    }
}

/// Serve `server` on `transport` while `startup` runs in a background task.
///
/// `startup` gets a clone of the server and starts before the handshake, so
/// the two run concurrently: `initialize` (or `server/discover`), the list
/// calls and `ping` are answered at once, whatever `startup` is doing. Tool
/// calls and resource reads wait until `startup` finishes, so they still run
/// against a fully set-up project, exactly as when startup ran first. If
/// `startup` fails, those calls return its error instead of running.
///
/// Returns once the handshake is done, with the startup task's handle. The
/// caller aborts it when the session ends.
pub(super) async fn serve_with_deferred_startup<T, F, Fut>(
    mut server: EngramDbServer,
    transport: T,
    startup: F,
) -> anyhow::Result<(
    rmcp::service::RunningService<rmcp::RoleServer, EngramDbServer>,
    tokio::task::JoinHandle<()>,
)>
where
    T: rmcp::transport::Transport<rmcp::RoleServer> + 'static,
    F: FnOnce(EngramDbServer) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>> + Send + 'static,
{
    let (status_tx, status_rx) = tokio::sync::watch::channel(StartupStatus::Pending);
    server.startup = status_rx;
    let work = startup(server.clone());
    let startup_task = tokio::spawn(async move {
        let status = match work.await {
            Ok(()) => StartupStatus::Ready,
            Err(e) => {
                tracing::error!("EngramDB: startup failed: {e:#}");
                StartupStatus::Failed(format!("{e:#}"))
            }
        };
        // Fails only when every receiver is gone, i.e. nobody is waiting.
        let _ = status_tx.send(status);
    });
    match server.serve(transport).await {
        Ok(service) => Ok((service, startup_task)),
        Err(e) => {
            startup_task.abort();
            Err(e.into())
        }
    }
}

/// How long [`DiscoverProbeFilter`] waits after a `server/discover` opener for
/// an `initialize` that shows the probe was abandoned.
const ABANDONED_PROBE_WINDOW: std::time::Duration = std::time::Duration::from_millis(25);

/// A stdio transport wrapper that drops a `server/discover` probe the client
/// has already given up on.
///
/// **This worked around rmcp 3.4.0 behavior**, which rmcp 3.8 fixed (see
/// `rmcp_answers_an_abandoned_discover_probe`): the session lock described
/// next is gone, but rmcp still *answers* the stale probe, and that response
/// alone makes Claude Code drop the connection — so the filter stays.
///
/// Under rmcp 3.4.0, when the first request on a
/// connection is anything but `initialize`, rmcp's `serve_server` marks the
/// whole session as the 2026-07-28 inline lifecycle
/// (`Peer::require_request_metadata`), and nothing clears that mark. A later
/// `initialize` on the same connection is answered, but every request after
/// it is then rejected unless it carries the modern per-request `_meta`
/// ("request _meta is missing or has malformed required fields:
/// io.modelcontextprotocol/protocolVersion, …").
///
/// That is exactly what a client in "probe, then fall back" mode produces
/// when the server is slow to read stdin. Claude Code (and rmcp's own
/// `ClientLifecycleMode::Auto`) sends `server/discover`; on a timeout it sends
/// a legacy `initialize` on the same pipe. A server that only then starts
/// reading finds the stale probe first, answers it (the client reports
/// "Received a response for an unknown message ID" and drops the
/// connection), and is left expecting modern `_meta` that the legacy client
/// never sends.
///
/// So when the first message is a `server/discover` request, this wrapper
/// waits up to [`ABANDONED_PROBE_WINDOW`] for the next message. If that is an
/// `initialize`, the client has abandoned the probe: it is dropped unanswered
/// (the client stopped waiting for its response) and the session starts on
/// the legacy lifecycle the client chose. Anything else is delivered in
/// order behind the probe, so a client that really uses `server/discover`
/// pays at most the window once.
///
/// Serving the handshake before the slow startup work (see [`run_stdio`])
/// removes the usual cause of a late probe; this covers the rest (an
/// overloaded machine, a stalled disk).
pub(super) struct DiscoverProbeFilter<T> {
    inner: T,
    first_checked: bool,
    queued: Option<ClientJsonRpcMessage>,
    eof: bool,
}

impl<T> DiscoverProbeFilter<T> {
    pub(super) fn new(inner: T) -> Self {
        Self {
            inner,
            first_checked: false,
            queued: None,
            eof: false,
        }
    }
}

fn is_client_request(msg: &ClientJsonRpcMessage, pred: impl Fn(&ClientRequest) -> bool) -> bool {
    matches!(msg, JsonRpcMessage::Request(req) if pred(&req.request))
}

impl<T> rmcp::transport::Transport<rmcp::RoleServer> for DiscoverProbeFilter<T>
where
    T: rmcp::transport::Transport<rmcp::RoleServer>,
{
    type Error = T::Error;

    fn send(
        &mut self,
        item: ServerJsonRpcMessage,
    ) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send + 'static {
        self.inner.send(item)
    }

    async fn receive(&mut self) -> Option<ClientJsonRpcMessage> {
        if let Some(msg) = self.queued.take() {
            return Some(msg);
        }
        if self.eof {
            return None;
        }
        let msg = self.inner.receive().await?;
        if std::mem::replace(&mut self.first_checked, true)
            || !is_client_request(&msg, |r| matches!(r, ClientRequest::DiscoverRequest(_)))
        {
            return Some(msg);
        }
        // `receive` is cancel-safe for rmcp's stdio transport (a partial line
        // stays buffered), so timing it out loses nothing.
        match tokio::time::timeout(ABANDONED_PROBE_WINDOW, self.inner.receive()).await {
            Ok(Some(next))
                if is_client_request(&next, |r| {
                    matches!(r, ClientRequest::InitializeRequest(_))
                }) =>
            {
                tracing::info!(
                    "EngramDB: dropping an abandoned server/discover probe; \
                     the client fell back to initialize"
                );
                return Some(next);
            }
            Ok(Some(next)) => self.queued = Some(next),
            Ok(None) => self.eof = true,
            Err(_elapsed) => {}
        }
        Some(msg)
    }

    fn close(&mut self) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send {
        self.inner.close()
    }
}

/// Configuration for the streamable-HTTP transport.
///
/// **Every request that carries an `Origin` header is refused** (403). The
/// MCP specification requires servers to validate `Origin`, and this server
/// has no authentication while serving the user's memories and conversation
/// history. Browsers always send `Origin` on a cross-site request; MCP
/// clients (Claude Code, other CLI and desktop clients) send none, so they are
/// unaffected. rmcp leaves this check off by default for backward
/// compatibility; `enforce_origin_validation` with no allowed origins turns it
/// on. The `Host` check that rmcp does enable by default (loopback names only)
/// stays in place and is the DNS-rebinding guard; this one also covers a page
/// that reaches `127.0.0.1` directly.
///
/// To let a specific browser-based client in, list its origin with
/// `with_allowed_origins` rather than removing the check.
pub fn http_server_config() -> rmcp::transport::streamable_http_server::StreamableHttpServerConfig {
    rmcp::transport::streamable_http_server::StreamableHttpServerConfig::default()
        .enforce_origin_validation()
}

/// What the network server lets through, from `[server]`.
#[derive(Debug, Clone)]
pub struct HttpOptions {
    /// `Host` header allowlist (loopback names, bound IPs, listed names).
    pub allowed_hosts: Vec<String>,
    /// Browser origins let through. Empty: every request with an `Origin`
    /// header is refused.
    pub allowed_origins: Vec<String>,
    /// Largest MCP request body, in bytes.
    pub max_body_bytes: usize,
}

/// How soon after the first signal the other one still belongs to the same
/// request to stop: some clients send SIGINT and SIGTERM in a row.
const SIGNAL_PAIR_WINDOW: std::time::Duration = std::time::Duration::from_secs(1);

/// Watch for Ctrl-C and SIGTERM for the rest of the process: the first one
/// puts its exit code in the channel, and the next request to stop
/// ([`ShutdownSignals::recv_second`]) exits at once.
fn watch_signals() -> tokio::sync::watch::Receiver<Option<i32>> {
    let (tx, rx) = tokio::sync::watch::channel(None);
    let mut signals = ShutdownSignals::listen();
    tokio::spawn(async move {
        let first = signals.recv().await;
        let _ = tx.send(Some(first));
        std::process::exit(signals.recv_second(first).await);
    });
    rx
}

/// Resolves with the exit code once a signal arrived; never when none does.
async fn signal_seen(mut signalled: tokio::sync::watch::Receiver<Option<i32>>) -> i32 {
    let code = signalled
        .wait_for(Option::is_some)
        .await
        .ok()
        .and_then(|c| *c);
    match code {
        Some(code) => code,
        None => std::future::pending().await,
    }
}

/// Listens for Ctrl-C, and SIGTERM on Unix. Keep one for the whole life of
/// the server: a new listener does not see a signal that arrived before it
/// existed, so one per wait would miss a signal between two waits.
pub struct ShutdownSignals {
    #[cfg(unix)]
    interrupt: Option<tokio::signal::unix::Signal>,
    #[cfg(unix)]
    terminate: Option<tokio::signal::unix::Signal>,
    #[cfg(windows)]
    ctrl_c: Option<tokio::signal::windows::CtrlC>,
}

impl ShutdownSignals {
    /// Install the handlers. One that cannot be installed is warned about and
    /// never fires: the server then runs until it is killed. Call it inside a
    /// tokio runtime.
    pub fn listen() -> Self {
        fn installed<T>(name: &str, handler: std::io::Result<T>) -> Option<T> {
            handler
                .map_err(|e| tracing::warn!("cannot listen for {name} ({e})"))
                .ok()
        }
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            Self {
                interrupt: installed("Ctrl-C", signal(SignalKind::interrupt())),
                terminate: installed("SIGTERM", signal(SignalKind::terminate())),
            }
        }
        #[cfg(windows)]
        Self {
            ctrl_c: installed("Ctrl-C", tokio::signal::windows::ctrl_c()),
        }
    }

    /// Resolves on the next request to stop, called right after `first` came:
    /// the other signal within [`SIGNAL_PAIR_WINDOW`] still belongs to that
    /// one. The handlers replace the signals' default action, so a server
    /// must exit on this one, or only a SIGKILL could stop a shutdown that
    /// hangs.
    pub async fn recv_second(&mut self, first: i32) -> i32 {
        let at = tokio::time::Instant::now();
        let code = self.recv().await;
        if code != first && at.elapsed() < SIGNAL_PAIR_WINDOW {
            return self.recv().await;
        }
        code
    }

    /// Resolves on the next signal with the exit code a shell gives a process
    /// that the signal ended (128 + its number).
    pub async fn recv(&mut self) -> i32 {
        #[cfg(unix)]
        {
            use tokio::signal::unix::Signal;
            async fn next(signal: &mut Option<Signal>) {
                if let Some(signal) = signal {
                    if signal.recv().await.is_some() {
                        return;
                    }
                }
                std::future::pending().await
            }
            tokio::select! {
                () = next(&mut self.interrupt) => 130,
                () = next(&mut self.terminate) => 143,
            }
        }
        #[cfg(windows)]
        {
            if let Some(ctrl_c) = &mut self.ctrl_c {
                if ctrl_c.recv().await.is_some() {
                    return 130;
                }
            }
            std::future::pending().await
        }
    }
}

/// Run the MCP server over streamable HTTP at `/mcp` on every listener.
///
/// The caller binds the listeners (`serve --listen` resolves its addresses and
/// binds them before any startup work, so a wrong address fails at once).
/// `options.allowed_hosts` is the `Host` header allowlist (rmcp's
/// DNS-rebinding check), built by the caller: the loopback names, the bound
/// IPs and the host names it was given. `dir` is the project `/mcp` serves. `on_ready`
/// runs once, after the startup work succeeded and just before the listeners
/// start accepting (the CLI prints its startup line there).
///
/// Ctrl-C (and SIGTERM on Unix) stops accepting, waits for in-flight
/// requests (at most [`SHUTDOWN_STARTUP_WAIT`]), then runs the shutdown:
/// in-flight ingests are drained and the stats flushed. A second signal
/// exits at once.
pub async fn run_http(
    dir: PathBuf,
    listeners: Vec<tokio::net::TcpListener>,
    options: HttpOptions,
    embedding_backend: Option<EmbeddingBackend>,
    on_ready: impl FnOnce(),
) -> anyhow::Result<()> {
    use rmcp::transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpService,
    };
    use std::sync::Arc;

    // One process-global stats collector shared across every per-connection
    // server instance. Hydrate once and spawn a single flush task.
    let stats_cfg = engramdb::types::EngramConfig::default().stats;
    let stats = engramdb::telemetry::StatsCollector::new(stats_cfg.clone());
    let flush_handle = stats.take_receiver().map(|rx| {
        engramdb::telemetry::persistence::spawn_flush_task(
            rx,
            stats_cfg.flush_interval_secs,
            stats_cfg.retention_days,
            Arc::downgrade(&stats),
        )
    });

    // One process-wide model cache + daemon handle shared across every
    // per-connection server, so the embedding model loads once (or the
    // daemon is probed/spawned once) for the whole process rather than per
    // HTTP connection.
    let provider_cache = ops::ProviderCache::new();
    let daemon: Arc<engramdb::daemon::DaemonCell> = Arc::new(engramdb::daemon::DaemonCell::new());

    // Resolve hierarchy eagerly once: subsequent per-connection server
    // instances share the registry, so registration only happens once.
    //
    // The embedding-model-change policy is evaluated here as well. The
    // per-connection servers built by the factory closure below are
    // short-lived and never run startup logic, so without this every SSE
    // connection would silently skip the check (no embedding notice)
    // and `auto` mode would never re-embed. Mirror `run_stdio`: compute the
    // warning (and auto-reindex if requested) exactly once, then seed every
    // per-connection server with the resulting warning. The warmup server
    // shares the process-wide model cache / daemon so the check (and any
    // auto-reindex) reuse the same providers the connections will.
    //
    // Unlike stdio, this runs before the listeners accept: an HTTP client is
    // not probing a pipe on a short timeout, and a connection made during
    // startup only queues in the bound listener's backlog.
    let embedding_warning = {
        let warmup = EngramDbServer::new_with_stats(dir.clone(), embedding_backend, stats.clone())?
            .with_shared_model_caches(provider_cache.clone(), daemon.clone());
        warmup.run_startup().await?;
        (
            warmup.embedding_notice.get(),
            warmup.configured_always_load().await,
            // Shared by every connection, so the one-time registration
            // notice reaches the first session that can see it, once.
            warmup.registration_notice.clone(),
            // The startup re-embed the warmup's `run_startup` started:
            // drained at shutdown like the stdio session's.
            warmup.legacy_reembed_task(),
        )
    };
    let (embedding_warning, always_load, registration_notice, reembed) = embedding_warning;

    let mut config = http_server_config()
        .with_allowed_hosts(options.allowed_hosts)
        .with_max_request_body_bytes(options.max_body_bytes);
    if !options.allowed_origins.is_empty() {
        config = config.with_allowed_origins(options.allowed_origins);
    }
    let ct = config.cancellation_token.clone();
    let service = StreamableHttpService::new(
        {
            let stats = stats.clone();
            let embedding_warning = embedding_warning.clone();
            let provider_cache = provider_cache.clone();
            let daemon = daemon.clone();
            let always_load = always_load.clone();
            let registration_notice = registration_notice.clone();
            move || {
                let mut server =
                    EngramDbServer::new_with_stats(dir.clone(), embedding_backend, stats.clone())
                        .map(|s| s.with_shared_model_caches(provider_cache.clone(), daemon.clone()))
                        .map_err(|e| std::io::Error::other(e.to_string()))?;
                // A notice per connection: each session's instructions
                // carry the warning, not only the first one's.
                server.embedding_notice = Arc::new(StartupNotice::new(embedding_warning.clone()));
                server.registration_notice = registration_notice.clone();
                server.set_always_load(&always_load);
                Ok(server)
            }
        },
        Arc::new(LocalSessionManager::default()),
        config,
    );

    let router = axum::Router::new().nest_service("/mcp", service);

    // A long-lived server is stopped by a signal. Without this, the signal
    // killed the process and the drain and flush below never ran.
    {
        let ct = ct.clone();
        let mut signals = ShutdownSignals::listen();
        tokio::spawn(async move {
            let first = signals.recv().await;
            tracing::info!("EngramDB: shutting down (a second Ctrl-C stops at once)");
            ct.cancel();
            std::process::exit(signals.recv_second(first).await);
        });
    }
    on_ready();

    // One accept loop per listener, all sharing the router (and so the model
    // cache and the session manager). The first loop to fail stops the rest,
    // so the shutdown below runs once for the whole process.
    let mut loops = tokio::task::JoinSet::new();
    for listener in listeners {
        let router = router.clone();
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
                // Graceful shutdown waits for in-flight requests; a stalled
                // client or a long tool call must not hold it forever.
                stopping = Some(Box::pin(tokio::time::sleep(SHUTDOWN_STARTUP_WAIT)));
                continue;
            }
            () = async { stopping.as_mut().unwrap().as_mut().await }, if stopping.is_some() => {
                tracing::warn!(
                    "EngramDB: requests still running {}s after shutdown began; stopping them",
                    SHUTDOWN_STARTUP_WAIT.as_secs()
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

    // In-flight ingests (`create`/`update` embed in the background) and the
    // startup re-embed, bounded like the stdio shutdown's drain step (a
    // re-embed still running then is aborted; its finished batches stay).
    let (left, ()) = tokio::join!(
        engramdb::retrieval::drain_ingests(SHUTDOWN_DRAIN_WAIT),
        reembed.wait(SHUTDOWN_DRAIN_WAIT)
    );
    if left > 0 {
        tracing::warn!(
            "EngramDB: {left} memory embedding(s) still running at shutdown; those memories \
             have no vectors yet — run `engramdb reindex --embeddings-only`"
        );
    }

    // Closing the channel triggers the flush task to drain any buffered
    // events and exit cleanly, also when a per-connection `EngramDbServer`
    // clone outlives `axum::serve` (e.g. via `LocalSessionManager`
    // retention). Then await the task so tokio runtime teardown doesn't
    // cancel it mid-`append_events`; bounded, in case a write hangs.
    stats.close();
    if let Some(h) = flush_handle {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), h).await;
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
