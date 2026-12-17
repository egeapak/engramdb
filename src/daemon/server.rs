//! The daemon process: loads each model once and serves inference.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncWrite, BufReader};

use super::hooks::{HookExecutor, HookTelemetry};
use super::metrics::{self, Counters};
use super::protocol::{
    read_msg, write_msg, DaemonOp, DaemonRequest, DaemonResponse, DaemonStatus, NliWire,
    PROTOCOL_VERSION,
};
use crate::ops::{EngineProviders, ProviderCache};

/// Snapshot is persisted to the global store at least this often while the
/// daemon runs (plus on idle-exit and on graceful shutdown), so `stats
/// --daemon` stays reasonably fresh even without a clean shutdown.
const PERSIST_INTERVAL: Duration = Duration::from_secs(300);

/// How long a single connection may sit idle (no request frame) before the
/// server closes it. Comfortably above the client's one-round-trip usage
/// and its 60s request timeout; see the guard in `handle_conn`.
const CONN_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// How long the daemon runs without activity, and how long a model stays
/// loaded without use.
#[derive(Debug, Clone, Copy)]
pub struct DaemonOptions {
    /// Exit after this long with no request and no open connection.
    pub idle_timeout: Duration,
    /// Unload a model after this long with no request for it and no lease
    /// renewal (a heartbeat `Ping` carrying a model selection that uses it),
    /// and shrink a shared pool once its largest request is this old.
    ///
    /// This is the "close" of a project: the daemon knows model selections,
    /// not projects, so when the last session using a model ends, its
    /// heartbeats stop and the model is unloaded one window later. Before
    /// this, every selection ever served stayed loaded until the daemon
    /// exited — and the heartbeats of any other session kept it from exiting.
    pub bundle_idle_timeout: Duration,
    /// Run the device sync loop (`crate::sync::agent`) while `[remote] url`
    /// is set. On for `engramdb daemon run`; off in tests.
    pub sync_loop: bool,
}

impl DaemonOptions {
    /// The production shape: a model is unloaded after the same idle window
    /// that would stop the whole daemon. The heartbeat renews leases every
    /// `heartbeat_interval(idle)`, at least twice per window, so a live but
    /// quiet session never loses its models.
    pub fn from_idle_timeout(idle_timeout: Duration) -> Self {
        Self {
            idle_timeout,
            bundle_idle_timeout: idle_timeout,
            sync_loop: false,
        }
    }
}

/// Return freed heap pages to the OS.
///
/// glibc keeps freed memory in its arenas and returns only the top of the
/// main heap on its own. The daemon frees large blocks in bursts (a whole
/// model on eviction), and serves requests from many blocking threads,
/// each with its own arena — so without a trim the RSS after an unload stays
/// near its peak. Other allocators (macOS, musl) return memory themselves.
fn release_free_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim` takes no pointers and is safe to call from any
    // thread at any time; it only walks the allocator's own free lists.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Fix glibc's mmap threshold for the daemon process.
///
/// glibc serves a large allocation with `mmap` (returned to the OS on free)
/// only above a threshold, and raises that threshold — up to 32 MiB — each
/// time such a block is freed. Unloading a model frees exactly those
/// blocks (weights, activation buffers), so after the first unload the
/// next model's large blocks came from the heap instead, where they
/// fragmented and `malloc_trim` could not return them: the open/close bench
/// measured the heap after a close climbing from 19 to ~52 MiB over eight
/// cycles (to ~105 MiB under heavier load). Setting the threshold
/// explicitly turns the adjustment off; with it the heap after a close
/// stayed at 19–22 MiB.
fn fix_mmap_threshold() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `mallopt` only sets an allocator parameter; it is safe to
    // call at any time from any thread.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 256 * 1024);
    }
}

/// Set the allocator up for a process that loads and unloads models.
///
/// Fixes glibc's mmap threshold ([`fix_mmap_threshold`]), so a model's
/// large blocks keep going to `mmap` after the first unload and
/// [`release_free_memory`] can return them. Call it once, before the first
/// model loads; calling it again is harmless. A no-op off Linux glibc.
/// [`spawn_model_sweeper`] calls it, so a process that runs the sweeper
/// needs no separate call.
pub fn tune_allocator() {
    fix_mmap_threshold();
}

/// Spawn the model sweeper for `cache` on the current Tokio runtime.
///
/// Every tick (a quarter of `window`, between 250 ms and 30 s) the sweeper
/// unloads every model nobody used or leased for `window`
/// ([`ProviderCache::evict_idle`]), shrinks shared pools whose largest
/// request is older than `window`, and, when
/// [`ProviderCache::take_released`] reports an unload or a replaced pool,
/// returns the freed heap to the OS (glibc `malloc_trim(0)`, on a blocking
/// thread). It first calls [`tune_allocator`].
///
/// The task returns once `shutdown` changes (or its sender drops). The
/// daemon runs one for its shared cache with `window =
/// DaemonOptions::bundle_idle_timeout`; any other long-lived process that
/// hosts its own models (`serve --listen`) runs one the same way, so its
/// models are unloaded and its memory returned exactly as the daemon's are.
pub fn spawn_model_sweeper(
    cache: ProviderCache,
    window: Duration,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tune_allocator();
    let tick = (window / 4)
        .min(Duration::from_secs(30))
        .max(Duration::from_millis(250));
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = tokio::time::sleep(tick) => {}
                _ = shutdown.changed() => return,
            }
            let evicted = cache.evict_idle(window).await;
            if evicted > 0 {
                tracing::info!("engramdb unloaded {evicted} model(s) unused for {window:?}");
            }
            // Unloads, and pools replaced by a grow or shrink (those run in
            // the background, so they show up on a later tick). A model's
            // memory is freed when the last `Arc` drops; an in-flight request
            // may still hold one, so a trim can miss it — the next release
            // trims again.
            if cache.take_released() > 0 {
                tokio::task::spawn_blocking(release_free_memory);
            }
        }
    })
}

/// Spawn a task that returns the allocator's free heap to the OS every
/// `interval` (glibc `malloc_trim(0)` on a blocking thread; a no-op
/// elsewhere).
///
/// The network server's query path allocates and frees a great deal on many
/// threads, each with its own glibc arena, and glibc keeps what was freed:
/// measured on 20 stores × 1,000 memories, RSS after 600 queries and 300
/// creates was about 1,070 MiB, and one trim brought it to about 770 MiB.
/// The sweeper trims only after a model unload, so the server runs this too
/// (`[server] heap_trim_interval_secs`, default 10 s). A trim took 14–80 ms
/// on a blocking thread under that load, under 1% of the time at 10 s.
pub fn spawn_heap_trimmer(
    interval: Duration,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = tokio::time::sleep(interval) => {}
                _ = shutdown.changed() => return,
            }
            let started = Instant::now();
            // Caches idle for 10 minutes go first, so the trim can return
            // what they held.
            let released = crate::storage::release_idle_caches();
            if released > 0 {
                tracing::debug!("engramdb released {released} idle caches");
            }
            let _ = tokio::task::spawn_blocking(release_free_memory).await;
            tracing::debug!("engramdb heap trim took {:?}", started.elapsed());
        }
    })
}

/// Shared per-process daemon state.
struct Ctx {
    /// Hook handlers injected by `engramdb daemon run`; `None` in a daemon
    /// that only serves models (tests, embedders).
    hooks: Option<Arc<dyn HookExecutor>>,
    hook_telemetry: Arc<HookTelemetry>,
    cache: ProviderCache,
    counters: Arc<Counters>,
    start: Instant,
    pid: u32,
    last_activity: Mutex<Instant>,
    /// Total number of `Ping` requests received since this process started.
    ping_count: AtomicU64,
    /// Timestamp of the most recent `Ping`, or `None` if no ping yet.
    last_ping: Mutex<Option<Instant>>,
    /// Signals `run_daemon` (and its background tasks) to wind down. Sent by
    /// the `Shutdown` handler and the idle watchdog. `run_daemon` *returns*
    /// when this fires; the process exit belongs to the binary front-end
    /// (`engramdb daemon run` exits when `run_daemon` returns), which keeps
    /// `run_daemon` fully drivable inside a test process.
    shutdown: tokio::sync::watch::Sender<bool>,
}

/// A one-shot pause point at the start of [`Ctx::persist`], for tests that
/// need to observe the daemon while a persist is in progress.
#[cfg(test)]
pub(crate) mod persist_pause {
    use std::sync::{Arc, Mutex};
    use tokio::sync::Notify;

    type Gate = (Arc<Notify>, Arc<Notify>);
    static GATE: Mutex<Option<Gate>> = Mutex::new(None);

    /// Arm the pause for the next persist: returns `(entered, release)`.
    pub(crate) fn arm() -> Gate {
        let gate = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        *GATE.lock().unwrap() = Some(gate.clone());
        gate
    }

    pub(super) async fn wait() {
        let gate = GATE.lock().unwrap().take();
        if let Some((entered, release)) = gate {
            entered.notify_one();
            release.notified().await;
        }
    }
}

impl Ctx {
    /// Persist the request counters and write buffered hook events. Every
    /// shutdown path calls this.
    async fn persist(&self) {
        #[cfg(test)]
        persist_pause::wait().await;
        self.hook_telemetry.flush().await;
        metrics::persist(
            self.pid,
            self.start.elapsed().as_secs(),
            self.counters.snapshot(),
        )
        .await;
    }

    /// Ask the accept loop (and background tasks) to stop.
    fn request_shutdown(&self) {
        let _ = self.shutdown.send(true);
    }
}

/// Run the embedding daemon until idle-timeout or shutdown.
///
/// Startup is race-coordinated by the socket itself: only one process can be
/// bound to a given path. If a live daemon already owns the socket this
/// returns `Ok(())` (that daemon wins); a stale socket left by a crashed
/// daemon is detected (no listener answers) and reclaimed. Once serving, this
/// function returns after `idle_timeout` with no active connections, or when
/// a client sends `Shutdown` — the `engramdb daemon run` front-end then exits
/// the process (leaving the socket for the next daemon to reclaim), and the
/// next MCP process that needs a daemon respawns one. Returning instead of
/// calling `process::exit` here keeps `run_daemon` drivable in-process by
/// tests.
pub async fn run_daemon(socket: PathBuf, idle_timeout: Duration) -> anyhow::Result<()> {
    run_daemon_with(socket, DaemonOptions::from_idle_timeout(idle_timeout)).await
}

/// [`run_daemon`] with explicit [`DaemonOptions`]. Tests and the
/// memory-footprint bench use it to shorten the model window.
pub async fn run_daemon_with(socket: PathBuf, options: DaemonOptions) -> anyhow::Result<()> {
    run_daemon_with_cache(socket, options, ProviderCache::new(), None).await
}

/// [`run_daemon_with`], also serving [`DaemonOp::Hook`] through `hooks`.
pub async fn run_daemon_with_hooks(
    socket: PathBuf,
    options: DaemonOptions,
    hooks: Option<Arc<dyn HookExecutor>>,
) -> anyhow::Result<()> {
    run_daemon_with_cache(socket, options, ProviderCache::new(), hooks).await
}

/// [`run_daemon_with_hooks`] serving models from `cache`. Tests pass a cache
/// with a fake loader, so the daemon's model handling is testable without a
/// model.
pub(crate) async fn run_daemon_with_cache(
    socket: PathBuf,
    options: DaemonOptions,
    cache: ProviderCache,
    hooks: Option<Arc<dyn HookExecutor>>,
) -> anyhow::Result<()> {
    run_daemon_inner(socket, options, cache, hooks, None).await
}

/// Serve the daemon socket from another process that hosts its own models:
/// the network server with `[server] local_daemon`, so CLI runs and hooks on
/// that host share the server's models instead of spawning a daemon of
/// their own.
///
/// Differences from a spawned daemon: the models come from `cache` (the
/// host's), and the host's own sweeper unloads them, so this starts none;
/// it never exits on idle; it stops when `stop` turns `true` (and, like any
/// daemon, on a client's `Shutdown`, after which the host keeps running and
/// the next client spawns a daemon of its own). It runs no sync loop.
///
/// Returns `Ok(())` without serving when another daemon already answers on
/// `socket`: that daemon keeps serving.
pub async fn serve_socket_for(
    socket: PathBuf,
    cache: ProviderCache,
    hooks: Option<Arc<dyn HookExecutor>>,
    stop: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    let options = DaemonOptions {
        idle_timeout: Duration::MAX,
        bundle_idle_timeout: Duration::MAX,
        sync_loop: false,
    };
    run_daemon_inner(socket, options, cache, hooks, Some(stop)).await
}

async fn run_daemon_inner(
    socket: PathBuf,
    options: DaemonOptions,
    cache: ProviderCache,
    hooks: Option<Arc<dyn HookExecutor>>,
    host_stop: Option<tokio::sync::watch::Receiver<bool>>,
) -> anyhow::Result<()> {
    let embedded = host_stop.is_some();
    let DaemonOptions {
        idle_timeout,
        bundle_idle_timeout,
        sync_loop,
    } = options;
    // Before any model loads: see `tune_allocator`. The sweeper spawned
    // below sets it too; setting it first keeps the bind path unchanged.
    tune_allocator();
    let listener: super::transport::Listener = match super::transport::bind_or_yield(&socket).await
    {
        Ok(Some(l)) => l,
        Ok(None) => {
            // Benign and expected: a live daemon answered on the socket, so
            // this process loses the race and exits. Stays at debug — several
            // of these happen per session under normal concurrency.
            if embedded {
                tracing::warn!(
                    "another engramdb daemon already serves {}; it keeps serving, and the \
                     server does not share its models through the socket. Stop it \
                     (`engramdb daemon stop`) and restart the server to share them.",
                    socket.display()
                );
            } else {
                tracing::debug!("another engramdb daemon already owns {socket:?}; exiting");
            }
            return Ok(());
        }
        Err(e) => {
            // The path is occupied by something that will not serve and could
            // not be reclaimed: a foreign-uid socket, a directory or regular
            // file at the path, a permissions problem on the parent. Nothing
            // will fix itself, every future spawn fails the same way, and
            // without this the whole chain degrades to in-process models with
            // no explanation anywhere. Warn with the OS error and re-raise.
            tracing::warn!(
                "cannot bind or reclaim the daemon socket {}: {e}. \
                 Models will load in-process. Remove the path if it is stale, \
                 or point [daemon].socket_path in the global config elsewhere.",
                socket.display()
            );
            return Err(e.into());
        }
    };
    tracing::info!("engramdb daemon listening on {socket:?}");

    // Seed counters from the last persisted snapshot so request totals are
    // cumulative across daemon restarts.
    let base = metrics::load_latest()
        .await
        .map(|p| p.snapshot)
        .unwrap_or_default();
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    let hook_telemetry = Arc::new(HookTelemetry::default());
    super::hooks::spawn_flush_task(Arc::clone(&hook_telemetry), shutdown_rx.clone());
    let ctx = Arc::new(Ctx {
        hooks,
        hook_telemetry,
        cache,
        counters: Arc::new(Counters::seeded(base)),
        start: Instant::now(),
        pid: std::process::id(),
        last_activity: Mutex::new(Instant::now()),
        ping_count: AtomicU64::new(0),
        last_ping: Mutex::new(None),
        shutdown: shutdown_tx,
    });
    let active = Arc::new(AtomicUsize::new(0));

    // Periodic persistence so an unclean exit (kill -9, crash) still leaves a
    // recent snapshot for `stats --daemon`.
    {
        let ctx = Arc::clone(&ctx);
        let mut shutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(PERSIST_INTERVAL) => ctx.persist().await,
                    _ = shutdown.changed() => return,
                }
            }
        });
    }

    // Model sweeper: unload models nobody used or leased for
    // `bundle_idle_timeout`, shrink shared pools whose largest request went
    // away, then give the freed memory back to the OS. A host that serves
    // the socket for its own cache runs its own sweeper.
    if !embedded {
        spawn_model_sweeper(ctx.cache.clone(), bundle_idle_timeout, shutdown_rx.clone());
    }

    // The host's stop ends this daemon too.
    if let Some(mut stop) = host_stop {
        let ctx = Arc::clone(&ctx);
        let mut shutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                if *stop.borrow() {
                    ctx.request_shutdown();
                    return;
                }
                tokio::select! {
                    changed = stop.changed() => {
                        if changed.is_err() {
                            ctx.request_shutdown();
                            return;
                        }
                    }
                    _ = shutdown.changed() => return,
                }
            }
        });
    }

    // The device sync loop: idle until `[remote] url` is set.
    if sync_loop {
        let activity_ctx = Arc::clone(&ctx);
        crate::sync::agent::spawn_sync_loop(
            ctx.cache.clone(),
            Arc::new(move || {
                if let Ok(mut t) = activity_ctx.last_activity.lock() {
                    *t = Instant::now();
                }
            }),
            // A running cycle counts as a connection in flight: the idle
            // watchdog does not reap it, and shutdown waits for it below.
            Arc::clone(&active),
            shutdown_rx.clone(),
        );
    }

    // Idle watchdog: persist a final snapshot, then signal shutdown (which
    // makes `run_daemon` return, and the daemon binary exit — leaving the
    // socket for the next daemon to reclaim) once nothing has used us for
    // `idle_timeout` and no connection is in flight. A daemon a host serves
    // lives as long as the host.
    if !embedded {
        let ctx = Arc::clone(&ctx);
        let active = Arc::clone(&active);
        let mut shutdown = shutdown_rx.clone();
        let tick = idle_timeout
            .min(Duration::from_secs(30))
            .max(Duration::from_secs(1));
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(tick) => {}
                    _ = shutdown.changed() => return,
                }
                // Read `last_activity` BEFORE `active`: the accept loop
                // writes in the order increment-then-stamp, so a connection
                // accepted between our two reads is observed as `active >= 1`
                // and vetoes this tick — reading in the other order could see
                // (active == 0, stale timestamp) and reap a just-accepted
                // client. A connection that both started and finished inside
                // the gap can still slip through, but the drain in
                // `run_daemon` turns that into a premature-but-safe exit
                // (in-flight work completes; refused clients fall back).
                let idle_for = ctx
                    .last_activity
                    .lock()
                    .map(|t| t.elapsed())
                    .unwrap_or_default();
                if idle_for >= idle_timeout && active.load(Ordering::SeqCst) == 0 {
                    tracing::info!("engramdb daemon idle for {idle_for:?}; shutting down");
                    ctx.persist().await;
                    ctx.request_shutdown();
                    return;
                }
            }
        });
    }

    // Keep daemon.log bounded while the daemon runs: the size cap used to be
    // applied only when the log was opened, i.e. at spawn.
    {
        let log = super::daemon_log_path(&socket);
        let mut shutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(LOG_CAP_INTERVAL) => {}
                    _ = shutdown.changed() => return,
                }
                let log = log.clone();
                let _ =
                    tokio::task::spawn_blocking(move || super::logging::cap_in_place(&log)).await;
            }
        });
    }

    let mut accept_backoff = AcceptBackoff::default();
    loop {
        let stream = tokio::select! {
            // Shutdown (requested by a client or the idle watchdog): stop
            // accepting, drain in-flight connections (bounded), and return.
            // Dropping the listener refuses any further connections; the
            // socket *file* stays behind exactly as a killed daemon would
            // leave it, and the next daemon reclaims it. The drain matters
            // because the `engramdb daemon run` front-end exits the process
            // when we return — without it, spawned `handle_conn` tasks die
            // mid-request and their clients see "daemon closed connection
            // without a response" on work that was already accepted.
            _ = shutdown_rx.changed() => {
                tracing::info!("engramdb daemon stopped accepting connections");
                break;
            }
            res = listener.accept() => match res {
                Ok(v) => {
                    accept_backoff.reset();
                    v
                }
                Err(e) => {
                    // A persistent error (EMFILE, ENFILE) fails every accept
                    // at once: without a pause this loop spins a core and
                    // writes a warning per iteration into daemon.log.
                    let (delay, warn) = accept_backoff.on_error(Instant::now());
                    if let Some(suppressed) = warn {
                        tracing::warn!(
                            "daemon accept failed: {e} (retrying in {delay:?}; \
                             {suppressed} similar error(s) not logged)"
                        );
                    }
                    tokio::select! {
                        _ = shutdown_rx.changed() => {
                            tracing::info!("engramdb daemon stopped accepting connections");
                            break;
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                    continue;
                }
            },
        };
        // Defense layer 3 (Unix): verify the peer's kernel-reported uid via
        // `SO_PEERCRED` before serving anything. Layers 1+2 (0700 socket dir,
        // 0600 socket file — see `transport`) should already keep other users
        // out, but this check holds even if the socket path was relocated to
        // a directory with looser permissions. A rejected peer is dropped
        // before it can drive inference, read Status, or send an
        // unauthenticated Shutdown.
        #[cfg(unix)]
        match stream.peer_cred() {
            Ok(cred) if peer_allowed(cred.uid(), super::current_euid()) => {}
            Ok(cred) => {
                tracing::warn!(
                    "daemon rejected connection from uid {} (serving uid {} only)",
                    cred.uid(),
                    super::current_euid()
                );
                continue;
            }
            Err(e) => {
                tracing::warn!("daemon rejected connection: peer credentials unavailable: {e}");
                continue;
            }
        }
        let ctx = Arc::clone(&ctx);
        let active = Arc::clone(&active);
        // Count the connection and stamp activity *before* spawning, so the
        // idle watchdog can't observe `active == 0` in the gap between
        // `accept` and the task's first instruction and exit the process out
        // from under a just-accepted client.
        active.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut t) = ctx.last_activity.lock() {
            *t = Instant::now();
        }
        tokio::spawn(async move {
            // Decrement via a drop guard, not straight-line code: a panic in
            // `handle_conn` (tokio task panics don't kill the process) would
            // otherwise leak the increment and pin `active` above zero — the
            // idle watchdog then never fires and the daemon becomes immortal
            // with all models resident.
            struct ActiveGuard(Arc<AtomicUsize>);
            impl Drop for ActiveGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _guard = ActiveGuard(active);
            if let Err(e) = handle_conn(stream, &ctx).await {
                tracing::debug!("daemon connection ended: {e}");
            }
        });
    }

    // Refuse new connections immediately, then give in-flight requests a
    // bounded window to finish before the front-end exits the process.
    drop(listener);
    drain_connections(&active, Duration::from_secs(30)).await;
    // The embeds a sync cycle's applies started: give them a bounded window,
    // so a pull just before an idle exit does not leave memories without
    // vectors. Declared: what is still running after it is embedded by the
    // next `reindex` (doctor's "Memory vectors" check names it).
    if sync_loop {
        let left = crate::retrieval::drain_ingests(Duration::from_secs(30)).await;
        if left > 0 {
            tracing::warn!(
                "daemon shutdown: {left} sync embedding(s) still running; exiting anyway"
            );
        }
    }
    // Persist once more AFTER the drain: the Shutdown handler's persist ran
    // while other connections could still be finishing, so counter
    // increments from connections that finished during the drain would
    // otherwise be silently dropped across the restart (the next daemon
    // seeds from the last snapshot).
    ctx.persist().await;
    Ok(())
}

/// How often a running daemon re-applies the `daemon.log` size cap.
const LOG_CAP_INTERVAL: Duration = Duration::from_secs(60);

/// Exponential backoff for failed `accept` calls, with a rate-limited warning.
///
/// The delay starts at [`AcceptBackoff::MIN`], doubles per consecutive error
/// up to [`AcceptBackoff::MAX`], and resets on the next successful accept. The
/// first error of a run is warned; after that at most one warning per
/// [`AcceptBackoff::WARN_EVERY`], carrying how many were suppressed.
#[derive(Debug, Default)]
pub(crate) struct AcceptBackoff {
    delay: Option<Duration>,
    last_warn: Option<Instant>,
    suppressed: u64,
}

impl AcceptBackoff {
    pub(crate) const MIN: Duration = Duration::from_millis(10);
    pub(crate) const MAX: Duration = Duration::from_secs(1);
    pub(crate) const WARN_EVERY: Duration = Duration::from_secs(10);

    /// Record an error at `now`: the delay to sleep, and `Some(suppressed)`
    /// when this error should be logged.
    pub(crate) fn on_error(&mut self, now: Instant) -> (Duration, Option<u64>) {
        let delay = match self.delay {
            None => Self::MIN,
            Some(d) => (d * 2).min(Self::MAX),
        };
        self.delay = Some(delay);
        let warn = match self.last_warn {
            Some(at) if now.duration_since(at) < Self::WARN_EVERY => {
                self.suppressed += 1;
                None
            }
            _ => {
                self.last_warn = Some(now);
                Some(std::mem::take(&mut self.suppressed))
            }
        };
        (delay, warn)
    }

    /// A successful accept: the next error starts over at [`Self::MIN`] and
    /// is warned again.
    pub(crate) fn reset(&mut self) {
        self.delay = None;
        self.last_warn = None;
        self.suppressed = 0;
    }
}

/// Wait (bounded) for all in-flight connections to finish.
///
/// The `Shutdown` handler returns from `handle_conn` right after writing its
/// ack, so the connection that requested the shutdown drains itself and this
/// cannot deadlock on it. If a connection is still running at the deadline
/// (e.g. a wedged client holding the stream open), exit anyway — graceful
/// fallback on the client side is the contract.
async fn drain_connections(active: &AtomicUsize, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let in_flight = active.load(Ordering::SeqCst);
        if in_flight == 0 {
            return;
        }
        if Instant::now() >= deadline {
            tracing::warn!(
                "daemon shutdown: {in_flight} connection(s) still in flight after {timeout:?}; exiting anyway"
            );
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Access policy for an accepted daemon connection: the peer's uid (from
/// `SO_PEERCRED`) must equal this process's effective uid. Root is
/// deliberately **not** exempt — a uid-0 peer of a non-root daemon is
/// rejected like any other mismatch. Root can already reach the models, data,
/// and the daemon process itself directly, so an exemption would buy nothing
/// while complicating the policy to two cases; a root client that genuinely
/// needs a daemon simply spawns one as itself (auto-spawn makes that free).
#[cfg(unix)]
pub(crate) fn peer_allowed(peer_uid: u32, my_euid: u32) -> bool {
    peer_uid == my_euid
}

/// Serve a single client connection. Generic over the transport stream so the
/// same dispatch loop runs over a Unix domain socket or a Windows named pipe.
async fn handle_conn<S>(stream: S, ctx: &Ctx) -> std::io::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut reader = BufReader::new(read_half);

    loop {
        // Bound the wait for the next request frame. An open connection
        // holds `active >= 1`, which vetoes the idle watchdog — so a peer
        // that connects and then goes silent (wedged process, or a future
        // connection-reuse client) would otherwise make the daemon immortal
        // and burn the full shutdown-drain window. The production client
        // opens one connection per request and drops it, so a healthy peer
        // never comes near this bound.
        let req = match tokio::time::timeout(
            CONN_IDLE_TIMEOUT,
            read_msg::<_, DaemonRequest>(&mut reader),
        )
        .await
        {
            Ok(read) => read?,
            Err(_elapsed) => {
                tracing::debug!(
                    "daemon connection idle for {CONN_IDLE_TIMEOUT:?} with no request; closing"
                );
                return Ok(());
            }
        };
        let Some(req) = req else {
            return Ok(());
        };
        // Shutdown is terminal: ack, signal the accept loop to stop, then
        // persist, so `run_daemon` returns (the daemon binary's main then
        // exits). Stop accepting *before* the persist: a client evicting this
        // (older) daemon spawns a replacement once the socket refuses, and a
        // listener kept open through a slow persist made that replacement
        // yield to a daemon that was about to exit. This connection stays
        // counted in `active` until it returns, so the drain still waits for
        // this persist.
        if let DaemonOp::Shutdown = req.op {
            write_msg(&mut write_half, &DaemonResponse::ShuttingDown).await?;
            tracing::info!("engramdb daemon shutting down on request");
            ctx.request_shutdown();
            ctx.persist().await;
            return Ok(());
        }

        let resp = dispatch(req, ctx).await;
        write_msg(&mut write_half, &resp).await?;
        // Stamp *after* serving so idle is measured from when work last
        // finished, not when it started — a slow inference call shouldn't
        // make the daemon look idle the moment it returns.
        if let Ok(mut t) = ctx.last_activity.lock() {
            *t = Instant::now();
        }
    }
}

async fn dispatch(req: DaemonRequest, ctx: &Ctx) -> DaemonResponse {
    match req.op {
        DaemonOp::Shutdown => unreachable!("handled in handle_conn"),
        DaemonOp::Ping => {
            // Stamp ping stats BEFORE returning the Pong so Status queries
            // issued immediately after a Ping observe the updated counters.
            ctx.ping_count.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut t) = ctx.last_ping.lock() {
                *t = Some(Instant::now());
            }
            // A heartbeat carries its session's model selection: renew the
            // lease on each model it uses, at its pool size. Never loads one
            // — a session that has not used a model yet must not make the
            // daemon load it.
            if let Some(models) = &req.models {
                ctx.cache
                    .touch(&models.to_config(), Some(models.backend))
                    .await;
            }
            return DaemonResponse::Pong {
                version: PROTOCOL_VERSION.to_string(),
                build: Some(env!("CARGO_PKG_VERSION").to_string()),
            };
        }
        DaemonOp::SyncHint { stores } => {
            let keys: Vec<_> = stores.iter().filter_map(|s| s.parse().ok()).collect();
            // An empty list means "every store": only when the hint sent one.
            if !keys.is_empty() || stores.is_empty() {
                crate::sync::agent::poke(crate::sync::agent::Poke::Push(keys));
            }
            return DaemonResponse::Pong {
                version: PROTOCOL_VERSION.to_string(),
                build: Some(env!("CARGO_PKG_VERSION").to_string()),
            };
        }
        DaemonOp::Version => {
            return DaemonResponse::Pong {
                version: PROTOCOL_VERSION.to_string(),
                build: Some(env!("CARGO_PKG_VERSION").to_string()),
            };
        }
        DaemonOp::Status => {
            ctx.counters.incr_status();
            let s = ctx.counters.snapshot();
            let idle_secs = ctx
                .last_activity
                .lock()
                .map(|t| t.elapsed().as_secs())
                .unwrap_or(0);
            let ping_count = ctx.ping_count.load(Ordering::Relaxed);
            let last_ping_secs_ago = ctx
                .last_ping
                .lock()
                .ok()
                .and_then(|guard| *guard)
                .map(|t| t.elapsed().as_secs());
            return DaemonResponse::Status(DaemonStatus {
                version: PROTOCOL_VERSION.to_string(),
                build: Some(env!("CARGO_PKG_VERSION").to_string()),
                model_ids: ctx.cache.model_ids().await,
                pid: ctx.pid,
                uptime_secs: ctx.start.elapsed().as_secs(),
                idle_secs,
                bundles_loaded: ctx.cache.loaded_count().await,
                requests: s.into(),
                ping_count,
                last_ping_secs_ago,
            });
        }
        DaemonOp::Hook {
            call,
            dir,
            stdin,
            env,
        } => {
            let Some(hooks) = ctx.hooks.as_ref() else {
                return DaemonResponse::Error {
                    message: "this daemon does not run hooks".to_string(),
                };
            };
            // Refused before running anything, so the client runs it
            // in-process (an `Error` reply is `NotSent`).
            if let Some(key) = super::hooks::env_mismatch(&env, &super::hooks::hook_env()) {
                return DaemonResponse::Error {
                    message: format!("the daemon's {key} {}", super::client::ENV_MISMATCH_SUFFIX),
                };
            }
            // A session starts: pull now rather than at the next interval,
            // in the background (§6.10).
            if matches!(call, super::HookCall::SessionStart { .. }) {
                crate::sync::agent::poke(crate::sync::agent::Poke::Pull);
            }
            let started = Instant::now();
            let run = hooks.run(&call, &dir, &stdin, &ctx.cache).await;
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            if let Some(project) = &run.project {
                if let Some((pid, batch)) = ctx.hook_telemetry.record(&call, project, ms, run.ok) {
                    ctx.hook_telemetry.spawn_write(pid, batch);
                }
                for (sid, batch) in ctx.hook_telemetry.record_usage(project, run.usage_events) {
                    ctx.hook_telemetry.spawn_usage_write(sid, batch);
                }
                // After the reply would otherwise be delayed: spawned, and
                // throttled per project.
                if ctx.hook_telemetry.maintenance_due(&project.root) {
                    ctx.hook_telemetry.spawn_maintenance(project.clone());
                }
            }
            return DaemonResponse::HookOutput {
                stdout: run.stdout,
                ok: run.ok,
            };
        }
        _ => {}
    }

    // The client sends its model selection; the daemon reads no project
    // directory. It used to load `<req.dir>/.engramdb/config.toml` here,
    // which made a shared, long-lived process read whatever path a peer named.
    let Some(models) = req.models else {
        return DaemonResponse::Error {
            message: "missing model selection".to_string(),
        };
    };
    // `models.backend` is the backend the client already resolved; trust it
    // over this daemon process's own environment so the provider-cache key
    // (and thus the loaded model) matches what the client expects.
    let config = models.to_config();
    let providers = ctx.cache.get(&config, Some(models.backend)).await;
    let resp = serve_model_op(req.op, providers.clone(), ctx).await;
    // `get` stamped the models when this request started. Stamp them again
    // now that it is done, while `providers` still holds them: a request
    // longer than the window would otherwise leave a model that looks idle
    // the moment it is released, and the sweeper could unload it in the gap
    // before the next request.
    ctx.cache.touch(&config, Some(models.backend)).await;
    drop(providers);
    resp
}

/// Serve one model op (`Meta`, `Embed`, `Classify`, `Rerank`, `Title`) from
/// the project's resolved providers.
async fn serve_model_op(op: DaemonOp, providers: EngineProviders, ctx: &Ctx) -> DaemonResponse {
    match op {
        DaemonOp::Ping
        | DaemonOp::Version
        | DaemonOp::Status
        | DaemonOp::Shutdown
        | DaemonOp::Hook { .. }
        | DaemonOp::SyncHint { .. } => {
            unreachable!("handled above")
        }
        // Per-op counters are incremented only on a *successful* response, so
        // `stats --daemon` (persisted) reflects served work, not failed or
        // model-unavailable attempts (finding #11).
        DaemonOp::Meta => match providers.embedding {
            Some(p) => {
                ctx.counters.incr_meta();
                DaemonResponse::Meta {
                    dimensions: p.dimensions(),
                    max_tokens: p.max_tokens(),
                    model_id: p.model_id(),
                }
            }
            None => DaemonResponse::Error {
                message: "embedding model unavailable".to_string(),
            },
        },
        DaemonOp::Embed { texts } => match providers.embedding {
            Some(p) => {
                let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
                match p.embed_batch(&refs).await {
                    Ok(vectors) => {
                        ctx.counters.incr_embed();
                        DaemonResponse::Embedded {
                            vectors,
                            model_id: Some(p.model_id()),
                        }
                    }
                    Err(e) => DaemonResponse::Error {
                        message: format!("embed failed: {e}"),
                    },
                }
            }
            None => DaemonResponse::Error {
                message: "embedding model unavailable".to_string(),
            },
        },
        DaemonOp::Classify { pairs } => match providers.nli {
            Some(n) => {
                let refs: Vec<(&str, &str)> = pairs
                    .iter()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .collect();
                match n.classify_batch(&refs).await {
                    Ok(results) => {
                        ctx.counters.incr_classify();
                        DaemonResponse::Classified {
                            results: results
                                .into_iter()
                                .map(|r| NliWire {
                                    entailment: r.entailment,
                                    neutral: r.neutral,
                                    contradiction: r.contradiction,
                                })
                                .collect(),
                        }
                    }
                    Err(e) => DaemonResponse::Error {
                        message: format!("classify failed: {e}"),
                    },
                }
            }
            None => DaemonResponse::Error {
                message: "nli model unavailable".to_string(),
            },
        },
        DaemonOp::Rerank { query, documents } => match providers.reranker {
            Some(r) => match r.rerank(&query, &documents).await {
                Ok(scores) => {
                    ctx.counters.incr_rerank();
                    DaemonResponse::Reranked {
                        scores: scores.into_iter().map(|s| (s.index, s.score)).collect(),
                    }
                }
                Err(e) => DaemonResponse::Error {
                    message: format!("rerank failed: {e}"),
                },
            },
            None => DaemonResponse::Error {
                message: "reranker model unavailable".to_string(),
            },
        },
        DaemonOp::Title { text } => match providers.title {
            Some(t) => match t.generate(&text).await {
                Ok(title) => {
                    ctx.counters.incr_title();
                    DaemonResponse::Title { title }
                }
                Err(e) => DaemonResponse::Error {
                    message: format!("title generation failed: {e}"),
                },
            },
            None => DaemonResponse::Error {
                message: "title model unavailable".to_string(),
            },
        },
    }
}
