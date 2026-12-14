//! The daemon's sync loop (plan §6.9–§6.10) and the hints that wake it.
//!
//! The loop runs in the local daemon while `[remote] url` is set and
//! `[sync]` is on. It reads the global config at each wake, so `remote
//! attach` / `detach` take effect without a restart.
//!
//! - **Pull:** one full cycle ([`DeviceSync::cycle`]) at start, every
//!   `[remote] pull_interval_secs`, and when a session starts (the daemon's
//!   SessionStart hook pokes it).
//! - **Push:** `[remote] push_debounce_ms` after a hint, for the hinted
//!   stores only. A hint comes from the daemon's own appends, and from any
//!   other process that wrote ops ([`DaemonOp::SyncHint`], sent by
//!   [`flush_hints`]; never spawns a daemon, never waits for the push).
//! - A failed cycle is retried with backoff (doubling from the debounce up
//!   to the pull interval); the next pull interval retries anyway.
//! - With `[remote] keep_daemon_for_sync`, the loop counts as activity, so
//!   the daemon does not exit on idle while a remote is configured.
//!
//! [`DaemonOp::SyncHint`]: crate::daemon::protocol::DaemonOp::SyncHint

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use engram_types::sync::StoreKey;
use engram_types::GlobalConfig;
use tokio::sync::mpsc;
use tokio::time::Instant;

use super::client::RemoteClient;
use super::device::DeviceSync;
use crate::ops::ProviderCache;

/// What wakes the loop.
#[derive(Debug, Clone)]
pub enum Poke {
    /// Push these stores soon (empty: every store).
    Push(Vec<StoreKey>),
    /// Run a full cycle now.
    Pull,
}

static POKES: OnceLock<mpsc::UnboundedSender<Poke>> = OnceLock::new();

/// Wake this process's sync loop. Does nothing when none runs.
pub fn poke(p: Poke) {
    if let Some(tx) = POKES.get() {
        let _ = tx.send(p);
    }
}

/// Whether `[remote]` and `[sync]` turn the device's sync on.
pub fn sync_active(global: &GlobalConfig) -> bool {
    global.remote.url.is_some() && global.sync.is_enabled(&global.remote)
}

/// Whether a daemon started by this process would sync: the spawned daemon
/// reads `[remote] url` and `[sync] enabled` from the global file only
/// (`ENGRAMDB_REMOTE_*` / `ENGRAMDB_SYNC_*` are dropped), so a value from
/// the environment or a flag does not count.
pub fn spawned_daemon_would_sync(global: &GlobalConfig) -> bool {
    use engram_types::config::SettingSource;
    let from_file = |key: &str| {
        !matches!(
            global.sources.get(key),
            Some(SettingSource::Env | SettingSource::Flag)
        )
    };
    sync_active(global) && from_file("remote.url") && from_file("sync.enabled")
}

/// Start the sync loop. `activity` is called while the loop keeps the
/// daemon alive (`keep_daemon_for_sync`). One loop per process: a second
/// call returns `None`.
pub fn spawn_sync_loop(
    cache: ProviderCache,
    activity: Arc<dyn Fn() + Send + Sync>,
    busy: Arc<AtomicUsize>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    POKES.set(tx).ok()?;
    // This process's own appends (the daemon writes few) are hints too.
    crate::storage::oplog::set_local_append_hook(|key| poke(Poke::Push(vec![key.clone()])));
    Some(tokio::spawn(async move {
        let mut next_pull = Instant::now();
        let mut push_due: Option<Instant> = None;
        let mut pending: HashSet<StoreKey> = HashSet::new();
        let mut push_all = false;
        let mut backoff: Option<Duration> = None;
        let mut was_active = false;
        loop {
            let global = crate::storage::config::load_global_config_or_default().await;
            let active = sync_active(&global);
            if active && !was_active {
                // Sync (re)starts: edits made while it was off wrote no op,
                // so the first scan of each store is a full one again.
                super::device::reset_full_scans();
                next_pull = Instant::now();
            }
            was_active = active;
            let interval = Duration::from_secs(global.remote.pull_interval_secs.max(1));
            let debounce = Duration::from_millis(global.remote.push_debounce_ms);
            if active && global.remote.keep_daemon_for_sync {
                activity();
            }
            let now = Instant::now();
            if active && now >= next_pull {
                let ok = run_cycle(&global, &cache, None, &busy).await;
                pending.clear();
                push_all = false;
                push_due = None;
                backoff = next_backoff(ok, backoff, debounce, interval);
                next_pull = Instant::now() + backoff.map_or(interval, |b| b.min(interval));
                continue;
            }
            if active && push_due.is_some_and(|d| now >= d) {
                let only: Option<Vec<StoreKey>> =
                    (!push_all).then(|| pending.iter().cloned().collect());
                let ok = run_cycle(&global, &cache, only.as_deref(), &busy).await;
                backoff = next_backoff(ok, backoff, debounce, interval);
                match backoff {
                    None => {
                        pending.clear();
                        push_all = false;
                        push_due = None;
                    }
                    Some(b) => push_due = Some(Instant::now() + b),
                }
                continue;
            }
            // Wake at the earliest due time, and at least every 30 s to
            // read the config again and renew the activity.
            let mut wake = now + Duration::from_secs(30);
            if active {
                wake = wake.min(next_pull);
                if let Some(d) = push_due {
                    wake = wake.min(d);
                }
            }
            tokio::select! {
                _ = tokio::time::sleep_until(wake) => {}
                p = rx.recv() => match p {
                    Some(Poke::Push(keys)) => {
                        if keys.is_empty() {
                            push_all = true;
                        }
                        pending.extend(keys);
                        push_due.get_or_insert_with(|| Instant::now() + debounce);
                    }
                    Some(Poke::Pull) => next_pull = Instant::now(),
                    None => return,
                },
                _ = shutdown.changed() => return,
            }
        }
    }))
}

fn next_backoff(
    ok: bool,
    backoff: Option<Duration>,
    debounce: Duration,
    interval: Duration,
) -> Option<Duration> {
    if ok {
        return None;
    }
    let base = debounce.max(Duration::from_secs(1));
    Some(backoff.map_or(base, |b| (b * 2).min(interval)))
}

/// Counts a running cycle in `busy` while it lives.
struct Busy(Arc<AtomicUsize>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// One cycle with the configured server; whether every store synced.
async fn run_cycle(
    global: &GlobalConfig,
    cache: &ProviderCache,
    only: Option<&[StoreKey]>,
    busy: &Arc<AtomicUsize>,
) -> bool {
    busy.fetch_add(1, Ordering::SeqCst);
    let _busy = Busy(Arc::clone(busy));
    let client = match RemoteClient::from_config(&global.remote) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("sync: {e:#}");
            return false;
        }
    };
    let registry: Arc<dyn crate::storage::RegistryBackend> =
        match crate::storage::FileRegistry::global() {
            Ok(r) => Arc::new(r),
            Err(e) => {
                tracing::warn!("sync: the registry did not open: {e}");
                return false;
            }
        };
    let sync = DeviceSync::new(client, global.clone(), registry, cache.clone());
    match sync.cycle(only).await {
        Ok(report) => {
            for s in report.stores.iter().filter(|s| s.error.is_some()) {
                tracing::warn!(
                    "sync: {} failed: {}",
                    s.store,
                    s.error.as_deref().unwrap_or_default()
                );
            }
            let moved: usize = report.stores.iter().map(|s| s.pushed + s.pulled).sum();
            if moved > 0 {
                tracing::info!("sync: {moved} op(s) moved with {}", report.server);
            }
            !report.failed()
        }
        Err(e) => {
            tracing::warn!("sync: the cycle failed: {e:#}");
            false
        }
    }
}

/// Stores this process appended local ops to, not yet hinted.
static HINTS: Mutex<Option<HashSet<StoreKey>>> = Mutex::new(None);

/// In a process that writes memories (CLI, stdio MCP), collect the stores
/// it appends ops to, for [`flush_hints`]. Only when sync is on with a
/// remote, the daemon is enabled and the caller may contact it
/// (`may_contact_daemon`: not `--in-process`, and for the CLI
/// `[daemon] use_for_cli`). Returns whether it was installed.
pub fn install_hint_collector(global: &GlobalConfig, may_contact_daemon: bool) -> bool {
    if !may_contact_daemon || !sync_active(global) || !global.daemon.enabled {
        return false;
    }
    let installed = crate::storage::oplog::set_local_append_hook(|key| {
        if let Some(set) = HINTS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            set.insert(key.clone());
        }
    });
    if installed {
        *HINTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashSet::new());
    }
    installed
}

/// How long a writing process waits for the daemon to take its hint.
pub const HINT_TIMEOUT: Duration = Duration::from_millis(500);

/// Send the collected stores to a running daemon (protocol 7) as one
/// `SyncHint`, within `timeout`. Never spawns a daemon and never waits for
/// the push. A daemon that is not running, or too old, drops the hint: its
/// next pull interval pushes the ops anyway.
pub async fn flush_hints(timeout: Duration) {
    let stores: Vec<String> = {
        let mut guard = HINTS.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut() {
            Some(set) if !set.is_empty() => set.drain().map(|k| k.to_string()).collect(),
            _ => return,
        }
    };
    let global = crate::storage::config::load_global_config_or_default().await;
    let socket = crate::daemon::resolve_socket(None, &global.daemon);
    if let Err(e) = crate::daemon::client::send_sync_hint(&socket, stores, timeout).await {
        tracing::debug!("sync: the hint did not reach a daemon: {e}");
    }
}

/// In a long-running writer (a stdio MCP session), flush the hints every
/// `period`. Does nothing when [`install_hint_collector`] did not install.
pub fn spawn_hint_flusher(period: Duration) -> Option<tokio::task::JoinHandle<()>> {
    HINTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?;
    Some(tokio::spawn(async move {
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            flush_hints(HINT_TIMEOUT).await;
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_up_to_the_pull_interval_and_resets() {
        let d = Duration::from_millis(500);
        let i = Duration::from_secs(10);
        let b1 = next_backoff(false, None, d, i);
        assert_eq!(b1, Some(Duration::from_secs(1)));
        let b2 = next_backoff(false, b1, d, i);
        assert_eq!(b2, Some(Duration::from_secs(2)));
        let mut b = b2;
        for _ in 0..10 {
            b = next_backoff(false, b, d, i);
        }
        assert_eq!(b, Some(i));
        assert_eq!(next_backoff(true, b, d, i), None);
    }
}
