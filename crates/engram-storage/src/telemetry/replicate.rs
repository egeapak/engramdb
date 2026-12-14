//! Telemetry replication (server plan §7.2): usage events and hook calls
//! travel as [`OpBody::Events`] ops in the telemetry family.
//!
//! - **Sending.** The local writers of the two tables (the JSONL drains,
//!   and the daemon's buffered flush) hand the rows they inserted to
//!   [`send_usage`] / [`send_hook_events`] after the insert succeeded. Rows
//!   go in ops of at most [`ROWS_PER_OP`] rows, appended to the store's op
//!   log when sync is on for the store and `[sync] usage` / `hook_stats` is
//!   set. Best-effort, like every telemetry write: a refused append is
//!   warned and the rows stay on this device. A drain that re-inserts rows
//!   after a crash sends them again; the receivers' `merge_insert` on `id`
//!   makes that harmless.
//! - **Receiving.** [`receive`] inserts the rows of ops other devices made
//!   into this replica's tables, by `id`, and refreshes the usage rollup
//!   rows they touch. A hook row records the sending device in the
//!   `device` column. Rows that do not parse are skipped and counted in a
//!   warning. The rows are never sent on: they are already in the log.
//!   Nothing is inserted when the receiving store's `[stats] enabled` is
//!   off, or `[sync] usage` / `hook_stats` is off on the receiver.
//! - **Declared losses.** Rows a receiver skips (stats or the kind off) or
//!   fails to insert (a LanceDB error) are not inserted later: the pull has
//!   moved past their ops, and nothing reads the telemetry family back into
//!   the tables. A row whose id would not validate as an op field is not
//!   sent (counted in a warning). A crash between the daemon's insert and
//!   its send loses those rows from replication (the JSONL drain re-drains
//!   instead).
//! - **Retention.** The ops are never folded; their segments are deleted
//!   after `[sync] keep_ops_days`. Declared: a device that joins later gets
//!   only that window's events, and no per-memory base counts.
//! - **Declared:** a usage event older than the receiver's rollup
//!   watermark is stored but not counted (the rule for any late event).

use chrono::{DateTime, Utc};
use engram_types::sync::{DeviceId, OpBody};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::hook_events::{append_hook_events, HookEvent, HookPath};
use super::memory_events::{ingest_rows, EventRow};

/// The op name of a batch of usage events.
pub const USAGE: &str = "usage";
/// The op name of a batch of hook calls.
pub const HOOK_STATS: &str = "hook_stats";
/// Rows per op: about 15–30 KiB of JSON. Kept small because a pull page is
/// bounded by op count, not bytes: a page of 1,000 such ops is at most a
/// few dozen MiB.
pub const ROWS_PER_OP: usize = 100;

/// Send usage rows this device inserted into `store_id`'s table.
pub async fn send_usage(store_id: &str, rows: &[EventRow]) {
    let events = rows
        .iter()
        .filter_map(|r| object(serde_json::to_value(r).ok()?))
        .collect();
    send(store_id, USAGE, events).await;
}

/// Send hook calls this device inserted into `project_id`'s table. Rows
/// that came from another device are not sent again.
pub async fn send_hook_events(project_id: &str, events: &[HookEvent]) {
    let rows = events
        .iter()
        .filter(|e| e.device.is_none())
        .filter_map(|e| {
            object(serde_json::json!({
                "id": e.id,
                "ts": e.ts,
                "hook": e.hook,
                "ms": e.duration_ms,
                "ok": e.ok,
                "path": e.path.as_str(),
                "session_id": e.session_id,
            }))
        })
        .collect();
    send(project_id, HOOK_STATS, rows).await;
}

/// Whether a row's id is one an op may carry ([`OpBody::validate`]): one
/// bad row would otherwise refuse the whole append.
fn id_ok(row: &Map<String, Value>) -> bool {
    matches!(row.get("id"), Some(Value::String(s))
        if !s.is_empty()
            && s.len() <= engram_types::sync::MAX_ID_BYTES
            && !s.chars().any(char::is_control))
}

fn object(v: Value) -> Option<Map<String, Value>> {
    match v {
        Value::Object(m) => Some(m),
        _ => None,
    }
}

fn wanted(ns: &str, global: &engram_types::GlobalConfig) -> bool {
    match ns {
        USAGE => global.sync.usage,
        _ => global.sync.hook_stats,
    }
}

async fn send(store_id: &str, ns: &'static str, rows: Vec<Map<String, Value>>) {
    let before = rows.len();
    let rows: Vec<_> = rows.into_iter().filter(id_ok).collect();
    if rows.len() < before {
        tracing::warn!(
            "{ns}: {} row(s) with an invalid id are not sent",
            before - rows.len()
        );
    }
    if rows.is_empty() {
        return;
    }
    let store_id = store_id.to_string();
    let res = tokio::task::spawn_blocking(move || {
        let global = crate::config::load_global_config_or_default_sync();
        if !wanted(ns, &global) {
            return;
        }
        match crate::store::sync::open_for(&store_id, &global) {
            Ok(Some(sync)) => {
                let bodies = rows
                    .chunks(ROWS_PER_OP)
                    .map(|c| OpBody::Events {
                        ns: ns.to_string(),
                        events: c.to_vec(),
                    })
                    .collect();
                if let Err(e) = sync.log().append_local(bodies) {
                    tracing::warn!(
                        "{ns}: the op log refused the rows ({e}); they stay on this device"
                    );
                }
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!("{ns}: the op log did not open ({e}); the rows stay on this device")
            }
        }
    })
    .await;
    if let Err(e) = res {
        tracing::warn!("{ns}: rows not sent ({e})");
    }
}

/// A received hook row, as [`send_hook_events`] writes it.
#[derive(Deserialize)]
struct HookRow {
    id: String,
    ts: DateTime<Utc>,
    hook: String,
    ms: f64,
    ok: bool,
    path: String,
    #[serde(default)]
    session_id: Option<String>,
}

/// The telemetry rows of ops another device made, by kind, with the
/// device of each op.
pub type Received = Vec<(String, DeviceId, Vec<Map<String, Value>>)>;

/// The telemetry rows among `ops` that devices other than `me` made.
pub fn received(ops: &[engram_types::sync::Op], me: DeviceId) -> Received {
    ops.iter()
        .filter(|op| op.device() != me)
        .filter_map(|op| match &op.body {
            OpBody::Events { ns, events } => Some((ns.clone(), op.device(), events.clone())),
            _ => None,
        })
        .collect()
}

/// What [`receive`] stored.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReceiveReport {
    pub usage: usize,
    pub hooks: usize,
    /// Rows that did not parse.
    pub skipped: usize,
}

/// Insert received rows into the tables of the store with this id, whose
/// directory is `store_dir` (see the module docs). Errors are warned, never
/// returned; the rows are then lost on this replica (declared).
pub async fn receive(
    store_id: &str,
    store_dir: &std::path::Path,
    batches: Received,
) -> ReceiveReport {
    let mut report = ReceiveReport::default();
    if batches.is_empty() {
        return report;
    }
    let config =
        crate::config::load_config_or_default(&store_dir.join(".engramdb").join("config.toml"))
            .await;
    if !config.stats.enabled {
        return report;
    }
    let global = crate::config::load_global_config_or_default().await;
    let mut usage: Vec<EventRow> = Vec::new();
    let mut hooks: Vec<HookEvent> = Vec::new();
    let mut skipped = 0usize;
    for (ns, device, events) in batches {
        if !wanted(&ns, &global) {
            continue;
        }
        for e in events {
            let row = Value::Object(e);
            match ns.as_str() {
                USAGE => match serde_json::from_value::<EventRow>(row) {
                    Ok(mut r) => {
                        // The op's store owns the event, whatever the row says.
                        r.store_id = store_id.to_string();
                        usage.push(r);
                    }
                    Err(_) => skipped += 1,
                },
                HOOK_STATS => match serde_json::from_value::<HookRow>(row) {
                    Ok(r) => match HookPath::parse(&r.path) {
                        Some(path) if r.ms.is_finite() => hooks.push(HookEvent {
                            id: r.id,
                            ts: r.ts,
                            hook: r.hook,
                            duration_ms: r.ms,
                            ok: r.ok,
                            path,
                            session_id: r.session_id,
                            device: Some(device.to_string()),
                        }),
                        _ => skipped += 1,
                    },
                    Err(_) => skipped += 1,
                },
                _ => skipped += 1,
            }
        }
    }
    if skipped > 0 {
        tracing::warn!("telemetry: {skipped} received row(s) did not parse and were skipped");
    }
    report.skipped = skipped;
    match ingest_rows(store_id, &usage, true).await {
        Ok(()) => report.usage = usage.len(),
        Err(e) => tracing::warn!("usage stats: received events not stored ({e:#})"),
    }
    match append_hook_events(store_id, &hooks, true).await {
        Ok(()) => report.hooks = hooks.len(),
        Err(e) => tracing::warn!("hook stats: received calls not stored ({e:#})"),
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_types::sync::{Hlc, Op, StoreKey};
    use std::sync::atomic::{AtomicU64, Ordering};

    async fn store() -> String {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = format!("test-replicate-{:016x}", N.fetch_add(1, Ordering::Relaxed));
        let parent = super::super::persistence::lancedb_root(&id)
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        tokio::fs::create_dir_all(&parent).await.unwrap();
        id
    }

    fn op(device: u8, ns: &str, events: Vec<Value>) -> Op {
        Op::new(
            Hlc::new(1_767_225_600_000, 0, DeviceId([device; 8])),
            StoreKey::global(),
            OpBody::Events {
                ns: ns.into(),
                events: events.into_iter().filter_map(object).collect(),
            },
        )
    }

    #[tokio::test]
    async fn received_rows_land_in_the_tables_once_and_own_rows_are_skipped() {
        let id = store().await;
        let ts = Utc::now();
        let usage = serde_json::json!({
            "id": "u1", "ts": ts, "memory_id": "m1", "store_id": "elsewhere",
            "kind": "fetched", "surface": "cli",
        });
        let hook = serde_json::json!({
            "id": "h1", "ts": ts, "hook": "pre-tool-use", "ms": 4.0, "ok": true,
            "path": "daemon",
        });
        let ops = vec![
            op(
                1,
                USAGE,
                vec![usage.clone(), serde_json::json!({"id": "bad"})],
            ),
            op(1, HOOK_STATS, vec![hook.clone()]),
            // This device's own rows are already in its tables.
            op(9, USAGE, vec![usage.clone()]),
        ];
        let me = DeviceId([9; 8]);
        let batches = received(&ops, me);
        assert_eq!(batches.len(), 2);
        let dir = tempfile::TempDir::new().unwrap();
        let first = receive(&id, dir.path(), batches.clone()).await;
        assert_eq!(
            first,
            ReceiveReport {
                usage: 1,
                hooks: 1,
                skipped: 1
            },
            "the row with no kind is skipped"
        );
        receive(&id, dir.path(), batches).await;
        let rollup = super::super::memory_events::load_rollup(&id).await.unwrap();
        assert_eq!(rollup["m1"].counts.fetched, 1, "{rollup:?}");
        let groups = super::super::hook_events::load_groups(&id, None, 10)
            .await
            .unwrap();
        assert_eq!(
            groups[&("pre-tool-use".to_string(), HookPath::Daemon)].calls,
            1
        );
    }

    #[tokio::test]
    async fn a_store_with_stats_off_stores_nothing_received() {
        let id = store().await;
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(dir.path().join(".engramdb")).unwrap();
        std::fs::write(
            dir.path().join(".engramdb/config.toml"),
            "[stats]\nenabled = false\n",
        )
        .unwrap();
        let hook = serde_json::json!({
            "id": "h1", "ts": Utc::now(), "hook": "pre-tool-use", "ms": 4.0, "ok": true,
            "path": "daemon",
        });
        let batches = received(&[op(1, HOOK_STATS, vec![hook])], DeviceId([9; 8]));
        assert_eq!(
            receive(&id, dir.path(), batches).await,
            ReceiveReport::default()
        );
    }

    #[test]
    fn a_row_with_a_bad_id_is_not_sent() {
        assert!(id_ok(&object(serde_json::json!({"id": "e1"})).unwrap()));
        for bad in [
            serde_json::json!({}),
            serde_json::json!({"id": ""}),
            serde_json::json!({"id": "a\nb"}),
            serde_json::json!({"id": 7}),
        ] {
            assert!(!id_ok(&object(bad).unwrap()));
        }
    }
}
