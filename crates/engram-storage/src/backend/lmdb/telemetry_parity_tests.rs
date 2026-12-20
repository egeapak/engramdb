//! The LMDB telemetry tables against the LanceDB ones (plan, "Parity test"),
//! on the same generated events. Every read must match exactly: nothing here
//! depends on a vector distance.

use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Duration, Utc};

use super::parity_tests::Rng;
use super::telemetry::LmdbTelemetry;
use crate::backend::lance::telemetry::{hook_events, memory_events, stats_events};
use crate::telemetry::collector::{EventRow as StatRow, EventType};
use crate::telemetry::daemon_metrics::MetricsSnapshot;
use crate::telemetry::hook_events::{HookEvent, HookPath};
use crate::telemetry::memory_events::{DailySeries, EventRow, UsageKind};

/// A store id whose LanceDB folder can be created (its parent exists).
async fn lance_store() -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let sid = format!("test-lmdb-tel-{:016x}", N.fetch_add(1, Ordering::Relaxed));
    let parent = crate::telemetry::persistence::lancedb_root(&sid)
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    tokio::fs::create_dir_all(&parent).await.unwrap();
    sid
}

async fn lmdb() -> (tempfile::TempDir, LmdbTelemetry) {
    let tmp = tempfile::TempDir::new().unwrap();
    let t = LmdbTelemetry::open_at(&tmp.path().join("db"))
        .await
        .unwrap();
    (tmp, t)
}

/// A whole number of microseconds `n` steps back from `now`, distinct per `n`.
fn back(now: DateTime<Utc>, n: u64, span_days: i64) -> DateTime<Utc> {
    let step = Duration::days(span_days).num_microseconds().unwrap() / 400;
    let t = now - Duration::microseconds(step * (n as i64 % 400) + n as i64);
    DateTime::from_timestamp_micros(t.timestamp_micros()).unwrap()
}

// ---- memory_events + memory_usage --------------------------------------------

fn usage_event(rng: &mut Rng, store: &str, i: u64, now: DateTime<Utc>) -> EventRow {
    let kind = match rng.below(14) {
        12 => "a_future_kind".to_owned(),
        13 => UsageKind::Returned.as_str().to_owned(),
        k => UsageKind::ALL[k as usize].as_str().to_owned(),
    };
    EventRow {
        id: format!("ev-{i:06}"),
        ts: back(now, i, 60),
        memory_id: format!("m{}", rng.below(7)),
        store_id: store.to_owned(),
        kind,
        surface: "cli".to_owned(),
        session_id: (rng.below(4) != 0).then(|| format!("s{}", rng.below(5))),
        rank: (rng.below(2) == 0).then(|| rng.below(10) as u32),
        score: match rng.below(5) {
            0 => Some(f64::NAN),
            1 => None,
            _ => Some(rng.below(1000) as f64 / 1000.0),
        },
        query_mode: (rng.below(3) == 0).then(|| "rank".to_owned()),
        related_id: None,
    }
}

async fn same_usage(store: &str, t: &LmdbTelemetry, now: DateTime<Utc>) {
    let lance = memory_events::load_table_usage(store, None).await.unwrap();
    let ours = t.load_table_usage(None).await.unwrap();
    assert_eq!(ours.finish(store), lance.finish(store), "table usage");
    let lance = memory_events::load_table_usage(store, Some("m3"))
        .await
        .unwrap();
    let ours = t.load_table_usage(Some("m3")).await.unwrap();
    assert_eq!(
        ours.finish(store),
        lance.finish(store),
        "one memory's usage"
    );
    let rollup = memory_events::load_rollup_entries(store).await.unwrap();
    assert_eq!(rollup.len(), 7, "every memory has a rollup row");
    assert_eq!(t.load_rollup_entries().await.unwrap(), rollup, "rollup");
    for memory in [None, Some("m2")] {
        let mut a = DailySeries::empty(30, now.date_naive());
        let mut b = a.clone();
        memory_events::load_series(store, memory, &mut a)
            .await
            .unwrap();
        t.load_series(memory, &mut b).await.unwrap();
        assert_eq!(b, a, "series of {memory:?}");
    }
    for since in [None, Some(now - Duration::days(10))] {
        assert_eq!(
            t.returned_sessions(since).await.unwrap(),
            memory_events::returned_sessions(store, since)
                .await
                .unwrap(),
            "returned sessions since {since:?}"
        );
    }
}

#[tokio::test]
async fn the_lmdb_usage_events_match_the_lance_ones() {
    let store = lance_store().await;
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(21);
    let rows: Vec<EventRow> = (0..400)
        .map(|i| usage_event(&mut rng, &store, i, now))
        .collect();

    // Batches, one of them a re-ingest of rows already in.
    for (batch, dedupe) in [
        (&rows[..150], false),
        (&rows[100..250], true),
        (&rows[250..], false),
    ] {
        memory_events::ingest_rows(&store, batch, dedupe)
            .await
            .unwrap();
        t.ingest_rows(&store, batch, dedupe).await.unwrap();
    }
    same_usage(&store, &t, now).await;

    // A prune folds the old events into the bases; a second at a later cut
    // moves the watermarks on.
    for days in [40, 20] {
        let cutoff = now - Duration::days(days);
        memory_events::prune_at(&store, cutoff).await.unwrap();
        t.prune_at(&store, cutoff).await.unwrap();
        same_usage(&store, &t, now).await;
        let entries = t.load_rollup_entries().await.unwrap();
        assert!(entries.values().all(|e| e.watermark.is_some()), "pruned");
    }

    // Events older than a watermark (a late drain) are not counted; newer
    // ones are.
    let late: Vec<EventRow> = (400..460)
        .map(|i| {
            let mut e = usage_event(&mut rng, &store, i, now);
            if i.is_multiple_of(2) {
                e.ts = back(now, i, 1) - Duration::days(50);
            }
            e
        })
        .collect();
    memory_events::ingest_rows(&store, &late, true)
        .await
        .unwrap();
    t.ingest_rows(&store, &late, true).await.unwrap();
    memory_events::refresh(&store, None).await.unwrap();
    t.refresh(&store, None).await.unwrap();
    same_usage(&store, &t, now).await;
}

#[tokio::test]
async fn a_prune_with_nothing_to_prune_commits_nothing() {
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(3);
    let rows: Vec<EventRow> = (0..10)
        .map(|i| {
            let mut e = usage_event(&mut rng, "s", i, now);
            e.ts = now - Duration::seconds(i as i64);
            e
        })
        .collect();
    t.ingest_rows("s", &rows, false).await.unwrap();
    let start = t.generation().unwrap();
    t.prune_at("s", now - Duration::days(1)).await.unwrap();
    t.prune_hook_events(30).await.unwrap();
    t.prune_stats_events(30).await.unwrap();
    assert_eq!(t.generation().unwrap(), start);
}

#[tokio::test]
async fn a_frozen_row_keeps_its_events_and_a_second_prune_commits_nothing() {
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(5);
    let rows: Vec<EventRow> = (0..40)
        .map(|i| {
            let mut e = usage_event(&mut rng, "s", i, now);
            e.memory_id = format!("m{}", i % 2);
            e.ts = now - Duration::days(30) - Duration::seconds(i as i64);
            e
        })
        .collect();
    t.ingest_rows("s", &rows, false).await.unwrap();
    t.freeze_row("s", "m1").unwrap();
    let before = t.load_table_usage(Some("m1")).await.unwrap();
    t.prune_at("s", now - Duration::days(1)).await.unwrap();
    // m0's events are folded and gone; m1's stay.
    let after = t.load_table_usage(Some("m1")).await.unwrap();
    assert_eq!(
        after.finish("s"),
        before.finish("s"),
        "frozen row untouched"
    );
    let all = t.load_table_usage(None).await.unwrap().finish("s");
    assert!(
        all["m0"].counts != Default::default(),
        "m0 counted from its base"
    );
    // Only frozen events are left before the cut: nothing to commit.
    let start = t.generation().unwrap();
    t.prune_at("s", now - Duration::days(1)).await.unwrap();
    assert_eq!(t.generation().unwrap(), start);
}

#[tokio::test]
async fn long_memory_ids_match_lance_or_are_refused() {
    let store = lance_store().await;
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(8);
    // 200 bytes: the index key hashes it; it matches Lance through a prune.
    let long = "l".repeat(200);
    let rows: Vec<EventRow> = (0..60)
        .map(|i| {
            let mut e = usage_event(&mut rng, &store, i, now);
            if i % 3 == 0 {
                e.memory_id = long.clone();
            }
            e
        })
        .collect();
    memory_events::ingest_rows(&store, &rows, false)
        .await
        .unwrap();
    t.ingest_rows(&store, &rows, false).await.unwrap();
    let cutoff = now - Duration::days(30);
    memory_events::prune_at(&store, cutoff).await.unwrap();
    t.prune_at(&store, cutoff).await.unwrap();
    for memory in [None, Some(long.as_str())] {
        let lance = memory_events::load_table_usage(&store, memory)
            .await
            .unwrap();
        let ours = t.load_table_usage(memory).await.unwrap();
        assert_eq!(ours.finish(&store), lance.finish(&store), "{memory:?}");
    }

    // 600 bytes cannot key a rollup row: refused at ingest, not lost later.
    let huge = "h".repeat(600);
    let mut e = usage_event(&mut rng, "s", 900, now);
    e.memory_id = huge.clone();
    t.ingest_rows("s", &[e], false).await.unwrap();
    let usage = t.load_table_usage(Some(&huge)).await.unwrap().finish("s");
    assert!(!usage.contains_key(&huge), "refused");
}

#[tokio::test]
async fn an_overwrite_moves_the_event_to_its_new_memory() {
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(9);
    let mut e = usage_event(&mut rng, "s", 1, now);
    e.memory_id = "a".to_owned();
    e.kind = UsageKind::Fetched.as_str().to_owned();
    t.ingest_rows("s", std::slice::from_ref(&e), false)
        .await
        .unwrap();
    e.memory_id = "b".to_owned();
    t.ingest_rows("s", std::slice::from_ref(&e), false)
        .await
        .unwrap();
    let a = t.load_table_usage(Some("a")).await.unwrap().finish("s");
    assert!(
        a.get("a").is_none_or(|u| u.counts.fetched == 0),
        "a lost its event: {a:?}"
    );
    let b = t.load_table_usage(Some("b")).await.unwrap().finish("s");
    assert_eq!(b["b"].counts.fetched, 1);
    let rollup = t.load_rollup_entries().await.unwrap();
    assert_eq!(rollup["a"].usage.counts.fetched, 0, "a's rollup refreshed");
    assert_eq!(rollup["b"].usage.counts.fetched, 1);
}

#[tokio::test]
async fn a_read_only_open_creates_nothing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db = tmp.path().join("db");
    assert!(LmdbTelemetry::open_existing_at(&db)
        .await
        .unwrap()
        .is_none());
    assert!(!db.exists());
    let t = LmdbTelemetry::open_at(&db).await.unwrap();
    t.append_hook_events(
        &[hook(1, Utc::now(), "pre-tool-use", HookPath::Daemon)],
        false,
    )
    .await
    .unwrap();
    let ro = LmdbTelemetry::open_existing_at(&db).await.unwrap().unwrap();
    let groups = ro.load_hook_groups(None, 4).await.unwrap();
    assert_eq!(groups.values().map(|g| g.calls).sum::<u64>(), 1);
    assert!(ro.append_hook_events(&[], false).await.is_ok());
}

// ---- hook_events --------------------------------------------------------------

fn hook(i: u64, ts: DateTime<Utc>, name: &str, path: HookPath) -> HookEvent {
    HookEvent {
        id: format!("h-{i:06}"),
        ts,
        hook: name.to_owned(),
        duration_ms: (i % 37) as f64 + 0.5,
        ok: !i.is_multiple_of(9),
        path,
        session_id: (!i.is_multiple_of(3)).then(|| format!("s{}", i % 4)),
        device: i.is_multiple_of(11).then(|| "00000000000000aa".to_owned()),
    }
}

#[tokio::test]
async fn the_lmdb_hook_events_match_the_lance_ones() {
    let store = lance_store().await;
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let events: Vec<HookEvent> = (0..300u64)
        .map(|i| {
            let name = ["pre-tool-use", "session-start", "user-prompt-submit"][(i % 3) as usize];
            let path = if i.is_multiple_of(5) {
                HookPath::InProcess
            } else {
                HookPath::Daemon
            };
            hook(i, back(now, i, 45), name, path)
        })
        .collect();
    for (batch, dedupe) in [(&events[..200], false), (&events[150..], true)] {
        hook_events::append(&store, batch, dedupe).await.unwrap();
        t.append_hook_events(batch, dedupe).await.unwrap();
    }
    for (days, cap) in [(None, 16), (Some(30), 16), (Some(30), 1000)] {
        let groups = t.load_hook_groups(days, cap).await.unwrap();
        assert_eq!(groups.len(), 6, "three hooks on two paths");
        assert_eq!(
            t.load_hook_groups(days, cap).await.unwrap(),
            hook_events::load_groups(&store, days, cap).await.unwrap(),
            "window {days:?}, cap {cap}"
        );
    }
    hook_events::prune(&store, 20).await.unwrap();
    t.prune_hook_events(20).await.unwrap();
    assert_eq!(
        t.load_hook_groups(None, 1000).await.unwrap(),
        hook_events::load_groups(&store, None, 1000).await.unwrap(),
    );
}

// ---- stats_events -------------------------------------------------------------

fn stat(i: u64, ts: DateTime<Utc>) -> StatRow {
    let types = [
        EventType::ToolCall,
        EventType::Stage,
        EventType::QueryOutcome,
        EventType::Retrieval,
    ];
    StatRow {
        ts,
        event_type: types[(i % 4) as usize],
        tool: i.is_multiple_of(2).then(|| "query".to_owned()),
        stage: i.is_multiple_of(3).then(|| "rerank".to_owned()),
        duration_ms: (!i.is_multiple_of(5)).then_some(i as f64 / 3.0),
        success: (!i.is_multiple_of(7)).then_some(i.is_multiple_of(2)),
        hit: i.is_multiple_of(6).then_some(true),
        retrieval_quality: i.is_multiple_of(8).then(|| "good".to_owned()),
        session_id: (!i.is_multiple_of(4)).then(|| format!("s{}", i % 3)),
        memory_ids: (i % 4 == 3).then(|| format!("[\"m{i}\"]")),
    }
}

#[tokio::test]
async fn the_lmdb_stats_events_match_the_lance_ones() {
    let store = lance_store().await;
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let events: Vec<StatRow> = (0..200).map(|i| stat(i, back(now, i, 50))).collect();
    for batch in events.chunks(70) {
        stats_events::append(&store, batch).await.unwrap();
        t.append_stats_events(batch).await.unwrap();
    }
    let dbg = |rows: Vec<StatRow>| format!("{rows:?}");
    for cap in [10, 1000] {
        assert_eq!(
            dbg(t.load_recent_stats(cap).await.unwrap()),
            dbg(stats_events::load_recent(&store, cap).await.unwrap()),
            "cap {cap}"
        );
    }
    stats_events::prune_older_than(&store, 25).await.unwrap();
    t.prune_stats_events(25).await.unwrap();
    assert_eq!(
        dbg(t.load_recent_stats(1000).await.unwrap()),
        dbg(stats_events::load_recent(&store, 1000).await.unwrap()),
    );
}

// ---- daemon_metrics -----------------------------------------------------------

#[tokio::test]
async fn the_newest_metrics_snapshot_is_read_back_and_old_ones_pruned() {
    let (_tmp, t) = lmdb().await;
    assert!(t.load_latest_metrics().await.unwrap().is_none());
    let old = Utc::now() - Duration::days(40);
    for i in 0..5u64 {
        t.put_metrics(
            old + Duration::seconds(i as i64),
            222,
            i,
            MetricsSnapshot {
                embed: i,
                ..MetricsSnapshot::default()
            },
        )
        .await
        .unwrap();
    }
    let snap = MetricsSnapshot {
        embed: 9,
        classify: 4,
        rerank: 2,
        meta: 5,
        status: 3,
        title: 7,
    };
    t.persist_metrics(222, 120, snap).await.unwrap();
    assert_eq!(
        t.count_metrics().await.unwrap(),
        1,
        "stale snapshots pruned"
    );
    let latest = t.load_latest_metrics().await.unwrap().unwrap();
    assert_eq!(latest.snapshot.total(), 9 + 4 + 2 + 5 + 3 + 7);
    assert_eq!(latest.snapshot.title, 7);
    assert_eq!(latest.uptime_secs, 120);
}
