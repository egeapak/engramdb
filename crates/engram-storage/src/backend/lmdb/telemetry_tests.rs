//! The LMDB telemetry tables on their own: dedupe, windows, prunes that
//! commit nothing, frozen rollup rows and long memory ids. (Until 0.12 the
//! same events were also held to the LanceDB tables' answers.)

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Duration, Utc};

use super::fixtures::Rng;
use super::telemetry::LmdbTelemetry;
use crate::telemetry::collector::{EventRow as StatRow, EventType};
use crate::telemetry::daemon_metrics::MetricsSnapshot;
use crate::telemetry::hook_events::{HookEvent, HookPath};
use crate::telemetry::memory_events::{
    DailySeries, EventRow, UsageAccumulator, UsageCounts, UsageKind,
};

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

/// The usage the tables must report, computed from the events alone: each
/// prune folds what it cut into a base per memory (sessions counted per
/// prune and summed, the declared over-count), and a raw event counts only
/// at or after its memory's watermark.
#[derive(Default)]
struct UsageModel {
    /// Every event ingested, by id (a re-ingest changes nothing).
    events: BTreeMap<String, EventRow>,
    /// Ids still in the raw table.
    raw: BTreeSet<String>,
    bases: HashMap<String, UsageCounts>,
    /// Each memory's watermark, worked out here from the rule, never read
    /// back from the tables.
    watermarks: BTreeMap<String, DateTime<Utc>>,
}

impl UsageModel {
    fn ingest(&mut self, rows: &[EventRow]) {
        for e in rows {
            if self.events.contains_key(&e.id) {
                continue;
            }
            self.events.insert(e.id.clone(), e.clone());
            self.raw.insert(e.id.clone());
        }
    }

    /// Folds the raw events before `cutoff` that count (at or after the
    /// memory's watermark before this prune) and drops every raw event
    /// before it. Every memory with such an event gets the watermark
    /// `min(cutoff, newest of those events + 1 µs)`, or keeps a later one
    /// it had.
    fn prune(&mut self, cutoff: DateTime<Utc>) {
        let mut accs: HashMap<String, UsageAccumulator> = HashMap::new();
        let cut: Vec<String> = self
            .raw
            .iter()
            .filter(|id| self.events[*id].ts < cutoff)
            .cloned()
            .collect();
        let newest = cut.iter().map(|id| self.events[id].ts).max();
        let mark = newest.map_or(cutoff, |n| cutoff.min(n + Duration::microseconds(1)));
        let affected: BTreeSet<String> = cut
            .iter()
            .map(|id| self.events[id].memory_id.clone())
            .collect();
        let watermarks = self.watermarks.clone();
        for id in cut {
            self.raw.remove(&id);
            let e = &self.events[&id];
            if watermarks.get(&e.memory_id).is_some_and(|w| e.ts < *w) {
                continue;
            }
            if let Some(kind) = UsageKind::parse(&e.kind) {
                accs.entry(e.memory_id.clone()).or_default().add(
                    kind,
                    e.ts,
                    e.session_id.as_deref(),
                );
            }
        }
        for (memory, acc) in accs {
            self.bases.entry(memory).or_default().merge(&acc.finish());
        }
        for memory in affected {
            let w = self.watermarks.entry(memory).or_insert(mark);
            *w = (*w).max(mark);
        }
    }

    /// Base plus the raw events at or after the watermark, per memory.
    fn totals(&self) -> BTreeMap<String, UsageCounts> {
        let mut accs: HashMap<String, UsageAccumulator> = HashMap::new();
        for id in &self.raw {
            let e = &self.events[id];
            if self.watermarks.get(&e.memory_id).is_some_and(|w| e.ts < *w) {
                continue;
            }
            if let Some(kind) = UsageKind::parse(&e.kind) {
                accs.entry(e.memory_id.clone()).or_default().add(
                    kind,
                    e.ts,
                    e.session_id.as_deref(),
                );
            }
        }
        let memories: BTreeSet<&String> = self.bases.keys().chain(accs.keys()).collect();
        memories
            .into_iter()
            .map(|m| {
                let mut c = self.bases.get(m).cloned().unwrap_or_default();
                if let Some(acc) = accs.get(m) {
                    c.merge(&acc.finish());
                }
                (m.clone(), c)
            })
            .filter(|(_, c)| !c.is_empty())
            .collect()
    }

    /// The raw events' daily series (every event still in the table).
    fn series(&self, memory: Option<&str>, now: DateTime<Utc>) -> DailySeries {
        let mut series = DailySeries::empty(30, now.date_naive());
        for id in &self.raw {
            let e = &self.events[id];
            if memory.is_some_and(|m| m != e.memory_id) {
                continue;
            }
            if let Some(kind) = UsageKind::parse(&e.kind) {
                series.add(kind, e.ts);
            }
        }
        series
    }

    fn returned_sessions(&self, since: Option<DateTime<Utc>>) -> HashMap<String, HashSet<String>> {
        let mut out: HashMap<String, HashSet<String>> = HashMap::new();
        for id in &self.raw {
            let e = &self.events[id];
            if since.is_some_and(|s| e.ts < s) || e.kind != UsageKind::Returned.as_str() {
                continue;
            }
            if let Some(s) = &e.session_id {
                out.entry(e.memory_id.clone())
                    .or_default()
                    .insert(s.clone());
            }
        }
        out
    }
}

async fn watermarks(t: &LmdbTelemetry) -> BTreeMap<String, DateTime<Utc>> {
    t.load_rollup_entries()
        .await
        .unwrap()
        .into_iter()
        .filter_map(|(id, e)| e.watermark.map(|w| (id, w)))
        .collect()
}

/// The table's answers against the model: the current usage (rollup plus
/// raw events) of every memory and of one, the rollup rows, the daily
/// series and the returned sessions.
async fn same_as_model(model: &UsageModel, store: &str, t: &LmdbTelemetry, now: DateTime<Utc>) {
    assert_eq!(watermarks(t).await, model.watermarks, "watermarks");
    let want = model.totals();
    assert_eq!(want.len(), 7, "every memory has usage");
    let got: BTreeMap<String, UsageCounts> = t
        .load_table_usage(None)
        .await
        .unwrap()
        .finish(store)
        .into_iter()
        .map(|(id, u)| (id, u.counts))
        .filter(|(_, c)| !c.is_empty())
        .collect();
    assert_eq!(got, want, "current usage");
    let one = t.load_table_usage(Some("m3")).await.unwrap().finish(store);
    assert_eq!(
        one.get("m3").map(|u| u.counts.clone()).unwrap_or_default(),
        want.get("m3").cloned().unwrap_or_default(),
        "one memory's usage"
    );
    let rollup: BTreeMap<String, UsageCounts> = t
        .load_rollup_entries()
        .await
        .unwrap()
        .into_iter()
        .map(|(id, e)| (id, e.usage.counts))
        .filter(|(_, c)| !c.is_empty())
        .collect();
    assert_eq!(rollup, want, "the rollup rows are current");
    for memory in [None, Some("m2")] {
        let mut got = DailySeries::empty(30, now.date_naive());
        t.load_series(memory, &mut got).await.unwrap();
        assert_eq!(got, model.series(memory, now), "series of {memory:?}");
    }
    for since in [None, Some(now - Duration::days(10))] {
        assert_eq!(
            t.returned_sessions(since).await.unwrap(),
            model.returned_sessions(since),
            "returned sessions since {since:?}"
        );
    }
}

/// The whole life of the usage tables, held to a model computed from the
/// events: batches with a re-ingest, two prunes, late events below the
/// watermarks, unknown kinds, a cutoff in the future and a refresh of
/// every row.
#[tokio::test]
async fn usage_follows_its_model_through_ingests_prunes_and_late_events() {
    let store = "s";
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(21);
    let mut model = UsageModel::default();
    let rows: Vec<EventRow> = (0..400)
        .map(|i| usage_event(&mut rng, store, i, now))
        .collect();
    assert!(rows.iter().any(|e| UsageKind::parse(&e.kind).is_none()));

    // Batches, one of them a re-ingest of rows already in.
    for (batch, dedupe) in [
        (&rows[..150], false),
        (&rows[100..250], true),
        (&rows[250..], false),
    ] {
        t.ingest_rows(store, batch, dedupe).await.unwrap();
        model.ingest(batch);
    }
    same_as_model(&model, store, &t, now).await;

    // A prune folds the old events into the bases; a second at a later cut
    // moves the watermarks on.
    for days in [40, 20] {
        let cutoff = crate::telemetry::memory_events::trunc_us(now - Duration::days(days));
        let before = watermarks(&t).await;
        t.prune_at(store, cutoff).await.unwrap();
        model.prune(cutoff);
        let after = watermarks(&t).await;
        assert!(!after.is_empty(), "pruned");
        for (memory, w) in &after {
            assert!(*w <= cutoff, "{memory}'s watermark passed the cutoff");
            assert!(
                before.get(memory).is_none_or(|b| b <= w),
                "{memory}'s watermark moved back"
            );
        }
        same_as_model(&model, store, &t, now).await;
    }

    // Events older than a watermark (a late drain) are not counted; newer
    // ones are.
    let wm = watermarks(&t).await;
    let late: Vec<EventRow> = (400..460)
        .map(|i| {
            let mut e = usage_event(&mut rng, store, i, now);
            if i.is_multiple_of(2) {
                e.ts = back(now, i, 1) - Duration::days(50);
            }
            e
        })
        .collect();
    assert!(
        late.iter()
            .any(|e| wm.get(&e.memory_id).is_some_and(|w| e.ts < *w)),
        "fixture: no late event falls below a watermark"
    );
    t.ingest_rows(store, &late, true).await.unwrap();
    model.ingest(&late);
    t.refresh(store, None).await.unwrap();
    same_as_model(&model, store, &t, now).await;

    // A cutoff in the future folds every event: the counts stay, the raw
    // table is empty.
    let future = crate::telemetry::memory_events::trunc_us(now + Duration::days(1));
    t.prune_at(store, future).await.unwrap();
    model.prune(future);
    assert!(model.raw.is_empty());
    same_as_model(&model, store, &t, now).await;

    // The watermarks stop at the newest folded event, not at the future
    // cutoff: an event of every memory a moment later still counts.
    let newest = model.events.values().map(|e| e.ts).max().unwrap();
    let after: Vec<EventRow> = (460..467)
        .map(|i| {
            let mut e = usage_event(&mut rng, store, i, now);
            e.memory_id = format!("m{}", i - 460);
            e.kind = UsageKind::Fetched.as_str().to_string();
            e.ts = newest + Duration::milliseconds(1);
            e
        })
        .collect();
    let fetched_before = model.totals();
    t.ingest_rows(store, &after, true).await.unwrap();
    model.ingest(&after);
    t.refresh(store, None).await.unwrap();
    same_as_model(&model, store, &t, now).await;
    let counted = model.totals();
    for e in &after {
        let was = fetched_before.get(&e.memory_id).map_or(0, |c| c.fetched);
        assert_eq!(
            counted[&e.memory_id].fetched,
            was + 1,
            "{} lost an event after a future cutoff",
            e.memory_id
        );
    }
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
async fn long_memory_ids_are_kept_or_refused() {
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let mut rng = Rng(8);
    // 200 bytes: the index key hashes it; its counts survive a prune.
    let long = "l".repeat(200);
    let rows: Vec<EventRow> = (0..60)
        .map(|i| {
            let mut e = usage_event(&mut rng, "s", i, now);
            if i % 3 == 0 {
                e.memory_id = long.clone();
            }
            e
        })
        .collect();
    t.ingest_rows("s", &rows, false).await.unwrap();
    let counts =
        |u: &std::collections::BTreeMap<String, crate::telemetry::memory_events::MemoryUsage>| {
            u.get(&long)
                .map(|u| (u.counts.returned, u.counts.injected, u.counts.fetched))
        };
    let before = t.load_table_usage(Some(&long)).await.unwrap().finish("s");
    let want = (
        rows.iter()
            .filter(|e| e.memory_id == long && e.kind == UsageKind::Returned.as_str())
            .count() as u64,
        rows.iter()
            .filter(|e| e.memory_id == long && e.kind == UsageKind::Injected.as_str())
            .count() as u64,
        rows.iter()
            .filter(|e| e.memory_id == long && e.kind == UsageKind::Fetched.as_str())
            .count() as u64,
    );
    assert_eq!(counts(&before), Some(want));
    t.prune_at("s", now - Duration::days(30)).await.unwrap();
    let after = t.load_table_usage(Some(&long)).await.unwrap().finish("s");
    assert_eq!(counts(&after), Some(want), "the prune folded them");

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
async fn hook_events_dedupe_group_and_prune() {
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
    // The second batch repeats 50 events: deduped by id.
    for (batch, dedupe) in [(&events[..200], false), (&events[150..], true)] {
        t.append_hook_events(batch, dedupe).await.unwrap();
    }
    let calls =
        |g: &crate::telemetry::hook_events::Groups| g.values().map(|g| g.calls).sum::<u64>();
    for (days, cap) in [(None, 16), (Some(30), 16), (Some(30), 1000)] {
        let groups = t.load_hook_groups(days, cap).await.unwrap();
        assert_eq!(groups.len(), 6, "three hooks on two paths");
        let since = days.map(|d| now - Duration::days(d as i64));
        let want = events
            .iter()
            .filter(|e| since.is_none_or(|s| e.ts >= s))
            .count() as u64;
        assert_eq!(calls(&groups), want, "window {days:?}, cap {cap}");
    }
    t.prune_hook_events(20).await.unwrap();
    let left = events
        .iter()
        .filter(|e| e.ts >= now - Duration::days(20))
        .count() as u64;
    assert_eq!(calls(&t.load_hook_groups(None, 1000).await.unwrap()), left);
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
async fn stats_events_read_back_newest_first_and_prune() {
    let (_tmp, t) = lmdb().await;
    let now = Utc::now();
    let events: Vec<StatRow> = (0..200).map(|i| stat(i, back(now, i, 50))).collect();
    for batch in events.chunks(70) {
        t.append_stats_events(batch).await.unwrap();
    }
    let newest = |rows: &[StatRow], n: usize| {
        let mut rows = rows.to_vec();
        rows.sort_by_key(|r| std::cmp::Reverse(r.ts));
        rows.truncate(n);
        format!("{rows:?}")
    };
    for cap in [10, 1000] {
        let got = t.load_recent_stats(cap).await.unwrap();
        assert_eq!(newest(&got, cap), newest(&events, cap), "cap {cap}");
    }
    t.prune_stats_events(25).await.unwrap();
    let left = events
        .iter()
        .filter(|e| e.ts >= now - Duration::days(25))
        .count();
    assert_eq!(t.load_recent_stats(1000).await.unwrap().len(), left);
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
