//! The logical export (plan D13, D14): what a backup writes reads back into
//! an empty environment as the same records, a damaged or newer dump is
//! refused before anything is written, and a table that already holds rows
//! is never overwritten.

use chrono::{DateTime, Duration, Utc};

use super::conversations::LmdbConversationIndex;
use super::export::TableExport;
use super::harvest_parity_tests::conversation;
use super::memories::LmdbIndex;
use super::parity_tests::{vectors, Rng, DIMS};
use super::telemetry::LmdbTelemetry;
use crate::telemetry::collector::{EventRow as StatRow, EventType};
use crate::telemetry::daemon_metrics::MetricsSnapshot;
use crate::telemetry::hook_events::{HookEvent, HookPath};
use crate::telemetry::memory_events::{EventRow, UsageKind};

const STORE: &str = "test-export-store";

fn micros(t: DateTime<Utc>) -> DateTime<Utc> {
    DateTime::from_timestamp_micros(t.timestamp_micros()).unwrap()
}

fn lines(tables: &[TableExport]) -> Vec<(String, Vec<String>)> {
    tables
        .iter()
        .map(|t| (t.header.table.clone(), t.lines.clone()))
        .collect()
}

fn copy(t: &TableExport) -> TableExport {
    TableExport {
        header: t.header.clone(),
        lines: t.lines.clone(),
    }
}

async fn telemetry_with_rows() -> (tempfile::TempDir, LmdbTelemetry) {
    let tmp = tempfile::TempDir::new().unwrap();
    let t = LmdbTelemetry::open_at(&tmp.path().join("db"))
        .await
        .unwrap();
    let now = micros(Utc::now());
    let events: Vec<EventRow> = (0..40u64)
        .map(|i| EventRow {
            id: format!("ev-{i:03}"),
            ts: now - Duration::minutes(i as i64),
            memory_id: format!("m{}", i % 5),
            store_id: STORE.to_owned(),
            kind: if i == 7 {
                "a_future_kind".to_owned()
            } else {
                UsageKind::ALL[(i % 3) as usize].as_str().to_owned()
            },
            surface: "cli".to_owned(),
            session_id: (i % 3 != 0).then(|| format!("s{}", i % 4)),
            rank: (i % 2 == 0).then_some(i as u32),
            // A NaN score is stored as no score, as on Lance.
            score: Some(if i == 3 { f64::NAN } else { i as f64 / 7.0 }),
            query_mode: None,
            related_id: None,
        })
        .collect();
    t.ingest_rows(STORE, &events, false).await.unwrap();
    let hooks: Vec<HookEvent> = (0..10u64)
        .map(|i| HookEvent {
            id: format!("h-{i:03}"),
            ts: now - Duration::seconds(i as i64),
            hook: "pre-tool-use".to_owned(),
            duration_ms: if i == 4 { f64::NAN } else { i as f64 + 0.25 },
            ok: i % 3 != 0,
            path: if i % 2 == 0 {
                HookPath::Daemon
            } else {
                HookPath::InProcess
            },
            session_id: Some(format!("s{i}")),
            device: None,
        })
        .collect();
    t.append_hook_events(&hooks, false).await.unwrap();
    let stats: Vec<StatRow> = (0..10u64)
        .map(|i| StatRow {
            ts: now - Duration::seconds(i as i64),
            event_type: EventType::ToolCall,
            tool: Some("query".to_owned()),
            stage: None,
            duration_ms: Some(i as f64 / 3.0),
            success: Some(true),
            hit: None,
            retrieval_quality: None,
            session_id: None,
            memory_ids: None,
        })
        .collect();
    t.append_stats_events(&stats).await.unwrap();
    t.put_metrics(
        now,
        7,
        60,
        MetricsSnapshot {
            embed: 3,
            ..MetricsSnapshot::default()
        },
    )
    .await
    .unwrap();
    (tmp, t)
}

#[tokio::test]
async fn telemetry_reads_back_as_the_same_records() {
    let (_a, t) = telemetry_with_rows().await;
    let first = t.export().await.unwrap();
    let rows: Vec<usize> = first.iter().map(|t| t.lines.len()).collect();
    // daemon_metrics, hook_events (the NaN one left out), memory_events,
    // memory_usage (5 memories), stats_events.
    assert_eq!(rows, vec![1, 9, 40, 5, 10]);

    let b = tempfile::TempDir::new().unwrap();
    let back = LmdbTelemetry::open_at(&b.path().join("db")).await.unwrap();
    let names = back.import(first.iter().map(copy).collect()).await.unwrap();
    assert_eq!(names.len(), 5);
    assert_eq!(lines(&back.export().await.unwrap()), lines(&first));

    // The derived index is rebuilt: per-memory reads agree.
    for m in ["m0", "m3"] {
        let ours = back.load_table_usage(Some(m)).await.unwrap();
        let theirs = t.load_table_usage(Some(m)).await.unwrap();
        assert_eq!(ours.finish(STORE), theirs.finish(STORE), "{m}");
    }
    assert_eq!(
        back.load_rollup_entries().await.unwrap(),
        t.load_rollup_entries().await.unwrap()
    );

    // A second restore over rows is refused.
    let err = back.import(first).await.unwrap_err();
    assert!(format!("{err:#}").contains("already holds rows"), "{err:#}");
}

#[tokio::test]
async fn a_damaged_or_newer_telemetry_dump_writes_nothing() {
    let (_a, t) = telemetry_with_rows().await;
    let first = t.export().await.unwrap();
    let b = tempfile::TempDir::new().unwrap();
    let back = LmdbTelemetry::open_at(&b.path().join("db")).await.unwrap();

    let mut damaged: Vec<TableExport> = first.iter().map(copy).collect();
    let last = damaged.len() - 1;
    damaged[last].lines[3] = "{\"ts_micros\": 1, \"id\":".to_owned();
    let err = back.import(damaged).await.unwrap_err();
    assert!(format!("{err:#}").contains("stats_events"), "{err:#}");

    let mut newer: Vec<TableExport> = first.iter().map(copy).collect();
    newer[0].header.layout += 1;
    let err = back.import(newer).await.unwrap_err();
    assert!(format!("{err:#}").contains("layout"), "{err:#}");

    assert!(
        back.export()
            .await
            .unwrap()
            .iter()
            .all(|t| t.lines.is_empty()),
        "a refused import wrote rows"
    );
}

#[tokio::test]
async fn conversations_and_vectors_read_back_as_the_same_records() {
    let mut rng = Rng(77);
    let centers: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..DIMS).map(|_| rng.unit() as f32 - 0.5).collect())
        .collect();
    let a = tempfile::TempDir::new().unwrap();
    let db = a.path().join("db");

    let c = LmdbConversationIndex::open_at(&db, DIMS).await.unwrap();
    let digests = vectors(&mut rng, &centers, 12);
    let summaries = vectors(&mut rng, &centers, 12);
    for i in 0..12 {
        let summary = (i % 2 == 0).then(|| summaries[i].clone());
        let row = conversation(&mut rng, i, digests[i].clone(), summary);
        c.upsert(&row).await.unwrap();
    }
    c.record_model("onnx/test-model").await.unwrap();
    let conv = c.export().await.unwrap();
    assert_eq!(conv.lines.len(), 12);
    assert_eq!(LmdbConversationIndex::export_width(&conv), Some(DIMS));

    let index = LmdbIndex::new(&db, DIMS).await.unwrap();
    for i in 0..6 {
        let chunks = vectors(&mut rng, &centers, 1 + i % 3);
        let sha = (i != 2).then(|| format!("{i:064x}"));
        index
            .upsert_chunks(&format!("mem-{i}"), chunks, sha.as_deref())
            .await
            .unwrap();
    }
    let vecs = index.export_vectors().await.unwrap();
    assert_eq!(vecs.lines.len(), 6);
    assert_eq!(LmdbIndex::export_width(&vecs), Some(DIMS));

    let b = tempfile::TempDir::new().unwrap();
    let db_b = b.path().join("db");
    let c_b = LmdbConversationIndex::open_at(&db_b, DIMS).await.unwrap();
    assert_eq!(c_b.import(copy(&conv)).await.unwrap(), 12);
    let again = c_b.export().await.unwrap();
    assert_eq!(again.lines, conv.lines);
    assert_eq!(again.header.meta, conv.header.meta);
    assert!(
        c_b.import(copy(&conv)).await.is_err(),
        "rows are never overwritten"
    );

    let i_b = LmdbIndex::new(&db_b, DIMS).await.unwrap();
    assert_eq!(i_b.import_vectors(copy(&vecs)).await.unwrap(), 6);
    let again = i_b.export_vectors().await.unwrap();
    assert_eq!(again.lines, vecs.lines);
    assert_eq!(again.header.meta, vecs.header.meta);

    // Another width is refused before anything is written.
    let other = tempfile::TempDir::new().unwrap();
    let wide = LmdbIndex::new(&other.path().join("db"), DIMS * 2)
        .await
        .unwrap();
    assert!(wide.import_vectors(copy(&vecs)).await.is_err());
    assert!(wide.export_vectors().await.unwrap().lines.is_empty());
}
