//! The import of an upgraded store's LanceDB tables into LMDB (plan phase 3,
//! PR 3.1): a store whose `lancedb/` an older binary wrote, opened by this
//! one, keeps its vectors, conversations and telemetry, and a later write to
//! `lancedb/` by an older process still running is imported again.

use super::*;
use crate::backend::lance;
use crate::backend::lmdb::conversations::LmdbConversationIndex;
use crate::backend::lmdb::lance_import::{self, Stamp};
use crate::backend::lmdb::telemetry::LmdbTelemetry;
use crate::index::conversations::ConversationRow;
use crate::registry::InMemoryRegistry;
use crate::telemetry::collector::{EventRow as StatRow, EventType};
use crate::telemetry::daemon_metrics::MetricsSnapshot;
use crate::telemetry::hook_events::{HookEvent, HookPath};
use crate::telemetry::memory_events::EventRow;
use engram_types::Provenance;
use tempfile::TempDir;

fn memory(id: &str) -> Memory {
    let mut m = Memory::new(
        MemoryType::Decision,
        format!("summary {id}"),
        format!("content {id}"),
        Provenance::human(),
    );
    m.id = id.to_owned();
    m
}

/// A vector of `dims` values, different per `seed`.
fn vector(dims: usize, seed: usize) -> Vec<f32> {
    (0..dims)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 50.0)
        .collect()
}

fn usage(i: u64, store: &str, memory: &str) -> EventRow {
    EventRow {
        id: format!("ev-{i:04}"),
        ts: Utc::now() - chrono::Duration::minutes(i as i64 + 1),
        memory_id: memory.to_owned(),
        store_id: store.to_owned(),
        kind: if i.is_multiple_of(2) {
            "returned"
        } else {
            "fetched"
        }
        .to_owned(),
        surface: "cli".to_owned(),
        session_id: Some(format!("s{}", i % 3)),
        rank: Some(1),
        score: Some(0.5),
        query_mode: None,
        related_id: None,
    }
}

fn hook(i: u64) -> HookEvent {
    HookEvent {
        id: format!("h-{i:04}"),
        ts: DateTime::from_timestamp_micros(
            (Utc::now() - chrono::Duration::minutes(i as i64 + 1)).timestamp_micros(),
        )
        .unwrap(),
        hook: "pre-tool-use".to_owned(),
        duration_ms: i as f64 + 0.5,
        ok: !i.is_multiple_of(5),
        path: HookPath::parse("daemon").unwrap(),
        session_id: Some("s1".to_owned()),
        device: None,
    }
}

fn stat(i: u64) -> StatRow {
    StatRow {
        ts: DateTime::from_timestamp_micros(
            (Utc::now() - chrono::Duration::minutes(i as i64 + 1)).timestamp_micros(),
        )
        .unwrap(),
        event_type: EventType::ToolCall,
        tool: Some("query".to_owned()),
        stage: None,
        duration_ms: Some(i as f64),
        success: Some(true),
        hit: None,
        retrieval_quality: None,
        session_id: Some("s1".to_owned()),
        memory_ids: None,
    }
}

fn conversation(session: &str, dims: usize) -> ConversationRow {
    ConversationRow {
        session_id: session.to_owned(),
        project_id: "p".into(),
        cwd: Some("/work".into()),
        git_branch: Some("main".into()),
        started_at: None,
        ended_at: Some(Utc::now()),
        indexed_at: DateTime::from_timestamp(1_700_000_000, 0).unwrap(),
        user_turns: 3,
        assistant_turns: 4,
        first_prompt: Some("hello".into()),
        indexed_chars: 100,
        indexed_complete: true,
        digest_sha256: format!("{:064x}", 7),
        summary: Some("a summary".into()),
        summary_updated_at: None,
        digest_vec: vector(dims, 1),
        summary_vec: Some(vector(dims, 2)),
    }
}

/// The store's LMDB `db/` folder is removed, as on a machine that only ever
/// ran a LanceDB binary.
async fn forget_lmdb(lance_dir: &Path) {
    crate::release_index_handles();
    let db = crate::backend::lmdb::db_dir_beside(lance_dir);
    async_fs::remove_dir_all(&db).await.unwrap();
}

async fn rollups(store_id: &str, db: &Path) -> (String, String) {
    let lance = lance::telemetry::memory_events::load_rollup_entries(store_id)
        .await
        .unwrap();
    let lmdb = LmdbTelemetry::open_at(db)
        .await
        .unwrap()
        .load_rollup_entries()
        .await
        .unwrap();
    // Times aside (`refreshed_at` is not compared by the read API; the
    // totals and watermark are).
    (format!("{lance:?}"), format!("{lmdb:?}"))
}

#[tokio::test]
async fn an_upgraded_store_keeps_its_vectors_conversations_and_telemetry() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    for id in ["mem-a", "mem-b", "mem-c"] {
        // Made well before the upgrade: a re-import looks back only
        // `REREAD_SLACK` before its last read.
        let mut m = memory(id);
        m.created_at = Utc::now() - chrono::Duration::hours(1);
        m.updated_at = m.created_at;
        store.create(&m).await.unwrap();
    }
    let store_id = store.project_id.clone();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    drop(store);

    // What a 0.10 binary left: vectors of two memories (and of one whose
    // file is gone), a conversation, telemetry of every kind.
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_chunks_batch(&[
        (
            "mem-a".into(),
            vec![vector(dims, 3), vector(dims, 4)],
            Some("digest-a".into()),
        ),
        (
            "mem-b".into(),
            vec![vector(dims, 5)],
            Some("digest-b".into()),
        ),
        ("mem-gone".into(), vec![vector(dims, 6)], None),
    ])
    .await
    .unwrap();
    let conversations = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    conversations
        .upsert(&conversation("sess-1", dims))
        .await
        .unwrap();
    // Indexed before the upgrade, summarized after it (below).
    let mut plain = conversation("sess-3", dims);
    plain.summary = None;
    plain.summary_vec = None;
    conversations.upsert(&plain).await.unwrap();
    conversations.record_model("model-x").await.unwrap();
    let events: Vec<EventRow> = (0..12)
        .map(|i| usage(i, &store_id, if i % 3 == 0 { "mem-a" } else { "mem-b" }))
        .collect();
    lance::telemetry::memory_events::ingest_rows(&store_id, &events, true)
        .await
        .unwrap();
    let hooks: Vec<HookEvent> = (0..9).map(hook).collect();
    lance::telemetry::hook_events::append(&store_id, &hooks, false)
        .await
        .unwrap();
    let stats: Vec<StatRow> = (0..5).map(stat).collect();
    lance::telemetry::stats_events::append(&store_id, &stats)
        .await
        .unwrap();
    let snap = MetricsSnapshot {
        embed: 4,
        classify: 1,
        rerank: 2,
        meta: 0,
        status: 3,
        title: 1,
    };
    lance::telemetry::daemon_metrics::persist_at(&lance_dir, 42, 600, snap)
        .await
        .unwrap();
    drop((old, conversations));
    forget_lmdb(&lance_dir).await;

    // The upgrade: an ordinary open.
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let a = store.index.chunks_for_memory("mem-a").await.unwrap();
    assert_eq!(a.len(), 2, "both of mem-a's chunks came");
    for (got, want) in a.iter().zip([vector(dims, 3), vector(dims, 4)]) {
        let err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 0.02, "int8 vectors stay within the quantization step");
    }
    let digests = store.index.list_embed_digests().await.unwrap();
    assert_eq!(digests.get("mem-a"), Some(&Some("digest-a".to_owned())));
    assert_eq!(digests.get("mem-b"), Some(&Some("digest-b".to_owned())));
    assert!(
        digests.contains_key("mem-gone"),
        "a memory with no file here may be another clone's (ST-1): only an explicit reindex \
         prunes its vectors"
    );
    let flags: HashMap<String, bool> = store
        .index
        .list_for_filtering()
        .await
        .unwrap()
        .into_iter()
        .map(|e| (e.id, e.has_embedding))
        .collect();
    assert_eq!(flags.len(), 3, "every file was indexed");
    assert!(flags["mem-a"] && flags["mem-b"] && !flags["mem-c"]);
    store.reindex().await.unwrap();
    assert_eq!(vector_ids(&store).await, ["mem-a", "mem-b"], "pruned now");

    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let conv = LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .expect("the conversations came");
    let row = conv.fetch("sess-1").await.unwrap().unwrap();
    assert_eq!(row.summary.as_deref(), Some("a summary"));
    assert_eq!(row.digest_sha256, format!("{:064x}", 7));
    assert_eq!(
        conv.stored_model().await.unwrap().as_deref(),
        Some("model-x")
    );

    let (lance_rollup, lmdb_rollup) = rollups(&store_id, &db).await;
    assert_eq!(lance_rollup, lmdb_rollup, "the usage counts are the same");
    let tel = LmdbTelemetry::open_at(&db).await.unwrap();
    let lance_hooks = lance::telemetry::hook_events::load_groups(&store_id, None, 100)
        .await
        .unwrap();
    let lmdb_hooks = tel.load_hook_groups(None, 100).await.unwrap();
    assert_eq!(format!("{lance_hooks:?}"), format!("{lmdb_hooks:?}"));
    let lance_stats = lance::telemetry::stats_events::load_recent(&store_id, 100)
        .await
        .unwrap();
    let lmdb_stats = tel.load_recent_stats(100).await.unwrap();
    assert_eq!(format!("{lance_stats:?}"), format!("{lmdb_stats:?}"));
    let metrics = tel.load_latest_metrics().await.unwrap().unwrap();
    assert_eq!(metrics.snapshot.embed, 4);
    assert_eq!(metrics.uptime_secs, 600);

    let stamp: Stamp =
        serde_json::from_str(&store.index.lance_import_stamp().await.unwrap().unwrap()).unwrap();
    assert!(stamp.failed().is_empty(), "{stamp:?}");
    assert!(stamp.tables.contains_key("chunks"));
    // What `doctor` reports: every table copied once, nothing changed since.
    let first = migrated(&store).await;
    for table in ["chunks", "conversations", "memory_events", "hook_events"] {
        let t = &first[table];
        assert!(t.read_at.is_some() && !t.failed && !t.changed, "{t:?}");
        assert!(t.rows > 0 && t.again == 0, "{t:?}");
    }

    // A backup carries the stamp with the vectors, so a restored store does
    // not import its `lancedb/` copy as if it never had.
    let export = store.index.export_vectors().await.unwrap();
    let restored_dir = TempDir::new().unwrap();
    let restored = crate::backend::lmdb::memories::LmdbIndex::new(restored_dir.path(), dims)
        .await
        .unwrap();
    restored
        .import_prepared_vectors(
            crate::backend::lmdb::memories::LmdbIndex::prepare_vectors(export, dims).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        restored.lance_import_stamp().await.unwrap(),
        store.index.lance_import_stamp().await.unwrap()
    );
    drop(restored);

    // An open with nothing changed imports nothing, also when every version
    // folder has a new modification time (a restore copies every file
    // again): only a new version is a change.
    for table in ["chunks", "conversations", "memory_events", "hook_events"] {
        let versions = lance_dir.join(format!("{table}.lance")).join("_versions");
        let touch = versions.join("restored.tmp");
        std::fs::write(&touch, b"").unwrap();
        std::fs::remove_file(&touch).unwrap();
    }
    assert!(lance_import::due(&lance_dir, &store.index, false)
        .await
        .unwrap()
        .is_none());
    // After the upgrade: a session's row is deleted here, a memory is
    // written, and mem-b's vectors are cleared (a re-embed under way).
    assert!(conv.delete("sess-1").await.unwrap());
    store.create(&memory("mem-d")).await.unwrap();
    store
        .index
        .upsert_chunks_batch(&[("mem-b".into(), Vec::new(), None)])
        .await
        .unwrap();
    // A memory an older process creates: its file and its LanceDB row, and
    // no row here until the file is indexed.
    store.create(&memory("mem-e")).await.unwrap();
    let mem_e = store
        .index
        .snapshot_entries(&["mem-e".to_owned()])
        .await
        .unwrap();
    store.index.delete("mem-e").await.unwrap();
    // One it created that was deleted here: its vectors stay out.
    store.create(&memory("mem-f")).await.unwrap();
    let mem_f = store
        .index
        .snapshot_entries(&["mem-f".to_owned()])
        .await
        .unwrap();
    store.delete("mem-f").await.unwrap();
    drop((store, conv, tel));

    // An older process still running writes to LanceDB after the copy:
    // vectors, a new conversation, a summary, more events, a hook call.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_chunks_batch(&[
        // A memory created since the copy gets the vectors an older
        // process wrote for it.
        (
            "mem-d".into(),
            vec![vector(dims, 7)],
            Some("digest-d".into()),
        ),
        (
            "mem-e".into(),
            vec![vector(dims, 11)],
            Some("digest-e".into()),
        ),
        ("mem-f".into(), vec![vector(dims, 12)], None),
        // One that existed then does not (`reindex` embeds it).
        (
            "mem-c".into(),
            vec![vector(dims, 10)],
            Some("digest-c".into()),
        ),
        // A deleted memory's vectors are not brought back by a re-import.
        ("mem-gone".into(), vec![vector(dims, 8)], None),
        // A memory that has vectors keeps them.
        (
            "mem-a".into(),
            vec![vector(dims, 9)],
            Some("digest-a2".into()),
        ),
    ])
    .await
    .unwrap();
    old.upsert_batch(&mem_e).await.unwrap();
    old.upsert_batch(&mem_f).await.unwrap();
    let more: Vec<EventRow> = (12..15).map(|i| usage(i, &store_id, "mem-c")).collect();
    lance::telemetry::memory_events::ingest_rows(&store_id, &more, true)
        .await
        .unwrap();
    lance::telemetry::hook_events::append(&store_id, &[hook(20)], false)
        .await
        .unwrap();
    let conversations = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    let mut newer = conversation("sess-2", dims);
    newer.indexed_at = Utc::now();
    conversations.upsert(&newer).await.unwrap();
    // A summary the older process writes after the copy, for a session
    // indexed before it, and for the one deleted here.
    let mut summarized = conversation("sess-3", dims);
    summarized.summary = Some("written later".into());
    summarized.summary_updated_at = Some(Utc::now());
    conversations.upsert(&summarized).await.unwrap();
    let mut deleted = conversation("sess-1", dims);
    deleted.summary_updated_at = Some(Utc::now());
    conversations.upsert(&deleted).await.unwrap();
    drop((old, conversations));

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let digests = store.index.list_embed_digests().await.unwrap();
    assert_eq!(digests.get("mem-d"), Some(&Some("digest-d".to_owned())));
    assert_eq!(
        digests.get("mem-e"),
        Some(&Some("digest-e".to_owned())),
        "a memory an older process created comes with its vectors"
    );
    assert!(!digests.contains_key("mem-c"), "{digests:?}");
    assert!(
        !digests.contains_key("mem-f"),
        "a memory deleted here does not get its vectors back"
    );
    assert!(
        !digests.contains_key("mem-b"),
        "vectors cleared here on purpose do not come back"
    );
    assert_eq!(
        digests.get("mem-a"),
        Some(&Some("digest-a".to_owned())),
        "vectors this index holds are never replaced"
    );
    assert!(!digests.contains_key("mem-gone"));
    let flags: HashMap<String, bool> = store
        .index
        .list_for_filtering()
        .await
        .unwrap()
        .into_iter()
        .map(|e| (e.id, e.has_embedding))
        .collect();
    assert!(flags["mem-d"], "the row's flag follows its vectors");
    let conv = LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .unwrap();
    assert!(
        conv.fetch("sess-1").await.unwrap().is_none(),
        "a row deleted here does not come back"
    );
    assert!(conv.fetch("sess-2").await.unwrap().is_some());
    let sess3 = conv.fetch("sess-3").await.unwrap().unwrap();
    assert_eq!(
        sess3.summary.as_deref(),
        Some("written later"),
        "a summary written after the copy comes"
    );
    assert!(sess3.summary_vec.is_some());
    assert_eq!(sess3.first_prompt.as_deref(), Some("hello"));
    let (lance_rollup, lmdb_rollup) = rollups(&store_id, &db).await;
    assert_eq!(lance_rollup, lmdb_rollup, "new events counted once");
    let tel = LmdbTelemetry::open_at(&db).await.unwrap();
    let lmdb_hooks = tel.load_hook_groups(None, 100).await.unwrap();
    let calls: u64 = lmdb_hooks.values().map(|g| g.calls).sum();
    assert_eq!(calls, 10, "one new hook call, none twice");
    assert_eq!(tel.load_recent_stats(100).await.unwrap().len(), 5);
    // `doctor` counts what the second copy added apart from the first.
    let second = migrated(&store).await;
    for (table, again) in [("chunks", 2), ("conversations", 2), ("hook_events", 1)] {
        let t = &second[table];
        assert_eq!(t.rows, first[table].rows, "{t:?}");
        assert_eq!(t.again, again, "{t:?}");
        assert!(!t.changed, "{t:?}");
    }
}

/// `MemoryStore::storage_migration` by table name.
async fn migrated(store: &MemoryStore) -> HashMap<String, crate::index::MigratedTable> {
    store
        .storage_migration()
        .await
        .unwrap()
        .expect("a store with LanceDB tables reports them")
        .tables
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect()
}

/// A store with no `lancedb/` folder (a new one) is never due, and a
/// LanceDB folder with an unreadable table still opens: the table is
/// recorded as failed and not read again until it changes.
#[tokio::test]
async fn an_unreadable_table_does_not_stop_the_open() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    assert!(lance_import::due(&lance_dir, &store.index, false)
        .await
        .unwrap()
        .is_none());
    assert!(
        store.storage_migration().await.unwrap().is_none(),
        "a store with no LanceDB table has nothing to report"
    );
    drop(store);

    // A `chunks` table that is not a Lance table.
    async_fs::create_dir_all(lance_dir.join("chunks.lance/_versions"))
        .await
        .unwrap();
    async_fs::write(lance_dir.join("chunks.lance/_versions/1.manifest"), b"junk")
        .await
        .unwrap();
    forget_lmdb(&lance_dir).await;

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(
        store.index.list_ids().await.unwrap(),
        vec!["mem-a".to_owned()]
    );
    let stamp: Stamp =
        serde_json::from_str(&store.index.lance_import_stamp().await.unwrap().unwrap()).unwrap();
    assert_eq!(stamp.failed(), vec!["chunks".to_owned()]);
    assert!(
        lance_import::due(&lance_dir, &store.index, false)
            .await
            .unwrap()
            .is_none(),
        "a failed table is not read again until it changes"
    );
    let chunks = &migrated(&store).await["chunks"];
    assert!(chunks.failed && !chunks.changed && chunks.read_at.is_none());
}

/// A daemon of this build seeds its totals from an older binary's snapshot
/// while its own table is empty (the global store may not have been
/// imported yet).
#[tokio::test]
async fn the_daemon_totals_fall_back_to_the_lancedb_snapshot() {
    let tmp = TempDir::new().unwrap();
    let lance_dir = tmp.path().join("lancedb");
    let snap = MetricsSnapshot {
        embed: 9,
        classify: 0,
        rerank: 0,
        meta: 0,
        status: 0,
        title: 0,
    };
    lance::telemetry::daemon_metrics::persist_at(&lance_dir, 1, 60, snap)
        .await
        .unwrap();
    let got = crate::backend::lmdb::telemetry_api::daemon_metrics::load_latest_at(&lance_dir)
        .await
        .unwrap()
        .expect("the LanceDB snapshot");
    assert_eq!(got.snapshot.embed, 9);
    assert!(
        !crate::backend::lmdb::db_dir_beside(&lance_dir).exists(),
        "a read creates nothing"
    );
}

/// A read that fails between two good ones does not turn the next good one
/// into a first import: a conversation deleted here stays deleted, and the
/// first copy's count is kept.
#[tokio::test]
async fn a_failed_read_keeps_the_last_good_read() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    let store_id = store.project_id.clone();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    drop(store);
    let table = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    table.upsert(&conversation("sess-a", dims)).await.unwrap();
    table.upsert(&conversation("sess-b", dims)).await.unwrap();
    drop(table);
    forget_lmdb(&lance_dir).await;

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let conv = LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .unwrap();
    assert!(conv.delete("sess-a").await.unwrap());
    let first = migrated(&store).await["conversations"].clone();
    assert_eq!(first.rows, 2);
    drop((store, conv));

    // The table cannot be read for one open, then can again (it moved).
    let real = lance_dir.join("conversations.lance");
    let aside = lance_dir.join("conversations.aside");
    std::fs::rename(&real, &aside).unwrap();
    std::fs::create_dir_all(real.join("_versions")).unwrap();
    std::fs::write(real.join("_versions/1.manifest"), b"junk").unwrap();
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let failed = migrated(&store).await["conversations"].clone();
    assert!(failed.failed, "{failed:?}");
    assert_eq!(
        failed.read_at, first.read_at,
        "the good read's time is kept"
    );
    drop(store);
    std::fs::remove_dir_all(&real).unwrap();
    std::fs::rename(&aside, &real).unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let conv = LmdbConversationIndex::open_existing_at(&db)
        .await
        .unwrap()
        .unwrap();
    assert!(
        conv.fetch("sess-a").await.unwrap().is_none(),
        "a row deleted here does not come back after a failed read"
    );
    let after = &migrated(&store).await["conversations"];
    assert!(!after.failed && !after.changed, "{after:?}");
    assert_eq!((after.rows, after.again), (2, 0), "{after:?}");
}

/// Vectors of another width are not imported, and the table is recorded as
/// not read (not as copied): once the configured width matches, its next
/// read is a first one, for every memory.
#[tokio::test]
async fn vectors_of_another_width_are_recorded_as_not_read() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let store_id = store.project_id.clone();
    let dims = store.index.dimensions() + 8;
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    drop(store);
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_chunks_batch(&[("mem-a".into(), vec![vector(dims, 1)], None)])
        .await
        .unwrap();
    drop(old);
    forget_lmdb(&lance_dir).await;

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert!(store.index.list_embed_digests().await.unwrap().is_empty());
    let chunks = &migrated(&store).await["chunks"];
    assert!(
        chunks.read_at.is_none() && !chunks.failed && !chunks.changed,
        "{chunks:?}"
    );
    let stamp: Stamp =
        serde_json::from_str(&store.index.lance_import_stamp().await.unwrap().unwrap()).unwrap();
    assert_eq!(stamp.tables["chunks"].at, "");
}

/// A shared store's usage log drained into LMDB before the store's first
/// import (another project's maintenance drains it without opening it) does
/// not cost the counts an older binary's prune folded into its rollup.
#[tokio::test]
async fn a_drain_before_the_import_keeps_the_folded_usage_counts() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let store_id = store.project_id.clone();
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    drop(store);
    // Events of an older binary, the oldest folded into its rollup.
    let mut events: Vec<EventRow> = (0..6).map(|i| usage(i, &store_id, "mem-a")).collect();
    for (n, e) in events.iter_mut().enumerate() {
        e.ts = Utc::now() - chrono::Duration::days(10 - n as i64);
    }
    lance::telemetry::memory_events::ingest_rows(&store_id, &events, true)
        .await
        .unwrap();
    lance::telemetry::memory_events::prune_at(&store_id, Utc::now() - chrono::Duration::days(7))
        .await
        .unwrap();
    let before = lance::telemetry::memory_events::load_rollup_entries(&store_id)
        .await
        .unwrap()["mem-a"]
        .clone();
    assert!(before.watermark.is_some(), "the older binary folded events");
    forget_lmdb(&lance_dir).await;

    // A drain into LMDB, before any writable open of the store.
    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let mut late = usage(40, &store_id, "mem-a");
    late.kind = "fetched".into();
    LmdbTelemetry::open_at(&db)
        .await
        .unwrap()
        .ingest_rows(&store_id, &[late], true)
        .await
        .unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let after = LmdbTelemetry::open_at(&db)
        .await
        .unwrap()
        .load_rollup_entries()
        .await
        .unwrap()["mem-a"]
        .clone();
    assert_eq!(after.watermark, before.watermark);
    assert_eq!(after.usage.counts.returned, before.usage.counts.returned);
    assert_eq!(
        after.usage.counts.fetched,
        before.usage.counts.fetched + 1,
        "the folded counts and the drained event both count"
    );
    drop(store);
}

/// A conversation index here of another width than the LanceDB table is
/// recorded as not read, with the reason, and not tried again by every open.
#[tokio::test]
async fn conversations_of_another_width_are_recorded_as_not_read() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    let store_id = store.project_id.clone();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    drop(store);
    let table = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    table.upsert(&conversation("sess-a", dims)).await.unwrap();
    drop(table);
    forget_lmdb(&lance_dir).await;
    // An index here set up at another width (a `reindex --archive-only`
    // after a change of `[embeddings]`).
    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let here = LmdbConversationIndex::open_at(&db, dims + 8).await.unwrap();
    drop(here);

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let conv = &migrated(&store).await["conversations"];
    assert!(!conv.failed && conv.read_at.is_none(), "{conv:?}");
    assert!(
        conv.skipped
            .as_deref()
            .is_some_and(|why| why.contains("dimensional")),
        "{conv:?}"
    );
    assert!(
        lance_import::due(&lance_dir, &store.index, false)
            .await
            .unwrap()
            .is_none(),
        "not tried again until the table moves"
    );
}

/// A table's fingerprint moves with every commit, whatever Lance's
/// manifest naming, also when a cleanup removes as many old versions as the
/// commit adds; it does not move with the folder's modification time.
#[test]
fn the_fingerprint_follows_the_newest_version() {
    let tmp = TempDir::new().unwrap();
    let fp = |dir: &Path| lance_import::fingerprints(dir, 384).unwrap()["t"].clone();
    // Lance's first naming: `<version>.manifest`, where "9" sorts after "12".
    let v1 = tmp.path().join("v1");
    let versions = v1.join("t.lance/_versions");
    std::fs::create_dir_all(&versions).unwrap();
    for v in 5..=12 {
        std::fs::write(versions.join(format!("{v}.manifest")), b"").unwrap();
    }
    let before = fp(&v1);
    std::fs::write(versions.join("13.manifest"), b"").unwrap();
    std::fs::remove_file(versions.join("5.manifest")).unwrap();
    assert_ne!(fp(&v1), before, "a commit and a cleanup of one version");
    // Its second: `u64::MAX - version` in 20 digits.
    let v2 = tmp.path().join("v2");
    let versions = v2.join("t.lance/_versions");
    std::fs::create_dir_all(&versions).unwrap();
    let name = |v: u64| format!("{:020}.manifest", u64::MAX - v);
    for v in 1..=3 {
        std::fs::write(versions.join(name(v)), b"").unwrap();
    }
    let before = fp(&v2);
    std::fs::write(versions.join(name(4)), b"").unwrap();
    std::fs::remove_file(versions.join(name(1))).unwrap();
    assert_ne!(fp(&v2), before);
    // A file that is no manifest, and a new folder time, change nothing.
    let after = fp(&v2);
    std::fs::write(versions.join("restored.tmp"), b"").unwrap();
    std::fs::remove_file(versions.join("restored.tmp")).unwrap();
    assert_eq!(fp(&v2), after);
}

/// LI-1: a store last opened by 0.9 (the fingerprint and the stamps in the
/// committed manifest, no `index_state.toml`, no `db/`) keeps the record of
/// the model that made its vectors, whatever that model is.
#[tokio::test]
async fn a_store_from_0_9_keeps_its_embedding_fingerprint() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let store_id = store.project_id.clone();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store_id).unwrap();
    let rows = store
        .index
        .snapshot_entries(&["mem-a".to_owned()])
        .await
        .unwrap();
    drop(store);
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_batch(&rows).await.unwrap();
    old.upsert_chunks_batch(&[("mem-a".into(), vec![vector(dims, 3)], None)])
        .await
        .unwrap();
    drop(old);
    forget_lmdb(&lance_dir).await;
    let state_path = paths::index_state_path(&store_id).unwrap();
    std::fs::remove_file(&state_path).unwrap();
    let manifest_path = paths::project_dir(tmp.path()).join("manifest.toml");
    std::fs::write(
        &manifest_path,
        format!(
            "schema_version = \"{}\"\nnormalizer = \"{}\"\nproject = \"p\"\n\
             created_at = \"2020-01-01T00:00:00Z\"\ndescription = \"d\"\n\n\
             [stats]\nmemory_count = 1\nlogical_scopes = []\n\n\
             [embedding]\nmodel = \"onnx/all-minilm-l12-int8\"\ndimensions = {dims}\n",
            manifest::CURRENT_SCHEMA_VERSION,
            engram_types::NORMALIZER_STAMP
        ),
    )
    .unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(
        store.index.chunks_for_memory("mem-a").await.unwrap().len(),
        1,
        "the vectors came"
    );
    assert_eq!(
        store.index.list_ids().await.unwrap(),
        vec!["mem-a".to_owned()],
        "the rows are rebuilt although the manifest's stamps are current"
    );
    let fp = store
        .embedding_fingerprint()
        .await
        .unwrap()
        .expect("the model that made the vectors is still on record");
    assert_eq!(fp.model, "onnx/all-minilm-l12-int8");
    assert_eq!(fp.dimensions, dims);
    let state = crate::index_state::load(&state_path)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(state.schema_version, manifest::CURRENT_SCHEMA_VERSION);
    let committed = manifest::load_manifest(&manifest_path).await.unwrap();
    assert!(!committed.has_legacy_index_fields());
}

/// Rewrites the recorded import stamp as JSON.
async fn edit_stamp(
    store: &MemoryStore,
    edit: impl Fn(&mut serde_json::Value) + Send + Sync + 'static,
) {
    store
        .index
        .update_lance_import_stamp(move |s| {
            let mut v: serde_json::Value = serde_json::from_str(s?).ok()?;
            edit(&mut v);
            Some(v.to_string())
        })
        .await
        .unwrap();
}

/// LI-2: a read error that passes (too many open files, an I/O error, a
/// permission) does not cost the table for good, although nothing writes
/// `lancedb/` any more: an open an hour after the failed read tries again,
/// one before that does not, and an explicit `reindex` tries at once.
#[tokio::test]
async fn a_failed_table_is_read_again_an_hour_later() {
    a_failed_table_is_read_again(false).await;
}

#[tokio::test]
async fn a_failed_table_is_read_again_by_reindex() {
    a_failed_table_is_read_again(true).await;
}

async fn a_failed_table_is_read_again(explicit: bool) {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    drop(store);
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_chunks_batch(&[("mem-a".into(), vec![vector(dims, 3)], None)])
        .await
        .unwrap();
    drop(old);
    forget_lmdb(&lance_dir).await;
    // The table's data cannot be read for a while; its versions can.
    let data = lance_dir.join("chunks.lance/data");
    let aside = lance_dir.join("chunks.lance/data.aside");
    std::fs::rename(&data, &aside).unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let failed = migrated(&store).await["chunks"].clone();
    assert!(failed.failed && !failed.changed, "{failed:?}");
    drop(store);
    std::fs::rename(&aside, &data).unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert!(
        migrated(&store).await["chunks"].failed,
        "not tried again at once: a damaged table must not cost every open a read"
    );
    let store = if explicit {
        // What `engramdb reindex` runs first.
        store.retry_lance_import().await;
        store
    } else {
        edit_stamp(&store, |v| {
            v["tables"]["chunks"]["tried"] = (Utc::now() - chrono::Duration::minutes(61))
                .to_rfc3339()
                .into();
        })
        .await;
        drop(store);
        MemoryStore::open(tmp.path()).await.unwrap()
    };
    let chunks = migrated(&store).await["chunks"].clone();
    assert!(!chunks.failed && chunks.read_at.is_some(), "{chunks:?}");
    assert_eq!(
        store.index.chunks_for_memory("mem-a").await.unwrap().len(),
        1
    );
    assert!(
        store
            .index
            .list_for_filtering()
            .await
            .unwrap()
            .iter()
            .all(|e| e.has_embedding),
        "the row's flag follows its vectors"
    );
}

/// LI-3: conversations another model embedded are not taken as rows, and
/// the table is recorded as not copied (0.12 offers to delete a folder whose
/// tables were all copied); a curated summary still reaches the session's
/// row here, as text.
#[tokio::test]
async fn conversations_of_another_model_are_recorded_as_not_read() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    drop(store);
    let table = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    let mut summarized = conversation("sess-a", dims);
    summarized.summary_updated_at = Some(Utc::now());
    table.upsert(&summarized).await.unwrap();
    table.upsert(&conversation("sess-b", dims)).await.unwrap();
    table.record_model("model-old").await.unwrap();
    drop(table);
    forget_lmdb(&lance_dir).await;
    // This index was set up by another model before the import.
    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let here = LmdbConversationIndex::open_at(&db, dims).await.unwrap();
    let mut plain = conversation("sess-a", dims);
    plain.summary = None;
    plain.summary_vec = None;
    here.upsert(&plain).await.unwrap();
    here.record_model("model-new").await.unwrap();

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let conv = migrated(&store).await["conversations"].clone();
    assert!(
        !conv.failed && !conv.changed && conv.read_at.is_none(),
        "{conv:?}"
    );
    let why = conv.skipped.expect("the reason is recorded");
    assert!(
        why.contains("model-old") && why.contains("model-new"),
        "{why}"
    );
    assert!(here.fetch("sess-b").await.unwrap().is_none());
    let a = here.fetch("sess-a").await.unwrap().unwrap();
    assert_eq!(a.summary.as_deref(), Some("a summary"));
    assert!(
        a.summary_vec.is_none(),
        "the other model's vector does not come with it"
    );
    assert_eq!(
        here.stored_model().await.unwrap().as_deref(),
        Some("model-new")
    );
}

/// A conversation removed here after the upgrade does not come back from
/// `lancedb/`: not when the table that failed is read later (LI-2), not
/// after a read left out for another model (LI-3), and not within the
/// re-import's look back. One an older binary reset still comes, as does one
/// indexed again since the removal.
#[tokio::test]
async fn a_conversation_removed_here_does_not_come_back() {
    use crate::harvest_state::HarvestDecision;
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    drop(store);
    let table = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    let just_now = |id: &str| {
        let mut c = conversation(id, dims);
        c.indexed_at = Utc::now();
        c
    };
    for id in ["sess-failed", "sess-slack", "sess-reset"] {
        table.upsert(&just_now(id)).await.unwrap();
    }
    table.record_model("model-x").await.unwrap();
    let remove = |id: &str| {
        crate::harvest_state::mark_harvested(tmp.path(), id, &[], HarvestDecision::Skipped, None)
            .unwrap();
        crate::harvest_state::clear_harvested(tmp.path(), id).unwrap();
    };
    // `harvest reset` by the older binary: the row was kept.
    remove("sess-reset");
    forget_lmdb(&lance_dir).await;
    let db = crate::backend::lmdb::db_dir_beside(&lance_dir);
    let here = || async {
        let conv = LmdbConversationIndex::open_at(&db, dims).await.unwrap();
        let mut ids = Vec::new();
        for id in ["sess-failed", "sess-slack", "sess-reset", "sess-again"] {
            if conv.fetch(id).await.unwrap().is_some() {
                ids.push(id);
            }
        }
        ids
    };

    // The first read fails; the user removes a conversation meanwhile.
    let data = lance_dir.join("conversations.lance/data");
    let aside = lance_dir.join("conversations.lance/data.aside");
    // Windows renames no folder with an open file in it.
    drop(table);
    std::fs::rename(&data, &aside).unwrap();
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert!(migrated(&store).await["conversations"].failed);
    remove("sess-failed");
    std::fs::rename(&aside, &data).unwrap();
    store.retry_lance_import().await;
    assert_eq!(here().await, ["sess-slack", "sess-reset"]);

    // Removed, then an older process adds one within the look back.
    let table = lance::conversations::ConversationIndex::open_at(&lance_dir, dims)
        .await
        .unwrap();
    let conv = LmdbConversationIndex::open_at(&db, dims).await.unwrap();
    conv.delete("sess-slack").await.unwrap();
    remove("sess-slack");
    remove("sess-again");
    table.upsert(&just_now("sess-again")).await.unwrap();
    drop(store);
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(here().await, ["sess-reset", "sess-again"]);

    // A read left out for another model keeps the time of the last good one.
    let read_at = migrated(&store).await["conversations"].read_at;
    assert!(read_at.is_some());
    conv.record_model("model-new").await.unwrap();
    table.upsert(&just_now("sess-other")).await.unwrap();
    drop(store);
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    let skipped = migrated(&store).await["conversations"].clone();
    assert!(skipped.skipped.is_some(), "{skipped:?}");
    assert_eq!(skipped.read_at, read_at);
}

/// The file of memory `id` in the store's shared directory.
fn file_of(dir: &Path, id: &str) -> PathBuf {
    std::fs::read_dir(paths::memories_dir(dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains(id))
        .unwrap()
}

/// The rows of `store`, their vectors and one more `memories` commit by an
/// older process, in `lancedb/`.
async fn older_process_writes(store: &MemoryStore, dims: usize) {
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    let ids = store.index.list_ids().await.unwrap();
    let rows = store.index.snapshot_entries(&ids).await.unwrap();
    let old = lance::memories::LanceIndex::new(&lance_dir, dims)
        .await
        .unwrap();
    old.upsert_batch(&rows).await.unwrap();
    let chunks: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), vec![vector(dims, i)], None))
        .collect();
    old.upsert_chunks_batch(&chunks).await.unwrap();
}

async fn sorted_ids(store: &MemoryStore) -> Vec<String> {
    let mut ids = store.index.list_ids().await.unwrap();
    ids.sort();
    ids
}

async fn vector_ids(store: &MemoryStore) -> Vec<String> {
    let mut ids = store.index.list_chunk_memory_ids().await.unwrap();
    ids.sort();
    ids
}

async fn rows_due(store: &MemoryStore) -> bool {
    lance_import::rows_due(
        &paths::lancedb_dir(&store.project_id).unwrap(),
        &store.index,
        &lance_import::checkout_key(&store.project_dir),
    )
    .await
    .unwrap()
    .is_some()
}

/// LI-4: what an older process creates and edits after the upgrade (its file
/// and its LanceDB row) reaches the rows here on the next open, which takes
/// nothing away: not the row or vectors of a memory whose file is gone (a
/// branch was switched) or cannot be read, and no file.
#[tokio::test]
async fn an_older_process_s_memories_are_added_by_the_next_open() {
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    for id in ["mem-a", "mem-b", "mem-c"] {
        store.create(&memory(id)).await.unwrap();
    }
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    older_process_writes(&store, dims).await;
    drop(store);
    forget_lmdb(&lance_dir).await;
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(sorted_ids(&store).await, ["mem-a", "mem-b", "mem-c"]);
    assert_eq!(vector_ids(&store).await, ["mem-a", "mem-b", "mem-c"]);

    // The older process creates mem-d and edits mem-a. mem-b's file is not on
    // this branch, mem-c's has a byte that is not UTF-8, and mem-a has a
    // stale duplicate.
    store.create(&memory("mem-d")).await.unwrap();
    store.index.delete("mem-d").await.unwrap();
    let a = file_of(tmp.path(), "mem-a");
    let text = std::fs::read_to_string(&a).unwrap();
    let duplicate = a.with_file_name("copy_mem-a.md");
    std::fs::write(&duplicate, &text).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(&a, text.replace("summary mem-a", "edited mem-a")).unwrap();
    std::fs::remove_file(file_of(tmp.path(), "mem-b")).unwrap();
    let c = file_of(tmp.path(), "mem-c");
    std::fs::write(&c, b"caf\xe9").unwrap();
    older_process_writes(&store, dims).await;
    drop(store);

    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(
        sorted_ids(&store).await,
        ["mem-a", "mem-b", "mem-c", "mem-d"]
    );
    assert!(vector_ids(&store).await.starts_with(&[
        "mem-a".into(),
        "mem-b".into(),
        "mem-c".into()
    ]));
    let a = store
        .index
        .snapshot_entries(&["mem-a".to_owned()])
        .await
        .unwrap();
    assert_eq!(a[0].summary, "edited mem-a");
    assert!(duplicate.exists(), "no file is deleted by an open");
    assert!(!rows_due(&store).await, "the next open does no work");

    // The explicit reindex is what removes a memory with no file.
    store.reindex().await.unwrap();
    assert_eq!(sorted_ids(&store).await, ["mem-a", "mem-c", "mem-d"]);
    assert_eq!(vector_ids(&store).await, ["mem-a", "mem-c"]);
}

/// The same with sync on: the pass sends nothing, and an edit it does not
/// know from the op log is left to the scan, which finds it by its old row.
#[tokio::test]
async fn adding_new_files_writes_no_op_and_hides_no_edit() {
    use crate::oplog::{OpLog, OplogOptions};
    use engram_types::sync::{DeviceId, Family, StoreKey};
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("project");
    std::fs::create_dir_all(&dir).unwrap();
    let mut store = MemoryStore::init(&dir, &InMemoryRegistry::new())
        .await
        .unwrap();
    let log = OpLog::open(
        &tmp.path().join("oplog"),
        "p:shared".parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap();
    let sync = crate::store::sync::StoreSync::unshared(log);
    store.attach_sync(sync.clone());
    for id in ["mem-a", "mem-b", "mem-c"] {
        store.create(&memory(id)).await.unwrap();
    }
    store.scan_external().await.unwrap();
    let ops = || sync.log().read_family(Family::Memory).unwrap().ops.len();
    let before = ops();
    std::fs::remove_file(file_of(&dir, "mem-b")).unwrap();
    store.index.delete("mem-c").await.unwrap();
    let a = file_of(&dir, "mem-a");
    let text = std::fs::read_to_string(&a).unwrap();
    std::fs::write(&a, text.replace("summary mem-a", "edited mem-a")).unwrap();

    assert_eq!(store.index_new_files().await.unwrap(), 1, "mem-c only");
    assert_eq!(ops(), before);
    assert_eq!(sorted_ids(&store).await, ["mem-a", "mem-b", "mem-c"]);
    let report = store.scan_external().await.unwrap();
    assert_eq!(report.replicated, ["mem-a"], "{report:?}");
}

/// A pass over the files that fails is not paid for by every open.
#[tokio::test]
async fn a_failing_pass_over_the_files_waits_an_hour() {
    use std::sync::atomic::Ordering::SeqCst;
    let tmp = TempDir::new().unwrap();
    let reg = InMemoryRegistry::new();
    let store = MemoryStore::init(tmp.path(), &reg).await.unwrap();
    store.create(&memory("mem-a")).await.unwrap();
    let dims = store.index.dimensions();
    let lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
    older_process_writes(&store, dims).await;
    drop(store);
    forget_lmdb(&lance_dir).await;
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    older_process_writes(&store, dims).await;
    drop(store);

    // The memories directory cannot be listed: a file is in its place.
    let memories = paths::memories_dir(tmp.path());
    let away = tmp.path().join("away");
    std::fs::rename(&memories, &away).unwrap();
    std::fs::write(&memories, "").unwrap();
    ADDITIVE_PASSES.store(0, SeqCst);
    for _ in 0..3 {
        drop(MemoryStore::open(tmp.path()).await.unwrap());
    }
    assert_eq!(ADDITIVE_PASSES.load(SeqCst), 1);

    std::fs::remove_file(&memories).unwrap();
    std::fs::rename(&away, &memories).unwrap();
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(ADDITIVE_PASSES.load(SeqCst), 1, "not within the hour");
    edit_stamp(&store, |v| {
        for (_, at) in v["tables"]["memories"]["trying"]
            .as_object_mut()
            .unwrap()
            .iter_mut()
        {
            *at = (Utc::now() - chrono::Duration::minutes(61))
                .to_rfc3339()
                .into();
        }
    })
    .await;
    drop(store);
    let store = MemoryStore::open(tmp.path()).await.unwrap();
    assert_eq!(ADDITIVE_PASSES.load(SeqCst), 2);
    assert!(!rows_due(&store).await);
}

/// ST-1: two clones of one remote share the index. The upgrade in one keeps
/// the vectors and the transcript pins of the other, whose rows follow at its
/// own first open, and an older process's memory in either is indexed by the
/// next open there, whichever clone opens first.
#[tokio::test]
async fn an_upgrade_keeps_the_memories_of_both_clones() {
    let tmp = TempDir::new().unwrap();
    let registry = registry::FileRegistry::global().unwrap();
    let clone = |name: &str| {
        let dir = tmp.path().join(name);
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::write(
            dir.join(".git/config"),
            "[remote \"origin\"]\n\turl = https://github.com/example/lance-clones.git\n",
        )
        .unwrap();
        dir
    };
    let (a, b) = (clone("a"), clone("b"));
    let mut dims = 0;
    let mut lance_dir = PathBuf::new();
    for (dir, id) in [(&a, "mem-a"), (&b, "mem-b")] {
        let store = MemoryStore::init(dir, &registry).await.unwrap();
        let mut m = memory(id);
        m.source_sessions = vec![format!("sess-{id}")];
        store.create(&m).await.unwrap();
        dims = store.index.dimensions();
        lance_dir = paths::lancedb_dir(&store.project_id).unwrap();
        if id == "mem-b" {
            older_process_writes(&store, dims).await;
        }
    }
    let both = ["mem-a", "mem-b"];
    for order in [[&a, &b], [&b, &a]] {
        forget_lmdb(&lance_dir).await;
        let first = MemoryStore::open(order[0]).await.unwrap();
        assert_eq!(vector_ids(&first).await, both, "{order:?}");
        let mut cited: Vec<String> = first
            .list_source_session_links()
            .await
            .unwrap()
            .into_iter()
            .map(|l| l.memory_id)
            .collect();
        cited.sort();
        assert_eq!(cited, both, "{order:?}");
        drop(first);
        let second = MemoryStore::open(order[1]).await.unwrap();
        assert_eq!(sorted_ids(&second).await, both, "{order:?}");
        assert!(second
            .index
            .list_for_filtering()
            .await
            .unwrap()
            .iter()
            .all(|row| row.has_embedding));
        drop(second);
    }

    // An older process in A creates a memory; B opens first, then A.
    let store = MemoryStore::open(&a).await.unwrap();
    let mut new = memory("mem-new");
    new.created_at = Utc::now();
    store.create(&new).await.unwrap();
    older_process_writes(&store, dims).await;
    store.index.delete("mem-new").await.unwrap();
    drop(store);
    let store = MemoryStore::open(&b).await.unwrap();
    assert_eq!(sorted_ids(&store).await, both, "B sees no file of it");
    assert_eq!(vector_ids(&store).await, ["mem-a", "mem-b", "mem-new"]);
    drop(store);
    let store = MemoryStore::open(&a).await.unwrap();
    assert_eq!(sorted_ids(&store).await, ["mem-a", "mem-b", "mem-new"]);
    drop(store);
    assert!(!rows_due(&MemoryStore::open(&b).await.unwrap()).await);
}
