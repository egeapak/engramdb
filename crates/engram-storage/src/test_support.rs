//! Test-only support utilities shared across the crate.
//!
//! # Why this exists
//!
//! Tests live in a single process (`cargo test` default harness) and share a
//! single `ENGRAMDB_DATA_DIR` (set in `src/lib.rs::test_isolation`). The
//! global memory store therefore resolves to one on-disk location for every
//! test in the process. When multiple tests call `MemoryStore::init_global`
//! (or any MCP entrypoint that routes to `project: "global"`), they race on:
//!
//! - directory creation (mostly benign),
//! - LanceDB table creation (`create_empty_table` fails if a concurrent task
//!   already created it), and
//! - data mutations (one test's writes leak into another's reads).
//!
//! Under `cargo nextest` each test is its own process so this isn't observed;
//! under `cargo test` it surfaces as flaky "Failed to create LanceDB memories
//! table" errors and cross-test state bleed.
//!
//! # Fix
//!
//! A process-global async mutex serializes every test that touches the global
//! store. On acquisition we also wipe the global data layout so each test
//! starts from a clean slate, matching nextest semantics.
//!
//! The lock is exposed via [`acquire_global_test_lock`]; tests that only need
//! the guard can call it directly, while `setup_global`-style helpers bundle
//! the guard into a handle so callers don't have to thread it through their
//! return tuples.
//!
//! Compiled for this crate's own tests (`#[cfg(test)]`) and, for downstream
//! crates that need the same global-store serialization in *their* tests, when
//! the `test-support` feature is enabled.

use std::sync::{Arc, LazyLock};
use tokio::sync::{Mutex, OwnedMutexGuard};

/// Async mutex shared across every test in the process. Held for the
/// duration of each global-store test.
static GLOBAL_TEST_LOCK: LazyLock<Arc<Mutex<()>>> = LazyLock::new(|| Arc::new(Mutex::new(())));

/// RAII guard returned by [`acquire_global_test_lock`].
///
/// Dropping it releases the lock and allows the next queued test to proceed.
pub struct GlobalTestLock {
    _inner: OwnedMutexGuard<()>,
}

/// Acquire the global-test mutex and wipe the on-disk global store so the
/// caller starts from a clean slate.
///
/// The returned guard must be kept alive for the entire test body; dropping
/// it releases the lock.
///
/// Only `<ENGRAMDB_DATA_DIR>/global/` is wiped. Per-project data under
/// `<ENGRAMDB_DATA_DIR>/projects/<id>/` is left alone because each
/// project-scoped test has a unique project id (derived from its own
/// tempdir path) and may be running concurrently — wiping the shared
/// `projects/` tree would nuke their LanceDB tables mid-flight.
pub async fn acquire_global_test_lock() -> GlobalTestLock {
    let guard = Arc::clone(&GLOBAL_TEST_LOCK).lock_owned().await;

    if let Ok(global) = crate::paths::global_store_dir() {
        let _ = tokio::fs::remove_dir_all(&global).await;
    }

    GlobalTestLock { _inner: guard }
}

/// Strip every row's content digest, reproducing a store whose index predates
/// schema 0.8.0.
///
/// Test-only, and deliberately here rather than as a `MemoryStore` method:
/// production has no reason to un-record a digest, and widening the store's API
/// to construct a test fixture would put a footgun in the real surface. It
/// rewrites each row through the normal upsert path, so the result is a genuine
/// row with null digest columns, not a mocked one.
pub async fn clear_content_digests(store: &crate::MemoryStore) -> crate::Result<()> {
    for id in store.list_ids().await? {
        let Ok(memory) = store.get(&id).await else {
            continue;
        };
        let mut entry = crate::index::IndexEntry::without_digest(&memory);
        entry.has_embedding = store.has_chunks_for(&id).await?;
        store.upsert_index_entry_for_test(&entry).await?;
    }
    Ok(())
}

/// Rewrite a store's `memories` table with `drop_cols` removed from the
/// Arrow schema, and stamp the manifest at `version`.
///
/// Shared with downstream crates (the dashboard reads such a store) through
/// the `test-support` feature.
///
/// The other migration tests downgrade only the index state stamp, which
/// exercises the backfill but never the case that actually breaks: a table
/// whose Arrow schema is genuinely missing the new column. This builds that
/// table by reading the current one, dropping the fields and their arrays,
/// and recreating the table from the reduced batches — so the fixture is the
/// previous version's on-disk shape rather than a stand-in for it, and it
/// stays honest if a later version adds another column.
pub async fn downgrade_dropping(dir: &std::path::Path, drop_cols: &[&str], version: &str) {
    let project_id = crate::project_id::compute_project_id(dir);
    let lance_path = crate::paths::lancedb_dir(&project_id).unwrap();
    let state_path = crate::paths::index_state_path(&project_id).unwrap();
    downgrade_dropping_at(&lance_path, &state_path, drop_cols, version).await
}

/// [`downgrade_dropping`] for a store whose index is not keyed by a project
/// directory (the global store, a group store): the `lancedb/` directory and
/// the index state file are named directly.
pub async fn downgrade_dropping_at(
    lance_path: &std::path::Path,
    state_path: &std::path::Path,
    drop_cols: &[&str],
    version: &str,
) {
    // LMDB has no columns to drop: an index of an older layout is cleared at
    // open and owes a rebuild. The fixture is that state: the rebuild owed,
    // and the index state stamped at `version`.
    #[cfg(feature = "store-lmdb")]
    {
        let _ = drop_cols;
        let db = crate::backend::lmdb::db_dir_beside(lance_path);
        crate::backend::lmdb::memories::mark_rebuild_pending_for_test(&db);
        let mut m = crate::index_state::load(state_path).await.unwrap().unwrap();
        m.schema_version = version.to_string();
        m.normalizer = Some(engram_types::NORMALIZER_STAMP.to_string());
        crate::index_state::save(state_path, &m).await.unwrap();
    }
    #[cfg(not(feature = "store-lmdb"))]
    downgrade_lance(lance_path, state_path, drop_cols, version).await
}

#[cfg(not(feature = "store-lmdb"))]
async fn downgrade_lance(
    lance_path: &std::path::Path,
    state_path: &std::path::Path,
    drop_cols: &[&str],
    version: &str,
) {
    use arrow_array::RecordBatchIterator;
    use futures_util::stream::StreamExt;
    use lancedb::query::ExecutableQuery;
    use std::sync::Arc;

    let conn = lancedb::connect(lance_path.to_str().unwrap())
        .execute()
        .await
        .unwrap();
    let table = conn.open_table("memories").execute().await.unwrap();

    let mut stream = table.query().execute().await.unwrap();
    let mut reduced = Vec::new();
    let mut reduced_schema = None;
    while let Some(batch) = stream.next().await {
        let batch = batch.unwrap();
        let schema = batch.schema();
        let keep: Vec<usize> = (0..schema.fields().len())
            .filter(|i| !drop_cols.contains(&schema.field(*i).name().as_str()))
            .collect();
        assert_eq!(
            keep.len() + drop_cols.len(),
            schema.fields().len(),
            "fixture must actually remove every named column"
        );
        let fields: Vec<_> = keep.iter().map(|i| schema.field(*i).clone()).collect();
        let new_schema = Arc::new(arrow_schema::Schema::new(fields));
        let columns: Vec<_> = keep.iter().map(|i| batch.column(*i).clone()).collect();
        reduced.push(arrow_array::RecordBatch::try_new(new_schema.clone(), columns).unwrap());
        reduced_schema = Some(new_schema);
    }
    let schema = reduced_schema.expect("fixture needs at least one memory");

    conn.drop_table("memories", &[]).await.unwrap();
    let batches: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(
        RecordBatchIterator::new(reduced.into_iter().map(Ok), schema),
    );
    conn.create_table("memories", batches)
        .execute()
        .await
        .unwrap();

    let mut m = crate::index_state::load(state_path).await.unwrap().unwrap();
    m.schema_version = version.to_string();
    // Only the schema axis may trigger: leaving the normalizer stale would
    // migrate for the wrong reason and the test would pass with the version
    // gate broken.
    m.normalizer = Some(engram_types::NORMALIZER_STAMP.to_string());
    crate::index_state::save(state_path, &m).await.unwrap();
}

/// Delete the `edges` rows the given memories declare, leaving their files
/// alone: what a failed edge write leaves behind. Project stores only.
pub async fn delete_edge_rows_owned_by(store: &crate::MemoryStore, owners: &[String]) {
    store
        .index_for_test()
        .edges_delete_owned(owners)
        .await
        .unwrap();
}

/// Drop a project store's `edges` table (on LMDB, empty its edge
/// databases: the environment's tables always exist).
pub async fn drop_edges_table(store: &crate::MemoryStore) {
    #[cfg(not(feature = "store-lmdb"))]
    {
        let lance = crate::paths::lancedb_dir(&store.project_id).unwrap();
        let conn = lancedb::connect(lance.to_str().unwrap())
            .execute()
            .await
            .unwrap();
        conn.drop_table(crate::backend::lance::edges::EDGES_TABLE, &[])
            .await
            .unwrap();
    }
    #[cfg(feature = "store-lmdb")]
    store.index_for_test().edges_rebuild(&[]).await.unwrap();
}

/// Whether a project store's `edges` table exists (on LMDB: holds a row,
/// since its databases always exist).
pub async fn edges_table_exists(store: &crate::MemoryStore) -> bool {
    #[cfg(not(feature = "store-lmdb"))]
    {
        let lance = crate::paths::lancedb_dir(&store.project_id).unwrap();
        let conn = lancedb::connect(lance.to_str().unwrap())
            .execute()
            .await
            .unwrap();
        crate::backend::lance::edges::open(&conn)
            .await
            .unwrap()
            .is_some()
    }
    #[cfg(feature = "store-lmdb")]
    {
        !store
            .index_for_test()
            .edges_load_all()
            .await
            .unwrap()
            .is_empty()
    }
}

/// Break the index of the store whose `lancedb/` folder is `lance_dir`, so
/// every later read fails, through handles already open too: on LanceDB the
/// folder is replaced by a file, on LMDB every transaction of its
/// environments is refused (an open LMDB environment keeps reading a deleted
/// file).
pub fn break_index_at(lance_dir: &std::path::Path) {
    #[cfg(feature = "store-lmdb")]
    {
        let db = crate::backend::lmdb::db_dir_beside(lance_dir);
        for spec in [
            &crate::backend::lmdb::spec::INDEX,
            &crate::backend::lmdb::spec::CONVERSATIONS,
            &crate::backend::lmdb::spec::TELEMETRY,
        ] {
            // An environment not created yet has nothing to break; the
            // index always exists for an opened store.
            let dir = db.join(spec.dir);
            if spec.dir == crate::backend::lmdb::spec::INDEX.dir || dir.is_dir() {
                crate::backend::lmdb::env::break_for_test(&dir);
            }
        }
    }
    #[cfg(not(feature = "store-lmdb"))]
    {
        let _ = std::fs::remove_dir_all(lance_dir);
        std::fs::write(lance_dir, b"not a directory").unwrap();
    }
}

/// What an older (LanceDB) release left in `store_id`'s `lancedb/` folder:
/// one conversation row (`session`, `dims` wide, with a summary) and two
/// usage events of `memory_id`. For tests of upgrades and of restoring a
/// LanceDB backup on LMDB.
pub async fn write_lance_tables(store_id: &str, session: &str, memory_id: &str, dims: usize) {
    use crate::index::conversations::ConversationRow;
    use crate::telemetry::memory_events::EventRow;
    use chrono::Utc;

    let dir = crate::telemetry::persistence::lancedb_root(store_id).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    let vector: Vec<f32> = (0..dims).map(|i| ((i % 7) as f32 - 3.0) / 4.0).collect();
    let table = crate::backend::lance::conversations::ConversationIndex::open_at(&dir, dims)
        .await
        .unwrap();
    table
        .upsert(&ConversationRow {
            session_id: session.to_owned(),
            project_id: store_id.to_owned(),
            cwd: Some("/work".into()),
            git_branch: Some("main".into()),
            started_at: None,
            ended_at: Some(Utc::now()),
            indexed_at: Utc::now(),
            user_turns: 1,
            assistant_turns: 1,
            first_prompt: Some("hello".into()),
            indexed_chars: 10,
            indexed_complete: true,
            digest_sha256: format!("{:064x}", 1),
            summary: Some("a curated summary".into()),
            summary_updated_at: None,
            digest_vec: vector.clone(),
            summary_vec: Some(vector),
        })
        .await
        .unwrap();
    let events: Vec<EventRow> = (0..2)
        .map(|i| EventRow {
            id: format!("lance-ev-{i}"),
            ts: Utc::now() - chrono::Duration::minutes(i + 1),
            memory_id: memory_id.to_owned(),
            store_id: store_id.to_owned(),
            kind: "fetched".to_owned(),
            surface: "cli".to_owned(),
            session_id: Some(format!("s{i}")),
            rank: None,
            score: None,
            query_mode: None,
            related_id: None,
        })
        .collect();
    crate::backend::lance::telemetry::memory_events::ingest_rows(store_id, &events, true)
        .await
        .unwrap();
}
