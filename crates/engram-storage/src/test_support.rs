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
//! - index table creation (`create_empty_table` fails if a concurrent task
//!   already created it), and
//! - data mutations (one test's writes leak into another's reads).
//!
//! Under `cargo nextest` each test is its own process so this isn't observed;
//! under `cargo test` it surfaces as flaky index errors and cross-test state bleed.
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
/// `projects/` tree would nuke their index tables mid-flight.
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

/// Put a store into the state an older index layout leaves: the index owes
/// a rebuild (an older layout is cleared at open), and the index state is
/// stamped at `version`. `drop_cols` names the columns that version lacked;
/// the LMDB index has no columns, so it is kept only for the callers' record.
///
/// Shared with downstream crates (the dashboard reads such a store) through
/// the `test-support` feature.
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
    // and the index state stamped at `version`. Only the schema axis may
    // trigger: leaving the normalizer stale would migrate for the wrong
    // reason and the test would pass with the version gate broken.
    let _ = drop_cols;
    let db = crate::backend::lmdb::db_dir_beside(lance_path);
    crate::backend::lmdb::memories::mark_rebuild_pending_for_test(&db);
    let mut m = crate::index_state::load(state_path).await.unwrap().unwrap();
    m.schema_version = version.to_string();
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

/// [`delete_edge_rows_owned_by`] that returns the error.
pub async fn try_delete_edge_rows_owned_by(
    store: &crate::MemoryStore,
    owners: &[String],
) -> anyhow::Result<()> {
    store.index_for_test().edges_delete_owned(owners).await
}

/// Drop a project store's `edges` table (on LMDB, empty its edge
/// databases: the environment's tables always exist).
pub async fn drop_edges_table(store: &crate::MemoryStore) {
    store.index_for_test().edges_rebuild(&[]).await.unwrap();
}

/// Make every later edge write of a project store fail in this process
/// (creates, updates and deletes), while a full reindex still rebuilds the
/// table: what a failed edge write after the file write leaves.
pub fn fail_edge_writes(store: &crate::MemoryStore) {
    crate::backend::lmdb::edges::fail_edge_writes_for_test(store.index_for_test().env_path());
}

/// Damage a project store's `edges` table: the rows of `owner` no longer
/// decode, so every read of them fails until a full reindex rebuilds the
/// table.
pub async fn damage_edge_rows_of(store: &crate::MemoryStore, owner: &str) {
    store
        .index_for_test()
        .edges_put_undecodable_for_test(owner)
        .await
        .unwrap();
}

/// Whether a project store's `edges` table exists (on LMDB: holds a row,
/// since its databases always exist).
pub async fn edges_table_exists(store: &crate::MemoryStore) -> bool {
    !store
        .index_for_test()
        .edges_load_all()
        .await
        .unwrap()
        .is_empty()
}

/// Break the index of the store whose `lancedb/` folder path is
/// `lance_dir`, so every later read fails, through handles already open
/// too: every transaction of its environments is refused (an open LMDB
/// environment keeps reading a deleted file).
pub fn break_index_at(lance_dir: &std::path::Path) {
    let db = crate::backend::lmdb::db_dir_beside(lance_dir);
    for spec in [
        &crate::backend::lmdb::spec::INDEX,
        &crate::backend::lmdb::spec::CONVERSATIONS,
        &crate::backend::lmdb::spec::TELEMETRY,
    ] {
        // An environment not created yet has nothing to break; the index
        // always exists for an opened store.
        let dir = db.join(spec.dir);
        if spec.dir == crate::backend::lmdb::spec::INDEX.dir || dir.is_dir() {
            crate::backend::lmdb::env::break_for_test(&dir);
        }
    }
}
