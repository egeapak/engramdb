//! Storage layer for EngramDB.
//!
//! This crate handles all file-system + LanceDB operations for memories
//! (frontmatter markdown parsing/writing, index/manifest management, config
//! loading, project identity, path resolution) plus the runtime `telemetry`
//! stack persisted alongside the index.
//!
//! It is re-exported by the top-level `engramdb` crate under its historical
//! `storage` / `telemetry` module paths.

pub(crate) mod backend;

/// The index backend this build stores in: `"lmdb"` with the `store-lmdb`
/// feature, else `"lance"`. For tests whose expected output depends on it
/// (the LMDB vectors are int8, so semantic scores differ in the second
/// decimal).
pub const INDEX_BACKEND: &str = if cfg!(feature = "store-lmdb") {
    "lmdb"
} else {
    "lance"
};
pub mod backup_tables;
pub mod bash_retry;
pub mod bounded_read;
pub mod config;
pub mod digest;
pub mod error;
pub mod handoff_state;
pub mod harvest_state;
pub mod hook_seen;
pub mod index;
pub mod index_filter;
pub mod index_state;
pub mod manifest;
pub mod memory_file;
pub mod oplog;
pub mod paths;
pub mod project_id;
pub mod registry;
pub mod registry_sync;
pub mod replace_file;
pub mod row_cache;
pub mod sql;
pub mod staleness;
mod state_file;
pub mod store;
pub mod store_target;
pub mod summary_sync;
pub mod task_state;
pub mod telemetry;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod transcript_archive;
pub mod transcript_sync;
pub mod transcripts;
pub mod vector_cache;
pub mod volume;
pub mod worktree;
pub mod write_lock;

/// Drop the process-wide caches nobody used for [`row_cache::IDLE`]: the
/// parsed index rows, the chunk vectors and the op-log folds. Returns how
/// many entries were dropped. Every one of them is rebuilt from disk on its
/// next use. A long-running process calls this on a timer (the network
/// server's heap trimmer), so a store nobody touches stops holding memory.
pub fn release_idle_caches() -> usize {
    row_cache::release_idle()
        + vector_cache::release_idle()
        + store::sync::release_idle_folds(row_cache::IDLE)
}

/// Raises this process's soft limit of open files to its hard limit. An
/// open index takes four descriptors, and a process that serves every store
/// on the machine keeps many open at once: the usual soft limits (1024 for a
/// systemd service, 256 on macOS) are enough for about 250 and 60 stores
/// (LM-1). For the server, the daemon and the dashboard, at their start.
/// Best effort: a refusal leaves the limit as it is.
pub fn raise_open_file_limit() {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a valid `rlimit` the call fills in.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            return;
        }
        // macOS reports an unlimited hard limit and refuses a soft one over
        // `OPEN_MAX`.
        let wanted = if cfg!(target_vendor = "apple") {
            limit.rlim_max.min(10_240)
        } else {
            limit.rlim_max
        };
        if limit.rlim_cur >= wanted {
            return;
        }
        let from = limit.rlim_cur;
        limit.rlim_cur = wanted;
        // SAFETY: `limit` is a valid `rlimit` the call only reads.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
            tracing::warn!(
                "could not raise the open file limit from {from} to {wanted}: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

/// Drops every index handle this process keeps for later use (on LMDB,
/// the writable telemetry handles kept per store). Nothing is lost: each is
/// opened again on its next use. For a caller about to delete a data
/// directory on Windows, which refuses to delete a file that is mapped.
pub fn release_index_handles() {
    #[cfg(feature = "store-lmdb")]
    backend::lmdb::telemetry_api::release_all();
}

/// Lets this process compact an LMDB index file at its first writable open
/// (see `backend::lmdb::env`'s `compact_alone`). Off by default: a copy
/// runs under the process's environment registry, so a hook, the daemon or
/// the server, which serve many stores at once, never pay for it; the CLI
/// turns it on for its ordinary commands. A no-op on LanceDB.
pub fn allow_index_compaction() {
    #[cfg(feature = "store-lmdb")]
    backend::lmdb::env::allow_compaction();
}

pub use digest::FileDigest;
pub use error::{Result, StorageError};
pub use index::conversations::{ConversationHit, ConversationIndex, ConversationRow, MatchedOn};
pub use index::edges::{EdgeField, EdgeRow};
pub use index::{
    FilterProjection, Fragmentation, IndexFilterable, IndexForFiltering, IndexOptimizeStats,
    IndexSpace, IndexSummary, MigratedTable, StorageMigration, VectorMatch, WatchedEntry,
};
pub use manifest::{embedding_status, EmbeddingFingerprint, EmbeddingModelStatus, Manifest};
pub use project_id::detect_worktree_main;
pub use registry::{
    collect_descendants, conflicting_checkout_path, list_children, protected_project_ids,
    resolve_root_project_id, stale_registrations_for, subscriptions_of, FileRegistry, GroupEntry,
    InMemoryRegistry, Registry, RegistryBackend, RegistryEntry,
};
pub use store::{
    CrossDirDuplicate, CrossDirWinner, MemoryStore, ReindexCounts, SchemaState, SuccessorView,
    UnparseableMemoryFile,
};
pub use store_target::{OpenMode, StoreSpec, StoreTarget};
pub use worktree::{consolidate_worktree_into_main, resolve_project_root};

// Test isolation: link `engram-test-support` so its `#[ctor]` redirects
// `ENGRAMDB_DATA_DIR` / `ENGRAMDB_CONFIG_DIR` to per-process temp dirs before
// any test runs. The explicit `arm()` reference keeps the linker from
// dead-stripping the constructor out of this crate's test binary.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn arm_test_isolation() {
    engram_test_support::arm();
}

/// The `#[ctor]` above really ran in this test binary: the product resolves
/// its data and config dirs under the temp dir, never the user's.
#[cfg(test)]
#[test]
fn the_data_and_config_dirs_are_isolated() {
    engram_test_support::assert_isolated(
        &crate::paths::global_data_dir().unwrap(),
        &crate::paths::global_config_dir().unwrap(),
    );
}

/// `serde_json` is built **with** its `preserve_order` feature, so a
/// `serde_json::Map` (every `json!{}` object) keeps its keys in insertion
/// order. The workspace turns serde_json's `preserve_order` feature on itself
/// (root `Cargo.toml`; lancedb turns it on too, and Cargo unifies features
/// across the build). CLI and MCP JSON output, the insta snapshots and the
/// dashboard's pinned layout digests all depend on that order.
/// `engram_types` has the same test in a crate without lancedb.
#[cfg(test)]
#[test]
fn serde_json_maps_keep_insertion_order() {
    let map = serde_json::json!({ "b": 1, "a": 2 });
    assert_eq!(
        map.to_string(),
        r#"{"b":1,"a":2}"#,
        "serde_json's preserve_order feature is off: the workspace `serde_json` \
         dependency in the root Cargo.toml must enable it \
         (see `cargo tree -e features -i serde_json`)"
    );
}

/// LM-1. nextest runs this test in its own process, so the lowered limit
/// reaches no other test.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn the_open_file_limit_is_raised_to_the_hard_one() {
    let get = || {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: a valid `rlimit` to fill in.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) },
            0
        );
        limit
    };
    let mut low = get();
    low.rlim_cur = 256.min(low.rlim_max);
    // SAFETY: a valid `rlimit` to read.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &low) }, 0);
    raise_open_file_limit();
    assert_eq!(get().rlim_cur, low.rlim_max);
}
