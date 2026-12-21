//! Storage-engine backends. Only code in this module names an engine's
//! types; everything else goes through the neutral rows in [`crate::index`].

pub(crate) mod lmdb;

/// The memory index the stores use.
pub(crate) type MemoryIndex = lmdb::memories::LmdbIndex;

/// The folder a store keeps its index in, from the store's `lancedb/`
/// folder path: the `db/` folder beside it. (`lancedb/` is where LanceDB
/// kept the index until 0.11; stores still name their data directory by
/// it.)
pub(crate) fn index_dir(lancedb_dir: &std::path::Path) -> std::path::PathBuf {
    lmdb::db_dir_beside(lancedb_dir)
}
