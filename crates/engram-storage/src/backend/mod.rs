//! Storage-engine backends. Only code in this module names an engine's
//! types; everything else goes through the neutral rows in [`crate::index`].

pub(crate) mod lance;
#[cfg(feature = "store-lmdb")]
pub(crate) mod lmdb;

/// The memory index the stores use: LMDB when the `store-lmdb` feature is
/// on, LanceDB otherwise. One is chosen when the crate is built.
#[cfg(not(feature = "store-lmdb"))]
pub(crate) type MemoryIndex = lance::memories::LanceIndex;
#[cfg(feature = "store-lmdb")]
pub(crate) type MemoryIndex = lmdb::memories::LmdbIndex;

/// The folder the active backend keeps a store's index in, from the
/// store's `lancedb/` folder: that folder itself on LanceDB, the `db/`
/// folder beside it on LMDB.
pub(crate) fn index_dir(lancedb_dir: &std::path::Path) -> std::path::PathBuf {
    #[cfg(not(feature = "store-lmdb"))]
    {
        lancedb_dir.to_path_buf()
    }
    #[cfg(feature = "store-lmdb")]
    {
        lmdb::db_dir_beside(lancedb_dir)
    }
}
