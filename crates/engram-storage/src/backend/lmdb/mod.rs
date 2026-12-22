//! The LMDB storage backend, through heed. It replaced LanceDB (plan
//! "replace LanceDB with an embedded store": built beside it in 0.11's
//! phase 2, the default with an import in phase 3, the only index since
//! 0.12).
//!
//! A store's data directory gets a `db/` folder (owner-only) with three
//! environments ([`spec`]): `db/index/` (derived from the `.md` files: a
//! behind layout is cleared and rebuilt), `db/conversations/` and
//! `db/telemetry/` (kept: a behind layout is migrated). [`env`] holds the
//! process-wide registry, the only code that opens an environment, and the
//! transaction helpers; [`codec`] the value encoding and the key helpers.
//!
//! Like every module under `backend/`, nothing here may appear in the crate's
//! public API.

pub(crate) mod codec;
pub(crate) mod conversations;
pub(crate) mod edges;
pub(crate) mod env;
pub(crate) mod export;
mod file_length;
pub(crate) mod memories;
pub(crate) mod rebuild;
pub(crate) mod rows;
pub(crate) mod spec;
mod store_api;
pub(crate) mod telemetry;
pub(crate) mod telemetry_api;
pub(crate) mod vectors;

#[cfg(test)]
mod export_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod harvest_tests;
#[cfg(test)]
mod memories_tests;
#[cfg(test)]
mod process_tests;
#[cfg(test)]
mod telemetry_tests;
#[cfg(test)]
mod tests;

/// A store's `db/` folder, beside its `lancedb/` folder.
pub(crate) fn db_dir_beside(lancedb_dir: &std::path::Path) -> std::path::PathBuf {
    match lancedb_dir.parent() {
        Some(parent) => parent.join("db"),
        None => std::path::PathBuf::from("db"),
    }
}
