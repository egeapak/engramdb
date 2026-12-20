//! The LMDB storage backend (feature `store-lmdb`, off by default), through
//! heed. It replaces LanceDB in the plan "replace LanceDB with an embedded
//! store": Phase 2 builds it beside LanceDB and proves the two give the same
//! results; Phase 3 makes it the default.
//!
//! A store's data directory gets a `db/` folder (owner-only) with three
//! environments ([`spec`]): `db/index/` (derived from the `.md` files: a
//! behind layout is cleared and rebuilt), `db/conversations/` and
//! `db/telemetry/` (kept: a behind layout is migrated). [`env`] holds the
//! process-wide registry, the only code that opens an environment, and the
//! transaction helpers; [`codec`] the value encoding and the key helpers.
//!
//! Like every module under `backend/`, nothing here may appear in the crate's
//! public API (`.github/scripts/check_storage_api.py`).

// PR 2.1 lays the foundation; the tables that use it arrive in PRs 2.2 to 2.4.
#![cfg_attr(not(test), allow(dead_code))]

pub(crate) mod codec;
pub(crate) mod conversations;
pub(crate) mod edges;
pub(crate) mod env;
pub(crate) mod export;
pub(crate) mod memories;
pub(crate) mod rows;
pub(crate) mod spec;
mod store_api;
pub(crate) mod telemetry;
pub(crate) mod telemetry_api;
pub(crate) mod vectors;

#[cfg(test)]
mod export_tests;
#[cfg(test)]
mod harvest_parity_tests;
#[cfg(test)]
mod parity_tests;
#[cfg(test)]
mod process_tests;
#[cfg(test)]
mod telemetry_parity_tests;
#[cfg(test)]
mod tests;

/// A store's `db/` folder, beside its `lancedb/` folder.
pub(crate) fn db_dir_beside(lancedb_dir: &std::path::Path) -> std::path::PathBuf {
    match lancedb_dir.parent() {
        Some(parent) => parent.join("db"),
        None => std::path::PathBuf::from("db"),
    }
}
