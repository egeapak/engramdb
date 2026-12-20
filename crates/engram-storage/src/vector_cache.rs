//! A process-wide cache of each store's chunk vectors, keyed by the chunks
//! table (its URI and its directory's inode) and its version.
//!
//! Off by default. The network server turns it on (`[server]
//! vector_cache`). Without it, every semantic query over every store opens
//! the chunks table's fragments, plans a scan and decodes every vector again.
//! With it, the query computes the same exact (flat) k-nearest search over
//! vectors already in memory.
//!
//! **Same output.** Lance's flat search computes each row's distance with
//! `DistanceType::batch` (lance `compute_distance`), sorts by
//! `(_distance, _rowid)` and keeps the first `k`. This module calls the same
//! distance function on the same vectors and sorts by the same key, so the
//! chunks it returns, and their distances, are bit-identical. A table with a
//! vector index is never searched here: an index search is approximate and
//! has its own plan, so it stays with Lance.
//!
//! Freshness: every read opens the table and reads its version; a different
//! version rebuilds the entry, as in [`crate::row_cache`], but at most once
//! per [`MIN_REBUILD`]; until then the search goes through Lance.
//!
//! Memory: one entry per chunks table (the newest version only), dropped once
//! unused for [`crate::row_cache::IDLE`]. An entry costs about the vectors'
//! own size: `4 × dimensions` bytes per chunk (1.5 KiB at 384 dimensions),
//! plus the memory ids once each.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use arrow_array::FixedSizeListArray;

/// A chunks table's rows, as the flat search needs them.
pub(crate) struct ChunkVectors {
    /// Each row's memory, as an index into `ids`.
    pub memory: Vec<u32>,
    /// Each memory id once.
    pub ids: Vec<String>,
    /// Each row's `_rowid`, Lance's tie-break.
    pub row_ids: Vec<u64>,
    /// Each row's vector, in row order.
    pub vectors: FixedSizeListArray,
}

/// What a table's entry holds.
#[derive(Clone)]
pub(crate) enum Cached {
    /// The table has a vector index: search it through Lance.
    Indexed,
    /// The table's rows.
    Vectors(Arc<ChunkVectors>),
    /// An LMDB index's int8 vectors (plan D12).
    #[cfg(feature = "store-lmdb")]
    Int8(Arc<crate::backend::lmdb::vectors::Resident>),
}

struct Entry {
    version: u64,
    /// `None` while a build is running, or once a newer version was seen
    /// and the rows were dropped.
    value: Option<Cached>,
    /// A build of this table is running: other queries go through Lance
    /// instead of loading every vector again at the same time.
    building: bool,
    used: Instant,
    built: Instant,
}

/// A table's entry is built again at most this often. A store written to
/// more often is searched through Lance until its writes pause: each build
/// reads every vector of the table, and on a server under steady writes
/// rebuilding at every version cost more than the searches it saved.
pub const MIN_REBUILD: std::time::Duration = std::time::Duration::from_secs(30);

/// What [`get`] found.
pub(crate) enum Lookup {
    /// The entry of this version.
    Hit(Cached),
    /// Build the entry and hand it to [`BuildClaim::finish`].
    Build(BuildClaim),
    /// The table changed less than [`MIN_REBUILD`] after the last build:
    /// search through Lance.
    Skip,
}

fn map() -> &'static Mutex<HashMap<String, Entry>> {
    static MAP: OnceLock<Mutex<HashMap<String, Entry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Turn the cache on or off for this process. Turning it off drops every
/// entry.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    if !on {
        map().lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Whether the cache is on.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The entry for `table` at exactly `version`, or what to do without one.
/// [`Lookup::Build`] claims the build; dropping the claim unfinished (a
/// failed load, a query that was dropped) gives it up.
pub(crate) fn get(table: &str, version: u64) -> Lookup {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(entry) = map.get_mut(table) else {
        map.insert(
            table.to_owned(),
            Entry {
                version,
                value: None,
                building: true,
                used: now,
                built: now,
            },
        );
        return Lookup::Build(BuildClaim::new(table));
    };
    entry.used = now;
    if entry.version == version {
        if let Some(value) = &entry.value {
            return Lookup::Hit(value.clone());
        }
    }
    // A build is running, or this handle is older than the entry (a
    // version only grows under one key): leave the entry alone.
    if entry.building || version < entry.version {
        return Lookup::Skip;
    }
    // A newer version: the rows held are of no use any more.
    entry.value = None;
    entry.version = version;
    if now.duration_since(entry.built) < MIN_REBUILD {
        return Lookup::Skip;
    }
    entry.building = true;
    Lookup::Build(BuildClaim::new(table))
}

/// The right to build one table's entry, from [`get`].
pub(crate) struct BuildClaim {
    table: String,
    done: bool,
}

impl BuildClaim {
    fn new(table: &str) -> Self {
        Self {
            table: table.to_owned(),
            done: false,
        }
    }

    /// Store the built entry.
    pub(crate) fn finish(mut self, version: u64, value: Cached) {
        self.done = true;
        put(&self.table, version, value);
    }
}

impl Drop for BuildClaim {
    fn drop(&mut self) {
        if !self.done {
            abandon(&self.table);
        }
    }
}

/// Give up a build [`get`] handed out: the next query may try again after
/// [`MIN_REBUILD`].
fn abandon(table: &str) {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get_mut(table) {
        entry.building = false;
        entry.built = Instant::now();
    }
}

/// Cache `value` for `table` at `version`, replacing the entry whatever its
/// version (see [`crate::row_cache::put`] for why), and end the build.
fn put(table: &str, version: u64, value: Cached) {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    if !enabled() {
        map.remove(table);
        return;
    }
    let now = Instant::now();
    map.retain(|_, e| e.building || now.duration_since(e.used) < crate::row_cache::IDLE);
    map.insert(
        table.to_owned(),
        Entry {
            version,
            value: Some(value),
            building: false,
            used: now,
            built: now,
        },
    );
}

/// Drop every entry unused for [`crate::row_cache::IDLE`]; returns how many.
pub(crate) fn release_idle() -> usize {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    let now = Instant::now();
    map.retain(|_, e| e.building || now.duration_since(e.used) < crate::row_cache::IDLE);
    before - map.len()
}
