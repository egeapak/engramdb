//! A process-wide cache of each store's parsed filtering rows
//! ([`IndexForFiltering`]), keyed by the memories table (its URI and its
//! directory's inode, which a re-created store changes) and its version.
//!
//! Off by default. The network server turns it on (`[server]
//! index_row_cache`): it answers queries over every store on the machine, and
//! without the cache each query scans and parses every store's rows again —
//! the per-row `keyword_stems` JSON parse alone was about 15% of an
//! all-stores query's CPU. A one-shot CLI run or a hook would only fill it and
//! exit, so they leave it off.
//!
//! Freshness: every read still opens the table and reads its version
//! ([`crate::backend::lance::memories::LanceIndex::list_for_filtering_cached`]); a different
//! version rebuilds the entry. Rows are scanned *after* the version is read,
//! so an entry never holds rows older than its key. A newer write lands under
//! a newer version, which the next read sees.
//!
//! Memory: one entry per memories table (the newest version only), dropped
//! once unused for [`IDLE`]. An entry costs roughly what the rows cost parsed
//! (about 1 MiB per 1,000 memories with stems).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::index::IndexForFiltering;

/// An entry unused this long is dropped on the next insert.
pub const IDLE: Duration = Duration::from_secs(600);

static ENABLED: AtomicBool = AtomicBool::new(false);

struct Entry {
    version: u64,
    rows: Arc<Vec<IndexForFiltering>>,
    used: Instant,
}

fn map() -> &'static Mutex<HashMap<String, Entry>> {
    static MAP: OnceLock<Mutex<HashMap<String, Entry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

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

/// The rows cached for `table` at exactly `version`.
pub(crate) fn get(table: &str, version: u64) -> Option<Arc<Vec<IndexForFiltering>>> {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.get_mut(table)?;
    if entry.version != version {
        return None;
    }
    entry.used = Instant::now();
    Some(Arc::clone(&entry.rows))
}

/// Cache `rows` for `table` at `version`, replacing the entry whatever its
/// version. A store deleted and created again at the same path starts its
/// versions at 1 again, so "never replace a newer version" kept the deleted
/// table's rows until the new table reached that version and then served
/// them. A slower reader that scanned an older version only costs the next
/// reader one scan.
pub(crate) fn put(table: &str, version: u64, rows: Arc<Vec<IndexForFiltering>>) {
    if !enabled() {
        return;
    }
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    map.retain(|_, e| now.duration_since(e.used) < IDLE);
    map.insert(
        table.to_owned(),
        Entry {
            version,
            rows,
            used: now,
        },
    );
}

/// Drop every entry unused for [`IDLE`]; returns how many.
pub(crate) fn release_idle() -> usize {
    let mut map = map().lock().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    let now = Instant::now();
    map.retain(|_, e| now.duration_since(e.used) < IDLE);
    before - map.len()
}
