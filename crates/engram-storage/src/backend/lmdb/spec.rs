//! What each LMDB environment holds: its folder under `db/`, its named
//! databases ("tables"), its layout version and what happens when that version
//! is behind.

/// A migration rewrites an environment's records from layout `n` to `n + 1`,
/// inside the open's one write transaction (`migrations[n - 1]`). It must
/// leave every table it does not know alone.
pub(crate) type Migration = fn(&mut heed::RwTxn<'_>, &super::env::Tables) -> heed::Result<()>;

/// What a behind layout costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvClass {
    /// Rebuilt from the `.md` files by `reindex`: a behind layout clears every
    /// table and the open reports [`super::env::Opened::Cleared`], so the caller
    /// rebuilds.
    Derived,
    /// Cannot be rebuilt: a behind layout runs [`EnvSpec::migrations`].
    Kept,
}

/// One environment's description. The registry keeps one open environment per
/// folder, so two specs must never name the same folder.
#[derive(Debug)]
pub(crate) struct EnvSpec {
    /// Folder name under the store's `db/` folder.
    pub dir: &'static str,
    /// The named databases, at most [`super::env::MAX_TABLES`]. `meta` is
    /// added by the open and is not listed.
    pub tables: &'static [&'static str],
    /// The layout this binary writes. Starts at 1; a change to a key or value
    /// format of any table bumps it, with a migration for a [`EnvClass::Kept`]
    /// environment.
    pub layout: u32,
    pub class: EnvClass,
    /// `migrations[n - 1]` takes layout `n` to `n + 1`; so its length is
    /// `layout - 1` for a kept environment, and it is empty for a derived one.
    pub migrations: &'static [Migration],
}

impl EnvSpec {
    /// Position of `table` in [`EnvSpec::tables`]. A name that is not there is
    /// a programming error.
    pub(crate) fn position(&self, table: &str) -> usize {
        self.tables
            .iter()
            .position(|t| *t == table)
            .unwrap_or_else(|| panic!("table {table} is not in the {} environment", self.dir))
    }
}

/// Name of the database every environment has: the layout version and the
/// generation counter.
pub(crate) const META: &str = "meta";

/// `db/index/`: derived from the `.md` files, so a behind layout is cleared and
/// rebuilt by `reindex`.
pub(crate) static INDEX: EnvSpec = EnvSpec {
    dir: "index",
    tables: &[
        "memories",
        "filter",
        "vectors",
        "tags",
        "edges",
        "edge_ends",
    ],
    layout: 1,
    class: EnvClass::Derived,
    migrations: &[],
};

/// `db/conversations/`: the harvest index, which holds curated summaries that
/// cannot be recreated.
pub(crate) static CONVERSATIONS: EnvSpec = EnvSpec {
    dir: "conversations",
    tables: &["conversations"],
    layout: 1,
    class: EnvClass::Kept,
    migrations: &[],
};

/// `db/telemetry/`: usage, hook and tool events (`daemon_metrics` in the global
/// store only). `memory_event_ix` indexes the usage events by memory.
pub(crate) static TELEMETRY: EnvSpec = EnvSpec {
    dir: "telemetry",
    tables: &[
        "memory_events",
        "memory_event_ix",
        "memory_usage",
        "hook_events",
        "stats_events",
        "daemon_metrics",
    ],
    layout: 1,
    class: EnvClass::Kept,
    migrations: &[],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_specs_are_consistent() {
        let all = [&INDEX, &CONVERSATIONS, &TELEMETRY];
        let mut dirs: Vec<_> = all.iter().map(|s| s.dir).collect();
        dirs.sort_unstable();
        dirs.dedup();
        assert_eq!(dirs.len(), all.len(), "two environments share a folder");
        for spec in all {
            assert!(spec.layout >= 1, "{}: layouts start at 1", spec.dir);
            assert!(
                !spec.tables.contains(&META),
                "{}: meta is implicit",
                spec.dir
            );
            match spec.class {
                EnvClass::Derived => assert!(spec.migrations.is_empty(), "{}", spec.dir),
                EnvClass::Kept => assert_eq!(
                    spec.migrations.len() as u32,
                    spec.layout - 1,
                    "{}: one migration per layout step",
                    spec.dir
                ),
            }
            // `max_dbs` in the open leaves room for every table and meta.
            assert!(spec.tables.len() < super::super::env::MAX_DBS as usize);
            assert!(
                spec.tables.len() <= super::super::env::MAX_TABLES,
                "{}",
                spec.dir
            );
        }
    }
}
