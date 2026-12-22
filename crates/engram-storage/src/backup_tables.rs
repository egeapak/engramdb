//! Dump and load the tables of a store that cannot be rebuilt from its
//! files, for `engramdb sync backup` / `sync restore`
//! (`engramdb::ops::backup` holds the policy). The dump is the logical
//! export of [`lmdb`] below. A LanceDB build (0.10 and the LanceDB build of
//! 0.11) wrote Arrow IPC instead, which 0.12 no longer reads.
//!
//! A store's `memories`, `chunks` and `edges` tables are derived: `reindex`
//! rebuilds them from the `.md` files ([`DERIVED_TABLES`]). Every other
//! table holds data that exists nowhere else: usage events and their rollup
//! (`memory_events`, `memory_usage`), hook calls (`hook_events`), tool
//! statistics (`stats_events`), daemon metrics, and the conversation index
//! (`conversations`, whose rows keep a first prompt and a curated summary
//! after the transcript copy behind them aged out). Those are written to one
//! file per table and created again from it on restore.

/// A table name from a backup's manifest: lowercase letters, digits and
/// `_` only, so it can never name a path outside the backup.
fn check_table_name(store_id: &str, name: &str) -> anyhow::Result<()> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        anyhow::bail!(
            "store {store_id}: the backup lists a table named {name:?}, which is not a table name"
        );
    }
    Ok(())
}

pub use self::lmdb::*;

/// The LMDB dump: one `<table>.jsonl.zst` per exported table (plan D13),
/// written by `backend::lmdb::export`; the memory vectors included (D14).
mod lmdb {
    use std::io::{BufRead, Write};
    use std::path::{Path, PathBuf};

    use anyhow::{bail, Context, Result};

    use crate::backend::lmdb::conversations::LmdbConversationIndex;
    use crate::backend::lmdb::export::{Header, TableExport};
    use crate::backend::lmdb::memories::{LmdbIndex, VECTORS_TABLE};
    use crate::backend::lmdb::telemetry::{LmdbTelemetry, EXPORTED_TABLES};
    use crate::telemetry::persistence::lancedb_root;

    /// The databases `reindex` rebuilds from a store's files, or a restore
    /// rebuilds from another table. A backup leaves them out.
    pub const DERIVED_TABLES: &[&str] = &[
        "memories",
        "filter",
        "tags",
        "edges",
        "edge_ends",
        "memory_event_ix",
    ];

    /// The file extension of a dumped table.
    pub const DUMP_EXTENSION: &str = "jsonl.zst";

    /// A restore puts the memory vectors back (plan D14): `reindex` keeps
    /// every one whose embed digest still matches.
    pub const RESTORES_VECTORS: bool = true;

    const CONVERSATIONS: &str = "conversations";

    /// The `lancedb/` directory of a store (`global`, a group id, a project
    /// id); its LMDB environments are in `db/` beside it.
    pub fn store_lancedb_dir(store_id: &str) -> Result<PathBuf> {
        lancedb_root(store_id)
    }

    fn db_dir(store_id: &str) -> Result<PathBuf> {
        Ok(crate::backend::lmdb::db_dir_beside(&lancedb_root(
            store_id,
        )?))
    }

    /// Write every exported table of `store_id` into `out_dir`. Returns the
    /// names written, sorted. A store with no `db/` folder has nothing.
    pub async fn dump_tables(store_id: &str, out_dir: &Path) -> Result<Vec<String>> {
        let db = db_dir(store_id)?;
        if !tokio::fs::metadata(&db)
            .await
            .map(|m| m.is_dir())
            .unwrap_or(false)
        {
            return Ok(Vec::new());
        }
        // The usage events and their rollup are read in one transaction;
        // the lock keeps the rule every backend follows.
        let _rollup = crate::telemetry::memory_events::rollup_lock_for_backup(store_id).await?;
        let mut tables = Vec::new();
        if let Some(t) = LmdbTelemetry::open_existing_at(&db).await? {
            tables.extend(t.export().await?);
        }
        if let Some(c) = LmdbConversationIndex::open_existing_at(&db).await? {
            tables.push(c.export().await?);
        }
        if let Some(i) = LmdbIndex::open_existing(&db, 0).await? {
            tables.push(i.export_vectors().await?);
        }
        if tables.is_empty() {
            return Ok(Vec::new());
        }
        create_private_dir(out_dir)?;
        let mut names = Vec::new();
        for t in tables {
            let path = out_dir.join(format!("{}.{DUMP_EXTENSION}", t.header.table));
            names.push(t.header.table.clone());
            tokio::task::spawn_blocking(move || write_table(&path, &t)).await??;
        }
        names.sort();
        Ok(names)
    }

    fn write_table(path: &Path, t: &TableExport) -> Result<()> {
        // The dump holds usage events and conversation summaries: owner-only.
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options
            .open(path)
            .with_context(|| format!("creating {}", path.display()))?;
        let mut z = zstd::Encoder::new(std::io::BufWriter::new(file), 3)?;
        serde_json::to_writer(&mut z, &t.header)?;
        z.write_all(b"\n")?;
        for line in &t.lines {
            z.write_all(line.as_bytes())?;
            z.write_all(b"\n")?;
        }
        let mut inner = z.finish()?;
        inner.flush()?;
        inner.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(())
    }

    /// Reads one dumped table: its header must name the file's table and
    /// count exactly the lines that follow.
    fn read_table(path: &Path, name: &str) -> Result<TableExport> {
        let file =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let reader = std::io::BufReader::new(zstd::Decoder::new(file)?);
        let mut lines = reader.lines();
        let header: Header = serde_json::from_str(
            &lines
                .next()
                .with_context(|| format!("{} is empty", path.display()))??,
        )
        .with_context(|| format!("{}: the header line is damaged", path.display()))?;
        if header.table != name {
            bail!(
                "{} holds table {}, not {name}",
                path.display(),
                header.table
            );
        }
        let lines = lines
            .collect::<std::io::Result<Vec<String>>>()
            .with_context(|| format!("reading {}", path.display()))?;
        if lines.len() as u64 != header.rows {
            bail!(
                "{}: the header counts {} records, the file holds {}",
                path.display(),
                header.rows,
                lines.len()
            );
        }
        Ok(TableExport { header, lines })
    }

    /// Create `dir` and its missing parents, owner-only on Unix.
    fn create_private_dir(dir: &Path) -> Result<()> {
        let mut b = std::fs::DirBuilder::new();
        b.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            b.mode(0o700);
        }
        b.create(dir)
            .with_context(|| format!("creating {}", dir.display()))
    }

    /// The tables of one store, read, parsed and checked, not yet written.
    #[derive(Default)]
    struct Prepared {
        telemetry: Option<crate::backend::lmdb::telemetry::TelemetryImport>,
        conversations: Option<(
            usize,
            crate::backend::lmdb::conversations::ConversationsImport,
        )>,
        vectors: Option<(usize, crate::backend::lmdb::memories::VectorsImport)>,
    }

    /// Reads, parses and checks every table dumped in `dump_dir` for
    /// `store_id`, writing nothing. `listed` is what the backup's manifest
    /// says was dumped: a listed table with no file is refused. A restore
    /// runs this for every store before it writes anything.
    pub async fn check_tables(store_id: &str, dump_dir: &Path, listed: &[String]) -> Result<()> {
        prepare(store_id, dump_dir, listed).await.map(drop)
    }

    /// Write the tables dumped in `dump_dir` into `store_id`'s environments.
    /// Every file is read and every line parsed before anything is written;
    /// a table that already holds a row is refused (a restore goes into an
    /// empty data directory). Returns the names written, sorted.
    pub async fn load_tables(
        store_id: &str,
        dump_dir: &Path,
        listed: &[String],
    ) -> Result<Vec<String>> {
        let prepared = prepare(store_id, dump_dir, listed).await?;
        write_prepared(store_id, prepared).await
    }

    async fn prepare(store_id: &str, dump_dir: &Path, listed: &[String]) -> Result<Prepared> {
        let suffix = format!(".{DUMP_EXTENSION}");
        for name in listed {
            super::check_table_name(store_id, name)?;
            if !DERIVED_TABLES.contains(&name.as_str())
                && !tokio::fs::try_exists(dump_dir.join(format!("{name}{suffix}"))).await?
            {
                bail!(
                    "store {store_id}: the backup lists table {name}, but holds no \
                     {name}{suffix} (a backup written by an engramdb with another index \
                     backend?)"
                );
            }
        }
        let mut files = Vec::new();
        let mut entries = match tokio::fs::read_dir(dump_dir).await {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Prepared::default()),
            Err(e) => return Err(e.into()),
        };
        while let Some(e) = entries.next_entry().await? {
            let path = e.path();
            let Some(name) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(&suffix))
            else {
                continue;
            };
            if DERIVED_TABLES.contains(&name) {
                continue;
            }
            files.push((name.to_string(), path.clone()));
        }
        files.sort();
        if files.is_empty() {
            return Ok(Prepared::default());
        }
        let mut telemetry = Vec::new();
        let mut conversations = None;
        let mut vectors = None;
        for (name, path) in files {
            let n = name.clone();
            let t = tokio::task::spawn_blocking(move || read_table(&path, &n)).await??;
            match name.as_str() {
                CONVERSATIONS => conversations = Some(t),
                VECTORS_TABLE => vectors = Some(t),
                n if EXPORTED_TABLES.contains(&n) => telemetry.push(t),
                other => bail!(
                    "store {store_id}: the backup holds a table {other} this binary does not \
                     know; restore it with the binary that wrote it"
                ),
            }
        }
        // Every table is parsed and checked before any is written, so a
        // damaged or newer dump leaves the store as it was.
        let telemetry = if telemetry.is_empty() {
            None
        } else {
            Some(LmdbTelemetry::prepare_import(telemetry)?)
        };
        let conversations = match conversations {
            Some(export) => match LmdbConversationIndex::export_width(&export) {
                Some(width) => Some((width, LmdbConversationIndex::prepare_import(export, width)?)),
                None if export.lines.is_empty() => None,
                None => bail!("the conversations dump names no vector width"),
            },
            None => None,
        };
        let vectors = match vectors {
            Some(export) => match LmdbIndex::export_width(&export) {
                Some(width) => Some((width, LmdbIndex::prepare_vectors(export, width)?)),
                None if export.lines.is_empty() => None,
                None => bail!("the vectors dump names no vector width"),
            },
            None => None,
        };
        Ok(Prepared {
            telemetry,
            conversations,
            vectors,
        })
    }

    async fn write_prepared(store_id: &str, prepared: Prepared) -> Result<Vec<String>> {
        let Prepared {
            telemetry,
            conversations,
            vectors,
        } = prepared;
        if telemetry.is_none() && conversations.is_none() && vectors.is_none() {
            return Ok(Vec::new());
        }
        let db = db_dir(store_id)?;
        if let Some(parent) = db.parent() {
            crate::paths::ensure_private_dir(parent)?;
        }
        let mut names = Vec::new();
        if let Some(prepared) = telemetry {
            let t = LmdbTelemetry::open_at(&db).await?;
            names.extend(t.import_prepared(prepared).await?);
        }
        if let Some((width, prepared)) = conversations {
            let c = LmdbConversationIndex::open_at(&db, width).await?;
            c.import_prepared(prepared).await?;
            names.push(CONVERSATIONS.to_owned());
        }
        if let Some((width, prepared)) = vectors {
            let i = LmdbIndex::new(&db, width).await?;
            i.import_prepared_vectors(prepared).await?;
            names.push(VECTORS_TABLE.to_owned());
        }
        names.sort();
        Ok(names)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::backend::lmdb::spec::{INDEX, TELEMETRY};

        /// A table the manifest lists but the backup lacks, or a listed name
        /// that is not a table name, is refused before anything is written.
        #[tokio::test]
        async fn a_listed_table_must_be_in_the_backup() {
            let dump = tempfile::TempDir::new().unwrap();
            let store = "00000000000000ac";
            let err = check_tables(store, dump.path(), &["memory_usage".to_owned()])
                .await
                .unwrap_err();
            assert!(format!("{err:#}").contains("holds no"), "{err:#}");
            let err = check_tables(store, dump.path(), &["../escape".to_owned()])
                .await
                .unwrap_err();
            assert!(format!("{err:#}").contains("not a table name"), "{err:#}");
            check_tables(store, dump.path(), &["memories".to_owned()])
                .await
                .unwrap();
        }

        /// Every table of every environment is either dumped or listed as
        /// derived: a table added to a spec without either would be left
        /// out of every backup without a word.
        #[test]
        fn every_table_is_dumped_or_derived() {
            use crate::backend::lmdb::spec::CONVERSATIONS as CONVERSATIONS_SPEC;
            for spec in [&INDEX, &CONVERSATIONS_SPEC, &TELEMETRY] {
                for table in spec.tables {
                    assert!(
                        DERIVED_TABLES.contains(table)
                            || EXPORTED_TABLES.contains(table)
                            || *table == VECTORS_TABLE
                            || *table == CONVERSATIONS,
                        "table {table} of the {} environment is neither dumped by \
                         dump_tables nor in DERIVED_TABLES",
                        spec.dir
                    );
                }
            }
        }

        /// LM-4: a conversation index that does not read fails the backup.
        /// It used to count as "no index", so the curated summaries, kept
        /// nowhere else, were left out with exit 0.
        #[tokio::test]
        async fn a_damaged_conversation_index_fails_the_dump() {
            let store = "00000000000000ad";
            let db = db_dir(store).unwrap();
            let index = LmdbConversationIndex::open_at(&db, 4).await.unwrap();
            drop(index);
            let out = tempfile::TempDir::new().unwrap();
            let names = dump_tables(store, &out.path().join("good")).await.unwrap();
            assert_eq!(names, [CONVERSATIONS]);

            std::fs::write(db.join("conversations/data.mdb"), vec![0u8; 8192]).unwrap();
            let err = dump_tables(store, &out.path().join("bad"))
                .await
                .unwrap_err();
            assert!(format!("{err:#}").contains("conversations"), "{err:#}");
        }

        /// A restore whose last table is damaged writes no table at all:
        /// every table is parsed and checked before the first is written.
        #[tokio::test]
        async fn a_damaged_table_leaves_the_store_untouched() {
            let dump = tempfile::TempDir::new().unwrap();
            let out = dump.path().join("t");
            create_private_dir(&out).unwrap();
            let usage = TableExport::new(
                "memory_usage",
                TELEMETRY.layout,
                vec![r#"{"memory_id":"m1","store_id":"s","totals":{"returned":1,"injected":0,"fetched":0,"returned_sessions":0,"injected_sessions":0,"last_returned_at":null,"last_injected_at":null,"last_fetched_at":null,"updated":0,"challenged":0,"last_written_at":null},"watermark":null,"base":null,"refreshed_at":0}"#.to_owned()],
            );
            write_table(&out.join("memory_usage.jsonl.zst"), &usage).unwrap();
            let mut vectors = TableExport::new(VECTORS_TABLE, INDEX.layout, vec!["{".to_owned()]);
            vectors
                .header
                .meta
                .insert("vector_dims".into(), serde_json::json!(4));
            write_table(&out.join("vectors.jsonl.zst"), &vectors).unwrap();

            let store = "00000000000000ab";
            let err = load_tables(store, &out, &[]).await.unwrap_err();
            assert!(format!("{err:#}").contains(VECTORS_TABLE), "{err:#}");
            assert!(
                !db_dir(store).unwrap().exists(),
                "a refused restore created the store's environments"
            );
        }
    }
}
