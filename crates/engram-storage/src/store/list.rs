//! Reads: get by id and the index listings, counts and table maintenance.

use super::*;

/// Where [`MemoryStore::get_first`] stops reading, whatever the files hold
/// (the last one may pass it).
const MAX_FIRST_BYTES: usize = 64 * 1024 * 1024;

/// The file of `id` from the two scans: when both have one, the same winner
/// `get` and the index pick.
async fn pick_file<'a>(
    shared: &'a HashMap<String, PathBuf>,
    personal: &'a HashMap<String, PathBuf>,
    id: &str,
) -> Option<&'a PathBuf> {
    match (shared.get(id), personal.get(id)) {
        (Some(s), Some(p)) => Some(match cross_dir_winner(s, p).await {
            CrossDirWinner::Shared => s,
            CrossDirWinner::Personal => p,
        }),
        (found, None) | (None, found) => found,
    }
}

impl MemoryStore {
    /// Get a memory by ID (supports prefix matching).
    ///
    /// When the same id has a file in both the shared and the personal
    /// directory, [`cross_dir_winner`] decides which one is the memory — the
    /// same rule every other reader and the index use.
    pub async fn get(&self, id: &str) -> Result<Memory> {
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;
        let found = (
            locate_memory_file(&shared_dir, id).await,
            locate_memory_file(&personal_dir, id).await,
        );
        let (shared, personal) = match found {
            (Ok(s), Ok(p)) => (s, p),
            // An exact id in one directory wins over a prefix that is
            // ambiguous in the other (legacy ids can prefix each other).
            (Ok(Some(s)), Err(StorageError::AmbiguousId { .. })) if stem_id(&s) == Some(id) => {
                (Some(s), None)
            }
            (Err(StorageError::AmbiguousId { .. }), Ok(Some(p))) if stem_id(&p) == Some(id) => {
                (None, Some(p))
            }
            (Err(e), _) => return Err(e),
            // A shared hit used to answer without looking at the personal
            // directory at all; a problem there must not fail it now. An
            // ambiguous prefix there is not such a problem but the answer:
            // the prefix names several memories.
            (Ok(Some(s)), Err(e)) if !matches!(e, StorageError::AmbiguousId { .. }) => {
                (Some(s), None)
            }
            (Ok(_), Err(e)) => return Err(e),
        };

        let candidates: Vec<&PathBuf> = match (&shared, &personal) {
            (Some(s), Some(p)) if stem_id(s) == stem_id(p) => match cross_dir_winner(s, p).await {
                CrossDirWinner::Shared => vec![s, p],
                CrossDirWinner::Personal => vec![p, s],
            },
            // A prefix naming different ids in the two directories. An exact
            // id wins; anything else is ambiguous, as it is within one
            // directory and for `delete` (which resolves through the index):
            // picking the shared one silently let `update <prefix>` overwrite
            // the memory the user did not mean.
            (Some(s), Some(_)) if stem_id(s) == Some(id) => vec![s],
            (Some(_), Some(p)) if stem_id(p) == Some(id) => vec![p],
            (Some(_), Some(_)) => {
                return Err(StorageError::AmbiguousId {
                    prefix: id.to_string(),
                    matches: 2,
                })
            }
            (Some(s), None) => vec![s],
            (None, Some(p)) => vec![p],
            (None, None) => Vec::new(),
        };
        // A file removed between the scan and the read (a concurrent
        // rename-update or delete) falls through to the next candidate.
        for path in candidates {
            match Self::read_found_file(path, id).await {
                Err(StorageError::NotFound(_)) => continue,
                other => return other,
            }
        }
        Err(StorageError::NotFound(id.to_string()))
    }

    /// Every id that has a file in both the shared and the personal
    /// directory, with the copy that wins. Read-only; for `doctor`.
    pub async fn cross_dir_duplicates(&self) -> Result<Vec<CrossDirDuplicate>> {
        let shared = scan_dir_to_stats(&paths::memories_dir(&self.project_dir)).await;
        let personal = scan_dir_to_stats(&paths::personal_memories_dir(&self.project_id)?).await;
        let mut duplicates = merge_cross_dir(shared, personal).await.duplicates;
        duplicates.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(duplicates)
    }

    /// Get multiple memories by their full IDs in a single batch.
    ///
    /// Performs one directory scan of shared and personal memory dirs,
    /// then reads only the requested files.  This is O(dir_size + N)
    /// instead of O(dir_size × N) for N individual [`get`] calls.
    ///
    /// Returns a Vec of `(id, Memory)` pairs.  IDs that cannot be loaded
    /// (missing file, parse error) are silently skipped.
    pub async fn get_batch<S: AsRef<str>>(&self, ids: &[S]) -> Result<Vec<(String, Memory)>> {
        if ids.is_empty() {
            // No directory scans for nothing to read.
            return Ok(Vec::new());
        }
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;

        // Only the requested ids are kept from the scans: a store's
        // directory holds every memory, a batch names a few of them.
        let wanted: HashSet<String> = ids.iter().map(|id| id.as_ref().to_owned()).collect();
        let [shared_map, personal_map] =
            scan_dirs_to_maps([shared_dir, personal_dir], wanted).await;

        // Overlap the per-file reads (bounded) instead of awaiting each in
        // sequence — this backs the retrieval hot path, where serializing
        // dozens of read latencies adds up. `buffered` (not
        // `buffer_unordered`) preserves the caller's id order. The (id, path)
        // pairs are materialized first — an owned Vec, not a lazy iterator —
        // which also sidesteps the higher-ranked lifetime bound the stream
        // adapters would otherwise demand of the map-lookup closure.
        use futures_util::{stream, StreamExt};
        let mut to_read: Vec<(String, PathBuf)> = Vec::with_capacity(ids.len());
        for id in ids {
            let id_str = id.as_ref();
            if let Some(path) = pick_file(&shared_map, &personal_map, id_str).await {
                to_read.push((id_str.to_owned(), path.clone()));
            }
        }
        let read: Vec<(String, PathBuf, String)> = stream::iter(to_read)
            .map(|(id_str, path)| async move {
                // An indexed memory whose file is unreadable/unparseable is a
                // data-integrity problem. Drop it (as before, so one bad file
                // doesn't fail a whole batch) but `warn!` rather than swallow it
                // silently, matching `reindex_dir`'s handling (finding #15).
                match crate::bounded_read::read_memory_file(&path).await {
                    Ok(content) => Some((id_str, path, content)),
                    Err(e) => {
                        tracing::warn!(
                            "get_batch: skipping {} ({}): failed to read: {}",
                            id_str,
                            path.display(),
                            e
                        );
                        None
                    }
                }
            })
            .buffered(PARALLEL_READ_WIDTH)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flatten()
            .collect();

        Ok(parse_batch(read))
    }

    /// The first `want` of `ids` that load, and the ids that have a file but
    /// were not read, both in the order of `ids`.
    ///
    /// For a hook, which must stay cheap whatever a store holds: the two
    /// directories are listed once, an id with no file costs nothing, and at
    /// most `max_reads` files or about [`MAX_FIRST_BYTES`] are read, however
    /// many of them do not parse. A file that was read and does not load is
    /// in neither list (a warning names it).
    pub async fn get_first<S: AsRef<str>>(
        &self,
        ids: &[S],
        want: usize,
        max_reads: usize,
    ) -> Result<(Vec<(String, Memory)>, Vec<String>)> {
        let mut loaded = Vec::new();
        let mut rest = Vec::new();
        if ids.is_empty() {
            return Ok((loaded, rest));
        }
        let dirs = [
            paths::memories_dir(&self.project_dir),
            paths::personal_memories_dir(&self.project_id)?,
        ];
        let wanted: HashSet<String> = ids.iter().map(|id| id.as_ref().to_owned()).collect();
        let [shared, personal] = scan_dirs_to_maps(dirs, wanted).await;

        let (mut reads, mut bytes) = (0, 0);
        for id in ids.iter().map(AsRef::as_ref) {
            if !shared.contains_key(id) && !personal.contains_key(id) {
                continue;
            }
            if loaded.len() >= want || reads >= max_reads || bytes >= MAX_FIRST_BYTES {
                rest.push(id.to_owned());
                continue;
            }
            let Some(path) = pick_file(&shared, &personal, id).await else {
                continue;
            };
            reads += 1;
            match crate::bounded_read::read_memory_file(path).await {
                Ok(content) => {
                    bytes += content.len();
                    loaded.extend(parse_batch(vec![(id.to_owned(), path.clone(), content)]));
                }
                Err(e) => tracing::warn!("skipping {id} ({}): {e}", path.display()),
            }
        }
        Ok((loaded, rest))
    }

    /// Check which of the given IDs have `.md` files on disk.
    ///
    /// Scans shared and personal directories once each, returning only
    /// those IDs that have a corresponding file.  Much cheaper than
    /// [`get_batch`] because no files are read or parsed.
    pub async fn batch_exists<S: AsRef<str>>(&self, ids: &[S]) -> Result<HashSet<String>> {
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;

        let mut on_disk = HashSet::new();
        collect_stems(&shared_dir, &mut on_disk).await;
        collect_stems(&personal_dir, &mut on_disk).await;

        Ok(ids
            .iter()
            .filter(|id| on_disk.contains(id.as_ref()))
            .map(|id| id.as_ref().to_owned())
            .collect())
    }

    /// Read + parse a memory file found by a directory scan.
    ///
    /// Reads are lock-free, so a concurrent rename-update (title/visibility
    /// change writes the new file then unlinks the old) or delete can remove
    /// the scanned path before we read it. That is the documented `NotFound`
    /// condition — `get` relies on it to fall through to the personal dir —
    /// not an opaque I/O failure.
    async fn read_found_file(path: &Path, id: &str) -> Result<Memory> {
        match crate::bounded_read::read_memory_file(path).await {
            Ok(content) => memory_file::parse_memory_file_from(&content, path),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Err(StorageError::NotFound(id.to_string()))
            }
            // Named: the reason is in the file, and the user has to find it.
            Err(e) => Err(std::io::Error::new(e.kind(), format!("{}: {e}", path.display())).into()),
        }
    }

    /// Index rows for exactly `ids` (full ids; unknown ids are simply
    /// absent), in `IN` lists of at most 500. Read-only. The rows carry no
    /// `keyword_stems` (`FilterProjection::NoStems`).
    pub async fn list_for_filtering_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<IndexForFiltering>> {
        // No caller of this reads the stems.
        self.index
            .list_for_filtering_by_ids(ids, crate::index::FilterProjection::NoStems)
            .await
            .map_err(StorageError::index("list_for_filtering_by_ids"))
    }

    /// List all memories with filterable/displayable columns (12 of 14).
    ///
    /// Omits `provenance_source` and `confidence` which no caller reads.
    /// The filterable rows of one memory type, filtered in the index.
    pub async fn list_filterable_of_type(&self, type_: MemoryType) -> Result<Vec<IndexFilterable>> {
        self.index
            .list_filterable_of_type(type_)
            .await
            .map_err(StorageError::index("list_filterable_of_type"))
    }

    pub async fn list_filterable(&self) -> Result<Vec<IndexFilterable>> {
        self.index
            .list_filterable()
            .await
            .map_err(StorageError::index("list_filterable"))
    }

    /// List minimal columns for index-level filtering (6 of 14).
    ///
    /// Returns only the fields needed by `apply_index_filters` plus `id`.
    /// Use this for the retrieval pipeline where full metadata is loaded
    /// later via `get()` for surviving entries only.
    pub async fn list_for_filtering(&self) -> Result<Vec<IndexForFiltering>> {
        self.index
            .list_for_filtering()
            .await
            .map_err(StorageError::index("list_for_filtering"))
    }

    /// Like [`Self::list_for_filtering`], but pushes an optional LanceDB
    /// `WHERE`-clause predicate into the index scan so selective scalar
    /// filters (type, criticality, expiry) narrow the row set before any
    /// disk I/O. See `LanceIndex::list_for_filtering_where` for the
    /// predicate-safety contract (trusted, escaped inputs only).
    pub async fn list_for_filtering_where(
        &self,
        predicate: Option<String>,
    ) -> Result<Vec<IndexForFiltering>> {
        self.index
            .list_for_filtering_where(predicate)
            .await
            .map_err(StorageError::index("list_for_filtering_where"))
    }

    /// [`Self::list_for_filtering_where`] with a chosen projection; a caller
    /// that never reads `keyword_stems` passes
    /// [`crate::index::FilterProjection::NoStems`].
    pub async fn list_for_filtering_where_projected(
        &self,
        predicate: Option<String>,
        proj: crate::index::FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        self.index
            .list_for_filtering_where_projected(predicate, proj)
            .await
            .map_err(StorageError::index("list_for_filtering_where"))
    }

    /// The filtering rows that pass `filter`, which the index applies while
    /// it reads (see [`crate::index_filter`]). An empty filter reads every
    /// row. The filter only narrows: callers still run their own Rust
    /// filters, so the final result does not depend on it.
    pub async fn list_for_filtering_matching(
        &self,
        filter: &engram_types::IndexFilter,
        proj: crate::index::FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        self.index
            .list_for_filtering_matching(filter, proj)
            .await
            .map_err(StorageError::index("list_for_filtering_where"))
    }

    /// Every filtering row from the process's row cache, or `None` when the
    /// cache is off. See `LanceIndex::list_for_filtering_cached`.
    pub async fn list_for_filtering_cached(&self) -> Result<Option<Vec<IndexForFiltering>>> {
        self.index
            .list_for_filtering_cached()
            .await
            .map_err(StorageError::index("list_for_filtering_cached"))
    }

    /// The rows that watch at least one path (the PostToolUse hook's read).
    /// See `LanceIndex::list_watched`.
    pub async fn list_watched(&self) -> Result<Vec<crate::index::WatchedEntry>> {
        self.index
            .list_watched()
            .await
            .map_err(StorageError::index("list_watched"))
    }

    /// [`Self::list_for_filtering_where`] driven by a type-safe expression.
    /// See `LanceIndex::list_for_filtering_where_expr`. Tests only.
    #[cfg(all(test, not(feature = "store-lmdb")))]
    pub(crate) async fn list_for_filtering_where_expr(
        &self,
        predicate: lancedb::expr::DfExpr,
    ) -> Result<Vec<IndexForFiltering>> {
        self.index
            .list_for_filtering_where_expr(predicate)
            .await
            .map_err(StorageError::index("list_for_filtering_where_expr"))
    }

    /// Build the memories-table scalar indexes. See
    /// `LanceIndex::create_scalar_indexes`. Best-effort: a scalar index only
    /// changes predicate speed, never which rows match.
    pub async fn create_scalar_indexes(&self) -> Result<Vec<String>> {
        self.index
            .create_scalar_indexes()
            .await
            .map_err(StorageError::index("create_scalar_indexes"))
    }

    /// Build the FM substring index on `tags`. See
    /// `LanceIndex::create_tag_search_index`.
    pub async fn create_tag_search_index(&self) -> Result<bool> {
        self.index
            .create_tag_search_index()
            .await
            .map_err(StorageError::index("create_tag_search_index"))
    }

    /// List lightweight metadata summaries for all memories (7 columns).
    pub async fn list_summary(&self) -> Result<Vec<IndexSummary>> {
        self.index
            .list_summary()
            .await
            .map_err(StorageError::index("list_summary"))
    }

    /// Every memory id that has a **file on disk**, plus the bytes-on-disk
    /// length of each.
    ///
    /// Deliberately distinct from [`Self::list_ids`], which reads the *index*.
    /// Anything comparing the two sides — "which files are not indexed?",
    /// "how many memories are actually on disk?" — must read this side from the
    /// filesystem, or it is comparing the index against itself and can only
    /// ever report agreement.
    ///
    /// Duplicate ids resolve newest-wins, matching what a reader would get.
    pub async fn list_file_ids(&self) -> Result<Vec<String>> {
        let shared = scan_dir_to_stats(&paths::memories_dir(&self.project_dir)).await;
        let personal = scan_dir_to_stats(&paths::personal_memories_dir(&self.project_id)?).await;
        let mut ids: Vec<String> = shared
            .by_id
            .into_keys()
            .chain(personal.by_id.into_keys())
            .collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }

    /// List all memory IDs **from the index**.
    ///
    /// Not the files — see [`Self::list_file_ids`] when the question is what
    /// exists on disk.
    pub async fn list_ids(&self) -> Result<Vec<String>> {
        self.index
            .list_ids()
            .await
            .map_err(StorageError::index("list_ids"))
    }

    /// List every memory in this store that cites a source session
    /// (schema v0.7.0). See `LanceIndex::list_source_session_links`.
    pub async fn list_source_session_links(&self) -> Result<Vec<crate::index::SourceSessionLink>> {
        #[cfg_attr(not(feature = "store-lmdb"), allow(unused_mut))]
        let mut links = self
            .index
            .list_source_session_links()
            .await
            .map_err(StorageError::index("source-session scan"))?;
        #[cfg(feature = "store-lmdb")]
        links.extend(self.links_of_rowless_memories().await?);
        Ok(links)
    }

    /// The citations of memories an upgraded store holds the vectors of but
    /// no row: another clone's, until that clone opens the store. They are
    /// read from the LanceDB rows, or the transcript copies they cite would
    /// be evicted before then. An error when those cannot be read: the pins
    /// are then unknown. Declared: such a memory without vectors is not
    /// found.
    #[cfg(feature = "store-lmdb")]
    async fn links_of_rowless_memories(&self) -> Result<Vec<crate::index::SourceSessionLink>> {
        let rows: HashSet<String> = self.list_ids().await?.into_iter().collect();
        let mut rowless: HashSet<String> = self
            .index
            .list_chunk_memory_ids()
            .await
            .map_err(StorageError::index("list_chunk_memory_ids"))?
            .into_iter()
            .collect();
        rowless.retain(|id| !rows.contains(id));
        let lance_dir = paths::store_data_dir(&self.project_id)?.join("lancedb");
        if rowless.is_empty() || !lance_dir.join("memories.lance").is_dir() {
            return Ok(Vec::new());
        }
        let mut links = crate::backend::lance::memories::LanceIndex::read_source_session_links(
            &lance_dir,
            self.index.dimensions(),
        )
        .await
        .map_err(StorageError::index("LanceDB source-session scan"))?;
        links.retain(|link| rowless.contains(&link.memory_id));
        Ok(links)
    }

    /// How many uncompacted fragments this store's tables carry.
    ///
    /// Cheap enough for a command hot path (fragment metadata only). Used to
    /// decide whether compaction is due *before* the time-based maintenance
    /// window expires — a write-heavy session degrades scans several-fold
    /// within a single window, see `docs/contributors/query-latency-profile.md`.
    pub async fn fragmentation(&self) -> Result<crate::index::Fragmentation> {
        self.index
            .fragmentation()
            .await
            .map_err(StorageError::index("stats"))
    }

    /// Compact fragments and prune old LanceDB dataset versions for the
    /// memories and chunks tables. See `LanceIndex::optimize`.
    ///
    /// Every create/update/delete commits a new immutable Lance version, so
    /// this is the disk-space reclamation path. Safe to run concurrently
    /// with readers (version pruning keeps the lancedb-default 7 days of
    /// versions). Callers should treat failures as non-fatal.
    pub async fn optimize(&self) -> Result<crate::index::IndexOptimizeStats> {
        self.index
            .optimize()
            .await
            .map_err(StorageError::index("optimize"))
    }

    /// Whether this handle's index folder was deleted or created again
    /// since it was opened (LMDB maps the file it opened; LanceDB reopens
    /// its tables on every call, so never there). A cache that keeps a
    /// store open drops such a handle and opens the store again.
    pub fn index_replaced(&self) -> bool {
        self.index.index_replaced()
    }

    /// The disk space of this store's index files, for `doctor`. Empty on
    /// LanceDB, whose space `optimize` reclaims itself. Reads only.
    pub async fn index_space(&self) -> Result<Vec<crate::index::IndexSpace>> {
        self.index
            .index_space()
            .await
            .map_err(StorageError::index("index space"))
    }

    /// What this store's copy of its LanceDB data into LMDB recorded, for
    /// `doctor`: `None` on LanceDB, and for a store with no LanceDB table.
    /// Reads only.
    pub async fn storage_migration(&self) -> Result<Option<crate::index::StorageMigration>> {
        self.index
            .storage_migration()
            .await
            .map_err(StorageError::index("storage migration"))
    }

    /// Return the count of memories without loading data.
    /// Count memories grouped by type in one single-column index scan.
    ///
    /// See `LanceIndex::count_by_type`. Cheaper than deriving the histogram
    /// from [`Self::list_summary`], which decodes six columns this does not
    /// need.
    pub async fn count_by_type(&self) -> Result<HashMap<MemoryType, usize>> {
        self.index
            .count_by_type()
            .await
            .map_err(StorageError::index("count_by_type"))
    }

    pub async fn count(&self) -> Result<usize> {
        self.index
            .count()
            .await
            .map_err(StorageError::index("count"))
    }
}
