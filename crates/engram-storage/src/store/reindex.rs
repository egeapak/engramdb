//! Schema migration and the index rebuild from the memory files.

use super::*;
use crate::backend::lmdb::rebuild::{Keep, Rebuild};

/// What a reindex is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    /// Derives every row, and removes the rows of deleted memories.
    Full,
    /// [`Pass::Full`], leaving a row whose file still hashes to the digest
    /// it records.
    Incremental,
    /// The index is behind (its layout, a stamp): derives every row and
    /// removes none, since another checkout's memories have no file here.
    Migrate,
    /// Adds this checkout's memories (`store::checkouts`): removes none, and
    /// leaves the row of one that another checkout derived.
    Adopt,
}

/// The error that says `path` does not exist; `None` for anything else.
async fn missing(path: &Path) -> Option<std::io::Error> {
    let e = async_fs::metadata(path).await.err()?;
    (e.kind() == std::io::ErrorKind::NotFound).then_some(e)
}

impl MemoryStore {
    /// Rebuild the metadata index from memory files on disk.
    ///
    /// Rebuilds the memories (metadata) table, in one transaction with the
    /// edges and the orphan vectors. Existing embedding vectors in the
    /// chunks table are preserved — chunks are keyed by `memory_id`, so a
    /// metadata rebuild does not invalidate them. Chunk rows whose `memory_id` no longer corresponds to a file
    /// on disk are deleted, keeping the chunks table consistent. Callers
    /// that intend to re-embed everything (and only those) should follow
    /// up with [`Self::clear_chunks`].
    ///
    /// **Shared ids:** two clones of one git remote share one index but have
    /// separate `.engramdb/memories/` trees; what a pass may remove then is
    /// in `store::checkouts`. When [`Self::checkout_conflict`] names another
    /// registered checkout, an explicit pass removes nothing.
    ///
    /// Migrate the on-disk index schema when this machine's index state records an older
    /// [`manifest::CURRENT_SCHEMA_VERSION`].
    ///
    /// The migration is a plain **reindex**: the memories table is rebuilt from
    /// the authoritative `.md` files (populating new columns like `decay` and
    /// `has_embedding`) while the chunks/vectors table is preserved untouched —
    /// so it takes seconds and never re-embeds. Idempotent: a store already at
    /// the current version is a no-op, and a second open after a successful
    /// migration does nothing. Callers MUST NOT hold the write lock: a stale
    /// store takes it once, re-checks the manifest under it (so concurrent
    /// opens migrate once), and holds it across the column add, the rebuild
    /// and the stamp. Migration failures propagate so a broken store is loud
    /// rather than silently half-migrated.
    ///
    /// **Cancellation.** A migration (or any reindex) whose task is aborted
    /// midway is restart-safe: the index is written in one transaction
    /// ([`Rebuild`]), so an aborted run leaves the old one, and the index
    /// state is stamped last, so the next open migrates again.
    ///
    /// The stamps are read from this machine's index state
    /// ([`crate::index_state`]), seeded on the first writable open with this
    /// binary from the committed manifest's old fields when the memories
    /// table already holds rows (see [`crate::index_state::seed`]). A pulled
    /// `manifest.toml` no longer decides anything (ST-2).
    pub(super) async fn migrate_schema_if_needed(&self) -> Result<()> {
        // A directory with no `manifest.toml` is not a store `init` finished:
        // the open fails, as it did when the stamps were read from that file
        // (an unparseable one, a merge conflict, no longer blocks the store).
        let manifest_path = paths::project_dir(&self.project_dir).join("manifest.toml");
        if missing(&manifest_path).await.is_some() {
            // Or not finished yet: another open is creating the store (the
            // global and group stores are created on first use) and holds the
            // write lock until it is whole. Look again when it is done.
            drop(self.write_lock().await?);
            if let Some(e) = missing(&manifest_path).await {
                return Err(StorageError::Io(e));
            }
        }
        let path = self.index_state_path()?;
        // A count that fails counts as rows: the committed fields are then
        // used only when they exist, as before this file existed.
        let (state, _) =
            crate::index_state::seed(&path, &self.project_dir, &self.project_id, || async {
                self.index.count().await.map_or(true, |n| n > 0)
            })
            .await?;
        // Migrate only when the store is genuinely behind: a version at or ahead
        // of current (a newer binary's store) is left untouched.
        // Second, independent axis: the `keyword_stems` column can be present
        // and well-formed while its contents were produced by a different
        // stemmer or stoplist. Those stems no longer match query terms, so the
        // keyword signal silently degrades — regenerate them.
        let normalizer_stale = manifest::normalizer_is_stale(state.normalizer.as_deref());
        // The stamps can still be wrong about the table (a state seeded from
        // a manifest a teammate committed, an older binary sharing the data
        // dir): a table missing a column this binary writes is rebuilt
        // whatever they say. Free here (read at open).
        let columns_missing = self.index.memories_schema_was_behind();
        if !needs_rebuild(
            Some(&state.schema_version),
            normalizer_stale,
            columns_missing,
        ) {
            self.settle_checkout(&state).await;
            self.copy_import_stamp(&state).await;
            return Ok(());
        }

        // Stale by the unlocked read. Take the write lock ONCE for the whole
        // migration and look again: several processes opening a stale store
        // at the same moment (every session's hooks after an upgrade) all
        // pass the check above, and without the re-check each rebuilt the
        // table in turn — while the lock was released between the column
        // add, the rebuild and the stamp, so another writer could land
        // between any two of them.
        let _lock = self.write_lock().await?;
        let (_, state) = self.index_state_for_update().await?;
        let stored = state.schema_version.clone();
        let stored_normalizer = state.normalizer.clone();
        let normalizer_stale = manifest::normalizer_is_stale(stored_normalizer.as_deref());
        let columns_missing = self
            .index
            .memories_schema_is_behind()
            .await
            .map_err(StorageError::index("memories-table schema read"))?;
        if !needs_rebuild(Some(&stored), normalizer_stale, columns_missing) {
            // Another open rebuilt it while this one waited for the lock:
            // forget what this handle read at its open, or its
            // `schema_state` says "behind" for as long as it lives. The
            // record itself was just read as clear (`columns_missing`
            // includes it), so only the handle's flag changes.
            if !columns_missing {
                self.index.forget_opened_behind();
            }
            drop(_lock);
            self.settle_checkout(&state).await;
            return Ok(());
        }
        #[cfg(test)]
        MIGRATION_REBUILDS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        tracing::info!(
            "Migrating EngramDB store (schema {} -> {}, normalizer {} -> {}): rebuilding index \
             from memory files (vectors preserved, no re-embed)",
            stored,
            manifest::CURRENT_SCHEMA_VERSION,
            stored_normalizer.as_deref().unwrap_or("<none>"),
            engram_types::NORMALIZER_STAMP
        );
        // The chunks table has no `.md` files to rebuild from — recreating it
        // would destroy the vectors the rebuild exists to preserve. On LMDB
        // its layout already holds every field and a layout change ships a
        // migration step, so this call is a no-op kept for the index API.
        self.index
            .add_missing_chunk_columns()
            .await
            .map_err(StorageError::index("chunks-table column add"))?;

        // `reindex_locked`, not `reindex_with`: the lock is already held and
        // is not reentrant.
        self.reindex_locked(Pass::Migrate).await?;
        // reindex's `update_manifest_stats` rewrote the stats but kept the old
        // `schema_version`; stamp the new one now that the rebuild succeeded
        // (mirrors how the embedding fingerprint is stamped only on success).
        // Still under the same lock: a load-modify-save racing every mutating
        // op's `update_manifest_stats`.
        let (path, mut state) = self.index_state_for_update().await?;
        // Never stamp a newer binary's store back down (see
        // `manifest::schema_version_is_ahead`).
        if !manifest::schema_version_is_ahead(&state.schema_version) {
            state.schema_version = manifest::CURRENT_SCHEMA_VERSION.to_string();
        }
        // Stamped together and only on success: the rebuild that refreshed the
        // columns is the same one that regenerated the stems, so recording one
        // without the other would leave the store claiming a state it is not in.
        // That holds over a newer normalizer's stamp too: this rebuild (for a
        // schema behind or a missing column, never for a newer normalizer)
        // regenerated the stems with this binary's normalizer. The newer
        // binary then rebuilds once, and this one does not rebuild back.
        state.normalizer = Some(engram_types::NORMALIZER_STAMP.to_string());
        state.lance_import = self.index.import_stamp_at_open().map(str::to_owned);
        crate::index_state::save(&path, &state).await?;
        self.note_checkouts(&state);
        // Only now: a rebuild cut short before the stamp is still owed.
        self.index
            .schema_rebuilt()
            .await
            .map_err(StorageError::index("index rebuild record"))?;
        // A store that skipped 0.11 is rebuilt here from its files: say
        // what it lost (plan D6), at the first such rebuild only (a marker
        // in the index meta). `doctor` keeps saying it.
        if !self.legacy_warned().await {
            let legacy = self.legacy_lance_unsized().await;
            if let Some(message) = self.legacy_lost_data_message(&legacy).await {
                tracing::warn!("{message}");
                if let Err(e) = self.mark_legacy_warned().await {
                    tracing::warn!("engramdb: could not record the warning above: {e}");
                }
            }
        }
        Ok(())
    }

    /// Keeps [`crate::index_state::IndexState::lance_import`] equal to the
    /// index's own record. That one going away means `db/` was deleted, the
    /// conversations and telemetry 0.11 imported with it, so the copy must
    /// not outlive it. Best effort, warned.
    async fn copy_import_stamp(&self, state: &crate::index_state::IndexState) {
        let stamp = self.index.import_stamp_at_open();
        if state.lance_import.as_deref() == stamp {
            return;
        }
        let saved = async {
            let _lock = self.write_lock().await?;
            let (path, mut state) = self.index_state_for_update().await?;
            state.lance_import = stamp.map(str::to_owned);
            crate::index_state::save(&path, &state).await
        };
        if let Err(e) = saved.await {
            tracing::warn!("could not copy the LanceDB import record: {e}");
        }
    }

    /// Moves a damaged index file aside (LM-2) and leaves a new, empty index
    /// that owes a rebuild, which the next writable open does from the
    /// memory files. `err` is the error that found the damage
    /// ([`StorageError::is_index_damaged`]). Returns where the old file is;
    /// `None` when `err` is not such an error or the file was replaced since.
    ///
    /// Only the derived index (`db/index/`): rows, relations and vectors.
    /// The conversations and telemetry beside it are never touched, and 0.11's
    /// record that it imported them is put back, because it is still true.
    /// The caller drops every handle on the store first; any other process
    /// that has the index open makes this refuse.
    pub async fn rebuild_damaged_index(
        project_id: &str,
        err: &(dyn std::error::Error + Send + Sync + 'static),
    ) -> Result<Option<PathBuf>> {
        let Some(found) = crate::error::find_damaged_index(err) else {
            return Ok(None);
        };
        let store_dir = paths::store_data_dir(project_id)?;
        let db_dir = crate::backend::index_dir(&store_dir.join("lancedb"));
        let _lock = write_lock::acquire_write_lock(project_id).await?;
        // A canonical path: it names the store the error is about.
        let theirs = found.file.parent().and_then(Path::parent);
        if theirs != std::fs::canonicalize(&db_dir).ok().as_deref() {
            return Ok(None);
        }
        Self::replace_index(&store_dir, db_dir, found).await
    }

    /// [`Self::rebuild_damaged_index`] for an index that no process can open
    /// (`engramdb reindex --discard-index`): LMDB has no page checksums, so a
    /// file whose pages hold random bytes can end the process (`SIGBUS`, an
    /// abort) before any error names the damage. Nothing in the file is
    /// read. `None` when the store has no index file.
    pub async fn discard_index(project_id: &str) -> Result<Option<PathBuf>> {
        let store_dir = paths::store_data_dir(project_id)?;
        let db_dir = crate::backend::index_dir(&store_dir.join("lancedb"));
        // Before the lock, which makes the data directory: a store without
        // one has no index, and looking for it must leave nothing behind.
        if !db_dir.try_exists()? {
            return Ok(None);
        }
        let _lock = write_lock::acquire_write_lock(project_id).await?;
        let Some(found) = crate::backend::lmdb::env::FoundDamaged::unread_index(&db_dir)? else {
            return Ok(None);
        };
        Self::replace_index(&store_dir, db_dir, found).await
    }

    /// Moves the index file `found` aside and makes an empty index that owes
    /// a rebuild. The caller holds the write lock.
    async fn replace_index(
        store_dir: &Path,
        db_dir: PathBuf,
        found: crate::backend::lmdb::env::FoundDamaged,
    ) -> Result<Option<PathBuf>> {
        let stamp = crate::index_state::load(&store_dir.join(paths::INDEX_STATE_FILE))
            .await
            .ok()
            .flatten()
            .and_then(|state| state.lance_import);
        tokio::task::spawn_blocking(move || -> Result<Option<PathBuf>> {
            let aside = crate::backend::lmdb::env::set_damaged_aside(&found)?;
            if aside.is_some() {
                MemoryIndex::create_owing_rebuild(&db_dir, stamp.as_deref())
                    .map_err(StorageError::index("index repair"))?;
            }
            Ok(aside)
        })
        .await
        .map_err(|e| StorageError::Validation(format!("index repair: {e}")))?
    }

    pub async fn reindex(&self) -> Result<usize> {
        Ok(self.reindex_with(false).await?.indexed)
    }

    /// [`Self::reindex`] with the full counts — including the files that did
    /// not parse, which a surface must report.
    pub async fn reindex_counted(&self) -> Result<ReindexCounts> {
        self.reindex_with(false).await
    }

    /// Rebuild only the rows whose file has changed since it was indexed.
    ///
    /// Every file is still enumerated, read, hashed and deduplicated — the skip
    /// removes the *parse*, the stem derivation and the row write, not the I/O,
    /// because deciding whether a file changed requires reading it. That bounds
    /// the possible win; see `docs/contributors/architecture.md`.
    ///
    /// Falls back to a full rebuild, by design, when the index state says this
    /// store's rows were not derived by this binary — a schema version or
    /// normalizer stamp behind the current one means the *derivation* changed
    /// even where the bytes did not, and an unchanged file is then exactly the
    /// case that needs rebuilding. The returned `skipped` is zero on that path.
    pub async fn reindex_incremental(&self) -> Result<ReindexCounts> {
        let safe = self.incremental_is_safe().await;
        self.reindex_with(safe).await
    }

    /// Whether row-level skipping may be trusted for this store.
    ///
    /// Both stamps must match this binary. `migrate_schema_if_needed` normally
    /// guarantees that on open, but the check is repeated here rather than
    /// assumed: it is what makes "the bytes are unchanged" imply "the row is
    /// correct", and that implication is the whole basis of the skip.
    async fn incremental_is_safe(&self) -> bool {
        let Some(state) = self.index_state().await else {
            // No index state means no derivation stamp to trust.
            return false;
        };
        let schema_current = state.schema_version == manifest::CURRENT_SCHEMA_VERSION;
        let normalizer_current =
            state.normalizer.as_deref() == Some(engram_types::NORMALIZER_STAMP);
        if !schema_current || !normalizer_current {
            tracing::info!(
                "incremental reindex not applicable (schema {}, normalizer {:?}); \
                 rebuilding every row",
                state.schema_version,
                state.normalizer
            );
        }
        schema_current && normalizer_current
    }

    /// Rebuild the memories table from the on-disk `.md` files, preserving
    /// vectors.
    ///
    /// `incremental` skips rewriting a row whose file still hashes to the
    /// digest that row records, and removes the rows whose file is gone.
    ///
    /// **The lock only excludes other EngramDB processes.** A `git checkout` or
    /// a hand edit landing between the hash in phase 3 and the upsert in phase 5
    /// stamps a digest for bytes that are no longer on disk — which is exactly
    /// the class of writer this feature exists to notice. It is self-correcting
    /// (the next `doctor` or staleness check reports the drift) but it is not
    /// excluded, and cannot be with an advisory lock.
    async fn reindex_with(&self, incremental: bool) -> Result<ReindexCounts> {
        // With sync on, external edits become ops first (§6.6): the rebuild
        // below makes every row match its file, after which the scan could
        // no longer tell an edited file from one EngramDB wrote.
        if self.sync.is_some() {
            if let Err(e) = self.scan_external().await {
                tracing::warn!("external-change scan before reindex failed: {e}");
            }
        }
        let _lock = self.write_lock().await?;
        let pass = if incremental {
            Pass::Incremental
        } else {
            Pass::Full
        };
        self.reindex_locked(pass).await
    }

    /// [`Self::reindex_with`] for a caller that already holds the project
    /// write lock (the schema migration). Nothing in here may acquire it:
    /// `flock` on a fresh descriptor blocks in the same process too.
    pub(super) async fn reindex_locked(&self, pass: Pass) -> Result<ReindexCounts> {
        // What each row was built from, read before any file is touched. Empty
        // in full-rebuild mode, which makes every file a miss and every row a
        // rewrite — the same work the unconditional path always did. A row
        // without a digest records nothing about its file and never matches;
        // it is still removed when its file is gone, which the rebuild's
        // write decides from every row, not from this map.
        let recorded: HashMap<String, RowIdentity> = if pass == Pass::Incremental {
            self.index
                .list_digests()
                .await
                .map_err(StorageError::index("list_digests"))?
                .into_iter()
                .filter_map(|row| {
                    let sha = row.content_sha256?;
                    let len = row.content_len?;
                    Some((
                        row.memory_id,
                        RowIdentity {
                            sha256: sha,
                            len,
                            has_embedding: row.has_embedding,
                        },
                    ))
                })
                .collect()
        } else {
            HashMap::new()
        };

        // Parse everything first: the files that do not parse decide which
        // existing rows must survive the rebuild.
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;
        let mut shared = self.scan_dir(&shared_dir).await?;
        let mut personal = self.scan_dir(&personal_dir).await?;
        // An id with a file in BOTH directories is one memory: index the
        // winner, keep and report the loser (see `ReindexCounts::shadowed`).
        // Writing both rows let whichever directory was written last win the
        // row, whatever `get` said, and counted the memory twice.
        let mut renamed: Vec<(String, PathBuf)> = shared
            .renamed
            .drain(..)
            .chain(personal.renamed.drain(..))
            .collect();
        renamed.sort();
        let duplicates: Vec<DuplicateIdFile> = shared
            .duplicates
            .drain(..)
            .chain(personal.duplicates.drain(..))
            .collect();
        let mut shadowed: Vec<(String, PathBuf)> = Vec::new();
        {
            let personal_updated: HashMap<&str, chrono::DateTime<chrono::Utc>> = personal
                .owned
                .iter()
                .map(|(id, m, _)| (id.as_str(), m.updated_at))
                .collect();
            let mut drop_shared: HashSet<String> = HashSet::new();
            let mut drop_personal: HashSet<String> = HashSet::new();
            for (id, memory, _) in &shared.owned {
                let Some(personal_at) = personal_updated.get(id.as_str()) else {
                    continue;
                };
                match cross_dir_rule(Some(memory.updated_at), Some(*personal_at)) {
                    CrossDirWinner::Shared => drop_personal.insert(id.clone()),
                    CrossDirWinner::Personal => drop_shared.insert(id.clone()),
                };
            }
            drop(personal_updated);
            for (side, dropped) in [(&mut shared, drop_shared), (&mut personal, drop_personal)] {
                if dropped.is_empty() {
                    continue;
                }
                side.owned.retain(|(id, _, _)| !dropped.contains(id));
                for id in dropped {
                    let path = side.paths.remove(&id).unwrap_or_default();
                    tracing::warn!(
                        "memory {id} has a file in both the shared and the personal directory; \
                         {} is the older copy and is not indexed (it is left on disk — update \
                         or delete the memory to remove it)",
                        path.display()
                    );
                    shadowed.push((id, path));
                }
            }
            shadowed.sort();
        }
        let parsed_ids: std::collections::HashSet<&str> = shared
            .owned
            .iter()
            .chain(personal.owned.iter())
            .map(|(id, _, _)| id.as_str())
            .collect();
        let mut unparseable: Vec<UnparseableMemoryFile> = shared
            .unparseable
            .drain(..)
            .chain(personal.unparseable.drain(..))
            .collect();
        // An id a parseable file also claims is that file's (it wins, as a
        // duplicate would); only the rest are kept.
        let mut kept_ids: Vec<String> = unparseable
            .iter()
            .filter_map(|u| u.id.clone())
            .filter(|id| !parsed_ids.contains(id.as_str()))
            .collect();
        kept_ids.sort();
        kept_ids.dedup();
        drop(parsed_ids);

        let foreign_checkout = self.checkout_conflict().await;
        if let (Some(other), Pass::Full | Pass::Incremental) = (&foreign_checkout, pass) {
            tracing::warn!(
                "Project ID is shared with another checkout at {} — running a \
                 non-destructive (upsert-only) reindex; index rows and vectors \
                 belonging to the other checkout are preserved",
                other.display()
            );
        }
        // Rows this pass cannot derive are behind when the index is: their
        // checkouts must do it. (An explicit reindex can find the rebuild
        // owed too, when another process cleared the index meanwhile.)
        let owed = pass == Pass::Migrate
            || self
                .index
                .rebuild_pending()
                .await
                .map_err(StorageError::index("rebuild pending"))?;
        if owed {
            self.owe_other_checkouts().await?;
        }
        let existing: HashSet<String> = if kept_ids.is_empty() && pass != Pass::Adopt {
            HashSet::new()
        } else {
            self.index
                .list_ids()
                .await
                .map_err(StorageError::index("list_ids"))?
                .into_iter()
                .collect()
        };
        for u in &mut unparseable {
            u.preserved =
                u.id.as_ref()
                    .is_some_and(|id| existing.contains(id) && kept_ids.binary_search(id).is_ok());
        }

        // The set of memories that currently have embedding chunks (the
        // rebuild leaves the vectors of every memory it keeps), to stamp each
        // rebuilt row's `has_embedding` flag (R3).
        let chunk_ids: HashSet<String> = self
            .index
            .list_chunk_memory_ids()
            .await
            .map_err(StorageError::index("list_chunk_memory_ids"))?
            .into_iter()
            .collect();

        let mut indexed_ids = Vec::new();
        let mut rows = Vec::new();
        let mut edges = Vec::new();
        let mut skipped = 0;
        for (side, visibility) in [
            (&shared.owned, Visibility::Shared),
            (&personal.owned, Visibility::Personal),
        ] {
            skipped += Self::derive_rows(
                side,
                visibility,
                &chunk_ids,
                &mut indexed_ids,
                &recorded,
                &mut rows,
                &mut edges,
            );
        }
        let local: HashSet<String> = indexed_ids.iter().cloned().collect();
        // Counted as indexed: their rows stay.
        indexed_ids.extend(kept_ids.iter().filter(|id| existing.contains(*id)).cloned());

        // The unparseable files' rows, vectors and edges stay, and so do
        // those of the project's other checkouts: their files are not here,
        // so every memory of theirs would look deleted. The checkout that is
        // not the registered one removes nothing at all.
        let unparseable_ids: HashSet<String> = kept_ids.iter().cloned().collect();
        let keep = match pass {
            Pass::Migrate | Pass::Adopt => Keep::All,
            _ if foreign_checkout.is_some() => Keep::All,
            _ => {
                let (_, state) = self.index_state_for_update().await?;
                self.keep_for_reindex(&state, kept_ids).await?
            }
        };
        if pass == Pass::Adopt {
            let derived = self.derived_elsewhere().await?;
            rows.retain(|row: &IndexEntry| {
                !(existing.contains(&row.id) && derived.contains(&row.id))
            });
        }
        // Rows, tags, vectors and edges in one transaction: a reader sees the
        // old index or the new one, never an empty one (which also reads as
        // "no harvest pins"), and a kill leaves the old one whole.
        let lost_edges = self
            .index
            .rebuild(Rebuild {
                rows,
                local,
                edges,
                keep,
                unparseable: unparseable_ids,
                fresh: pass != Pass::Incremental,
            })
            .await
            .map_err(StorageError::index("rebuild"))?;
        if !lost_edges.is_empty() {
            tracing::warn!(
                "the relations of {} in the index did not read and were dropped: their files are \
                 in another checkout of this project, whose next command adds them again",
                lost_edges.join(", ")
            );
            // A kill before this leaves them to a reindex there.
            self.owe_other_checkouts().await?;
        }

        // Every row was derived again: a rebuild the index owed is done. (A
        // migration says so itself, after its stamp.)
        if pass == Pass::Full {
            self.index
                .schema_rebuilt()
                .await
                .map_err(StorageError::index("index rebuild record"))?;
        }
        self.checkout_is_current(pass == Pass::Full).await?;

        // Update manifest stats
        self.update_manifest_stats().await?;

        Ok(ReindexCounts {
            indexed: indexed_ids.len(),
            skipped,
            unparseable,
            shadowed,
            renamed,
            duplicates,
        })
    }
}

/// Whether a writable open must rebuild the memories table.
///
/// - A store a **newer** binary migrated (`stored` ahead of this binary's
///   version) is never rebuilt: rebuilding would recreate the table with
///   this binary's columns, and the newer binary would rebuild it back on
///   its next open (a column the newer binary dropped would loop forever).
///   A missing column this binary writes is warned about instead (its
///   writes may fail until it is upgraded), as is a normalizer difference.
/// - Otherwise: a stamp behind this binary's, a stale normalizer
///   ([`manifest::normalizer_is_stale`]: never a newer one), or a table
///   missing a column (stamps seeded from a committed `manifest.toml` a
///   teammate's binary wrote, or an older binary sharing the data dir).
pub(super) fn needs_rebuild(
    stored: Option<&str>,
    normalizer_stale: bool,
    columns_missing: bool,
) -> bool {
    match stored {
        Some(v) if manifest::schema_version_is_ahead(v) => {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if (normalizer_stale || columns_missing)
                && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
            {
                tracing::warn!(
                    "this store's index was built by a newer EngramDB (schema {v}, this binary \
                     {}){}; leaving it as it is — upgrade this engramdb",
                    manifest::CURRENT_SCHEMA_VERSION,
                    if columns_missing {
                        " and lacks a column this binary writes, so writes may fail"
                    } else {
                        ""
                    }
                );
            }
            false
        }
        Some(v) => !manifest::schema_version_is_current(v) || normalizer_stale || columns_missing,
        None => true,
    }
}

#[cfg(test)]
#[path = "damage_tests.rs"]
mod damage_tests;
