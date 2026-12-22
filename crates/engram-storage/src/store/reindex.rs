//! Schema migration and the index rebuild from the memory files.

use super::*;

impl MemoryStore {
    /// Rebuild the LanceDB metadata index from memory files on disk.
    ///
    /// Clears and rebuilds only the memories (metadata) table. Existing
    /// embedding vectors in the chunks table are preserved — chunks are
    /// keyed by `memory_id`, so a metadata rebuild does not invalidate
    /// them. Chunk rows whose `memory_id` no longer corresponds to a file
    /// on disk are deleted, keeping the chunks table consistent. Callers
    /// that intend to re-embed everything (and only those) should follow
    /// up with [`Self::clear_chunks`].
    ///
    /// **Shared-ID guard:** when [`Self::checkout_conflict`] detects that a
    /// different, still-existing checkout owns this project ID (two clones
    /// of the same git remote share one index but have separate
    /// `.engramdb/memories/` trees), the rebuild degrades to a
    /// non-destructive, upsert-only pass: the table is not cleared and
    /// orphan chunks are not pruned, so the other checkout's rows and
    /// vectors survive. Index rows have no per-checkout ownership column,
    /// so a clear here would be unrecoverable data loss for the other clone.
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
    /// midway is restart-safe: the files are never modified, the table is
    /// emptied by one overwrite commit and refilled by upserts, and the
    /// index state is stamped last. An aborted run leaves a table with some rows
    /// missing and the old stamp, so the next open migrates again; an aborted
    /// plain `reindex` leaves rows missing until the next `reindex` (the
    /// staleness check reports the count mismatch meanwhile).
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
        if let Err(e) = async_fs::metadata(&manifest_path).await {
            if e.kind() == std::io::ErrorKind::NotFound {
                return Err(StorageError::Io(e));
            }
        }
        let path = self.index_state_path()?;
        // A count that fails counts as rows: the committed fields are then
        // used only when they exist, as before this file existed.
        let (state, _) =
            crate::index_state::seed(&path, &self.project_dir, &self.project_id, || async {
                if self.index.count().await.map_or(true, |n| n > 0) {
                    return true;
                }
                // A store last opened by 0.9: the index was created by this
                // open and its rows are rebuilt below, but its vectors came
                // from the LanceDB tables, and the manifest names the model
                // that made them.
                #[cfg(feature = "store-lmdb")]
                {
                    crate::backend::lance::memories::LanceIndex::table_has_rows(
                        &path.with_file_name("lancedb"),
                    )
                    .await
                }
                #[cfg(not(feature = "store-lmdb"))]
                {
                    false
                }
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
            return Ok(());
        }

        // Stale by the unlocked read. Take the write lock ONCE for the whole
        // migration and look again: several processes opening a stale store
        // at the same moment (every session's hooks after an upgrade) all
        // pass the check above, and without the re-check each rebuilt the
        // table in turn — while the lock was released between the column
        // add, the rebuild and the stamp, so another writer could land
        // between any two of them.
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;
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
        // would destroy the vectors the rebuild exists to preserve — so any new
        // column there is added in place, as all-nulls (= "provenance
        // unknown" = re-embed when asked). Done HERE rather than at store open
        // because it commits a Lance `Merge`, which conflicts with any
        // concurrent write: unlocked at open, a parallel MCP session writing
        // chunks would fail the loser's `MemoryStore::open` and break an
        // ordinary read command.
        self.index
            .add_missing_chunk_columns()
            .await
            .map_err(StorageError::index("chunks-table column add"))?;

        // `force_schema_reset`: a schema migration must recreate the memories
        // table with the current columns. The default (upsert-only) reindex path
        // taken under a foreign checkout can't add columns and would fail on a
        // schema mismatch, so migration forces the table rebuild even then.
        // `reindex_locked`, not `reindex_with`: the lock is already held and
        // is not reentrant.
        self.reindex_locked(true, false).await?;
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
        crate::index_state::save(&path, &state).await?;
        // Only now: a rebuild cut short before the stamp is still owed.
        self.index
            .schema_rebuilt()
            .await
            .map_err(StorageError::index("index rebuild record"))?;
        Ok(())
    }

    pub async fn reindex(&self) -> Result<usize> {
        Ok(self.reindex_with(false, false).await?.indexed)
    }

    /// [`Self::reindex`] with the full counts — including the files that did
    /// not parse, which a surface must report.
    pub async fn reindex_counted(&self) -> Result<ReindexCounts> {
        self.reindex_with(false, false).await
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
        self.reindex_with(false, safe).await
    }

    /// Adds the rows of the memories whose file is new here or was edited
    /// since its row was written, and removes nothing: what an older process
    /// wrote after the upgrade, found by an ordinary open (a hook's too).
    /// Returns how many rows it wrote.
    ///
    /// Unlike a reindex it deletes no row, vector, edge or file, renames no
    /// file and runs no external-change scan, so it cannot take a file it
    /// does not see (another clone's, another branch's, one that does not
    /// parse) for a deleted memory. A row stays when it is newer than the
    /// file: another clone that shares the index may have the newer one. With
    /// sync on, so does the row of a file that differs from the op log: the
    /// next scan finds a local edit by that row, and sends it. Declared: the
    /// row of a memory an older process deleted stays until `reindex` (a
    /// query leaves out a memory with no file).
    #[cfg(feature = "store-lmdb")]
    pub(super) async fn index_new_files(&self) -> Result<usize> {
        #[cfg(test)]
        ADDITIVE_PASSES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;
        let mut shared = self
            .scan_dir(&paths::memories_dir(&self.project_dir), Tidy::No)
            .await?;
        let mut personal = self
            .scan_dir(&paths::personal_memories_dir(&self.project_id)?, Tidy::No)
            .await?;
        drop_shadowed(&mut shared, &mut personal);

        let digests: HashMap<String, String> = self
            .index
            .list_digests()
            .await
            .map_err(StorageError::index("list_digests"))?
            .into_iter()
            .filter_map(|row| Some((row.memory_id, row.content_sha256?)))
            .collect();
        let mut differ: Vec<String> = Vec::new();
        for side in [&mut shared, &mut personal] {
            side.owned
                .retain(|(id, _, digest)| digests.get(id) != Some(&digest.sha256));
            differ.extend(side.owned.iter().map(|(id, _, _)| id.clone()));
        }
        let rows: HashMap<String, DateTime<Utc>> = self
            .index
            .snapshot_entries(&differ)
            .await
            .map_err(StorageError::index("snapshot"))?
            .into_iter()
            .map(|row| (row.id, row.updated_at))
            .collect();
        for side in [&mut shared, &mut personal] {
            side.owned
                .retain(|(id, memory, _)| rows.get(id).is_none_or(|row| memory.updated_at >= *row));
        }
        if let Some(sync) = &self.sync {
            sync.with_fold(|cache| {
                let state = cache.state();
                for side in [&mut shared, &mut personal] {
                    let mut keep = Vec::with_capacity(side.owned.len());
                    for file in side.owned.drain(..) {
                        let live = state.memories.get(&file.0).is_some_and(|m| m.exists())
                            && !state.deleted.contains_key(&file.0);
                        if !live || crate::oplog::convert::write_ops(state, &file.1)?.is_empty() {
                            keep.push(file);
                        }
                    }
                    side.owned = keep;
                }
                Ok(())
            })?;
        }
        if shared.owned.is_empty() && personal.owned.is_empty() {
            return Ok(0);
        }

        let chunk_ids: HashSet<String> = self
            .index
            .list_chunk_memory_ids()
            .await
            .map_err(StorageError::index("list_chunk_memory_ids"))?
            .into_iter()
            .collect();
        let mut ids = Vec::new();
        let mut edges = Vec::new();
        for (side, visibility) in [
            (&shared, Visibility::Shared),
            (&personal, Visibility::Personal),
        ] {
            self.write_dir(
                &side.owned,
                visibility,
                &chunk_ids,
                &mut ids,
                &HashMap::new(),
                &mut edges,
            )
            .await?;
        }
        self.index
            .edges_replace_owned(&ids, &edges)
            .await
            .map_err(StorageError::index("edges write"))?;
        self.update_manifest_stats().await?;
        Ok(ids.len())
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
    /// `force_schema_reset` controls the foreign-checkout case: normally
    /// (`false`) a store whose project ID is shared with another live checkout
    /// runs a non-destructive, upsert-only rebuild so the other checkout's rows
    /// survive. A schema migration passes `true`: the memories table must be
    /// recreated with the current column set (upsert-only can't add columns and
    /// would fail on a schema mismatch), so the table is rebuilt from this
    /// checkout's files even under a conflict. A migration never removes what
    /// it cannot derive: a memory with no file here may be another clone's,
    /// even in the registered checkout, which sees no conflict (ST-1). No
    /// vector is pruned, and on LMDB, whose rows carry no column set, no row
    /// is cleared either. An explicit reindex prunes.
    ///
    /// `incremental` skips rewriting a row whose file still hashes to the
    /// digest that row records. It implies upsert-only mode — clearing the
    /// table would destroy precisely the rows it is about to decide to keep —
    /// so deletions are reconciled explicitly instead, by removing rows for ids
    /// no longer present on disk.
    ///
    /// **The lock only excludes other EngramDB processes.** A `git checkout` or
    /// a hand edit landing between the hash in phase 3 and the upsert in phase 5
    /// stamps a digest for bytes that are no longer on disk — which is exactly
    /// the class of writer this feature exists to notice. It is self-correcting
    /// (the next `doctor` or staleness check reports the drift) but it is not
    /// excluded, and cannot be with an advisory lock.
    async fn reindex_with(
        &self,
        force_schema_reset: bool,
        incremental: bool,
    ) -> Result<ReindexCounts> {
        // With sync on, external edits become ops first (§6.6): the rebuild
        // below makes every row match its file, after which the scan could
        // no longer tell an edited file from one EngramDB wrote.
        if self.sync.is_some() {
            if let Err(e) = self.scan_external().await {
                tracing::warn!("external-change scan before reindex failed: {e}");
            }
        }
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;
        self.reindex_locked(force_schema_reset, incremental).await
    }

    /// [`Self::reindex_with`] for a caller that already holds the project
    /// write lock (the schema migration). Nothing in here may acquire it:
    /// `flock` on a fresh descriptor blocks in the same process too.
    async fn reindex_locked(
        &self,
        force_schema_reset: bool,
        incremental: bool,
    ) -> Result<ReindexCounts> {
        // What each row was built from, read before any file is touched. Empty
        // in full-rebuild mode, which makes every file a miss and every row a
        // rewrite — the same work the unconditional path always did.
        // Two views of the same read, and they must stay separate.
        //
        // `recorded` drives the skip and holds only rows that HAVE a digest —
        // a row without one records nothing about its file and can never
        // match. `existing_ids` drives the deletion reconciliation and holds
        // EVERY row: deriving deletions from `recorded` instead would leave a
        // digest-less row whose file is gone in the index permanently, since
        // it is absent from the map that decides what to remove.
        let (recorded, existing_ids): (HashMap<String, RowIdentity>, Vec<String>) = if incremental {
            let rows = self
                .index
                .list_digests()
                .await
                .map_err(StorageError::index("list_digests"))?;
            let ids = rows.iter().map(|r| r.memory_id.clone()).collect();
            let map = rows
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
                .collect();
            (map, ids)
        } else {
            (HashMap::new(), Vec::new())
        };

        // Parse everything BEFORE touching the table: the files that do not
        // parse decide which existing rows must survive the rebuild.
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;
        let mut shared = self.scan_dir(&shared_dir, Tidy::Yes).await?;
        let mut personal = self.scan_dir(&personal_dir, Tidy::Yes).await?;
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
        let shadowed = drop_shadowed(&mut shared, &mut personal);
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
        let keep_rows = force_schema_reset && cfg!(feature = "store-lmdb");
        let will_clear =
            !incremental && !keep_rows && (foreign_checkout.is_none() || force_schema_reset);
        let existing_kept: Vec<String> = if kept_ids.is_empty() {
            Vec::new()
        } else {
            let all: std::collections::HashSet<String> = self
                .index
                .list_ids()
                .await
                .map_err(StorageError::index("list_ids"))?
                .into_iter()
                .collect();
            kept_ids
                .iter()
                .filter(|id| all.contains(*id))
                .cloned()
                .collect()
        };
        for u in &mut unparseable {
            u.preserved = u.id.as_ref().is_some_and(|id| existing_kept.contains(id));
        }
        let kept_rows = if will_clear {
            self.index
                .snapshot_rows(&existing_kept)
                .await
                .map_err(StorageError::index("snapshot"))?
        } else {
            Vec::new()
        };
        // Their edges cannot be re-derived either; keep the rows they own.
        // A failed read is fatal, before anything is cleared: the rebuild
        // below overwrites the whole table, so carrying on would delete the
        // rows these files own until each is fixed and reindexed again.
        let kept_edges: Vec<crate::index::edges::EdgeRow> = if existing_kept.is_empty() {
            Vec::new()
        } else {
            let owners: std::collections::HashSet<&str> =
                existing_kept.iter().map(String::as_str).collect();
            self.index
                .edges_load_all()
                .await
                .map_err(StorageError::index(
                    "edges read for the unparseable memories (their rows would be lost by \
                     the rebuild; reindex refused)",
                ))?
                .into_iter()
                .filter(|r| owners.contains(r.owner_id.as_str()))
                .collect()
        };
        let kept_ids = existing_kept;
        let mut cleared = false;
        if incremental {
            // No clear: the surviving rows ARE the result. Deletions are
            // reconciled after the dir passes below.
        } else if keep_rows {
            // Every row this checkout has a file for is written over below.
        } else if let Some(other) = &foreign_checkout {
            if force_schema_reset {
                // Order matters in the shared-table case: the OTHER checkout's
                // rows rebuild on its next open only if it hasn't migrated yet
                // (its manifest is per-checkout, so its own migration re-runs
                // this clear+rebuild). A checkout that already migrated won't
                // migrate again, so THIS clear leaves it unindexed until it
                // runs `engramdb reindex` — say so instead of promising a
                // self-heal that only holds for the first migrator.
                tracing::warn!(
                    "Project ID is shared with another checkout at {} — migrating the \
                     shared memories table to the current schema; that checkout's vectors \
                     are preserved, and its index rows rebuild on its next open (or via \
                     `engramdb reindex` there if it already migrated)",
                    other.display()
                );
                self.index
                    .clear_memories()
                    .await
                    .map_err(StorageError::index("clear"))?;
                cleared = true;
            } else {
                tracing::warn!(
                    "Project ID is shared with another checkout at {} — running a \
                     non-destructive (upsert-only) reindex; index rows and vectors \
                     belonging to the other checkout are preserved",
                    other.display()
                );
            }
        } else {
            // Clear only the metadata table — never the vectors. Dropping the
            // chunks table here would silently destroy all embeddings whenever
            // no provider is available to rebuild them afterwards.
            self.index
                .clear_memories()
                .await
                .map_err(StorageError::index("clear"))?;
            cleared = true;
        }

        debug_assert_eq!(
            cleared, will_clear,
            "snapshot taken iff the table is cleared"
        );
        let mut indexed_ids = Vec::new();

        // The set of memories that currently have embedding chunks. Gathered
        // once, up front (the chunks table is untouched by the metadata
        // rebuild), and used both to stamp each rebuilt row's `has_embedding`
        // flag (R3) and to prune orphan chunks below.
        let chunk_ids: std::collections::HashSet<String> = self
            .index
            .list_chunk_memory_ids()
            .await
            .map_err(StorageError::index("list_chunk_memory_ids"))?
            .into_iter()
            .collect();

        let mut skipped = 0;
        let mut edges: Vec<crate::index::edges::EdgeRow> = Vec::new();

        skipped += self
            .write_dir(
                &shared.owned,
                Visibility::Shared,
                &chunk_ids,
                &mut indexed_ids,
                &recorded,
                &mut edges,
            )
            .await?;
        skipped += self
            .write_dir(
                &personal.owned,
                Visibility::Personal,
                &chunk_ids,
                &mut indexed_ids,
                &recorded,
                &mut edges,
            )
            .await?;

        // Carry the unparseable files' rows across the clear, and count them
        // as indexed so neither the deletion reconciliation nor the orphan
        // prune below takes their row or their vectors.
        if !kept_rows.is_empty() {
            let (_, lost) = self
                .index
                .restore_rows(kept_rows)
                .await
                .map_err(StorageError::index("restore of unparseable rows"))?;
            if lost > 0 {
                tracing::warn!(
                    "{lost} unparseable memory row(s) could not be carried across this schema \
                     change; they reappear once their files are fixed and reindexed"
                );
            }
        }
        indexed_ids.extend(kept_ids.iter().cloned());
        edges.extend(kept_edges);

        // Reconcile deletions. The unconditional path gets this free by
        // clearing the table first; the incremental path never clears, so a row
        // whose file is gone would survive forever and keep answering queries
        // with a memory that no longer exists.
        //
        // Skipped under a checkout conflict for the same reason the orphan
        // prune is: the other clone's files are not visible here, so all of its
        // rows would look deleted.
        if incremental && foreign_checkout.is_none() {
            let on_disk: std::collections::HashSet<&str> =
                indexed_ids.iter().map(|s| s.as_str()).collect();
            let removed: Vec<String> = existing_ids
                .iter()
                .filter(|id| !on_disk.contains(id.as_str()))
                .cloned()
                .collect();
            if !removed.is_empty() {
                self.index
                    .delete_batch(&removed)
                    .await
                    .map_err(StorageError::index("delete_batch"))?;
            }
        }

        // Prune chunks for memories that no longer exist on disk, so the
        // preserved chunks table stays consistent with the rebuilt index.
        // Skipped under a checkout conflict: the other clone's memory files
        // are not visible from here, so its chunk rows would all look like
        // orphans and be deleted. Skipped by a migration too (see above).
        if foreign_checkout.is_none() && !force_schema_reset {
            let indexed_set: std::collections::HashSet<&str> =
                indexed_ids.iter().map(|s| s.as_str()).collect();
            let orphans: Vec<String> = chunk_ids
                .iter()
                .filter(|id| !indexed_set.contains(id.as_str()))
                .cloned()
                .collect();
            // One IN-list delete commit for all orphans, not one per ID.
            self.index
                .delete_chunks_batch(&orphans)
                .await
                .map_err(StorageError::index("delete_chunks"))?;
        }

        // The derived edges table (schema 0.9.0). Rebuilt whole in one commit
        // unless another checkout shares this index: its files are invisible
        // here, so its memories' rows would all look deleted — replace only
        // the rows this checkout's memories own, like the upsert-only rows
        // above. That same per-owner path is also correct for an incremental
        // pass, whose removed ids were reconciled above; their rows go too.
        let edge_result = if foreign_checkout.is_none() && !keep_rows {
            self.index.edges_rebuild(&edges).await
        } else {
            self.index.edges_replace_owned(&indexed_ids, &edges).await
        };
        edge_result.map_err(StorageError::index("edges rebuild"))?;

        // A full pass rebuilt every row from the files: a rebuild the index
        // owed (`rebuild_pending` on LMDB) is done. Not with another checkout
        // sharing the index, whose rows this pass cannot see.
        if !incremental && foreign_checkout.is_none() {
            self.index
                .schema_rebuilt()
                .await
                .map_err(StorageError::index("index rebuild record"))?;
        }

        // Update manifest stats
        self.update_manifest_stats().await?;

        Ok(ReindexCounts {
            indexed: indexed_ids.len(),
            skipped,
            unparseable,
            shadowed,
            renamed,
        })
    }
}

/// Leaves out of `shared` and `personal` the older file of a memory that has
/// one in both, and returns those files (`ReindexCounts::shadowed`).
fn drop_shadowed(shared: &mut ScannedDir, personal: &mut ScannedDir) -> Vec<(String, PathBuf)> {
    let mut shadowed: Vec<(String, PathBuf)> = Vec::new();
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
    for (side, dropped) in [(shared, drop_shared), (personal, drop_personal)] {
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
    shadowed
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
