//! Writes: create, update and delete of memory files and their index rows.

use super::*;

impl MemoryStore {
    /// Append the ops for `posts` to the attached op log and return the
    /// memories to write, as the fold materializes them (so every replica
    /// writes the same file). No log: `None`, write `posts` as given.
    /// Called under the write lock, before any file of the write changes.
    ///
    /// When a post changes visibility, the files of the memories linked
    /// with it change too (suppression and mirrors); those are written here,
    /// after the ops are durable and before the posts' own files.
    async fn record_writes_locked(&self, posts: &[Memory]) -> Result<Option<Vec<Memory>>> {
        let Some(sync) = self.sync.clone() else {
            return Ok(None);
        };
        let posts = posts.to_vec();
        let recorded = tokio::task::spawn_blocking(move || sync.record_writes(&posts))
            .await
            .map_err(|e| StorageError::Validation(format!("op log append: {e}")))??;
        if !recorded.neighbours.is_empty() {
            self.write_applied_locked(recorded.neighbours).await?;
        }
        Ok(Some(recorded.posts))
    }

    /// Append a `delete` per id to the attached op log (no log: nothing),
    /// and write the other memories whose files the deletes change.
    async fn record_deletes_locked(&self, ids: &[String]) -> Result<()> {
        let Some(sync) = self.sync.clone() else {
            return Ok(());
        };
        let ids = ids.to_vec();
        let neighbours = tokio::task::spawn_blocking(move || sync.record_deletes(&ids))
            .await
            .map_err(|e| StorageError::Validation(format!("op log append: {e}")))??;
        if !neighbours.is_empty() {
            self.write_applied_locked(neighbours).await?;
        }
        Ok(())
    }

    /// Create a new memory.
    pub async fn create(&self, memory: &Memory) -> Result<String> {
        self.create_inner(memory, None).await
    }

    /// [`Self::create`] for a memory whose vectors are already computed: the
    /// file, then the chunks, then the index row with `has_embedding` already
    /// true — one memories-table commit instead of the two that `create`
    /// followed by a chunk upsert costs (the row, then its flag).
    ///
    /// `embed_sha256` describes the text `chunks` were embedded from, as for
    /// [`Self::upsert_chunks_if`]. Empty `chunks` is plain `create`.
    ///
    /// A crash between the chunks and the row leaves a file with vectors and
    /// no row: `doctor` reports the missing row and `reindex` rebuilds it,
    /// deriving `has_embedding` from chunk presence, so the vectors are kept.
    pub async fn create_with_chunks(
        &self,
        memory: &Memory,
        chunks: Vec<Vec<f32>>,
        embed_sha256: Option<String>,
    ) -> Result<String> {
        if chunks.is_empty() {
            return self.create_inner(memory, None).await;
        }
        self.create_inner(memory, Some((chunks, embed_sha256)))
            .await
    }

    async fn create_inner(
        &self,
        memory: &Memory,
        chunks: Option<(Vec<Vec<f32>>, Option<String>)>,
    ) -> Result<String> {
        let _lock = self.lock_for_local_write().await?;

        let canonical = self
            .record_writes_locked(std::slice::from_ref(memory))
            .await?
            .and_then(|v| v.into_iter().next());
        let memory = canonical.as_ref().unwrap_or(memory);
        self.write_created_locked(memory, chunks).await
    }

    /// Create `memory` and change each memory in `ids` with `f`, under **one**
    /// write lock and one op-log append, in which the `create` comes first.
    ///
    /// This is how a handoff is saved: the new handoff, then a successor
    /// marker on each predecessor. Because the `create` op has the lower
    /// HLC, a partial push or a `sync restore --until` cut can never show a
    /// predecessor as continued while its successor is missing.
    ///
    /// Every id in `ids` is read and changed before anything is written: a
    /// missing id or a failing `f` fails the whole call and writes nothing.
    /// Returns the memories as written, the new one first.
    pub async fn create_with_updates<F>(
        &self,
        memory: &Memory,
        ids: &[String],
        mut f: F,
    ) -> Result<Vec<Memory>>
    where
        F: FnMut(&mut Memory) -> anyhow::Result<()>,
    {
        let _lock = self.lock_for_local_write().await?;

        let mut posts = vec![memory.clone()];
        let mut old_visibility = Vec::with_capacity(ids.len());
        let mut seen = std::collections::HashSet::new();
        for id in ids {
            if !seen.insert(id.as_str()) {
                continue;
            }
            let mut m = self.get(id).await?;
            if m.id == memory.id {
                return Err(StorageError::Refused(format!(
                    "memory {id} cannot be created and updated in one write"
                )));
            }
            old_visibility.push(m.visibility);
            f(&mut m).map_err(StorageError::from_caller)?;
            m.mark_updated();
            posts.push(m);
        }
        let posts = self.record_writes_locked(&posts).await?.unwrap_or(posts);
        let mut posts = posts.into_iter();
        let Some(created) = posts.next() else {
            return Err(StorageError::Validation("nothing to create".into()));
        };
        self.write_created_locked(&created, None).await?;
        let mut out = vec![created];
        for (m, old) in posts.zip(old_visibility) {
            let digest = self.write_updated_file_locked(&m.id, &m, old).await?;
            self.sync_index_row_locked(&m, &digest).await?;
            out.push(m);
        }
        Ok(out)
    }

    /// The file and index half of a create, after its ops were recorded.
    /// Callers MUST hold the per-project write lock.
    async fn write_created_locked(
        &self,
        memory: &Memory,
        chunks: Option<(Vec<Vec<f32>>, Option<String>)>,
    ) -> Result<String> {
        let memories_dir = self.get_memories_dir(&memory.visibility)?;
        async_fs::create_dir_all(&memories_dir).await?;

        // Write memory file atomically (filename includes title slug if present)
        let filename = memory_file::memory_filename(memory);
        let file_path = memories_dir.join(&filename);
        let content = memory_file::write_memory_file(memory)?;
        // Stamp the identity of exactly the bytes we are about to write — not a
        // re-serialization, and no re-read. `atomic_write` writes `content`
        // verbatim, so this IS the on-disk identity.
        let digest = crate::digest::FileDigest::of(content.as_bytes());
        atomic_write(&file_path, &content).await?;

        // Sweep up any pre-existing file(s) for this exact ID — in BOTH
        // visibility directories — that are not the file we just wrote. Without
        // this, `create` for an ID that already exists under a *different*
        // visibility (worktree consolidation re-runs, or a personal/shared
        // re-create) would orphan the old file on disk while the index row
        // simply flips, diverging disk from the index (finding #1). New-file-
        // first ordering (the `atomic_write` above) means a reader never sees a
        // spurious NotFound. NotFound on removal is benign (already gone).
        //
        // Gate the sweep on a cheap index probe: every store-managed file has
        // an index row (create/update upsert one synchronously), so a fresh
        // ID — the overwhelmingly common case, since IDs are new UUIDs —
        // skips both full directory scans. This is what kept bulk creates
        // (worktree consolidation, imports) from being O(n²) in dirents. A
        // crash-orphaned file with no index row is doctor's territory either
        // way — the sweep never saw files the index didn't know about
        // re-created under colliding fresh UUIDs in practice.
        //
        // An equality probe, not the prefix `LIKE`: the question is about
        // this one whole id.
        let id_preexisting = self
            .index
            .id_exists(&memory.id)
            .await
            .map_err(StorageError::index("id probe"))?;
        if id_preexisting {
            for dir in [
                self.get_memories_dir(&Visibility::Shared)?,
                self.get_memories_dir(&Visibility::Personal)?,
            ] {
                for old in find_memory_files(&dir, &memory.id).await? {
                    // Exact id only: the lookup also matches a prefix.
                    if old != file_path && stem_id(&old) == Some(memory.id.as_str()) {
                        match async_fs::remove_file(&old).await {
                            Ok(()) => {}
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
            }
        }

        // Upsert metadata to the index (vectors stored separately in chunks table).
        // A re-create of an existing memory (worktree consolidation, or a
        // personal/shared visibility flip — see the sweep above) must not reset
        // `has_embedding`: the chunks table is untouched here, so carry the
        // current chunk-presence state forward. A fresh `IndexEntry`'s default
        // `false` would otherwise drop an already-embedded memory from semantic
        // ranking (R3). A brand-new id has no row and therefore no chunks
        // (chunks are only ever written for an existing memory), so the
        // chunk probe is skipped for it: one index read per fresh create.
        let mut entry = IndexEntry::for_file(memory, &digest);
        entry.has_embedding = match chunks {
            Some((chunks, embed_sha256)) => {
                // Chunks before the row: the row is then born with the flag
                // set, and a crash in between is the recoverable direction
                // (see `create_with_chunks`).
                self.index
                    .write_chunks(&memory.id, chunks, embed_sha256.as_deref())
                    .await
                    .map_err(StorageError::index("upsert_chunks"))?;
                true
            }
            None if id_preexisting => self
                .index
                .has_chunks(&memory.id)
                .await
                .map_err(StorageError::index("has_chunks"))?,
            None => false,
        };
        self.index
            .upsert(&entry)
            .await
            .map_err(StorageError::index("upsert"))?;
        self.sync_edges_locked(std::slice::from_ref(memory)).await?;

        // Update manifest stats. A fresh id adds exactly one row, which the
        // cheap path can verify; a re-create may have changed scopes on an
        // existing row, which only the scan can see.
        if id_preexisting {
            self.update_manifest_stats().await?;
        } else {
            self.update_manifest_stats_after(1, &memory.logical).await?;
        }

        Ok(memory.id.clone())
    }

    /// [`Self::create`] for many memories at once.
    ///
    /// Takes the per-project write lock **once**, writes every file, then
    /// performs a single ID probe, a single chunk-presence probe, a single
    /// index upsert and a single manifest refresh for the whole set.
    ///
    /// The per-memory version cost *four* separate O(store size) operations
    /// each — a prefix `LIKE` scan, the `has_chunks` query, the
    /// `merge_insert` commit, and the full-column scan behind
    /// `update_manifest_stats` — so creating W memories into a store of M was
    /// quadratic. Measured then: one `create` cost 24 ms into an empty store
    /// and 582 ms into a 1000-memory one. A single `create` of a fresh id is
    /// now one equality probe, one commit and a metadata row count, but it is
    /// still one commit (and one lock) per memory, which this avoids.
    ///
    /// Semantics are identical to calling [`Self::create`] in a loop, with two
    /// deliberate differences that both follow from batching:
    ///
    /// - The manifest is refreshed once at the end rather than after each
    ///   memory. Intermediate states were never observable anyway: the whole
    ///   loop ran under one lock in the caller's eyes, and the refresh is a
    ///   derived cache that `update_manifest_stats` recomputes from scratch.
    /// - The ID pre-existence probe reads the *filesystem* (one scan of both
    ///   visibility dirs) rather than the index. `create` gates its sweep on
    ///   an index probe reasoning that every store-managed file has an index
    ///   row; asking the filesystem answers the same question more directly,
    ///   and is what the sweep actually acts on. It is taken **before** any
    ///   file is written, so a memory in this batch cannot see its own new
    ///   file and mistake it for a pre-existing one.
    ///
    /// Ordering within the batch is preserved in the returned ids. Duplicate
    /// IDs within one call are not deduplicated — the later write wins, the
    /// same as consecutive `create` calls.
    pub async fn create_batch(&self, memories: &[Memory]) -> Result<Vec<String>> {
        if memories.is_empty() {
            return Ok(Vec::new());
        }

        let _lock = self.lock_for_local_write().await?;

        // Probe BEFORE writing anything: after the writes every ID in the
        // batch would trivially "exist".
        let ids: Vec<&str> = memories.iter().map(|m| m.id.as_str()).collect();
        let preexisting = self.batch_exists(&ids).await?;
        let canonical = self.record_writes_locked(memories).await?;
        let memories: &[Memory] = canonical.as_deref().unwrap_or(memories);

        // The index rows are built in a SECOND pass below (after one batched
        // chunk-presence probe), by which point each `content` string is long
        // out of scope — so the digests have to be carried forward rather than
        // recomputed. Recomputing would mean re-reading every file we just
        // wrote.
        let mut digests: HashMap<String, crate::digest::FileDigest> =
            HashMap::with_capacity(memories.len());

        for memory in memories {
            let memories_dir = self.get_memories_dir(&memory.visibility)?;
            async_fs::create_dir_all(&memories_dir).await?;

            let filename = memory_file::memory_filename(memory);
            let file_path = memories_dir.join(&filename);
            let content = memory_file::write_memory_file(memory)?;
            digests.insert(
                memory.id.clone(),
                crate::digest::FileDigest::of(content.as_bytes()),
            );
            atomic_write(&file_path, &content).await?;

            // Same cross-visibility sweep as `create`, on the same condition:
            // an ID that already had a file may have it under the *other*
            // visibility, or under a different title slug. New-file-first
            // ordering (the `atomic_write` above) means a concurrent reader
            // never sees a spurious NotFound. See `create` for the full
            // rationale; skipping this for fresh IDs is what keeps bulk
            // creates off the O(n^2) dirent path.
            if preexisting.contains(&memory.id) {
                for dir in [
                    self.get_memories_dir(&Visibility::Shared)?,
                    self.get_memories_dir(&Visibility::Personal)?,
                ] {
                    for old in find_memory_files(&dir, &memory.id).await? {
                        // Exact id only: the lookup also matches a prefix.
                        if old != file_path && stem_id(&old) == Some(memory.id.as_str()) {
                            match async_fs::remove_file(&old).await {
                                Ok(()) => {}
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                                Err(e) => return Err(e.into()),
                            }
                        }
                    }
                }
            }
        }

        // One chunk-presence probe for the whole batch. As in `create`, a
        // re-create must not reset `has_embedding`: the chunks table is
        // untouched here, so carry the current presence forward or an
        // already-embedded memory silently drops out of semantic ranking
        // (R3). Fresh IDs are absent from this set, giving `false`.
        let with_chunks = self
            .index
            .memory_ids_with_chunks(&ids)
            .await
            .map_err(StorageError::index("memory_ids_with_chunks"))?;

        let entries: Vec<IndexEntry> = memories
            .iter()
            .map(|m| {
                // Every id was inserted in the write loop above, so the lookup
                // cannot miss; `without_digest` is an unreachable fallback that
                // degrades to "unknown" rather than panicking on a future
                // refactor that breaks the pairing.
                let mut entry = match digests.get(&m.id) {
                    Some(digest) => IndexEntry::for_file(m, digest),
                    None => IndexEntry::without_digest(m),
                };
                entry.has_embedding = with_chunks.contains(&m.id);
                entry
            })
            .collect();

        self.index
            .upsert_batch(&entries)
            .await
            .map_err(StorageError::index("upsert_batch"))?;
        self.sync_edges_locked(memories).await?;

        self.update_manifest_stats().await?;

        Ok(memories.iter().map(|m| m.id.clone()).collect())
    }

    /// Update a memory.
    ///
    /// Note: callers that first read the memory to compute the update perform
    /// an unlocked read-modify-write — a concurrent update can be lost. Use
    /// [`MemoryStore::update_with`] to make read-modify-write atomic.
    pub async fn update(&self, id: &str, updates: MemoryUpdate) -> Result<()> {
        let _lock = self.lock_for_local_write().await?;

        // Get existing memory (inside the lock)
        let mut memory = self.get(id).await?;
        refuse_unknown_type(&memory)?;
        let old_visibility = memory.visibility;

        // Apply updates
        updates.apply_to(&mut memory);

        self.write_updated_locked(id, &memory, old_visibility)
            .await
            .map(|_| ())
    }

    /// Atomically read-modify-write a memory.
    ///
    /// Acquires the per-project write lock, re-reads the memory inside the
    /// lock, applies `f` to it, then persists via the same write path as
    /// [`MemoryStore::update`]. This makes the whole read-merge-write sequence
    /// one critical section, so two concurrent `update_with` calls (or an
    /// `update_with` racing an `update`) cannot silently erase each other's
    /// changes.
    ///
    /// The memory's `updated_at` is bumped after `f` succeeds, matching the
    /// `MemoryUpdate::apply_to` behavior of `update`. If `f` returns an error,
    /// nothing is written and the error is surfaced as a validation error.
    ///
    /// Returns the memory exactly as persisted.
    pub async fn update_with<F>(&self, id: &str, f: F) -> Result<Memory>
    where
        F: FnOnce(&mut Memory) -> anyhow::Result<()>,
    {
        self.update_checked(id, |_| async { Ok(()) }, f).await
    }

    /// [`Self::update_with`] that first runs `check` on the memory, under the
    /// same lock. For a rule about *other* memories (a committed file must
    /// not quote a personal one): what `check` reads from the store cannot
    /// change before the write, since every local write takes this lock.
    ///
    /// An error from `check` writes nothing. `check` may only read: the lock
    /// is not reentrant, so a write in it waits for itself.
    pub async fn update_checked<C, Fut, F>(&self, id: &str, check: C, f: F) -> Result<Memory>
    where
        C: FnOnce(Memory) -> Fut,
        Fut: std::future::Future<Output = anyhow::Result<()>>,
        F: FnOnce(&mut Memory) -> anyhow::Result<()>,
    {
        let _lock = self.lock_for_local_write().await?;

        // Re-read inside the lock so `f` sees the latest persisted state.
        let mut memory = self.get(id).await?;
        refuse_unknown_type(&memory)?;
        let old_visibility = memory.visibility;

        check(memory.clone())
            .await
            .map_err(StorageError::from_caller)?;

        f(&mut memory).map_err(StorageError::from_caller)?;
        memory.mark_updated();

        self.write_updated_locked(id, &memory, old_visibility).await
    }

    /// [`Self::update_with`] for many memories under **one** lock, one batched
    /// read, one index upsert and one manifest-stats refresh.
    ///
    /// The per-memory version costs a lock, a directory scan, a `has_chunks`
    /// scan, an index commit and a full manifest-stats scan *each* — measured
    /// at 28 ms/memory at n=16 rising to 60 ms/memory at n=128, i.e.
    /// quadratic. Callers that mutate a set of memories (task completion,
    /// closing superseded validity windows) should use this.
    ///
    /// Semantics match `update_with` per entry: each memory is re-read inside
    /// the lock so `f` sees the latest persisted state, `updated_at` is bumped,
    /// and a failing closure fails only its own memory. Ids that do not resolve
    /// are reported rather than aborting the batch.
    ///
    /// **Prefix ids resolve, as they do for `update_with`.** [`Self::get_batch`]
    /// keys off the exact id, so anything shorter than a full id missed the map
    /// and would have been reported as "memory not found" — a silent divergence
    /// from the per-memory version this is documented to match. Resolution is a
    /// second pass over only the ids the batched read did not answer, so a
    /// caller passing full ids (all of them today) pays nothing for it.
    ///
    /// Returns `(updated_ids, per_id_errors)`, where the updated ids are the
    /// **canonical** ones — `update_with` returns the persisted `Memory`, whose
    /// id is canonical, so a caller that reports what it changed must not be
    /// handed back the prefix it happened to pass in.
    pub async fn update_batch_with<F>(
        &self,
        ids: &[String],
        mut f: F,
    ) -> Result<(Vec<String>, Vec<(String, String)>)>
    where
        F: FnMut(&mut Memory) -> anyhow::Result<()>,
    {
        if ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let _lock = self.lock_for_local_write().await?;

        let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let mut current: HashMap<String, Memory> =
            self.get_batch(&id_refs).await?.into_iter().collect();

        // Second pass for the ids the exact-keyed batch read could not answer.
        // `get` is what `update_with` calls, so a prefix resolves by exactly
        // the same rules (including "an exact full-id match beats prefix
        // ambiguity") rather than by a second, subtly different implementation.
        // Empty in the common case — every caller today passes full ids — so
        // the directory scan it costs is paid only by a batch that would
        // otherwise have reported a resolvable id as missing.
        let unresolved: Vec<&String> = ids.iter().filter(|id| !current.contains_key(*id)).collect();
        let mut aliases: HashMap<String, String> = HashMap::new();
        for id in unresolved {
            let Ok(memory) = self.get(id).await else {
                continue;
            };
            let full = memory.id.clone();
            // Two spellings of one memory in the same batch: alias the prefix
            // onto the row already read rather than keeping both, so `f` still
            // sees each memory exactly once — running the caller's mutation
            // twice, the second time against a copy that predates the first
            // write, is a lost update.
            current.entry(full.clone()).or_insert(memory);
            aliases.insert(id.clone(), full);
        }

        let mut updated: Vec<String> = Vec::new();
        let mut errors: Vec<(String, String)> = Vec::new();
        let mut entries: Vec<IndexEntry> = Vec::new();
        let mut written: Vec<Memory> = Vec::new();
        let mut probe_error: Option<StorageError> = None;

        // Every mutation first, so the op log gets the whole batch in one
        // append (one fsync) before any file changes.
        let mut pending: Vec<(&String, String, Visibility, Memory)> = Vec::new();
        for given in ids {
            let key = aliases.get(given).unwrap_or(given);
            let Some(mut memory) = current.remove(key) else {
                errors.push((given.clone(), "memory not found".to_string()));
                continue;
            };
            // Errors stay keyed by the id the caller passed — that is the
            // string it can act on — while `updated` reports the canonical one.
            let canonical = memory.id.clone();
            let old_visibility = memory.visibility;
            if let Err(e) = refuse_unknown_type(&memory) {
                errors.push((given.clone(), e.to_string()));
                continue;
            }
            if let Err(e) = f(&mut memory) {
                errors.push((given.clone(), format!("{:#}", e)));
                continue;
            }
            memory.mark_updated();
            pending.push((given, canonical, old_visibility, memory));
        }
        if self.sync.is_some() {
            let posts: Vec<Memory> = pending.iter().map(|p| p.3.clone()).collect();
            if let Some(canonical) = self.record_writes_locked(&posts).await? {
                for (p, c) in pending.iter_mut().zip(canonical) {
                    p.3 = c;
                }
            }
        }

        for (given, canonical, old_visibility, memory) in pending {
            // File writes stay per-memory: each is an atomic rename to its own
            // path, and the rename-on-title-change cleanup is inherently
            // per-file. It is the index commits and the manifest scan that
            // were quadratic, not this.
            let digest = match self
                .write_updated_file_locked(&canonical, &memory, old_visibility)
                .await
            {
                Ok(digest) => digest,
                Err(e) => {
                    errors.push((given.clone(), format!("{:#}", e)));
                    continue;
                }
            };

            let mut entry = IndexEntry::for_file(&memory, &digest);
            // The file is already written. Returning on a failed probe left
            // this file — and every file written earlier in the batch —
            // without an index row. Record the row as un-embedded (a reindex
            // derives the flag from chunk presence again), finish the batch's
            // index writes, and report the error afterwards.
            entry.has_embedding = match self.probe_has_chunks(&memory.id).await {
                Ok(has) => has,
                Err(e) => {
                    probe_error.get_or_insert(e);
                    false
                }
            };
            entries.push(entry);
            written.push(memory);
            updated.push(canonical);
        }

        if !entries.is_empty() {
            self.index
                .upsert_batch(&entries)
                .await
                .map_err(StorageError::index("upsert_batch"))?;
            self.sync_edges_locked(&written).await?;
            // One refresh for the whole batch instead of one per memory.
            self.update_manifest_stats().await?;
        }
        if let Some(e) = probe_error {
            return Err(e);
        }

        Ok((updated, errors))
    }

    /// Close a memory's validity window (§2.4): set `invalidated_at = now`
    /// and, when the closure was caused by supersession, the ADR-style
    /// reverse link `superseded_by`. The memory is retained on disk and
    /// queryable via `include_invalidated`, but excluded from default
    /// retrieval. A no-op error-free path is deliberately NOT provided for
    /// already-invalidated memories — the caller decides whether to skip
    /// (ops-level supersession logs and skips; see `is_invalidated_at`).
    ///
    /// Built on [`MemoryStore::update_with`], so the read-modify-write is one
    /// critical section under the per-project write lock and `updated_at` is
    /// bumped. Reopening remains possible via a plain `update_with` clearing
    /// the two fields — invalidation is reversible, unlike deletion.
    pub async fn invalidate_with(
        &self,
        id: &str,
        superseded_by: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<Memory> {
        self.update_with(id, |memory| {
            memory.invalidated_at = Some(now);
            memory.superseded_by = superseded_by;
            Ok(())
        })
        .await
    }

    /// Shared write path for `update` / `update_with`. Callers MUST hold the
    /// per-project write lock — this helper does not (re-)acquire it, because
    /// one acquisition must span the entire read-modify-write critical
    /// section.
    async fn write_updated_locked(
        &self,
        id: &str,
        memory: &Memory,
        old_visibility: Visibility,
    ) -> Result<Memory> {
        let memory = self
            .record_writes_locked(std::slice::from_ref(memory))
            .await?
            .and_then(|v| v.into_iter().next())
            .unwrap_or_else(|| memory.clone());
        let digest = self
            .write_updated_file_locked(id, &memory, old_visibility)
            .await?;
        self.sync_index_row_locked(&memory, &digest).await?;
        Ok(memory)
    }

    /// The file half of [`Self::write_updated_locked`]: locate the old
    /// file(s), atomically write the new one, remove any stale path.
    ///
    /// Split out so [`Self::update_batch_with`] reuses this exact code rather
    /// than reimplementing the durability ordering below — the ordering is
    /// subtle enough that a second copy would be a latent data-loss bug.
    ///
    /// Returns the identity of the bytes it wrote, so the index half stamps the
    /// row from the same string rather than re-reading (or, worse,
    /// re-serializing) the file.
    pub(super) async fn write_updated_file_locked(
        &self,
        id: &str,
        memory: &Memory,
        old_visibility: Visibility,
    ) -> Result<crate::digest::FileDigest> {
        self.write_updated_file_listed(id, memory, old_visibility, None)
            .await
    }

    /// [`Self::write_updated_file_locked`], looking files up in `listings`
    /// (and keeping it current) when the caller writes a batch.
    pub(super) async fn write_updated_file_listed(
        &self,
        id: &str,
        memory: &Memory,
        old_visibility: Visibility,
        mut listings: Option<&mut super::Listings>,
    ) -> Result<crate::digest::FileDigest> {
        // Locate the existing file(s) for this memory before writing. `id`
        // may be a prefix; the filename may be about to change (title or
        // visibility update); and a stale duplicate from a previously
        // crashed update may also still be present.
        let old_dir = self.get_memories_dir(&old_visibility)?;
        let mut old_paths = find_listed(&mut listings, &old_dir, id).await?;
        // More than one file of this id in the directory: this update was
        // made from the newest one ([`locate_memory_file`]) and replaces only
        // that one. Another one with other content may be a memory of its
        // own (a file copied by hand), so it is moved aside, not deleted.
        if old_paths.len() > 1 {
            let read = super::newest_by_mtime(&old_paths).await.clone();
            let bytes = crate::bounded_read::read_memory_file_bytes(&read).await?;
            let mut kept = Vec::new();
            for old in old_paths {
                if old == read
                    || crate::bounded_read::read_memory_file_bytes(&old)
                        .await
                        .is_ok_and(|b| b == bytes)
                {
                    kept.push(old);
                    continue;
                }
                let aside = super::set_duplicate_aside(&old).await?;
                tracing::warn!(
                    "{} has the same id as the memory being updated ({}); moved it to {}",
                    old.display(),
                    memory.id,
                    aside.display()
                );
                if let Some(l) = listings.as_deref_mut() {
                    l.removed(&old);
                }
            }
            old_paths = kept;
        }

        let memories_dir = self.get_memories_dir(&memory.visibility)?;
        async_fs::create_dir_all(&memories_dir).await?;
        let filename = memory_file::memory_filename(memory);
        let file_path = memories_dir.join(&filename);
        let others = self
            .copies_in_the_other_dir(memory, &old_dir, &old_paths, &mut listings)
            .await?;
        let content = memory_file::write_memory_file(memory)?;
        let digest = crate::digest::FileDigest::of(content.as_bytes());

        // Durability ordering: write the NEW file first, THEN remove any old
        // file at a different path. In the common case (filename unchanged)
        // the atomic_write replaces the file in place and nothing is deleted,
        // so the memory is never absent from disk and lock-free readers can
        // never observe a spurious NotFound. When the filename changed
        // (title/visibility update), a crash between the write and the
        // removal leaves at worst TWO files for one ID — readers resolve
        // that to the newest mtime (see `locate_memory_file`) and the next
        // update/delete/reindex cleans the stale one up. The old
        // delete-then-write order could lose the memory's file entirely.
        atomic_write(&file_path, &content).await?;
        if let Some(l) = listings.as_deref_mut() {
            l.wrote(&file_path);
        }
        for old in &old_paths {
            if *old != file_path {
                match async_fs::remove_file(old).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
                if let Some(l) = listings.as_deref_mut() {
                    l.removed(old);
                }
            }
        }
        for other in others {
            if other == file_path {
                continue;
            }
            if let Some(l) = listings.as_deref_mut() {
                l.removed(&other);
            }
            match async_fs::remove_file(&other).await {
                Ok(()) => tracing::warn!(
                    "removed {}: a second copy of memory {} in the other visibility \
                     directory, replaced by this update",
                    other.display(),
                    memory.id
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }

        Ok(digest)
    }

    /// The files of `memory`'s id in the visibility directory other than
    /// `old_dir`, for the update to remove once its file is written.
    ///
    /// An explicit write to an id also heals a cross-directory duplicate: a
    /// copy in the OTHER visibility directory (a `git checkout` restoring a
    /// tracked shared file after the memory went personal, a crashed
    /// visibility flip) would otherwise keep competing with the file just
    /// written. `create` sweeps both directories the same way. A copy whose
    /// text is not the text this update was made from (`read_from`) may be a
    /// memory of its own, so it is moved aside here and not returned.
    async fn copies_in_the_other_dir(
        &self,
        memory: &Memory,
        old_dir: &Path,
        read_from: &[PathBuf],
        listings: &mut Option<&mut super::Listings>,
    ) -> Result<Vec<PathBuf>> {
        let mut copies = Vec::new();
        for dir in [
            self.get_memories_dir(&Visibility::Shared)?,
            self.get_memories_dir(&Visibility::Personal)?,
        ] {
            if dir == old_dir {
                continue;
            }
            // `find_listed` matches a prefix (it serves user input): only a
            // file of exactly this id is a copy of it. A legacy short id
            // (`abc`) must not sweep away another memory (`abcd`) that
            // merely starts with it, and two such memories are no reason to
            // fail an update.
            let others = match find_listed(listings, &dir, &memory.id).await {
                Ok(found) => found,
                Err(StorageError::AmbiguousId { .. }) => Vec::new(),
                Err(e) => return Err(e),
            };
            for other in others {
                if stem_id(&other) != Some(memory.id.as_str()) {
                    continue;
                }
                // Nothing here to compare with: this update moves the memory
                // of a file that is already gone.
                let same = match read_from.first() {
                    Some(read) => same_text(read, &other).await,
                    None => true,
                };
                if same {
                    copies.push(other);
                    continue;
                }
                let aside = super::set_duplicate_aside(&other).await?;
                tracing::warn!(
                    "{} has the same id as the memory being updated ({}) and other text; \
                     moved it to {}",
                    other.display(),
                    memory.id,
                    aside.display()
                );
                if let Some(l) = listings.as_deref_mut() {
                    l.removed(&other);
                }
            }
        }
        Ok(copies)
    }

    /// The index half of [`Self::write_updated_locked`].
    async fn sync_index_row_locked(
        &self,
        memory: &Memory,
        digest: &crate::digest::FileDigest,
    ) -> Result<()> {
        // Upsert metadata to the index (chunks are managed separately). An update
        // must not reset `has_embedding`: the memory may already have chunks
        // that this update isn't touching. Carry the current chunk-presence
        // state forward (a content-changing update's re-embed will set it true
        // again via `upsert_chunks` regardless).
        let mut entry = IndexEntry::for_file(memory, digest);
        // Propagate a chunk-presence read error rather than defaulting to
        // `false`: silently clearing the flag would drop a still-embedded memory
        // from `has_embedding`-gated semantic ranking (R3) until the next reindex.
        entry.has_embedding = self
            .index
            .has_chunks(&memory.id)
            .await
            .map_err(StorageError::index("has_chunks"))?;
        self.index
            .upsert(&entry)
            .await
            .map_err(StorageError::index("upsert"))?;
        self.sync_edges_locked(std::slice::from_ref(memory)).await?;

        // Update manifest stats
        self.update_manifest_stats().await?;

        Ok(())
    }

    /// Delete a memory, also one that is live in sync and has no file here
    /// ([`Self::resolve_for_delete`]).
    pub async fn delete(&self, id: &str) -> Result<()> {
        let _lock = self.lock_for_local_write().await?;

        let target = self.resolve_for_delete(id).await?;

        self.delete_locked(target.id()).await
    }

    /// Conditionally delete a memory under the per-project write lock.
    ///
    /// Re-reads the memory *inside* the lock and calls `predicate` on the
    /// fresh state, so callers that scored or inspected the memory earlier
    /// (lock-free) can re-validate that decision against the latest persisted
    /// state before destroying data — closing the check-then-delete TOCTOU
    /// window that a plain [`Self::delete`] after an unlocked read leaves
    /// open.
    ///
    /// Returns:
    /// - `Ok(true)` — predicate returned `true` and the memory was deleted.
    /// - `Ok(false)` — the memory was kept (predicate returned `false`), or
    ///   it no longer exists (concurrently deleted, or its data file is
    ///   missing). Missing memories are a skip, never an error.
    pub async fn delete_if<F>(&self, id: &str, predicate: F) -> Result<bool>
    where
        F: FnOnce(&Memory) -> bool,
    {
        let _lock = self.lock_for_local_write().await?;

        let full_id = match self.resolve_full_id(id).await {
            Ok(full_id) => full_id,
            Err(StorageError::NotFound(_)) => return Ok(false),
            Err(e) => return Err(e),
        };

        // Fresh read inside the lock — this is the state the predicate
        // judges. A missing data file (stale index entry) is also a skip.
        let memory = match self.get(&full_id).await {
            Ok(m) => m,
            Err(StorageError::NotFound(_)) => return Ok(false),
            Err(e) => return Err(e),
        };

        if !predicate(&memory) {
            return Ok(false);
        }

        self.delete_locked(&full_id).await?;
        Ok(true)
    }

    /// [`Self::delete_if`] for many ids under **one** lock, one index delete,
    /// one chunk delete and one manifest-stats refresh.
    ///
    /// The per-id version costs a lock, an id resolution scan, a directory
    /// scan, two index commits and a full manifest-stats scan *each* — the
    /// heaviest per-item primitive in the store, and GC calls it once per
    /// candidate. On a sweep that is quadratic.
    ///
    /// The predicate contract is unchanged: every memory is re-read inside
    /// the same lock that performs the deletion and judged individually, so a
    /// concurrently-modified memory is skipped exactly as before. Returns
    /// `(deleted_ids, skipped_ids)`, both in input order.
    pub async fn delete_batch_if<F>(
        &self,
        ids: &[String],
        mut predicate: F,
    ) -> Result<(Vec<String>, Vec<String>)>
    where
        F: FnMut(&Memory) -> bool,
    {
        self.delete_batch_if_with_successors(ids, |m, _| predicate(m))
            .await
    }

    /// [`Self::delete_batch_if`] whose predicate also sees, read under the
    /// same lock, the memories that each candidate's `successors` name and
    /// which ids those name in turn still exist ([`SuccessorView`]). gc
    /// judges a handoff by its successors (an open successor keeps it), and
    /// a successor saved or closed since planning must change that verdict.
    /// A memory with no successors costs no extra read.
    pub async fn delete_batch_if_with_successors<F>(
        &self,
        ids: &[String],
        mut predicate: F,
    ) -> Result<(Vec<String>, Vec<String>)>
    where
        F: FnMut(&Memory, &SuccessorView) -> bool,
    {
        if ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let _lock = self.lock_for_local_write().await?;

        let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        let current: HashMap<String, Memory> =
            self.get_batch(&id_refs).await?.into_iter().collect();

        let view = self.successor_view(current.values()).await?;
        let mut to_delete: Vec<String> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        for id in ids {
            match current.get(id) {
                // A memory whose file vanished (stale index entry) is a skip,
                // matching `delete_if`'s NotFound handling.
                None => skipped.push(id.clone()),
                Some(memory) if predicate(memory, &view) => to_delete.push(id.clone()),
                Some(_) => skipped.push(id.clone()),
            }
        }
        if to_delete.is_empty() {
            return Ok((Vec::new(), skipped));
        }

        let handoffs: Vec<Memory> = to_delete
            .iter()
            .filter_map(|id| current.get(id))
            .filter(|m| !m.predecessors.is_empty())
            .cloned()
            .collect();
        self.record_deletes_locked(&to_delete).await?;

        // Files first: the index row is the recovery hint if we crash midway
        // (a reindex rebuilds the row from the file, so an orphaned row is
        // repairable while an orphaned file would resurrect on reindex).
        for id in &to_delete {
            self.delete_files_in_both_dirs(id).await?;
        }

        self.index
            .delete_batch(&to_delete)
            .await
            .map_err(StorageError::index("delete_batch"))?;
        self.index
            .delete_chunks_batch(&to_delete)
            .await
            .map_err(StorageError::index("delete_chunks_batch"))?;
        self.delete_edges_locked(&to_delete).await?;

        // One refresh for the whole sweep instead of one per deletion.
        self.update_manifest_stats().await?;
        self.drop_successor_markers_locked(&handoffs).await;

        Ok((to_delete, skipped))
    }

    /// Shared deletion path for `delete` / `delete_if`. Callers MUST hold the
    /// per-project write lock and pass a fully resolved ID — this helper does
    /// not (re-)acquire the lock (`flock(2)` on a second fd in the same
    /// process would deadlock).
    async fn delete_locked(&self, full_id: &str) -> Result<()> {
        // A handoff's predecessors name it as a successor: read it first so
        // the markers can be taken out after the delete. A file that does not
        // parse names nothing this binary can see.
        let handoff = match self.get(full_id).await {
            Ok(m) if !m.predecessors.is_empty() => Some(m),
            _ => None,
        };
        let live_in_sync = self.is_live_in_sync(full_id).await?;
        self.record_deletes_locked(&[full_id.to_string()]).await?;
        // Try to delete file from shared. Only a NotFound falls through to
        // the personal dir — a real I/O error must propagate as-is, not be
        // masked by the personal lookup's NotFound.
        match self.delete_files_in_both_dirs(full_id).await {
            // Git took the file, or the scan has not judged its removal
            // yet: the recorded delete is what was asked for.
            Err(StorageError::NotFound(_)) if live_in_sync => {}
            other => other?,
        }

        // Delete from the index (metadata + chunks)
        self.index
            .delete(full_id)
            .await
            .map_err(StorageError::index("delete"))?;
        self.index
            .delete_chunks(full_id)
            .await
            .map_err(StorageError::index("delete_chunks"))?;
        self.delete_edges_locked(&[full_id.to_string()]).await?;

        // Update manifest stats
        self.update_manifest_stats().await?;
        if let Some(m) = handoff {
            self.drop_successor_markers_locked(std::slice::from_ref(&m))
                .await;
        }

        Ok(())
    }

    /// The successors `memories` name, and which ids those name exist.
    async fn successor_view<'a>(
        &self,
        memories: impl Iterator<Item = &'a Memory>,
    ) -> Result<SuccessorView> {
        let mut view = SuccessorView::default();
        let first: std::collections::BTreeSet<&str> = memories
            .flat_map(|m| m.successors.iter().map(String::as_str))
            .collect();
        if first.is_empty() {
            return Ok(view);
        }
        let refs: Vec<&str> = first.into_iter().collect();
        view.memories = self.get_batch(&refs).await?.into_iter().collect();
        // Liveness comes from the files on disk, not from what parsed: a
        // successor whose file does not parse is live and absent from
        // `memories`, which the predicate must read as "cannot judge".
        let mut ids: std::collections::BTreeSet<String> =
            refs.iter().map(|s| s.to_string()).collect();
        ids.extend(
            view.memories
                .values()
                .flat_map(|m| m.successors.iter().cloned()),
        );
        let ids: Vec<String> = ids.into_iter().collect();
        view.live = self.batch_exists(&ids).await?;
        view.live.extend(view.memories.keys().cloned());
        Ok(view)
    }

    /// After `deleted` handoffs are gone, take each one's id out of its
    /// predecessors' `successors` sets (an `elem_del` in the op log), so a
    /// predecessor whose only successor was deleted reads as open again.
    /// Callers MUST hold the per-project write lock.
    ///
    /// Runs after the delete, so a crash in between leaves a marker that
    /// names a gone handoff, never a missing marker for a live one; whether
    /// a handoff is open is checked against live ids on read either way, and
    /// `doctor --fix` removes the marker. A failure here is warned and does
    /// not fail the delete, which already happened.
    async fn drop_successor_markers_locked(&self, deleted: &[Memory]) {
        let gone: std::collections::BTreeSet<&str> =
            deleted.iter().map(|m| m.id.as_str()).collect();
        let mut preds: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for m in deleted {
            preds.extend(m.predecessors.iter().map(String::as_str));
        }
        for pred in preds {
            if gone.contains(pred) {
                continue;
            }
            let mut m = match self.get(pred).await {
                Ok(m) => m,
                Err(StorageError::NotFound(_)) => continue,
                Err(e) => {
                    tracing::warn!("handoff {pred}: successor marker not removed: {e}");
                    continue;
                }
            };
            let before = m.successors.len();
            m.successors.retain(|s| !gone.contains(s.as_str()));
            if m.successors.len() == before {
                continue;
            }
            m.mark_updated();
            let old = m.visibility;
            if let Err(e) = self.write_updated_locked(pred, &m, old).await {
                tracing::warn!("handoff {pred}: successor marker not removed: {e}");
            }
        }
    }
}

/// [`super::says_the_same`] for two files. One that cannot be read or parsed
/// says something else.
async fn same_text(a: &std::path::Path, b: &std::path::Path) -> bool {
    let read = |path: PathBuf| async move {
        let text = crate::bounded_read::read_memory_file(&path).await.ok()?;
        memory_file::parse_memory_file_from(&text, &path).ok()
    };
    match (read(a.to_path_buf()).await, read(b.to_path_buf()).await) {
        (Some(a), Some(b)) => super::says_the_same(&a, &b),
        _ => false,
    }
}

/// [`find_memory_files`], through `listings` when the caller has one.
async fn find_listed(
    listings: &mut Option<&mut super::Listings>,
    dir: &std::path::Path,
    id: &str,
) -> Result<Vec<std::path::PathBuf>> {
    match listings.as_deref_mut() {
        Some(l) => l.find(dir, id).await,
        None => find_memory_files(dir, id).await,
    }
}

/// What [`MemoryStore::delete_batch_if_with_successors`] reads for its
/// predicate: the memories the candidates' `successors` name, and which of
/// those and of their own successors still exist.
#[derive(Debug, Default)]
pub struct SuccessorView {
    /// The successors of the candidates that still exist, by id.
    pub memories: HashMap<String, Memory>,
    /// Ids that exist among the successors and their successors.
    pub live: std::collections::HashSet<String>,
}

/// Refuse a local write to a memory of a type this binary does not know: it
/// was written by a newer binary, whose fields this one cannot read, so a
/// rewrite here would drop them. Only that binary edits it; sync still
/// materializes it from the fold.
fn refuse_unknown_type(memory: &Memory) -> Result<()> {
    if memory.type_.is_known() {
        return Ok(());
    }
    Err(StorageError::Refused(format!(
        "memory {} has type {}, which this version of EngramDB does not know; \
         update it with a newer version",
        memory.id,
        memory.type_.as_str()
    )))
}
