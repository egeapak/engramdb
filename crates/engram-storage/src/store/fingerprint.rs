//! The embedding-model fingerprint in the store's index state, and checkout ownership.

use super::*;

impl MemoryStore {
    /// Detect whether a different, still-existing checkout owns this
    /// project ID.
    ///
    /// Two independent clones of the same git remote hash to the same
    /// project ID (deliberately — the ID is stable across moves/re-clones)
    /// and therefore share one index, write lock, and personal
    /// memories dir, while each keeps its own `.engramdb/memories/` files.
    /// The global registry records which checkout registered the ID first;
    /// when that path is a different, still-existing directory, destructive
    /// index operations from this checkout would corrupt the other one's
    /// data (see [`Self::reindex`]).
    ///
    /// Returns the registered checkout's canonicalized path, or `None` when
    /// this checkout is the registered owner, the registered path no longer
    /// exists, this is the global store, or the registry is unavailable.
    /// Linked git worktrees of the registered checkout never count as a
    /// conflict.
    pub async fn checkout_conflict(&self) -> Option<PathBuf> {
        if self.is_global() {
            return None;
        }
        let registry = super::registry::FileRegistry::global().ok()?;
        let reg = registry.load().await.ok()?;
        let registered = PathBuf::from(
            &reg.projects
                .iter()
                .find(|e| e.project_id == self.project_id)?
                .project_path,
        );
        // The usual store. Asked first: a look at itself that times out must
        // not make the only clone its own other checkout.
        if std::fs::canonicalize(&self.project_dir).is_ok_and(|me| me == registered) {
            return None;
        }
        let (id, dir) = (self.project_id.clone(), self.project_dir.clone());
        // One on a mount that hangs counts as another checkout: nothing is
        // removed, and no read waits for it.
        super::checkouts::bounded(&registered, move || {
            super::registry::conflicting_checkout_path(&reg, &id, &dir)
        })
        .await
        .unwrap_or(Some(registered))
    }

    /// Read the persisted embedding-model fingerprint of this machine's
    /// index ([`crate::index_state`]), if any. `None` on stores never
    /// stamped (treated as untracked).
    pub async fn embedding_fingerprint(&self) -> Result<Option<manifest::EmbeddingFingerprint>> {
        Ok(self.index_state().await.and_then(|s| s.embedding))
    }

    /// Whether the store holds ANY embedding vectors (cheap `count_rows`).
    /// See `LmdbIndex::has_any_chunks`.
    pub async fn has_any_chunks(&self) -> Result<bool> {
        self.index
            .has_any_chunks()
            .await
            .map_err(StorageError::index("chunk count"))
    }

    /// Stamp the store with the embedding-model fingerprint its vectors
    /// were produced with. Called after a successful full (re)embed.
    ///
    /// Acquires the per-project write lock: this is a load-modify-save of
    /// the index state file, racing `update_manifest_stats` (which every mutating
    /// op runs under the lock). Without the lock, a concurrent `create`
    /// could load the pre-stamp state and save over the fingerprint,
    /// silently flipping the store back to Untracked right after a
    /// successful reindex.
    ///
    /// Callers must NOT already hold the project write lock: `flock(2)` is
    /// per open-file-description, so re-acquiring on a second fd in the same
    /// process blocks forever. All call sites (e.g. `ops::reindex`) invoke
    /// this after `store.reindex()` has returned and released the lock.
    pub async fn set_embedding_fingerprint(
        &self,
        fingerprint: manifest::EmbeddingFingerprint,
    ) -> Result<()> {
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;

        let (path, mut state) = self.index_state_for_update().await?;
        state.embedding = Some(fingerprint);
        crate::index_state::save(&path, &state).await
    }

    /// Stamp `fingerprint` only if the store has none yet; returns whether it
    /// wrote. The unset check and the write happen under one write lock.
    ///
    /// This is the first-embed stamp's writer (`embed_memory_with`), and the
    /// check has to be repeated here rather than trusted from the caller:
    /// the caller decides "the store is unstamped" *before* its embed and its
    /// chunk upsert, then stamps after them, and anything may stamp the store
    /// in between — a `reindex --embeddings-only` for a newly configured
    /// model, or a concurrent first embed. Acting on the stale answer wrote
    /// the ingest's model over that newer stamp, so the state no longer
    /// described the vectors. Lock rules as [`Self::set_embedding_fingerprint`].
    pub async fn stamp_embedding_fingerprint_if_unset(
        &self,
        fingerprint: manifest::EmbeddingFingerprint,
    ) -> Result<bool> {
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;

        let (path, mut state) = self.index_state_for_update().await?;
        if state.embedding.is_some() {
            return Ok(false);
        }
        state.embedding = Some(fingerprint);
        crate::index_state::save(&path, &state).await?;
        Ok(true)
    }
}
