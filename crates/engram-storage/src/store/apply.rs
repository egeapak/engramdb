//! The apply path (server plan §6.6, Phase 1.2): ops received from another
//! replica become files, index rows and edges here.
//!
//! Under the store's write lock:
//!
//! 1. fold the ops into the log ([`super::sync::StoreSync::apply_received`]),
//!    which says which memories' files changed;
//! 2. write each changed memory as the fold materializes it (privacy
//!    applied, [`crate::oplog::convert::materialize`]), remove each deleted
//!    one;
//! 3. refresh the index rows, the edges table and the manifest stats.
//!
//! Applying produces no ops: the files written are the fold's own view, and
//! the op log already holds the ops. Vectors are not computed here (the
//! storage crate has no model); the caller embeds the memories in
//! [`ApplyOutcome::written`] whose text changed, with no automatic
//! proposals, NLI challenges or usage events (§6.8: those happen once, on
//! the replica of the original write).

use super::*;
use engram_types::sync::Op;

/// What an apply changed.
#[derive(Debug, Default)]
pub struct ApplyOutcome {
    /// Memories whose file was written, as written.
    pub written: Vec<Memory>,
    /// Memories whose file was removed.
    pub deleted: Vec<String>,
}

impl MemoryStore {
    /// Apply ops received from another replica. Errors when no op log is
    /// attached (sync is off for this store) or an op is for another store.
    pub async fn apply_remote(&self, ops: &[Op]) -> Result<ApplyOutcome> {
        let Some(sync) = self.sync.clone() else {
            return Err(StorageError::Validation(
                "sync is off for this store; there is no op log to apply to".into(),
            ));
        };
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;
        let ops = ops.to_vec();
        let applied = tokio::task::spawn_blocking(move || sync.apply_received(&ops))
            .await
            .map_err(|e| StorageError::Validation(format!("op log apply: {e}")))??;
        self.write_applied_locked(applied).await
    }

    /// Write the files, index rows and edges for memories the fold
    /// changed. Caller holds the write lock.
    pub(super) async fn write_applied_locked(
        &self,
        applied: Vec<super::sync::Applied>,
    ) -> Result<ApplyOutcome> {
        let mut out = ApplyOutcome::default();
        let mut digests: HashMap<String, crate::digest::FileDigest> = HashMap::new();
        let shared_dir = self.get_memories_dir(&Visibility::Shared)?;
        for a in applied {
            match a.memory {
                Some(memory) => {
                    // Whichever directory holds the file now is the "old"
                    // one, so a visibility change moves it without the
                    // "second copy" warning.
                    let old = if find_memory_files(&shared_dir, &a.id).await?.is_empty() {
                        Visibility::Personal
                    } else {
                        Visibility::Shared
                    };
                    let digest = self.write_updated_file_locked(&a.id, &memory, old).await?;
                    digests.insert(a.id.clone(), digest);
                    out.written.push(memory);
                }
                None => {
                    self.delete_files_in_both_dirs(&a.id).await?;
                    out.deleted.push(a.id);
                }
            }
        }

        if !out.written.is_empty() {
            let ids: Vec<&str> = out.written.iter().map(|m| m.id.as_str()).collect();
            let with_chunks = self
                .lance_index
                .memory_ids_with_chunks(&ids)
                .await
                .map_err(StorageError::index("memory_ids_with_chunks"))?;
            let mut entries = Vec::with_capacity(out.written.len());
            for m in &out.written {
                let mut entry = match digests.get(&m.id) {
                    Some(d) => IndexEntry::for_file(m, d),
                    None => IndexEntry::without_digest(m),
                };
                entry.has_embedding = with_chunks.contains(&m.id);
                entries.push(entry);
            }
            self.lance_index
                .upsert_batch(&entries)
                .await
                .map_err(StorageError::index("upsert_batch"))?;
            self.sync_edges_locked(&out.written).await?;
        }
        if !out.deleted.is_empty() {
            self.lance_index
                .delete_batch(&out.deleted)
                .await
                .map_err(StorageError::index("delete_batch"))?;
            self.lance_index
                .delete_chunks_batch(&out.deleted)
                .await
                .map_err(StorageError::index("delete_chunks_batch"))?;
            self.delete_edges_locked(&out.deleted).await?;
        }
        if !out.written.is_empty() || !out.deleted.is_empty() {
            self.update_manifest_stats().await?;
        }
        Ok(out)
    }
}
