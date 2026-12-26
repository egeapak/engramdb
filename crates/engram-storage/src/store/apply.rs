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

use super::sync::Baseline;
use super::*;
use crate::oplog::convert::rebase_edit;
use engram_types::sync::{Op, OpBody};

/// The `ledger` record patches among `bodies`.
fn ledger_patches<'a>(
    bodies: impl IntoIterator<Item = &'a OpBody>,
) -> Vec<crate::harvest_state::LedgerPatch> {
    bodies
        .into_iter()
        .filter_map(|b| match b {
            OpBody::Record {
                ns,
                key,
                at,
                fields,
                remove,
            } if ns == crate::harvest_state::LEDGER_RECORD => {
                Some((key.clone(), *at, fields.clone(), *remove))
            }
            _ => None,
        })
        .collect()
}

/// What an apply changed.
#[derive(Debug, Default)]
pub struct ApplyOutcome {
    /// Memories whose file was written, as written.
    pub written: Vec<Memory>,
    /// Memories whose file was removed.
    pub deleted: Vec<String>,
    /// Memories whose file could not be written or removed (warned): they
    /// stay in the pending record and are tried again by the next apply,
    /// scan or local write.
    pub failed: Vec<String>,
}

/// Settle the pending-materialization record of `sync`'s log after its
/// files were written: removed, or narrowed to the memories still to write:
/// those whose file failed now (`outcome.failed`), and those the repair
/// before it could not write (`still`) unless this write settled them.
async fn sync_finish_pending(
    sync: &Option<std::sync::Arc<super::sync::StoreSync>>,
    outcome: &ApplyOutcome,
    still: &HashSet<String>,
) -> Result<()> {
    let Some(sync) = sync.clone() else {
        return Ok(());
    };
    let settled: HashSet<&str> = outcome
        .written
        .iter()
        .map(|m| m.id.as_str())
        .chain(outcome.deleted.iter().map(String::as_str))
        .collect();
    let failed: std::collections::BTreeSet<String> = outcome
        .failed
        .iter()
        .cloned()
        .chain(
            still
                .iter()
                .filter(|id| !settled.contains(id.as_str()))
                .cloned(),
        )
        .collect();
    tokio::task::spawn_blocking(move || {
        if failed.is_empty() {
            sync.clear_pending()
        } else {
            // The versions before the change of the memories kept, so a
            // hand edit of one is still rebased on it later.
            let bases = sync
                .pending()?
                .map(|p| p.bases)
                .unwrap_or_default()
                .into_iter()
                .filter(|(id, _)| failed.contains(id))
                .collect();
            sync.replace_pending(&super::sync::Pending {
                ids: failed,
                bases,
                ..Default::default()
            })
        }
    })
    .await
    .map_err(|e| StorageError::Validation(format!("op log pending files: {e}")))?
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
        // A received op whose memory id cannot name a file (`../x`), or
        // whose ids are unbounded, is skipped with a warning and never
        // folded: the server refuses such a push, and a device must not
        // let one replica write outside its memories directory.
        let ops: Vec<Op> = ops
            .iter()
            .filter(|op| match op.validate_received() {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!("sync: received op {} skipped: {e}", op.id);
                    false
                }
            })
            .cloned()
            .collect();
        // An earlier apply cut short is finished first (in the lock), so
        // this one's before/after comparison starts from files that match
        // the fold.
        let (lock, still) = self.lock_for_apply().await?;
        // A file no scan has read yet (a server's own checkout, and a push
        // that arrives before its start-up scan) becomes ops first, stamped
        // at its `updated_at`: a received older copy would replace it.
        if !self.owner_settled().await? && self.has_unscanned_file(&sync, &ops).await? {
            self.settle_owner_locked().await?;
        }
        // This device's own entries are already in its ledger.
        let me = sync.log().device();
        let patches = ledger_patches(ops.iter().filter(|op| op.device() != me).map(|op| &op.body));
        let telemetry = crate::telemetry::replicate::received(&ops, me);
        let applied = tokio::task::spawn_blocking(move || sync.apply_received(&ops))
            .await
            .map_err(|e| StorageError::Validation(format!("op log apply: {e}")))??;
        let outcome = self.write_applied_locked(applied).await?;
        sync_finish_pending(&self.sync, &outcome, &still).await?;
        self.write_ledger_patches(patches).await;
        drop(lock);
        // Outside the store's lock: the usage rollup has its own.
        crate::telemetry::replicate::receive(&self.project_id, &self.project_dir, telemetry).await;
        Ok(outcome)
    }

    /// Append received ledger patches to this project's harvest ledger
    /// (§7.2). Only a project store has a ledger. Best-effort: a failure is
    /// warned, and the op log still holds the patches (a re-bootstrap
    /// writes them again).
    async fn write_ledger_patches(&self, patches: Vec<crate::harvest_state::LedgerPatch>) {
        if patches.is_empty()
            || self.project_id == paths::GLOBAL_PROJECT_ID
            || paths::is_group_id(&self.project_id)
            || !crate::config::load_global_config_or_default()
                .await
                .sync
                .ledger
        {
            return;
        }
        let dir = self.project_dir.clone();
        let res = tokio::task::spawn_blocking(move || {
            crate::harvest_state::append_replicated(&dir, &patches)
        })
        .await;
        match res {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => tracing::warn!("harvest ledger: received entries not written ({e})"),
            Err(e) => tracing::warn!("harvest ledger: received entries not written ({e})"),
        }
    }

    /// Rewind `sync`'s log to its state at `cut` and write every memory's
    /// file as that state has it (a restore to a point in time). `sync` is
    /// passed in, so a store opened with sync off (the restore command) can
    /// rewind its log too. The caller reindexes afterwards.
    pub async fn rewind_to(
        &self,
        sync: std::sync::Arc<super::sync::StoreSync>,
        cut: engram_types::sync::Hlc,
    ) -> Result<ApplyOutcome> {
        let (_lock, still) = self.lock_for_apply().await?;
        let s = sync.clone();
        let applied = tokio::task::spawn_blocking(move || s.rewind(cut))
            .await
            .map_err(|e| StorageError::Validation(format!("op log rewind: {e}")))??;
        let outcome = self.write_applied_locked(applied).await?;
        sync_finish_pending(&Some(sync), &outcome, &still).await?;
        Ok(outcome)
    }

    /// The store's write lock, with any apply cut short finished first
    /// ([`Self::materialize_pending_locked`]), for a path that writes
    /// files from the fold (an apply, re-bootstrap or rewind).
    ///
    /// Returns the memories the repair still could not write, which the
    /// caller keeps in the pending record ([`sync_finish_pending`]).
    pub(super) async fn lock_for_apply(
        &self,
    ) -> Result<(write_lock::WriteLockGuard, HashSet<String>)> {
        let lock = self.write_lock().await?;
        let still = self.materialize_pending_locked().await?;
        Ok((lock, still))
    }

    /// The store's write lock for a local write. Every local write path
    /// takes the lock through here, and two things are settled first:
    ///
    /// - an apply cut short is finished ([`Self::materialize_pending_locked`]):
    ///   a write that read a file the fold is ahead of would diff that stale
    ///   file against the fold and revert the received change (or bring
    ///   back a received delete) on every replica; a memory whose received
    ///   version still could not be written refuses the write
    ///   ([`super::sync::StoreSync::record_writes`]);
    /// - a checkout that has not scanned as the log's owner yet (it took
    ///   the project over, or the log predates the owner stamp) runs that
    ///   first scan now, in new-owner mode ([`Self::scan_external`]): its
    ///   files may be another working tree's older versions. Declared: the
    ///   memories that scan changes are not embedded here (the storage
    ///   crate has no model); `reindex` does it, and `doctor` names any
    ///   left without vectors.
    pub(super) async fn lock_for_local_write(&self) -> Result<write_lock::WriteLockGuard> {
        let (lock, _) = self.lock_for_apply().await?;
        self.settle_owner_locked().await?;
        Ok(lock)
    }

    /// Run the external-change scan when this checkout's first one as the
    /// log's owner has not completed. One stat otherwise. Caller holds the
    /// write lock.
    async fn settle_owner_locked(&self) -> Result<()> {
        if !self.owner_settled().await? {
            self.scan_locked(&super::git_rule::GitProbe::default(), false)
                .await?;
        }
        Ok(())
    }

    /// Whether this checkout's first scan as the log's owner has completed
    /// (true with no log).
    async fn owner_settled(&self) -> Result<bool> {
        let Some(sync) = self.sync.clone() else {
            return Ok(true);
        };
        let dir = self.project_dir.clone();
        tokio::task::spawn_blocking(move || sync.owner_settled(&dir))
            .await
            .map_err(|e| StorageError::Validation(format!("op log: {e}")))?
    }

    /// Whether `ops` are about a memory the fold does not know that has a
    /// file here.
    async fn has_unscanned_file(&self, sync: &super::sync::StoreSync, ops: &[Op]) -> Result<bool> {
        let fold = sync.fold_summary()?;
        let unknown: std::collections::BTreeSet<&str> = ops
            .iter()
            .filter_map(|op| op.body.mem())
            .filter(|id| !fold.live.contains_key(*id) && !fold.deleted.contains(*id))
            .collect();
        let mut listings = super::Listings::exact();
        for dir in [
            self.get_memories_dir(&Visibility::Shared)?,
            self.get_memories_dir(&Visibility::Personal)?,
        ] {
            for id in &unknown {
                if !listings.find(&dir, id).await?.is_empty() {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Finish an apply, re-bootstrap or rewind that stopped between making
    /// its ops durable and writing their files (SS-1): every memory its
    /// pending record names is written from the fold (or removed), then the
    /// record goes. Without it the files stay behind the fold, and the next
    /// external-change scan reads that gap as local edits: a missing file
    /// as a delete, an old file as a revert, both sent to every replica.
    /// One stat when there is nothing pending. Caller holds the write lock.
    ///
    /// A file whose bytes are not what its index row records was changed
    /// outside EngramDB after its last write here (or written by the
    /// interrupted apply itself, with its row not yet refreshed): it is
    /// never overwritten, so an edit made by hand between the stop and the
    /// repair survives (the window between writing the record and
    /// appending the ops included). Its version from before the apply is
    /// kept as its edit base ([`super::sync::StoreSync::edit_base`]), so the
    /// next write of it (the scan's, or a local one) sends only what the
    /// hand edit changed and keeps the received change. Declared: an
    /// interrupted re-bootstrap or rewind records no versions (they would
    /// be the whole store); a file edited by hand before its repair is
    /// diffed against the new state, so its unchanged fields revert what
    /// the re-bootstrap brought for that memory.
    ///
    /// Returns the memories still pending (their file write failed again,
    /// warned): a scan leaves those alone, and a local write of one is
    /// refused.
    pub(super) async fn materialize_pending_locked(&self) -> Result<HashSet<String>> {
        let Some(sync) = self.sync.clone() else {
            return Ok(HashSet::new());
        };
        let s = sync.clone();
        let found = tokio::task::spawn_blocking(move || -> Result<Option<(_, Vec<_>)>> {
            match s.pending()? {
                None => Ok(None),
                Some(p) => s.pending_applied(&p).map(|a| Some((p.bases, a))),
            }
        })
        .await
        .map_err(|e| StorageError::Validation(format!("op log pending files: {e}")))??;
        let Some((bases, mut applied)) = found else {
            return Ok(HashSet::new());
        };
        let mut failed: Vec<String> = Vec::new();
        if !applied.is_empty() {
            let rows: HashMap<String, Option<String>> = self
                .index
                .list_digests()
                .await
                .map_err(StorageError::index("list_digests"))?
                .into_iter()
                .map(|r| (r.memory_id, r.content_sha256))
                .collect();
            let dirs = [
                self.get_memories_dir(&Visibility::Shared)?,
                self.get_memories_dir(&Visibility::Personal)?,
            ];
            let mut listings = super::Listings::exact();
            let mut keep = Vec::with_capacity(applied.len());
            let mut unread: Vec<String> = Vec::new();
            'next: for a in applied {
                for dir in &dirs {
                    for path in listings.find(dir, &a.id).await? {
                        let bytes = match crate::bounded_read::read_memory_file_bytes(&path).await {
                            Ok(bytes) => bytes,
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                            // It may hold an edit made by hand: never
                            // replaced unseen, tried again next time.
                            Err(e) => {
                                tracing::warn!(
                                    "memory {}: {} cannot be read ({e}); a received change \
                                     to it stays pending",
                                    a.id,
                                    path.display()
                                );
                                unread.push(a.id);
                                continue 'next;
                            }
                        };
                        let digest = crate::digest::FileDigest::of(&bytes);
                        let row = rows.get(&a.id).cloned().flatten();
                        if row.as_deref() != Some(digest.sha256.as_str()) {
                            tracing::warn!(
                                "memory {}: its file changed outside EngramDB while a \
                                 received change to it was pending; the file is kept, and \
                                 only what was edited in it is sent",
                                a.id
                            );
                            if let Some(base) = bases.get(&a.id) {
                                sync.set_edit_base(&a.id, base)?;
                            }
                            continue 'next;
                        }
                    }
                }
                keep.push(a);
            }
            applied = keep;
            failed = unread;
        }
        tracing::warn!(
            "{}: an earlier sync apply stopped before writing its files; writing {} \
             memories from the op log",
            self.project_id,
            applied.len()
        );
        let mut outcome = self.write_applied_locked(applied).await?;
        outcome.failed.extend(failed);
        sync_finish_pending(&Some(sync), &outcome, &HashSet::new()).await?;
        Ok(outcome.failed.into_iter().collect())
    }

    /// Re-bootstrap this store from the server's snapshot (§6.11 of the
    /// plan): the log becomes the snapshot plus this device's
    /// unacknowledged ops, and the files, index rows and edges follow the
    /// new fold. Returns what changed on disk and the ops to push again.
    /// The caller runs the external-change scan first, so every local edit
    /// is an op before the log is replaced.
    pub async fn rebootstrap_remote(
        &self,
        snapshot: crate::oplog::Snapshot,
        pulled_seq: u64,
    ) -> Result<(ApplyOutcome, Vec<Op>)> {
        let Some(sync) = self.sync.clone() else {
            return Err(StorageError::Validation(
                "sync is off for this store; there is no op log to re-bootstrap".into(),
            ));
        };
        let (_lock, still) = self.lock_for_apply().await?;
        let (applied, unacked) =
            tokio::task::spawn_blocking(move || sync.rebootstrap(snapshot, pulled_seq))
                .await
                .map_err(|e| StorageError::Validation(format!("op log re-bootstrap: {e}")))??;
        let outcome = self.write_applied_locked(applied).await?;
        sync_finish_pending(&self.sync, &outcome, &still).await?;
        // The ledger follows the new fold: every entry it holds is written
        // again (the ledger's own fold makes that idempotent).
        if let Some(sync) = self.sync.clone() {
            let ledger = sync.with_fold(|c| {
                Ok(c.state()
                    .records
                    .get(crate::harvest_state::LEDGER_RECORD)
                    .cloned()
                    .unwrap_or_default())
            })?;
            let mut patches = Vec::new();
            for (session, r) in ledger {
                if let Some(at) = r.removed {
                    patches.push((session.clone(), at, serde_json::Map::new(), true));
                }
                // One line per clock reading, with every field it set: the
                // ledger's fold couples fields within a line (`memory_ids`
                // sets the count unless the same line gives one).
                let mut by_at: std::collections::BTreeMap<
                    engram_types::sync::Hlc,
                    serde_json::Map<String, serde_json::Value>,
                > = std::collections::BTreeMap::new();
                for (name, f) in r.fields {
                    by_at.entry(f.at).or_default().insert(name, f.val);
                }
                for (at, fields) in by_at {
                    patches.push((session.clone(), at, fields, false));
                }
            }
            self.write_ledger_patches(patches).await;
        }
        Ok((outcome, unacked))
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
        let personal_dir = self.get_memories_dir(&Visibility::Personal)?;
        let sync = self.sync.clone();
        // Exact ids: every id here is a whole id from the fold.
        let mut listings = super::Listings::exact();
        for a in applied {
            // A log written before received ops were checked can hold an id
            // that cannot name a file: it stays in the fold, never on disk.
            if !engram_types::sync::is_path_safe_id(&a.id) {
                tracing::warn!(
                    "memory id {:?} in the op log cannot name a file; not written",
                    a.id
                );
                continue;
            }
            let baseline = match &sync {
                Some(sync) => sync.baseline(&a.id)?,
                None => None,
            };
            // Saved once the file holds it: a baseline the file never had
            // would make the next local write send the file's old values as
            // an edit. Without it the file lacks this change until the next
            // one to the memory, and nothing is reverted.
            let mut new_baseline: Option<Baseline> = None;
            let memory = match (a.memory, baseline) {
                // A git-baselined file (§6.7) keeps the branch's content:
                // only the fields this change touched are patched in, and
                // the result is the new baseline.
                (Some(after), Some(Baseline::File(_))) => match self.get(&a.id).await {
                    Ok(current) => {
                        let patched = rebase_edit(a.before.as_ref(), &after, &current)?;
                        new_baseline = Some(Baseline::File(Box::new(patched.clone())));
                        Some(patched)
                    }
                    Err(StorageError::NotFound(_)) => {
                        if let Some(sync) = &sync {
                            sync.clear_baseline(&a.id)?;
                        }
                        Some(after)
                    }
                    // An unreadable file (a merge conflict): it is left as
                    // it is, with its baseline, until it parses again; the
                    // rest of the batch is written. Declared: the fold is
                    // ahead of that file until the next change to it.
                    Err(e) => {
                        tracing::warn!(
                            "memory {}: its file cannot be read ({e}); the received \
                             change is in the op log but not written to it",
                            a.id
                        );
                        continue;
                    }
                },
                // Git removed the file and sent no tombstone; a remote
                // change writes it back (untracked), and it follows the
                // fold from then on.
                (memory, Some(_)) => {
                    if let Some(sync) = &sync {
                        sync.clear_baseline(&a.id)?;
                    }
                    memory
                }
                (memory, None) => memory,
            };
            match memory {
                Some(memory) => {
                    // Whichever directory holds the file now is the "old"
                    // one, so a visibility change moves it without the
                    // "second copy" warning. With one in both, it is the one
                    // a read takes: the other one's text is moved aside.
                    let shared = listings.find(&shared_dir, &a.id).await?;
                    let personal = listings.find(&personal_dir, &a.id).await?;
                    let old = match (shared.first(), personal.first()) {
                        (Some(s), Some(p)) => match super::cross_dir_winner(s, p).await {
                            super::CrossDirWinner::Shared => Visibility::Shared,
                            super::CrossDirWinner::Personal => Visibility::Personal,
                        },
                        (Some(_), None) => Visibility::Shared,
                        _ => Visibility::Personal,
                    };
                    #[cfg(test)]
                    let injected = test_fail_writes::fails(&a.id);
                    #[cfg(not(test))]
                    let injected = false;
                    let written = if injected {
                        Err(StorageError::Validation("injected write failure".into()))
                    } else {
                        self.write_updated_file_listed(&a.id, &memory, old, Some(&mut listings))
                            .await
                    };
                    match written {
                        Ok(digest) => {
                            if let (Some(sync), Some(b)) = (&sync, &new_baseline) {
                                sync.set_baseline(&a.id, b)?;
                            }
                            digests.insert(a.id.clone(), digest);
                            out.written.push(memory);
                        }
                        // One file that cannot be written (a permission, a
                        // full disk, a name this system refuses) must not
                        // stop the rest of the page: it stays pending.
                        Err(e) => {
                            tracing::warn!(
                                "memory {}: the op log's version was not written ({e}); \
                                 it is tried again before the next write, scan or sync",
                                a.id
                            );
                            out.failed.push(a.id);
                        }
                    }
                }
                None => {
                    if let Some(sync) = &sync {
                        sync.clear_edit_base(&a.id)?;
                    }
                    // A deletion of a memory with no file here (created and
                    // deleted before this store saw it, or removed by hand)
                    // still clears its index rows.
                    match self.delete_files_listed(&a.id, Some(&mut listings)).await {
                        Ok(()) | Err(StorageError::NotFound(_)) => out.deleted.push(a.id),
                        Err(e) => {
                            tracing::warn!(
                                "memory {}: its file was not removed ({e}); it is tried \
                                 again before the next write, scan or sync",
                                a.id
                            );
                            out.failed.push(a.id);
                        }
                    }
                }
            }
        }

        // Every file that failed is recorded pending, whichever path wrote
        // it (an apply, a scan, a local write's neighbours): the repair
        // retries it before the next write, scan or apply, and until then a
        // scan leaves it alone instead of reading its missing or stale file
        // as a local change.
        if let (false, Some(sync)) = (out.failed.is_empty(), sync.clone()) {
            let failed: std::collections::BTreeSet<String> = out.failed.iter().cloned().collect();
            tokio::task::spawn_blocking(move || sync.add_pending(failed))
                .await
                .map_err(|e| StorageError::Validation(format!("op log pending files: {e}")))??;
        }

        if !out.written.is_empty() {
            let ids: Vec<&str> = out.written.iter().map(|m| m.id.as_str()).collect();
            let with_chunks = self
                .index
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
            self.index
                .upsert_batch(&entries)
                .await
                .map_err(StorageError::index("upsert_batch"))?;
            self.sync_edges_locked(&out.written).await?;
        }
        if !out.deleted.is_empty() {
            self.index
                .delete_batch(&out.deleted)
                .await
                .map_err(StorageError::index("delete_batch"))?;
            self.index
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

/// Test-only fault injection: a memory id listed here fails its file write
/// in [`MemoryStore::write_applied_locked`].
#[cfg(test)]
pub(crate) mod test_fail_writes {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    fn set() -> &'static Mutex<HashSet<String>> {
        static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        SET.get_or_init(Default::default)
    }

    pub(crate) fn fail(id: &str) {
        set().lock().unwrap().insert(id.to_string());
    }

    pub(crate) fn heal(id: &str) {
        set().lock().unwrap().remove(id);
    }

    pub(crate) fn fails(id: &str) -> bool {
        set().lock().unwrap().contains(id)
    }
}
