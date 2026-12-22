//! The external-change scan (server plan §6.6, Phase 1.3).
//!
//! A memory file changed outside EngramDB (an editor, a `git checkout`, a
//! restore) has no op yet. The scan finds those changes and turns them into
//! ops, under the store's write lock:
//!
//! 1. Every memory file is read, hashed and parsed (the `reindex` walk).
//! 2. A file is a **candidate change** when its hash differs from the one its
//!    index row records (every EngramDB write stamps the row from the bytes
//!    it wrote), or when the fold does not know its id yet (the store's
//!    memories from before sync was on). A live memory of the fold with no
//!    file is a **candidate delete**. A file that does not parse (a merge
//!    conflict) or cannot be read (a permission, an I/O error, a byte that is
//!    not UTF-8) is reported and produces nothing, and its id is never a
//!    delete; when such a file does not even say whose it is, the scan sends
//!    no delete at all.
//! 3. A candidate in the committed shared directory of a git checkout goes
//!    through the git rule ([`super::git_rule`]): when git made it, it is
//!    **skipped**: no ops, the file becomes the memory's git baseline
//!    ([`Baseline`]), and the index follows the file.
//! 4. Every other candidate is diffed against the fold (a fresh HLC: the
//!    edit is newer than anything this device has seen), appended, and the
//!    index row refreshed. A file the fold would write differently (a hand
//!    edit that names a personal memory from a shared file) is rewritten as
//!    the fold materializes it.
//!
//! Memories the fold holds as deleted are never revived: a restored file
//! stays local (deletes are final, §6.8).
//!
//! Declared limits:
//!
//! - Every file is read, hashed and parsed on every scan (as `reindex`
//!   does); there is no stat cache yet. Measured cost is the `reindex`
//!   parse, about 20 ms per 1,000 memories serially.
//! - A received op's file is never read as a local edit: an apply records
//!   the memories it is about to write (`materialize_pending.json` beside
//!   the log) before its ops are durable, and the scan first finishes an
//!   apply that stopped ([`MemoryStore::materialize_pending_locked`]).
//! - A local write can still leave the fold ahead of its file (a crash
//!   between the op append and the file write); the scan sees an unchanged
//!   row and file and does not repair that.
//! - A missing shared file in a git checkout is a delete only when git shows
//!   that the user removed it ([`git_rule::judge_removals`]). When git gives
//!   no answer the scan sends none, warns, and keeps the reflog position for
//!   the next scan; when git answers but cannot tell, the memory stays live
//!   everywhere and absent here (the real removals this keeps are listed in
//!   `docs/contributors/sync-oplog.md`).
//! - "HEAD moved" is per store and per scan window: a user edit committed in
//!   the same window as a checkout, and clean afterwards, is skipped with
//!   the checkout's changes (the rule as the plan states it).
//!
//! **New-owner mode.** The log records which checkout its last completed
//! scan ran for (`materialize_pending.since`, read from the file on every
//! scan). A checkout's first scan under another stamp runs in one of two
//! modes ([`super::sync::OwnerMode`]):
//!
//! - **Upgrade** (no stamp, or the older `1`: sync just turned on, or a
//!   binary from before the stamp, in the same checkout): a live memory of
//!   the fold with no file is written from the fold, never sent as a
//!   delete (it may be an apply cut short before the pending record
//!   existed). Nothing else changes: a file that differs is a local edit as
//!   always.
//! - **Take-over** (the stamp names another checkout: a hosted copy taken
//!   over, a moved checkout replaced, an entry `ensure_registered`
//!   repointed): missing files are written the same way, the previous
//!   owner's git baselines, edit bases and reflog position are dropped,
//!   and, in a git checkout only, a committed shared file of a live memory
//!   that differs from the fold and that git lists as clean (an older
//!   version from git) becomes the memory's git baseline: not sent, not
//!   overwritten. A modified or untracked file is a local edit, and so is
//!   every differing file outside git or when git cannot answer.
//!
//! A missing shared file that git removed is not written back into the
//! branch: it is recorded as absent. After an upgrade that is the usual
//! removal rule (the HEAD reflog moved since the last scan and git tracked
//! the file before). A take-over has no reflog position of its own, so
//! there a missing file of a memory that any commit on any branch touched
//! (`git log --all`, one call) is absent, and only one git never saw (made
//! on another machine or in the hosted copy) is written; when git cannot
//! answer, it is written (warned). The stamp is written only
//! when the scan completes, so a crash runs it again; a local write in a
//! checkout that has not run it runs it first.
//!
//! The same checkout runs its next scan as a take-over when its working
//! tree may have been replaced: the HEAD reflog no longer continues from
//! the position the last scan recorded (cloned again at the same path, a
//! backup restored onto a fresh clone, or an expired reflog), or a restore
//! marked it (`sync::mark_owner_replaced_in`). A settled scan there would
//! send every file the new tree lacks as a delete and every older file as
//! a revert.
//!
//! Declared: such a first scan restores, rather than deletes, a memory
//! whose file was removed by hand before it (the safe direction: a delete
//! is final on every replica, a restored file can be deleted again).

use super::git_rule::{self, GitProbe, Removal, Removals};
use super::sync::{Applied, Baseline, OwnerMode};
use super::*;

/// What a scan found and did.
#[derive(Debug, Default)]
pub struct ScanReport {
    /// Memories whose change became ops.
    pub replicated: Vec<String>,
    /// Memories whose change git made: no ops, a git baseline recorded.
    pub git_skipped: Vec<String>,
    /// Memories whose file was removed and a `delete` sent.
    pub deleted: Vec<String>,
    /// Memories whose file is gone for a reason not known yet (git gave no
    /// answer or is in the middle of an operation, or a file that may be
    /// theirs cannot be read): nothing was decided, the next scan looks
    /// again.
    pub held: Vec<String>,
    /// Live memories of the op log that this binary cannot materialize (a
    /// newer binary's memory): no op is sent for them, neither a delete for
    /// a missing file nor an edit from a stale one.
    pub unmaterializable: Vec<String>,
    /// Files that did not parse or could not be read: nothing was produced for them.
    pub unparseable: Vec<UnparseableMemoryFile>,
    /// Memories whose index row changed, as their file now reads, for the
    /// caller to embed.
    pub changed: Vec<Memory>,
}

impl ScanReport {
    pub fn is_empty(&self) -> bool {
        self.replicated.is_empty()
            && self.git_skipped.is_empty()
            && self.deleted.is_empty()
            && self.unparseable.is_empty()
    }
}

/// One file the scan read.
struct Found {
    memory: Memory,
    digest: crate::digest::FileDigest,
    shared: bool,
}

impl MemoryStore {
    /// Run the external-change scan with the system `git`. Does nothing
    /// when sync is off for this store.
    pub async fn scan_external(&self) -> Result<ScanReport> {
        self.scan_external_inner(&GitProbe::default(), false).await
    }

    /// [`Self::scan_external`] that also compares every file whose index row
    /// is current with the fold, so an edit made while sync was off (its
    /// row was refreshed, but no op was written) becomes ops too. Parses and
    /// diffs every file: the device sync runs it once per process.
    pub async fn scan_external_full(&self) -> Result<ScanReport> {
        self.scan_external_inner(&GitProbe::default(), true).await
    }

    /// [`Self::scan_external`] with a chosen git binary and timeout.
    pub async fn scan_external_with(&self, git: &GitProbe) -> Result<ScanReport> {
        self.scan_external_inner(git, false).await
    }

    async fn scan_external_inner(&self, git: &GitProbe, full: bool) -> Result<ScanReport> {
        if self.sync.is_none() {
            return Ok(ScanReport::default());
        }
        let _lock = write_lock::acquire_write_lock(&self.project_id).await?;
        self.scan_locked(git, full).await
    }

    /// The scan, under the write lock the caller holds.
    pub(super) async fn scan_locked(&self, git: &GitProbe, full: bool) -> Result<ScanReport> {
        let Some(sync) = self.sync.clone() else {
            return Ok(ScanReport::default());
        };
        // Files an interrupted apply did not write are written first: the
        // gap between them and the fold is not a local edit (SS-1). Those
        // whose write failed again stay pending, and the scan leaves them
        // alone (their file is behind the fold, not edited).
        let still_pending = self.materialize_pending_locked().await?;
        let in_git =
            self.project_id != paths::GLOBAL_PROJECT_ID && !paths::is_group_id(&self.project_id);
        let checkout = if in_git {
            git_rule::Checkout::find(&self.project_dir)
        } else {
            None
        };
        // The first scan of this checkout as the log's owner runs in
        // new-owner mode; see the module docs. Read from the stamp file on
        // every scan (another process may have stamped another checkout).
        // The HEAD reflog and the stashes are read before the files are
        // listed, and that is what is recorded: a checkout or a stash after
        // the listing must be new to the next scan, which is the one that
        // sees its files.
        let (mode, log_before, stashes_before) = {
            let s = sync.clone();
            let dir = self.project_dir.clone();
            let checkout = checkout.clone();
            tokio::task::spawn_blocking(move || -> Result<_> {
                let mut mode = s.owner_mode(&dir)?;
                let log = checkout
                    .as_ref()
                    .map(|co| git_rule::HeadLog::read(&co.git_dir));
                let stashes = checkout.map(|co| git_rule::stash_commits(&co.git_dir));
                // The checkout the log last scanned, but a HEAD reflog that
                // no longer continues from the position that scan recorded:
                // the working tree was cloned again at this path (or the
                // reflog was expired). Its files are not the ones the log's
                // git state describes, so missing and older files must not
                // become deletes and reverts on every replica.
                if mode == OwnerMode::Settled {
                    if let Some(log) = &log {
                        let since = s.reflog_position()?;
                        let check = log.check(since.as_deref());
                        if since.is_some() && check.position.is_some() && check.moved.is_none() {
                            tracing::warn!(
                                "{}: the HEAD reflog does not continue from the last scan \
                                 (cloned again, or the reflog was expired); this scan runs \
                                 as a new owner's and sends no deletes",
                                dir.display()
                            );
                            s.mark_owner_replaced()?;
                            mode = s.owner_mode(&dir)?;
                        }
                    }
                }
                // A take-over: the previous checkout's git baselines, edit
                // bases and reflog position describe another working tree.
                if mode == OwnerMode::TakeOver {
                    s.forget_checkout_state_once()?;
                }
                Ok((mode, log, stashes))
            })
            .await
            .map_err(|e| StorageError::Validation(format!("op log: {e}")))??
        };
        let new_owner = mode != OwnerMode::Settled;
        let take_over = mode == OwnerMode::TakeOver;
        if take_over {
            tracing::info!(
                "{}: first scan since this checkout became the one that syncs project {}",
                self.project_dir.display(),
                self.project_id
            );
        }
        let full = full || take_over;
        let mut report = ScanReport::default();

        // 1. Read every file.
        let shared_dir = paths::memories_dir(&self.project_dir);
        let personal_dir = paths::personal_memories_dir(&self.project_id)?;
        let mut found: HashMap<String, Found> = HashMap::new();
        // A file that cannot be read and whose name holds no known id.
        let mut unidentified = false;
        for (dir, shared) in [(&shared_dir, true), (&personal_dir, false)] {
            let scanned = self.scan_dir(dir, Tidy::Yes).await?;
            unidentified |= scanned.unidentified;
            report.unparseable.extend(scanned.unparseable);
            for (id, memory, digest) in scanned.owned {
                let keep = match found.get(&id) {
                    None => true,
                    // An id in both directories: the one `get` reads.
                    Some(other) => {
                        let (s, p) = if shared {
                            (memory.updated_at, other.memory.updated_at)
                        } else {
                            (other.memory.updated_at, memory.updated_at)
                        };
                        let winner_shared =
                            matches!(cross_dir_rule(Some(s), Some(p)), CrossDirWinner::Shared);
                        winner_shared == shared
                    }
                };
                if keep {
                    found.insert(
                        id,
                        Found {
                            memory,
                            digest,
                            shared,
                        },
                    );
                }
            }
        }
        #[cfg(test)]
        test_after_listing::run();
        // The name counts too: an id that is not a UUID is recovered only
        // while the index holds it.
        let unparseable_ids: HashSet<String> = report
            .unparseable
            .iter()
            .flat_map(|u| [u.id.clone(), stem_id(&u.path).map(str::to_string)])
            .flatten()
            .collect();

        // 2. Candidates.
        let rows: HashMap<String, Option<String>> = self
            .index
            .list_digests()
            .await
            .map_err(StorageError::index("list_digests"))?
            .into_iter()
            .map(|r| (r.memory_id, r.content_sha256))
            .collect();
        let fold = {
            let sync = sync.clone();
            tokio::task::spawn_blocking(move || sync.fold_summary())
                .await
                .map_err(|e| StorageError::Validation(format!("op log fold: {e}")))??
        };
        let mut changed: Vec<String> = Vec::new();
        for (id, f) in &found {
            if fold.deleted.contains(id) || still_pending.contains(id) {
                continue;
            }
            // A file of a type this binary does not know was written by a
            // newer binary, with fields this one cannot read: ops built from
            // it here would lack them. That binary's own scan sends it.
            if !f.memory.type_.is_known() {
                continue;
            }
            let row_matches =
                rows.get(id).cloned().flatten().as_deref() == Some(f.digest.sha256.as_str());
            let candidate = if fold.live.contains_key(id) {
                !row_matches
                    || (full
                        && sync.with_fold(|cache| {
                            Ok(!crate::oplog::convert::write_ops(cache.state(), &f.memory)?
                                .is_empty())
                        })?)
            } else {
                // Unknown to the fold: a memory from before sync was on,
                // unless git brought it and the scan already recorded it
                // as a baseline (then it is a candidate only once edited).
                !(row_matches && matches!(sync.baseline(id)?, Some(Baseline::File(_))))
            };
            if candidate {
                changed.push(id.clone());
            }
        }
        // A take-over: a committed shared file of a memory the fold holds
        // live that differs from the fold may be an older version from git
        // (this working tree never received the later changes). One git
        // lists as clean becomes the memory's git baseline, neither sent nor
        // overwritten; a modified or untracked one is a local edit. Outside
        // git, or when git cannot answer, the usual rules apply (an edit).
        let mut owner_baselined: Vec<String> = Vec::new();
        if let (true, Some(co)) = (take_over, &checkout) {
            let differing: Vec<String> = sync.with_fold(|cache| {
                let mut out = Vec::new();
                for id in &changed {
                    let Some(f) = found.get(id) else { continue };
                    if !f.shared || !fold.live.contains_key(id) {
                        continue;
                    }
                    if !crate::oplog::convert::write_ops(cache.state(), &f.memory)?.is_empty() {
                        out.push(id.clone());
                    }
                }
                Ok(out)
            })?;
            if !differing.is_empty() {
                match git_rule::memory_status(git, co).await {
                    Some(status) => owner_baselined
                        .extend(differing.into_iter().filter(|id| status.is_git_content(id))),
                    None => tracing::warn!(
                        "{}: git cannot say which of {} memory files that differ from the \
                         op log are git's; they are sent as local edits",
                        self.project_dir.display(),
                        differing.len()
                    ),
                }
            }
        }
        // A live memory the fold cannot materialize (a newer binary's field
        // or value) still has this binary's older file: diffing that file
        // against the fold would send ops that undo the newer change on
        // every device. Leave it alone, like the delete below.
        let mut unreadable: HashSet<String> = HashSet::new();
        if !changed.is_empty() {
            unreadable = sync.with_fold(|cache| {
                Ok(changed
                    .iter()
                    .filter(|id| {
                        cache.state().memories.get(*id).is_some_and(|m| m.exists())
                            && !cache.state().deleted.contains_key(*id)
                            && crate::oplog::convert::materialize(cache.state(), id).is_err()
                    })
                    .cloned()
                    .collect())
            })?;
            changed.retain(|id| !unreadable.contains(id));
        }
        changed.sort();
        let mut removed: Vec<String> = Vec::new();
        // In new-owner mode a live memory with no file was never written in
        // this working tree (it took the project over), or its apply was cut
        // short before the pending record existed: it is written from the
        // fold, never sent as a delete (SS-1). After that one scan such a
        // memory is a removal like any other. Declared: that first scan
        // brings back a memory deleted while the log was not attached.
        let mut unwritten: Vec<String> = Vec::new();
        // The whole shared directory is gone (a `git clean`, a wiped or
        // half-restored checkout): no file in it was removed by itself, so
        // its memories are written back too, unless git accounts for them.
        let shared_dir_gone = !shared_dir.try_exists()?;
        // Memories whose shared file git took away before.
        let mut absent: HashSet<String> = HashSet::new();
        for id in fold.live.keys() {
            if found.contains_key(id) || unparseable_ids.contains(id) || still_pending.contains(id)
            {
                continue;
            }
            // An id no file can carry (a log from before received ops were
            // checked): never a file here, so never a delete.
            if !engram_types::sync::is_path_safe_id(id) {
                continue;
            }
            if matches!(sync.baseline(id)?, Some(Baseline::Absent)) {
                // git removed it earlier; still no tombstone, unless the
                // user has been where the file is and removed it there.
                absent.insert(id.clone());
                continue;
            }
            if new_owner || (shared_dir_gone && fold.live[id]) {
                unwritten.push(id.clone());
                continue;
            }
            removed.push(id.clone());
        }
        // A live memory the fold cannot materialize has no file because
        // this binary could not write one (a newer binary's field or type),
        // not because someone removed it. Never a delete: that would erase
        // the memory on every device (deletes are final).
        if !removed.is_empty() {
            let gone: HashSet<String> = sync.with_fold(|cache| {
                Ok(removed
                    .iter()
                    .filter(|id| crate::oplog::convert::materialize(cache.state(), id).is_err())
                    .cloned()
                    .collect())
            })?;
            removed.retain(|id| !gone.contains(id));
            unreadable.extend(gone);
        }
        for id in &unreadable {
            tracing::warn!(
                "memory {id} is live in the op log but this binary cannot read it \
                 (written by a newer engramdb?); its file is left as it is, no op is sent"
            );
        }
        report.unmaterializable = unreadable.into_iter().collect();
        report.unmaterializable.sort();
        removed.sort();
        if unidentified && !removed.is_empty() {
            tracing::warn!(
                "{}: {} memories have no file, but a file here cannot be read and may be \
                 one of theirs (see the warning above); no delete is sent",
                self.project_dir.display(),
                removed.len()
            );
            report.held = std::mem::take(&mut removed);
        }

        // 3. The git rule, for committed shared files of a project store.
        let mut skip: HashSet<String> = owner_baselined.iter().cloned().collect();
        // Whether git answered for every missing file.
        let mut judged_all = true;
        if let Some(co) = &checkout {
            // Read again: what moved HEAD just before or during the listing
            // may be why a file changed or is gone.
            let log = git_rule::HeadLog::read(&co.git_dir);
            let since = sync.reflog_position()?;
            let check = log.check(since.as_deref());
            // Deletes held back keep `since` where it is, and the user's own
            // commits since then must not count as git's.
            let edits_since = sync.edit_reflog_position()?;
            let moved = log.moved_since_later(since.as_deref(), edits_since.as_deref());
            let shared_changes: Vec<&String> = changed
                .iter()
                .filter(|id| found.get(*id).is_some_and(|f| f.shared) && !skip.contains(*id))
                .collect();
            // A missing file that would be written back is git's too when a
            // checkout removed it: it stays absent (no untracked file is
            // written into the branch).
            let mut missing: Vec<String> = Vec::new();
            for id in removed.iter().chain(unwritten.iter()) {
                // Shared in the fold, or a branch's shared version of a
                // memory the fold holds as personal.
                let shared = fold.live.get(id).copied().unwrap_or(false)
                    || matches!(sync.baseline(id)?, Some(Baseline::File(m))
                        if m.visibility == Visibility::Shared);
                if shared {
                    missing.push(id.clone());
                }
            }
            if new_owner || unidentified || since.is_none() || check.entries.is_empty() {
                absent.clear();
            }
            if !absent.is_empty() {
                absent = sync.with_fold(|cache| {
                    Ok(std::mem::take(&mut absent)
                        .into_iter()
                        .filter(|id| crate::oplog::convert::materialize(cache.state(), id).is_ok())
                        .collect())
                })?;
            }
            let moved_changes = moved == Some(true) && !shared_changes.is_empty();
            let judge = !missing.is_empty() || !absent.is_empty();
            let status = if moved_changes || judge {
                git_rule::memory_status(git, co).await
            } else {
                None
            };
            if moved_changes {
                match &status {
                    Some(status) => {
                        for id in shared_changes {
                            if status.is_git_content(id) {
                                skip.insert(id.clone());
                            }
                        }
                    }
                    None => tracing::warn!(
                        "{}: `git status` gave no answer; memory files that changed \
                         since the last scan are sent as local edits",
                        self.project_dir.display()
                    ),
                }
            } else if moved.is_none() && !shared_changes.is_empty() {
                tracing::debug!(
                    "the HEAD reflog under {} cannot be read from the last scan's \
                     position; changes replicate",
                    co.git_dir.display()
                );
            }
            if judge {
                let old_stashes = sync.known_stashes()?;
                let window = git_rule::Window {
                    since: since.as_deref(),
                    check: &check,
                    old_stashes: old_stashes.as_ref(),
                };
                let judged =
                    git_rule::judge_removals(git, co, window, status.as_ref(), &missing, &absent)
                        .await;
                match judged {
                    Removals::Judged(judged) => {
                        // Not even git knows what became of these: a delete
                        // would be final everywhere, so none is sent.
                        let mut unclear: Vec<&str> = Vec::new();
                        let mut wait: Vec<String> = Vec::new();
                        for (id, verdict) in &judged {
                            if absent.contains(id) {
                                if *verdict == Removal::Committed {
                                    removed.push(id.clone());
                                }
                                continue;
                            }
                            match verdict {
                                Removal::Git => {
                                    skip.insert(id.clone());
                                }
                                Removal::Wait if new_owner => {}
                                Removal::Wait => wait.push(id.clone()),
                                Removal::Unclear if removed.contains(id) => {
                                    unclear.push(id);
                                    skip.insert(id.clone());
                                }
                                // Written back, whoever removed it.
                                Removal::Unclear => {}
                                // The directory went with the last file the
                                // user removed through git.
                                Removal::Committed | Removal::Staged
                                    if !new_owner && unwritten.contains(id) =>
                                {
                                    unwritten.retain(|u| u != id);
                                    removed.push(id.clone());
                                }
                                Removal::Committed | Removal::Staged | Removal::ByHand => {}
                            }
                        }
                        if !wait.is_empty() {
                            wait.sort();
                            removed.retain(|id| !wait.contains(id));
                            unwritten.retain(|id| !wait.contains(id));
                            tracing::warn!(
                                "{}: these memory files are gone, but a `git merge --squash`, \
                                 `cherry-pick -n` or `revert -n` may have removed them; no delete is sent before the next \
                                 commit: {}",
                                self.project_dir.display(),
                                wait.join(", ")
                            );
                            report.held = wait;
                        }
                        if !unclear.is_empty() {
                            unclear.sort_unstable();
                            tracing::warn!(
                                "{}: git cannot tell whether these memory files were deleted \
                                 or taken away by git; they \
                                 are kept on every other device, no delete is sent: {}",
                                self.project_dir.display(),
                                unclear.join(", ")
                            );
                        }
                    }
                    // No delete now, and the position stays: the next scan
                    // reads the same reflog entries again.
                    Removals::Hold(why) => {
                        // A new owner's first scan sends no delete anyway; it
                        // writes what it lacks.
                        judged_all = new_owner;
                        if !new_owner && missing.is_empty() {
                            // Gone for longer, most likely on another branch.
                            tracing::debug!(
                                "{}: {why}; the next scan looks again for memories you \
                                 deleted on another branch",
                                self.project_dir.display()
                            );
                        } else if !new_owner {
                            report.held.extend(missing);
                            report.held.sort();
                            removed.retain(|id| !report.held.contains(id));
                            unwritten.retain(|id| !report.held.contains(id));
                            tracing::warn!(
                                "{}: {} memory files are gone, but {why}; no delete is sent, \
                                 the next scan looks again",
                                self.project_dir.display(),
                                report.held.len()
                            );
                        }
                    }
                }
            }
        }

        // A take-over has no reflog position to tell what a checkout
        // removed (it belonged to the previous checkout). A missing file of
        // a memory that git knows of (any commit on any branch touched it)
        // is git's business in this working tree: it stays absent, never
        // written back as an untracked file. One never committed anywhere
        // (written on another machine or the hosted copy) is written.
        if let (true, Some(co)) = (take_over, &checkout) {
            let missing: Vec<String> = unwritten
                .iter()
                .filter(|id| fold.live.get(*id).copied().unwrap_or(false) && !skip.contains(*id))
                .cloned()
                .collect();
            if !missing.is_empty() {
                match git_rule::memory_ids_in_history(git, co).await {
                    Some(known) => {
                        skip.extend(missing.into_iter().filter(|id| known.contains(id)));
                    }
                    None => tracing::warn!(
                        "{}: git cannot say which of {} missing memory files it knows of; \
                         they are written from the op log",
                        self.project_dir.display(),
                        missing.len()
                    ),
                }
            }
        }

        // 4a. Skipped changes: a baseline, and the index follows the file.
        let mut rows_to_write: Vec<(Memory, crate::digest::FileDigest)> = Vec::new();
        for id in changed.iter().filter(|id| skip.contains(*id)) {
            let f = &found[id];
            sync.set_baseline(id, &Baseline::File(Box::new(f.memory.clone())))?;
            rows_to_write.push((f.memory.clone(), f.digest.clone()));
            report.git_skipped.push(id.clone());
        }
        let mut gone_rows: Vec<String> = Vec::new();
        for id in removed
            .iter()
            .chain(unwritten.iter())
            .filter(|id| skip.contains(*id))
        {
            sync.set_baseline(id, &Baseline::Absent)?;
            gone_rows.push(id.clone());
            report.git_skipped.push(id.clone());
        }
        // Only now that every removal of git's is recorded: a scan that
        // stops before it must find the same reflog entries again, or it
        // would read those removals as the user's.
        let judged_all = judged_all && report.held.is_empty();
        if let (Some(stashes), true) = (&stashes_before, judged_all) {
            if sync.known_stashes()?.as_ref() != Some(stashes) {
                sync.set_known_stashes(stashes)?;
            }
        }
        if let Some(position) = log_before.and_then(|log| log.position()) {
            if judged_all {
                sync.set_reflog_position(&position)?;
            }
            sync.set_edit_reflog_position(&position)?;
        }

        // 4b. Replicated changes.
        let posts: Vec<Memory> = changed
            .iter()
            .filter(|id| !skip.contains(*id))
            .map(|id| found[id].memory.clone())
            .collect();
        let mut applied: Vec<Applied> = Vec::new();
        unwritten.retain(|id| !skip.contains(id));
        // The branch's version went with the file, so the fold's is written:
        // `pending_applied` leaves out what has a baseline.
        for id in &unwritten {
            sync.clear_baseline(id)?;
        }
        if !unwritten.is_empty() {
            let s = sync.clone();
            let pending = super::sync::Pending {
                ids: unwritten.iter().cloned().collect(),
                ..Default::default()
            };
            let fill = tokio::task::spawn_blocking(move || s.pending_applied(&pending))
                .await
                .map_err(|e| StorageError::Validation(format!("op log fold: {e}")))??;
            // Only the memories themselves: `pending_applied` adds their
            // neighbours, whose files are not missing.
            let unwritten: HashSet<&String> = unwritten.iter().collect();
            applied.extend(fill.into_iter().filter(|a| unwritten.contains(&a.id)));
        }
        if !posts.is_empty() {
            let recorded = {
                let sync = sync.clone();
                let posts = posts.clone();
                tokio::task::spawn_blocking(move || sync.record_writes(&posts))
                    .await
                    .map_err(|e| StorageError::Validation(format!("op log append: {e}")))??
            };
            for (post, canonical) in posts.iter().zip(recorded.posts) {
                let f = &found[&post.id];
                if serde_json::to_value(&canonical).ok() == serde_json::to_value(post).ok() {
                    rows_to_write.push((post.clone(), f.digest.clone()));
                } else {
                    applied.push(Applied {
                        id: post.id.clone(),
                        before: None,
                        memory: Some(canonical),
                    });
                }
                report.replicated.push(post.id.clone());
            }
            applied.extend(recorded.neighbours);
        }
        let mut deletes: Vec<String> = removed
            .iter()
            .filter(|id| !skip.contains(*id))
            .cloned()
            .collect();
        // The files were listed before everything above. One that is back
        // (an editor that saves through a rename, a checkout) is not gone.
        if !deletes.is_empty() {
            let mut back: HashSet<String> = HashSet::new();
            for dir in [&shared_dir, &personal_dir] {
                let mut entries = match async_fs::read_dir(dir).await {
                    Ok(entries) => entries,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e.into()),
                };
                while let Some(entry) = entries.next_entry().await? {
                    let path = entry.path();
                    if path.extension().is_some_and(|e| e == "md") {
                        back.extend(stem_id(&path).map(str::to_string));
                    }
                }
            }
            deletes.retain(|id| !back.contains(id));
        }
        if !deletes.is_empty() {
            let neighbours = {
                let sync = sync.clone();
                let deletes = deletes.clone();
                tokio::task::spawn_blocking(move || sync.record_deletes(&deletes))
                    .await
                    .map_err(|e| StorageError::Validation(format!("op log append: {e}")))??
            };
            for id in &deletes {
                sync.clear_baseline(id)?;
            }
            applied.extend(neighbours);
            gone_rows.extend(deletes.iter().cloned());
            report.deleted = deletes;
        }

        // 5. Files and index.
        if !rows_to_write.is_empty() {
            let ids: Vec<&str> = rows_to_write.iter().map(|(m, _)| m.id.as_str()).collect();
            let with_chunks = self
                .index
                .memory_ids_with_chunks(&ids)
                .await
                .map_err(StorageError::index("memory_ids_with_chunks"))?;
            let entries: Vec<IndexEntry> = rows_to_write
                .iter()
                .map(|(m, d)| {
                    let mut e = IndexEntry::for_file(m, d);
                    e.has_embedding = with_chunks.contains(&m.id);
                    e
                })
                .collect();
            self.index
                .upsert_batch(&entries)
                .await
                .map_err(StorageError::index("upsert_batch"))?;
            let memories: Vec<Memory> = rows_to_write.into_iter().map(|(m, _)| m).collect();
            self.sync_edges_locked(&memories).await?;
            report.changed.extend(memories);
        }
        if !gone_rows.is_empty() {
            self.index
                .delete_batch(&gone_rows)
                .await
                .map_err(StorageError::index("delete_batch"))?;
            self.index
                .delete_chunks_batch(&gone_rows)
                .await
                .map_err(StorageError::index("delete_chunks_batch"))?;
            self.delete_edges_locked(&gone_rows).await?;
        }
        if !applied.is_empty() {
            // A file that fails is recorded pending by the write path: the
            // repair retries it and later scans leave it alone (never a
            // delete), so the scan still counts as complete.
            let outcome = self.write_applied_locked(applied).await?;
            report.changed.extend(outcome.written);
        } else if !report.is_empty() {
            self.update_manifest_stats().await?;
        }
        // Only now is this checkout's first scan as owner complete: a crash
        // before here runs it again in new-owner mode. A file it could not
        // write back stays pending (above), which keeps a settled scan from
        // reading its absence as a delete.
        if new_owner {
            let s = sync.clone();
            let dir = self.project_dir.clone();
            tokio::task::spawn_blocking(move || s.stamp_owner(&dir))
                .await
                .map_err(|e| StorageError::Validation(format!("op log: {e}")))??;
        }
        Ok(report)
    }
}

/// Test-only: what happens between the listing of the files and the reads of
/// git after it. Runs once.
#[cfg(test)]
pub(crate) mod test_after_listing {
    type Hook = Box<dyn FnOnce() + Send>;
    static HOOK: std::sync::Mutex<Option<Hook>> = std::sync::Mutex::new(None);

    pub(crate) fn set(hook: impl FnOnce() + Send + 'static) {
        *HOOK.lock().unwrap() = Some(Box::new(hook));
    }

    pub(super) fn run() {
        let hook = HOOK.lock().unwrap().take();
        if let Some(hook) = hook {
            hook();
        }
    }
}
