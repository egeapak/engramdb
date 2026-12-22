//! Opening and initializing stores: project, global and group, writable and read-only.

use super::*;

/// Refuse a project store whose `.engramdb` or `.engramdb/memories` is a
/// link (on Windows also a junction).
///
/// Both are committed with a repository, so a clone could name another
/// project's directory there: this project's queries would return that
/// project's memories, and `update`, `delete` and `gc` would change its
/// files, with no cross-project gate in the way because the caller named no
/// other project. Links above `.engramdb` (a linked checkout, a linked
/// `hosted/<id>`) are the user's own and stay fine. The global and group
/// stores are not checked: nothing under the data directory comes from a
/// repository.
///
/// Checked by path at every project open, and again each time the store got
/// its write lock ([`MemoryStore::write_lock`]). Declared limits: a link put
/// there after the open is seen by the next open or write only (the daemon
/// asks again before it reuses a cached store). A single linked memory *file*
/// does not stop the open: it does not read (`bounded_read`).
pub fn refuse_linked_store(project_dir: &Path) -> Result<()> {
    for dir in [
        paths::project_dir(project_dir),
        paths::memories_dir(project_dir),
    ] {
        match std::fs::symlink_metadata(&dir) {
            Ok(meta) if crate::state_file::is_link(&meta) => {
                return Err(StorageError::Validation(format!(
                    "{} is a link, so this store is not opened: a repository can commit a \
                     link that leads to another project's memories. Replace the link with a \
                     real directory; to share memories between projects, use \
                     `engramdb groups subscribe` or `engramdb projects link`",
                    dir.display()
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

impl MemoryStore {
    /// This store's write lock. Refuses a store that became a link since it
    /// was opened, or while this waited.
    pub(super) async fn write_lock(&self) -> Result<write_lock::WriteLockGuard> {
        let lock = write_lock::acquire_write_lock(&self.project_id).await?;
        if !self.is_global() && !self.is_group() {
            refuse_linked_store(&self.project_dir)?;
        }
        Ok(lock)
    }

    /// Initialize a new EngramDB store in the given directory.
    ///
    /// Idempotent: re-running `init` on an already-initialized project is
    /// safe. Existing `manifest.toml` (created_at, stats, parent link,
    /// embedding fingerprint) and `config.toml` (user-customized provider /
    /// dimensions / NLI / rerank settings) are never overwritten; only
    /// missing pieces are created.
    pub async fn init(dir: &Path, registry: &dyn RegistryBackend) -> Result<Self> {
        let engramdb_dir = paths::project_dir(dir);
        refuse_linked_store(dir)?;

        // Compute the project ID up front so concurrent inits serialize on
        // the per-project advisory write lock. The lock file lives under the
        // *global* data dir (`projects/<id>/write.lock`), and
        // `acquire_write_lock` creates that directory itself, so there is no
        // bootstrap-ordering problem with the project dirs created below.
        let project_id = project_id::compute_project_id(dir);
        let _lock = write_lock::acquire_write_lock(&project_id).await?;
        // The wait can be long.
        refuse_linked_store(dir)?;

        // A `.engramdb/` made again where the op log last scanned one (a
        // `git clean -fdx`, a deleted folder): the memories it lacks were
        // not deleted one by one, so the next scan must not send them as
        // deletes. Marked before the directory exists: an `init` cut short
        // must not leave an unmarked one.
        if !engramdb_dir.try_exists()? {
            let (id, checkout) = (project_id.clone(), dir.to_path_buf());
            tokio::task::spawn_blocking(move || sync::checkout_made_again(&id, &checkout))
                .await
                .map_err(|e| StorageError::Validation(format!("op log: {e}")))??;
        }

        // Create directory structure (create_dir_all is idempotent)
        async_fs::create_dir_all(&engramdb_dir).await?;
        async_fs::create_dir_all(paths::memories_dir(dir)).await?;

        // Create manifest.toml only if missing. Re-running `init` must not
        // reset created_at / stats / parent_project_id, and critically must
        // not drop the embedding fingerprint (that would flip the store to
        // Untracked and defeat the model-swap corruption guard).
        let manifest_path = engramdb_dir.join("manifest.toml");
        if !manifest_path.exists() {
            let project_name = dir
                .canonicalize()
                .unwrap_or_else(|_| dir.to_path_buf())
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "unnamed-project".to_string());
            let manifest = manifest::Manifest {
                project: project_name,
                ..Default::default()
            };
            manifest::save_manifest(&manifest_path, &manifest).await?;
        }

        write_state_gitignore(&engramdb_dir).await;

        // Create the placeholder config.toml only if missing — never clobber
        // a user-customized config (a dimensions change alone would make the
        // next open build LanceIndex against an incompatible chunks table).
        let config_path = engramdb_dir.join("config.toml");
        create_if_missing(
            &config_path,
            "# EngramDB configuration\n# See documentation for available settings\n",
        )
        .await?;

        // Create global LanceDB directory
        let index_path = crate::backend::index_dir(&paths::lancedb_dir(&project_id)?);
        paths::ensure_private_parent(&index_path)?;
        async_fs::create_dir_all(&index_path).await?;

        // Load config to get embedding dimensions
        let config = match load_config(&config_path).await {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    "Failed to load config from {}, using defaults: {}",
                    config_path.display(),
                    e
                );
                engram_types::EngramConfig::default()
            }
        };

        // Initialize LanceIndex with configured dimensions
        let index = MemoryIndex::new(&index_path, config.embeddings.dimensions)
            .await
            .map_err(StorageError::index("init"))?;

        // Create personal directories
        async_fs::create_dir_all(paths::personal_memories_dir(&project_id)?).await?;

        // Update registry. `update` keeps the first registration: if another
        // still-existing checkout already owns this project ID (two clones of
        // the same remote), the entry continues to point at it.
        registry.update(dir, &project_id).await?;

        // Surface the shared-ID situation loudly at init time. Destructive
        // index operations are additionally guarded in `reindex`; `doctor`
        // reports it as a warning check.
        if let Ok(reg) = registry.load().await {
            if let Some(other) = super::registry::conflicting_checkout_path(&reg, &project_id, dir)
            {
                tracing::warn!(
                    "Project ID {} is already registered to another checkout at {} — \
                     both checkouts share one index; see `engramdb doctor`",
                    project_id,
                    other.display()
                );
            }
        }

        let sync = Self::open_sync(&project_id, dir, Some(registry)).await?;
        let store = Self {
            project_dir: dir.to_path_buf(),
            project_id,
            index,
            sync,
        };
        let older = store
            .import_lance_if_due(&paths::lancedb_dir(&store.project_id)?, Some(&_lock), false)
            .await;
        // Release the init lock before migrating: the schema migration runs a
        // reindex, which re-acquires the per-project write lock (a second
        // acquire in this process would deadlock).
        drop(_lock);
        let owed = store.index.memories_schema_was_behind();
        store.migrate_schema_if_needed().await?;
        store.index_older_process_writes(older, owed).await;
        Ok(store)
    }

    /// Initialize the global memory store.
    ///
    /// The global store lives under `<global_data_dir>/global/` and mirrors
    /// a normal project layout (`.engramdb/memories/`, `manifest.toml`, etc.)
    /// so all `MemoryStore` methods work unchanged.
    pub async fn init_global() -> Result<Self> {
        let global_dir = paths::global_store_dir()?;
        let engramdb_dir = paths::project_dir(&global_dir);

        // Serialize lazy creation on the advisory write lock (as `init`/
        // `init_group` do): the everyone/global store is also created lazily on
        // first open, so concurrent first-writers must not race on table
        // creation.
        let _lock = write_lock::acquire_write_lock(paths::GLOBAL_PROJECT_ID).await?;

        async_fs::create_dir_all(&engramdb_dir).await?;
        async_fs::create_dir_all(paths::memories_dir(&global_dir)).await?;

        // Create manifest
        let manifest_path = engramdb_dir.join("manifest.toml");
        if !manifest_path.exists() {
            let manifest = manifest::Manifest {
                project: "global".to_string(),
                ..Default::default()
            };
            manifest::save_manifest(&manifest_path, &manifest).await?;
        }

        // Create empty config if missing
        let config_path = engramdb_dir.join("config.toml");
        create_if_missing(
            &config_path,
            "# EngramDB global configuration\n# See documentation for available settings\n",
        )
        .await?;

        let config: engram_types::EngramConfig = load_config_or_default(&config_path).await;
        Self::open_writable_at(
            global_dir,
            paths::GLOBAL_PROJECT_ID.to_string(),
            &paths::global_lancedb_dir()?,
            &config,
            "global init",
            Some(_lock),
        )
        .await
    }

    /// Open the global memory store, creating it if necessary.
    pub async fn open_global() -> Result<Self> {
        let global_dir = paths::global_store_dir()?;
        let engramdb_dir = paths::project_dir(&global_dir);

        if !engramdb_dir.exists() {
            return Self::init_global().await;
        }

        let config_path = engramdb_dir.join("config.toml");
        let config: engram_types::EngramConfig = load_config_or_default(&config_path).await;
        Self::open_writable_at(
            global_dir,
            paths::GLOBAL_PROJECT_ID.to_string(),
            &paths::global_lancedb_dir()?,
            &config,
            "global open",
            None,
        )
        .await
    }

    /// Returns `true` if this store is the global memory store.
    pub fn is_global(&self) -> bool {
        self.project_id == paths::GLOBAL_PROJECT_ID
    }

    /// Initialize a named group memory store.
    ///
    /// A *group store* is the generalization of the global store: an ordinary
    /// machine-local store shared by a set of subscribed projects (see the
    /// multi-project-memories design). It lives under
    /// `<global_data_dir>/groups/<group_id>/` and mirrors a normal project
    /// layout so all `MemoryStore` methods work unchanged — this is a
    /// near-verbatim copy of [`init_global`](Self::init_global) rooted at the
    /// group paths, with `project_id = group_id` and a `group:<id>` manifest
    /// name so a group store is self-describing on disk.
    pub async fn init_group(group_id: &str) -> Result<Self> {
        let group_dir = paths::group_store_dir(group_id)?;
        let engramdb_dir = paths::project_dir(&group_dir);

        // Serialize lazy creation on the per-store advisory write lock, exactly
        // as `init` does. Group stores are created lazily on first open (from a
        // query fan-in or a `--group` write), so two concurrent multi-repo
        // sessions can race here on LanceDB table creation without it — the
        // loser would get a hard "table create failed". `acquire_write_lock`
        // creates its own lock dir, so there is no bootstrap-ordering problem.
        let _lock = write_lock::acquire_write_lock(group_id).await?;

        async_fs::create_dir_all(&engramdb_dir).await?;
        async_fs::create_dir_all(paths::memories_dir(&group_dir)).await?;

        // Create manifest
        let manifest_path = engramdb_dir.join("manifest.toml");
        if !manifest_path.exists() {
            let manifest = manifest::Manifest {
                project: format!("group:{group_id}"),
                ..Default::default()
            };
            manifest::save_manifest(&manifest_path, &manifest).await?;
        }

        // Create empty config if missing
        let config_path = engramdb_dir.join("config.toml");
        create_if_missing(
            &config_path,
            "# EngramDB group configuration\n# See documentation for available settings\n",
        )
        .await?;

        let config: engram_types::EngramConfig = load_config_or_default(&config_path).await;
        Self::open_writable_at(
            group_dir,
            group_id.to_string(),
            &paths::group_lancedb_dir(group_id)?,
            &config,
            "group init",
            Some(_lock),
        )
        .await
    }

    /// Open a named group memory store, creating it if necessary.
    pub async fn open_group(group_id: &str) -> Result<Self> {
        let group_dir = paths::group_store_dir(group_id)?;
        let engramdb_dir = paths::project_dir(&group_dir);

        if !engramdb_dir.exists() {
            return Self::init_group(group_id).await;
        }

        let config_path = engramdb_dir.join("config.toml");
        let config: engram_types::EngramConfig = load_config_or_default(&config_path).await;
        Self::open_writable_at(
            group_dir,
            group_id.to_string(),
            &paths::group_lancedb_dir(group_id)?,
            &config,
            "group open",
            None,
        )
        .await
    }

    /// Returns `true` if this store is a named group memory store.
    pub fn is_group(&self) -> bool {
        paths::is_group_id(&self.project_id)
    }

    /// Open an existing EngramDB store.
    pub async fn open(dir: &Path) -> Result<Self> {
        let engramdb_dir = paths::project_dir(dir);

        if !engramdb_dir.exists() {
            return Err(StorageError::NotInitialized);
        }
        refuse_linked_store(dir)?;

        // Backfill on open, not just on init: every store created before the
        // `.gitignore` existed would otherwise keep `state/` tracked forever,
        // and nobody re-runs `init` on an existing project. `state/` now holds
        // the harvest ledger — session ids and free-text review notes — so
        // leaving it committable is exactly the leak the file exists to stop.
        // Cheap and idempotent: it returns immediately when the file is there.
        write_state_gitignore(&engramdb_dir).await;

        // Compute project ID
        let project_id = project_id::compute_project_id(dir);

        // Load config to get embedding dimensions
        let config_path = engramdb_dir.join("config.toml");
        let config = match load_config(&config_path).await {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(
                    "Failed to load config from {}, using defaults: {}",
                    config_path.display(),
                    e
                );
                engram_types::EngramConfig::default()
            }
        };

        // Open (or create) global LanceDB. Every open (the hot path for all
        // CLI commands and the MCP server) must migrate a store that predates
        // the current schema, exactly like the init/global paths — otherwise
        // reads that project the new columns fail and writes hit a schema
        // mismatch on an un-upgraded table. `open_writable_at` does both.
        let lance_path = paths::lancedb_dir(&project_id)?;
        Self::open_writable_at(
            dir.to_path_buf(),
            project_id,
            &lance_path,
            &config,
            "open",
            None,
        )
        .await
    }

    /// The tail every writable open but [`Self::init`] shares: create the
    /// LanceDB directory (owner-only parent), open the index at the
    /// configured width, then migrate the schema if it is behind.
    ///
    /// `lock` is the store's write lock when the caller holds it (the lazy
    /// creation paths). It is released after the index is open and before
    /// the migration, because the migration's reindex re-acquires it and a
    /// second acquire in this process would deadlock.
    ///
    /// The config is the caller's: [`Self::open`] and the shared-store opens
    /// load it with different fallbacks and warnings. `init` is not routed
    /// here because its registry write sits between the index open and the
    /// migration, and moving the index open after it would change what a
    /// failed init leaves behind.
    async fn open_writable_at(
        project_dir: PathBuf,
        project_id: String,
        lance_path: &Path,
        config: &engram_types::EngramConfig,
        what: &'static str,
        lock: Option<write_lock::WriteLockGuard>,
    ) -> Result<Self> {
        let index_path = crate::backend::index_dir(lance_path);
        paths::ensure_private_parent(&index_path)?;
        async_fs::create_dir_all(&index_path).await?;
        let index = MemoryIndex::new(&index_path, config.embeddings.dimensions)
            .await
            .map_err(StorageError::index(what))?;
        let sync = Self::open_sync(&project_id, &project_dir, None).await?;
        let store = Self {
            project_dir,
            project_id,
            index,
            sync,
        };
        let older = store
            .import_lance_if_due(lance_path, lock.as_ref(), false)
            .await;
        drop(lock);
        let owed = store.index.memories_schema_was_behind();
        store.migrate_schema_if_needed().await?;
        store.index_older_process_writes(older, owed).await;
        Ok(store)
    }

    /// Imports what an older binary left in the store's `lancedb/` folder
    /// into its LMDB environments (plan phase 3), when that folder exists
    /// and was never imported or changed since: the vectors under the write
    /// lock (`held` when the caller holds it), before the rebuild of the
    /// rows; the other tables under the import's own lock, skipped when
    /// another process holds it. Never
    /// fails the open: a failure is warned and the import is tried again by
    /// a later open ([`crate::backend::lmdb::lance_import`]).
    ///
    /// `retry_now` also reads the tables a failed or refused read left out
    /// (`lance_import::due`).
    ///
    /// Returns the fingerprint of the LanceDB `memories` table when the rows
    /// here are not known to follow it for this checkout's files
    /// (`lance_import::rows_due`), for [`Self::index_older_process_writes`].
    async fn import_lance_if_due(
        &self,
        lance_path: &Path,
        held: Option<&write_lock::WriteLockGuard>,
        retry_now: bool,
    ) -> Option<String> {
        #[cfg(feature = "store-lmdb")]
        {
            use crate::backend::lmdb::lance_import;
            let mut rows_moved = None;
            let run = async {
                let checkout = lance_import::checkout_key(&self.project_dir);
                rows_moved = lance_import::rows_due(lance_path, &self.index, &checkout).await?;
                let Some(due) = lance_import::due(lance_path, &self.index, retry_now).await? else {
                    return Ok(None);
                };
                let mut report: Option<lance_import::ImportReport> = None;
                // The vectors first, under the store's write lock: the
                // rebuild of the rows that follows must find them.
                if due.contains_key("chunks") {
                    let _own = match held {
                        Some(_) => None,
                        None => Some(self.write_lock().await?),
                    };
                    // Looked at again under the lock: another process may
                    // have imported meanwhile.
                    if let Some(tables) = lance_import::due(lance_path, &self.index, retry_now)
                        .await?
                        .map(|t| lance_import::only(t, |name| name == "chunks"))
                        .filter(|t| !t.is_empty())
                    {
                        // A re-import keeps only memories whose file is
                        // here (see `import_vectors`), unless another clone
                        // shares the index: its files are not here.
                        let shared = lance_import::followed_elsewhere(&self.index, &checkout)
                            .await?
                            || self.checkout_conflict().await.is_some();
                        let file_ids = if shared {
                            None
                        } else {
                            Some(self.list_file_ids().await?.into_iter().collect())
                        };
                        let r = lance_import::run(
                            lance_path,
                            &self.index,
                            &self.project_id,
                            &self.project_dir,
                            tables,
                            file_ids,
                        )
                        .await?;
                        report = Some(r);
                    }
                }
                // The other tables live in their own environments and need
                // no store lock: under the import's own lock, which a hook
                // never waits for (the holder copies them).
                if due.keys().any(|name| name != "chunks") {
                    let Some(_import) = lance_import::lock(lance_path).await else {
                        return Ok(report);
                    };
                    if let Some(tables) = lance_import::due(lance_path, &self.index, retry_now)
                        .await?
                        .map(|t| lance_import::only(t, |name| name != "chunks"))
                        .filter(|t| !t.is_empty())
                    {
                        let r = lance_import::run(
                            lance_path,
                            &self.index,
                            &self.project_id,
                            &self.project_dir,
                            tables,
                            None,
                        )
                        .await?;
                        report = Some(match report {
                            Some(mut first) => {
                                first.merge(r);
                                first
                            }
                            None => r,
                        });
                    }
                }
                Ok(report)
            };
            let result: anyhow::Result<Option<lance_import::ImportReport>> = run.await;
            match result {
                Ok(Some(r)) => tracing::info!(
                    "imported {}'s LanceDB data into LMDB ({}): vectors of {} memories, {} \
                     conversations, {} telemetry rows{}",
                    lance_path.display(),
                    if r.first { "first import" } else { "again" },
                    r.vectors,
                    r.conversations,
                    r.telemetry.total(),
                    match (r.failed.is_empty(), r.retry.is_empty()) {
                        (true, true) => String::new(),
                        _ => format!(
                            "; not read: [{}]; to try again: [{}]",
                            r.failed.join(", "),
                            r.retry.join(", ")
                        ),
                    }
                ),
                Ok(None) => {}
                Err(e) => tracing::warn!(
                    "importing {}'s LanceDB data into LMDB failed: {e:#}; a later open tries \
                     again",
                    lance_path.display()
                ),
            }
            rows_moved
        }
        #[cfg(not(feature = "store-lmdb"))]
        {
            let _ = (lance_path, held, retry_now);
            None
        }
    }

    /// Adds the rows of the memories written here since this checkout last
    /// followed the LanceDB `memories` table (`moved`, from
    /// [`Self::import_lance_if_due`]): an older process still running after
    /// the upgrade writes to the files and to `lancedb/` only
    /// ([`Self::index_new_files`], which removes nothing). A second clone
    /// that shares the index comes here at its first open too, since each
    /// checkout is recorded on its own: the rebuild by the first one could
    /// not see its files. Nothing but the record when the open just rebuilt
    /// every row (`owed`: it was due before the migration ran, and is not any
    /// more).
    ///
    /// Runs after the migration, without the write lock (the pass takes it,
    /// so it waits for a write the older process has under way). Never fails
    /// the open: a failure is warned and tried again by an open an hour
    /// later. The attempt is recorded before the pass, so one that is killed
    /// (a hook's timeout), or an index that cannot be written, does not cost
    /// every open a pass over the files.
    async fn index_older_process_writes(&self, moved: Option<String>, owed: bool) {
        #[cfg(feature = "store-lmdb")]
        if let Some(fp) = moved {
            use crate::backend::lmdb::lance_import;
            let rebuilt = owed && !self.index.memories_schema_was_behind();
            let checkout = lance_import::checkout_key(&self.project_dir);
            let done = async {
                if !rebuilt {
                    lance_import::record_rows_try(&self.index, &checkout).await?;
                    let n = self.index_new_files().await?;
                    tracing::info!(
                        "looked for memories an older engramdb or another clone wrote to {}: \
                         {n} rows added or brought up to date",
                        self.project_dir.display()
                    );
                }
                lance_import::record_rows(&self.index, fp, &checkout).await
            };
            if let Err(e) = done.await {
                tracing::warn!(
                    "indexing the memories written to {} since the upgrade failed: {e:#}; an \
                     open an hour from now tries again, or run `engramdb reindex`",
                    self.project_dir.display()
                );
            }
        }
        #[cfg(not(feature = "store-lmdb"))]
        let _ = (moved, owed);
    }

    /// Reads again what an upgraded store's LanceDB import could not read
    /// or left out: an explicit `reindex`, before it rebuilds the rows. An
    /// open tries a failed table again only an hour after the failure. The
    /// caller must not hold the write lock. A failure is warned and stays
    /// recorded for `doctor`; a store with nothing left out does no work.
    pub async fn retry_lance_import(&self) {
        let Ok(data_dir) = paths::store_data_dir(&self.project_id) else {
            return;
        };
        self.import_lance_if_due(&data_dir.join("lancedb"), None, true)
            .await;
    }

    /// The op log of a writable open, when the global settings turn sync on
    /// for this store ([`sync::open_for`]). Blocking file IO, run on the
    /// blocking pool.
    ///
    /// A project store's log is attached only in the checkout that owns the
    /// project id in the registry (SS-2): two clones of one remote share
    /// the id, so they would share one log and one fold while each has its
    /// own `.engramdb/memories/`. Received ops are written to the owning
    /// checkout only, so a scan or a write from another clone would read
    /// every memory it lacks as a delete and every older file as a revert,
    /// and send them to every replica. The other clone opens with sync off
    /// (warned once per process; `doctor` names it): its writes are not
    /// replicated, and its shared files travel by git.
    ///
    /// Ownership is settled by [`super::registry::claim_sync_owner`]: with
    /// no entry no checkout syncs (fail closed until `init` or
    /// `ensure_registered` registers one; the hosted copy needs none), one
    /// whose registered path is gone or no longer a store takes the entry
    /// over under the registry lock (the moved-checkout case: only the
    /// first clone to open does; a path on an unmounted drive is not gone),
    /// and a real checkout takes the entry over from a hosted copy
    /// (`sync attach-project`). A checkout that took over runs its first
    /// external-change scan in new-owner mode (`store::scan`), which writes
    /// what it lacks from the fold and keeps git's older files as
    /// baselines; nothing is written at open. A registry that cannot be
    /// read leaves sync off (fail closed).
    async fn open_sync(
        project_id: &str,
        checkout: &Path,
        registry: Option<&dyn super::registry::RegistryBackend>,
    ) -> Result<Option<std::sync::Arc<sync::StoreSync>>> {
        use super::registry::SyncOwner;
        let global = sync_settings().await;
        if sync::sync_options(project_id, &global).is_none() {
            return Ok(None);
        }
        if project_id != paths::GLOBAL_PROJECT_ID && !paths::is_group_id(project_id) {
            let file_registry;
            let backend: &dyn super::registry::RegistryBackend = match registry {
                Some(r) => r,
                None => match super::registry::FileRegistry::global() {
                    Ok(r) => {
                        file_registry = r;
                        &file_registry
                    }
                    Err(e) => return Ok(sync_off_unknown_owner(project_id, checkout, &e)),
                },
            };
            match super::registry::claim_sync_owner(backend, project_id, checkout).await {
                Ok(SyncOwner::Owner) => {}
                Ok(SyncOwner::TookOver(previous)) => tracing::warn!(
                    "{} takes over syncing project {} from {}, which no longer syncs it; \
                     the first scan here writes what this checkout lacks from the op log",
                    checkout.display(),
                    project_id,
                    previous.display()
                ),
                Ok(SyncOwner::Unregistered) => {
                    if sync::warn_second_checkout_once(project_id, checkout) {
                        tracing::warn!(
                            "sync is off in {}: project {} is not in the registry, so which \
                             checkout syncs it is unknown; run `engramdb init` there (or start \
                             a session, which registers it) to sync it",
                            checkout.display(),
                            project_id
                        );
                    }
                    return Ok(None);
                }
                Ok(SyncOwner::Other(owner)) => {
                    if sync::warn_second_checkout_once(project_id, checkout) {
                        tracing::warn!(
                            "sync is off in {}: project {} is synced in the checkout that \
                             owns its id, {} (two checkouts of one repository share one op \
                             log); changes made here are not replicated",
                            checkout.display(),
                            project_id,
                            owner.display()
                        );
                    }
                    return Ok(None);
                }
                // Which checkout owns the id is unknown: fail closed, or
                // two checkouts could both attach (SS-2).
                Err(e) => return Ok(sync_off_unknown_owner(project_id, checkout, &e)),
            }
        }
        let id = project_id.to_string();
        let sync = tokio::task::spawn_blocking(move || sync::open_for(&id, &global))
            .await
            .map_err(|e| StorageError::Validation(format!("opening the op log: {e}")))??;
        Ok(sync)
    }

    /// Attach an op log to this store, whatever the settings say (tests, and
    /// processes that manage their own logs).
    pub fn attach_sync(&mut self, sync: std::sync::Arc<sync::StoreSync>) {
        self.sync = Some(sync);
    }

    /// The attached op log, if any.
    pub fn sync(&self) -> Option<&std::sync::Arc<sync::StoreSync>> {
        self.sync.as_ref()
    }

    /// Open an existing project store for reading only, with no side effects.
    ///
    /// [`Self::open`] is not side-effect free, and must not be for its
    /// callers: it backfills `.engramdb/.gitignore`, creates the LanceDB
    /// directory and tables when missing, and runs the schema migration (a
    /// full reindex under the write lock). A long-running viewer (the
    /// dashboard) opening every store on the machine must do none of that —
    /// looking at a store is not a reason to rewrite it, and a migration run
    /// by a viewer would race the CLI the user is actually typing into. So
    /// this path writes nothing, creates no directory, table or lock, and a
    /// store behind the current schema is *reported* through
    /// [`Self::schema_state`], never fixed: reads that project a column the
    /// old table lacks fail on their own and say so.
    ///
    /// `NotInitialized` when `dir` has no `.engramdb/`; `Validation` naming
    /// the remedy when the store has never been indexed on this machine (a
    /// fresh clone with committed memories and no `lancedb/` yet).
    ///
    /// The returned value is still a full `MemoryStore`, so the type does not
    /// stop a caller from writing through it: a read-only consumer should
    /// wrap it in a type that exposes reads only (the dashboard does).
    pub async fn open_read_only(dir: &Path) -> Result<Self> {
        let engramdb_dir = paths::project_dir(dir);
        if !engramdb_dir.is_dir() {
            return Err(StorageError::NotInitialized);
        }
        refuse_linked_store(dir)?;
        let project_id = project_id::compute_project_id(dir);
        let lance_path = paths::lancedb_dir(&project_id)?;
        Self::open_read_only_at(dir.to_path_buf(), project_id, &lance_path).await
    }

    /// [`Self::open_read_only`] for the global store. `NotInitialized` when
    /// it was never created (unlike [`Self::open_global`], which creates it).
    pub async fn open_global_read_only() -> Result<Self> {
        let global_dir = paths::global_store_dir()?;
        if !paths::project_dir(&global_dir).is_dir() {
            return Err(StorageError::NotInitialized);
        }
        let lance_path = paths::global_lancedb_dir()?;
        Self::open_read_only_at(
            global_dir,
            paths::GLOBAL_PROJECT_ID.to_string(),
            &lance_path,
        )
        .await
    }

    /// [`Self::open_read_only`] for a group store. `NotInitialized` when it
    /// was never created (unlike [`Self::open_group`], which creates it).
    pub async fn open_group_read_only(group_id: &str) -> Result<Self> {
        let group_dir = paths::group_store_dir(group_id)?;
        if !paths::project_dir(&group_dir).is_dir() {
            return Err(StorageError::NotInitialized);
        }
        let lance_path = paths::group_lancedb_dir(group_id)?;
        Self::open_read_only_at(group_dir, group_id.to_string(), &lance_path).await
    }

    async fn open_read_only_at(
        project_dir: PathBuf,
        project_id: String,
        lance_path: &Path,
    ) -> Result<Self> {
        let config_path = paths::project_dir(&project_dir).join("config.toml");
        let config: engram_types::EngramConfig = load_config_or_default(&config_path).await;
        let index = MemoryIndex::open_existing(
            &crate::backend::index_dir(lance_path),
            config.embeddings.dimensions,
        )
        .await
        .map_err(StorageError::index("open"))?
        .ok_or_else(|| {
            StorageError::Validation(format!(
                "{} has not been indexed on this machine yet: run any engramdb \
                     command there (or `engramdb reindex`) to build its index",
                project_dir.display()
            ))
        })?;
        Ok(Self {
            project_dir,
            project_id,
            index,
            sync: None,
        })
    }

    /// Where this store's on-disk schema stands against this binary's, read
    /// from this machine's index state without changing anything — what
    /// [`Self::migrate_schema_if_needed`] would act on, for a caller that must
    /// only report it ([`Self::open_read_only`]).
    ///
    /// With no index state (none written yet, a stripped committed manifest
    /// and no state file) the version is unknown and the store is reported
    /// behind only when its open handle saw the memories table lack a column
    /// this binary writes, which reads nothing more.
    pub async fn schema_state(&self) -> SchemaState {
        let state = match self.index_state_path() {
            Ok(path) => crate::index_state::read(&path, &self.project_dir).await,
            Err(_) => None,
        };
        match state {
            // An index that owes a rebuild (an LMDB one cleared at open, or
            // created beside an indexed store) is behind whatever the
            // stamp says.
            Some(state) => {
                let mut s = schema_state_of(Some(state));
                s.needs_migration |= self.index.memories_schema_was_behind();
                s
            }
            None => SchemaState {
                needs_migration: self.index.memories_schema_was_behind(),
                ..SchemaState::unknown()
            },
        }
    }

    /// [`Self::schema_state`] for the store rooted at `project_dir` whose
    /// index state file is `index_state_path`, without opening it: a
    /// listing of every store on the machine reads this per row and must not
    /// connect to each LanceDB to do so. Creates nothing. With no index
    /// state it is [`SchemaState::unknown`]: nothing says the store is behind.
    pub async fn schema_state_at(project_dir: &Path, index_state_path: &Path) -> SchemaState {
        schema_state_of(crate::index_state::read(index_state_path, project_dir).await)
    }
}

fn schema_state_of(state: Option<crate::index_state::IndexState>) -> SchemaState {
    let Some(state) = state else {
        return SchemaState::unknown();
    };
    let stored = state.schema_version;
    let schema_stale = !manifest::schema_version_is_current(&stored);
    let normalizer_stale = manifest::normalizer_is_stale(state.normalizer.as_deref());
    let ahead = manifest::schema_version_is_ahead(&stored);
    SchemaState {
        stored: Some(stored),
        current: manifest::CURRENT_SCHEMA_VERSION,
        needs_migration: !ahead && (schema_stale || normalizer_stale),
    }
}

/// The global settings the op-log attach reads, cached per process and
/// re-read only when the global config file's size or mtime, the process's
/// `ENGRAMDB_SYNC_*` / `ENGRAMDB_REMOTE_*` variables or its security
/// profile change. A writable open (hooks included) then costs one `stat`
/// here instead of a read and a TOML parse.
/// Sync stays off when the registry cannot say which checkout owns a
/// project id (warned once per checkout).
fn sync_off_unknown_owner(
    project_id: &str,
    checkout: &Path,
    e: &dyn std::fmt::Display,
) -> Option<std::sync::Arc<sync::StoreSync>> {
    if sync::warn_second_checkout_once(project_id, checkout) {
        tracing::warn!(
            "sync is off in {}: the registry cannot be read ({e}), so it is unknown \
             which checkout of project {} syncs",
            checkout.display(),
            project_id
        );
    }
    None
}

async fn sync_settings() -> engram_types::GlobalConfig {
    use std::sync::{Mutex, OnceLock};
    type Key = (
        Option<(u64, std::time::SystemTime)>,
        Vec<(String, String)>,
        engram_types::SecurityProfile,
    );
    static CACHE: OnceLock<Mutex<Option<(Key, engram_types::GlobalConfig)>>> = OnceLock::new();
    let stamp = match crate::paths::global_config_path() {
        Ok(path) => tokio::fs::metadata(&path)
            .await
            .ok()
            .and_then(|m| Some((m.len(), m.modified().ok()?))),
        Err(_) => None,
    };
    let env: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("ENGRAMDB_SYNC_") || k.starts_with("ENGRAMDB_REMOTE_"))
        .collect();
    let key: Key = (stamp, env, crate::config::security_profile());
    let cache = CACHE.get_or_init(Default::default);
    if let Some((k, g)) = cache.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        if *k == key {
            return g.clone();
        }
    }
    let global = crate::config::load_global_config_or_default().await;
    *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, global.clone()));
    global
}
