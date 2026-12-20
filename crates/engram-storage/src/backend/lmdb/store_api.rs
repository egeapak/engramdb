//! The calls [`crate::store::MemoryStore`] makes under LanceDB's names, for
//! the ones LMDB has no exact counterpart of. Each says what it does here.

use anyhow::{bail, Result};

use super::memories::LmdbIndex;
use crate::index::{
    FilterProjection, Fragmentation, IndexEntry, IndexForFiltering, IndexOptimizeStats,
};

impl LmdbIndex {
    /// Every row's filtering projection. A predicate is LanceDB SQL, which
    /// this backend cannot run: it is refused, never ignored (ignoring it
    /// would return rows the caller filtered out). Only benches pass one;
    /// the stores filter with [`Self::list_for_filtering_matching`].
    pub(crate) async fn list_for_filtering_where(
        &self,
        predicate: Option<String>,
    ) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_where_projected(predicate, FilterProjection::Full)
            .await
    }

    /// [`Self::list_for_filtering_where`] with a chosen projection.
    pub(crate) async fn list_for_filtering_where_projected(
        &self,
        predicate: Option<String>,
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        if predicate.is_some() {
            bail!("an SQL predicate needs the LanceDB backend");
        }
        self.list_for_filtering_projected(proj).await
    }

    /// LanceDB's scalar indexes. LMDB has none to build.
    pub(crate) async fn create_scalar_indexes(&self) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    /// LanceDB's tag substring index. LMDB has none: tags are keys.
    pub(crate) async fn create_tag_search_index(&self) -> Result<bool> {
        Ok(false)
    }

    /// LanceDB's fragment count. An LMDB environment has no fragments.
    pub(crate) async fn fragmentation(&self) -> Result<Fragmentation> {
        Ok(Fragmentation::default())
    }

    /// LanceDB's compaction and version prune. An LMDB environment reuses
    /// its free pages, and a file is shrunk by a compacting copy that can
    /// only run while no process has it open. So maintenance frees the
    /// reader slots dead processes left (a stale slot keeps old pages from
    /// being reused) and records, per environment of the store, whether a
    /// compaction is worth it; the next writable open that finds the
    /// environment held by no other process does it.
    pub(crate) async fn optimize(&self) -> Result<IndexOptimizeStats> {
        if !self.is_writable() {
            return Ok(IndexOptimizeStats::default());
        }
        self.blocking(|this| {
            let cleared = this.clear_stale_readers()?;
            if cleared > 0 {
                tracing::debug!("lmdb: freed {cleared} stale reader slot(s)");
            }
            for env in this.store_envs() {
                if let Err(err) = env.note_compaction() {
                    tracing::warn!("lmdb: could not measure {}: {err}", env.path().display());
                }
            }
            Ok(IndexOptimizeStats::default())
        })
        .await
    }

    /// What the import of the store's `lancedb/` folder (beside `db/`)
    /// recorded ([`super::lance_import::status`]).
    pub(crate) async fn storage_migration(&self) -> Result<Option<crate::index::StorageMigration>> {
        let Some(store_dir) = self.env_path().parent().and_then(|db| db.parent()) else {
            return Ok(None);
        };
        super::lance_import::status(&store_dir.join("lancedb"), self).await
    }

    /// The disk space of the store's environments that exist.
    pub(crate) async fn index_space(&self) -> Result<Vec<crate::index::IndexSpace>> {
        self.blocking(|this| {
            let mut out = Vec::new();
            for env in this.store_envs() {
                let (file, used) = match env.space() {
                    Ok(space) => space,
                    Err(err) => {
                        tracing::warn!("lmdb: could not measure {}: {err}", env.path().display());
                        continue;
                    }
                };
                out.push(crate::index::IndexSpace {
                    name: env.spec_dir().to_string(),
                    file_bytes: file,
                    free_bytes: file - used,
                    compaction_due: super::env::worth_compacting(file, used),
                });
            }
            Ok(out)
        })
        .await
    }

    /// Whether the rows lack a column this binary writes. On LMDB a layout
    /// change clears the environment at open and records the rebuild it
    /// owes in the environment, until [`LmdbIndex::schema_rebuilt`].
    pub(crate) async fn memories_schema_is_behind(&self) -> Result<bool> {
        self.rebuild_pending().await
    }

    /// LanceDB adds new chunks columns in place. LMDB's layout covers them.
    pub(crate) async fn add_missing_chunk_columns(&self) -> Result<()> {
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    /// LanceDB's memories table version. Here the generation, which every
    /// committed write moves (chunks too, unlike a Lance table version).
    pub(crate) async fn memories_version(&self) -> Result<u64> {
        self.generation().await
    }

    /// LanceDB's `snapshot_rows`: [`Self::snapshot_entries`].
    pub(crate) async fn snapshot_rows(&self, ids: &[String]) -> Result<Vec<IndexEntry>> {
        self.snapshot_entries(ids).await
    }

    /// LanceDB's `restore_rows`: [`Self::restore_entries`].
    pub(crate) async fn restore_rows(&self, rows: Vec<IndexEntry>) -> Result<(usize, usize)> {
        self.restore_entries(rows).await
    }
}
