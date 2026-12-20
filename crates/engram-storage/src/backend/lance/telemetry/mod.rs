//! The LanceDB tables behind [`crate::telemetry`], and the per-store
//! connection they share.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{Context, Result};
use lancedb::{connect, Connection};

use crate::telemetry::persistence::lancedb_root;

pub(crate) mod daemon_metrics;
pub(crate) mod hook_events;
pub(crate) mod memory_events;
pub(crate) mod stats_events;

/// Cache of LanceDB connections keyed by project_id. LanceDB connections
/// are cheap once open (Arc-shared internally) but each `connect()` call
/// re-reads `_versions/` metadata, which adds up under burst flush.
///
/// `Arc<Connection>` lets us hand out clones to callers; entries are
/// never evicted (a server typically touches a small set of project_ids).
static CONN_CACHE: LazyLock<Mutex<HashMap<String, Arc<Connection>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Open or create the LanceDB connection for a project. Refuses to create
/// a phantom dir for project IDs that don't have an initialized store —
/// the parent path is created by `MemoryStore::init`, so its absence is a
/// signal that this project_id came from a typo or unregistered path
/// override and we shouldn't silently create scaffolding for it.
pub(crate) async fn connect_for(project_id: &str) -> Result<Arc<Connection>> {
    {
        let cache = CONN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(conn) = cache.get(project_id) {
            return Ok(conn.clone());
        }
    }

    let dir = lancedb_root(project_id)?;
    let parent = dir
        .parent()
        .ok_or_else(|| anyhow::anyhow!("lancedb dir {} has no parent", dir.display()))?;
    if !tokio::fs::try_exists(parent).await.unwrap_or(false) {
        anyhow::bail!(
            "stats: project {} has no initialized store at {} — refusing to create phantom telemetry dir",
            project_id,
            parent.display()
        );
    }
    tokio::fs::create_dir_all(&dir)
        .await
        .with_context(|| format!("creating {}", dir.display()))?;
    let path_str = dir
        .to_str()
        .context("lancedb path is not valid UTF-8")?
        .to_string();
    let conn = Arc::new(
        connect(&path_str)
            .execute()
            .await
            .context("opening LanceDB connection for stats_events")?,
    );

    let mut cache = CONN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    Ok(cache.entry(project_id.to_string()).or_insert(conn).clone())
}

/// The LanceDB connection for a store whose `lancedb/` directory already
/// exists, or `None` when it does not. Unlike [`connect_for`] it never
/// creates a directory: the read paths a read-only consumer (the dashboard)
/// drives must leave a store exactly as they found it.
pub(crate) async fn connect_existing(project_id: &str) -> Result<Option<Arc<Connection>>> {
    {
        let cache = CONN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(conn) = cache.get(project_id) {
            return Ok(Some(conn.clone()));
        }
    }
    let dir = lancedb_root(project_id)?;
    if !tokio::fs::metadata(&dir)
        .await
        .map(|m| m.is_dir())
        .unwrap_or(false)
    {
        return Ok(None);
    }
    let path_str = dir
        .to_str()
        .context("lancedb path is not valid UTF-8")?
        .to_string();
    let conn = Arc::new(
        connect(&path_str)
            .execute()
            .await
            .context("opening LanceDB connection for usage reads")?,
    );
    let mut cache = CONN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    Ok(Some(
        cache.entry(project_id.to_string()).or_insert(conn).clone(),
    ))
}
