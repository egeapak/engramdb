//! Which store a [`StoreKey`] names on this machine, and opening it to
//! apply received ops.
//!
//! - `global`: the global store (created on first use, as any writable
//!   open of it does).
//! - `g:<id>`: the group store with that id (created on first use).
//! - `p:<id>`: the registered root project with that id when this machine
//!   has a checkout of it; otherwise the hosted directory
//!   `<data>/hosted/<id>` (the hosted-id rule gives it that id). A hosted
//!   store is created on first use, with `hosted/` made 0700.

use crate::ops::ProviderCache;
use crate::retrieval::RetrievalEngine;
use crate::storage::{paths, MemoryStore, OpenMode, RegistryBackend, StoreTarget};
use engram_types::sync::StoreKey;
use std::path::PathBuf;

/// Whether a key names a store this machine could hold: `global`, a
/// canonical group id or a canonical project id. Checked before a key
/// creates anything.
pub fn is_valid_key(key: &StoreKey) -> bool {
    let s = key.as_str();
    s == StoreKey::GLOBAL
        || s.strip_prefix("g:")
            .is_some_and(paths::is_canonical_group_id)
        || s.strip_prefix("p:")
            .is_some_and(crate::storage::project_id::is_canonical_project_id)
}

/// The store a key names, as an open target. `None` for a project this
/// machine has neither registered nor hosts yet.
pub async fn target_for(
    key: &StoreKey,
    registry: &dyn RegistryBackend,
) -> anyhow::Result<Option<StoreTarget>> {
    let s = key.as_str();
    if s == StoreKey::GLOBAL {
        return Ok(Some(StoreTarget::Global));
    }
    if let Some(gid) = s.strip_prefix("g:") {
        return Ok(Some(StoreTarget::Group(gid.to_string())));
    }
    let id = s
        .strip_prefix("p:")
        .ok_or_else(|| anyhow::anyhow!("not a store key: {s}"))?;
    if let Some(dir) = registered_dir(id, registry).await? {
        return Ok(Some(StoreTarget::project(&dir)));
    }
    let hosted = paths::hosted_project_dir(id)?;
    Ok(paths::project_dir(&hosted)
        .is_dir()
        .then(|| StoreTarget::project(&hosted)))
}

/// A registered project with this id whose store exists on this machine.
async fn registered_dir(
    id: &str,
    registry: &dyn RegistryBackend,
) -> anyhow::Result<Option<PathBuf>> {
    let reg = registry.load().await?;
    Ok(reg
        .projects
        .iter()
        .filter(|e| e.project_id == id)
        .map(|e| PathBuf::from(&e.project_path))
        .find(|p| paths::project_dir(p).is_dir()))
}

/// Open the store a key names, writable, creating it when this machine
/// does not have it (a hosted project, a group, the global store).
pub async fn open_or_create(
    key: &StoreKey,
    registry: &dyn RegistryBackend,
) -> anyhow::Result<MemoryStore> {
    if !is_valid_key(key) {
        anyhow::bail!("{key} does not name a store (a canonical project or group id)");
    }
    if let Some(target) = target_for(key, registry).await? {
        return Ok(MemoryStore::open_target(&target, OpenMode::ReadWrite).await?);
    }
    let id = key
        .as_str()
        .strip_prefix("p:")
        .ok_or_else(|| anyhow::anyhow!("not a project store key: {key}"))?;
    let hosted = paths::hosted_dir()?;
    paths::ensure_private_dir(&hosted)?;
    let dir = paths::hosted_project_dir(id)?;
    Ok(MemoryStore::init(&dir, registry).await?)
}

/// An engine on `store` with its own config and this process's embedding
/// model, for the embeds an apply starts. An apply embeds and does nothing
/// else (no NLI, no titles, no ranking), so the engine gets no other model
/// ([`crate::ops::embed_model_config`]): resolving the full config loaded
/// NLI, the reranker and a T5 pool on the first push a server received.
pub async fn engine_for(store: MemoryStore, cache: &ProviderCache) -> RetrievalEngine {
    let path = paths::project_dir(&store.project_dir).join("config.toml");
    let config = crate::storage::config::load_config_or_default(&path).await;
    let providers = cache
        .get(&crate::ops::embed_model_config(&config), None)
        .await;
    crate::ops::assemble_engine(store, config, providers)
}

/// The stores this device replicates (plan §6.12): the global store, every
/// group in the registry, every registered root project whose store exists
/// here, and every hosted project (`sync attach-project`). Sorted, no
/// duplicates.
pub async fn local_keys(registry: &dyn RegistryBackend) -> anyhow::Result<Vec<StoreKey>> {
    let reg = registry.load().await?;
    let mut keys = vec![StoreKey::global()];
    for g in &reg.groups {
        if let Ok(k) = StoreKey::group(&g.group_id) {
            keys.push(k);
        }
    }
    let projects: Vec<(String, PathBuf)> = reg
        .projects
        .iter()
        .filter(|e| e.parent_project_id.is_none())
        .map(|e| (e.project_id.clone(), PathBuf::from(&e.project_path)))
        .collect();
    let hosted = paths::hosted_dir()?;
    // Stat off the runtime: a registry can list hundreds of paths.
    let more = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        for (id, dir) in projects {
            if paths::project_dir(&dir).is_dir() {
                out.push(id);
            }
        }
        if let Ok(entries) = std::fs::read_dir(&hosted) {
            for e in entries.flatten() {
                if let Some(id) = e.file_name().to_str() {
                    if paths::project_dir(&e.path()).is_dir() {
                        out.push(id.to_string());
                    }
                }
            }
        }
        out
    })
    .await?;
    for id in more {
        if let Ok(k) = StoreKey::project(&id) {
            keys.push(k);
        }
    }
    keys.retain(is_valid_key);
    keys.sort();
    keys.dedup();
    Ok(keys)
}

/// The store id a key names (`global` → the global store's id).
pub fn project_id_of(key: &StoreKey) -> Option<String> {
    let s = key.as_str();
    if s == StoreKey::GLOBAL {
        return Some(paths::GLOBAL_PROJECT_ID.to_string());
    }
    s.strip_prefix("g:")
        .or_else(|| s.strip_prefix("p:"))
        .map(str::to_string)
}
