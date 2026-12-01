//! Fetching model files from the HuggingFace Hub into the model cache.
//!
//! Every local model loader goes through [`fetch`]: one place that honours
//! offline mode, uses the unified model cache
//! ([`engram_storage::paths::model_cache_dir`]), and checks each file against
//! [`crate::integrity::DIGESTS`] before it is read.

use std::path::PathBuf;

use anyhow::{Context, Result};

/// The paths of `files` in `repo`, downloading the ones not cached yet.
///
/// In offline mode (`ENGRAMDB_OFFLINE`) an uncached repository fails fast
/// instead of downloading. `what` names the model in that error.
pub(crate) fn fetch(what: &str, repo: &str, files: &[&str]) -> Result<Vec<PathBuf>> {
    ensure_cached_when_offline(what, repo)?;
    let cache_dir = engram_storage::paths::model_cache_dir().map_err(|e| anyhow::anyhow!("{e}"))?;
    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_cache_dir(cache_dir)
        .build()
        .context("init HuggingFace API")?;
    let hub = api.model(repo.to_string());
    files
        .iter()
        .map(|file| {
            let path = hub
                .get(file)
                .with_context(|| format!("fetch {repo}/{file}"))?;
            crate::integrity::verify(repo, file, &path)?;
            Ok(path)
        })
        .collect()
}

/// Refuse to download an uncached model in offline mode, so the documented
/// "empty `ENGRAMDB_MODEL_CACHE_DIR` + `ENGRAMDB_OFFLINE`" recipe for
/// simulating a missing model behaves the same on every machine.
pub(crate) fn ensure_cached_when_offline(what: &str, repo: &str) -> Result<()> {
    if engram_storage::paths::offline_enabled() && !engram_storage::paths::hf_repo_cached(repo) {
        anyhow::bail!("offline mode (ENGRAMDB_OFFLINE) and {what} ({repo}) is not cached");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offline mode refuses an uncached model instead of downloading it.
    /// Nextest runs each test in its own process, so the env vars set here
    /// cannot leak into another test.
    #[test]
    fn offline_mode_refuses_an_uncached_model() {
        let empty_cache = tempfile::tempdir().expect("tempdir");
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
        std::env::set_var("ENGRAMDB_OFFLINE", "1");
        let err = ensure_cached_when_offline(
            "reranker model 'jina-turbo-q'",
            "jinaai/jina-reranker-v1-turbo-en",
        )
        .expect_err("an uncached model must fail fast in offline mode");
        let msg = err.to_string();
        assert!(
            msg.contains("ENGRAMDB_OFFLINE") && msg.contains("not cached"),
            "error should name the offline switch and the cause, got: {msg}"
        );
    }

    /// The guard is inert when offline mode is off.
    #[test]
    fn online_mode_allows_an_uncached_model() {
        let empty_cache = tempfile::tempdir().expect("tempdir");
        std::env::set_var("ENGRAMDB_MODEL_CACHE_DIR", empty_cache.path());
        std::env::remove_var("ENGRAMDB_OFFLINE");
        ensure_cached_when_offline("reranker", "jinaai/jina-reranker-v1-turbo-en")
            .expect("online mode must not block an uncached model");
    }
}
