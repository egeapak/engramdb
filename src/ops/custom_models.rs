//! Models the user trained and activated with `engramdb train` (the optional
//! `engram-train` binary), in provider resolution.
//!
//! `engram-train activate` records the active version of each role (`embed`,
//! `rerank`, `nli`) in `<data dir>/models/custom/manifest.toml`
//! (`ENGRAMDB_CUSTOM_MODELS_DIR` overrides the directory). Every lookup here
//! reads that manifest through `engram_models::custom`'s per-stamp memo, so a
//! lookup costs one `stat` while the manifest is unchanged, and none of it
//! reads the weights; an `activate` or `rollback` is seen by the next lookup,
//! in this process and in a running daemon alike.
//!
//! The rules:
//!
//! - The active model's **id** (`engw/custom/<base>@<sha8>[+<adapter sha8>]`)
//!   is part of the [`ModelKey`](super::provider_cache::ModelKey) of the model
//!   it replaces, so a cache (the daemon's included) loads it under its own
//!   key and a re-activation is a different key.
//! - The custom **embedding** model replaces the configured provider only
//!   where that provider runs on the local engine (`backend = "burn"`, or
//!   `auto` with a local model), and only when the width the manifest records
//!   (if any) equals `[embeddings].dimensions`. An Ollama provider is never
//!   replaced. Its id is the store's embedding fingerprint, so activation and
//!   rollback make the existing "run `engramdb reindex --embeddings-only`"
//!   warning fire instead of mixing vectors.
//! - The custom **reranker** replaces `[rerank].model` when reranking is
//!   enabled; the custom **NLI** model replaces `[nli].model` when NLI is
//!   enabled and the configured repository passes the model policy (the
//!   manifest is the user's own file in their data dir; a project config
//!   cannot select it).
//! - A broken, rejected or mismatched entry falls back to the built-in model
//!   with a warning, never an error.
//!
//! With the `custom-models` feature off every lookup is `None`.

use crate::types::EmbeddingBackend;
#[cfg(feature = "custom-models")]
use std::sync::Arc;

#[cfg(feature = "custom-models")]
use crate::embeddings::EmbeddingProvider;
#[cfg(feature = "custom-models")]
use crate::nli::NliProvider;
#[cfg(feature = "custom-models")]
use crate::retrieval::reranker::Reranker;

/// The manifest's role names (`engram-train`'s `ModelRole::as_str`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "custom-models"), allow(dead_code))]
pub(crate) enum Role {
    Embed,
    Rerank,
    Nli,
}

impl Role {
    #[cfg_attr(not(feature = "custom-models"), allow(dead_code))]
    fn as_str(self) -> &'static str {
        match self {
            Role::Embed => "embed",
            Role::Rerank => "rerank",
            Role::Nli => "nli",
        }
    }
}

/// The active custom model of `role`, as the manifest names it: its id and
/// the width it records.
#[cfg(feature = "custom-models")]
fn active(role: Role) -> Option<engram_models::custom::ActiveCustomModel> {
    engram_models::custom::active_custom_model(role.as_str())
}

/// The id of the active custom model of `role` (reranker or NLI), or `None`
/// for the built-in model.
pub(crate) fn active_id(role: Role) -> Option<String> {
    #[cfg(feature = "custom-models")]
    {
        active(role).map(|m| m.model_id)
    }
    #[cfg(not(feature = "custom-models"))]
    {
        let _ = role;
        None
    }
}

/// The active custom embedding model that replaces `provider` under
/// `backend`, as `(id, width)`; `None` keeps the built-in model. See the
/// module docs for when it applies.
pub(crate) fn embedding(
    provider: &str,
    backend: EmbeddingBackend,
    dimensions: usize,
) -> Option<(String, usize)> {
    #[cfg(feature = "custom-models")]
    {
        if !super::uses_local_engine(provider, backend) {
            return None;
        }
        let spec = super::local_spec(provider)?;
        let model = active(Role::Embed)?;
        let width = model.hidden_size.unwrap_or(spec.dimensions);
        if width != dimensions {
            warn_once(
                &model.model_id,
                dimensions,
                format!(
                    "custom embedding model {} produces {width}-dimensional vectors but \
                     [embeddings].dimensions = {dimensions}; using the built-in model",
                    model.model_id
                ),
            );
            return None;
        }
        Some((model.model_id, width))
    }
    #[cfg(not(feature = "custom-models"))]
    {
        let _ = (provider, backend, dimensions);
        None
    }
}

/// Logs `message` once per (model id, configured width) in this process:
/// [`embedding`] runs on every provider lookup.
#[cfg(feature = "custom-models")]
fn warn_once(model_id: &str, dimensions: usize, message: String) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static WARNED: OnceLock<Mutex<HashSet<(String, usize)>>> = OnceLock::new();
    let mut warned = WARNED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if warned.insert((model_id.to_string(), dimensions)) {
        tracing::warn!("{message}");
    }
}

/// Loads the custom embedding model `model_id` names, for a provider whose
/// built-in model chunks at `max_tokens` and is configured at `dimensions`.
/// `None` (warned) when it does not load, verify, or has another width.
/// Blocking.
#[cfg(feature = "custom-models")]
pub(crate) fn load_embedding(
    model_id: &str,
    max_tokens: usize,
    dimensions: usize,
) -> Option<Arc<dyn EmbeddingProvider>> {
    let provider =
        engram_models::custom::load_custom_embedding_provider_expected(model_id, max_tokens)?;
    if provider.dimensions() != dimensions {
        tracing::warn!(
            "custom embedding model {model_id} produces {}-dimensional vectors but \
             [embeddings].dimensions = {dimensions}; using the built-in model",
            provider.dimensions()
        );
        return None;
    }
    Some(Arc::new(provider))
}

/// Loads the custom reranker `model_id` names; `None` (warned) when it does
/// not load or verify. Blocking.
#[cfg(feature = "custom-models")]
pub(crate) fn load_reranker(model_id: &str) -> Option<Arc<dyn Reranker>> {
    engram_models::custom::EngwReranker::try_load_custom_expected(model_id)
}

/// Loads the custom NLI model `model_id` names; `None` (warned) when it does
/// not load or verify. Blocking.
#[cfg(feature = "custom-models")]
pub(crate) fn load_nli(model_id: &str) -> Option<Arc<dyn NliProvider>> {
    engram_models::custom::EngwNliProvider::try_load_custom_expected(model_id)
}

/// These tests write a manifest into the process's isolated data dir
/// (`<data>/models/custom/`), so they rely on nextest's process per test, like
/// every other test of a global path. The weights are placeholders: nothing
/// here loads a model, only the manifest-only identity is read.
#[cfg(all(test, feature = "custom-models"))]
mod tests {
    use super::*;
    use crate::ops::provider_cache::{model_demands, ModelKey, ProviderCache};
    use crate::types::EngramConfig;

    const SHA_A: &str = "aaaaaaaa11111111111111111111111111111111111111111111111111111111";
    const SHA_B: &str = "bbbbbbbb22222222222222222222222222222222222222222222222222222222";

    fn dir() -> std::path::PathBuf {
        engram_models::custom::custom_models_dir().unwrap()
    }

    /// Writes a manifest whose `embed` and `rerank` roles are active at a
    /// version with `.engw` digest `sha` (or nothing active with `None`).
    fn write_manifest(active: Option<&str>, embed_width: usize) {
        let dir = dir();
        std::fs::create_dir_all(dir.join("v")).unwrap();
        std::fs::write(dir.join("v/model.engw"), b"placeholder").unwrap();
        std::fs::write(dir.join("v/tokenizer.json"), b"{}").unwrap();
        let mut text = String::from("schema_version = 1\n");
        for role in ["embed", "rerank"] {
            let active_line = match active {
                Some(_) => "active = \"v1\"\n",
                None => "",
            };
            text.push_str(&format!(
                "[roles.{role}]\n{active_line}[[roles.{role}.versions]]\nid = \"v1\"\n\
                 base_model = \"minilm\"\nengw_file = \"v/model.engw\"\n\
                 tokenizer_file = \"v/tokenizer.json\"\nsha256 = \"{}\"\n\
                 hidden_size = {embed_width}\nstatus = \"active\"\n",
                active.unwrap_or(SHA_A)
            ));
        }
        // Through a temp file and a rename, as `engram-train` writes it, so
        // the memo sees a new inode even within one mtime tick.
        let tmp = dir.join("manifest.toml.tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, dir.join("manifest.toml")).unwrap();
    }

    fn local_rerank_config() -> EngramConfig {
        let mut c = EngramConfig::default();
        c.embeddings.backend = EmbeddingBackend::Burn;
        c.embeddings.provider = "all-minilm".into();
        c.embeddings.dimensions = 384;
        c.rerank.enabled = true;
        c.nli.enabled = false;
        c.title.strategy = crate::title::TitleStrategy::Keyword;
        c
    }

    fn customs(config: &EngramConfig) -> (Option<String>, Option<String>) {
        let demands = model_demands(config, None, 1, 4);
        let mut embed = None;
        let mut rerank = None;
        for (key, _) in demands {
            match key {
                ModelKey::Embedding { custom, .. } => embed = custom,
                ModelKey::Rerank { custom, .. } => rerank = custom,
                _ => {}
            }
        }
        (embed, rerank)
    }

    /// No manifest: every key and the fingerprint are what they were before
    /// custom models existed.
    #[test]
    fn without_a_manifest_nothing_changes() {
        let config = local_rerank_config();
        assert_eq!(customs(&config), (None, None));
        let fp = crate::ops::expected_embedding_fingerprint(&config).unwrap();
        assert_eq!(fp.model, crate::embeddings::DEFAULT_EMBEDDING.model_id());
    }

    /// An activation keys the embedding model and the reranker by the custom
    /// id and changes the store fingerprint (so the reindex warning fires);
    /// a re-activation is another key; a rollback to stock restores the
    /// built-in keys and fingerprint.
    #[test]
    fn activation_keys_models_and_fingerprint_and_rollback_restores_them() {
        let config = local_rerank_config();
        write_manifest(Some(SHA_A), 384);
        let (embed, rerank) = customs(&config);
        assert_eq!(embed.as_deref(), Some("engw/custom/minilm@aaaaaaaa"));
        assert_eq!(rerank.as_deref(), Some("engw/custom/minilm@aaaaaaaa"));
        let fp = crate::ops::expected_embedding_fingerprint(&config).unwrap();
        assert_eq!(fp.model, "engw/custom/minilm@aaaaaaaa");
        assert_eq!(fp.dimensions, 384);

        write_manifest(Some(SHA_B), 384);
        assert_eq!(
            customs(&config).0.as_deref(),
            Some("engw/custom/minilm@bbbbbbbb"),
            "a re-activation is seen by the next lookup"
        );

        write_manifest(None, 384);
        assert_eq!(customs(&config), (None, None));
        let fp = crate::ops::expected_embedding_fingerprint(&config).unwrap();
        assert_eq!(fp.model, crate::embeddings::DEFAULT_EMBEDDING.model_id());
    }

    /// The custom embedding model never replaces an Ollama provider, nor a
    /// model of another width; the reranker is still replaced.
    #[test]
    fn custom_embedding_applies_only_to_a_local_model_of_its_width() {
        write_manifest(Some(SHA_A), 384);
        let mut ollama = local_rerank_config();
        ollama.embeddings.backend = EmbeddingBackend::Ollama;
        assert_eq!(customs(&ollama).0, None);
        assert!(crate::ops::expected_embedding_fingerprint(&ollama)
            .unwrap()
            .model
            .starts_with("ollama/"));

        write_manifest(Some(SHA_A), 768);
        let (embed, rerank) = customs(&local_rerank_config());
        assert_eq!(embed, None, "a 768-wide model does not replace a 384 one");
        assert!(rerank.is_some());
    }

    /// The cache loads the activated model under its own key, and a
    /// re-activation loads the newly active one: what a running daemon does,
    /// with no restart.
    #[tokio::test]
    async fn the_cache_loads_the_active_custom_model_under_its_own_key() {
        let loader =
            std::sync::Arc::new(crate::ops::provider_cache::test_support::FakeLoader::default());
        let cache = ProviderCache::with_loader(loader.clone(), 4);
        let config = local_rerank_config();
        let rerank_loads = |id: &str| {
            loader
                .loads_of(|k| matches!(k, ModelKey::Rerank { custom: Some(c), .. } if c == id))
                .len()
        };

        cache.get(&config, None).await;
        assert!(
            loader
                .loads_of(|k| matches!(k, ModelKey::Rerank { custom: None, .. }))
                .len()
                == 1
        );

        write_manifest(Some(SHA_A), 384);
        cache.get(&config, None).await;
        assert_eq!(rerank_loads("engw/custom/minilm@aaaaaaaa"), 1);
        write_manifest(Some(SHA_B), 384);
        cache.get(&config, None).await;
        assert_eq!(rerank_loads("engw/custom/minilm@bbbbbbbb"), 1);
        assert_eq!(rerank_loads("engw/custom/minilm@aaaaaaaa"), 1, "no reload");
    }

    /// A rejected entry, or one whose file is missing, is the built-in model.
    #[test]
    fn a_rejected_or_broken_entry_is_the_built_in_model() {
        write_manifest(Some(SHA_A), 384);
        let path = dir().join("manifest.toml");
        let text = std::fs::read_to_string(&path).unwrap();
        let tmp = dir().join("m.tmp");
        std::fs::write(
            &tmp,
            text.replace("status = \"active\"", "status = \"rejected\""),
        )
        .unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert_eq!(customs(&local_rerank_config()), (None, None));

        write_manifest(Some(SHA_A), 384);
        std::fs::remove_file(dir().join("v/model.engw")).unwrap();
        // Rewrite so the memo sees a change (a deleted weight file alone is
        // caught at load time, which falls back to the built-in model).
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        assert_eq!(customs(&local_rerank_config()), (None, None));
    }

    /// An activated embedding model that does not load (here a placeholder
    /// whose digest does not match) falls back to the built-in model for the
    /// cache key and the expected fingerprint too, so `doctor` and
    /// cross-store equalization compare against the model that really
    /// serves; the reranker, never loaded here, stays custom.
    #[test]
    fn a_failed_custom_embedding_load_falls_back_everywhere() {
        let config = local_rerank_config();
        write_manifest(Some(SHA_A), 384);
        let (embed, _) = customs(&config);
        let id = embed.expect("custom before the load");
        assert!(load_embedding(&id, 128, 384).is_none());

        let (embed, rerank) = customs(&config);
        assert_eq!(embed, None);
        assert!(rerank.is_some());
        let fp = crate::ops::expected_embedding_fingerprint(&config).unwrap();
        assert_eq!(fp.model, crate::embeddings::DEFAULT_EMBEDDING.model_id());

        write_manifest(Some(SHA_A), 384);
        assert_eq!(customs(&config).0, Some(id), "a re-activation tries again");
    }
}
