//! Core data model types for EngramDB.
//!
//! This module defines all the fundamental types used throughout EngramDB:
//! - [`Memory`] - the core memory struct with metadata, content, and scope
//! - [`MemoryType`] - categorization of memories (Decision, Hazard, Intent, etc.)
//! - [`Decay`] - time-based relevance decay strategies
//! - [`Provenance`] - source tracking (human, agent, inferred, imported)
//! - [`Challenge`] - validity challenges to memories
//! - [`Link`] - typed edges between memories
//! - [`EngramConfig`] - all configuration for scoring, retrieval, and thresholds
//!
//! These types form the foundation of the memory storage and retrieval system,
//! connecting the storage layer to scoring and retrieval algorithms.

mod challenge;
pub mod config;
mod decay;
pub mod env;
mod epistemic;
pub mod handoff;
pub mod hex;
mod index_filter;
mod link;
mod memory;
pub mod normalize;
mod project_list_grouping;
mod provenance;
pub mod settings;
pub mod sync;
pub mod sync_wire;
mod title_strategy;

// Re-export all public types
pub use challenge::Challenge;
pub use config::{
    embedding_provider_dimensions, HandoffConfig, EMBEDDINGS_OFF, EMBEDDING_PROVIDERS,
};
pub use config::{
    ChallengePenalty, CliConfig, ContentConfig, DaemonConfig, EmbeddingBackend, EmbeddingsConfig,
    EngramConfig, EpistemicConfig, GlobalConfig, HarvestConfig, HooksConfig, LinksConfig,
    MaintenanceConfig, McpConfig, NliConfig, ReindexOnModelChange, RerankConfig, RetrievalConfig,
    ScoringConfig, ScoringWeights, SearchConfig, SituationConfig, SituationProfile,
    ThresholdsConfig, TrustWeights, COMPOSITION_METADATA_V1, CONTENT_SOFT_TOKEN_TARGET,
    DEFAULT_NLI_MODEL_REPO, DEFAULT_RERANK_MODEL, DEFAULT_SUMMARY_MAX_CHARS, MAX_EXPAND_LINKS,
    MAX_SUPPORTS_BOOST, MAX_USAGE_WEIGHT,
};
pub use decay::{CompactDecay, Decay, DecayStrategy};
pub use env::in_process_override;
pub use epistemic::{Epistemic, Generality, Situation, Validity};
pub use handoff::HandoffMeta;
pub use index_filter::IndexFilter;
pub use link::{Link, LinkKind, LinkOrigin, LinkStatus};
pub use memory::{
    default_decay, Memory, MemoryType, MemoryUpdate, Status, UnknownType, Visibility,
};
pub use normalize::{normalize, normalize_counts, normalize_set, KeywordStems, NORMALIZER_STAMP};
pub use project_list_grouping::ProjectListGrouping;
pub use provenance::{Provenance, ProvenanceSource};
pub use settings::{
    DashboardConfig, EffectiveSecurity, RemoteConfig, SecurityConfig, SecurityProfile,
    ServerConfig, SettingSource, SyncConfig,
};
pub use title_strategy::TitleStrategy;

/// `serde_json::Map` (every `json!{}` object) keeps its keys in insertion
/// order because the workspace turns on serde_json's `preserve_order`
/// feature itself (root `Cargo.toml`). CLI and MCP JSON output, the insta
/// snapshots and the dashboard's pinned layout digests depend on that order.
/// This crate does not depend on lancedb (which also turns the feature on),
/// so `cargo nextest run -p engram-types` proves the workspace setting alone.
#[cfg(test)]
#[test]
fn serde_json_maps_keep_insertion_order() {
    let map = serde_json::json!({ "b": 1, "a": 2 });
    assert_eq!(
        map.to_string(),
        r#"{"b":1,"a":2}"#,
        "serde_json's preserve_order feature is off: the workspace `serde_json` \
         dependency in the root Cargo.toml must enable it"
    );
}
