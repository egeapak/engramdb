//! Configuration types for EngramDB retrieval, scoring, and thresholds.
//!
//! This module defines all configuration structures used throughout EngramDB:
//! - [`EngramConfig`] - top-level configuration with all subsections
//! - [`RetrievalConfig`] - retrieval settings (thresholds, max results)
//! - [`ScoringConfig`] - scoring mode weights (with_query, scope_only, degraded)
//! - [`ScoringWeights`] - component weights for semantic, relevance, scope
//! - [`TrustWeights`] - trust scores by provenance source
//! - [`ThresholdsConfig`] - thresholds for gc and compress
//!
//! All structs provide sensible defaults and can be loaded from TOML files.

use crate::Visibility;
use serde::{Deserialize, Serialize};

pub use super::project_list_grouping::ProjectListGrouping;
pub use super::title_strategy::TitleStrategy;
pub use crate::settings::{
    DaemonConfig, DaemonOverrides, DashboardConfig, DashboardOverrides, EffectiveSecurity,
    EffectiveSwitch, RemoteConfig, RemoteOverrides, SecurityConfig, SecurityOverrides,
    SecurityProfile, ServerConfig, ServerOverrides, SettingError, SettingSource, SettingSources,
    SettingSpec, SharedSync, SyncConfig, SyncOverrides, SyncProjectConfig, TranscriptsFetch,
};

/// Soft target for a memory's `content` length, in tokens. Not enforced —
/// longer content is accepted — but the embedding model only encodes the
/// first `embeddings.max_tokens` tokens, so content past this adds storage
/// without improving retrieval. Surfaced to agents via the MCP `config` tool.
pub const CONTENT_SOFT_TOKEN_TARGET: usize = 500;

/// Default HuggingFace repo for the NLI contradiction-detection model.
///
/// Single source of truth for the `[nli].model` default. The NLI loader's
/// `DEFAULT_NLI_MODEL.repo` (in `crate::nli`) must equal this value; a unit test
/// in that module asserts the two never drift. It lives here, in the `types`
/// foundation, so `NliConfig::default` can reference it without depending
/// "upward" on the model-backed `nli` module (the quantized mirror: ~2× faster,
/// ~3.7× less RAM than the fp32 original, identical id2label).
pub const DEFAULT_NLI_MODEL_REPO: &str = "Xenova/nli-deberta-v3-xsmall";

/// Single source of truth for the `[rerank].model` default.
///
/// Resolved through `crate::rerank`'s `RERANKERS` spec table; an unknown
/// name loads this default. `rerank::default_is_spec_anchored_and_is_the_invalid_config_fallback`
/// is the drift guard. Lives here, in the `types` foundation, for the same
/// reason as [`DEFAULT_NLI_MODEL_REPO`].
///
/// `jina-turbo-q` (uint8-quantized `jinaai/jina-reranker-v1-turbo-en`) over the
/// fp32 export of the same model: 1.55× faster at equal quality (nDCG 0.945 vs
/// 0.946) and 36.5 MB instead of 144 MB. See
/// `docs/contributors/embedding-model-alternatives.md` (R3) for why this model
/// family was chosen over `bge-reranker-base` in the first place.
pub const DEFAULT_RERANK_MODEL: &str = "jina-turbo-q";

/// Weights for scoring components.
///
/// Trust and scope are applied as multipliers on the entire score,
/// not as weighted components here. Scope uses depth decay
/// (`depth_decay_base` / `depth_decay_floor`) from [`ScoringConfig`].
///
/// Active weights should sum to 1.0 (± 0.001). Use [`ScoringWeights::validate`]
/// to check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringWeights {
    /// Keyword match weight (optional — only present in `with_keyword` mode)
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub keyword: Option<f64>,

    /// Semantic similarity weight (optional - not available in degraded mode)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic: Option<f64>,

    /// Relevance weight (criticality * decay).
    ///
    /// Required in every weight table a config writes, and the struct has
    /// no container serde default on purpose: the weights must sum to 1, and
    /// filling an absent `semantic` from [`ScoringWeights::default`] would
    /// break a valid `scope_only = { relevance = 1.0 }`.
    pub relevance: f64,
}

impl ScoringWeights {
    /// Validate that each weight is a finite value in `[0, 1]` and that the
    /// active weights sum to 1.0 ± 0.001.
    ///
    /// The per-weight range check must come first: with a NaN weight the sum
    /// is NaN and `NaN > 0.001` is false, so the sum check alone would
    /// ACCEPT `semantic = nan` (TOML parses the `nan` literal) — and every
    /// composite score downstream would be NaN, silently emptying results.
    pub fn validate(&self, mode_name: &str) -> Result<(), anyhow::Error> {
        for (name, weight) in [
            ("keyword", self.keyword),
            ("semantic", self.semantic),
            ("relevance", Some(self.relevance)),
        ] {
            if let Some(w) = weight {
                if !(0.0..=1.0).contains(&w) {
                    anyhow::bail!(
                        "scoring.{}.{} must be between 0.0 and 1.0 (got {})",
                        mode_name,
                        name,
                        w
                    );
                }
            }
        }
        let sum = self.keyword.unwrap_or(0.0) + self.semantic.unwrap_or(0.0) + self.relevance;
        if (sum - 1.0).abs() > 0.001 {
            anyhow::bail!(
                "scoring.{} weights sum to {} (expected 1.0 ± 0.001)",
                mode_name,
                sum
            );
        }
        Ok(())
    }
}

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            keyword: None,
            semantic: Some(0.55),
            relevance: 0.45,
        }
    }
}

/// Scoring configuration for different retrieval modes
///
/// `#[serde(default)]`: a partial `[retrieval.scoring]` section keeps every
/// field it does not name at its default, instead of failing to parse (which
/// made the whole config file fall back to defaults).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoringConfig {
    /// Weights when both query and scope are provided
    pub with_query: ScoringWeights,

    /// Weights when keyword search is active (search path)
    #[serde(default = "ScoringConfig::default_with_keyword")]
    pub with_keyword: ScoringWeights,

    /// Weights for scope-only retrieval
    pub scope_only: ScoringWeights,

    /// Weights for degraded mode (no embeddings)
    pub degraded: ScoringWeights,

    /// Neutral base for the scope multiplier under logical-only context (default 0.5).
    ///
    /// When a query provides a `path`, scope scoring uses depth decay
    /// (`depth_decay_base` / `depth_decay_floor`) and this field is unused.
    /// When a query provides only `logical` context, the multiplier is
    /// `scope_multiplier_floor + logical_bonus` (capped at 1.0) for memories
    /// with a related logical scope, the bare floor for memories with no
    /// logical scopes, and 0.0 for memories whose logical scopes are
    /// unrelated. Without this floor the logical bonus (max 0.3) alone would
    /// drag every logical-only result below `retrieval.relevance_threshold`.
    #[serde(default = "ScoringConfig::default_scope_multiplier_floor")]
    pub scope_multiplier_floor: f64,

    /// Floor for the trust multiplier (default 0.5).
    ///
    /// Trust is applied as a post-multiplier: `floor + (1 - floor) * trust_weight`.
    /// This prevents low-trust memories from being suppressed too aggressively
    /// when combined with other multipliers (scope, challenge).
    #[serde(default = "ScoringConfig::default_trust_multiplier_floor")]
    pub trust_multiplier_floor: f64,

    /// Penalty subtracted from score when memory is challenged. Either a
    /// legacy flat value (`challenge_penalty = 0.10`) applied to every class,
    /// or per-epistemic-class values (the default:
    /// `{ fact = 0.15, observation = 0.20, decision = 0.05 }`).
    ///
    /// Applied as `score -= penalty` instead of multiplicative, so the impact
    /// is uniform regardless of trust/scope combination.
    #[serde(default = "ScoringConfig::default_challenge_penalty")]
    pub challenge_penalty: ChallengePenalty,

    /// Base for exponential depth decay of physical scope scores (default 0.82).
    ///
    /// Physical scope scores use `max(depth_decay_floor, depth_decay_base^depth)`
    /// where depth is the number of directory levels between the memory scope
    /// and the queried file path.
    #[serde(default = "ScoringConfig::default_depth_decay_base")]
    pub depth_decay_base: f64,

    /// Floor for depth decay — minimum scope score regardless of depth (default 0.3).
    #[serde(default = "ScoringConfig::default_depth_decay_floor")]
    pub depth_decay_floor: f64,

    /// Situation-conditioned epistemic-class weighting (post-multiplier).
    #[serde(default)]
    pub situation: SituationConfig,

    /// Flat subtraction for a memory with a **confirmed** `contradicts` edge
    /// to a live memory (default 0.0 = off). Applied beside
    /// `challenge_penalty`, once however many such edges it has. Both ends of
    /// an undirected contradiction are penalized: without a reviewer's
    /// direction neither side is known to be right. A proposed edge never
    /// counts, and a reviewer who picks a direction turns the edge into
    /// `supersedes`, whose target is invalidated (hidden) instead.
    #[serde(default)]
    pub contradicts_penalty: f64,

    /// Per-supporter boost from confirmed incoming `supports` edges from live
    /// memories (default 0.0 = off): multiplier
    /// `1 + supports_boost * min(n, 3)`. At most 0.1, so three supporters
    /// lift a score by 30% at the very most.
    #[serde(default)]
    pub supports_boost: f64,

    /// Weight of the usage boost (default 0.0 = off):
    /// `1 + usage_weight * min(3, ρ * ln(1 + fetched + 0.3 * injected_sessions))`
    /// with the exposure ratio `ρ = min(1, (fetched + 1) / (injected + returned + 1))`,
    /// so a memory that is only ever injected — and is injected *because*
    /// it already ranks well — cannot reward itself (see
    /// `scoring::usage_multiplier`). At most 0.2.
    #[serde(default)]
    pub usage_weight: f64,
}

/// Upper bound of `retrieval.scoring.supports_boost`.
pub const MAX_SUPPORTS_BOOST: f64 = 0.1;
/// Upper bound of `retrieval.scoring.usage_weight`.
pub const MAX_USAGE_WEIGHT: f64 = 0.2;
/// Upper bound of `retrieval.expand_links` (and of a query's own value).
pub const MAX_EXPAND_LINKS: usize = 20;

/// Challenge penalty: legacy flat value or per-epistemic-class values.
///
/// Untagged so existing `config.toml` files with `challenge_penalty = 0.10`
/// keep parsing (as `Flat`, applied to every class). The per-class ordering
/// rationale: a contradicted observation is cheap to re-measure (suppress
/// hardest, 0.20); a contradicted fact is probably stale (moderate, 0.15); a
/// contested decision must remain visible together with its dispute
/// (mildest, 0.05).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ChallengePenalty {
    /// One penalty for every epistemic class (legacy shape).
    Flat(f64),
    /// Per-class penalties.
    PerClass {
        fact: f64,
        observation: f64,
        decision: f64,
    },
}

impl ChallengePenalty {
    /// The penalty for a class, clamped to [0,1] on read (config and file
    /// data are unvalidated at fuzz boundaries; non-finite values read as 0).
    pub fn penalty_for(&self, epistemic: crate::Epistemic) -> f64 {
        let raw = match self {
            ChallengePenalty::Flat(v) => *v,
            ChallengePenalty::PerClass {
                fact,
                observation,
                decision,
            } => match epistemic {
                crate::Epistemic::Fact => *fact,
                crate::Epistemic::Observation => *observation,
                crate::Epistemic::Decision => *decision,
            },
        };
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Validate every carried value is in [0,1].
    pub fn validate(&self) -> anyhow::Result<()> {
        let values = match self {
            ChallengePenalty::Flat(v) => [*v, 0.0, 0.0],
            ChallengePenalty::PerClass {
                fact,
                observation,
                decision,
            } => [*fact, *observation, *decision],
        };
        for v in values {
            if !(0.0..=1.0).contains(&v) {
                anyhow::bail!("scoring.challenge_penalty values must be in [0.0, 1.0]");
            }
        }
        Ok(())
    }
}

impl Default for ChallengePenalty {
    fn default() -> Self {
        ChallengePenalty::PerClass {
            fact: 0.15,
            observation: 0.20,
            decision: 0.05,
        }
    }
}

/// Per-class profile values for one situation. Each value ∈ [0,1] feeds the
/// floor transform: `multiplier = floor + (1 - floor) * value`.
///
/// Deliberately exactly three `f64` class fields and nothing else —
/// situation profiles are class-conditioned CONSTANTS, never age-conditioned
/// (decay is the only age-sensitive scoring channel; see the no-double-decay
/// invariant).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SituationProfile {
    #[serde(default = "default_profile_weight")]
    pub fact: f64,
    #[serde(default = "default_profile_weight")]
    pub observation: f64,
    #[serde(default = "default_profile_weight")]
    pub decision: f64,
}

fn default_profile_weight() -> f64 {
    1.0
}

impl Default for SituationProfile {
    fn default() -> Self {
        Self {
            fact: 1.0,
            observation: 1.0,
            decision: 1.0,
        }
    }
}

impl SituationProfile {
    /// Profile value for a class, clamped to [0,1]; non-finite ⇒ neutral 1.0
    /// (config values are unvalidated file data — the fuzzer ignores
    /// `validate`, and scoring must stay finite).
    pub fn value_for(&self, epistemic: super::Epistemic) -> f64 {
        let raw = match epistemic {
            super::Epistemic::Fact => self.fact,
            super::Epistemic::Observation => self.observation,
            super::Epistemic::Decision => self.decision,
        };
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    fn validate(&self, name: &str) -> Result<(), anyhow::Error> {
        for (field, v) in [
            ("fact", self.fact),
            ("observation", self.observation),
            ("decision", self.decision),
        ] {
            if !(0.0..=1.0).contains(&v) {
                anyhow::bail!("scoring.situation.{name}.{field} must be in [0,1] (got {v})");
            }
        }
        Ok(())
    }
}

/// Situation-conditioned scoring: a fourth post-multiplier (after scope and
/// trust) that reweights epistemic classes by the querying agent's
/// situation. Neutral (1.0) when a query carries no situation.
///
/// `multiplier = floor + (1 - floor) * profile[situation][class]`
///
/// The floor is load-bearing: with the default 0.6, a class can be
/// down-weighted at most 40%, keeping a criticality-0.8 exact-scope memory
/// above the default relevance threshold at the lowest profile value (same
/// reasoning as `scope_multiplier_floor` — see the regression history
/// there).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SituationConfig {
    /// Multiplier floor (default 0.6). 1.0 disables situation weighting.
    #[serde(default = "SituationConfig::default_floor")]
    pub floor: f64,

    /// SessionStart: static facts and project-wide decisions matter most.
    #[serde(default = "SituationConfig::default_session_start")]
    pub session_start: SituationProfile,

    /// FileEdit: decisions (and hazard-facts) binding on the file dominate.
    #[serde(default = "SituationConfig::default_file_edit")]
    pub file_edit: SituationProfile,

    /// Debugging: observations rank highest.
    #[serde(default = "SituationConfig::default_debugging")]
    pub debugging: SituationProfile,

    /// DesignChoice: prior decisions and their rationale dominate.
    #[serde(default = "SituationConfig::default_design_choice")]
    pub design_choice: SituationProfile,
}

impl SituationConfig {
    fn default_floor() -> f64 {
        0.6
    }

    fn default_session_start() -> SituationProfile {
        SituationProfile {
            fact: 1.0,
            observation: 0.5,
            decision: 0.8,
        }
    }

    fn default_file_edit() -> SituationProfile {
        SituationProfile {
            fact: 0.7,
            observation: 0.7,
            decision: 1.0,
        }
    }

    fn default_debugging() -> SituationProfile {
        SituationProfile {
            fact: 0.6,
            observation: 1.0,
            decision: 0.7,
        }
    }

    fn default_design_choice() -> SituationProfile {
        SituationProfile {
            fact: 0.8,
            observation: 0.7,
            decision: 1.0,
        }
    }

    /// Profile for a situation.
    pub fn profile(&self, situation: super::Situation) -> &SituationProfile {
        match situation {
            super::Situation::SessionStart => &self.session_start,
            super::Situation::FileEdit => &self.file_edit,
            super::Situation::Debugging => &self.debugging,
            super::Situation::DesignChoice => &self.design_choice,
        }
    }

    /// The effective multiplier for (situation, class), floor-transformed.
    /// Non-finite floor ⇒ neutral 1.0.
    pub fn multiplier(&self, situation: super::Situation, epistemic: super::Epistemic) -> f64 {
        let floor = if self.floor.is_finite() {
            self.floor.clamp(0.0, 1.0)
        } else {
            return 1.0;
        };
        floor + (1.0 - floor) * self.profile(situation).value_for(epistemic)
    }

    /// Validate floor and every profile value ∈ [0,1].
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if !(0.0..=1.0).contains(&self.floor) {
            anyhow::bail!(
                "scoring.situation.floor must be in [0,1] (got {})",
                self.floor
            );
        }
        self.session_start.validate("session_start")?;
        self.file_edit.validate("file_edit")?;
        self.debugging.validate("debugging")?;
        self.design_choice.validate("design_choice")?;
        Ok(())
    }
}

impl Default for SituationConfig {
    fn default() -> Self {
        Self {
            floor: Self::default_floor(),
            session_start: Self::default_session_start(),
            file_edit: Self::default_file_edit(),
            debugging: Self::default_debugging(),
            design_choice: Self::default_design_choice(),
        }
    }
}

impl ScoringConfig {
    fn default_with_keyword() -> ScoringWeights {
        ScoringWeights {
            keyword: Some(0.45),
            semantic: Some(0.30),
            relevance: 0.25,
        }
    }

    fn default_scope_multiplier_floor() -> f64 {
        0.5
    }

    fn default_trust_multiplier_floor() -> f64 {
        0.5
    }

    fn default_challenge_penalty() -> ChallengePenalty {
        ChallengePenalty::default()
    }

    fn default_depth_decay_base() -> f64 {
        0.82
    }

    fn default_depth_decay_floor() -> f64 {
        0.3
    }
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            with_query: ScoringWeights::default(),
            with_keyword: Self::default_with_keyword(),
            scope_only: ScoringWeights {
                keyword: None,
                semantic: None,
                relevance: 1.0,
            },
            degraded: ScoringWeights {
                keyword: None,
                semantic: None,
                relevance: 1.0,
            },
            scope_multiplier_floor: 0.5,
            trust_multiplier_floor: 0.5,
            challenge_penalty: ChallengePenalty::default(),
            depth_decay_base: 0.82,
            depth_decay_floor: 0.3,
            situation: SituationConfig::default(),
            contradicts_penalty: 0.0,
            supports_boost: 0.0,
            usage_weight: 0.0,
        }
    }
}

impl ScoringConfig {
    /// Whether any knob that reads the `edges` table is on. Off ⇒ the engine
    /// performs no edge lookup at all.
    pub fn edge_signals_enabled(&self) -> bool {
        self.contradicts_penalty > 0.0 || self.supports_boost > 0.0
    }

    /// Whether the usage boost is on. Off ⇒ no usage read.
    pub fn usage_signal_enabled(&self) -> bool {
        self.usage_weight > 0.0
    }
}

/// Trust weights by provenance source
///
/// `#[serde(default)]`: a partial `[trust_weights]` section keeps the
/// default of every weight it does not name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrustWeights {
    /// Human-created memories
    pub human: f64,

    /// Agent-created memories
    pub agent: f64,

    /// Inferred memories
    pub inferred: f64,

    /// Imported memories
    pub imported: f64,
}

impl TrustWeights {
    /// Validate that each trust weight is in [0.0, 1.0].
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        for (name, value) in [
            ("human", self.human),
            ("agent", self.agent),
            ("inferred", self.inferred),
            ("imported", self.imported),
        ] {
            if !(0.0..=1.0).contains(&value) {
                anyhow::bail!("trust_weights.{} ({}) must be in [0.0, 1.0]", name, value);
            }
        }
        Ok(())
    }
}

impl Default for TrustWeights {
    fn default() -> Self {
        Self {
            human: 1.0,
            agent: 0.85,
            inferred: 0.6,
            imported: 0.7,
        }
    }
}

/// Search-specific configuration
///
/// `#[serde(default)]`: a partial `[search]` section keeps the default of
/// every field it does not name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// Retired: read by nothing (no blend formula ever took a weight). Still
    /// parsed so a config that sets it loads; the loader warns and `doctor`
    /// reports it ([`EngramConfig::retired_keys`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_weight: Option<f64>,

    /// Minimum score threshold for search results (results below this are filtered out).
    pub threshold: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            semantic_weight: None,
            threshold: 0.2,
        }
    }
}

/// Thresholds for various operations
///
/// `#[serde(default)]`: a partial `[thresholds]` section keeps the default
/// of every field it does not name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ThresholdsConfig {
    /// Retired: read by nothing (no code marks a memory needs-review from a
    /// score). Still parsed so a config that sets it loads; the loader warns
    /// and `doctor` reports it ([`EngramConfig::retired_keys`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs_review: Option<f64>,

    /// Score threshold for garbage collection
    pub gc: f64,

    /// Score threshold for compression
    pub compress: f64,
}

impl Default for ThresholdsConfig {
    fn default() -> Self {
        Self {
            needs_review: None,
            gc: 0.05,
            compress: 0.4,
        }
    }
}

/// Recency-based review-suggestion settings.
///
/// EngramDB nudges agents and users to revisit memories that have gone stale —
/// active memories that have not been touched (updated or verified) in a while.
/// This is a *review* trigger, not a TTL: nothing is deleted or hidden. The
/// suggestion is surfaced by the MCP session-end prompt and the `review` tool,
/// and stale memories are ranked by criticality so the ones most worth
/// re-verifying float to the top (recency by itself is indifferent to utility).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewConfig {
    /// Active memories whose last update is older than this many days are
    /// surfaced as review suggestions. `None` disables the recency trigger.
    #[serde(default = "default_review_recency_days")]
    pub recency_days: Option<u64>,
}

/// Default recency window before an untouched active memory is suggested for
/// review. 90 days matches the default telemetry retention window and is long
/// enough that routinely-referenced memories (which bump `updated_at` on every
/// edit/resolve) never trip it.
fn default_review_recency_days() -> Option<u64> {
    Some(90)
}

impl Default for ReviewConfig {
    fn default() -> Self {
        Self {
            recency_days: default_review_recency_days(),
        }
    }
}

impl ReviewConfig {
    /// Validate the recency window bounds (mirrors `stats.retention_days`).
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if let Some(days) = self.recency_days {
            if days == 0 {
                anyhow::bail!(
                    "review.recency_days must be >= 1 (0 is ambiguous). Set a positive \
                     number of days, or omit the field to use the default (90)."
                );
            }
            if days > 3650 {
                anyhow::bail!("review.recency_days ({}) must be <= 3650", days);
            }
        }
        Ok(())
    }
}

/// Retrieval configuration
///
/// `#[serde(default)]`: a partial `[retrieval]` section (for example only
/// `relevance_threshold = 0.3`) keeps the other fields at their defaults.
/// Without it the section failed to parse and the whole config file was
/// ignored, so the threshold could not be tuned at all.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RetrievalConfig {
    /// Minimum relevance score threshold. In rank mode with query text it is
    /// applied to the reranked score when a reranker ran.
    pub relevance_threshold: f64,

    /// Rank mode: when no candidate clears `relevance_threshold`, return this
    /// many of the best-scoring candidates, each marked `below_threshold`,
    /// instead of an empty result. `0` keeps the empty result. Rank mode is
    /// "browse by relevance"; an empty answer sent agents to read the store
    /// files directly instead.
    pub rank_fallback: usize,

    /// Maximum number of results to return
    pub max_results: usize,

    /// Whether to include expired memories
    pub include_expired: bool,

    /// Scoring configuration
    pub scoring: ScoringConfig,

    /// Default for a query's `expand_links`: how many one-hop neighbours of
    /// the top hits to add, following confirmed `supports`, `derived_from`
    /// and `related_to` edges (default 0 = off; at most
    /// [`MAX_EXPAND_LINKS`]). A query's own value overrides it; hooks always
    /// pass 0.
    pub expand_links: usize,

    /// Score of an expanded neighbour as a fraction of the hit it was reached
    /// from (default 0.5, in `(0, 1]`).
    pub expand_links_decay: f64,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            relevance_threshold: 0.45,
            rank_fallback: 3,
            max_results: 10,
            include_expired: false,
            scoring: ScoringConfig::default(),
            expand_links: 0,
            expand_links_decay: 0.5,
        }
    }
}

/// Embedding transport backend preference.
///
/// Controls whether the local model engine (`engram-burn`) or an Ollama server
/// runs the embedding model.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbeddingBackend {
    /// The local model when the provider has one, else (or when it does not
    /// load) Ollama (default).
    ///
    /// `"tract"` is accepted as an alias so a config written for the removed
    /// pure-Rust backend keeps loading; it now resolves like any other `auto`.
    #[default]
    #[serde(alias = "tract")]
    Auto,
    /// Only use an Ollama server.
    Ollama,
    /// Only use the local engine (`engram-burn`: the uint8 MiniLM models on
    /// Rust kernels), no fallback. A provider with no local model disables
    /// embeddings.
    ///
    /// `"onnx"` is accepted as an alias: it named the same local-only choice
    /// when the local engine was ONNX Runtime (in 0.9 and earlier).
    #[serde(alias = "onnx")]
    Burn,
}

impl std::fmt::Display for EmbeddingBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Ollama => write!(f, "ollama"),
            Self::Burn => write!(f, "burn"),
        }
    }
}

impl std::str::FromStr for EmbeddingBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ollama" => Ok(Self::Ollama),
            // `onnx` named the local-only backend when the local engine was
            // ONNX Runtime (in 0.9 and earlier).
            "burn" | "onnx" => Ok(Self::Burn),
            // Back-compat: the old pure-Rust tract backend (removed in 0.9).
            // An existing config naming it resolves to `auto`.
            "tract" => Ok(Self::Auto),
            other => Err(format!(
                "unknown embedding backend '{}': expected auto, ollama, or burn",
                other
            )),
        }
    }
}

/// Policy when the store's stored embedding model differs from the one in
/// use (e.g. after an upgrade that changes the default embedding model).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReindexOnModelChange {
    /// Don't detect or act (legacy silent behavior; accept mixed vectors).
    Off,
    /// Surface a warning on MCP connect / daemon startup / `doctor`;
    /// keep serving (mildly degraded) — the agent prompts the user to
    /// `engramdb reindex --embeddings-only`.
    #[default]
    Warn,
    /// Surface, and automatically reindex at daemon startup before serving.
    Auto,
    /// Hard-error embedding-dependent operations until the store is
    /// reindexed (strict; guarantees no degraded search).
    Error,
}

/// Every embedding provider name a config may select, with the width of the
/// vectors it produces, in documentation order.
///
/// The one list of provider names: `engramdb::ops`' `provider_specs` table
/// must resolve exactly these (its test checks both backends' widths against
/// this table), and `ops::KNOWN_PROVIDERS` is derived from it. `"onnx"` is the
/// backward-compatible alias of `"all-minilm"`.
pub const EMBEDDING_PROVIDERS: &[(&str, usize)] = &[
    ("onnx", 384),
    ("all-minilm", 384),
    ("all-minilm-l6", 384),
    ("all-minilm-l12", 384),
    // Ollama only.
    ("nomic-embed-text", 768),
    ("mxbai-embed-large", 1024),
];

/// The provider name that turns embeddings off on purpose (documented in
/// `docs/users/troubleshooting.md`). Like any name outside
/// [`EMBEDDING_PROVIDERS`] it resolves to no model, but it is not reported as
/// a problem by [`EmbeddingsConfig::problems`].
pub const EMBEDDINGS_OFF: &str = "none";

/// The vector width `provider` produces, or `None` for a name outside
/// [`EMBEDDING_PROVIDERS`] (which disables embeddings).
pub fn embedding_provider_dimensions(provider: &str) -> Option<usize> {
    EMBEDDING_PROVIDERS
        .iter()
        .find(|(name, _)| *name == provider)
        .map(|(_, dimensions)| *dimensions)
}

/// Embeddings provider configuration
///
/// Deserialized through [`RawEmbeddingsConfig`]: every field may be left out.
/// A missing `dimensions` is the provider's own width
/// ([`embedding_provider_dimensions`]); a written one is kept verbatim, right
/// or wrong, and [`EmbeddingsConfig::problems`] reports a mismatch.
/// Serialization is the plain derived form (it always writes `dimensions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "RawEmbeddingsConfig")]
pub struct EmbeddingsConfig {
    /// Transport backend: "auto" (default), "burn" (local only; "onnx" is its
    /// alias), or "ollama".
    pub backend: EmbeddingBackend,
    /// Embedding model name, one of [`EMBEDDING_PROVIDERS`] (default
    /// `"onnx"`, the alias of `"all-minilm"`). Any other name disables
    /// embeddings; [`EMBEDDINGS_OFF`] does so on purpose.
    pub provider: String,
    /// Embedding vector dimensionality. Defaults to the provider's width
    /// (384 for an unknown provider).
    pub dimensions: usize,
    /// Maximum input tokens before truncation (default 256, MiniLM's limit)
    pub max_tokens: usize,
    /// What to do when the store's embeddings were produced by a
    /// different model than the one now in use (default: warn).
    pub reindex_on_model_change: ReindexOnModelChange,

    /// Embed a per-memory metadata vector (`"{title}. {summary}. tags: …"`)
    /// as an extra chunk row alongside the content chunks (default: true).
    ///
    /// The offline benchmark (`docs/contributors/embedding-analysis.md`, E1)
    /// showed this lifts MRR@10 ~0.75→0.89 by making title/tag signal
    /// reachable by vector search without diluting content chunks. When
    /// false, the legacy composition (`"{summary} {content}"` chunked as one
    /// text) is used. Toggling this changes what vectors *should* contain —
    /// run `engramdb reindex --embeddings-only` afterwards; it is not a
    /// model change, so the embedding fingerprint does not detect it.
    pub metadata_vector: bool,

    /// Number of independent embedding model sessions to load and
    /// round-robin across.
    ///
    /// One session serializes all inference behind its mutex, so under
    /// concurrent load (the shared daemon serving N agent sessions)
    /// throughput is mutex-bound. `None` (the default) auto-sizes via
    /// [`EmbeddingsConfig::resolved_pool_size`] to `cores/2` for long-lived
    /// multi-tenant contexts (daemon / MCP server); one-shot CLI runs pass
    /// `1` explicitly regardless. `Some(1)` forces a single session;
    /// `Some(n)` pins the pool to `n`. Each pooled session gets
    /// `cores / pool_size` intra-op threads
    /// ([`EmbeddingsConfig::session_intra_threads`]), the same
    /// `pool_size × intra_threads ≤ cores` rule that bounds the NLI/T5
    /// sessions.
    pub pool_size: Option<usize>,
}

/// The on-disk shape of `[embeddings]`: every field optional, so a partial
/// section parses. Converted by `From`, which destructures it exhaustively so
/// a field added to one struct and not the other fails to compile.
#[derive(Deserialize)]
struct RawEmbeddingsConfig {
    #[serde(default)]
    backend: EmbeddingBackend,
    #[serde(default = "default_embedding_provider")]
    provider: String,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default = "default_embedding_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    reindex_on_model_change: ReindexOnModelChange,
    #[serde(default = "default_metadata_vector")]
    metadata_vector: bool,
    #[serde(default)]
    pool_size: Option<usize>,
}

impl From<RawEmbeddingsConfig> for EmbeddingsConfig {
    fn from(raw: RawEmbeddingsConfig) -> Self {
        let RawEmbeddingsConfig {
            backend,
            provider,
            dimensions,
            max_tokens,
            reindex_on_model_change,
            metadata_vector,
            pool_size,
        } = raw;
        let dimensions = dimensions.unwrap_or_else(|| {
            embedding_provider_dimensions(&provider).unwrap_or(DEFAULT_EMBEDDING_DIMENSIONS)
        });
        Self {
            backend,
            provider,
            dimensions,
            max_tokens,
            reindex_on_model_change,
            metadata_vector,
            pool_size,
        }
    }
}

/// Width assumed for a provider outside [`EMBEDDING_PROVIDERS`] (the default
/// provider's width, as before `dimensions` could be omitted).
const DEFAULT_EMBEDDING_DIMENSIONS: usize = 384;

fn default_embedding_provider() -> String {
    "onnx".to_string()
}

fn default_embedding_max_tokens() -> usize {
    256
}

/// Composition id recorded in the store manifest when the metadata-vector
/// embed composition is in use (see [`EmbeddingsConfig::metadata_vector`]).
/// `None`/absent in a manifest means the legacy `"{summary} {content}"`
/// composition — exactly what pre-tracking manifests deserialize to.
pub const COMPOSITION_METADATA_V1: &str = "metadata-v1";

impl EmbeddingsConfig {
    /// What is wrong with this section that still lets it load: an unknown
    /// provider (embeddings are then off), or a `dimensions` that differs
    /// from the provider's width. Deliberately not part of
    /// [`EngramConfig::validate`]: a store runs with either today, so the
    /// loader warns and `doctor` reports a Warn instead of refusing.
    pub fn problems(&self) -> Vec<String> {
        if self.provider == EMBEDDINGS_OFF {
            return Vec::new();
        }
        match embedding_provider_dimensions(&self.provider) {
            None => {
                let known: Vec<&str> = EMBEDDING_PROVIDERS.iter().map(|(name, _)| *name).collect();
                vec![format!(
                    "`{}` is not a known embedding provider (known: {}); embeddings are off and search is keyword-only",
                    self.provider,
                    known.join(", ")
                )]
            }
            Some(width) if width != self.dimensions => vec![format!(
                "`{}` produces {}-dimensional vectors but `dimensions = {}`; set {} or delete the key, then run `engramdb reindex --embeddings-only`",
                self.provider, width, self.dimensions, width
            )],
            Some(_) => Vec::new(),
        }
    }

    /// The embed-text composition id this config produces:
    /// [`COMPOSITION_METADATA_V1`] when the metadata vector is on, `None`
    /// for the legacy composition. The single config→manifest mapping — the
    /// stamping sites (first-embed, reindex) and the expected-fingerprint
    /// check all go through here so they can never disagree.
    pub fn composition_id(&self) -> Option<String> {
        self.metadata_vector
            .then(|| COMPOSITION_METADATA_V1.to_string())
    }

    /// Resolve the configured embedding pool size for a machine with
    /// `cores` logical CPUs: the configured value clamped to `[1, cores]`,
    /// else auto `cores/2` (also ≥ 1).
    ///
    /// The upper clamp matches the title pool's policy: each pooled
    /// member is a full model instance with its own threads, so a
    /// typo like `pool_size = 512` would otherwise load 512 copies —
    /// memory blow-up and thread oversubscription with no error. The floor
    /// of 1 means a configured value can never disable embeddings.
    ///
    /// `cores` is passed in (not read from the machine here) so the policy
    /// is deterministically unit-testable. Callers in one-shot contexts
    /// (the CLI) bypass this and pass `1` directly — auto-sizing is for the
    /// long-lived multi-tenant daemon / MCP server, where extra sessions
    /// pay back across many concurrent callers.
    pub fn resolved_pool_size(&self, cores: usize) -> usize {
        self.pool_size
            .unwrap_or((cores / 2).max(1))
            .clamp(1, cores.max(1))
    }

    /// Thread count for each member of an embedding pool of `pool_size` on
    /// a machine with `cores` logical CPUs. `None` means "every CPU".
    ///
    /// - A single member (`pool_size <= 1`, the CLI) uses every core, the
    ///   fastest single-caller setup.
    /// - A pool gets `cores / pool_size` threads per member (at least 1),
    ///   so the members never compete for the same cores.
    ///
    /// Members that each used every core were measured as the worst
    /// configuration (4-vCPU Xeon, MiniLM-L12 uint8, on ONNX Runtime): with
    /// the default pool of 2, one caller got 27 doc/s against 56 for a single
    /// session; with 2 threads per session the same pool did 42 doc/s for
    /// one caller and 81–83 doc/s at 4–8 callers (vs 20–28). See
    /// `experiments/inference-engines/README.md`.
    pub fn session_intra_threads(pool_size: usize, cores: usize) -> Option<usize> {
        (pool_size > 1).then(|| (cores / pool_size).max(1))
    }
}

/// Logical CPU count for auto-sizing pools, or `1` if it can't be queried.
/// The single place the machine is consulted, kept out of the pure
/// `resolved_pool_size` policy functions so those stay testable.
pub fn available_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Serde default for [`EmbeddingsConfig::metadata_vector`]: on. Existing
/// config files without the field pick the new composition up on upgrade
/// (their next `reindex --embeddings-only` or re-embed writes it).
fn default_metadata_vector() -> bool {
    true
}

impl Default for EmbeddingsConfig {
    fn default() -> Self {
        Self {
            backend: EmbeddingBackend::default(),
            provider: default_embedding_provider(),
            dimensions: DEFAULT_EMBEDDING_DIMENSIONS,
            max_tokens: default_embedding_max_tokens(),
            reindex_on_model_change: ReindexOnModelChange::default(),
            metadata_vector: true,
            pool_size: None,
        }
    }
}

/// NLI contradiction detection configuration
///
/// One NLI model serves every epistemic class (§9 conflict routing keys off
/// the class pair, not per-class models). If class-specific NLI models are
/// ever added, `ModelKey` / `model_demands` in `src/ops/provider_cache.rs`
/// must be extended with the new field(s) or the cache will serve a stale
/// model.
///
/// `#[serde(default)]`: a partial `[nli]` section (for example only
/// `enabled = true`) keeps the default of every field it does not name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NliConfig {
    /// Whether NLI contradiction detection is enabled
    pub enabled: bool,

    /// HuggingFace model repository ID
    pub model: String,

    /// Minimum contradiction probability to trigger a challenge (0.0-1.0)
    pub contradiction_threshold: f64,

    /// Maximum number of similar memories to compare against
    pub max_comparisons: usize,

    /// Minimum cosine similarity to consider a memory as a candidate for NLI check
    pub similarity_threshold: f64,
}

/// Whether `id` has the shape of a Hugging Face repository id:
/// `owner/name`, each part made of ASCII letters, digits, `.`, `_` and `-`,
/// and no `..` anywhere.
///
/// A model repository id from a config file is joined into a path under the
/// model cache, so the shape is checked before it gets there.
pub fn is_valid_hf_repo_id(id: &str) -> bool {
    let part_ok = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    let mut parts = id.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    part_ok(owner) && part_ok(name) && !id.contains("..")
}

impl NliConfig {
    /// Validate that NLI configuration values are within acceptable ranges.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if !(0.0..=1.0).contains(&self.contradiction_threshold) {
            anyhow::bail!(
                "nli.contradiction_threshold ({}) must be in [0.0, 1.0]",
                self.contradiction_threshold
            );
        }
        if !(0.0..=1.0).contains(&self.similarity_threshold) {
            anyhow::bail!(
                "nli.similarity_threshold ({}) must be in [0.0, 1.0]",
                self.similarity_threshold
            );
        }
        if self.max_comparisons == 0 {
            anyhow::bail!("nli.max_comparisons must be > 0");
        }
        if !is_valid_hf_repo_id(&self.model) {
            anyhow::bail!(
                "nli.model ({:?}) must be a Hugging Face repository id of the form owner/name",
                self.model
            );
        }
        Ok(())
    }
}

impl Default for NliConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            // Single source of truth: derive from `DEFAULT_NLI_MODEL_REPO`
            // (asserted equal to `nli::DEFAULT_NLI_MODEL.repo` by a test in the
            // nli module) rather than a hand-copied literal, so the default can
            // never drift from the model the NLI loader actually selects
            // (the quantized mirror, identical id2label).
            model: DEFAULT_NLI_MODEL_REPO.to_string(),
            contradiction_threshold: 0.7,
            max_comparisons: 10,
            similarity_threshold: 0.3,
        }
    }
}

/// Configuration for cross-encoder reranking.
///
/// When enabled, a cross-encoder model jointly scores query+document pairs
/// to refine the initial bi-encoder retrieval ranking. This is slower but
/// more accurate for nuanced relevance judgments.
///
/// On by default since the quantized cross-encoder never lost to the baseline
/// on any measured corpus (only ever neutral-to-positive), at ~150 ms/query —
/// see `docs/contributors/embedding-model-alternatives.md`. Note this only
/// ever applies to `RetrievalEngine::query` calls with a reranker attached;
/// the Claude Code hook handlers use `ops::build_engine_without_providers`,
/// which never wires a reranker regardless of this config, so hook latency is
/// unaffected.
///
/// `#[serde(default)]`: a partial `[rerank]` section keeps the default of
/// every field it does not name.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RerankConfig {
    /// Whether reranking is enabled (default: true)
    pub enabled: bool,

    /// Reranker model name (default: [`DEFAULT_RERANK_MODEL`], the uint8
    /// `jina-turbo-q`), the one reranker the local engine runs; any other
    /// name loads it, with a warning.
    pub model: String,

    /// Number of top candidates to rerank (default: 10).
    /// Only the top N results from initial retrieval are passed to the
    /// cross-encoder. This is the measured knee of the quality/cost curve —
    /// both cheaper and better than deeper windows on the benchmarked corpora.
    pub top_n: usize,

    /// Blend weight for rerank score vs original score (default: 0.5).
    /// 0.0 = ignore rerank (original scores only),
    /// 1.0 = use only rerank score.
    /// Formula: blended = (1 - weight) * original + weight * rerank
    pub weight: f64,
}

impl RerankConfig {
    /// Validate that rerank configuration values are within acceptable ranges.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if !(0.0..=1.0).contains(&self.weight) {
            anyhow::bail!("rerank.weight ({}) must be in [0.0, 1.0]", self.weight);
        }
        if self.top_n == 0 {
            anyhow::bail!("rerank.top_n must be > 0");
        }
        Ok(())
    }
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            // Single source of truth, same discipline as `NliConfig::default`:
            // never a hand-copied literal, so the default can't silently name
            // a different model than what actually ships.
            model: DEFAULT_RERANK_MODEL.to_string(),
            // The knee of the quality/cost curve: cheaper AND better than the
            // historical default of 50 (nDCG@10 0.684 vs 0.690, at 1/5 the
            // cross-encoder calls). See
            // `docs/contributors/embedding-model-alternatives.md`.
            top_n: 10,
            weight: 0.5,
        }
    }
}

/// Automatic title-generation configuration.
///
/// `strategy` selects how a memory's title is derived when the caller
/// doesn't supply one explicitly:
/// - `keyword`: RAKE keyword extraction — in-process, no model,
///   negligible cost; never cached/pooled. This is [`TitleStrategy`]'s own
///   `Default`, which the one-shot CLI uses.
/// - `t5` (config default, see [`default_title_strategy`]): abstractive
///   T5-small summarization. The model session is
///   expensive (encoder + decoder load), so when this is configured
///   the daemon / MCP server loads it **once** into the provider bundle
///   (and pools it) instead of rebuilding it on every `create`.
/// - `none`: no automatic title.
///
/// This is the deployment default; the MCP `create` tool's per-call
/// `title_strategy` still overrides it.
///
/// Defaults to `t5`: the shared daemon loads (and pools) the
/// encoder+decoder **once machine-wide**, so the historical per-`create`
/// cost that made keyword the default no longer applies. The one-shot CLI
/// is unaffected — `engramdb add` uses [`TitleStrategy::default`]
/// (`keyword`) so a single command never pays a cold T5 load.
fn default_title_strategy() -> TitleStrategy {
    TitleStrategy::T5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TitleConfig {
    /// Title-generation strategy. Default `t5` (daemon-amortized; see
    /// [`default_title_strategy`]).
    #[serde(default = "default_title_strategy")]
    pub strategy: TitleStrategy,

    /// Number of independent T5 instances to pool when `strategy = "t5"`.
    /// `None` (default) auto-sizes to 2 — the bench-optimal for the heavy
    /// encoder+decoder pair — clamped to the core count, and only in
    /// long-lived multi-tenant contexts (the one-shot CLI always uses 1).
    /// The builder gives each member `cores / pool_size` threads to keep
    /// `pool_size × threads ≤ cores`.
    #[serde(default)]
    pub pool_size: Option<usize>,
}

impl Default for TitleConfig {
    fn default() -> Self {
        Self {
            strategy: default_title_strategy(),
            pool_size: None,
        }
    }
}

impl TitleConfig {
    /// Resolve the T5 title pool size: configured value, else auto `2`
    /// (bench-optimal), never exceeding the core count. Paired with a
    /// reduced per-session `intra_threads` by the caller so the pool does
    /// not oversubscribe the CPU.
    pub fn resolved_pool_size(&self, cores: usize) -> usize {
        self.pool_size.unwrap_or(2).clamp(1, cores.max(1))
    }
}

/// Top-level EngramDB configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngramConfig {
    /// Retrieval settings
    #[serde(default)]
    pub retrieval: RetrievalConfig,

    /// Search-specific settings
    #[serde(default)]
    pub search: SearchConfig,

    /// Embeddings provider settings
    #[serde(default)]
    pub embeddings: EmbeddingsConfig,

    /// A retired `[scope_proximity]` table. Its four-bucket model never
    /// existed in the scorer (physical scope is depth decay,
    /// `[retrieval.scoring] depth_decay_base/floor`), so nothing read it. Kept
    /// as raw TOML so a config that has it (even partly) still loads; see
    /// [`EngramConfig::retired_keys`].
    #[serde(
        rename = "scope_proximity",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub legacy_scope_proximity: Option<toml::Table>,

    /// A retired `[logical_bonus]` table, read by nothing (the logical scope
    /// tiers are fixed in `scope::logical`). Raw TOML, like
    /// [`Self::legacy_scope_proximity`].
    #[serde(
        rename = "logical_bonus",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub legacy_logical_bonus: Option<toml::Table>,

    /// Trust weights by source
    #[serde(default)]
    pub trust_weights: TrustWeights,

    /// Various thresholds
    #[serde(default)]
    pub thresholds: ThresholdsConfig,

    /// Recency-based review-suggestion settings
    #[serde(default)]
    pub review: ReviewConfig,

    /// NLI contradiction detection settings
    #[serde(default)]
    pub nli: NliConfig,

    /// Cross-encoder reranking settings
    #[serde(default)]
    pub rerank: RerankConfig,

    /// Runtime telemetry / statistics collection settings
    #[serde(default)]
    pub stats: StatsConfig,

    /// A `[daemon]` table left over in a **project** config.
    ///
    /// The daemon is one process shared by every project of a user, so its
    /// settings come only from the global config file ([`GlobalConfig`]).
    /// The table is still parsed so an old project config keeps loading, but
    /// it is kept as raw TOML on purpose: nothing can read it as daemon
    /// settings by mistake. The loader warns and `doctor` reports when it is
    /// set; see [`EngramConfig::legacy_daemon_keys`].
    #[serde(rename = "daemon", default, skip_serializing_if = "Option::is_none")]
    pub legacy_daemon: Option<toml::Table>,

    /// Automatic title-generation settings
    #[serde(default)]
    pub title: TitleConfig,

    /// Automatic main-worktree maintenance settings
    #[serde(default)]
    pub maintenance: MaintenanceConfig,

    /// A `[security]` table left over in a **project** config.
    ///
    /// The security gates decide what an agent may do outside its own
    /// project, and a project's config file is committed: in a cloned
    /// repository it is written by whoever wrote the repository. So
    /// `[security]` is read only from the global config file
    /// ([`GlobalConfig`]). The table is still parsed so an old project config
    /// keeps loading, but it is kept as raw TOML on purpose: nothing can read
    /// it as settings by mistake. The loader warns and `doctor` reports when
    /// it is set; see [`EngramConfig::legacy_security_keys`].
    #[serde(rename = "security", default, skip_serializing_if = "Option::is_none")]
    pub legacy_security: Option<toml::Table>,

    /// `[server]`, `[remote]`, `[sync]` and `[dashboard]` tables left over
    /// in a **project** config. These sections come only from the global
    /// config file, the environment and flags (one server and one sync loop
    /// serve every project). Kept as raw TOML so nothing reads them as
    /// settings; the loader warns and `doctor` reports them, see
    /// [`EngramConfig::legacy_global_keys`].
    #[serde(rename = "server", default, skip_serializing_if = "Option::is_none")]
    pub legacy_server: Option<toml::Table>,

    /// See [`Self::legacy_server`].
    #[serde(rename = "remote", default, skip_serializing_if = "Option::is_none")]
    pub legacy_remote: Option<toml::Table>,

    /// See [`Self::legacy_server`].
    #[serde(rename = "sync", default, skip_serializing_if = "Option::is_none")]
    pub legacy_sync: Option<toml::Table>,

    /// See [`Self::legacy_server`].
    #[serde(rename = "dashboard", default, skip_serializing_if = "Option::is_none")]
    pub legacy_dashboard: Option<toml::Table>,

    /// Epistemic-class lifecycle settings (verification, demotion,
    /// promotion, consolidation, invalidation retention)
    #[serde(default)]
    pub epistemic: EpistemicConfig,

    /// Claude Code hook rendering settings
    #[serde(default)]
    pub hooks: HooksConfig,

    /// MCP server surface settings (`[mcp]`)
    #[serde(default)]
    pub mcp: McpConfig,

    /// Memory content constraints (summary length, …)
    #[serde(default)]
    pub content: ContentConfig,

    /// CLI-only display preferences (project-list grouping, …)
    #[serde(default)]
    pub cli: CliConfig,

    /// Past-session harvesting (digest budgets, transcript archiving)
    #[serde(default)]
    pub harvest: HarvestConfig,

    /// Index-currency checking (how hard the staleness check works)
    #[serde(default)]
    pub index: IndexConfig,

    /// Automatic edge proposals (NLI contradictions, embedding neighbours)
    #[serde(default)]
    pub links: LinksConfig,

    /// Handoff memories (`[handoff]`): their sections, when they stop
    /// loading, when gc deletes them, and the save reminder.
    #[serde(default)]
    pub handoff: HandoffConfig,
}

/// Handoff memories (`[handoff]` section): notes one agent session writes
/// for the next one. A project setting, since the sections and the save
/// reminder are a matter of how a project works.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HandoffConfig {
    /// The `##` sections of a handoff, in order. A change is config, not a
    /// schema change: a handoff that lacks a section reads it as unknown.
    pub sections: Vec<String>,
    /// Sections a save must fill.
    pub required: Vec<String>,
    /// Sections the session-start digest shows first, so they are the last
    /// to be cut when its room runs out. A save is never shortened: over
    /// `max_lines` it is refused.
    pub never_trim: Vec<String>,
    /// Lines a handoff should stay under; a longer save is warned.
    pub soft_max_lines: usize,
    /// Lines a handoff may never exceed; a longer save is refused.
    pub max_lines: usize,
    /// `personal` (default: kept on this machine and its synced devices) or
    /// `shared` (committed with the repository).
    pub visibility: Visibility,
    /// An open handoff older than this many days is no longer loaded at
    /// session start (it stays in `handoff list`). `0` turns the limit off.
    pub max_age_days: u32,
    /// gc deletes a continued or closed handoff this many days after it was
    /// continued or closed, never one whose successor is still open. `0`
    /// keeps them forever.
    pub keep_closed_days: u32,
    /// Most handoffs session start loads.
    pub max_loaded: usize,
    /// Characters the session-start digest may take.
    pub digest_chars: usize,
    /// The save reminder: file edits in a session before the Stop hook asks
    /// for a handoff. `0` = edits never trigger it.
    pub nudge_min_edits: u32,
    /// The save reminder: minutes since the session first started (a resume
    /// keeps the first start) before the Stop hook asks. `0` = time never
    /// triggers it.
    pub nudge_min_minutes: u32,
    /// The save reminder on or off.
    pub nudge: bool,
    /// Build a draft handoff from the transcript of a session that ended
    /// without one.
    pub auto_draft: bool,
    /// Prompt phrases that add a reminder to save a handoff (matched case
    /// ignored, on word boundaries). Whole phrases only: single words like
    /// "continue" are everyday prompt words.
    pub save_phrases: Vec<String>,
    /// Prompt phrases that inject the digest, when this session has not seen
    /// it yet.
    pub load_phrases: Vec<String>,
}

impl Default for HandoffConfig {
    fn default() -> Self {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        Self {
            sections: s(&[
                "What Was Worked On",
                "Key Decisions",
                "Lessons Learned",
                "Open Task List",
                "In Progress",
                "Current State",
                "Important Files",
                "Pending Items",
                "Restore Commands",
                "Context & Snippets",
                "User Preferences",
                "Notes",
            ]),
            required: s(&["What Was Worked On"]),
            never_trim: s(&["Lessons Learned", "Open Task List", "In Progress"]),
            soft_max_lines: 300,
            max_lines: 800,
            visibility: Visibility::Personal,
            max_age_days: 30,
            keep_closed_days: 90,
            max_loaded: 3,
            digest_chars: 800,
            nudge_min_edits: 5,
            nudge_min_minutes: 30,
            nudge: true,
            auto_draft: true,
            save_phrases: s(&["wrap up", "hand off", "handoff", "end of session"]),
            load_phrases: s(&[
                "where were we",
                "pick up where",
                "what's next",
                "what is next",
            ]),
        }
    }
}

impl HandoffConfig {
    /// Section names unique and non-empty, every required or never-trimmed
    /// section one of them, sane limits.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.sections.is_empty() {
            anyhow::bail!("handoff.sections must name at least one section");
        }
        let mut seen = std::collections::BTreeSet::new();
        for name in &self.sections {
            let t = name.trim();
            if t.is_empty() || t.contains('\n') || t != name {
                anyhow::bail!("handoff.sections: {name:?} must be one line with no outer spaces");
            }
            if !seen.insert(t.to_lowercase()) {
                anyhow::bail!("handoff.sections names {name:?} twice");
            }
        }
        for (list, names) in [
            ("handoff.required", &self.required),
            ("handoff.never_trim", &self.never_trim),
        ] {
            for name in names {
                if !seen.contains(&name.to_lowercase()) {
                    anyhow::bail!("{list}: {name:?} is not one of handoff.sections");
                }
            }
        }
        if self.max_lines == 0 || self.soft_max_lines > self.max_lines {
            anyhow::bail!(
                "handoff.soft_max_lines ({}) must be at most handoff.max_lines ({}), which must be above 0",
                self.soft_max_lines,
                self.max_lines
            );
        }
        for (list, phrases) in [
            ("handoff.save_phrases", &self.save_phrases),
            ("handoff.load_phrases", &self.load_phrases),
        ] {
            for p in phrases {
                if p.trim().chars().count() < 3 || p.contains('\n') {
                    anyhow::bail!("{list}: {p:?} must be one line of at least 3 characters");
                }
            }
        }
        if !(1..=20).contains(&self.max_loaded) {
            anyhow::bail!("handoff.max_loaded ({}) must be in 1..=20", self.max_loaded);
        }
        if !(400..=4000).contains(&self.digest_chars) {
            anyhow::bail!(
                "handoff.digest_chars ({}) must be in 400..=4000",
                self.digest_chars
            );
        }
        Ok(())
    }
}

/// Automatic proposal of typed memory edges (`[links]` section).
///
/// Two proposers write `status: proposed` edges into memory files when a
/// memory is embedded on create (and on an MCP update): an NLI contradiction
/// becomes a proposed `contradicts` edge, and an embedding neighbour above
/// `related_threshold` a proposed `related_to` (above `duplicate_threshold`,
/// `duplicates`). A proposal never changes a score; a reviewer confirms or
/// rejects it (`engramdb link`, MCP `link_status`, the dashboard).
///
/// **Not part of the provider cache's model keys**: the proposers reuse the
/// vectors and NLI results the ingest already computed and load no model of
/// their own, so these fields must never be folded into a model key.
///
/// The thresholds are on the vector search's similarity score (the scale
/// `[nli].similarity_threshold` uses; 1.0 = identical). For the default
/// unit-length embeddings that score is `1 / (3 - 2·cos)`, so 0.80 is a
/// cosine of about 0.88 and 0.92 about 0.96.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LinksConfig {
    /// Propose a `contradicts` edge for each NLI contradiction (needs
    /// `[nli].enabled`). The NLI challenge itself is written either way.
    #[serde(default = "default_true")]
    pub propose_contradictions: bool,

    /// Propose `related_to` / `duplicates` edges to embedding neighbours.
    #[serde(default = "default_true")]
    pub propose_similar: bool,

    /// Similarity score at or above which a neighbour is proposed as
    /// `related_to`.
    #[serde(default = "default_related_threshold")]
    pub related_threshold: f64,

    /// Similarity score at or above which a neighbour is proposed as
    /// `duplicates` instead.
    #[serde(default = "default_duplicate_threshold")]
    pub duplicate_threshold: f64,

    /// Nearest neighbours examined per embedded memory.
    #[serde(default = "default_similar_candidates")]
    pub similar_candidates: usize,

    /// Most pending (`proposed`) automatic edges one memory may take part in.
    /// A proposal is skipped when either end is at the cap, so a noisy model
    /// cannot flood a committed file; confirming or rejecting one frees a
    /// slot. `0` turns both proposers off.
    #[serde(default = "default_max_proposals_per_memory")]
    pub max_proposals_per_memory: usize,
}

fn default_related_threshold() -> f64 {
    0.80
}

fn default_duplicate_threshold() -> f64 {
    0.92
}

fn default_similar_candidates() -> usize {
    5
}

fn default_max_proposals_per_memory() -> usize {
    3
}

impl Default for LinksConfig {
    fn default() -> Self {
        Self {
            propose_contradictions: true,
            propose_similar: true,
            related_threshold: default_related_threshold(),
            duplicate_threshold: default_duplicate_threshold(),
            similar_candidates: default_similar_candidates(),
            max_proposals_per_memory: default_max_proposals_per_memory(),
        }
    }
}

impl LinksConfig {
    /// Thresholds in `[0, 1]` and ordered; a bounded candidate count.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        for (name, v) in [
            ("links.related_threshold", self.related_threshold),
            ("links.duplicate_threshold", self.duplicate_threshold),
        ] {
            if !(0.0..=1.0).contains(&v) {
                anyhow::bail!("{name} ({v}) must be in [0.0, 1.0]");
            }
        }
        if self.duplicate_threshold < self.related_threshold {
            anyhow::bail!(
                "links.duplicate_threshold ({}) must be >= links.related_threshold ({})",
                self.duplicate_threshold,
                self.related_threshold
            );
        }
        if self.similar_candidates > 50 {
            anyhow::bail!(
                "links.similar_candidates ({}) must be at most 50",
                self.similar_candidates
            );
        }
        if self.max_proposals_per_memory > 32 {
            anyhow::bail!(
                "links.max_proposals_per_memory ({}) must be at most 32",
                self.max_proposals_per_memory
            );
        }
        Ok(())
    }

    /// Whether the similarity proposer runs at all.
    pub fn similar_enabled(&self) -> bool {
        self.propose_similar && self.max_proposals_per_memory > 0 && self.similar_candidates > 0
    }

    /// Whether the contradiction proposer runs at all.
    pub fn contradictions_enabled(&self) -> bool {
        self.propose_contradictions && self.max_proposals_per_memory > 0
    }
}

/// Settings for harvesting past Claude Code sessions (`[harvest]` section).
///
/// **Not part of the provider cache's model keys** (`model_demands` in
/// `src/ops/provider_cache.rs`). Harvesting loads no model, so these fields
/// must never be folded into a model key — doing so would reload cached
/// embedding/NLI/reranker models every time a budget was tweaked.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HarvestConfig {
    /// Character budget for a single-session deep read (`harvest show`).
    ///
    /// Deliberately large: a 2.9 MB transcript digests to roughly 60 KB, so
    /// this is effectively "the whole session" with a ceiling against a
    /// pathological one. `0` means unlimited.
    #[serde(default = "default_digest_budget")]
    pub digest_budget: usize,

    /// Include assistant reasoning blocks in digests.
    #[serde(default)]
    pub include_thinking: bool,

    /// Include subagent (`isSidechain`) turns in digests.
    #[serde(default)]
    pub include_sidechains: bool,

    /// Archive each session's transcript when the session ends.
    ///
    /// On by default: Claude Code prunes its own transcripts, so without a
    /// copy taken at session end, harvesting a conversation weeks later is
    /// simply not possible. Archives live in the global data dir, never in
    /// the repo-adjacent `.engramdb/` (see `storage::transcript_archive`).
    #[serde(default = "default_true")]
    pub archive: bool,

    /// Drop archives older than this many days. Defaults to 365 so the
    /// archive cannot grow by age without bound.
    ///
    /// `None` disables age-based eviction but is reachable only
    /// programmatically — TOML has no null literal, so omitting the key
    /// yields the default rather than `None`. From config, set the maximum
    /// of 3650 (10 years) to effectively keep everything and let
    /// `archive_max_bytes` be the only bound. `0` is rejected by validation:
    /// it would evict every archive immediately. Mirrors how
    /// `[stats].retention_days` and `[review].recency_days` handle the same
    /// shape — a fourth idiom here would be the confusing one.
    #[serde(default = "default_archive_retention_days")]
    pub archive_retention_days: Option<u64>,

    /// Total archive budget in bytes; the oldest archives are evicted first
    /// once it is exceeded. `0` disables size-based eviction.
    #[serde(default = "default_archive_max_bytes")]
    pub archive_max_bytes: u64,

    /// Skip archiving a transcript larger than this. `0` disables the limit.
    ///
    /// The compress runs synchronously inside the SessionEnd hook, so an
    /// unbounded one delays session teardown in proportion to file size —
    /// measured ~2s for 20 MB, and note `[profile.release] opt-level = "z"`
    /// propagates through `cc` to `zstd-sys`, so a release build is not
    /// meaningfully faster. A session that large is also the least worth
    /// keeping: its digest would be budget-truncated anyway.
    #[serde(default = "default_archive_max_transcript_bytes")]
    pub archive_max_transcript_bytes: u64,

    /// Build the searchable conversation index during automatic maintenance.
    ///
    /// On by default. With it off, `harvest search` still works but only over
    /// whatever `harvest index` was run by hand — which, for the sessions
    /// nobody reviewed, is nothing.
    #[serde(default = "default_true")]
    pub index: bool,

    /// How long after a session ends before it is indexed unreviewed.
    ///
    /// A session a human settled is indexed on the next maintenance pass
    /// regardless; this window is what makes a session **nobody** reviewed
    /// searchable anyway. Long enough that a same-day `/engram:harvest` still
    /// gets to write its summary first, short enough that a conversation is
    /// findable the next morning.
    #[serde(default = "default_index_after_hours")]
    pub index_after_hours: u64,

    /// Most sessions one automatic pass will embed.
    ///
    /// Maintenance is throttled and best-effort, and indexing is the only
    /// step in it that runs a model per item. A first pass on a machine with
    /// years of history would otherwise embed thousands of conversations
    /// inside one MCP startup; the cap spreads that over successive passes,
    /// newest first.
    #[serde(default = "default_index_batch")]
    pub index_batch: usize,
}

fn default_digest_budget() -> usize {
    200_000
}

fn default_true() -> bool {
    true
}

fn default_archive_retention_days() -> Option<u64> {
    Some(365)
}

/// 2 GiB. Measured compression on real transcripts is ~4.5x (not the ~10x
/// one might assume — transcript payloads are mostly high-entropy text), so
/// this holds on the order of a few thousand typical sessions.
fn default_archive_max_bytes() -> u64 {
    2 * 1024 * 1024 * 1024
}

/// 16 MiB — roughly 5x the largest real session the archive docs cite, which
/// holds the worst-case teardown cost near a second.
fn default_archive_max_transcript_bytes() -> u64 {
    16 * 1024 * 1024
}

/// One day: a session reviewed the same day keeps its curated summary as the
/// first thing written about it, while yesterday's is searchable today.
fn default_index_after_hours() -> u64 {
    24
}

fn default_index_batch() -> usize {
    25
}

impl Default for HarvestConfig {
    fn default() -> Self {
        Self {
            digest_budget: default_digest_budget(),
            include_thinking: false,
            include_sidechains: false,
            archive: true,
            archive_retention_days: default_archive_retention_days(),
            archive_max_bytes: default_archive_max_bytes(),
            archive_max_transcript_bytes: default_archive_max_transcript_bytes(),
            index: true,
            index_after_hours: default_index_after_hours(),
            index_batch: default_index_batch(),
        }
    }
}

impl HarvestConfig {
    /// Effective budget for a single-session read (`0` → unlimited).
    pub fn effective_digest_budget(&self) -> usize {
        if self.digest_budget == 0 {
            usize::MAX
        } else {
            self.digest_budget
        }
    }

    /// Validate the archive bounds.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if let Some(days) = self.archive_retention_days {
            if days == 0 {
                anyhow::bail!(
                    "harvest.archive_retention_days must be >= 1 (0 is ambiguous — it would \
                     evict every archive immediately). Omit the field for the default (365), \
                     or set `archive = false` to stop archiving, or 3650 (the maximum) to \
                     keep archives until the size budget evicts them."
                );
            }
            if days > 3650 {
                // Matches `[stats].retention_days`: an upper bound is what
                // keeps the day arithmetic representable, and 10 years is
                // already "forever" for a transcript archive.
                anyhow::bail!("harvest.archive_retention_days ({days}) must be <= 3650");
            }
        }
        // A zero batch reads as "index nothing", which `index = false`
        // already says unambiguously. Left as an error rather than silently
        // corrected, because a store that quietly indexes nothing looks
        // identical to one where search simply found no match.
        if self.index && self.index_batch == 0 {
            anyhow::bail!(
                "harvest.index_batch must be >= 1 when harvest.index is true — set \
                 `index = false` to turn conversation indexing off instead."
            );
        }
        Ok(())
    }

    /// The unreviewed-session indexing window as a duration.
    pub fn index_after(&self) -> chrono::Duration {
        chrono::Duration::try_hours(self.index_after_hours as i64)
            .unwrap_or_else(chrono::Duration::zero)
    }
}

/// How hard the on-every-read staleness check works to notice that the index
/// has fallen behind the files (`[index].staleness_check`).
///
/// The tiers are cumulative and ordered by cost. Each one runs on **every**
/// `query` / `list` / `get`, which is what makes the default a budget decision
/// rather than a correctness one: `doctor` and `reindex --dry-run` are the
/// unbudgeted authority and always run the exact check.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StalenessCheck {
    /// Compare row count to `.md` count. The historical behaviour, and the
    /// cheapest: `Table::count_rows` reads per-fragment metadata only, and the
    /// file side is one `read_dir`.
    ///
    /// Blind to any edit that leaves the count unchanged — including a hand
    /// edit, a `git checkout`, and a delete paired with a create.
    Counts,

    /// Adds an id-set comparison and a per-file length comparison, for one
    /// `statx` per file plus a narrow index projection.
    ///
    /// The default. It catches every practical drift (an edit that changes the
    /// file's length) without reading a byte of file content. It cannot see an
    /// edit that preserves length exactly — a one-character substitution — and
    /// its clean result says so rather than claiming currency it did not check.
    #[default]
    Size,

    /// Adds a SHA-256 over the files whose length still matches, making the
    /// check exact.
    ///
    /// Opt-in because it reads and hashes every memory file on every read
    /// operation. Bounded by [`IndexConfig::staleness_max_bytes`]; past that
    /// budget the check reports what it managed to verify rather than silently
    /// downgrading to `Size`.
    Content,
}

impl StalenessCheck {
    /// Human-readable tier name, used in the warning so a clean result never
    /// reads as a stronger guarantee than it is.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Counts => "counts",
            Self::Size => "size",
            Self::Content => "content",
        }
    }
}

/// Index-currency checking (`[index]` section).
///
/// **Not part of the provider cache's model keys**, for the same reason
/// `[harvest]` is not: index-currency checking loads no model, so folding these
/// fields into a model key would reload cached embedding/NLI/reranker models
/// every time the tier was tweaked. `model_demands` exhaustively destructures
/// only the model configs, so adding a top-level section here cannot break it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndexConfig {
    /// How much work the on-every-read staleness check does. See
    /// [`StalenessCheck`].
    #[serde(default)]
    pub staleness_check: StalenessCheck,

    /// Byte budget for the `content` tier's hashing, per check.
    ///
    /// Only consulted when `staleness_check = "content"`. Once the files
    /// hashed exceed this, the check stops and reports the drift it found
    /// *plus* the fact that it did not finish — a partial exact check must not
    /// be reported as a clean exact check.
    ///
    /// Rejected at `0` by validation: that would disable the tier the user
    /// explicitly asked for, silently and forever.
    #[serde(default = "default_staleness_max_bytes")]
    pub staleness_max_bytes: u64,
}

/// 8 MiB — roughly 4,000 memories at typical size, hashed in a few
/// milliseconds. Large enough that the budget is invisible on a real store,
/// small enough to bound a pathological one.
fn default_staleness_max_bytes() -> u64 {
    8 * 1024 * 1024
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            staleness_check: StalenessCheck::default(),
            staleness_max_bytes: default_staleness_max_bytes(),
        }
    }
}

impl IndexConfig {
    /// Validate the staleness budget.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.staleness_check == StalenessCheck::Content && self.staleness_max_bytes == 0 {
            anyhow::bail!(
                "index.staleness_max_bytes must be >= 1 when index.staleness_check = \"content\" \
                 (0 would disable the exact tier you asked for). Omit the field for the default \
                 (8388608), or set `staleness_check = \"size\"` to skip content hashing instead."
            );
        }
        Ok(())
    }
}

/// CLI-only display preferences (`[cli]` section).
///
/// These affect only the human-readable terminal output of the `engramdb`
/// binary; the MCP surface and every `--json` path ignore them.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CliConfig {
    /// How `projects list` groups projects under filesystem-directory
    /// headers. Defaults to [`ProjectListGrouping::Auto`].
    #[serde(default)]
    pub project_list_grouping: ProjectListGrouping,
}

/// Default upper bound on a memory summary's length, in characters.
///
/// Historically hard-coded at 100, which agents routinely exceeded; raised
/// to 200 and made configurable via `[content].summary_max_chars`.
pub const DEFAULT_SUMMARY_MAX_CHARS: usize = 200;

/// Memory-content constraints (`[content]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContentConfig {
    /// Maximum length (in characters) allowed for a memory's one-line
    /// summary. Enforced on every create/update/resolve path. Defaults to
    /// [`DEFAULT_SUMMARY_MAX_CHARS`].
    #[serde(default = "ContentConfig::default_summary_max_chars")]
    pub summary_max_chars: usize,
}

impl ContentConfig {
    fn default_summary_max_chars() -> usize {
        DEFAULT_SUMMARY_MAX_CHARS
    }
}

impl Default for ContentConfig {
    fn default() -> Self {
        Self {
            summary_max_chars: Self::default_summary_max_chars(),
        }
    }
}

/// Epistemic-class lifecycle settings (`[epistemic]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EpistemicConfig {
    /// Observations unverified for longer than this many days get a
    /// "re-verify or delete" doctor suggestion.
    #[serde(default = "EpistemicConfig::default_observation_review_days")]
    pub observation_review_days: u64,

    /// Half-life (days) for the off-diagonal Observation decay default.
    /// Consumed by the create path; the pure `default_decay` fn carries the
    /// same built-in constant.
    #[serde(default = "EpistemicConfig::default_observation_half_life_days")]
    pub observation_half_life_days: u64,

    /// Floor for the off-diagonal Observation decay default.
    #[serde(default = "EpistemicConfig::default_observation_decay_floor")]
    pub observation_decay_floor: f64,

    /// When true, the SessionEnd hook runs task demotion for the session's
    /// mapped task.
    #[serde(default)]
    pub demote_on_session_end: bool,

    /// Distinct later sessions retrieving a task-bound decision above
    /// threshold before promotion is suggested.
    #[serde(default = "EpistemicConfig::default_promotion_min_sessions")]
    pub promotion_min_sessions: u64,

    /// When true, the maintenance pass auto-promotes instead of suggesting.
    #[serde(default)]
    pub auto_promote: bool,

    /// Minimum mutually-consistent observations to consolidate into a fact.
    #[serde(default = "EpistemicConfig::default_consolidation_min_sources")]
    pub consolidation_min_sources: usize,

    /// Pairwise embedding similarity threshold for consolidation clusters.
    #[serde(default = "EpistemicConfig::default_consolidation_similarity")]
    pub consolidation_similarity: f64,

    /// When true, the maintenance pass auto-consolidates instead of
    /// suggesting.
    #[serde(default)]
    pub auto_consolidate: bool,

    /// Days an invalidated memory is retained before gc may purge it.
    /// 0 = keep forever.
    #[serde(default = "EpistemicConfig::default_invalidated_retention_days")]
    pub invalidated_retention_days: u64,
}

impl EpistemicConfig {
    fn default_observation_review_days() -> u64 {
        90
    }
    fn default_observation_half_life_days() -> u64 {
        90
    }
    fn default_observation_decay_floor() -> f64 {
        0.2
    }
    fn default_promotion_min_sessions() -> u64 {
        3
    }
    fn default_consolidation_min_sources() -> usize {
        3
    }
    fn default_consolidation_similarity() -> f64 {
        0.85
    }
    fn default_invalidated_retention_days() -> u64 {
        180
    }
}

impl Default for EpistemicConfig {
    fn default() -> Self {
        Self {
            observation_review_days: Self::default_observation_review_days(),
            observation_half_life_days: Self::default_observation_half_life_days(),
            observation_decay_floor: Self::default_observation_decay_floor(),
            demote_on_session_end: false,
            promotion_min_sessions: Self::default_promotion_min_sessions(),
            auto_promote: false,
            consolidation_min_sources: Self::default_consolidation_min_sources(),
            consolidation_similarity: Self::default_consolidation_similarity(),
            auto_consolidate: false,
            invalidated_retention_days: Self::default_invalidated_retention_days(),
        }
    }
}

/// MCP server surface settings (`[mcp]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct McpConfig {
    /// Tools the server marks `_meta["anthropic/alwaysLoad"] = true`.
    ///
    /// Claude Code defers MCP tools behind ToolSearch by default: the model
    /// sees only their names and must load a schema before calling it. In
    /// the memory-tool-use eval, Sonnet 5.5 took that step in 7 of 122 runs
    /// and read `.engramdb/memories/` directly instead. Listing a tool here
    /// keeps its schema in every request, at the cost of those tokens. Other
    /// MCP clients ignore the key. An empty list defers every tool; unknown
    /// names are ignored with a warning.
    #[serde(default = "McpConfig::default_always_load")]
    pub always_load: Vec<String>,
}

impl McpConfig {
    /// The tools a session needs to read, record and correct memories.
    pub const DEFAULT_ALWAYS_LOAD: [&'static str; 5] =
        ["query", "get", "create", "update", "challenge"];

    fn default_always_load() -> Vec<String> {
        Self::DEFAULT_ALWAYS_LOAD
            .iter()
            .map(|s| s.to_string())
            .collect()
    }
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            always_load: Self::default_always_load(),
        }
    }
}

/// Claude Code hook rendering settings (`[hooks]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HooksConfig {
    /// Optional epistemic-class ordering override for context injection.
    /// A single list applied uniformly to ALL situations; when unset the
    /// per-situation defaults apply (SessionStart: fact → decision →
    /// observation; FileEdit: decision → fact → observation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_order: Option<Vec<String>>,

    /// Character budget for the UserPromptSubmit and PreToolUse hooks'
    /// context injection (SessionStart uses its own fixed 2000-char cap).
    #[serde(default = "HooksConfig::default_prompt_context_budget")]
    pub prompt_context_budget: usize,

    /// Characters of each injected memory's body to show under its summary
    /// line. The top-ranked entry gets 2.5x this; a cut body ends with a
    /// `get <id>` pointer. `0` shows summaries only.
    #[serde(default = "HooksConfig::default_preview_chars")]
    pub preview_chars: usize,

    /// UserPromptSubmit: infer the prompt's situation (debugging / design
    /// choice / neither) with the embedding classifier in
    /// `engramdb::prompt_intent`. It uses the model of a shared daemon that is
    /// already running (never starting one), else loads the embedding model
    /// alone in the hook process when its files are already cached. With no
    /// model available, or with this off, the keyword tables decide.
    #[serde(default = "HooksConfig::default_situation_classifier")]
    pub situation_classifier: bool,

    /// UserPromptSubmit: characters from the end of the agent's previous
    /// message used for a second keyword search, whose results fill the
    /// slots the prompt's own search leaves free. Short replies such as
    /// "push it" or "yes" carry their topic in the message they answer.
    /// `0` turns the second search off.
    #[serde(default = "HooksConfig::default_previous_message_chars")]
    pub previous_message_chars: usize,
}

impl HooksConfig {
    fn default_prompt_context_budget() -> usize {
        3000
    }

    fn default_preview_chars() -> usize {
        1000
    }

    fn default_situation_classifier() -> bool {
        true
    }

    fn default_previous_message_chars() -> usize {
        300
    }
}

impl Default for HooksConfig {
    fn default() -> Self {
        Self {
            class_order: None,
            prompt_context_budget: Self::default_prompt_context_budget(),
            preview_chars: Self::default_preview_chars(),
            situation_classifier: Self::default_situation_classifier(),
            previous_message_chars: Self::default_previous_message_chars(),
        }
    }
}

/// The global, per-user config file: `<global_config_dir>/config.toml`.
///
/// It holds the settings that belong to the user rather than to a project:
/// `[daemon]` (the daemon is one process shared by every project and session,
/// so its settings must come from one place), `[security]` (a permission a
/// project's own committed config could grant would be no permission), and
/// the server and sync settings `[server]`, `[remote]`, `[sync]` and
/// `[dashboard]`. Model selection (`[embeddings]`, `[nli]`, `[rerank]`,
/// `[title]`) stays per project, because vectors are stored per project and
/// checked against the project's manifest fingerprint.
///
/// Every key here can also be set by an `ENGRAMDB_*` environment variable
/// ([`GlobalConfig::apply_env`]) and most by a flag (each section's
/// `apply_overrides`); precedence is flag > env > file > default. See
/// [`crate::settings`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GlobalConfig {
    /// Shared embedding daemon settings.
    #[serde(default)]
    pub daemon: DaemonConfig,

    /// Security / access-control settings. Read them through
    /// [`GlobalConfig::effective_security`]: an unset switch takes the
    /// process profile's default.
    #[serde(default)]
    pub security: SecurityConfig,

    /// The network server (`serve --listen`).
    #[serde(default)]
    pub server: ServerConfig,

    /// The server this device replicates with.
    #[serde(default)]
    pub remote: RemoteConfig,

    /// What this device replicates.
    #[serde(default)]
    pub sync: SyncConfig,

    /// `engramdb dashboard`.
    #[serde(default)]
    pub dashboard: DashboardConfig,

    /// Where each explicitly set key came from (file, environment, flag),
    /// by dotted key. Filled by the loader and the layers; never in a file.
    #[serde(skip)]
    pub sources: SettingSources,
}

/// The global-only sections, as `(name, keys)`.
const GLOBAL_SECTIONS: [(&str, &[SettingSpec]); 6] = [
    ("daemon", DaemonConfig::SETTINGS),
    ("security", SecurityConfig::SETTINGS),
    ("server", ServerConfig::SETTINGS),
    ("remote", RemoteConfig::SETTINGS),
    ("sync", SyncConfig::SETTINGS),
    ("dashboard", DashboardConfig::SETTINGS),
];

impl GlobalConfig {
    /// Validate every section.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        self.daemon.validate()?;
        self.security.validate()?;
        self.server.validate()?;
        self.remote.validate()?;
        self.sync.validate()
    }

    /// Top-level keys of a global config file that this version does not
    /// read. A user who puts `[embeddings]` here expects it to apply, so the
    /// loader names these instead of ignoring them silently.
    pub fn unknown_top_level_keys(table: &toml::Table) -> Vec<String> {
        table
            .keys()
            .filter(|k| !Self::SECTIONS.contains(&k.as_str()))
            .cloned()
            .collect()
    }

    /// The top-level sections the global config file may hold.
    pub const SECTIONS: [&'static str; 6] = [
        "daemon",
        "security",
        "server",
        "remote",
        "sync",
        "dashboard",
    ];

    /// Every setting of the global config, with its environment variable
    /// and flag, section by section.
    pub fn settings() -> impl Iterator<Item = &'static SettingSpec> {
        GLOBAL_SECTIONS.iter().flat_map(|(_, specs)| specs.iter())
    }

    /// Build a config from a parsed file, one section at a time: a section
    /// that does not deserialize keeps its defaults, and the others still
    /// apply. Returns the config (with its file sources recorded) and one
    /// message per section that failed. The fallback of the loaders that
    /// must never fail on config: before the server sections existed an
    /// unknown table could not break the file, and one bad
    /// `[dashboard] bind` must not reset `[security]` and `[daemon]`.
    pub fn from_table_lenient(table: &toml::Table) -> (Self, Vec<String>) {
        fn section<T: serde::de::DeserializeOwned + Default>(
            table: &toml::Table,
            name: &str,
            errors: &mut Vec<String>,
        ) -> T {
            match table.get(name) {
                None => T::default(),
                Some(value) => value.clone().try_into().unwrap_or_else(|e| {
                    errors.push(format!("[{name}]: {e}"));
                    T::default()
                }),
            }
        }
        let mut errors = Vec::new();
        let mut config = Self {
            daemon: section(table, "daemon", &mut errors),
            security: section(table, "security", &mut errors),
            server: section(table, "server", &mut errors),
            remote: section(table, "remote", &mut errors),
            sync: section(table, "sync", &mut errors),
            dashboard: section(table, "dashboard", &mut errors),
            sources: SettingSources::new(),
        };
        let mut good = table.clone();
        for e in &errors {
            if let Some(name) = e.strip_prefix('[').and_then(|r| r.split(']').next()) {
                good.remove(name);
            }
        }
        config.record_file_sources(&good);
        (config, errors)
    }

    /// Record in [`Self::sources`] every key the parsed file `table` sets.
    pub fn record_file_sources(&mut self, table: &toml::Table) {
        for (section, specs) in GLOBAL_SECTIONS {
            let Some(toml::Value::Table(t)) = table.get(section) else {
                continue;
            };
            for spec in specs {
                let field = &spec.key[section.len() + 1..];
                if t.contains_key(field) {
                    self.sources
                        .insert(spec.key.to_string(), SettingSource::File);
                }
            }
        }
    }

    /// Apply the environment layer: every `ENGRAMDB_*` variable of
    /// `[daemon]`, `[server]`, `[remote]`, `[sync]` and `[dashboard]`, and
    /// of `[security]` only when `profile` is [`SecurityProfile::Server`].
    /// `lookup` returns a variable's value. Valid variables are applied and
    /// recorded in [`Self::sources`]; the invalid ones are returned and
    /// change nothing.
    pub fn apply_env(
        &mut self,
        profile: SecurityProfile,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Vec<SettingError> {
        let sources = &mut self.sources;
        let mut errors = self.daemon.apply_env(lookup, sources);
        errors.extend(self.server.apply_env(lookup, sources));
        errors.extend(self.remote.apply_env(lookup, sources));
        errors.extend(self.sync.apply_env(lookup, sources));
        errors.extend(self.dashboard.apply_env(lookup, sources));
        if profile == SecurityProfile::Server {
            errors.extend(self.security.apply_env(lookup, sources));
        }
        errors
    }

    /// The `[security]` switches in force in a process of `profile`.
    pub fn effective_security(&self, profile: SecurityProfile) -> EffectiveSecurity {
        self.security.effective(profile, &self.sources)
    }

    /// Where `key` (dotted) got its value.
    pub fn source_of(&self, key: &str) -> SettingSource {
        self.sources
            .get(key)
            .copied()
            .unwrap_or(SettingSource::Default)
    }
}

impl EngramConfig {
    /// The keys of `[server]`, `[remote]`, `[sync]` and `[dashboard]` a
    /// project config sets, as dotted names (`server.listen`, or the bare
    /// section name for an empty table). They are ignored: these sections
    /// come only from the global config file, the environment and flags.
    pub fn legacy_global_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        for (section, table) in [
            ("server", &self.legacy_server),
            ("remote", &self.legacy_remote),
            ("sync", &self.legacy_sync),
            ("dashboard", &self.legacy_dashboard),
        ] {
            match table {
                Some(t) if t.is_empty() => keys.push(section.to_string()),
                Some(t) => keys.extend(t.keys().map(|k| format!("{section}.{k}"))),
                None => {}
            }
        }
        keys
    }
}

impl EngramConfig {
    /// The `[daemon]` keys a project config still sets. They are ignored:
    /// daemon settings come only from the global config file. Empty when the
    /// project config has no `[daemon]` table (or an empty one).
    pub fn legacy_daemon_keys(&self) -> Vec<String> {
        self.legacy_daemon
            .as_ref()
            .map(|t| t.keys().cloned().collect())
            .unwrap_or_default()
    }
}

impl EngramConfig {
    /// Retired keys this config still sets, as dotted names
    /// (`scope_proximity.exact_file`, `thresholds.needs_review`, …). They
    /// parse and have no effect; the loader warns once per file and `doctor`
    /// reports them. Empty for a config that sets none.
    pub fn retired_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        for (section, table) in [
            ("scope_proximity", &self.legacy_scope_proximity),
            ("logical_bonus", &self.legacy_logical_bonus),
        ] {
            match table {
                Some(t) if t.is_empty() => keys.push(section.to_string()),
                Some(t) => keys.extend(t.keys().map(|k| format!("{section}.{k}"))),
                None => {}
            }
        }
        if self.thresholds.needs_review.is_some() {
            keys.push("thresholds.needs_review".to_string());
        }
        if self.search.semantic_weight.is_some() {
            keys.push("search.semantic_weight".to_string());
        }
        keys
    }
}

impl EngramConfig {
    /// The `[security]` keys a project config still sets. They are ignored:
    /// security settings come only from the global config file. Empty when
    /// the project config has no `[security]` table (or an empty one).
    pub fn legacy_security_keys(&self) -> Vec<String> {
        self.legacy_security
            .as_ref()
            .map(|t| t.keys().cloned().collect())
            .unwrap_or_default()
    }
}

/// Automatic main-worktree maintenance settings.
///
/// When a memory operation is invoked directly on a project's *main* worktree
/// (not a linked git worktree), both front-ends run a throttled, best-effort
/// housekeeping pass: orphan/stale-project cleanup plus a quick store health
/// check. A timestamp marker under the global data dir enforces the throttle
/// across processes and sessions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenanceConfig {
    /// Master switch. When `true` (default) the housekeeping pass runs
    /// (throttled) on main-worktree invocations. When `false` it never runs.
    /// Override ladder: `--no-maintenance` CLI flag >
    /// `ENGRAMDB_DISABLE_AUTO_MAINTENANCE` env > this config value.
    #[serde(default = "default_maintenance_enabled")]
    pub enabled: bool,

    /// Minimum seconds between automatic maintenance passes. Override:
    /// `ENGRAMDB_AUTO_MAINTENANCE_INTERVAL_SECS` env > this config value.
    #[serde(default = "default_maintenance_interval_secs")]
    pub interval_secs: u64,

    /// Uncompacted fragments (summed over the memories and chunks tables) that
    /// make compaction due *before* `interval_secs` elapses. `0` disables the
    /// pressure trigger, leaving compaction purely time-based.
    ///
    /// No effect since 0.11: the trigger it configured counted LanceDB
    /// fragments and was removed in 0.12; the key still parses so older
    /// config files load. What it was for, on LanceDB:
    ///
    /// Query latency tracks fragment count, not row count: every mutating
    /// commit appends a fragment and every scan pays per fragment. At a fixed
    /// 400 rows, 100 uncompacted writes take the index projection from 5.9 ms
    /// to 42.0 ms. Waiting out a 6-hour window after a write-heavy session
    /// therefore means serving several-fold slower queries the whole time,
    /// which is what this trigger exists to prevent.
    /// See `docs/contributors/query-latency-profile.md`.
    #[serde(default = "default_compaction_fragment_threshold")]
    pub compaction_fragment_threshold: usize,

    /// No effect since 0.11 (see `compaction_fragment_threshold`). It was
    /// the floor on how often the pressure trigger could fire.
    #[serde(default = "default_compaction_min_interval_secs")]
    pub compaction_min_interval_secs: u64,
}

fn default_maintenance_enabled() -> bool {
    true
}

fn default_maintenance_interval_secs() -> u64 {
    6 * 60 * 60
}

fn default_compaction_fragment_threshold() -> usize {
    32
}

fn default_compaction_min_interval_secs() -> u64 {
    120
}

impl Default for MaintenanceConfig {
    fn default() -> Self {
        Self {
            enabled: default_maintenance_enabled(),
            interval_secs: default_maintenance_interval_secs(),
            compaction_fragment_threshold: default_compaction_fragment_threshold(),
            compaction_min_interval_secs: default_compaction_min_interval_secs(),
        }
    }
}

/// Runtime telemetry / statistics collection settings.
///
/// Controls the in-memory `StatsCollector` that tracks tool usage, query
/// outcomes, and stage timings. Counters are project-scoped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatsConfig {
    /// Master switch. When false, the collector is a no-op and the
    /// `stats` tool/command falls back to static store counts only.
    #[serde(default = "default_stats_enabled")]
    pub enabled: bool,

    /// Per-stage / per-tool histogram capacity. Percentiles are computed
    /// over the most recent N samples (recency-weighted, not lifetime).
    #[serde(default = "default_histogram_capacity")]
    pub histogram_capacity: usize,

    /// Retention window for the on-disk event log, in days.
    /// Defaults to 90 so the per-project `stats_events` table cannot grow
    /// without bound; the persistence flush task (and `gc`) prune events
    /// older than this. `None` (only reachable programmatically — TOML has
    /// no null) means unlimited retention; to effectively retain forever
    /// from config, set the maximum of 3650 (10 years). A value of 0 is
    /// rejected by validation: it is ambiguous between "prune everything"
    /// and the legacy "retain forever" meaning.
    /// Note: lifetime counters become "since the oldest non-pruned event".
    #[serde(default = "default_retention_days")]
    pub retention_days: Option<u64>,

    /// Flush task interval in seconds. The persistence task drains
    /// buffered events and appends them to the per-project `stats_events`
    /// index table this often, plus on shutdown.
    #[serde(default = "default_flush_interval_secs")]
    pub flush_interval_secs: u64,

    /// A query is counted as a "followup" if it arrives within this many
    /// seconds of a previous query in the same session. Default 60.
    #[serde(default = "default_followup_window_secs")]
    pub followup_window_secs: u64,

    /// Soft cap on the number of distinct sessions tracked per project.
    /// When exceeded, the oldest sessions (by `last_query_at`) are
    /// evicted. Bounds memory growth on long-running daemons that see
    /// many sessions. Default 10_000.
    #[serde(default = "default_max_sessions_per_project")]
    pub max_sessions_per_project: usize,
}

fn default_stats_enabled() -> bool {
    true
}
fn default_histogram_capacity() -> usize {
    256
}
fn default_flush_interval_secs() -> u64 {
    60
}
/// 90 days of telemetry by default — finite so the event log cannot grow
/// monotonically on long-lived projects whose users never touch `[stats]`.
fn default_retention_days() -> Option<u64> {
    Some(90)
}
fn default_followup_window_secs() -> u64 {
    60
}
fn default_max_sessions_per_project() -> usize {
    10_000
}

impl Default for StatsConfig {
    fn default() -> Self {
        Self {
            enabled: default_stats_enabled(),
            histogram_capacity: default_histogram_capacity(),
            retention_days: default_retention_days(),
            flush_interval_secs: default_flush_interval_secs(),
            followup_window_secs: default_followup_window_secs(),
            max_sessions_per_project: default_max_sessions_per_project(),
        }
    }
}

impl StatsConfig {
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.histogram_capacity == 0 {
            anyhow::bail!("stats.histogram_capacity must be > 0");
        }
        if self.flush_interval_secs == 0 {
            anyhow::bail!("stats.flush_interval_secs must be >= 1");
        }
        if self.followup_window_secs == 0 {
            anyhow::bail!("stats.followup_window_secs must be >= 1");
        }
        if self.max_sessions_per_project == 0 {
            anyhow::bail!("stats.max_sessions_per_project must be >= 1");
        }
        if let Some(days) = self.retention_days {
            if days == 0 {
                anyhow::bail!(
                    "stats.retention_days must be >= 1 (0 is ambiguous). \
                     Set a positive number of days to prune older events, \
                     or 3650 (the maximum, 10 years) to effectively retain forever."
                );
            }
            if days > 3650 {
                anyhow::bail!("stats.retention_days ({}) must be <= 3650", days);
            }
        }
        Ok(())
    }
}

impl EngramConfig {
    /// Validate all configuration subsections.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        self.retrieval.scoring.with_query.validate("with_query")?;
        self.retrieval
            .scoring
            .with_keyword
            .validate("with_keyword")?;
        self.retrieval.scoring.scope_only.validate("scope_only")?;
        self.retrieval.scoring.degraded.validate("degraded")?;
        self.trust_weights.validate()?;
        self.nli.validate()?;
        self.rerank.validate()?;
        self.stats.validate()?;
        self.review.validate()?;
        self.harvest.validate()?;
        self.index.validate()?;
        self.links.validate()?;
        self.handoff.validate()?;

        if !(0.0..=1.0).contains(&self.retrieval.scoring.scope_multiplier_floor) {
            anyhow::bail!("scoring.scope_multiplier_floor must be in [0.0, 1.0]");
        }
        if !(0.0..=1.0).contains(&self.retrieval.scoring.trust_multiplier_floor) {
            anyhow::bail!("scoring.trust_multiplier_floor must be in [0.0, 1.0]");
        }
        self.retrieval.scoring.challenge_penalty.validate()?;
        self.retrieval.scoring.situation.validate()?;
        if !(0.0..=1.0).contains(&self.retrieval.scoring.depth_decay_base) {
            anyhow::bail!("scoring.depth_decay_base must be in [0.0, 1.0]");
        }
        if !(0.0..=1.0).contains(&self.retrieval.scoring.depth_decay_floor) {
            anyhow::bail!("scoring.depth_decay_floor must be in [0.0, 1.0]");
        }
        let scoring = &self.retrieval.scoring;
        if !(0.0..=1.0).contains(&scoring.contradicts_penalty) {
            anyhow::bail!("scoring.contradicts_penalty must be in [0.0, 1.0]");
        }
        if !(0.0..=MAX_SUPPORTS_BOOST).contains(&scoring.supports_boost) {
            anyhow::bail!("scoring.supports_boost must be in [0.0, {MAX_SUPPORTS_BOOST}]");
        }
        if !(0.0..=MAX_USAGE_WEIGHT).contains(&scoring.usage_weight) {
            anyhow::bail!("scoring.usage_weight must be in [0.0, {MAX_USAGE_WEIGHT}]");
        }
        if self.retrieval.expand_links > MAX_EXPAND_LINKS {
            anyhow::bail!(
                "retrieval.expand_links ({}) must be at most {MAX_EXPAND_LINKS}",
                self.retrieval.expand_links
            );
        }
        let decay = self.retrieval.expand_links_decay;
        if !(decay > 0.0 && decay <= 1.0) {
            anyhow::bail!("retrieval.expand_links_decay ({decay}) must be in (0.0, 1.0]");
        }

        if self.embeddings.dimensions == 0 || self.embeddings.dimensions > 4096 {
            anyhow::bail!(
                "embeddings.dimensions ({}) must be in (0, 4096]",
                self.embeddings.dimensions
            );
        }

        if self.retrieval.max_results == 0 {
            anyhow::bail!("retrieval.max_results must be > 0");
        }

        if !(0.0..=1.0).contains(&self.thresholds.gc) {
            anyhow::bail!(
                "thresholds.gc ({}) must be in [0.0, 1.0]",
                self.thresholds.gc
            );
        }
        if !(0.0..=1.0).contains(&self.thresholds.compress) {
            anyhow::bail!(
                "thresholds.compress ({}) must be in [0.0, 1.0]",
                self.thresholds.compress
            );
        }

        // A negative `search.threshold` is always a configuration error: scores
        // are normalized to [0, 1], so a negative gate is meaningless and — worse
        // — the consumer's old `min(1.0)` left it negative, which silently
        // *disabled* the relevance filter (the gate is `if threshold > 0.0`).
        // Reject it here, and the consumer (`RetrievalEngine`) additionally
        // clamps defensively for configs built programmatically without
        // `validate()`. NaN is likewise rejected (it fails every comparison).
        if self.search.threshold.is_nan() || self.search.threshold < 0.0 {
            anyhow::bail!(
                "search.threshold ({}) must be >= 0.0",
                self.search.threshold
            );
        }

        // Same contract for the Rank-mode gate: the engine applies
        // `retrieval.relevance_threshold` unclamped, so a NaN would silently
        // empty every Rank query (every `score >= NaN` is false) and a
        // negative value would silently disable the gate.
        if self.retrieval.relevance_threshold.is_nan() || self.retrieval.relevance_threshold < 0.0 {
            anyhow::bail!(
                "retrieval.relevance_threshold ({}) must be >= 0.0",
                self.retrieval.relevance_threshold
            );
        }

        // Config migration: if search threshold is > 1.0, it was set for the
        // old unbounded scoring scale. Warn and treat as if it were 1.0. This is
        // tolerated (not an error) for backward-compatibility with old configs;
        // the consumer clamps with `min(1.0)`, so it behaves exactly as 1.0.
        if self.search.threshold > 1.0 {
            tracing::warn!(
                "search.threshold ({}) exceeds 1.0 — scores are now normalized to [0, 1]. \
                 Clamping to 1.0. Please update your config.",
                self.search.threshold
            );
        }

        Ok(())
    }

    /// Load configuration from a TOML file
    pub fn from_toml_file(
        path: impl AsRef<std::path::Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let contents = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&contents)?;
        config.validate()?;
        Ok(config)
    }

    /// Save configuration to a TOML file
    pub fn to_toml_file(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let toml_string = toml::to_string_pretty(self)?;
        std::fs::write(path, toml_string)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_challenge_penalty_defaults_and_accessor() {
        use crate::Epistemic;

        // Default is per-class: fact 0.15, observation 0.20, decision 0.05.
        let p = ChallengePenalty::default();
        assert_eq!(p.penalty_for(Epistemic::Fact), 0.15);
        assert_eq!(p.penalty_for(Epistemic::Observation), 0.20);
        assert_eq!(p.penalty_for(Epistemic::Decision), 0.05);
        assert_eq!(
            ScoringConfig::default().challenge_penalty,
            ChallengePenalty::default()
        );

        // Flat applies one value to every class.
        let flat = ChallengePenalty::Flat(0.10);
        for e in [Epistemic::Fact, Epistemic::Observation, Epistemic::Decision] {
            assert_eq!(flat.penalty_for(e), 0.10);
        }

        // penalty_for clamps out-of-range / non-finite on read (fuzz boundary).
        assert_eq!(
            ChallengePenalty::Flat(5.0).penalty_for(Epistemic::Fact),
            1.0
        );
        assert_eq!(
            ChallengePenalty::Flat(-1.0).penalty_for(Epistemic::Fact),
            0.0
        );
        assert_eq!(
            ChallengePenalty::Flat(f64::NAN).penalty_for(Epistemic::Fact),
            0.0
        );

        // validate rejects out-of-range values in either shape.
        assert!(ChallengePenalty::Flat(1.5).validate().is_err());
        let bad = ChallengePenalty::PerClass {
            fact: 0.1,
            observation: -0.2,
            decision: 0.0,
        };
        assert!(bad.validate().is_err());
        assert!(ChallengePenalty::default().validate().is_ok());
    }

    #[test]
    fn test_challenge_penalty_serde_shapes() {
        const REQUIRED: &str = r#"
            with_query = { semantic = 0.55, relevance = 0.45 }
            scope_only = { relevance = 1.0 }
            degraded = { relevance = 1.0 }
        "#;

        // Legacy flat TOML keeps parsing.
        let parsed: ScoringConfig =
            toml::from_str(&format!("{REQUIRED}challenge_penalty = 0.10")).unwrap();
        assert_eq!(parsed.challenge_penalty, ChallengePenalty::Flat(0.10));

        // Per-class table parses.
        let parsed: ScoringConfig = toml::from_str(&format!(
            "{REQUIRED}challenge_penalty = {{ fact = 0.3, observation = 0.4, decision = 0.1 }}"
        ))
        .unwrap();
        assert_eq!(
            parsed.challenge_penalty,
            ChallengePenalty::PerClass {
                fact: 0.3,
                observation: 0.4,
                decision: 0.1
            }
        );

        // Absent key ⇒ per-class defaults.
        let parsed: ScoringConfig = toml::from_str(REQUIRED).unwrap();
        assert_eq!(parsed.challenge_penalty, ChallengePenalty::default());
    }

    #[test]
    fn test_situation_config_defaults_and_validate() {
        let cfg = SituationConfig::default();
        assert_eq!(cfg.floor, 0.6);
        // Tuned default profiles (spec §7.1 table)
        assert_eq!(cfg.session_start.fact, 1.0);
        assert_eq!(cfg.session_start.observation, 0.5);
        assert_eq!(cfg.session_start.decision, 0.8);
        assert_eq!(cfg.file_edit.fact, 0.7);
        assert_eq!(cfg.file_edit.observation, 0.7);
        assert_eq!(cfg.file_edit.decision, 1.0);
        assert_eq!(cfg.debugging.fact, 0.6);
        assert_eq!(cfg.debugging.observation, 1.0);
        assert_eq!(cfg.debugging.decision, 0.7);
        assert_eq!(cfg.design_choice.fact, 0.8);
        assert_eq!(cfg.design_choice.observation, 0.7);
        assert_eq!(cfg.design_choice.decision, 1.0);
        cfg.validate().unwrap();

        // Out-of-range floor / profile values rejected by validate
        let bad_floor = SituationConfig {
            floor: 1.5,
            ..Default::default()
        };
        assert!(bad_floor.validate().is_err());
        let mut bad_profile = SituationConfig::default();
        bad_profile.debugging.observation = -0.1;
        assert!(bad_profile.validate().is_err());

        // Absent section ⇒ defaults (serde default path)
        let parsed: ScoringConfig = toml::from_str(
            r#"
            with_query = { semantic = 0.55, relevance = 0.45 }
            scope_only = { relevance = 1.0 }
            degraded = { relevance = 1.0 }
            "#,
        )
        .unwrap();
        assert_eq!(parsed.situation, SituationConfig::default());
    }

    #[test]
    fn test_situation_multiplier_floor_transform() {
        use crate::{Epistemic, Situation};
        let cfg = SituationConfig::default();
        // multiplier = 0.6 + 0.4 * value
        let m = cfg.multiplier(Situation::SessionStart, Epistemic::Observation);
        assert!((m - (0.6 + 0.4 * 0.5)).abs() < 1e-9);
        let m = cfg.multiplier(Situation::FileEdit, Epistemic::Decision);
        assert!((m - 1.0).abs() < 1e-9);
        // Non-finite floor ⇒ neutral
        let nan_floor = SituationConfig {
            floor: f64::NAN,
            ..Default::default()
        };
        assert_eq!(
            nan_floor.multiplier(Situation::Debugging, Epistemic::Fact),
            1.0
        );
        // Non-finite profile value ⇒ neutral value (multiplier = floor + (1-floor)*1.0 = 1.0)
        let mut nan_profile = SituationConfig::default();
        nan_profile.debugging.fact = f64::INFINITY;
        assert_eq!(
            nan_profile.multiplier(Situation::Debugging, Epistemic::Fact),
            1.0
        );
    }

    #[test]
    fn test_situation_profile_structure_no_age_terms() {
        // Structural half of the no-double-decay invariant: a profile is
        // exactly three per-class constants. If a field is ever added, this
        // deserialization of a three-key table must keep round-tripping to
        // an identical struct (deny-unknown is deliberately NOT set — but a
        // new field would change this serialized shape and trip the
        // assertion below).
        let p: SituationProfile =
            toml::from_str("fact = 0.1\nobservation = 0.2\ndecision = 0.3").unwrap();
        let back = toml::to_string(&p).unwrap();
        let keys: Vec<&str> = back
            .lines()
            .filter_map(|l| l.split('=').next())
            .map(|k| k.trim())
            .collect();
        assert_eq!(keys, vec!["fact", "observation", "decision"]);
    }

    #[test]
    fn test_epistemic_config_defaults() {
        let cfg = EpistemicConfig::default();
        assert_eq!(cfg.observation_review_days, 90);
        assert_eq!(cfg.observation_half_life_days, 90);
        assert_eq!(cfg.observation_decay_floor, 0.2);
        assert!(!cfg.demote_on_session_end);
        assert_eq!(cfg.promotion_min_sessions, 3);
        assert!(!cfg.auto_promote);
        assert_eq!(cfg.consolidation_min_sources, 3);
        assert_eq!(cfg.consolidation_similarity, 0.85);
        assert!(!cfg.auto_consolidate);
        assert_eq!(cfg.invalidated_retention_days, 180);

        // Absent sections ⇒ defaults through EngramConfig
        let parsed: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(parsed.epistemic, EpistemicConfig::default());
        assert_eq!(parsed.hooks, HooksConfig::default());
        assert_eq!(parsed.hooks.prompt_context_budget, 3000);
        assert!(parsed.hooks.class_order.is_none());
        assert_eq!(parsed.content, ContentConfig::default());
    }

    #[test]
    fn test_content_config_defaults_and_override() {
        // Default (no section present) ⇒ 200 chars.
        let cfg = ContentConfig::default();
        assert_eq!(cfg.summary_max_chars, DEFAULT_SUMMARY_MAX_CHARS);
        assert_eq!(cfg.summary_max_chars, 200);

        let parsed: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(parsed.content.summary_max_chars, 200);

        // Explicit override is honored.
        let parsed: EngramConfig = toml::from_str("[content]\nsummary_max_chars = 320\n").unwrap();
        assert_eq!(parsed.content.summary_max_chars, 320);
    }

    #[test]
    fn test_cli_config_defaults_and_override() {
        // Absent section ⇒ Auto grouping.
        let parsed: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(parsed.cli, CliConfig::default());
        assert_eq!(parsed.cli.project_list_grouping, ProjectListGrouping::Auto);

        // Explicit override is honored (on-disk lowercase spelling).
        let parsed: EngramConfig =
            toml::from_str("[cli]\nproject_list_grouping = \"none\"\n").unwrap();
        assert_eq!(parsed.cli.project_list_grouping, ProjectListGrouping::None);
    }

    /// Every `EmbeddingBackend` variant round-trips through `Display`/`FromStr`
    /// (case-insensitively), and an unknown string errors. Also pins the
    /// back-compat alias: a config left over from the removed pure-Rust `tract`
    /// backend must keep loading rather than failing to parse.
    #[test]
    fn embedding_backend_roundtrips() {
        use std::str::FromStr;
        for (variant, name) in [
            (EmbeddingBackend::Auto, "auto"),
            (EmbeddingBackend::Ollama, "ollama"),
            (EmbeddingBackend::Burn, "burn"),
        ] {
            assert_eq!(variant.to_string(), name);
            assert_eq!(EmbeddingBackend::from_str(name).unwrap(), variant);
            assert_eq!(
                EmbeddingBackend::from_str(&name.to_uppercase()).unwrap(),
                variant
            );
        }
        assert!(EmbeddingBackend::from_str("nonsense").is_err());

        // Removed backend: still parses and resolves to Auto, both via
        // `FromStr` and via serde — an on-disk `backend = "tract"` must not
        // break config loading for anyone who had set it.
        assert_eq!(
            EmbeddingBackend::from_str("tract").unwrap(),
            EmbeddingBackend::Auto
        );
        #[derive(Deserialize)]
        struct BackendOnly {
            backend: EmbeddingBackend,
        }
        let parsed: BackendOnly = toml::from_str("backend = \"tract\"\n").unwrap();
        assert_eq!(parsed.backend, EmbeddingBackend::Auto);
    }

    /// Guards the single-source-of-truth: `NliConfig::default().model` is
    /// derived from [`DEFAULT_NLI_MODEL_REPO`], never a hand-copied literal.
    /// The complementary half — that `nli::DEFAULT_NLI_MODEL.repo` equals
    /// `DEFAULT_NLI_MODEL_REPO` — is asserted by a test in the `nli` module,
    /// so neither the config default nor the loader spec can silently drift.
    #[test]
    fn nli_default_model_tracks_default_nli_model_repo() {
        assert_eq!(NliConfig::default().model.as_str(), DEFAULT_NLI_MODEL_REPO);
    }

    #[test]
    fn reindex_on_model_change_serde_and_backward_compat() {
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct W {
            v: ReindexOnModelChange,
        }
        // Every variant round-trips by its lowercase name.
        for (variant, name) in [
            (ReindexOnModelChange::Off, "off"),
            (ReindexOnModelChange::Warn, "warn"),
            (ReindexOnModelChange::Auto, "auto"),
            (ReindexOnModelChange::Error, "error"),
        ] {
            let toml_str = toml::to_string(&W { v: variant }).unwrap();
            assert!(
                toml_str.contains(&format!("v = \"{name}\"")),
                "{variant:?} must serialize as {name:?}; got {toml_str:?}"
            );
            let back: W = toml::from_str(&format!("v = \"{name}\"\n")).unwrap();
            assert_eq!(back.v, variant);
        }

        // Backward-compat: an `[embeddings]` table written before this field
        // existed must still parse, defaulting to `Warn` — otherwise every
        // pre-lifecycle deployment fails to start after upgrade.
        let legacy: EmbeddingsConfig =
            toml::from_str("provider = \"onnx\"\ndimensions = 384\nmax_tokens = 256\n").unwrap();
        assert_eq!(legacy.reindex_on_model_change, ReindexOnModelChange::Warn);
        // Same back-compat contract for `metadata_vector`: legacy tables
        // default it ON (the benchmarked composition), and the composition
        // id follows the flag.
        assert!(legacy.metadata_vector);
        assert_eq!(
            legacy.composition_id().as_deref(),
            Some(COMPOSITION_METADATA_V1)
        );
        let off: EmbeddingsConfig = toml::from_str(
            "provider = \"onnx\"\ndimensions = 384\nmax_tokens = 256\nmetadata_vector = false\n",
        )
        .unwrap();
        assert!(!off.metadata_vector);
        assert_eq!(off.composition_id(), None);

        // And the in-code defaults agree.
        assert_eq!(
            EmbeddingsConfig::default().reindex_on_model_change,
            ReindexOnModelChange::Warn
        );
        assert!(EmbeddingsConfig::default().metadata_vector);
        assert_eq!(
            EngramConfig::default().embeddings.reindex_on_model_change,
            ReindexOnModelChange::Warn
        );
    }

    #[test]
    fn test_config_defaults() {
        let config = EngramConfig::default();

        // Retrieval config
        assert_eq!(config.retrieval.max_results, 10);
        assert_eq!(config.retrieval.relevance_threshold, 0.45);
        assert!(!config.retrieval.include_expired);

        // Trust weights
        assert_eq!(config.trust_weights.human, 1.0);
        assert_eq!(config.trust_weights.agent, 0.85);
        assert_eq!(config.trust_weights.inferred, 0.6);
        assert_eq!(config.trust_weights.imported, 0.7);

        // Retired keys are absent by default
        assert!(config.retired_keys().is_empty());

        // Thresholds
        assert_eq!(config.thresholds.gc, 0.05);
        assert_eq!(config.thresholds.compress, 0.4);

        // Review recency trigger
        assert_eq!(config.review.recency_days, Some(90));

        // Scoring weights - with_query
        assert_eq!(config.retrieval.scoring.with_query.semantic, Some(0.55));
        assert_eq!(config.retrieval.scoring.with_query.relevance, 0.45);

        // Scoring weights - scope_only
        assert_eq!(config.retrieval.scoring.scope_only.semantic, None);
        assert_eq!(config.retrieval.scoring.scope_only.relevance, 1.0);

        // Scoring weights - degraded
        assert_eq!(config.retrieval.scoring.degraded.semantic, None);
        assert_eq!(config.retrieval.scoring.degraded.relevance, 1.0);

        // Scope multiplier floor
        assert_eq!(config.retrieval.scoring.scope_multiplier_floor, 0.5);

        // Trust multiplier floor
        assert_eq!(config.retrieval.scoring.trust_multiplier_floor, 0.5);

        // Challenge penalty (per-class defaults)
        assert_eq!(
            config.retrieval.scoring.challenge_penalty,
            ChallengePenalty::default()
        );

        // Depth decay
        assert_eq!(config.retrieval.scoring.depth_decay_base, 0.82);
        assert_eq!(config.retrieval.scoring.depth_decay_floor, 0.3);

        // Search config
        assert_eq!(config.search.threshold, 0.2);

        // Scoring weights - with_keyword
        assert_eq!(config.retrieval.scoring.with_keyword.keyword, Some(0.45));
        assert_eq!(config.retrieval.scoring.with_keyword.semantic, Some(0.30));
        assert_eq!(config.retrieval.scoring.with_keyword.relevance, 0.25);

        // Embeddings config
        assert_eq!(config.embeddings.provider, "onnx");
        assert_eq!(config.embeddings.dimensions, 384);
        assert_eq!(config.embeddings.max_tokens, 256);

        // NLI config
        assert!(!config.nli.enabled);
        assert_eq!(config.nli.model, "Xenova/nli-deberta-v3-xsmall");
        assert_eq!(config.nli.contradiction_threshold, 0.7);
        assert_eq!(config.nli.max_comparisons, 10);
        assert_eq!(config.nli.similarity_threshold, 0.3);
    }

    #[test]
    fn test_config_toml_roundtrip() {
        let original = EngramConfig::default();

        // Create a temporary file
        let temp_dir = std::env::temp_dir();
        let temp_path = temp_dir.join("test_config_roundtrip.toml");

        // Save to file
        original.to_toml_file(&temp_path).unwrap();

        // Load from file
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();

        // Clean up
        std::fs::remove_file(&temp_path).ok();

        // Verify all values match
        assert_eq!(loaded.retrieval.max_results, original.retrieval.max_results);
        assert_eq!(loaded.trust_weights.human, original.trust_weights.human);
        assert_eq!(loaded.thresholds.gc, original.thresholds.gc);
        assert_eq!(loaded.thresholds.compress, original.thresholds.compress);
        assert_eq!(
            loaded.retrieval.scoring.scope_multiplier_floor,
            original.retrieval.scoring.scope_multiplier_floor
        );
        assert_eq!(
            loaded.retrieval.scoring.trust_multiplier_floor,
            original.retrieval.scoring.trust_multiplier_floor
        );
        assert_eq!(
            loaded.retrieval.scoring.challenge_penalty,
            original.retrieval.scoring.challenge_penalty
        );
    }

    #[test]
    fn test_retrieval_section_with_one_field_keeps_other_defaults() {
        // Before #[serde(default)], this section failed to parse ("missing
        // field max_results"), and the whole config file fell back to defaults,
        // so the threshold could not be tuned at all.
        let config: EngramConfig =
            toml::from_str("[retrieval]\nrelevance_threshold = 0.3\n").unwrap();
        let defaults = RetrievalConfig::default();
        assert_eq!(config.retrieval.relevance_threshold, 0.3);
        assert_eq!(config.retrieval.max_results, defaults.max_results);
        assert_eq!(config.retrieval.rank_fallback, 3);
        assert_eq!(
            config.retrieval.scoring.with_query.semantic,
            defaults.scoring.with_query.semantic
        );

        let config: EngramConfig =
            toml::from_str("[retrieval.scoring]\nscope_multiplier_floor = 0.4\n").unwrap();
        assert_eq!(config.retrieval.scoring.scope_multiplier_floor, 0.4);
        assert_eq!(
            config.retrieval.scoring.with_keyword.keyword,
            defaults.scoring.with_keyword.keyword
        );

        let config: EngramConfig = toml::from_str("[retrieval]\nrank_fallback = 0\n").unwrap();
        assert_eq!(config.retrieval.rank_fallback, 0);
    }

    #[test]
    fn test_config_partial_toml() {
        // Create TOML with only [retrieval] section (minimal fields)
        // Note: scoring field has default in the struct, so it should use defaults if not provided
        let partial_toml = r#"
[retrieval]
max_results = 50
relevance_threshold = 0.7
include_expired = true

[retrieval.scoring.with_query]
semantic = 0.55
relevance = 0.45

[retrieval.scoring.with_keyword]
keyword = 0.45
semantic = 0.30
relevance = 0.25

[retrieval.scoring.scope_only]
relevance = 1.0

[retrieval.scoring.degraded]
relevance = 1.0
"#;

        let config: EngramConfig = toml::from_str(partial_toml).unwrap();

        // Verify retrieval section was parsed
        assert_eq!(config.retrieval.max_results, 50);
        assert_eq!(config.retrieval.relevance_threshold, 0.7);
        assert!(config.retrieval.include_expired);

        // Verify other sections use defaults (thanks to #[serde(default)])
        assert_eq!(config.trust_weights.human, 1.0);
        assert_eq!(config.thresholds.compress, 0.4);
        assert!(config.retired_keys().is_empty());
    }

    #[test]
    fn test_maintenance_config_defaults() {
        // Default: enabled with a 6-hour throttle window.
        let config = EngramConfig::default();
        assert!(config.maintenance.enabled);
        assert_eq!(config.maintenance.interval_secs, 6 * 60 * 60);

        // Empty TOML falls back to the same defaults via #[serde(default)].
        let from_empty: EngramConfig = toml::from_str("").unwrap();
        assert!(from_empty.maintenance.enabled);
        assert_eq!(from_empty.maintenance.interval_secs, 6 * 60 * 60);
    }

    #[test]
    fn test_maintenance_config_custom_toml() {
        let toml = r#"
[maintenance]
enabled = false
interval_secs = 60
"#;
        let config: EngramConfig = toml::from_str(toml).unwrap();
        assert!(!config.maintenance.enabled);
        assert_eq!(config.maintenance.interval_secs, 60);
    }

    #[test]
    fn test_harvest_config_defaults() {
        // Pins every value `docs/users/configuration.md` publishes. The whole
        // section had no tests, which is how the docs drifted from the code.
        let c = HarvestConfig::default();
        assert_eq!(c.digest_budget, 200_000);
        assert!(!c.include_thinking);
        assert!(!c.include_sidechains);
        assert!(c.archive, "archiving is on by default");
        assert_eq!(c.archive_retention_days, Some(365));
        assert_eq!(c.archive_max_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(c.archive_max_transcript_bytes, 16 * 1024 * 1024);
        assert!(c.index, "conversation indexing is on by default");
        assert_eq!(c.index_after_hours, 24);
        assert_eq!(c.index_batch, 25);
        assert_eq!(EngramConfig::default().harvest, c);
    }

    #[test]
    fn test_harvest_index_batch_must_be_positive_when_indexing() {
        // A zero batch reads as "index nothing", which `index = false`
        // already says. Silently correcting it would leave a store that
        // indexes nothing looking exactly like one where search found no
        // match.
        let mut c = EngramConfig::default();
        c.harvest.index_batch = 0;
        assert!(c.validate().is_err());
        c.harvest.index = false;
        assert!(
            c.validate().is_ok(),
            "with indexing off the batch size is irrelevant"
        );
    }

    #[test]
    fn test_harvest_index_after_is_the_hours_field() {
        let mut c = HarvestConfig::default();
        assert_eq!(c.index_after(), chrono::Duration::hours(24));
        c.index_after_hours = 0;
        assert_eq!(
            c.index_after(),
            chrono::Duration::zero(),
            "0 means index on the next pass"
        );
    }

    #[test]
    fn test_harvest_config_partial_toml() {
        // The trap: a section-level-only default would zero every field the
        // user did not name.
        let empty: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(empty.harvest, HarvestConfig::default());
        let bare: EngramConfig = toml::from_str("[harvest]\n").unwrap();
        assert_eq!(bare.harvest, HarvestConfig::default());

        let partial: EngramConfig = toml::from_str("[harvest]\ninclude_thinking = true\n").unwrap();
        assert!(partial.harvest.include_thinking);
        assert!(partial.harvest.archive, "unnamed fields kept their default");
        assert_eq!(partial.harvest.archive_max_bytes, 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn test_harvest_config_validate_rejects_zero_retention() {
        let mut c = EngramConfig::default();
        c.harvest.archive_retention_days = Some(0);
        assert!(c.validate().is_err(), "0 would evict every archive");
        c.harvest.archive_retention_days = Some(1);
        assert!(c.validate().is_ok());
        c.harvest.archive_retention_days = None;
        assert!(c.validate().is_ok(), "None is a legitimate disable");
    }

    // ===================================================================
    // [index] — index-currency checking
    // ===================================================================

    /// The default tier is `size`: it closes the practical blind spot for one
    /// `statx` per file, where `content` would read every memory on every
    /// query. Pinned because changing it silently changes read latency for
    /// every user.
    #[test]
    fn index_config_defaults_to_the_size_tier() {
        let c = EngramConfig::default();
        assert_eq!(c.index.staleness_check, StalenessCheck::Size);
        assert_eq!(c.index.staleness_max_bytes, 8 * 1024 * 1024);
    }

    /// A config with no `[index]` section parses to the same defaults — the
    /// section is additive, and an existing config.toml must not change
    /// behaviour by omitting it.
    #[test]
    fn index_config_absent_section_parses_to_defaults() {
        let parsed: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(parsed.index, IndexConfig::default());
        // And a partial section fills the rest in, so naming one knob does not
        // zero the other.
        let partial: EngramConfig =
            toml::from_str("[index]\nstaleness_check = \"content\"\n").unwrap();
        assert_eq!(partial.index.staleness_check, StalenessCheck::Content);
        assert_eq!(
            partial.index.staleness_max_bytes,
            IndexConfig::default().staleness_max_bytes
        );
    }

    #[test]
    fn index_config_tier_names_are_snake_case_in_toml() {
        for (text, expected) in [
            ("counts", StalenessCheck::Counts),
            ("size", StalenessCheck::Size),
            ("content", StalenessCheck::Content),
        ] {
            let parsed: EngramConfig =
                toml::from_str(&format!("[index]\nstaleness_check = \"{text}\"\n")).unwrap();
            assert_eq!(parsed.index.staleness_check, expected);
            assert_eq!(expected.as_str(), text, "as_str must round-trip the name");
        }
    }

    /// A zero budget would disable the exact tier the user explicitly asked
    /// for — silently, and forever.
    #[test]
    fn index_config_rejects_a_zero_budget_only_when_content_is_asked_for() {
        let mut c = EngramConfig::default();
        c.index.staleness_check = StalenessCheck::Content;
        c.index.staleness_max_bytes = 0;
        assert!(c.validate().is_err(), "0 disables the content tier");

        c.index.staleness_max_bytes = 1;
        assert!(c.validate().is_ok());

        // At a tier that never hashes, the budget is unused — rejecting it
        // there would fail a config over a field with no effect.
        c.index.staleness_check = StalenessCheck::Size;
        c.index.staleness_max_bytes = 0;
        assert!(c.validate().is_ok(), "the budget is inert below `content`");
    }

    #[test]
    fn test_effective_digest_budget() {
        let mut c = HarvestConfig::default();
        assert_eq!(c.effective_digest_budget(), 200_000);
        c.digest_budget = 0;
        assert_eq!(c.effective_digest_budget(), usize::MAX, "0 means unlimited");
    }

    /// Every security gate is closed by default in a local process, also
    /// when the section is present but silent about a key.
    #[test]
    fn cross_project_writes_default_to_refused() {
        let local = SecurityProfile::Local;
        let default = GlobalConfig::default().effective_security(local);
        assert!(!default.allow_cross_project_writes);
        assert!(!default.allow_all_projects_harvest);
        assert!(!default.allow_custom_model_repos);

        let partial: GlobalConfig =
            toml::from_str("[security]\nallow_all_projects_harvest = true\n").unwrap();
        let partial = partial.effective_security(local);
        assert!(partial.allow_all_projects_harvest);
        assert!(!partial.allow_cross_project_writes);
        assert!(!partial.allow_custom_model_repos);
    }

    /// Under `serve --listen` the access switches default to allow, but an
    /// explicit `false` still wins, and custom model repos stay off.
    #[test]
    fn the_server_profile_allows_access_by_default() {
        let server = SecurityProfile::Server;
        let open = GlobalConfig::default().effective_security(server);
        assert!(open.allow_cross_project_writes);
        assert!(open.allow_all_projects_harvest);
        assert!(!open.allow_custom_model_repos);
        assert!(open
            .switches()
            .iter()
            .all(|s| s.source == SettingSource::Default));

        let table: toml::Table =
            toml::from_str("[security]\nallow_cross_project_writes = false\n").unwrap();
        let mut cfg: GlobalConfig = table.clone().try_into().unwrap();
        cfg.record_file_sources(&table);
        let eff = cfg.effective_security(server);
        assert!(!eff.allow_cross_project_writes);
        assert_eq!(eff.switches()[0].source, SettingSource::File);
        assert!(eff.allow_all_projects_harvest);
    }

    /// `ENGRAMDB_SECURITY_*` is honoured only in a `serve --listen` process.
    #[test]
    fn security_env_applies_only_in_the_server_profile() {
        let env = |k: &str| {
            (k == "ENGRAMDB_SECURITY_ALLOW_CUSTOM_MODEL_REPOS").then(|| "true".to_string())
        };
        let mut local = GlobalConfig::default();
        assert!(local.apply_env(SecurityProfile::Local, &env).is_empty());
        assert!(
            !local
                .effective_security(SecurityProfile::Local)
                .allow_custom_model_repos
        );

        let mut server = GlobalConfig::default();
        assert!(server.apply_env(SecurityProfile::Server, &env).is_empty());
        let eff = server.effective_security(SecurityProfile::Server);
        assert!(eff.allow_custom_model_repos);
        assert_eq!(eff.switches()[2].source, SettingSource::Env);
    }

    #[test]
    fn global_config_reads_security() {
        let cfg: GlobalConfig = toml::from_str(
            "[security]\nallow_cross_project_writes = true\nallow_custom_model_repos = true\n",
        )
        .unwrap();
        let eff = cfg.effective_security(SecurityProfile::Local);
        assert!(eff.allow_cross_project_writes);
        assert!(eff.allow_custom_model_repos);
        assert!(!eff.allow_all_projects_harvest);
        assert!(cfg.validate().is_ok());

        let table: toml::Table =
            toml::from_str("[security]\n[daemon]\n[server]\n[remote]\n[sync]\n[dashboard]\n")
                .unwrap();
        assert!(GlobalConfig::unknown_top_level_keys(&table).is_empty());
    }

    /// One test per setting for each precedence step: default < file < env
    /// < flag. Driven by the `SETTINGS` tables, so a new key is covered as
    /// soon as it is declared.
    #[test]
    fn every_setting_follows_flag_env_file_default() {
        for spec in GlobalConfig::settings() {
            let (section, field) = spec.key.split_once('.').unwrap();
            let profile = SecurityProfile::Server;
            // Default: nothing set.
            let cfg = GlobalConfig::default();
            assert_eq!(
                cfg.source_of(spec.key),
                SettingSource::Default,
                "{}",
                spec.key
            );

            // File.
            let file_value = sample_toml(spec.key, 1);
            let text = format!("[{section}]\n{field} = {file_value}\n");
            let table: toml::Table = toml::from_str(&text).unwrap();
            let mut cfg: GlobalConfig = table.clone().try_into().unwrap();
            cfg.record_file_sources(&table);
            assert_eq!(cfg.source_of(spec.key), SettingSource::File, "{}", spec.key);
            let from_file = field_json(&cfg, spec.key);
            assert_ne!(
                from_file,
                field_json(&GlobalConfig::default(), spec.key),
                "{}: the file value must differ from the default",
                spec.key
            );

            // Env over file.
            let env_value = sample_env(spec.key);
            let env = |k: &str| (k == spec.env).then(|| env_value.clone());
            let errors = cfg.apply_env(profile, &env);
            assert!(errors.is_empty(), "{}: {errors:?}", spec.key);
            assert_eq!(cfg.source_of(spec.key), SettingSource::Env, "{}", spec.key);
            let from_env = field_json(&cfg, spec.key);
            assert_ne!(
                from_env, from_file,
                "{}: env must win over the file",
                spec.key
            );

            // Flag over env.
            let mut sources = std::mem::take(&mut cfg.sources);
            apply_sample_flag(&mut cfg, spec.key, &mut sources);
            cfg.sources = sources;
            assert_eq!(cfg.source_of(spec.key), SettingSource::Flag, "{}", spec.key);
            assert_ne!(
                field_json(&cfg, spec.key),
                from_env,
                "{}: the flag must win over env",
                spec.key
            );
        }
    }

    /// One bad section keeps its defaults; the others still apply.
    #[test]
    fn a_bad_section_does_not_reset_the_others() {
        let table: toml::Table = toml::from_str(
            "[dashboard]\nbind = \"localhost\"\n[security]\nallow_cross_project_writes = true\n[daemon]\nenabled = false\n",
        )
        .unwrap();
        let (cfg, errors) = GlobalConfig::from_table_lenient(&table);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].starts_with("[dashboard]"), "{errors:?}");
        assert!(!cfg.daemon.enabled);
        assert!(
            cfg.effective_security(SecurityProfile::Local)
                .allow_cross_project_writes
        );
        assert_eq!(cfg.dashboard, DashboardConfig::default());
        assert_eq!(cfg.source_of("dashboard.bind"), SettingSource::Default);
        assert_eq!(cfg.source_of("daemon.enabled"), SettingSource::File);
    }

    /// Every global setting has an environment variable and a row in the
    /// user docs' reference table naming it.
    #[test]
    fn every_setting_is_in_the_docs_table() {
        let docs = include_str!("../../../docs/users/configuration.md");
        let mut seen = std::collections::HashSet::new();
        for spec in GlobalConfig::settings() {
            assert!(spec.env.starts_with("ENGRAMDB_"), "{}", spec.key);
            assert!(seen.insert(spec.env), "{} is used twice", spec.env);
            let row = format!("| `{}` | `{}` |", spec.key, spec.env);
            assert!(
                docs.contains(&row),
                "docs/users/configuration.md lacks the row {row}"
            );
        }
        // And the docs list no key that does not exist.
        let keys: std::collections::HashSet<_> = GlobalConfig::settings().map(|s| s.key).collect();
        for line in docs
            .lines()
            .filter(|l| l.starts_with("| `") && l.contains("| `ENGRAMDB_"))
        {
            let key = line.split('`').nth(1).unwrap();
            if key.contains('.') {
                assert!(keys.contains(key), "docs name an unknown setting {key}");
            }
        }
    }

    /// A TOML value for `key` that differs from its default.
    fn sample_toml(key: &str, variant: u8) -> String {
        let n = 100_000 + u64::from(variant);
        match key {
            "server.listen" | "server.allowed_hosts" | "server.allowed_origins" => {
                format!("[\"file{variant}\"]")
            }
            "daemon.enabled"
            | "daemon.use_for_cli"
            | "server.keep_all_transcripts"
            | "server.index_row_cache"
            | "server.vector_cache"
            | "sync.shared"
            | "sync.personal"
            | "sync.global"
            | "sync.groups"
            | "sync.transcripts"
            | "sync.usage"
            | "sync.hook_stats"
            | "sync.ledger"
            | "sync.summaries" => "false".into(),
            "server.local_daemon"
            | "remote.keep_daemon_for_sync"
            | "dashboard.allow_writes"
            | "sync.enabled"
            | "security.allow_cross_project_writes"
            | "security.allow_all_projects_harvest"
            | "security.allow_custom_model_repos" => "true".into(),
            "server.default_port" | "dashboard.port" => "8001".into(),
            "sync.keep_ops_days" => "7".into(),
            "sync.transcripts_fetch" => "\"eager\"".into(),
            "dashboard.bind" => "\"0.0.0.0\"".into(),
            "daemon.socket_path"
            | "remote.url"
            | "remote.headers_file"
            | "sync.device_label"
            | "dashboard.public_origin" => format!("\"file{variant}\""),
            _ => n.to_string(),
        }
    }

    /// An environment value for `key` that differs from [`sample_toml`].
    fn sample_env(key: &str) -> String {
        match key {
            "server.listen" | "server.allowed_hosts" | "server.allowed_origins" => {
                "env1, env2".into()
            }
            "daemon.enabled"
            | "daemon.use_for_cli"
            | "server.keep_all_transcripts"
            | "server.index_row_cache"
            | "server.vector_cache"
            | "sync.shared"
            | "sync.personal"
            | "sync.global"
            | "sync.groups"
            | "sync.transcripts"
            | "sync.usage"
            | "sync.hook_stats"
            | "sync.ledger"
            | "sync.summaries" => "yes".into(),
            "server.local_daemon"
            | "remote.keep_daemon_for_sync"
            | "dashboard.allow_writes"
            | "sync.enabled"
            | "security.allow_cross_project_writes"
            | "security.allow_all_projects_harvest"
            | "security.allow_custom_model_repos" => "off".into(),
            "server.default_port" | "dashboard.port" => "8002".into(),
            "sync.keep_ops_days" => "8".into(),
            "sync.transcripts_fetch" => "lazy".into(),
            "dashboard.bind" => "::1".into(),
            "daemon.socket_path"
            | "remote.url"
            | "remote.headers_file"
            | "sync.device_label"
            | "dashboard.public_origin" => "env".into(),
            _ => "200002".into(),
        }
    }

    /// Apply a flag for `key` whose value differs from [`sample_env`].
    fn apply_sample_flag(cfg: &mut GlobalConfig, key: &str, sources: &mut SettingSources) {
        let (section, field) = key.split_once('.').unwrap();
        // The flag layer deserializes from a one-field JSON object: its
        // fields mirror the config struct's names.
        let flag_value = match field_json(&GlobalConfig::default(), key) {
            serde_json::Value::Bool(_) | serde_json::Value::Null
                if matches!(sample_env(key).as_str(), "yes") =>
            {
                serde_json::json!(false)
            }
            _ => serde_json::from_str::<serde_json::Value>(&match key {
                "server.listen" | "server.allowed_hosts" | "server.allowed_origins" => {
                    "[\"flag\"]".to_string()
                }
                "server.local_daemon"
                | "remote.keep_daemon_for_sync"
                | "dashboard.allow_writes"
                | "sync.enabled"
                | "security.allow_cross_project_writes"
                | "security.allow_all_projects_harvest"
                | "security.allow_custom_model_repos" => "true".to_string(),
                "server.default_port" | "dashboard.port" => "8003".to_string(),
                "sync.keep_ops_days" => "9".to_string(),
                "sync.transcripts_fetch" => "\"eager\"".to_string(),
                "dashboard.bind" => "\"10.0.0.1\"".to_string(),
                "daemon.socket_path"
                | "remote.url"
                | "remote.headers_file"
                | "sync.device_label"
                | "dashboard.public_origin" => "\"flag\"".to_string(),
                _ => "300003".to_string(),
            })
            .unwrap(),
        };
        macro_rules! flag {
            ($cfg:expr, $Over:ty) => {{
                let mut over = serde_json::Map::new();
                over.insert(field.to_string(), flag_value.clone());
                let over: $Over = overrides_from_json(&over);
                $cfg.apply_overrides(&over, sources);
            }};
        }
        match section {
            "daemon" => flag!(cfg.daemon, DaemonOverrides),
            "security" => flag!(cfg.security, SecurityOverrides),
            "server" => flag!(cfg.server, ServerOverrides),
            "remote" => flag!(cfg.remote, RemoteOverrides),
            "sync" => flag!(cfg.sync, SyncOverrides),
            "dashboard" => flag!(cfg.dashboard, DashboardOverrides),
            other => panic!("unknown section {other}"),
        }
    }

    fn overrides_from_json<T: serde::de::DeserializeOwned>(
        map: &serde_json::Map<String, serde_json::Value>,
    ) -> T {
        serde_json::from_value(serde_json::Value::Object(map.clone())).unwrap()
    }

    /// The value of `key` in `cfg`, as JSON.
    fn field_json(cfg: &GlobalConfig, key: &str) -> serde_json::Value {
        let (section, field) = key.split_once('.').unwrap();
        let all = serde_json::to_value(cfg).unwrap();
        all[section][field].clone()
    }
    /// A project config's `[security]` still parses (an old config keeps
    /// loading) but grants nothing: it is kept as a raw table, reported by
    /// key, and never written back out.
    #[test]
    fn a_project_security_table_is_kept_raw() {
        let cfg: EngramConfig = toml::from_str(
            "[security]\nallow_all_projects_harvest = true\nallow_cross_project_writes = true\n",
        )
        .unwrap();
        let mut keys = cfg.legacy_security_keys();
        keys.sort();
        assert_eq!(
            keys,
            ["allow_all_projects_harvest", "allow_cross_project_writes"]
        );
        assert!(cfg.validate().is_ok());
        // A value of the wrong type cannot make the project config unreadable.
        let odd: EngramConfig =
            toml::from_str("[security]\nallow_cross_project_writes = \"yes\"\n").unwrap();
        assert_eq!(odd.legacy_security_keys(), ["allow_cross_project_writes"]);

        let none: EngramConfig = toml::from_str("").unwrap();
        assert!(none.legacy_security_keys().is_empty());
        let out = toml::to_string_pretty(&EngramConfig::default()).unwrap();
        assert!(!out.contains("[security]"), "{out}");
    }

    #[test]
    fn test_config_scoring_weights_sum_to_one() {
        let config = EngramConfig::default();

        // with_query: semantic + relevance sum to 1.0
        // (trust and scope are multipliers, not weighted components)
        let wq = &config.retrieval.scoring.with_query;
        let wq_sum = wq.semantic.unwrap_or(0.0) + wq.relevance;
        assert!(
            (wq_sum - 1.0).abs() < f64::EPSILON,
            "with_query weights sum to {}, expected 1.0",
            wq_sum
        );

        // scope_only: relevance sums to 1.0
        let so = &config.retrieval.scoring.scope_only;
        let so_sum = so.semantic.unwrap_or(0.0) + so.relevance;
        assert!(
            (so_sum - 1.0).abs() < f64::EPSILON,
            "scope_only weights sum to {}, expected 1.0",
            so_sum
        );

        // degraded: relevance sums to 1.0
        let dg = &config.retrieval.scoring.degraded;
        let dg_sum = dg.semantic.unwrap_or(0.0) + dg.relevance;
        assert!(
            (dg_sum - 1.0).abs() < f64::EPSILON,
            "degraded weights sum to {}, expected 1.0",
            dg_sum
        );
    }

    #[test]
    fn test_search_config_custom_toml() {
        let toml = r#"
[search]
semantic_weight = 5.0
threshold = 0.25
"#;
        let config: EngramConfig = toml::from_str(toml).unwrap();
        assert_eq!(config.search.semantic_weight, Some(5.0));
        assert_eq!(config.search.threshold, 0.25);
        assert_eq!(config.retired_keys(), ["search.semantic_weight"]);
    }

    #[test]
    fn test_search_config_defaults_when_omitted() {
        // Empty TOML: all sections use #[serde(default)] on EngramConfig
        let config: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(config.search.semantic_weight, None);
        assert_eq!(config.search.threshold, 0.2);
    }

    #[test]
    fn test_search_config_roundtrip() {
        let mut config = EngramConfig::default();
        config.search.threshold = 0.1;

        let temp_path = std::env::temp_dir().join("test_search_config_roundtrip.toml");
        config.to_toml_file(&temp_path).unwrap();
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();
        std::fs::remove_file(&temp_path).ok();

        assert_eq!(loaded.search.threshold, 0.1);
    }

    #[test]
    fn retired_sections_parse_partially_and_are_reported() {
        // One key of a retired section: a parse error while the section was
        // a struct with required fields.
        let config: EngramConfig = toml::from_str(
            r#"
[scope_proximity]
exact_file = 0.9

[logical_bonus]
"#,
        )
        .unwrap();
        assert_eq!(
            config.retired_keys(),
            ["scope_proximity.exact_file", "logical_bonus"]
        );
    }

    #[test]
    fn retired_scalar_keys_are_optional() {
        // `[thresholds]` without `needs_review` and `[search]` without
        // `semantic_weight` used to be parse errors.
        let config: EngramConfig = toml::from_str(
            r#"
[thresholds]
gc = 0.1
compress = 0.5

[search]
threshold = 0.3
"#,
        )
        .unwrap();
        assert!(config.retired_keys().is_empty());
        assert_eq!(config.thresholds.compress, 0.5);

        let old: EngramConfig = toml::from_str(
            r#"
[thresholds]
needs_review = 0.3
gc = 0.05
compress = 0.4
"#,
        )
        .unwrap();
        assert_eq!(old.retired_keys(), ["thresholds.needs_review"]);
    }

    #[test]
    fn a_default_config_serializes_without_retired_keys() {
        let text = toml::to_string(&EngramConfig::default()).unwrap();
        for key in [
            "scope_proximity",
            "logical_bonus",
            "needs_review",
            "semantic_weight",
        ] {
            assert!(!text.contains(key), "{key} in:\n{text}");
        }
    }

    #[test]
    fn test_nli_config_defaults() {
        let config = NliConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.model, "Xenova/nli-deberta-v3-xsmall");
        assert_eq!(config.contradiction_threshold, 0.7);
        assert_eq!(config.max_comparisons, 10);
        assert_eq!(config.similarity_threshold, 0.3);
    }

    #[test]
    fn test_nli_config_toml_roundtrip() {
        let mut config = EngramConfig::default();
        config.nli.enabled = true;
        config.nli.contradiction_threshold = 0.85;
        config.nli.max_comparisons = 20;
        config.nli.similarity_threshold = 0.5;

        let temp_path = std::env::temp_dir().join("test_nli_config_roundtrip.toml");
        config.to_toml_file(&temp_path).unwrap();
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();
        std::fs::remove_file(&temp_path).ok();

        assert!(loaded.nli.enabled);
        assert_eq!(loaded.nli.contradiction_threshold, 0.85);
        assert_eq!(loaded.nli.max_comparisons, 20);
        assert_eq!(loaded.nli.similarity_threshold, 0.5);
        assert_eq!(loaded.nli.model, "Xenova/nli-deberta-v3-xsmall");
    }

    #[test]
    fn test_nli_config_omitted_uses_defaults() {
        let config: EngramConfig = toml::from_str("").unwrap();
        assert!(!config.nli.enabled);
        assert_eq!(config.nli.contradiction_threshold, 0.7);
        assert_eq!(config.nli.max_comparisons, 10);
    }

    /// `[nli].model` is joined into a path under the model cache, so it must
    /// have the shape of a repository id.
    #[test]
    fn nli_model_must_be_a_repo_id() {
        for ok in [
            DEFAULT_NLI_MODEL_REPO,
            "cross-encoder/nli-deberta-v3-xsmall",
            "a/b",
            "Org_1/model.v2-q",
        ] {
            assert!(is_valid_hf_repo_id(ok), "{ok}");
        }
        for bad in [
            "",
            "noslash",
            "a/b/c",
            "../x",
            "a/..",
            "a/b..c",
            "/abs/path",
            "a/",
            "/b",
            "a b/c",
            "a/b\\c",
            "a/b?x",
        ] {
            assert!(!is_valid_hf_repo_id(bad), "{bad:?}");
        }
        let mut nli = NliConfig::default();
        assert!(nli.validate().is_ok());
        nli.model = "../../somewhere".to_string();
        assert!(nli.validate().is_err());
    }

    #[test]
    fn test_nli_config_custom_toml() {
        let toml = r#"
[nli]
enabled = true
model = "custom-model/nli-v1"
contradiction_threshold = 0.9
max_comparisons = 5
similarity_threshold = 0.4
"#;
        let config: EngramConfig = toml::from_str(toml).unwrap();
        assert!(config.nli.enabled);
        assert_eq!(config.nli.model, "custom-model/nli-v1");
        assert_eq!(config.nli.contradiction_threshold, 0.9);
        assert_eq!(config.nli.max_comparisons, 5);
        assert_eq!(config.nli.similarity_threshold, 0.4);
    }

    /// Pins all three coupled defaults so a future edit that silently
    /// re-raises `top_n`, flips `enabled` back off, or swaps the model can't
    /// pass CI unnoticed. See `docs/contributors/embedding-model-alternatives.md`
    /// for the measured evidence behind each value.
    #[test]
    fn rerank_defaults_are_enabled_quantized_and_top10() {
        let config = RerankConfig::default();
        assert!(config.enabled);
        assert_eq!(config.model, "jina-turbo-q");
        assert_eq!(config.model, DEFAULT_RERANK_MODEL);
        assert_eq!(config.top_n, 10);
        assert_eq!(config.weight, 0.5);
    }

    #[test]
    fn test_rerank_config_enabled_by_default() {
        let config = EngramConfig::default();
        assert!(config.rerank.enabled);
        assert_eq!(config.rerank.model, DEFAULT_RERANK_MODEL);
        assert_eq!(config.rerank.top_n, 10);
        assert_eq!(config.rerank.weight, 0.5);
    }

    #[test]
    fn test_rerank_config_custom_toml() {
        let toml = r#"
[rerank]
enabled = true
model = "bge-reranker-v2-m3"
top_n = 20
weight = 0.7
"#;
        let config: EngramConfig = toml::from_str(toml).unwrap();
        assert!(config.rerank.enabled);
        assert_eq!(config.rerank.model, "bge-reranker-v2-m3");
        assert_eq!(config.rerank.top_n, 20);
        assert_eq!(config.rerank.weight, 0.7);
    }

    #[test]
    fn test_rerank_config_defaults_when_omitted() {
        let config: EngramConfig = toml::from_str("").unwrap();
        assert!(config.rerank.enabled);
        assert_eq!(config.rerank.model, DEFAULT_RERANK_MODEL);
        assert_eq!(config.rerank.top_n, 10);
        assert_eq!(config.rerank.weight, 0.5);
    }

    #[test]
    fn test_rerank_config_toml_roundtrip() {
        let mut config = EngramConfig::default();
        config.rerank.enabled = true;
        config.rerank.model = "jina-reranker-v1-turbo-en".to_string();
        config.rerank.top_n = 30;
        config.rerank.weight = 0.8;

        let temp_path = std::env::temp_dir().join("test_rerank_config_roundtrip.toml");
        config.to_toml_file(&temp_path).unwrap();
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();
        std::fs::remove_file(&temp_path).ok();

        assert!(loaded.rerank.enabled);
        assert_eq!(loaded.rerank.model, "jina-reranker-v1-turbo-en");
        assert_eq!(loaded.rerank.top_n, 30);
        assert_eq!(loaded.rerank.weight, 0.8);
    }

    #[test]
    fn test_nli_config_validate_rejects_invalid() {
        // contradiction_threshold out of range
        let nli = NliConfig {
            contradiction_threshold: 1.5,
            ..Default::default()
        };
        assert!(nli.validate().is_err());

        let nli = NliConfig {
            contradiction_threshold: -0.1,
            ..Default::default()
        };
        assert!(nli.validate().is_err());

        // similarity_threshold out of range
        let nli = NliConfig {
            similarity_threshold: 2.0,
            ..Default::default()
        };
        assert!(nli.validate().is_err());

        let nli = NliConfig {
            similarity_threshold: -1.0,
            ..Default::default()
        };
        assert!(nli.validate().is_err());

        // max_comparisons zero
        let nli = NliConfig {
            max_comparisons: 0,
            ..Default::default()
        };
        assert!(nli.validate().is_err());

        // valid config passes
        assert!(NliConfig::default().validate().is_ok());
    }

    #[test]
    fn test_trust_weights_validate() {
        // Valid
        assert!(TrustWeights::default().validate().is_ok());

        // Invalid: > 1.0
        let tw = TrustWeights {
            human: 1.5,
            ..Default::default()
        };
        assert!(tw.validate().is_err());

        // Invalid: < 0.0
        let tw = TrustWeights {
            inferred: -0.1,
            ..Default::default()
        };
        assert!(tw.validate().is_err());
    }

    #[test]
    fn test_scoring_weights_validate() {
        // Valid defaults
        assert!(ScoringWeights::default().validate("test").is_ok());

        // Invalid: doesn't sum to 1.0
        let sw = ScoringWeights {
            keyword: None,
            semantic: Some(0.5),
            relevance: 0.6,
        };
        assert!(sw.validate("test").is_err());

        // Valid with keyword
        let sw = ScoringWeights {
            keyword: Some(0.45),
            semantic: Some(0.30),
            relevance: 0.25,
        };
        assert!(sw.validate("test").is_ok());
    }

    #[test]
    fn graph_and_usage_knobs_default_off_and_validate() {
        let c = EngramConfig::default();
        assert_eq!(c.retrieval.scoring.contradicts_penalty, 0.0);
        assert_eq!(c.retrieval.scoring.supports_boost, 0.0);
        assert_eq!(c.retrieval.scoring.usage_weight, 0.0);
        assert_eq!(c.retrieval.expand_links, 0);
        assert!(!c.retrieval.scoring.edge_signals_enabled());
        assert!(!c.retrieval.scoring.usage_signal_enabled());
        assert!(c.validate().is_ok());

        // A partial section names only the knob it sets.
        let parsed: EngramConfig = toml::from_str(
            "[retrieval]\nexpand_links = 3\n[retrieval.scoring]\ncontradicts_penalty = 0.1\n",
        )
        .unwrap();
        assert_eq!(parsed.retrieval.expand_links, 3);
        assert_eq!(parsed.retrieval.scoring.contradicts_penalty, 0.1);
        assert!(parsed.retrieval.scoring.edge_signals_enabled());
        assert!(parsed.validate().is_ok());

        let bad = |f: fn(&mut EngramConfig)| {
            let mut c = EngramConfig::default();
            f(&mut c);
            c.validate().is_err()
        };
        assert!(bad(|c| c.retrieval.scoring.contradicts_penalty = 1.5));
        assert!(bad(|c| c.retrieval.scoring.contradicts_penalty = f64::NAN));
        assert!(bad(|c| c.retrieval.scoring.supports_boost = 0.2));
        assert!(bad(|c| c.retrieval.scoring.usage_weight = -0.1));
        assert!(bad(|c| c.retrieval.scoring.usage_weight = 0.5));
        assert!(bad(|c| c.retrieval.expand_links = MAX_EXPAND_LINKS + 1));
        assert!(bad(|c| c.retrieval.expand_links_decay = 0.0));
        assert!(bad(|c| c.retrieval.expand_links_decay = 1.5));
    }

    #[test]
    fn test_rerank_config_validate_rejects_invalid() {
        // weight out of range
        let rerank = RerankConfig {
            weight: 1.5,
            ..Default::default()
        };
        assert!(rerank.validate().is_err());

        let rerank = RerankConfig {
            weight: -0.1,
            ..Default::default()
        };
        assert!(rerank.validate().is_err());

        // top_n zero
        let rerank = RerankConfig {
            top_n: 0,
            ..Default::default()
        };
        assert!(rerank.validate().is_err());

        // valid config passes
        assert!(RerankConfig::default().validate().is_ok());
    }

    #[test]
    fn test_scoring_config_validate_rejects_invalid_floors() {
        // scope_multiplier_floor > 1.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.scope_multiplier_floor = 1.5;
        assert!(config.validate().is_err());

        // scope_multiplier_floor < 0.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.scope_multiplier_floor = -0.1;
        assert!(config.validate().is_err());

        // trust_multiplier_floor > 1.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.trust_multiplier_floor = 2.0;
        assert!(config.validate().is_err());

        // trust_multiplier_floor < 0.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.trust_multiplier_floor = -0.5;
        assert!(config.validate().is_err());

        // challenge_penalty > 1.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.challenge_penalty = ChallengePenalty::Flat(1.1);
        assert!(config.validate().is_err());

        // challenge_penalty < 0.0 (per-class shape)
        let mut config = EngramConfig::default();
        config.retrieval.scoring.challenge_penalty = ChallengePenalty::PerClass {
            fact: -0.01,
            observation: 0.2,
            decision: 0.05,
        };
        assert!(config.validate().is_err());

        // valid defaults pass
        assert!(EngramConfig::default().validate().is_ok());
    }

    /// §7.1: `SituationConfig::validate` must be wired into
    /// `EngramConfig::validate` — an out-of-range floor or profile value
    /// must fail config validation, not silently clamp at read time.
    #[test]
    fn test_top_level_validate_covers_situation_config() {
        let mut config = EngramConfig::default();
        config.retrieval.scoring.situation.floor = 1.5;
        assert!(config.validate().is_err(), "floor 1.5 must be rejected");

        let mut config = EngramConfig::default();
        config.retrieval.scoring.situation.debugging.observation = -3.0;
        assert!(
            config.validate().is_err(),
            "negative profile value must be rejected"
        );
    }

    #[test]
    fn test_depth_decay_config_validate_rejects_invalid() {
        // depth_decay_base > 1.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_base = 1.5;
        assert!(config.validate().is_err());

        // depth_decay_base < 0.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_base = -0.1;
        assert!(config.validate().is_err());

        // depth_decay_floor > 1.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_floor = 2.0;
        assert!(config.validate().is_err());

        // depth_decay_floor < 0.0
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_floor = -0.5;
        assert!(config.validate().is_err());

        // valid values pass
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_base = 0.9;
        config.retrieval.scoring.depth_decay_floor = 0.1;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_depth_decay_config_toml_roundtrip() {
        let mut config = EngramConfig::default();
        config.retrieval.scoring.depth_decay_base = 0.75;
        config.retrieval.scoring.depth_decay_floor = 0.2;

        let temp_path = std::env::temp_dir().join("test_depth_decay_roundtrip.toml");
        config.to_toml_file(&temp_path).unwrap();
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();
        std::fs::remove_file(&temp_path).ok();

        assert_eq!(loaded.retrieval.scoring.depth_decay_base, 0.75);
        assert_eq!(loaded.retrieval.scoring.depth_decay_floor, 0.2);
    }

    #[test]
    fn test_depth_decay_config_defaults_when_omitted() {
        let config: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(config.retrieval.scoring.depth_decay_base, 0.82);
        assert_eq!(config.retrieval.scoring.depth_decay_floor, 0.3);
    }

    #[test]
    fn test_daemon_config_defaults() {
        let d = DaemonConfig::default();
        assert!(d.enabled);
        assert_eq!(d.idle_timeout_secs, 900);
        assert_eq!(d.socket_path, None);
        // Absent `[daemon]` section in the global file ⇒ defaults.
        let cfg: GlobalConfig = toml::from_str("").unwrap();
        assert!(cfg.daemon.enabled);
        assert_eq!(cfg.daemon.idle_timeout_secs, 900);
        assert_eq!(cfg.daemon.socket_path, None);
    }

    #[test]
    fn test_daemon_config_validate() {
        let mut d = DaemonConfig::default();
        assert!(d.validate().is_ok());
        d.idle_timeout_secs = 0;
        assert!(d.validate().is_err());
        // The floor is 60s: the MCP heartbeat interval is clamped to a 30s
        // minimum, so any idle timeout below 60 guarantees the daemon reaps
        // and respawns between pings (respawn churn). 59 → Err, 60 → Ok.
        d.idle_timeout_secs = 59;
        assert!(d.validate().is_err());
        d.idle_timeout_secs = 60;
        assert!(d.validate().is_ok());
        // Surfaced through the global config validate too.
        let mut cfg = GlobalConfig::default();
        cfg.daemon.idle_timeout_secs = 0;
        assert!(cfg.validate().is_err());
    }

    /// An old project config with `[daemon]` still parses, the keys are
    /// reported, and they are not validated as daemon settings (a project
    /// value can no longer affect the daemon, so it cannot make the project
    /// config invalid either).
    #[test]
    fn legacy_project_daemon_section_still_parses() {
        let cfg: EngramConfig = toml::from_str(
            "[daemon]\nenabled = false\nidle_timeout_secs = 30\nsocket_path = \"/run/x.sock\"\n",
        )
        .unwrap();
        let mut keys = cfg.legacy_daemon_keys();
        keys.sort();
        assert_eq!(keys, ["enabled", "idle_timeout_secs", "socket_path"]);
        assert!(cfg.validate().is_ok());

        let cfg: EngramConfig = toml::from_str("").unwrap();
        assert!(cfg.legacy_daemon_keys().is_empty());
        // And the default config never writes the legacy table back out.
        let out = toml::to_string_pretty(&EngramConfig::default()).unwrap();
        assert!(!out.contains("[daemon]"), "{out}");
    }

    #[test]
    fn test_review_config_validate() {
        let mut r = ReviewConfig::default();
        assert_eq!(r.recency_days, Some(90));
        assert!(r.validate().is_ok());

        // Disabled trigger is valid.
        r.recency_days = None;
        assert!(r.validate().is_ok());

        // Zero is ambiguous → rejected.
        r.recency_days = Some(0);
        assert!(r.validate().is_err());

        // Upper bound mirrors stats.retention_days (10 years).
        r.recency_days = Some(3650);
        assert!(r.validate().is_ok());
        r.recency_days = Some(3651);
        assert!(r.validate().is_err());

        // Surfaced through the top-level config validate too.
        let mut cfg = EngramConfig::default();
        cfg.review.recency_days = Some(0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn test_review_config_serde_default() {
        // Absent `[review]` ⇒ default 90-day recency trigger.
        let cfg: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.review.recency_days, Some(90));
        // A `[review]` table present but without `recency_days` ⇒ default too.
        let cfg: EngramConfig = toml::from_str("[review]\n").unwrap();
        assert_eq!(cfg.review.recency_days, Some(90));
        // Explicit override parses.
        let cfg: EngramConfig = toml::from_str("[review]\nrecency_days = 30\n").unwrap();
        assert_eq!(cfg.review.recency_days, Some(30));
    }

    #[test]
    fn title_config_serde_default_and_roundtrip() {
        use super::TitleStrategy;

        // Absent `[title]` ⇒ t5: the daemon loads/pools it once, so it is
        // the deployment default. (The one-shot CLI is unaffected — it uses
        // `TitleStrategy::default()`, which is still `Keyword`.)
        let cfg: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.title.strategy, TitleStrategy::T5);
        assert_eq!(TitleConfig::default().strategy, TitleStrategy::T5);
        // A `[title]` table present but without `strategy` also ⇒ t5
        // (field serde-default matches the struct default — no drift).
        let cfg: EngramConfig = toml::from_str("[title]\n").unwrap();
        assert_eq!(cfg.title.strategy, TitleStrategy::T5);
        // The CLI literal default is deliberately still keyword.
        assert_eq!(TitleStrategy::default(), TitleStrategy::Keyword);

        // Each strategy parses by its lowercase name.
        for (name, want) in [
            ("keyword", TitleStrategy::Keyword),
            ("t5", TitleStrategy::T5),
            ("none", TitleStrategy::None),
        ] {
            let cfg: EngramConfig =
                toml::from_str(&format!("[title]\nstrategy = \"{name}\"\n")).unwrap();
            assert_eq!(cfg.title.strategy, want, "strategy = {name:?}");
        }

        // Round-trips through the file writer.
        let mut cfg = EngramConfig::default();
        cfg.title.strategy = TitleStrategy::T5;
        let temp_path = std::env::temp_dir().join("test_title_config_roundtrip.toml");
        cfg.to_toml_file(&temp_path).unwrap();
        let loaded = EngramConfig::from_toml_file(&temp_path).unwrap();
        std::fs::remove_file(&temp_path).ok();
        assert_eq!(loaded.title.strategy, TitleStrategy::T5);
    }

    #[test]
    fn title_pool_size_resolution() {
        // Unset ⇒ auto 2, but never more than the core count.
        let t = TitleConfig::default();
        assert_eq!(t.pool_size, None);
        assert_eq!(t.resolved_pool_size(8), 2);
        assert_eq!(t.resolved_pool_size(1), 1); // clamped to cores
        assert_eq!(t.resolved_pool_size(0), 1); // cores.max(1) guard

        // Explicit value parses and is clamped to [1, cores].
        let cfg: EngramConfig =
            toml::from_str("[title]\nstrategy = \"t5\"\npool_size = 3\n").unwrap();
        assert_eq!(cfg.title.pool_size, Some(3));
        assert_eq!(cfg.title.resolved_pool_size(8), 3);
        assert_eq!(cfg.title.resolved_pool_size(2), 2); // clamp down to cores
    }

    #[test]
    fn embeddings_session_intra_threads_partition_cores() {
        // A single member uses every core.
        assert_eq!(EmbeddingsConfig::session_intra_threads(1, 8), None);
        assert_eq!(EmbeddingsConfig::session_intra_threads(0, 8), None);
        // A pool splits the cores so sessions never compete for them.
        assert_eq!(EmbeddingsConfig::session_intra_threads(2, 4), Some(2));
        assert_eq!(EmbeddingsConfig::session_intra_threads(4, 8), Some(2));
        // Integer division floors.
        assert_eq!(EmbeddingsConfig::session_intra_threads(3, 8), Some(2));
        // Never zero, even for a pool larger than the core count.
        assert_eq!(EmbeddingsConfig::session_intra_threads(4, 2), Some(1));
        assert_eq!(EmbeddingsConfig::session_intra_threads(2, 0), Some(1));
        // The auto-sized pool (cores/2) never oversubscribes: a pool of one
        // (cores < 4) uses every core, anything larger gets 2 threads
        // per session.
        for cores in [1usize, 2, 3, 4, 8, 16, 32] {
            let pool = EmbeddingsConfig::default().resolved_pool_size(cores);
            match EmbeddingsConfig::session_intra_threads(pool, cores) {
                None => assert_eq!(pool, 1, "cores={cores}"),
                Some(intra) => {
                    assert_eq!(intra, 2, "cores={cores}");
                    assert!(pool * intra <= cores, "{pool} x {intra} > {cores}");
                }
            }
        }
    }

    #[test]
    fn embeddings_pool_size_serde_and_resolved() {
        // Unset ⇒ None; resolver auto-sizes to cores/2, floored at 1.
        // `cores` is passed explicitly so the assertion is identical on any
        // machine / CI runner (not derived from the host CPU count).
        let cfg: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.embeddings.pool_size, None);
        assert_eq!(cfg.embeddings.resolved_pool_size(8), 4);
        assert_eq!(cfg.embeddings.resolved_pool_size(1), 1); // cores/2 floored at 1
        assert_eq!(cfg.embeddings.resolved_pool_size(0), 1); // (cores/2).max(1) guard

        // Explicit value is clamped to [1, cores] (matching the title
        // pool): honored when it fits, capped at the core count so a typo
        // can't oversubscribe, floored at 1 so it can't disable embeddings.
        let cfg: EngramConfig =
            toml::from_str("[embeddings]\nprovider = \"onnx\"\ndimensions = 384\nmax_tokens = 256\npool_size = 3\n")
                .unwrap();
        assert_eq!(cfg.embeddings.pool_size, Some(3));
        assert_eq!(cfg.embeddings.resolved_pool_size(2), 2); // capped at cores
        assert_eq!(cfg.embeddings.resolved_pool_size(64), 3); // honored when it fits
        assert_eq!(cfg.embeddings.resolved_pool_size(0), 1); // degenerate cores guard

        // Legacy `[embeddings]` without the field still parses (back-compat).
        let legacy: EmbeddingsConfig =
            toml::from_str("provider = \"onnx\"\ndimensions = 384\nmax_tokens = 256\n").unwrap();
        assert_eq!(legacy.pool_size, None);
    }

    #[test]
    fn daemon_use_for_cli_defaults_true_and_is_overridable() {
        let cfg: GlobalConfig = toml::from_str("").unwrap();
        assert!(cfg.daemon.use_for_cli);
        let cfg: GlobalConfig = toml::from_str("[daemon]\nuse_for_cli = false\n").unwrap();
        assert!(!cfg.daemon.use_for_cli);
    }

    #[test]
    fn test_daemon_config_partial_toml() {
        // Only one field set; the rest fall back to defaults.
        let cfg: GlobalConfig = toml::from_str("[daemon]\nenabled = false\n").unwrap();
        assert!(!cfg.daemon.enabled);
        assert_eq!(cfg.daemon.idle_timeout_secs, 900);
        assert_eq!(cfg.daemon.socket_path, None);

        let cfg: GlobalConfig =
            toml::from_str("[daemon]\nidle_timeout_secs = 30\nsocket_path = \"/run/x.sock\"\n")
                .unwrap();
        assert!(cfg.daemon.enabled);
        assert_eq!(cfg.daemon.idle_timeout_secs, 30);
        assert_eq!(cfg.daemon.socket_path.as_deref(), Some("/run/x.sock"));
    }

    #[test]
    fn global_config_names_unknown_top_level_keys() {
        let table: toml::Table =
            toml::from_str("[daemon]\nenabled = true\n[embeddings]\nprovider = \"x\"\n").unwrap();
        assert_eq!(GlobalConfig::unknown_top_level_keys(&table), ["embeddings"]);
    }

    /// Unbounded-growth guard: telemetry retention must default to a finite
    /// window (90 days) for both `Default` and a config file that never
    /// mentions `[stats]` — otherwise the per-project `stats_events` table
    /// grows forever for everyone who never set the field.
    #[test]
    fn stats_retention_defaults_to_90_days() {
        assert_eq!(StatsConfig::default().retention_days, Some(90));

        let cfg: EngramConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.stats.retention_days, Some(90));

        // A `[stats]` section that sets other fields but omits retention
        // still gets the finite default.
        let cfg: EngramConfig = toml::from_str("[stats]\nenabled = true\n").unwrap();
        assert_eq!(cfg.stats.retention_days, Some(90));

        // An explicit value is honored verbatim.
        let cfg: EngramConfig = toml::from_str("[stats]\nretention_days = 7\n").unwrap();
        assert_eq!(cfg.stats.retention_days, Some(7));
    }

    /// `retention_days = 0` used to compute `cutoff = now` and delete every
    /// event while the docs said 0 meant "retain forever". It is now
    /// rejected outright so users must say what they mean.
    #[test]
    fn stats_retention_zero_is_rejected() {
        let cfg = StatsConfig {
            retention_days: Some(0),
            ..StatsConfig::default()
        };
        let err = cfg.validate().unwrap_err().to_string();
        assert!(
            err.contains("retention_days must be >= 1"),
            "unexpected message: {err}"
        );

        // Boundary values stay valid.
        for days in [Some(1), Some(90), Some(3650), None] {
            let cfg = StatsConfig {
                retention_days: days,
                ..StatsConfig::default()
            };
            assert!(cfg.validate().is_ok(), "{days:?} should validate");
        }
        let cfg = StatsConfig {
            retention_days: Some(3651),
            ..StatsConfig::default()
        };
        assert!(cfg.validate().is_err(), "above the 3650 cap must fail");
    }

    // ---- Finding #4 / #20: search.threshold validation -------------------
    //
    // Scenario: an operator hand-edits `[search] threshold` in config.toml.
    // - A negative value is meaningless once scores are normalized to [0, 1]
    //   and, before the fix, slipped through `validate()` and then through the
    //   consumer's `min(1.0)` still negative, which silently DISABLED the
    //   relevance gate (`if threshold > 0.0` is false for negatives) — i.e.
    //   every result, however irrelevant, was returned.
    // - A value > 1.0 is a legacy artifact (old unbounded scale) and must stay
    //   *tolerated* for backward-compat; the consumer clamps it to 1.0.

    fn config_with_search_threshold(t: f64) -> EngramConfig {
        let mut cfg = EngramConfig::default();
        cfg.search.threshold = t;
        cfg
    }

    #[test]
    fn search_threshold_negative_is_rejected() {
        // NEGATIVE test: this must error. Before the fix it returned Ok(()).
        let err = config_with_search_threshold(-0.1)
            .validate()
            .expect_err("negative search.threshold must be rejected");
        assert!(
            err.to_string().contains("search.threshold"),
            "unexpected message: {err}"
        );
    }

    #[test]
    fn search_threshold_nan_is_rejected() {
        // NEGATIVE test: NaN fails every comparison and would disable the gate.
        assert!(config_with_search_threshold(f64::NAN).validate().is_err());
    }

    #[test]
    fn search_threshold_valid_range_is_accepted() {
        // POSITIVE test: the normal [0, 1] domain stays valid.
        for t in [0.0, 0.2, 0.5, 1.0] {
            assert!(
                config_with_search_threshold(t).validate().is_ok(),
                "{t} should validate"
            );
        }
    }

    #[test]
    fn search_threshold_above_one_is_tolerated_for_backcompat() {
        // POSITIVE test: a legacy >1.0 value must NOT be a hard error — it is
        // migrated/clamped at the use site. This pins the back-compat contract.
        assert!(
            config_with_search_threshold(5.0).validate().is_ok(),
            "legacy >1.0 threshold must remain tolerated"
        );
    }

    #[test]
    fn partial_trust_weights_section_parses() {
        let config: EngramConfig = toml::from_str("[trust_weights]\nagent = 0.5\n").unwrap();
        let d = TrustWeights::default();
        assert_eq!(config.trust_weights.agent, 0.5);
        assert_eq!(config.trust_weights.human, d.human);
        assert_eq!(config.trust_weights.inferred, d.inferred);
        assert_eq!(config.trust_weights.imported, d.imported);
    }

    #[test]
    fn partial_nli_section_parses() {
        let config: EngramConfig = toml::from_str("[nli]\nenabled = true\n").unwrap();
        let d = NliConfig::default();
        assert!(config.nli.enabled);
        assert_eq!(config.nli.model, d.model);
        assert_eq!(
            config.nli.contradiction_threshold,
            d.contradiction_threshold
        );
        assert_eq!(config.nli.max_comparisons, d.max_comparisons);
        assert_eq!(config.nli.similarity_threshold, d.similarity_threshold);
    }

    #[test]
    fn partial_rerank_section_parses() {
        let config: EngramConfig = toml::from_str("[rerank]\nenabled = false\n").unwrap();
        let d = RerankConfig::default();
        assert!(!config.rerank.enabled);
        assert_eq!(config.rerank.model, d.model);
        assert_eq!(config.rerank.top_n, d.top_n);
        assert_eq!(config.rerank.weight, d.weight);
    }

    #[test]
    fn partial_search_section_parses() {
        // A section holding only the retired key used to lose `threshold`.
        let config: EngramConfig = toml::from_str("[search]\nsemantic_weight = 0.5\n").unwrap();
        assert_eq!(config.search.semantic_weight, Some(0.5));
        assert_eq!(config.search.threshold, SearchConfig::default().threshold);
    }

    #[test]
    fn partial_thresholds_section_parses() {
        let config: EngramConfig = toml::from_str("[thresholds]\ngc = 0.1\n").unwrap();
        assert_eq!(config.thresholds.gc, 0.1);
        assert_eq!(
            config.thresholds.compress,
            ThresholdsConfig::default().compress
        );
        assert_eq!(config.thresholds.needs_review, None);
    }

    #[test]
    fn scoring_weights_still_require_relevance() {
        // A container default on `ScoringWeights` would fill an absent
        // `semantic` with 0.55 (the `with_query` default) and turn this
        // valid table into one whose weights sum to 1.55. `relevance` stays
        // required instead.
        let config: EngramConfig =
            toml::from_str("[retrieval.scoring.scope_only]\nrelevance = 1.0\n").unwrap();
        let scope_only = &config.retrieval.scoring.scope_only;
        assert_eq!(scope_only.semantic, None);
        assert_eq!(scope_only.keyword, None);
        assert_eq!(scope_only.relevance, 1.0);
        assert!(scope_only.validate("scope_only").is_ok());

        let err =
            toml::from_str::<EngramConfig>("[retrieval.scoring.scope_only]\nsemantic = 1.0\n")
                .unwrap_err();
        assert!(err.to_string().contains("relevance"), "{err}");
    }

    #[test]
    fn embeddings_dimensions_default_from_provider() {
        let config: EngramConfig =
            toml::from_str("[embeddings]\nprovider = \"nomic-embed-text\"\n").unwrap();
        assert_eq!(config.embeddings.dimensions, 768);
        assert_eq!(config.embeddings.max_tokens, 256);
        assert!(config.embeddings.problems().is_empty());

        // A section without `provider` takes the default provider.
        let config: EngramConfig = toml::from_str("[embeddings]\nbackend = \"onnx\"\n").unwrap();
        assert_eq!(
            config.embeddings.provider,
            EmbeddingsConfig::default().provider
        );
        assert_eq!(config.embeddings.dimensions, 384);
    }

    #[test]
    fn embeddings_explicit_dimensions_are_kept_verbatim() {
        let config: EngramConfig =
            toml::from_str("[embeddings]\nprovider = \"all-minilm\"\ndimensions = 128\n").unwrap();
        assert_eq!(config.embeddings.dimensions, 128);
        assert!(config.validate().is_ok());
        let problems = config.embeddings.problems();
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("384") && problems[0].contains("128"));
        assert!(problems[0].contains("reindex --embeddings-only"));
    }

    #[test]
    fn embeddings_unknown_provider_is_reported_not_rejected() {
        let config: EngramConfig =
            toml::from_str("[embeddings]\nprovider = \"bogus-xyz\"\n").unwrap();
        assert!(config.validate().is_ok());
        assert_eq!(config.embeddings.dimensions, 384);
        let problems = config.embeddings.problems();
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("`bogus-xyz`"));
        assert!(
            problems[0].contains("nomic-embed-text"),
            "names the known set"
        );

        // The documented off switch is not a problem.
        let off: EngramConfig =
            toml::from_str(&format!("[embeddings]\nprovider = \"{EMBEDDINGS_OFF}\"\n")).unwrap();
        assert!(off.embeddings.problems().is_empty());
    }

    #[test]
    fn embeddings_config_round_trips_through_toml() {
        let config = EmbeddingsConfig {
            backend: EmbeddingBackend::Ollama,
            provider: "mxbai-embed-large".to_string(),
            dimensions: 512,
            max_tokens: 1024,
            reindex_on_model_change: ReindexOnModelChange::Error,
            metadata_vector: false,
            pool_size: Some(3),
        };
        let text = toml::to_string(&config).unwrap();
        let back: EmbeddingsConfig = toml::from_str(&text).unwrap();
        assert_eq!(back.backend, config.backend);
        assert_eq!(back.provider, config.provider);
        assert_eq!(back.dimensions, config.dimensions);
        assert_eq!(back.max_tokens, config.max_tokens);
        assert_eq!(back.reindex_on_model_change, config.reindex_on_model_change);
        assert_eq!(back.metadata_vector, config.metadata_vector);
        assert_eq!(back.pool_size, config.pool_size);

        let json = serde_json::to_string(&config).unwrap();
        let back: EmbeddingsConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.dimensions, 512);
        assert_eq!(back.pool_size, Some(3));
    }

    #[test]
    fn embedding_provider_table_has_unique_names_and_sane_widths() {
        let mut names: Vec<&str> = EMBEDDING_PROVIDERS.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), EMBEDDING_PROVIDERS.len());
        assert!(!names.contains(&EMBEDDINGS_OFF));
        for (name, width) in EMBEDDING_PROVIDERS {
            assert!((1..=4096).contains(width), "{name}");
        }
        assert_eq!(embedding_provider_dimensions("all-minilm"), Some(384));
        assert_eq!(embedding_provider_dimensions("nope"), None);
    }
}
