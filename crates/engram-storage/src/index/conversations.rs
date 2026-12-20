//! Searchable index over past Claude Code conversations.
//!
//! One row per session in a `conversations` table, alongside the `memories`
//! and `chunks` tables in the project's existing `lancedb/` directory. The
//! table is **additive**: nothing else is rewritten to add it, which is why
//! the `CURRENT_SCHEMA_VERSION` bump that accompanies it costs a metadata
//! reindex and no re-embed.
//!
//! # Two vectors, one row
//!
//! | Column | Source | Present |
//! |---|---|---|
//! | `digest_vec` | the deterministic, code-generated digest | always |
//! | `summary_vec` | the curated summary a human or agent wrote | after review |
//!
//! Two columns rather than one embedding of digest+summary concatenated:
//! editing a summary would otherwise invalidate the digest vector, re-embedding
//! the whole conversation to fix a typo instead of two sentences.
//!
//! The digest vector's source is deliberately the *deterministic* reduction and
//! never the agent's prose. That is what keeps `reindex --archive-only`
//! meaningful — an agent-authored summary is not regenerable by code, so a
//! rebuild from the stored transcript copies could not reproduce it, while the
//! digest is reproducible by construction.
//!
//! # Which project's index
//!
//! The table lives under the **root** project id, the same root the ledger and
//! the transcript copies are keyed by. A worktree and its main checkout share
//! one memory store, one ledger, and therefore one conversation index; keying
//! any of the three differently makes each half re-offer what the other
//! settled. Callers pass `SessionScope::root_project_id`; this module never
//! resolves a project itself.

use chrono::{DateTime, Utc};

// The handle; its storage is the active backend's.
#[cfg(not(feature = "store-lmdb"))]
pub use crate::backend::lance::conversations::ConversationIndex;
#[cfg(feature = "store-lmdb")]
pub use crate::backend::lmdb::conversations::ConversationIndex;

/// One indexed conversation, as written.
///
/// Every string field is stored as it is handed over — sanitizing transcript
/// text is `ops`' job and happens before it reaches here, in the same place the
/// digest is rendered.
#[derive(Debug, Clone)]
pub struct ConversationRow {
    pub session_id: String,
    /// The root project id this session was attributed to. Stored even though
    /// the table already sits under that project's directory, so a search that
    /// fans several projects in can say which one a hit came from without
    /// tracking it out-of-band.
    pub project_id: String,
    pub cwd: Option<String>,
    pub git_branch: Option<String>,
    pub started_at: Option<DateTime<Utc>>,
    pub ended_at: Option<DateTime<Utc>>,
    pub indexed_at: DateTime<Utc>,
    pub user_turns: u32,
    pub assistant_turns: u32,
    /// First human turn, for result display.
    pub first_prompt: Option<String>,
    /// Characters of indexed text behind [`Self::digest_vec`].
    pub indexed_chars: u32,
    /// Whether the indexed text is the whole session or a budgeted prefix.
    /// A loss the row has to declare: a search that missed something because
    /// the tail was cut must be distinguishable from one where the topic was
    /// genuinely absent.
    pub indexed_complete: bool,
    /// SHA-256 of the exact text that produced [`Self::digest_vec`]. What makes
    /// `harvest index` idempotent without `--force`: identical text means the
    /// vector would be identical, so the embed is skipped.
    pub digest_sha256: String,
    pub summary: Option<String>,
    pub summary_updated_at: Option<DateTime<Utc>>,
    pub digest_vec: Vec<f32>,
    pub summary_vec: Option<Vec<f32>>,
}

/// Which vector matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchedOn {
    Digest,
    Summary,
}

/// One search hit: the stored row minus its vectors, plus the score.
#[derive(Debug, Clone)]
pub struct ConversationHit {
    pub session_id: String,
    pub project_id: String,
    pub cwd: Option<String>,
    pub git_branch: Option<String>,
    pub started_at: Option<DateTime<Utc>>,
    pub ended_at: Option<DateTime<Utc>>,
    pub first_prompt: Option<String>,
    pub summary: Option<String>,
    pub indexed_complete: bool,
    pub score: f64,
    pub matched_on: MatchedOn,
}
