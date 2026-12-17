//! Memory struct and related enums (MemoryType, Status, Visibility).
//!
//! This module defines the core [`Memory`] struct, which represents a single piece
//! of knowledge stored in EngramDB. Each memory has:
//! - Content (summary, content, optional details)
//! - Scope (physical paths, logical domains)
//! - Metadata (criticality, confidence, timestamps)
//! - Provenance tracking (who/what created it)
//! - Decay configuration (how relevance decreases over time)
//! - Challenges (validity disputes)
//!
//! The [`MemoryUpdate`] struct provides partial updates to existing memories.
//! Memories can be Active, NeedsReview, or Challenged, and can be Shared or Personal.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{Challenge, Decay, Epistemic, HandoffMeta, Link, Provenance, Validity};

/// Type of memory - categorizes the kind of knowledge stored
///
/// A type this binary does not know (written by a newer one) parses into
/// [`MemoryType::Other`] and is written back verbatim, so an older binary
/// never loses or deletes a newer binary's memory. User input stays strict:
/// `ops::parse_memory_type` accepts the known names only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryType {
    /// Architectural or design decision
    Decision,
    /// Coding convention or pattern
    Convention,
    /// Known bug, footgun, or warning
    Hazard,
    /// Background context about the codebase
    Context,
    /// In-flight refactor or planned change
    Intent,
    /// Relationship between components
    Relationship,
    /// Debugging note or investigation result
    Debug,
    /// User or agent preference
    Preference,
    /// A note one agent session writes for the next one on the same work:
    /// what was done, what is next, what was learned. Only the handoff
    /// commands create one (`ops::handoff`); `create --type handoff` is
    /// refused, so no handoff skips their rules. See [`HandoffMeta`].
    Handoff,
    /// A type this binary does not know, kept verbatim (see [`UnknownType`]).
    Other(UnknownType),
}

/// The name of a memory type this binary does not know.
///
/// It is interned (leaked once per distinct name, process-wide), so that
/// [`MemoryType`] stays `Copy` and [`MemoryType::as_str`] keeps returning
/// `&'static str`. Only names that look like a type are accepted
/// ([`UnknownType::MAX_LEN`] characters of `a-z`, `0-9`, `_`, `-`, starting
/// with a letter), and at most [`UnknownType::MAX_NAMES`] distinct names are
/// interned per process: a store cannot make the process leak without
/// bound. A name past that limit does not parse, as every unknown type did
/// before this type existed (declared).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnknownType(&'static str);

impl UnknownType {
    /// The longest name accepted.
    pub const MAX_LEN: usize = 32;
    /// The most distinct names one process interns.
    pub const MAX_NAMES: usize = 256;

    /// The name the index row decoder gives a row whose type cannot be
    /// interned (past [`Self::MAX_NAMES`], or not a type name). Index rows
    /// are derived and never written back to a file, so this keeps one odd
    /// row from failing every read of its store. Files and the op log never
    /// use it: they keep failing the parse for such a name.
    pub const UNREADABLE: UnknownType = UnknownType("unreadable-type");

    /// Intern `name`, or `None` when it does not look like a type name, is
    /// a known type, or the process already holds [`Self::MAX_NAMES`].
    pub fn intern(name: &str) -> Option<Self> {
        if !Self::is_valid_name(name) || MemoryType::known(name).is_some() {
            return None;
        }
        static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = names.iter().find(|n| **n == name) {
            return Some(Self(found));
        }
        if names.len() >= Self::MAX_NAMES {
            return None;
        }
        let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
        names.push(leaked);
        Some(Self(leaked))
    }

    fn is_valid_name(name: &str) -> bool {
        let mut chars = name.chars();
        name.len() <= Self::MAX_LEN
            && chars.next().is_some_and(|c| c.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    }

    /// The name as stored.
    pub fn as_str(&self) -> &'static str {
        self.0
    }
}

impl std::fmt::Debug for UnknownType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl MemoryType {
    /// Every type this binary knows, in declaration order.
    pub const KNOWN: [MemoryType; 9] = [
        MemoryType::Decision,
        MemoryType::Convention,
        MemoryType::Hazard,
        MemoryType::Context,
        MemoryType::Intent,
        MemoryType::Relationship,
        MemoryType::Debug,
        MemoryType::Preference,
        MemoryType::Handoff,
    ];

    /// The lowercase name (`{:?}` lowercased, and the serde spelling). For
    /// [`MemoryType::Other`], the stored name.
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryType::Decision => "decision",
            MemoryType::Convention => "convention",
            MemoryType::Hazard => "hazard",
            MemoryType::Context => "context",
            MemoryType::Intent => "intent",
            MemoryType::Relationship => "relationship",
            MemoryType::Debug => "debug",
            MemoryType::Preference => "preference",
            MemoryType::Handoff => "handoff",
            MemoryType::Other(name) => name.as_str(),
        }
    }

    /// A known type by its exact stored name; `None` for anything else.
    /// This is the strict parse; user input goes through it (lowercased).
    pub fn known(name: &str) -> Option<MemoryType> {
        Self::KNOWN.into_iter().find(|t| t.as_str() == name)
    }

    /// A type as read back from storage (a memory file, an index row, the
    /// op log): a known name, else [`MemoryType::Other`]. `None` only for a
    /// name that cannot be a type, or past [`UnknownType::MAX_NAMES`].
    pub fn from_stored(name: &str) -> Option<MemoryType> {
        Self::known(name).or_else(|| UnknownType::intern(name).map(MemoryType::Other))
    }

    /// Whether this binary knows the type.
    pub fn is_known(&self) -> bool {
        !matches!(self, MemoryType::Other(_))
    }

    /// Whether the memory's life is not this binary's general rules to
    /// judge: a handoff (its own gc rule, never compressed, consolidated,
    /// challenged or linked by a proposal), and a type a newer binary wrote
    /// (whose rules this binary cannot know). Neither is deleted by a score,
    /// merged, or given automatic edges here.
    pub fn keeps_own_lifecycle(&self) -> bool {
        matches!(self, MemoryType::Handoff | MemoryType::Other(_))
    }
}

impl std::fmt::Display for UnknownType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl Serialize for MemoryType {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for MemoryType {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // A visitor, not `String`/`Cow`: the memory-file parse is a hot path
        // and a known name must not allocate.
        struct Name;
        impl serde::de::Visitor<'_> for Name {
            type Value = MemoryType;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a memory type name")
            }
            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<MemoryType, E> {
                MemoryType::from_stored(name).ok_or_else(|| {
                    E::custom(format!(
                        "unknown memory type `{name}` (not a type name, or too many unknown types)"
                    ))
                })
            }
        }
        deserializer.deserialize_str(Name)
    }
}

impl MemoryType {
    /// Get the default decay strategy for this memory type
    pub fn default_decay(&self) -> Option<Decay> {
        match self {
            MemoryType::Decision
            | MemoryType::Convention
            | MemoryType::Context
            | MemoryType::Relationship
            | MemoryType::Preference => Some(Decay::none()),
            MemoryType::Hazard => Some(Decay::none_with_floor(0.5)),
            MemoryType::Intent => Some(Decay::exponential(Duration::days(14))),
            MemoryType::Debug => Some(Decay::exponential(Duration::days(30))),
            // A handoff stops loading by the handoff rules (open, continued,
            // closed, `[handoff] max_age_days`), never by decay.
            MemoryType::Handoff => Some(Decay::none()),
            // A newer binary's type: never decayed away by this binary.
            MemoryType::Other(_) => Some(Decay::none()),
        }
    }

    /// Default epistemic class when the author doesn't specify one.
    ///
    /// This mapping is the backward-compatibility anchor: memory files that
    /// predate the `epistemic` field materialize to exactly these values, so
    /// it is effectively frozen — changing it changes the behavior of
    /// existing stores. (Hazard → Fact is deliberate: a footgun is
    /// verifiable against the repo, and the Fact class preserves Hazard's
    /// never-forget floor-0.5 decay via the diagonal rule in
    /// [`default_decay`].)
    pub fn default_epistemic(&self) -> Epistemic {
        match self {
            MemoryType::Context
            | MemoryType::Convention
            | MemoryType::Relationship
            | MemoryType::Hazard => Epistemic::Fact,
            MemoryType::Debug | MemoryType::Handoff | MemoryType::Other(_) => {
                Epistemic::Observation
            }
            MemoryType::Decision | MemoryType::Intent | MemoryType::Preference => {
                Epistemic::Decision
            }
        }
    }
}

/// Default decay for a (type, epistemic class) pair.
///
/// INVARIANT (diagonal): `default_decay(t, t.default_epistemic())` is
/// byte-identical to `t.default_decay()` — every memory whose class was
/// defaulted from its type decays exactly as it did before the epistemic
/// axis existed. A paired test asserts this for all types.
///
/// Off-diagonal, the declared class wins over the type default. The
/// Observation constants (90d half-life, 0.2 floor) are the built-in
/// defaults; the create path substitutes `[epistemic]` config values when
/// set (`observation_half_life_days` / `observation_decay_floor`) — config
/// resolution happens in `ops::create`, keeping this function pure.
pub fn default_decay(type_: MemoryType, epistemic: Epistemic) -> Option<Decay> {
    if epistemic == type_.default_epistemic() {
        return type_.default_decay();
    }
    match epistemic {
        Epistemic::Observation => Some(Decay::exponential(Duration::days(90)).with_floor(0.2)),
        // Facts flip when the code changes; they don't fade with time.
        Epistemic::Fact => Some(Decay::none()),
        // Decisions are premise-bound, not time-bound.
        Epistemic::Decision => type_.default_decay(),
    }
}

/// Status of a memory
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum Status {
    /// Memory is active and valid
    Active,
    /// Memory needs human review
    NeedsReview,
    /// Memory has been challenged
    Challenged,
}

impl Status {
    /// The lowercased variant name (`{:?}` lowercased), as the index column
    /// and the MCP payloads spell it: `needsreview`, not the serde
    /// `needs_review`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Active => "active",
            Status::NeedsReview => "needsreview",
            Status::Challenged => "challenged",
        }
    }
}

/// Visibility level of a memory
///
/// The lowercase aliases are for hand-edited hidden blocks (`visibility:
/// shared`): the writer emits `Shared`, the `## Scope` line spells it
/// lowercase, and since a hidden block that does not parse is now an error
/// rather than a silent reset, a spelling the old parser quietly discarded
/// must not start making files unreadable.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Visibility {
    /// Shared across all agents/sessions
    #[serde(alias = "shared")]
    Shared,
    /// Personal to a specific agent/session
    #[serde(alias = "personal")]
    Personal,
}

impl Visibility {
    /// The lowercase name (`{:?}` lowercased, and the serde spelling).
    pub fn as_str(&self) -> &'static str {
        match self {
            Visibility::Shared => "shared",
            Visibility::Personal => "personal",
        }
    }
}

/// Core Memory struct - represents a single piece of knowledge
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Memory {
    /// Unique identifier (UUID v7 - time-sortable)
    pub id: String,

    /// Type of memory
    #[serde(rename = "type")]
    pub type_: MemoryType,

    /// Epistemic class — what KIND of claim this memory makes (orthogonal to
    /// `type_`, which says what it is ABOUT). Non-optional in the domain
    /// model; the memory-file parsers default it from
    /// `type_.default_epistemic()` for files that predate the field. (The
    /// serde default — `Fact` — only covers exotic JSON paths that bypass
    /// the file parsers; it is not the authoritative defaulting rule.)
    #[serde(default)]
    pub epistemic: Epistemic,

    /// Invalidation condition. `None` = no declared falsifier.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub valid_while: Option<Validity>,

    /// Valid-time start: when the claim became true in the world. `None` ⇒
    /// `created_at` (the overwhelmingly common case; set explicitly only to
    /// backdate).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub valid_from: Option<DateTime<Utc>>,

    /// Valid-time end: when the claim stopped holding. `None` ⇒ still valid.
    /// Setting this CLOSES the validity window — the memory is retained on
    /// disk and queryable via `include_invalidated`, but excluded from
    /// default retrieval. Never set by deletion.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub invalidated_at: Option<DateTime<Utc>>,

    /// Id of the memory that superseded this one, when the window was closed
    /// by supersession (ADR-style reverse link of `supersedes`). `None` when
    /// closed by `resolve invalidate` without a successor.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub superseded_by: Option<String>,

    /// Brief one-line summary. Length is bounded by
    /// `[content].summary_max_chars` (default 200) on the create/update paths.
    pub summary: String,

    /// Optional short title (a few words) for human-readable filenames.
    /// When present, the memory file is named `<slug>_<uuid>.md` instead of `<uuid>.md`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,

    /// Main content (~500 tokens)
    pub content: String,

    /// Extended details (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,

    /// Physical scope - file paths or globs
    pub physical: Vec<String>,

    /// Logical scope - dot-notation domains
    pub logical: Vec<String>,

    /// Searchable tags
    #[serde(default)]
    pub tags: Vec<String>,

    /// Criticality score (0.0 to 1.0)
    pub criticality: f64,

    /// Decay configuration (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decay: Option<Decay>,

    /// Provenance tracking
    pub provenance: Provenance,

    /// Confidence in this memory (0.0 to 1.0)
    pub confidence: f64,

    /// IDs of memories this supersedes
    #[serde(default)]
    pub supersedes: Vec<String>,

    /// Current status
    pub status: Status,

    /// Visibility level
    pub visibility: Visibility,

    /// Multi-project audience — per-memory sharing precision. When `Some`, a
    /// memory living in a group or the everyone/global store is only folded into
    /// a project's queries when that project's id (or one of its subscribed
    /// groups) appears in this list. `None` ⇒ visible to the whole store's group
    /// (the default). Meaningless for a memory in an ordinary single-project
    /// store, which is already scoped positionally by which store its file lives
    /// in. An empty list normalizes to `None`.
    ///
    /// **Advisory, not a confidentiality boundary.** This is a *fan-in scoping*
    /// mechanism: it narrows which cross-store memories surface in a project's
    /// normal query, but anyone who queries the shared store *directly*
    /// (`--global`/`--group`, or `get` by id) still sees the memory. Do not rely
    /// on `audience` to keep a secret from a machine-local collaborator — the
    /// registry that drives it is user-writable and treated as untrusted input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,

    /// Claude Code session ids this memory was extracted from.
    ///
    /// The evidence link: a challenged memory resolves back to the conversation
    /// that produced it, and the stored transcript copy for a session named
    /// here is exempt from budget eviction (it is *pinned*). Written by the
    /// harvest flow, which is the only place both halves are known at once
    /// (`harvest mark <session> --memory <id>`).
    ///
    /// Distinct from `provenance.session_id`, which records the session that
    /// *authored* the memory. Harvesting is precisely the case where the two
    /// differ: an agent in today's session extracts a memory from a transcript
    /// recorded weeks ago, and it is the older one that has to survive.
    ///
    /// Empty is the normal state — most memories are written directly rather
    /// than mined out of a conversation, and they pin nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_sessions: Vec<String>,

    /// Challenges to this memory's validity
    #[serde(default)]
    pub challenges: Vec<Challenge>,

    /// Outbound typed edges to other memories (schema v0.9.0).
    ///
    /// Only the **outbound** half is stored, in this memory's file; inbound
    /// edges are answered by the index's derived `edges` table. Symmetric
    /// kinds are stored once, on whichever side wrote them. `supersedes` is
    /// not duplicated here: the [`Memory::supersedes`] list stays canonical
    /// for that kind and the edges table mirrors it.
    ///
    /// Separate from [`Memory::challenges`] on purpose: `resolve --keep`
    /// clears every challenge, and that must not delete a contradiction edge.
    ///
    /// Written only through add/remove read-modify-writes
    /// (`ops::link`/`ops::unlink`), never replaced wholesale — there is no
    /// `MemoryUpdate` field for it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<Link>,

    /// Timestamp of last verification/resolution
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<DateTime<Utc>>,

    /// Creation timestamp
    pub created_at: DateTime<Utc>,

    /// Last update timestamp
    pub updated_at: DateTime<Utc>,

    /// Last access timestamp.
    ///
    /// **Deprecated: nothing writes it and nothing should.** Writing it on
    /// every read would rewrite a committed `.md` file per query — git churn
    /// for a value that means nothing to anyone reading the file. Per-memory
    /// usage lives in the store's `memory_events` / `memory_usage` tables
    /// (`engram_storage::telemetry::usage`) instead. Kept so existing files
    /// still parse.
    pub accessed_at: DateTime<Utc>,

    /// Optional expiration timestamp
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,

    /// Handoffs only: what the save recorded (name, branch, HEAD, session,
    /// origin). Written once, at save, and never changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<HandoffMeta>,

    /// Handoffs only: the handoffs this one continues. Fixed at save, so no
    /// cycle can form. Each one lists this handoff in its `successors`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub predecessors: Vec<String>,

    /// Handoffs only: the handoffs that continue this one. An observed-remove
    /// set in the op log, so two devices that continue the same handoff at
    /// once both keep their marker. A marker can name a handoff that is gone:
    /// whether a handoff is still open is checked against live ids on read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub successors: Vec<String>,

    /// Handoffs only: the sessions that loaded it. An observed-remove set, so
    /// loads on two devices both survive the merge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loaded_by_sessions: Vec<String>,

    /// Handoffs only: when `handoff close` closed it. Its own field, so a
    /// close never races with another change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed_at: Option<DateTime<Utc>>,

    /// Handoffs only: why it was closed (see
    /// [`crate::handoff::close_reason`]). A string, so a newer binary's
    /// reason round-trips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed_reason: Option<String>,
}

impl Memory {
    /// Create a new Memory with sensible defaults
    pub fn new(
        type_: MemoryType,
        summary: impl Into<String>,
        content: impl Into<String>,
        provenance: Provenance,
    ) -> Self {
        let now = Utc::now();
        let id = Uuid::now_v7().to_string();

        Self {
            id,
            type_,
            epistemic: type_.default_epistemic(),
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            summary: summary.into(),
            title: None,
            content: content.into(),
            details: None,
            physical: vec!["/".to_string()],
            logical: vec![],
            tags: vec![],
            criticality: 0.5,
            decay: type_.default_decay(),
            provenance,
            confidence: 0.8,
            supersedes: vec![],
            status: Status::Active,
            visibility: Visibility::Shared,
            audience: None,
            source_sessions: vec![],
            challenges: vec![],
            links: vec![],
            verified_at: None,
            created_at: now,
            updated_at: now,
            accessed_at: now,
            expires_at: None,
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        }
    }

    /// Record that this memory was extracted from `session_id`, returning
    /// whether that was new information.
    ///
    /// Idempotent and order-preserving: `harvest mark` may name the same
    /// session and memory twice (re-running a mark to fix a note is normal),
    /// and a duplicate would inflate the pin's apparent support without
    /// changing what it pins.
    pub fn link_source_session(&mut self, session_id: &str) -> bool {
        if self.source_sessions.iter().any(|s| s == session_id) {
            return false;
        }
        self.source_sessions.push(session_id.to_string());
        true
    }

    /// Mark the memory as updated
    pub fn mark_updated(&mut self) {
        self.updated_at = Utc::now();
    }

    /// Add a challenge to this memory
    pub fn add_challenge(&mut self, challenge: Challenge) {
        self.challenges.push(challenge);
        self.status = Status::Challenged;
        self.mark_updated();
    }

    /// Check if the memory has expired
    pub fn is_expired(&self) -> bool {
        self.is_expired_at(Utc::now())
    }

    /// Check if the memory has expired as of `now`.
    ///
    /// Parameterized variant of [`Self::is_expired`] so callers that score a
    /// whole result set against one timestamp (e.g. the retrieval engine)
    /// make a consistent decision for every memory in the batch.
    pub fn is_expired_at(&self, now: chrono::DateTime<Utc>) -> bool {
        self.expires_at.is_some_and(|expires_at| now > expires_at)
    }

    /// Check if the memory's validity window is closed as of `now`.
    ///
    /// A future-dated `invalidated_at` (scheduled invalidation) is NOT yet
    /// invalidated — mirroring `is_expired_at` semantics.
    pub fn is_invalidated_at(&self, now: chrono::DateTime<Utc>) -> bool {
        self.invalidated_at.is_some_and(|t| now >= t)
    }

    /// Check if the memory's validity window is closed as of the current time.
    pub fn is_invalidated(&self) -> bool {
        self.is_invalidated_at(Utc::now())
    }

    /// Check if the memory is active (not expired, not invalidated, not challenged)
    pub fn is_active(&self) -> bool {
        !self.is_expired() && !self.is_invalidated() && self.status == Status::Active
    }
}

/// Partial update struct for modifying existing memories
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "type")]
    pub type_: Option<MemoryType>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub epistemic: Option<Epistemic>,

    /// `Some(validity)` replaces `valid_while`; an all-empty `Validity`
    /// clears it to `None` on the memory (see `apply_to`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_while: Option<Validity>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,

    /// `Some(ts)` closes the validity window at `ts`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invalidated_at: Option<DateTime<Utc>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,

    /// When true, clears `invalidated_at` AND `superseded_by` — the §2.4
    /// reopening surface. Applied after the setter fields above, so a single
    /// update cannot both set and clear.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub clear_invalidated: bool,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub physical: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub logical: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub criticality: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub decay: Option<Decay>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<Status>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub challenges: Option<Vec<Challenge>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub visibility: Option<Visibility>,

    /// `Some(list)` replaces `audience`; an empty list clears it to `None`
    /// (mirroring how an all-empty `Validity` clears `valid_while`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<DateTime<Utc>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
}

impl MemoryUpdate {
    /// Create a new empty update
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply this update to a memory
    pub fn apply_to(&self, memory: &mut Memory) {
        if let Some(type_) = self.type_ {
            memory.type_ = type_;
        }
        if let Some(epistemic) = self.epistemic {
            memory.epistemic = epistemic;
        }
        if let Some(ref valid_while) = self.valid_while {
            // An all-empty Validity clears the field: `is_empty` is the
            // write-path guard that keeps meaningless Validity off disk.
            memory.valid_while = if valid_while.is_empty() {
                None
            } else {
                Some(valid_while.clone())
            };
        }
        if let Some(valid_from) = self.valid_from {
            memory.valid_from = Some(valid_from);
        }
        if let Some(invalidated_at) = self.invalidated_at {
            memory.invalidated_at = Some(invalidated_at);
        }
        if let Some(ref superseded_by) = self.superseded_by {
            memory.superseded_by = Some(superseded_by.clone());
        }
        if self.clear_invalidated {
            memory.invalidated_at = None;
            memory.superseded_by = None;
        }
        if let Some(ref summary) = self.summary {
            memory.summary = summary.clone();
        }
        if let Some(ref title) = self.title {
            memory.title = Some(title.clone());
        }
        if let Some(ref content) = self.content {
            memory.content = content.clone();
        }
        if let Some(ref details) = self.details {
            memory.details = Some(details.clone());
        }
        if let Some(ref physical) = self.physical {
            memory.physical = physical.clone();
        }
        if let Some(ref logical) = self.logical {
            memory.logical = logical.clone();
        }
        if let Some(ref tags) = self.tags {
            memory.tags = tags.clone();
        }
        if let Some(criticality) = self.criticality {
            memory.criticality = criticality;
        }
        if let Some(ref decay) = self.decay {
            memory.decay = Some(decay.clone());
        }
        if let Some(ref provenance) = self.provenance {
            memory.provenance = provenance.clone();
        }
        if let Some(confidence) = self.confidence {
            memory.confidence = confidence;
        }
        if let Some(ref supersedes) = self.supersedes {
            memory.supersedes = supersedes.clone();
        }
        if let Some(status) = self.status {
            memory.status = status;
        }
        if let Some(ref challenges) = self.challenges {
            memory.challenges = challenges.clone();
        }
        if let Some(visibility) = self.visibility {
            memory.visibility = visibility;
        }
        if let Some(ref audience) = self.audience {
            // Empty list clears the field (write-path guard that keeps a
            // meaningless empty audience off disk), mirroring `valid_while`.
            memory.audience = if audience.is_empty() {
                None
            } else {
                Some(audience.clone())
            };
        }
        if let Some(verified_at) = self.verified_at {
            memory.verified_at = Some(verified_at);
        }
        if let Some(expires_at) = self.expires_at {
            memory.expires_at = Some(expires_at);
        }

        memory.mark_updated();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_unknown_type_round_trips_verbatim() {
        let t = MemoryType::from_stored("ritual").unwrap();
        assert!(!t.is_known());
        assert_eq!(t.as_str(), "ritual");
        assert_eq!(MemoryType::from_stored("ritual"), Some(t), "interned once");
        let json = serde_json::to_string(&t).unwrap();
        assert_eq!(json, "\"ritual\"");
        assert_eq!(serde_json::from_str::<MemoryType>(&json).unwrap(), t);
        let decay = t.default_decay().unwrap();
        assert_eq!(decay.strategy, Decay::none().strategy);
        assert_eq!(t.default_epistemic(), Epistemic::Observation);
        assert_eq!(
            format!("{:?}", default_decay(t, t.default_epistemic())),
            format!("{:?}", t.default_decay())
        );
    }

    #[test]
    fn known_types_stay_known_and_strict_parsing_stays_strict() {
        for t in MemoryType::KNOWN {
            assert_eq!(MemoryType::from_stored(t.as_str()), Some(t));
            assert_eq!(MemoryType::known(t.as_str()), Some(t));
            assert_eq!(
                serde_json::to_string(&t).unwrap(),
                format!("\"{}\"", t.as_str())
            );
        }
        assert_eq!(MemoryType::known("ritual"), None);
        assert!(
            UnknownType::intern("decision").is_none(),
            "a known name is not Other"
        );
    }

    #[test]
    fn only_type_like_names_become_other() {
        for bad in ["", "Handoff", "two words", "9lives", "a/b", &"x".repeat(33)] {
            assert!(MemoryType::from_stored(bad).is_none(), "{bad:?}");
            assert!(serde_json::from_str::<MemoryType>(&format!("{bad:?}")).is_err());
        }
        assert!(MemoryType::from_stored("work-note_2").is_some());
    }

    #[test]
    fn interning_stops_at_the_limit() {
        let mut taken = 0;
        for i in 0..UnknownType::MAX_NAMES + 5 {
            if UnknownType::intern(&format!("limit-{i}")).is_some() {
                taken += 1;
            }
        }
        assert!(taken <= UnknownType::MAX_NAMES);
        assert!(UnknownType::intern("limit-overflow").is_none());
        // A name already interned still resolves.
        assert!(UnknownType::intern("limit-0").is_some());
    }

    #[test]
    fn as_str_is_the_lowercased_debug_name() {
        use crate::ProvenanceSource;
        for t in [
            MemoryType::Decision,
            MemoryType::Convention,
            MemoryType::Hazard,
            MemoryType::Context,
            MemoryType::Intent,
            MemoryType::Relationship,
            MemoryType::Debug,
            MemoryType::Preference,
        ] {
            assert_eq!(t.as_str(), format!("{t:?}").to_lowercase());
        }
        for s in [Status::Active, Status::NeedsReview, Status::Challenged] {
            assert_eq!(s.as_str(), format!("{s:?}").to_lowercase());
        }
        for v in [Visibility::Shared, Visibility::Personal] {
            assert_eq!(v.as_str(), format!("{v:?}").to_lowercase());
        }
        for p in [
            ProvenanceSource::Human,
            ProvenanceSource::Agent,
            ProvenanceSource::Inferred,
            ProvenanceSource::Imported,
        ] {
            assert_eq!(p.as_str(), format!("{p:?}").to_lowercase());
        }
    }

    use super::*;
    use crate::DecayStrategy;

    #[test]
    fn test_memory_new_defaults() {
        let memory = Memory::new(
            MemoryType::Decision,
            "Test summary",
            "Test content",
            Provenance::human(),
        );

        assert_eq!(memory.criticality, 0.5);
        assert_eq!(memory.confidence, 0.8);
        assert_eq!(memory.physical, vec!["/".to_string()]);
        assert_eq!(memory.status, Status::Active);
        assert_eq!(memory.visibility, Visibility::Shared);
        assert!(memory.tags.is_empty());
        assert!(memory.logical.is_empty());
        assert!(memory.supersedes.is_empty());
        assert!(memory.challenges.is_empty());
    }

    #[test]
    fn test_memory_type_default_decay() {
        assert_eq!(
            MemoryType::Decision.default_decay().unwrap().strategy,
            DecayStrategy::None
        );
        assert_eq!(
            MemoryType::Convention.default_decay().unwrap().strategy,
            DecayStrategy::None
        );
        assert_eq!(
            MemoryType::Context.default_decay().unwrap().strategy,
            DecayStrategy::None
        );
        assert_eq!(
            MemoryType::Relationship.default_decay().unwrap().strategy,
            DecayStrategy::None
        );
        assert_eq!(
            MemoryType::Preference.default_decay().unwrap().strategy,
            DecayStrategy::None
        );

        let hazard_decay = MemoryType::Hazard.default_decay().unwrap();
        assert_eq!(hazard_decay.strategy, DecayStrategy::None);
        assert_eq!(hazard_decay.floor, 0.5);

        let intent_decay = MemoryType::Intent.default_decay().unwrap();
        assert_eq!(intent_decay.strategy, DecayStrategy::Exponential);
        assert_eq!(intent_decay.half_life, Some(Duration::days(14)));

        let debug_decay = MemoryType::Debug.default_decay().unwrap();
        assert_eq!(debug_decay.strategy, DecayStrategy::Exponential);
        assert_eq!(debug_decay.half_life, Some(Duration::days(30)));
    }

    #[test]
    fn test_memory_add_challenge() {
        let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        let original_updated = memory.updated_at;

        std::thread::sleep(std::time::Duration::from_millis(10));
        let challenge = Challenge::new("Evidence of contradiction");
        memory.add_challenge(challenge);

        assert_eq!(memory.challenges.len(), 1);
        assert_eq!(memory.status, Status::Challenged);
        assert!(memory.updated_at > original_updated);
    }

    #[test]
    fn test_memory_is_expired_none() {
        let memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());

        assert!(!memory.is_expired());
    }

    #[test]
    fn test_memory_is_expired_future() {
        let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        memory.expires_at = Some(Utc::now() + Duration::days(1));

        assert!(!memory.is_expired());
    }

    #[test]
    fn test_memory_is_expired_past() {
        let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        memory.expires_at = Some(Utc::now() - Duration::days(1));

        assert!(memory.is_expired());
    }

    #[test]
    fn test_memory_is_active() {
        // Active and not expired
        let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        assert!(memory.is_active());

        // Challenged status
        memory.status = Status::Challenged;
        assert!(!memory.is_active());

        // Expired
        memory.status = Status::Active;
        memory.expires_at = Some(Utc::now() - Duration::days(1));
        assert!(!memory.is_active());
    }

    #[test]
    fn test_memory_update_apply_partial() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original summary",
            "Original content",
            Provenance::human(),
        );
        let original_content = memory.content.clone();
        let original_updated = memory.updated_at;

        std::thread::sleep(std::time::Duration::from_millis(10));
        let mut update = MemoryUpdate::new();
        update.summary = Some("New summary".to_string());
        update.apply_to(&mut memory);

        assert_eq!(memory.summary, "New summary");
        assert_eq!(memory.content, original_content);
        assert!(memory.updated_at > original_updated);
    }

    #[test]
    fn test_memory_update_apply_all_fields() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original",
            "Original",
            Provenance::human(),
        );

        let update = MemoryUpdate {
            type_: Some(MemoryType::Convention),
            epistemic: None,
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            clear_invalidated: false,
            summary: Some("New summary".to_string()),
            title: None,
            content: Some("New content".to_string()),
            details: Some("New details".to_string()),
            physical: Some(vec!["/src/main.rs".to_string()]),
            logical: Some(vec!["app.core".to_string()]),
            tags: Some(vec!["tag1".to_string()]),
            criticality: Some(0.9),
            decay: Some(Decay::exponential(Duration::days(7))),
            provenance: Some(Provenance::agent("test-agent")),
            confidence: Some(0.95),
            supersedes: Some(vec!["old-id".to_string()]),
            status: Some(Status::NeedsReview),
            challenges: None,
            visibility: Some(Visibility::Personal),
            audience: None,
            verified_at: Some(Utc::now()),
            expires_at: Some(Utc::now() + Duration::days(30)),
        };

        update.apply_to(&mut memory);

        assert_eq!(memory.type_, MemoryType::Convention);
        assert_eq!(memory.summary, "New summary");
        assert_eq!(memory.content, "New content");
        assert_eq!(memory.details, Some("New details".to_string()));
        assert_eq!(memory.physical, vec!["/src/main.rs".to_string()]);
        assert_eq!(memory.logical, vec!["app.core".to_string()]);
        assert_eq!(memory.tags, vec!["tag1".to_string()]);
        assert_eq!(memory.criticality, 0.9);
        assert_eq!(memory.confidence, 0.95);
        assert_eq!(memory.supersedes, vec!["old-id".to_string()]);
        assert_eq!(memory.status, Status::NeedsReview);
        assert_eq!(memory.visibility, Visibility::Personal);
        assert!(memory.expires_at.is_some());
    }

    #[test]
    fn test_memory_verified_at_default_is_none() {
        let memory = Memory::new(
            MemoryType::Decision,
            "Test summary",
            "Test content",
            Provenance::human(),
        );
        assert!(memory.verified_at.is_none());
    }

    #[test]
    fn test_memory_verified_at_serialization_roundtrip() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Test summary",
            "Test content",
            Provenance::human(),
        );
        let now = Utc::now();
        memory.verified_at = Some(now);

        let json = serde_json::to_string(&memory).unwrap();
        let deserialized: Memory = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.verified_at, Some(now));
        assert_eq!(deserialized.summary, "Test summary");
        assert_eq!(deserialized.content, "Test content");
    }

    #[test]
    fn test_memory_update_apply_challenges() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original",
            "Original",
            Provenance::human(),
        );
        assert!(memory.challenges.is_empty());

        let challenges = vec![
            Challenge::new("First evidence"),
            Challenge::new("Second evidence"),
        ];
        let mut update = MemoryUpdate::new();
        update.challenges = Some(challenges);
        update.status = Some(Status::Challenged);
        update.apply_to(&mut memory);

        assert_eq!(memory.challenges.len(), 2);
        assert_eq!(memory.challenges[0].evidence, "First evidence");
        assert_eq!(memory.challenges[1].evidence, "Second evidence");
        assert_eq!(memory.status, Status::Challenged);
    }

    #[test]
    fn test_memory_update_none_challenges_preserves_existing() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original",
            "Original",
            Provenance::human(),
        );
        memory.add_challenge(Challenge::new("Existing challenge"));

        let update = MemoryUpdate::new(); // all fields None
        update.apply_to(&mut memory);

        // challenges should be untouched
        assert_eq!(memory.challenges.len(), 1);
        assert_eq!(memory.challenges[0].evidence, "Existing challenge");
    }

    #[test]
    fn test_default_epistemic_mapping() {
        use crate::Epistemic;
        assert_eq!(MemoryType::Context.default_epistemic(), Epistemic::Fact);
        assert_eq!(MemoryType::Convention.default_epistemic(), Epistemic::Fact);
        assert_eq!(
            MemoryType::Relationship.default_epistemic(),
            Epistemic::Fact
        );
        // Hazard → Fact is deliberate (D3): preserves the never-forget
        // floor-0.5 decay via the diagonal rule.
        assert_eq!(MemoryType::Hazard.default_epistemic(), Epistemic::Fact);
        assert_eq!(
            MemoryType::Debug.default_epistemic(),
            Epistemic::Observation
        );
        assert_eq!(
            MemoryType::Decision.default_epistemic(),
            Epistemic::Decision
        );
        assert_eq!(MemoryType::Intent.default_epistemic(), Epistemic::Decision);
        assert_eq!(
            MemoryType::Preference.default_epistemic(),
            Epistemic::Decision
        );
    }

    #[test]
    fn test_default_decay_diagonal_invariant() {
        // For every type, the two-arg default with the type's own default
        // class must be byte-identical to the one-arg default — this is what
        // makes the epistemic migration a behavioral no-op.
        use crate::default_decay;
        for t in [
            MemoryType::Decision,
            MemoryType::Convention,
            MemoryType::Hazard,
            MemoryType::Context,
            MemoryType::Intent,
            MemoryType::Relationship,
            MemoryType::Debug,
            MemoryType::Preference,
        ] {
            let diagonal = default_decay(t, t.default_epistemic());
            let legacy = t.default_decay();
            match (diagonal, legacy) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.strategy, b.strategy, "strategy drift for {t:?}");
                    assert_eq!(a.half_life, b.half_life, "half_life drift for {t:?}");
                    assert_eq!(a.ttl, b.ttl, "ttl drift for {t:?}");
                    assert_eq!(a.floor, b.floor, "floor drift for {t:?}");
                }
                (None, None) => {}
                (a, b) => panic!("diagonal decay mismatch for {t:?}: {a:?} vs {b:?}"),
            }
        }
    }

    #[test]
    fn test_default_decay_off_diagonal() {
        use crate::{default_decay, Epistemic};

        // Convention (diagonal Fact) declared as Observation: staleness decay.
        let obs = default_decay(MemoryType::Convention, Epistemic::Observation).unwrap();
        assert_eq!(obs.strategy, DecayStrategy::Exponential);
        assert_eq!(obs.half_life, Some(Duration::days(90)));
        assert_eq!(obs.floor, 0.2);

        // Debug (diagonal Observation) declared as Fact: no decay.
        let fact = default_decay(MemoryType::Debug, Epistemic::Fact).unwrap();
        assert_eq!(fact.strategy, DecayStrategy::None);

        // Convention declared as Decision: falls back to the type default.
        let dec = default_decay(MemoryType::Convention, Epistemic::Decision).unwrap();
        assert_eq!(dec.strategy, DecayStrategy::None);
        // Debug declared as Decision keeps Debug's own exponential default.
        let dbg_dec = default_decay(MemoryType::Debug, Epistemic::Decision).unwrap();
        assert_eq!(dbg_dec.strategy, DecayStrategy::Exponential);
        assert_eq!(dbg_dec.half_life, Some(Duration::days(30)));
    }

    #[test]
    fn test_memory_new_epistemic_defaults() {
        for t in [
            MemoryType::Decision,
            MemoryType::Hazard,
            MemoryType::Debug,
            MemoryType::Convention,
        ] {
            let memory = Memory::new(t, "s", "c", Provenance::human());
            assert_eq!(memory.epistemic, t.default_epistemic());
            assert!(memory.valid_while.is_none());
            assert!(memory.valid_from.is_none());
            assert!(memory.invalidated_at.is_none());
            assert!(memory.superseded_by.is_none());
        }
    }

    #[test]
    fn test_memory_update_apply_epistemic_and_validity() {
        use crate::{Epistemic, Generality, Validity};
        let mut memory = Memory::new(MemoryType::Convention, "s", "c", Provenance::human());
        assert_eq!(memory.epistemic, Epistemic::Fact);

        // Set class + validity
        let mut update = MemoryUpdate::new();
        update.epistemic = Some(Epistemic::Decision);
        update.valid_while = Some(Validity {
            premise: Some("while rate limits exist".into()),
            origin_task: Some("demo".into()),
            generality: Generality::Task,
            ..Default::default()
        });
        update.apply_to(&mut memory);
        assert_eq!(memory.epistemic, Epistemic::Decision);
        let vw = memory.valid_while.as_ref().unwrap();
        assert_eq!(vw.origin_task.as_deref(), Some("demo"));
        assert_eq!(vw.generality, Generality::Task);

        // All-empty Validity clears the field
        let mut clear = MemoryUpdate::new();
        clear.valid_while = Some(Validity::default());
        clear.apply_to(&mut memory);
        assert!(memory.valid_while.is_none());

        // None preserves
        let noop = MemoryUpdate::new();
        noop.apply_to(&mut memory);
        assert_eq!(memory.epistemic, Epistemic::Decision);
    }

    #[test]
    fn test_memory_update_invalidate_and_reopen() {
        let mut memory = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
        let ts = Utc::now() - Duration::hours(1);

        let mut invalidate = MemoryUpdate::new();
        invalidate.invalidated_at = Some(ts);
        invalidate.superseded_by = Some("winner-id".to_string());
        invalidate.apply_to(&mut memory);
        assert!(memory.is_invalidated());
        assert_eq!(memory.superseded_by.as_deref(), Some("winner-id"));

        // Reopening clears both fields
        let mut reopen = MemoryUpdate::new();
        reopen.clear_invalidated = true;
        reopen.apply_to(&mut memory);
        assert!(!memory.is_invalidated());
        assert!(memory.invalidated_at.is_none());
        assert!(memory.superseded_by.is_none());
    }

    #[test]
    fn test_is_active_invalidated() {
        let mut memory = Memory::new(MemoryType::Decision, "s", "c", Provenance::human());
        assert!(memory.is_active());

        // Past invalidation ⇒ inactive
        memory.invalidated_at = Some(Utc::now() - Duration::days(1));
        assert!(memory.is_invalidated());
        assert!(!memory.is_active());

        // Future-dated invalidation (scheduled) ⇒ still active now
        memory.invalidated_at = Some(Utc::now() + Duration::days(1));
        assert!(!memory.is_invalidated());
        assert!(memory.is_active());

        // None ⇒ unchanged behavior
        memory.invalidated_at = None;
        assert!(memory.is_active());
    }

    #[test]
    fn test_link_source_session_dedupes_and_preserves_order() {
        let mut memory = Memory::new(MemoryType::Debug, "s", "c", Provenance::human());
        assert!(memory.source_sessions.is_empty());

        assert!(memory.link_source_session("sess-a"));
        // Re-marking the same pair is routine (`harvest mark` re-run to fix a
        // note) and must not inflate the citation.
        assert!(!memory.link_source_session("sess-a"));
        assert!(memory.link_source_session("sess-b"));
        assert_eq!(
            memory.source_sessions,
            vec!["sess-a".to_string(), "sess-b".to_string()]
        );
    }

    /// An empty citation list must not serialize a key: that is what keeps a
    /// memory written by this version byte-identical to one written before the
    /// field existed, and what makes the pre-0.7.0 file parse without it.
    #[test]
    fn test_source_sessions_serde_is_absent_when_empty() {
        let mut memory = Memory::new(MemoryType::Debug, "s", "c", Provenance::human());
        let json = serde_json::to_string(&memory).unwrap();
        assert!(!json.contains("source_sessions"), "{json}");
        let back: Memory = serde_json::from_str(&json).unwrap();
        assert!(back.source_sessions.is_empty());

        memory.source_sessions = vec!["sess-a".to_string()];
        let json = serde_json::to_string(&memory).unwrap();
        let back: Memory = serde_json::from_str(&json).unwrap();
        assert_eq!(back.source_sessions, vec!["sess-a".to_string()]);
    }

    #[test]
    fn test_memory_new_title_is_none() {
        let memory = Memory::new(
            MemoryType::Decision,
            "Test summary",
            "Test content",
            Provenance::human(),
        );
        assert_eq!(memory.title, None);
    }

    #[test]
    fn test_memory_update_apply_title() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original",
            "Original",
            Provenance::human(),
        );
        assert_eq!(memory.title, None);

        let mut update = MemoryUpdate::new();
        update.title = Some("My Title".to_string());
        update.apply_to(&mut memory);

        assert_eq!(memory.title, Some("My Title".to_string()));
    }

    #[test]
    fn test_memory_update_none_title_preserves_existing() {
        let mut memory = Memory::new(
            MemoryType::Decision,
            "Original",
            "Original",
            Provenance::human(),
        );
        memory.title = Some("Existing Title".to_string());

        let update = MemoryUpdate::new(); // all fields None
        update.apply_to(&mut memory);

        assert_eq!(memory.title, Some("Existing Title".to_string()));
    }
}
