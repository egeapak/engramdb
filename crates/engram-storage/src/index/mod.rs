//! The backend-neutral rows of the store's index tables: memories (here),
//! edges and conversations (submodules).
//!
//! These are the types the rest of the crate, and the crates above it, read
//! and write the memories index with. They name no storage-engine type; the
//! LanceDB backend (`crate::backend::lance::memories`) converts them to and
//! from its tables.

pub mod conversations;
pub(crate) mod decode;
pub mod edges;

use std::sync::Arc;

use chrono::{DateTime, Utc};
use engram_types::KeywordStems;
use engram_types::{
    Decay, Epistemic, Generality, Memory, MemoryType, ProvenanceSource, Status, Visibility,
};
use serde::{Deserialize, Serialize};

/// Full metadata entry stored in LanceDB (all 28 columns).
///
/// Used only for writing to LanceDB. For reads, prefer the narrower
/// [`IndexSummary`], [`IndexFilterable`] or [`IndexDigest`] projections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexEntry {
    pub id: String,
    #[serde(rename = "type")]
    pub type_: MemoryType,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physical: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logical: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub criticality: f64,
    pub confidence: f64,
    pub provenance_source: ProvenanceSource,
    pub status: Status,
    pub visibility: Visibility,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
    /// Decay configuration (JSON-encoded in the index). Lets the no-query Rank
    /// path score from the projection without reading the `.md` file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decay: Option<Decay>,
    /// Whether this memory currently has embedding chunks. Maintained on
    /// chunk write/delete and rebuilt on reindex; mirrors chunk-table presence
    /// so a semantic query can read it from the memories projection.
    #[serde(default)]
    pub has_embedding: bool,
    // Added in schema v0.3.0 (epistemic memory classes). `watch_paths` is the
    // index name for `valid_while.invalidated_by` — renamed to avoid confusion
    // with the `invalidated_at` timestamp.
    #[serde(default)]
    pub epistemic: Epistemic,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub generality: Generality,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_task: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub invalidated_at: Option<DateTime<Utc>>,
    /// Stemmed keyword index (schema v0.5.0), computed once here rather than
    /// per query. `#[serde(skip)]` because this is derived data: the `.md`
    /// file stays the source of truth, and a reindex regenerates it.
    #[serde(skip)]
    pub keyword_stems: KeywordStems,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_paths: Vec<String>,
    // Added in schema v0.4.0 (multi-project memories). JSON of
    // `Option<Vec<String>>`, null when None. Restricts which projects/groups a
    // group- or everyone-store memory surfaces for; ignored (positionally
    // scoped) in an ordinary single-project store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<Vec<String>>,
    // Added in schema v0.7.0 (harvest provenance). JSON array of the Claude
    // Code session ids this memory was extracted from. Indexed rather than only
    // stored in the `.md` file so the eviction pass can answer "is this
    // transcript copy still cited?" with one column scan instead of parsing
    // every memory on the machine.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_sessions: Vec<String>,
    // Added in schema v0.8.0 (index currency). The identity of the `.md` bytes
    // this row was derived from: SHA-256 of the line-ending-normalized content,
    // plus the raw on-disk length.
    //
    // `None` means *unknown*, never *current* — a row written before 0.8.0, or
    // by a path with no file behind it. Every currency check compares against
    // `Some(..)`, so unknown falls through to "must rebuild" by construction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_sha256: Option<String>,
    /// Raw on-disk byte length, comparable directly with
    /// `std::fs::Metadata::len` so a staleness check can screen candidates
    /// without reading anything. See [`crate::digest::FileDigest`] for why this
    /// is raw while the hash beside it is normalized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_len: Option<u64>,
}

/// One memory's evidence link (schema v0.7.0): the sessions it was extracted
/// from.
///
/// Its own narrow projection rather than a field on [`IndexForFiltering`]:
/// nothing on the query path reads it, and widening the hot projection to
/// serve a maintenance scan would cost every query a column it never uses.
#[derive(Debug, Clone)]
pub struct SourceSessionLink {
    pub memory_id: String,
    pub sessions: Vec<String>,
}

/// Lightweight metadata for aggregation/stats queries (7 columns).
///
/// Omits summary, physical, tags, confidence, provenance_source, visibility,
/// and updated_at — the fields rarely needed for counting and scope collection.
#[derive(Debug, Clone)]
pub struct IndexSummary {
    pub id: String,
    pub type_: MemoryType,
    pub status: Status,
    pub logical: Vec<String>,
    pub criticality: f64,
    pub created_at: DateTime<Utc>,
    pub expires_at: Option<DateTime<Utc>>,
}

/// Projection for index-level filtering (18 columns).
///
/// Contains the fields that [`apply_index_filters`] reads plus `id` for
/// tracking, `expires_at`/`invalidated_at` for pre-filtering dead entries
/// before any disk I/O, and the scoring/hook fields noted below.
#[derive(Debug, Clone)]
pub struct IndexForFiltering {
    pub id: String,
    pub type_: MemoryType,
    pub physical: Vec<String>,
    pub logical: Vec<String>,
    pub tags: Vec<String>,
    pub criticality: f64,
    pub expires_at: Option<DateTime<Utc>>,
    // R2/R3 scoring-from-projection fields (schema v0.2.0). Together with the
    // fields above these are exactly what `composite_score` reads, so the
    // no-query Rank path can score without loading the `.md` file.
    pub decay: engram_types::CompactDecay,
    pub created_at: DateTime<Utc>,
    pub provenance_source: ProvenanceSource,
    pub status: Status,
    pub has_embedding: bool,
    // Schema v0.3.0 epistemic fields. `epistemic`/`verified_at` feed
    // `ScoreTarget`; `invalidated_at` feeds the default-exclusion predicate;
    // `generality`/`origin_task` gate hook injection; `watch_paths` is
    // glob-matched by the PostToolUse hook — all without loading `.md` files.
    pub epistemic: Epistemic,
    pub verified_at: Option<DateTime<Utc>>,
    pub generality: Generality,
    pub origin_task: Option<String>,
    pub invalidated_at: Option<DateTime<Utc>>,
    pub watch_paths: Vec<String>,
    /// Multi-project audience (schema v0.4.0). `None` ⇒ visible to the whole
    /// store's group; `Some(list)` ⇒ only surfaces for a project/group whose id
    /// is in the list. Read here so the multi-store fan-in can filter group- and
    /// everyone-store candidates in Rust without loading the `.md` file.
    pub audience: Option<Vec<String>>,
    /// Precomputed keyword stems (schema v0.5.0). `None` when the row predates
    /// the column or the value failed to parse, in which case the caller
    /// recomputes from the loaded memory — correctness never depends on the
    /// cache being present.
    ///
    /// Shared, so a row cloned out of [`crate::row_cache`] does not copy the
    /// stems map.
    pub keyword_stems: Option<Arc<KeywordStems>>,
}

/// One row of [`crate::MemoryStore::list_watched`].
#[derive(Debug, Clone, PartialEq)]
pub struct WatchedEntry {
    pub id: String,
    pub watch_paths: Vec<String>,
    pub invalidated_at: Option<DateTime<Utc>>,
}

/// Which columns a filtering scan projects.
///
/// `keyword_stems` is the one large column of the projection (a JSON object
/// per row, parsed per row), and only a text query reads it. Every other
/// caller asks for [`Self::NoStems`]; the rows then carry
/// `keyword_stems: None`, the documented "no cache" value, so a text query
/// handed one would still answer correctly by recomputing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterProjection {
    /// Every filtering column.
    Full,
    /// Every filtering column but `keyword_stems`.
    NoStems,
}

/// Filterable/displayable entry (15 columns).
///
/// Contains every field needed for filtering, sorting, and display.
/// Omits only `provenance_source` and `confidence` which no caller reads
/// after listing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexFilterable {
    pub id: String,
    #[serde(rename = "type")]
    pub type_: MemoryType,
    /// Epistemic class (schema v0.3.0). Always serialized — §5.4 requires
    /// json/MCP list output to include it — and rendered as an off-diagonal
    /// `[fact]`-style tag in pretty output.
    #[serde(default)]
    pub epistemic: Epistemic,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physical: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logical: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub criticality: f64,
    pub status: Status,
    pub visibility: Visibility,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<DateTime<Utc>>,
    /// Valid-time start (schema v0.3.0); `None` ⇒ `created_at`. Carried in
    /// the displayable projection for output tagging and time-travel filters.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub valid_from: Option<DateTime<Utc>>,
    /// Valid-time end (schema v0.3.0). Carried so `list` can exclude closed
    /// windows by default and tag them `[invalidated <date>]` when included
    /// (§5.4) without loading files.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub invalidated_at: Option<DateTime<Utc>>,
}

impl IndexEntry {
    /// Build the row for a memory that is backed by a file on disk, recording
    /// the identity of the bytes it was derived from.
    ///
    /// **This is the production constructor.** It takes the digest rather than
    /// defaulting it because the alternative — an infallible `From<&Memory>` —
    /// is exactly the shape that made `has_embedding` fragile: a field no
    /// constructor can know, defaulted to a plausible value, and patched by hand
    /// at every call site. A new write path that forgets the digest would
    /// silently disable drift detection for those rows; requiring it here makes
    /// the compiler ask the question.
    pub fn for_file(memory: &Memory, digest: &crate::digest::FileDigest) -> Self {
        Self {
            content_sha256: Some(digest.sha256.clone()),
            content_len: Some(digest.len),
            ..Self::without_digest(memory)
        }
    }

    /// Build the row without a content identity, for memories with no file
    /// behind them.
    ///
    /// Only benchmarks and fixtures should need this: a row built here is
    /// permanently invisible to drift detection, because `None` reads as
    /// *unknown*. Production write paths use [`Self::for_file`].
    #[doc(hidden)]
    pub fn without_digest(memory: &Memory) -> Self {
        Self {
            content_sha256: None,
            content_len: None,
            id: memory.id.clone(),
            type_: memory.type_,
            summary: memory.summary.clone(),
            physical: memory.physical.clone(),
            logical: memory.logical.clone(),
            tags: memory.tags.clone(),
            criticality: memory.criticality,
            confidence: memory.confidence,
            provenance_source: memory.provenance.source,
            status: memory.status,
            visibility: memory.visibility,
            created_at: memory.created_at,
            updated_at: memory.updated_at,
            expires_at: memory.expires_at,
            decay: memory.decay.clone(),
            // Chunks are written separately (and asynchronously), so a
            // from-Memory entry can't know embedding state. The write
            // orchestration sets this: `create`/`update` via a chunk-presence
            // check, `upsert_chunks`/`delete_chunks` via a targeted update, and
            // reindex from the chunk-id set. Defaults to false (no chunks yet).
            has_embedding: false,
            // Precomputed on the write path so the query path never re-derives
            // it. Correctness depends on this being byte-identical to what the
            // scorer would compute, which is why the normalizer lives in
            // `engram-types` — one implementation, shared by both layers.
            keyword_stems: KeywordStems::compute(&memory.summary, &memory.tags, &memory.content),
            epistemic: memory.epistemic,
            verified_at: memory.verified_at,
            generality: memory
                .valid_while
                .as_ref()
                .map(|v| v.generality)
                .unwrap_or_default(),
            origin_task: memory
                .valid_while
                .as_ref()
                .and_then(|v| v.origin_task.clone()),
            valid_from: memory.valid_from,
            invalidated_at: memory.invalidated_at,
            watch_paths: memory
                .valid_while
                .as_ref()
                .map(|v| v.invalidated_by.clone())
                .unwrap_or_default(),
            audience: memory.audience.clone(),
            source_sessions: memory.source_sessions.clone(),
        }
    }
}

/// One memory's chunk write: its id, its vectors, and the identity of the text
/// those vectors were computed from (`None` = unknown ⇒ must re-embed).
///
/// The digest travels in the same tuple as the vectors because it is written in
/// the same `RecordBatch` — that adjacency is what makes it impossible for a
/// row's digest to describe a different snapshot than the vectors beside it.
pub type ChunkWrite = (String, Vec<Vec<f32>>, Option<String>);

/// A [`ChunkWrite`] plus the `updated_at` its vectors were computed from, which
/// the freshness guard re-checks under the write lock before committing.
pub type GuardedChunkWrite = (String, DateTime<Utc>, Vec<Vec<f32>>, Option<String>);

/// One memory's index-currency digest (schema v0.8.0).
///
/// Its own narrow projection rather than fields on [`IndexForFiltering`]: this
/// is read by reindex, `doctor` and the staleness check, and never by a query —
/// so widening the hot projection to serve a maintenance scan would cost every
/// query two columns it does not use.
#[derive(Debug, Clone)]
pub struct IndexDigest {
    pub memory_id: String,
    pub content_sha256: Option<String>,
    pub content_len: Option<u64>,
    pub has_embedding: bool,
}

/// A vector search result with ID and similarity score.
#[derive(Debug, Clone)]
pub struct VectorMatch {
    /// Memory ID
    pub id: String,
    /// Cosine similarity score (higher is better)
    pub score: f64,
}

/// How fragmented a store's tables are, from [`crate::MemoryStore::fragmentation`].
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Fragmentation {
    /// Uncompacted ("small") fragments across the memories and chunks tables.
    ///
    /// This is the number that actually tracks query latency: every mutating
    /// commit appends a fragment, and a scan pays per fragment regardless of
    /// how few rows each holds. Row count barely matters by comparison — see
    /// `docs/contributors/query-latency-profile.md`.
    pub small_fragments: usize,
    /// Total fragments across both tables, for diagnostics.
    pub total_fragments: usize,
}

/// What `doctor` reports of an upgraded store's copy of its LanceDB data
/// into LMDB (`MemoryStore::storage_migration`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageMigration {
    /// Each table of the store's `lancedb/` folder, by name.
    pub tables: Vec<MigratedTable>,
}

/// One LanceDB table of an upgraded store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigratedTable {
    /// The table's name (`chunks`, `conversations`, `memory_events`, ...).
    /// `memories` and `edges` are rebuilt from the files, never copied.
    pub name: String,
    /// When it was last read with success; `None` when never.
    pub read_at: Option<DateTime<Utc>>,
    /// Whether its last read failed (it is read again once it changes, by
    /// `reindex`, and by an open an hour after the failure).
    pub failed: bool,
    /// Whether it changed since it was last read, or was never read: the
    /// next writable open reads it.
    pub changed: bool,
    /// Rows the first read copied.
    pub rows: u64,
    /// Rows later reads copied (an older process kept writing).
    pub again: u64,
    /// Why it was left unread on purpose (a vector width or an embedding
    /// model that does not match); `None` when it was not.
    pub skipped: Option<String>,
}

/// The disk space of one of a store's index files
/// ([`crate::MemoryStore::index_space`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSpace {
    /// Which file: `index`, `conversations` or `telemetry`.
    pub name: String,
    /// The file's size in bytes.
    pub file_bytes: u64,
    /// Bytes in pages the index keeps free for reuse.
    pub free_bytes: u64,
    /// Whether a quarter or more is free in a file worth compacting: the
    /// next writable open that finds no other process holding the file
    /// compacts it.
    pub compaction_due: bool,
}

/// Aggregate result of [`crate::MemoryStore::optimize`] across the memories and
/// chunks tables. All counters are zero when there was nothing to reclaim.
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexOptimizeStats {
    /// Fragments merged away by compaction.
    pub fragments_removed: usize,
    /// Data files removed by compaction (including deletion files).
    pub files_removed: usize,
    /// Bytes freed by pruning old dataset versions.
    pub bytes_removed: u64,
    /// Number of old dataset versions pruned.
    pub old_versions_removed: u64,
}
