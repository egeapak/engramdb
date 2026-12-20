//! Unified LanceDB index for metadata and vector storage.
//!
//! Stores memory metadata in a `memories` table and embedding vectors in a
//! separate `chunks` table (one row per text chunk per memory). At search
//! time the chunks table is queried and results are aggregated by memory_id
//! using max-score.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, RecordBatch,
    RecordBatchIterator, StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures_util::stream::StreamExt;
use lancedb::database::CreateTableMode;
use lancedb::expr::{col, is_in, lit};
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::table::OptimizeAction;
use lancedb::{connect, Connection, Table};

use chrono::{DateTime, Utc};
use engram_types::KeywordStems;
use engram_types::{
    Decay, Epistemic, Generality, Memory, MemoryType, ProvenanceSource, Status, Visibility,
};
use serde::{Deserialize, Serialize};

/// Minimum chunk-table row count before [`LanceIndex::optimize`] will
/// opportunistically build an ANN (IVF) vector index.
///
/// An IVF index makes vector search APPROXIMATE (recall < 100%), which would
/// change result ordering that the test suite and the NLI/contradiction flow
/// assert exactly. LanceDB automatically falls back to EXACT flat KNN whenever
/// no index exists, so gating creation behind this deliberately high threshold
/// keeps every small/normal store — hundreds to low-thousands of chunks — on
/// unchanged, 100%-recall exact search. The index is a large-scale scaling
/// win only; it never touches the row counts real projects or tests operate at.
pub const VECTOR_INDEX_MIN_ROWS: usize = 8192;

/// Minimum rows before an IVF index can be trained at all. IVF k-means needs a
/// population to cluster into partitions; below this [`LanceIndex::create_vector_index`]
/// is a graceful no-op (the store keeps using exact flat search).
const IVF_TRAINING_MIN_ROWS: usize = 256;

/// At/above this row count [`LanceIndex::create_vector_index`] builds an IVF-PQ
/// index (product quantization → compressed vectors, the memory win at scale).
/// Between [`IVF_TRAINING_MIN_ROWS`] and this, PQ codebook training has too few
/// samples to be reliable, so it falls back to IVF-Flat (raw vectors, highest
/// recall) — the "fall back to IvfFlat if PQ needs more rows than practical"
/// case.
const IVF_PQ_MIN_ROWS: usize = 4096;

/// `nprobes` for indexed vector search: how many IVF partitions to probe.
/// Higher = higher recall at more cost. Chosen generously — for the partition
/// counts a typical EngramDB store reaches (num_partitions ≈ sqrt(rows), so a
/// few tens up to a few hundred) this probes most/all partitions, keeping
/// recall near-exact. Correctness dominates raw speed here: an index must never
/// silently drop the true nearest neighbor. Harmless when no index exists —
/// LanceDB ignores it for flat KNN.
const VECTOR_SEARCH_NPROBES: usize = 48;

/// `refine_factor` for indexed vector search: after the IVF/PQ shortlist,
/// re-rank the top `refine_factor * limit` candidates using the ORIGINAL
/// (un-quantized) vectors before returning. This restores the recall an IVF-PQ
/// index would otherwise lose to quantization. Harmless for IVF-Flat / flat KNN
/// (their stored vectors are already exact).
const VECTOR_SEARCH_REFINE_FACTOR: u32 = 4;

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

/// One row of [`LanceIndex::list_watched`].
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

/// Which LanceDB scalar index to build for a column in
/// [`LanceIndex::SCALAR_INDEX_PLAN`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarIndexKind {
    /// Low-cardinality string enums matched with `IN (...)` / `=`.
    Bitmap,
    /// Ordered columns matched with range comparisons (`>=`, `>`).
    BTree,
}

/// How fragmented a store's tables are, from [`LanceIndex::fragmentation`].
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

/// Aggregate result of [`LanceIndex::optimize`] across the memories and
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

/// Unified LanceDB wrapper for metadata and vector storage.
///
/// Stores memory index entries in a `memories` table and embedding vectors
/// in a separate `chunks` table. Vector search queries the chunks table and
/// aggregates results by memory_id using max-score.
#[derive(Clone)]
pub struct LanceIndex {
    connection: Arc<Connection>,
    table_name: String,
    chunks_table_name: String,
    dimensions: usize,
    /// Whether the `memories` table lacked a column of
    /// [`Self::memories_schema`] when [`Self::new`] opened it. Read from the
    /// table handle the open already holds, so it costs no extra I/O; see
    /// [`Self::memories_schema_was_behind`].
    memories_schema_behind: bool,
}

/// Create `name` only when it does not exist.
///
/// "Does not exist" is `lancedb::Error::TableNotFound` and nothing else. This
/// used to create on **any** open error, so a transient failure (a reader
/// racing a writer, an I/O error) answered with an attempt to create an empty
/// table over a live one. Any other open error propagates. A create that
/// loses a race to another process re-opens what the winner made.
async fn ensure_named_table(
    connection: &Connection,
    name: &str,
    schema: Arc<Schema>,
) -> Result<Option<Table>> {
    match connection.open_table(name).execute().await {
        Ok(table) => return Ok(Some(table)),
        Err(lancedb::Error::TableNotFound { .. }) => {}
        Err(e) => {
            return Err(e).with_context(|| format!("Failed to open LanceDB {name} table"));
        }
    }
    match connection.create_empty_table(name, schema).execute().await {
        Ok(_) => Ok(None),
        Err(create_err) => match connection.open_table(name).execute().await {
            Ok(table) => Ok(Some(table)),
            Err(_) => {
                Err(create_err).with_context(|| format!("Failed to create LanceDB {name} table"))
            }
        },
    }
}

/// Name of the memories table (a `<name>.lance` directory under the
/// LanceDB directory).
pub const MEMORIES_TABLE: &str = "memories";

impl LanceIndex {
    /// Create or open a LanceIndex at the given path.
    pub async fn new(db_path: &Path, dimensions: usize) -> Result<Self> {
        let db_path_str = db_path
            .to_str()
            .context("Invalid database path (not valid UTF-8)")?;

        let connection = connect(db_path_str)
            .execute()
            .await
            .context("Failed to connect to LanceDB")?;

        let connection = Arc::new(connection);
        let mut store = Self {
            connection,
            table_name: MEMORIES_TABLE.to_string(),
            chunks_table_name: "chunks".to_string(),
            dimensions,
            memories_schema_behind: false,
        };

        if let Some(table) = store.ensure_table_exists().await? {
            // The handle's dataset is already loaded: no further read.
            store.memories_schema_behind = match table.schema().await {
                Ok(live) => store.lacks_memories_columns(&live),
                Err(_) => false,
            };
        }
        store.ensure_chunks_table_exists().await?;
        Ok(store)
    }

    /// Open an index that already exists, creating nothing.
    ///
    /// [`Self::new`] creates the `memories` and `chunks` tables when they are
    /// missing, which is right for every writer and wrong for a read-only
    /// consumer (the dashboard): looking at a store must leave it exactly as
    /// it was. Returns `Ok(None)` when `db_path` is not a directory or has no
    /// `memories` table — "not indexed on this machine", which the caller
    /// reports instead of repairing. A missing `chunks` table is tolerated:
    /// only vector reads need it, and they fail on their own.
    pub async fn open_existing(db_path: &Path, dimensions: usize) -> Result<Option<Self>> {
        if !db_path.is_dir() {
            return Ok(None);
        }
        let db_path_str = db_path
            .to_str()
            .context("Invalid database path (not valid UTF-8)")?;
        let connection = connect(db_path_str)
            .execute()
            .await
            .context("Failed to connect to LanceDB")?;
        let store = Self {
            connection: Arc::new(connection),
            table_name: MEMORIES_TABLE.to_string(),
            chunks_table_name: "chunks".to_string(),
            dimensions,
            memories_schema_behind: false,
        };
        if store.open_table().await.is_err() {
            return Ok(None);
        }
        Ok(Some(store))
    }

    /// The underlying connection, for the tables this struct does not own
    /// (`edge_index`'s `edges`), so they share one connection and one
    /// `lancedb/` directory with `memories` and `chunks`.
    pub(crate) fn connection(&self) -> &Connection {
        &self.connection
    }

    /// Arrow schema for the memories table (metadata only, no vector).
    fn memories_schema(&self) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("summary", DataType::Utf8, false),
            Field::new("type", DataType::Utf8, false),
            Field::new("status", DataType::Utf8, false),
            Field::new("provenance_source", DataType::Utf8, false),
            Field::new("visibility", DataType::Utf8, false),
            Field::new("criticality", DataType::Float64, false),
            Field::new("confidence", DataType::Float64, false),
            Field::new("physical", DataType::Utf8, false),
            Field::new("logical", DataType::Utf8, false),
            Field::new("tags", DataType::Utf8, false),
            Field::new("created_at", DataType::Utf8, false),
            Field::new("updated_at", DataType::Utf8, false),
            Field::new("expires_at", DataType::Utf8, true),
            // Added in schema v0.2.0 (R2/R3). `decay` is the JSON of
            // `Option<Decay>` (null when None) — the last scoring input not
            // previously in the index, letting the no-query Rank path score
            // straight from the projection. `has_embedding` mirrors chunk-table
            // presence so a semantic query needn't scan the chunks table.
            Field::new("decay", DataType::Utf8, true),
            Field::new("has_embedding", DataType::Boolean, false),
            // Schema v0.5.0: JSON-encoded `KeywordStems`. Nullable so a row
            // written before the column reads as absent rather than failing.
            Field::new("keyword_stems", DataType::Utf8, true),
            // Added in schema v0.3.0 (epistemic memory classes). Enum-valued
            // columns store the lowercase serde names; `watch_paths` follows
            // the existing multi-value convention (`physical`/`tags`):
            // serde_json-encoded Utf8, glob-matched in Rust — never in SQL.
            Field::new("epistemic", DataType::Utf8, false),
            Field::new("verified_at", DataType::Utf8, true),
            Field::new("generality", DataType::Utf8, false),
            Field::new("origin_task", DataType::Utf8, true),
            Field::new("valid_from", DataType::Utf8, true),
            Field::new("invalidated_at", DataType::Utf8, true),
            Field::new("watch_paths", DataType::Utf8, false),
            // Added in schema v0.4.0 (multi-project memories). Nullable JSON of
            // `Option<Vec<String>>` — null when the memory has no audience
            // restriction — following the `decay` nullable-Utf8 convention.
            Field::new("audience", DataType::Utf8, true),
            // Added in schema v0.7.0 (harvest provenance). Non-null JSON array
            // — an empty list is the overwhelmingly common value and it means
            // exactly "pins nothing", so it follows the `watch_paths`
            // convention rather than `audience`'s nullable one.
            Field::new("source_sessions", DataType::Utf8, false),
            // Added in schema v0.8.0 (index currency). The identity of the
            // `.md` bytes this row was derived from. Nullable because null
            // means *unknown* — a pre-0.8.0 row, or one written with no file
            // behind it — which every check reads as "must rebuild".
            //
            // `content_len` is UInt64, matching this codebase's rule that an
            // unsigned quantity gets an unsigned Arrow type (`chunk_index`,
            // `user_turns`, `indexed_chars`); there is no Int64 column
            // anywhere, and adding one would introduce the first `as i64` /
            // `as u64` cast pair in the Arrow layer.
            Field::new("content_sha256", DataType::Utf8, true),
            Field::new("content_len", DataType::UInt64, true),
        ]))
    }

    /// Arrow schema for the chunks table (embedding vectors per chunk).
    fn chunks_schema(&self) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("memory_id", DataType::Utf8, false),
            Field::new("chunk_index", DataType::UInt32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    self.dimensions as i32,
                ),
                false,
            ),
            // Added in schema v0.8.0 (index currency). Identity of the text
            // these vectors were computed from, salted with the embedding
            // model, dimensions, composition and chunk size — see
            // `retrieval::engine::embed_digest`.
            //
            // It lives HERE rather than on the memories row for a reason the
            // memories table cannot satisfy: that table is rebuilt from the
            // `.md` files by every schema migration and every `reindex`, and a
            // `.md` file cannot know what text produced its vectors. On the
            // chunks table the value survives by construction, and it is
            // written in the SAME `RecordBatch` as the vectors it describes, so
            // it can never end up describing a different snapshot.
            //
            // Nullable: null means *unknown* (a pre-0.8.0 row, or vectors
            // relocated rather than embedded), which every check reads as
            // "must re-embed".
            Field::new("embed_sha256", DataType::Utf8, true),
        ]))
    }

    /// Build the chunks-table `RecordBatch` for a set of already-validated
    /// `(memory_id, chunks, embed_sha256)` rows.
    ///
    /// **One builder for both write paths.** `upsert_chunks` and
    /// `upsert_chunks_batch` used to construct this independently, so a column
    /// added to [`Self::chunks_schema`] had to be remembered twice — and
    /// `RecordBatch::try_new` validates array count against the schema at
    /// *runtime*, so forgetting one fails every write through that path rather
    /// than failing the build. On the `create` path the symptom is silence:
    /// `embed_memory_with` errors, `spawn_ingest` only logs a warning, `create`
    /// reports success, and the memory is simply never embedded.
    fn chunks_batch<'a>(
        &self,
        rows: impl Iterator<Item = (&'a str, &'a [Vec<f32>], Option<&'a str>)>,
    ) -> Result<RecordBatch> {
        let mut memory_ids: Vec<&str> = Vec::new();
        let mut chunk_indices: Vec<u32> = Vec::new();
        let mut all_values: Vec<f32> = Vec::new();
        let mut digests: Vec<Option<&str>> = Vec::new();
        for (memory_id, chunks, digest) in rows {
            for (i, chunk) in chunks.iter().enumerate() {
                memory_ids.push(memory_id);
                chunk_indices.push(i as u32);
                all_values.extend_from_slice(chunk);
                // Denormalized across the memory's chunk rows: the digest
                // describes the memory's whole text, and every row of it is
                // written and deleted together.
                digests.push(digest);
            }
        }
        let schema = self.chunks_schema();
        let vector_array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            self.dimensions as i32,
            Arc::new(Float32Array::from(all_values)) as ArrayRef,
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(memory_ids)) as ArrayRef,
                Arc::new(UInt32Array::from(chunk_indices)) as ArrayRef,
                Arc::new(vector_array) as ArrayRef,
                Arc::new(StringArray::from(digests)) as ArrayRef,
            ],
        )
        .context("Failed to create chunks RecordBatch")?;
        debug_assert_eq!(
            batch.num_columns(),
            schema.fields().len(),
            "chunks_batch must supply exactly one array per chunks_schema() field"
        );
        Ok(batch)
    }

    async fn ensure_table_exists(&self) -> Result<Option<Table>> {
        ensure_named_table(&self.connection, &self.table_name, self.memories_schema()).await
    }

    async fn ensure_chunks_table_exists(&self) -> Result<()> {
        ensure_named_table(
            &self.connection,
            &self.chunks_table_name,
            self.chunks_schema(),
        )
        .await
        .map(|_| ())
    }

    /// Whether `live` lacks a column this binary writes to `memories`.
    fn lacks_memories_columns(&self, live: &Schema) -> bool {
        self.memories_schema()
            .fields()
            .iter()
            .any(|f| live.field_with_name(f.name()).is_err())
    }

    /// Whether the `memories` table lacked a column this binary writes when
    /// this handle was opened. The schema migration trusts `manifest.toml`'s
    /// stamp, and that file is committed while the table is per machine: a
    /// manifest pulled from a teammate who already migrated says "current"
    /// over a table that is not. This catches that case without a read.
    pub fn memories_schema_was_behind(&self) -> bool {
        self.memories_schema_behind
    }

    /// Re-read the `memories` table's columns now (one table open), for the
    /// re-check under the write lock.
    pub async fn memories_schema_is_behind(&self) -> Result<bool> {
        let table = match self.connection.open_table(&self.table_name).execute().await {
            Ok(table) => table,
            Err(lancedb::Error::TableNotFound { .. }) => return Ok(false),
            Err(e) => return Err(e).context("Failed to open LanceDB memories table"),
        };
        let live = table
            .schema()
            .await
            .context("Failed to read memories schema")?;
        Ok(self.lacks_memories_columns(&live))
    }

    async fn open_table(&self) -> Result<Table> {
        let table_name = self.table_name.clone();
        let connection = Arc::clone(&self.connection);

        connection
            .open_table(&table_name)
            .execute()
            .await
            .context("Failed to open LanceDB memories table")
    }

    async fn open_chunks_table(&self) -> Result<Table> {
        let table_name = self.chunks_table_name.clone();
        let connection = Arc::clone(&self.connection);

        connection
            .open_table(&table_name)
            .execute()
            .await
            .context("Failed to open LanceDB chunks table")
    }

    /// Upsert a metadata entry (no vector — vectors go in the chunks table).
    ///
    /// Uses `merge_insert` for atomic upsert — no gap where the entry is missing.
    pub async fn upsert(&self, entry: &IndexEntry) -> Result<()> {
        let batch = self.entry_to_batch(entry)?;
        let table = self.open_table().await?;

        let schema_ref = batch.schema();
        let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema_ref);
        let mut op = table.merge_insert(&["id"]);
        op.when_matched_update_all(None);
        op.when_not_matched_insert_all();
        op.execute(Box::new(batches))
            .await
            .context("Failed to upsert entry")?;
        Ok(())
    }

    /// Upsert a batch of entries in ONE `merge_insert` commit.
    ///
    /// LanceDB commits a new immutable dataset version per mutating call, so
    /// upserting N entries one-by-one (as reindex once did) costs N commit
    /// round-trips and creates N versions that `optimize` must then compact
    /// away. One batched call does one commit.
    pub async fn upsert_batch(&self, entries: &[IndexEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let batch = self.entries_to_batch(entries)?;
        let table = self.open_table().await?;

        let schema_ref = batch.schema();
        let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema_ref);
        let mut op = table.merge_insert(&["id"]);
        op.when_matched_update_all(None);
        op.when_not_matched_insert_all();
        op.execute(Box::new(batches))
            .await
            .context("Failed to upsert entry batch")?;
        Ok(())
    }

    /// Delete an entry by ID from the memories table.
    pub async fn delete(&self, id: &str) -> Result<()> {
        let table = self.open_table().await?;
        table
            .delete(&col("id").eq(lit(id)))
            .await
            .context("Failed to delete entry")?;
        Ok(())
    }

    /// Delete many entries from the memories table in one commit per 500 ids.
    ///
    /// Same bound and rationale as [`Self::delete_chunks_batch`]: an unbounded
    /// `IN (...)` is a single enormous predicate for the planner.
    pub async fn delete_batch(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let table = self.open_table().await?;
        const DELETE_BATCH_SIZE: usize = 500;
        for group in ids.chunks(DELETE_BATCH_SIZE) {
            let list = group.iter().map(lit).collect::<Vec<_>>();
            table
                .delete(&is_in(col("id"), list))
                .await
                .context("Failed to delete entry batch")?;
        }
        Ok(())
    }

    /// Return the number of entries in the memories table.
    ///
    /// Uses `count_rows` (O(table metadata)) rather than streaming a column —
    /// this backs `check_staleness`, which runs on every CLI `list`/`query`/
    /// `get`, so a full column scan here scaled every command with store size.
    pub async fn count(&self) -> Result<usize> {
        let table = self.open_table().await?;
        table
            .count_rows(None)
            .await
            .context("Failed to count LanceDB table rows")
    }

    /// Count rows and collect the distinct logical scopes in one
    /// single-column scan (`logical` only).
    ///
    /// Backs the per-mutation manifest-stats refresh, which needs exactly
    /// these two aggregates — deriving them from the 7-column summary
    /// projection made every create/update/delete pay a full-row scan.
    pub async fn count_and_logical_scopes(
        &self,
    ) -> Result<(usize, std::collections::HashSet<String>)> {
        #[cfg(test)]
        test_counters::STATS_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec!["logical".into()]))
            .execute()
            .await
            .context("Failed to query LanceDB table for logical scopes")?;

        let mut count = 0usize;
        let mut scopes = std::collections::HashSet::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            count += batch.num_rows();
            let logicals = batch
                .column_by_name("logical")
                .context("Missing 'logical' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'logical'")?;
            for i in 0..batch.num_rows() {
                let parsed: Vec<String> = serde_json::from_str(logicals.value(i))
                    .context("Failed to parse 'logical' JSON")?;
                scopes.extend(parsed);
            }
        }
        Ok((count, scopes))
    }

    /// Count rows grouped by memory type in one single-column scan
    /// (`type` only).
    ///
    /// Backs the cross-project `aggregate_stats` rollup, which needs exactly
    /// a total and a per-type histogram. Deriving those from the 7-column
    /// summary projection made every counted memory pay a `serde_json`
    /// parse of `logical` and two RFC3339 timestamp parses whose results
    /// were then dropped on the floor.
    pub async fn count_by_type(&self) -> Result<HashMap<MemoryType, usize>> {
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec!["type".into()]))
            .execute()
            .await
            .context("Failed to query LanceDB table for type counts")?;

        let mut counts: HashMap<MemoryType, usize> = HashMap::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            let types = batch
                .column_by_name("type")
                .context("Missing 'type' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'type'")?;
            for i in 0..batch.num_rows() {
                *counts
                    .entry(parse_memory_type(types.value(i))?)
                    .or_insert(0) += 1;
            }
        }
        Ok(counts)
    }

    /// List all memory IDs in the memories table.
    pub async fn list_ids(&self) -> Result<Vec<String>> {
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec!["id".into()]))
            .execute()
            .await
            .context("Failed to query LanceDB table for IDs")?;

        let mut ids = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            let id_col = batch
                .column_by_name("id")
                .context("Missing 'id' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'id'")?;
            for i in 0..batch.num_rows() {
                ids.push(id_col.value(i).to_string());
            }
        }
        Ok(ids)
    }

    /// Whether a row with exactly this id exists.
    ///
    /// An equality probe with `limit(1)`, for `create`: the prefix `LIKE`
    /// of [`Self::find_ids_by_prefix`] answers a wider question (and cannot
    /// use the id's scalar index the same way), and `create` only ever asks
    /// about one whole id.
    pub async fn id_exists(&self, id: &str) -> Result<bool> {
        #[cfg(test)]
        test_counters::ID_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let table = self.open_table().await?;
        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec!["id".into()]))
            .only_if_expr(col("id").eq(lit(id)))
            .limit(1)
            .execute()
            .await
            .context("Failed to query LanceDB table for an id")?;
        while let Some(batch_result) = stream.next().await {
            if batch_result.context("Failed to read batch")?.num_rows() > 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The memories table's current version (one per commit).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) async fn memories_version(&self) -> Result<u64> {
        let table = self.open_table().await?;
        table
            .version()
            .await
            .context("Failed to read table version")
    }

    /// Find IDs matching a given prefix via a LanceDB WHERE clause.
    ///
    /// Returns all matching IDs; callers handle 0/1/many disambiguation.
    pub async fn find_ids_by_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        #[cfg(test)]
        test_counters::ID_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let table = self.open_table().await?;
        // The pattern still escapes the LIKE metacharacters `%` and `_` —
        // that is pattern semantics (a literal `_` in a stem must not act as
        // a single-char wildcard), not quoting. Quoting is gone: `lit` carries
        // the pattern as a typed value, so no `'` doubling is needed or
        // possible to forget.
        let pattern = format!(
            "{}%",
            prefix
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_")
        );

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec!["id".into()]))
            .only_if_expr(col("id").like(lit(pattern)))
            .execute()
            .await
            .context("Failed to query LanceDB table for prefix match")?;

        let mut ids = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            let id_col = batch
                .column_by_name("id")
                .context("Missing 'id' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'id'")?;
            for i in 0..batch.num_rows() {
                ids.push(id_col.value(i).to_string());
            }
        }
        Ok(ids)
    }

    /// List every memory that cites at least one source session (2 columns).
    ///
    /// The pin scan. Memories with no evidence link — most of them — are
    /// dropped here rather than by the caller, so an eviction pass over a store
    /// that has never harvested anything costs one projection and returns
    /// nothing.
    pub async fn list_source_session_links(&self) -> Result<Vec<SourceSessionLink>> {
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "id".into(),
                "source_sessions".into(),
            ]))
            .execute()
            .await
            .context("Failed to query LanceDB table for source sessions")?;

        let mut links = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            let id_col = batch
                .column_by_name("id")
                .context("Missing 'id' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'id'")?;
            let src_col = batch
                .column_by_name("source_sessions")
                .context("Missing 'source_sessions' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'source_sessions'")?;
            for i in 0..batch.num_rows() {
                // Unparseable degrades to "cites nothing" for the *reporting*
                // half, exactly like `audience` — but never for the eviction
                // half: `prune_archives` is handed the pinned set, and a caller
                // that could not build one does not prune at all rather than
                // treat a broken row as permission to delete evidence.
                let sessions: Vec<String> = match serde_json::from_str(src_col.value(i)) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::warn!(
                            "ignoring unparseable source_sessions JSON for memory {} \
                             (fix the memory file and reindex): {}",
                            id_col.value(i),
                            e
                        );
                        continue;
                    }
                };
                if sessions.is_empty() {
                    continue;
                }
                links.push(SourceSessionLink {
                    memory_id: id_col.value(i).to_string(),
                    sessions,
                });
            }
        }
        Ok(links)
    }

    /// Every row's index-currency digest (schema v0.8.0), as a 4-column
    /// projection.
    ///
    /// Read by reindex, `doctor`, and the staleness check to answer "is this
    /// row still current with the file it came from?". Deliberately NOT part of
    /// [`Self::list_for_filtering`]'s projection: no query reads these columns,
    /// and this scan is a maintenance cost that must not be charged to every
    /// retrieval.
    ///
    /// A row whose `content_sha256` is null is returned with `None` rather than
    /// skipped: null means *unknown*, and a caller deciding what to rebuild
    /// needs to see the row in order to rebuild it.
    pub async fn list_digests(&self) -> Result<Vec<IndexDigest>> {
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "id".into(),
                "content_sha256".into(),
                "content_len".into(),
                "has_embedding".into(),
            ]))
            .execute()
            .await
            .context("Failed to query LanceDB table for content digests")?;

        let mut digests = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            let id_col = batch
                .column_by_name("id")
                .context("Missing 'id' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'id'")?;
            let sha_col = batch
                .column_by_name("content_sha256")
                .context("Missing 'content_sha256' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'content_sha256'")?;
            let len_col = batch
                .column_by_name("content_len")
                .context("Missing 'content_len' column")?
                .as_any()
                .downcast_ref::<UInt64Array>()
                .context("Failed to cast 'content_len'")?;
            let emb_col = batch
                .column_by_name("has_embedding")
                .context("Missing 'has_embedding' column")?
                .as_any()
                .downcast_ref::<BooleanArray>()
                .context("Failed to cast 'has_embedding'")?;
            for i in 0..batch.num_rows() {
                digests.push(IndexDigest {
                    memory_id: id_col.value(i).to_string(),
                    content_sha256: (!sha_col.is_null(i)).then(|| sha_col.value(i).to_string()),
                    content_len: (!len_col.is_null(i)).then(|| len_col.value(i)),
                    has_embedding: emb_col.value(i),
                });
            }
        }
        Ok(digests)
    }

    /// Every embedded memory's `embed_sha256`, deduped to one entry per memory.
    ///
    /// A memory absent from the result has no chunk rows at all, which is why
    /// this is the whole answer to "are this memory's vectors current?" — the
    /// memories-table `has_embedding` flag is a second commit that can lag,
    /// while a missing digest here is atomic with missing vectors.
    ///
    /// `None` for a present memory means the vectors exist but their provenance
    /// is unknown (written before 0.8.0, or relocated rather than embedded).
    pub async fn list_embed_digests(&self) -> Result<HashMap<String, Option<String>>> {
        let table = self.open_chunks_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "memory_id".into(),
                "embed_sha256".into(),
            ]))
            .execute()
            .await
            .context("Failed to query chunks table for embed digests")?;

        let mut out: HashMap<String, Option<String>> = HashMap::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read chunk digest batch")?;
            let id_col = batch
                .column_by_name("memory_id")
                .context("Missing 'memory_id' column in chunks")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'memory_id'")?;
            let sha_col = batch
                .column_by_name("embed_sha256")
                .context("Missing 'embed_sha256' column in chunks")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'embed_sha256'")?;
            for i in 0..batch.num_rows() {
                let digest = (!sha_col.is_null(i)).then(|| sha_col.value(i).to_string());
                // Every chunk row of one memory carries the same digest, but a
                // torn write could disagree. Take the pessimistic view: any
                // unknown row makes the whole memory unknown, so it re-embeds
                // rather than being skipped on a partial match.
                out.entry(id_col.value(i).to_string())
                    .and_modify(|existing| {
                        if *existing != digest {
                            *existing = None;
                        }
                    })
                    .or_insert(digest);
            }
        }
        Ok(out)
    }

    /// Add any chunks-table column this binary's [`Self::chunks_schema`]
    /// declares but the on-disk table lacks, as all-nulls.
    ///
    /// The memories table is migrated by rebuilding it from the `.md` files;
    /// the chunks table has no such source — you cannot recreate vectors
    /// without re-embedding, which is the entire point of preserving them — so
    /// its columns are added in place.
    ///
    /// **Callers must hold the per-project write lock.** `add_columns` commits
    /// an `Operation::Merge`, which Lance treats as a retryable conflict against
    /// any concurrent append/update/delete. Run unlocked from `LanceIndex::new`
    /// (which `open`/`open_global`/`open_group` reach with no lock held), a
    /// concurrent MCP session writing chunks would make the loser's store-open
    /// fail — turning an ordinary read command into an error. This codebase
    /// already fixed the identical hazard for table *creation* with the lock.
    ///
    /// Idempotent, and cheap: `AllNulls` is metadata-only — it clones fragment
    /// metadata, writes no data files, and commits once. Indices survive
    /// (only those whose field ids left the schema are dropped, and added
    /// fields get fresh ids).
    pub async fn add_missing_chunk_columns(&self) -> Result<()> {
        use lancedb::table::NewColumnTransform;

        let table = self.open_chunks_table().await?;
        let live = table
            .schema()
            .await
            .context("Failed to read chunks schema")?;
        let missing: Vec<Field> = self
            .chunks_schema()
            .fields()
            .iter()
            .filter(|f| live.field_with_name(f.name()).is_err())
            .map(|f| f.as_ref().clone())
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        tracing::info!(
            "Adding chunks-table column(s) {:?} (all-null backfill; vectors untouched)",
            missing.iter().map(|f| f.name()).collect::<Vec<_>>()
        );
        table
            .add_columns()
            .transform(NewColumnTransform::AllNulls(Arc::new(Schema::new(missing))))
            .execute()
            .await
            .context("Failed to add chunks-table columns")?;
        Ok(())
    }

    /// List entries with lightweight metadata (7 columns).
    ///
    /// Returns [`IndexSummary`] entries suitable for aggregation and stats.
    pub async fn list_summary(&self) -> Result<Vec<IndexSummary>> {
        let table = self.open_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "id".into(),
                "type".into(),
                "status".into(),
                "logical".into(),
                "criticality".into(),
                "created_at".into(),
                "expires_at".into(),
            ]))
            .execute()
            .await
            .context("Failed to query LanceDB table for summaries")?;

        let mut entries = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            entries.extend(batch_to_summaries(&batch)?);
        }
        Ok(entries)
    }

    /// List entries with all filterable/displayable columns (15 columns).
    ///
    /// Omits only `provenance_source` and `confidence` which no caller reads.
    pub async fn list_filterable(&self) -> Result<Vec<IndexFilterable>> {
        self.list_filterable_where(None).await
    }

    /// [`Self::list_filterable`] for the rows of one memory type, filtered in
    /// Lance (a pushdown, not a scan of every row into Rust).
    pub async fn list_filterable_of_type(&self, type_: MemoryType) -> Result<Vec<IndexFilterable>> {
        let name = type_.as_str().replace('\'', "''");
        self.list_filterable_where(Some(format!("type = '{name}'")))
            .await
    }

    async fn list_filterable_where(
        &self,
        predicate: Option<String>,
    ) -> Result<Vec<IndexFilterable>> {
        let table = self.open_table().await?;

        let mut query = table.query();
        if let Some(p) = predicate {
            query = query.only_if(p);
        }
        let mut stream = query
            .select(crate::lance_index::project_columns(vec![
                "id".into(),
                "summary".into(),
                "type".into(),
                "epistemic".into(),
                "status".into(),
                "visibility".into(),
                "criticality".into(),
                "physical".into(),
                "logical".into(),
                "tags".into(),
                "created_at".into(),
                "updated_at".into(),
                "expires_at".into(),
                "valid_from".into(),
                "invalidated_at".into(),
            ]))
            .execute()
            .await
            .context("Failed to query LanceDB table for filterable entries")?;

        let mut entries = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            entries.extend(batch_to_filterable(&batch)?);
        }
        Ok(entries)
    }

    /// List entries with the columns needed for filtering and projection scoring.
    ///
    /// Returns [`IndexForFiltering`] entries containing only the fields needed
    /// by `apply_index_filters`: id, type, physical, logical, tags, criticality.
    /// Skips summary, status, visibility, dates — saving disk I/O and parsing.
    pub async fn list_for_filtering(&self) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_where(None).await
    }

    /// Like [`Self::list_for_filtering`], but with an optional LanceDB
    /// `WHERE`-clause pushdown so selective scalar filters (type, criticality,
    /// expiry) narrow the row set inside the index scan instead of streaming
    /// every row into Rust.
    ///
    /// The `predicate` string is a DataFusion SQL boolean expression over the
    /// `memories` table columns. Because it is raw SQL *text*, callers MUST
    /// build it from trusted, already-validated data (enum-formatted type
    /// names, numeric literals) and escape any string literal themselves.
    /// Outside this crate, prefer `MemoryStore::list_for_filtering_matching`,
    /// which takes an [`engram_types::IndexFilter`] and renders it here. A
    /// `None` predicate scans the whole table (identical to
    /// `list_for_filtering`).
    ///
    /// The pushdown is a pure narrowing optimization: the caller still applies
    /// the equivalent filters in Rust (`apply_index_filters`), so a
    /// conservatively-permissive predicate never changes the final result set.
    pub async fn list_for_filtering_where(
        &self,
        predicate: Option<String>,
    ) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_where_projected(predicate, FilterProjection::Full)
            .await
    }

    /// [`Self::list_for_filtering_where`] with a chosen [`FilterProjection`].
    pub async fn list_for_filtering_where_projected(
        &self,
        predicate: Option<String>,
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        let table = self.open_table().await?;

        let mut query = table.query().select(crate::lance_index::project_columns(
            Self::filtering_columns(proj),
        ));
        if let Some(pred) = predicate {
            query = query.only_if(pred);
        }

        let mut stream = query
            .execute()
            .await
            .context("Failed to query LanceDB table for filtering entries")?;

        let mut entries = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            entries.extend(batch_to_for_filtering(&batch)?);
        }
        Ok(entries)
    }

    /// The identity of a table's directory on a local path (unix): its inode
    /// and its creation time, `None` elsewhere or when it cannot be read
    /// (then the caches are not used).
    ///
    /// A store deleted and created again at the same path starts its
    /// versions at 1 again, and on ext4 the new directory often gets the
    /// freed inode number; the creation time tells the two apart. Where the
    /// filesystem has no creation time, the inode alone is used.
    fn table_dir_identity(&self, table_name: &str) -> Option<String> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let dir =
                std::path::Path::new(self.connection.uri()).join(format!("{table_name}.lance"));
            let meta = std::fs::metadata(dir).ok()?;
            let born = meta
                .created()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            Some(format!("{}.{born}", meta.ino()))
        }
        #[cfg(not(unix))]
        {
            let _ = table_name;
            None
        }
    }

    /// Every row, full projection, from [`crate::row_cache`] when it is on:
    /// `None` when the cache is off.
    ///
    /// The rows are those of the table's current version: the version is
    /// read first and the rows are scanned after it, so a cached entry never
    /// holds rows older than its key. No predicate is pushed down, so the
    /// caller applies its filters in Rust (the engine's Rust filters are
    /// already the authority; a pushdown only narrows the scan).
    pub async fn list_for_filtering_cached(&self) -> Result<Option<Vec<IndexForFiltering>>> {
        if !crate::row_cache::enabled() {
            return Ok(None);
        }
        let table = self.open_table().await?;
        let version = table
            .version()
            .await
            .context("Failed to read the LanceDB memories table version")?;
        // The table directory's inode names the dataset: a store deleted and
        // created again at the same path starts its versions at 1 again, so
        // the version alone could match the deleted table's cached rows.
        let Some(identity) = self.table_dir_identity(&self.table_name) else {
            return Ok(None);
        };
        let key = format!("{}#{}#{identity}", self.connection.uri(), self.table_name);
        if let Some(rows) = crate::row_cache::get(&key, version) {
            return Ok(Some(rows.as_ref().clone()));
        }
        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(
                Self::filtering_columns(FilterProjection::Full),
            ))
            .execute()
            .await
            .context("Failed to query LanceDB table for filtering entries")?;
        let mut entries = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            entries.extend(batch_to_for_filtering(&batch)?);
        }
        let rows = Arc::new(entries);
        crate::row_cache::put(&key, version, Arc::clone(&rows));
        Ok(Some(Arc::unwrap_or_clone(rows)))
    }

    /// Every row that watches at least one path: `(id, watch_paths,
    /// invalidated_at)`, three columns and a pushdown instead of the whole
    /// filtering projection.
    ///
    /// The PostToolUse hook's read, which runs on every edit and needs only
    /// these. `watch_paths` is a non-nullable JSON array string, `[]` when the
    /// memory watches nothing (the write path always serializes it), so
    /// `watch_paths != '[]'` is exact; the caller's glob match stays the
    /// authority on which rows apply.
    pub async fn list_watched(&self) -> Result<Vec<WatchedEntry>> {
        use lancedb::expr::{col, lit};
        let table = self.open_table().await?;
        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "id".into(),
                "watch_paths".into(),
                "invalidated_at".into(),
            ]))
            .only_if_expr(col("watch_paths").not_eq(lit("[]")))
            .execute()
            .await
            .context("Failed to query LanceDB table for watched entries")?;
        let mut out = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch.context("Failed to read batch")?;
            let col_str = |name: &str| -> Result<StringArray> {
                Ok(batch
                    .column_by_name(name)
                    .with_context(|| format!("Missing '{name}' column"))?
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .with_context(|| format!("Failed to cast '{name}'"))?
                    .clone())
            };
            let ids = col_str("id")?;
            let watch = col_str("watch_paths")?;
            let invalidated = col_str("invalidated_at")?;
            for i in 0..batch.num_rows() {
                let watch_paths: Vec<String> = serde_json::from_str(watch.value(i))
                    .context("Failed to parse watch_paths JSON")?;
                let invalidated_at = if invalidated.is_null(i) {
                    None
                } else {
                    Some(
                        chrono::DateTime::parse_from_rfc3339(invalidated.value(i))
                            .context("Failed to parse invalidated_at")?
                            .with_timezone(&Utc),
                    )
                };
                out.push(WatchedEntry {
                    id: ids.value(i).to_string(),
                    watch_paths,
                    invalidated_at,
                });
            }
        }
        Ok(out)
    }

    /// Upsert embedding chunks for a memory.
    ///
    /// Uses `merge_insert` for atomic upsert. The `when_not_matched_by_source_delete`
    /// filter scoped to the specific `memory_id` removes stale chunks when chunk
    /// count changes. Empty chunks case uses `delete_chunks` as a fast path.
    ///
    /// `embed_sha256` is the identity of the text these vectors were computed
    /// from (see [`Self::chunks_schema`]); `None` records *unknown*, which every
    /// currency check reads as "must re-embed". Callers that relocate existing
    /// vectors rather than embedding them pass `None`.
    pub async fn upsert_chunks(
        &self,
        memory_id: &str,
        chunks: Vec<Vec<f32>>,
        embed_sha256: Option<&str>,
    ) -> Result<()> {
        if chunks.is_empty() {
            self.delete_chunks(memory_id).await?;
            return Ok(());
        }
        self.write_chunks(memory_id, chunks, embed_sha256).await?;
        // Keep the memories-table R3 flag in sync: this memory now has chunks.
        self.set_has_embedding(memory_id, true).await
    }

    /// The chunks-table half of [`Self::upsert_chunks`]: the vectors, without
    /// the memories-table flag update. For the one caller that writes the row
    /// itself right after, with `has_embedding` already true
    /// (`MemoryStore::create_with_chunks`) — one memories-table commit
    /// instead of two. `chunks` must not be empty.
    pub async fn write_chunks(
        &self,
        memory_id: &str,
        chunks: Vec<Vec<f32>>,
        embed_sha256: Option<&str>,
    ) -> Result<()> {
        if chunks.is_empty() {
            anyhow::bail!("write_chunks called with no chunks for memory '{memory_id}'");
        }

        // Validate every vector against the index's fixed width BEFORE any
        // Arrow construction: `FixedSizeListArray::new` PANICS on a length
        // mismatch, which would take down the (often background) ingest task
        // and leave the memory stored but silently unsearchable. The read
        // path (`vector_search`) already bails cleanly on a dimension
        // mismatch — the write path must match. A mismatch here usually
        // means the embedding provider and `[embeddings].dimensions` in
        // config.toml disagree (the index table is created from the config
        // value).
        for (i, chunk) in chunks.iter().enumerate() {
            if chunk.len() != self.dimensions {
                anyhow::bail!(
                    "Embedding dimension mismatch for memory '{}': chunk {} has {} dimensions \
                     but the index expects {}. The embedding provider and the configured \
                     [embeddings].dimensions disagree — set [embeddings].dimensions = {} in \
                     config.toml, then run `engramdb reindex --embeddings-only`.",
                    memory_id,
                    i,
                    chunk.len(),
                    self.dimensions,
                    chunk.len()
                );
            }
        }

        let table = self.open_chunks_table().await?;
        let schema = self.chunks_schema();

        let batch = self.chunks_batch(std::iter::once((
            memory_id,
            chunks.as_slice(),
            embed_sha256,
        )))?;

        let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
        let mut op = table.merge_insert(&["memory_id", "chunk_index"]);
        op.when_matched_update_all(None);
        op.when_not_matched_insert_all();
        op.when_not_matched_by_source_delete_expr(col("memory_id").eq(lit(memory_id)));
        op.execute(Box::new(batches))
            .await
            .context("Failed to upsert chunks")?;
        Ok(())
    }

    /// Upsert chunks for MANY memories in one merge_insert plus one
    /// `has_embedding` update.
    ///
    /// [`Self::upsert_chunks`] is two commits (the merge plus the flag
    /// update) and one table open per memory, so re-embedding a whole store
    /// through it is `2N` commits over a dataset whose manifest is itself
    /// growing with `N` — the same quadratic shape `chunks_for_memories`
    /// fixed on the read side. This collapses that to two commits total.
    ///
    /// Stale-chunk deletion is scoped with `is_in` over exactly the memories
    /// being written, so a memory that is not in `entries` keeps its chunks —
    /// matching [`Self::upsert_chunks`]'s per-memory
    /// `when_not_matched_by_source_delete_expr`. Entries with no chunks are
    /// routed to [`Self::delete_chunks_batch`] instead, mirroring
    /// `upsert_chunks`'s empty-input behaviour.
    ///
    /// Batched at the same 500 ids as `delete_chunks_batch` for the same
    /// reason: an unbounded `IN (...)` is one enormous predicate.
    pub async fn upsert_chunks_batch(&self, entries: &[ChunkWrite]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }

        // Same pre-validation as the single-memory path, and for the same
        // reason: `FixedSizeListArray::new` PANICS on a width mismatch, which
        // in a batch would take down every memory in it, not just the bad one.
        for (memory_id, chunks, _) in entries {
            for (i, chunk) in chunks.iter().enumerate() {
                if chunk.len() != self.dimensions {
                    anyhow::bail!(
                        "Embedding dimension mismatch for memory '{}': chunk {} has {} \
                         dimensions but the index expects {}. The embedding provider and the \
                         configured [embeddings].dimensions disagree — set \
                         [embeddings].dimensions = {} in config.toml, then run \
                         `engramdb reindex --embeddings-only`.",
                        memory_id,
                        i,
                        chunk.len(),
                        self.dimensions,
                        chunk.len()
                    );
                }
            }
        }

        // Memories whose new chunk list is empty are deletions, not upserts.
        let (empty, populated): (Vec<_>, Vec<_>) =
            entries.iter().partition(|(_, chunks, _)| chunks.is_empty());
        if !empty.is_empty() {
            let ids: Vec<String> = empty.iter().map(|(id, _, _)| id.clone()).collect();
            self.delete_chunks_batch(&ids).await?;
        }
        if populated.is_empty() {
            return Ok(());
        }

        let table = self.open_chunks_table().await?;
        let schema = self.chunks_schema();

        const UPSERT_BATCH_SIZE: usize = 500;
        for group in populated.chunks(UPSERT_BATCH_SIZE) {
            let batch =
                self.chunks_batch(group.iter().map(|(id, chunks, digest)| {
                    (id.as_str(), chunks.as_slice(), digest.as_deref())
                }))?;

            let group_ids: Vec<_> = group.iter().map(|(id, _, _)| lit(id)).collect();
            let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());
            let mut op = table.merge_insert(&["memory_id", "chunk_index"]);
            op.when_matched_update_all(None);
            op.when_not_matched_insert_all();
            // Scoped to this group: a memory outside it must keep its chunks.
            op.when_not_matched_by_source_delete_expr(is_in(col("memory_id"), group_ids));
            op.execute(Box::new(batches))
                .await
                .context("Failed to upsert chunk batch")?;
        }

        let ids: Vec<String> = populated.iter().map(|(id, _, _)| id.clone()).collect();
        self.set_has_embedding_batch(&ids, true).await?;
        Ok(())
    }

    /// [`Self::set_has_embedding`] for many memories in one update per 500.
    pub async fn set_has_embedding_batch(&self, memory_ids: &[String], value: bool) -> Result<()> {
        if memory_ids.is_empty() {
            return Ok(());
        }
        let table = self.open_table().await?;
        const UPDATE_BATCH_SIZE: usize = 500;
        for group in memory_ids.chunks(UPDATE_BATCH_SIZE) {
            let list = group.iter().map(lit).collect::<Vec<_>>();
            // Same rationale as `set_has_embedding`: render the typed
            // expression with lancedb's own renderer rather than hand-quoting.
            let filter = lancedb::expr::expr_to_sql_string(&is_in(col("id"), list))
                .context("Failed to render batched has_embedding update filter")?;
            table
                .update()
                .only_if(filter)
                .column("has_embedding", if value { "true" } else { "false" })
                .execute()
                .await
                .context("Failed to batch-update has_embedding")?;
        }
        Ok(())
    }

    /// Null the `keyword_stems` column of `memory_ids`, the shape a row from
    /// before the column was populated has. Test fixtures only.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn null_keyword_stems_for_test(&self, memory_ids: &[String]) -> Result<()> {
        if memory_ids.is_empty() {
            return Ok(());
        }
        let table = self.open_table().await?;
        let list = memory_ids.iter().map(lit).collect::<Vec<_>>();
        let filter = lancedb::expr::expr_to_sql_string(&is_in(col("id"), list))
            .context("Failed to render keyword_stems update filter")?;
        table
            .update()
            .only_if(filter)
            .column("keyword_stems", "NULL")
            .execute()
            .await
            .context("Failed to null keyword_stems")?;
        Ok(())
    }

    /// List all distinct memory_ids present in the chunks table.
    pub async fn list_chunk_memory_ids(&self) -> Result<Vec<String>> {
        let table = self.open_chunks_table().await?;

        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(
                vec!["memory_id".into()],
            ))
            .execute()
            .await
            .context("Failed to query chunks table for memory_ids")?;

        let mut ids = std::collections::HashSet::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read chunk batch")?;
            let id_col = batch
                .column_by_name("memory_id")
                .context("Missing 'memory_id' column in chunks")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'memory_id'")?;
            for i in 0..batch.num_rows() {
                ids.insert(id_col.value(i).to_string());
            }
        }
        Ok(ids.into_iter().collect())
    }

    /// Return every embedding chunk for `memory_id`, ordered by `chunk_index`.
    ///
    /// Empty when the memory has no embeddings. Used to relocate vectors when
    /// consolidating a worktree's stray store into the main project so the
    /// migrated memories stay searchable without re-embedding.
    ///
    /// **One memory at a time is a trap.** Every call re-opens the chunks
    /// dataset (re-reading a manifest whose fragment list grows with the
    /// table), builds its own query plan, and scans. Calling it in a loop is
    /// therefore O(n²) overall — measured at 90ms for 16 memories and 12.7s
    /// for 256, with per-memory cost doubling on every doubling of n. Use
    /// [`Self::chunks_for_memories`] for more than one.
    pub async fn chunks_for_memory(&self, memory_id: &str) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .chunks_for_memories(&[memory_id])
            .await?
            .remove(memory_id)
            .unwrap_or_default())
    }

    /// Return the ordered embedding chunks for many memories in **one** scan
    /// per batch, keyed by memory id.
    ///
    /// This is the O(n) form of [`Self::chunks_for_memory`]. The saving is not
    /// the row filter — it is that N table opens, N manifest reads and N query
    /// plans collapse into one. That holds no matter how the table is indexed
    /// or fragmented, which is why this, rather than a scalar index on
    /// `memory_id`, is what fixes the complexity.
    ///
    /// Ids with no chunks are simply absent from the map (not empty entries),
    /// so a caller can distinguish "no vectors" from "not asked for".
    pub async fn chunks_for_memories(
        &self,
        memory_ids: &[&str],
    ) -> Result<HashMap<String, Vec<Vec<f32>>>> {
        // `IN ()` is not valid SQL, and an empty request has an empty answer.
        if memory_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let table = self.open_chunks_table().await?;
        let mut rows: HashMap<String, Vec<(u32, Vec<f32>)>> = HashMap::new();

        // Same predicate bound as `delete_chunks_batch`: an unbounded
        // `IN (...)` over thousands of 36-char UUIDs builds one enormous
        // predicate for the planner. Each sub-batch is still a single scan, so
        // this is O(ids / SCAN_ID_BATCH) scans, not O(ids).
        const SCAN_ID_BATCH: usize = 500;
        for id_batch in memory_ids.chunks(SCAN_ID_BATCH) {
            let list = id_batch.iter().copied().map(lit).collect::<Vec<_>>();
            let mut stream = table
                .query()
                .select(crate::lance_index::project_columns(vec![
                    "memory_id".into(),
                    "chunk_index".into(),
                    "vector".into(),
                ]))
                .only_if_expr(is_in(col("memory_id"), list))
                .execute()
                .await
                .context("Failed to query chunks for memories")?;

            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.context("Failed to read chunk batch")?;
                let id_col = batch
                    .column_by_name("memory_id")
                    .context("Missing 'memory_id' column in chunks")?
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .context("Failed to cast 'memory_id'")?;
                let idx_col = batch
                    .column_by_name("chunk_index")
                    .context("Missing 'chunk_index' column in chunks")?
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .context("Failed to cast 'chunk_index'")?;
                let vec_col = batch
                    .column_by_name("vector")
                    .context("Missing 'vector' column in chunks")?
                    .as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .context("Failed to cast 'vector'")?;
                for i in 0..batch.num_rows() {
                    let values = vec_col.value(i);
                    let floats = values
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .context("Failed to cast chunk vector values")?;
                    rows.entry(id_col.value(i).to_string())
                        .or_default()
                        .push((idx_col.value(i), floats.values().to_vec()));
                }
            }
        }

        Ok(rows
            .into_iter()
            .map(|(id, mut chunks)| {
                // Scan order is not row order; `chunk_index` is the contract.
                chunks.sort_by_key(|(idx, _)| *idx);
                (id, chunks.into_iter().map(|(_, v)| v).collect())
            })
            .collect())
    }

    /// Delete all chunks for a given memory_id.
    pub async fn delete_chunks(&self, memory_id: &str) -> Result<()> {
        let table = self.open_chunks_table().await?;
        table
            .delete(&col("memory_id").eq(lit(memory_id)))
            .await
            .context("Failed to delete chunks")?;

        // Keep the memories-table R3 flag in sync (no-op if the memory row is
        // gone, e.g. this is part of a full delete).
        self.set_has_embedding(memory_id, false).await?;
        Ok(())
    }

    /// Delete the chunks of many memories in ONE delete commit
    /// (`memory_id IN (...)`), instead of one dataset version per ID.
    ///
    /// Clears the memories-table `has_embedding` flag for the same ids, exactly
    /// as the per-memory [`Self::delete_chunks`] does. Without it the batched
    /// path left the flag stale-true: `upsert_chunks_batch` routes an entry
    /// whose text embedded to nothing here (see its empty-input handling), so a
    /// memory edited down to empty content kept `has_embedding = true` with zero
    /// chunk rows and stayed eligible for `has_embedding`-gated semantic ranking
    /// (R3) until the next reindex rebuilt the flag from the chunk-id snapshot.
    pub async fn delete_chunks_batch(&self, memory_ids: &[String]) -> Result<()> {
        if memory_ids.is_empty() {
            return Ok(());
        }
        let table = self.open_chunks_table().await?;
        // Bound the predicate size: a GC sweep can pass thousands of 36-char
        // UUIDs, and an unbounded `IN (...)` builds one enormous predicate the
        // planner must chew through in a single go. Chunked deletes keep each
        // one small; each chunk commits separately, which is fine — callers
        // treat chunk deletion as idempotent cleanup.
        const DELETE_CHUNK_SIZE: usize = 500;
        for batch in memory_ids.chunks(DELETE_CHUNK_SIZE) {
            let list = batch.iter().map(lit).collect::<Vec<_>>();
            table
                .delete(&is_in(col("memory_id"), list))
                .await
                .context("Failed to delete chunk batch")?;
        }
        self.set_has_embedding_batch(memory_ids, false).await?;
        Ok(())
    }

    /// Whether the chunks table has any row for `memory_id`.
    ///
    /// Used by the `create`/`update` write path to set the memories-table
    /// `has_embedding` flag correctly (an update to a memory that already has
    /// chunks must not reset the flag to false).
    /// [`Self::has_chunks`] for many memories in one scan.
    ///
    /// Returns the subset of `memory_ids` that have at least one chunk row.
    /// Only the `memory_id` column is read — the vectors themselves are not
    /// needed to answer a presence question, and they are by far the widest
    /// column in the table.
    ///
    /// Backs [`MemoryStore::create_batch`]'s `has_embedding` carry-forward,
    /// which otherwise costs one chunks-table query per memory created.
    pub async fn memory_ids_with_chunks(
        &self,
        memory_ids: &[&str],
    ) -> Result<std::collections::HashSet<String>> {
        // `IN ()` is not valid SQL, and an empty request has an empty answer.
        if memory_ids.is_empty() {
            return Ok(std::collections::HashSet::new());
        }

        let table = self.open_chunks_table().await?;
        let mut found = std::collections::HashSet::new();

        // Same predicate bound as `chunks_for_memories`: an unbounded
        // `IN (...)` over thousands of UUIDs builds one enormous predicate.
        const SCAN_ID_BATCH: usize = 500;
        for id_batch in memory_ids.chunks(SCAN_ID_BATCH) {
            let list = id_batch.iter().copied().map(lit).collect::<Vec<_>>();
            let mut stream = table
                .query()
                .select(crate::lance_index::project_columns(
                    vec!["memory_id".into()],
                ))
                .only_if_expr(is_in(col("memory_id"), list))
                .execute()
                .await
                .context("Failed to query chunk presence for memories")?;

            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.context("Failed to read chunk presence batch")?;
                let id_col = batch
                    .column_by_name("memory_id")
                    .context("Missing 'memory_id' column in chunks")?
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .context("Failed to cast 'memory_id'")?;
                for i in 0..batch.num_rows() {
                    found.insert(id_col.value(i).to_string());
                }
            }
        }
        Ok(found)
    }

    pub async fn has_chunks(&self, memory_id: &str) -> Result<bool> {
        #[cfg(test)]
        test_counters::CHUNK_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let table = self.open_chunks_table().await?;
        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(
                vec!["memory_id".into()],
            ))
            .only_if_expr(col("memory_id").eq(lit(memory_id)))
            .limit(1)
            .execute()
            .await
            .context("Failed to query chunks for has_chunks")?;
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read chunk batch")?;
            if batch.num_rows() > 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the chunks table holds ANY vectors at all (O(table metadata)
    /// via `count_rows`).
    ///
    /// Distinguishes a store that has never embedded (a fresh project — no
    /// fingerprint AND no vectors is normal, not "legacy") from a genuinely
    /// legacy store whose existing vectors are of unknown model vintage.
    pub async fn has_any_chunks(&self) -> Result<bool> {
        let table = self.open_chunks_table().await?;
        let rows = table
            .count_rows(None)
            .await
            .context("Failed to count chunk rows")?;
        Ok(rows > 0)
    }

    /// Set the memories-table `has_embedding` flag for one memory. A no-op when
    /// no row matches (e.g. the memory was concurrently deleted). Keeps the
    /// R3 projection column in sync with chunk-table presence.
    pub async fn set_has_embedding(&self, memory_id: &str, value: bool) -> Result<()> {
        let table = self.open_table().await?;
        // `UpdateBuilder` is the one predicate site lancedb 0.31 has no
        // expression variant for — its `filter` field is a `String`. Rather
        // than hand-escape here, build the same typed expression as everywhere
        // else and let lancedb's own renderer produce the SQL, so the quoting
        // rule still lives in the library and not in this file.
        let filter = lancedb::expr::expr_to_sql_string(&col("id").eq(lit(memory_id)))
            .context("Failed to render has_embedding update filter")?;
        table
            .update()
            .only_if(filter)
            .column("has_embedding", if value { "true" } else { "false" })
            .execute()
            .await
            .context("Failed to update has_embedding")?;
        Ok(())
    }

    /// Perform ANN vector search against the chunks table.
    ///
    /// Queries the chunks table, groups results by memory_id, and takes the
    /// max score per memory. Returns one `VectorMatch` per unique memory,
    /// sorted by score descending, truncated to `limit`.
    ///
    /// When `restrict_to` is `Some`, the search is pushed down to only the
    /// chunks whose `memory_id` is in the given set (via a LanceDB
    /// `memory_id IN (...)` predicate), so the top-k window is spent
    /// entirely on candidates the caller actually cares about instead of
    /// being saturated by filtered-out memories. `Some(&[])` short-circuits
    /// to an empty result; `None` searches the whole store.
    pub async fn vector_search(
        &self,
        query: Vec<f32>,
        limit: usize,
        restrict_to: Option<&[String]>,
    ) -> Result<Vec<VectorMatch>> {
        if query.len() != self.dimensions {
            anyhow::bail!(
                "Query vector dimension mismatch: expected {}, got {}",
                self.dimensions,
                query.len()
            );
        }

        // An explicitly empty restriction set can match nothing — and
        // `IN ()` is not valid SQL — so bail before touching the table.
        if restrict_to.is_some_and(|ids| ids.is_empty()) {
            return Ok(Vec::new());
        }

        let table = self.open_chunks_table().await?;

        // Fetch more rows than needed to ensure enough unique memories after
        // dedup. `limit` is ultimately user-influenced, so saturate the
        // multiply (plain `* 5` panics in debug / wraps in release) and clamp
        // to a bound LanceDB's query plan can represent — it casts the limit
        // to an `i32` top-k internally, so e.g. `usize::MAX` would wrap to a
        // negative k. The clamp only bounds the over-fetch; callers asking
        // for absurd limits still get the best `MAX_CHUNK_FETCH` chunks.
        const MAX_CHUNK_FETCH: usize = 65_536;
        let chunk_limit = limit.saturating_mul(5).min(MAX_CHUNK_FETCH);
        // Recall knobs: only meaningful once an IVF index exists on the vector
        // column (see `create_vector_index`); harmless for the exact flat-KNN
        // path every small/normal store uses, where LanceDB ignores them. They
        // are tuned to preserve recall — probe many partitions and re-rank the
        // shortlist with un-quantized vectors — so an index never silently
        // changes which memories the search returns.
        let query_for_cache = query.clone();
        let mut vector_query = table
            .vector_search(query)?
            // Project only what the aggregation loop below reads. LanceDB's
            // default is `Select::All`, which decodes the full FixedSizeList
            // vector — and every future column — for up to `chunk_limit`
            // (≤65,536) candidate rows on EVERY semantic query, none of which
            // is ever looked at. `_distance` is named explicitly: lance still
            // adds it when an explicit projection omits it, but logs a
            // deprecation warning on every semantic query and says it will
            // stop doing so — and the loop below requires the column.
            .select(crate::lance_index::project_columns(vec![
                "memory_id".into(),
                "_distance".into(),
            ]))
            .limit(chunk_limit)
            .nprobes(VECTOR_SEARCH_NPROBES)?
            .refine_factor(VECTOR_SEARCH_REFINE_FACTOR);
        if let Some(ids) = restrict_to {
            // Typed literals: the ids never become query text, so there is no
            // escaping step to get wrong. An empty `ids` yields an `IN ()`
            // that matches nothing, which is the documented behaviour.
            let id_list = ids.iter().map(lit).collect::<Vec<_>>();
            vector_query = vector_query.only_if_expr(is_in(col("memory_id"), id_list));
        }
        match self
            .nearest_chunks_cached(&table, &query_for_cache, chunk_limit, restrict_to)
            .await
        {
            Ok(Some(rows)) => {
                let mut score_map: HashMap<String, f64> = HashMap::new();
                for (memory_id, distance) in rows {
                    fold_chunk_score(&mut score_map, memory_id, distance);
                }
                return Ok(rank_vector_matches(score_map, limit));
            }
            Ok(None) => {}
            // The cache is an optimization: any failure in it falls back to
            // Lance's own search, which is the authority.
            Err(e) => tracing::debug!("vector search: cached path failed, using Lance: {e:#}"),
        }
        let mut stream = vector_query
            .execute()
            .await
            .context("Failed to execute vector search")?;

        // Aggregate: max score per memory_id
        let mut score_map: HashMap<String, f64> = HashMap::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read search result batch")?;

            let ids = batch
                .column_by_name("memory_id")
                .context("Missing 'memory_id' column")?
                .as_any()
                .downcast_ref::<StringArray>()
                .context("Failed to cast 'memory_id' column")?;

            let distances = batch
                .column_by_name("_distance")
                .context("Missing '_distance' column")?
                .as_any()
                .downcast_ref::<Float32Array>()
                .context("Failed to cast '_distance' column")?;

            for i in 0..batch.num_rows() {
                fold_chunk_score(&mut score_map, ids.value(i).to_string(), distances.value(i));
            }
        }

        Ok(rank_vector_matches(score_map, limit))
    }

    /// The `k` chunks nearest to `query` (squared L2, Lance's default), as
    /// `(memory_id, distance)`, from [`crate::vector_cache`]: `None` when the
    /// cache is off, the table has a vector index, or the table's identity
    /// cannot be read.
    ///
    /// The same rows, distances and order as Lance's flat search: the same
    /// distance function (`DistanceType::batch`) over the same
    /// vectors, the `restrict_to` filter applied before the top-`k` (Lance
    /// prefilters), rows with no vector left out, and ties broken by
    /// `_rowid`. Pinned by `cached_vector_search_matches_lance`.
    async fn nearest_chunks_cached(
        &self,
        table: &Table,
        query: &[f32],
        k: usize,
        restrict_to: Option<&[String]>,
    ) -> Result<Option<Vec<(String, f32)>>> {
        use crate::vector_cache::Cached;
        if !crate::vector_cache::enabled() {
            return Ok(None);
        }
        let version = table
            .version()
            .await
            .context("Failed to read the LanceDB chunks table version")?;
        let Some(identity) = self.table_dir_identity(&self.chunks_table_name) else {
            return Ok(None);
        };
        let key = format!(
            "{}#{}#{identity}",
            self.connection.uri(),
            self.chunks_table_name
        );
        let cached = match crate::vector_cache::get(&key, version) {
            crate::vector_cache::Lookup::Hit(cached) => cached,
            crate::vector_cache::Lookup::Skip => return Ok(None),
            crate::vector_cache::Lookup::Build(claim) => {
                let cached = Self::load_chunk_vectors(table).await?;
                claim.finish(version, cached.clone());
                cached
            }
        };
        let Cached::Vectors(rows) = cached else {
            return Ok(None);
        };
        if rows.memory.is_empty() {
            // No chunk with a vector: Lance returns nothing either.
            return Ok(Some(Vec::new()));
        }
        let query = query.to_vec();
        let allowed: Option<std::collections::HashSet<String>> =
            restrict_to.map(|ids| ids.iter().cloned().collect());
        // CPU work, on the blocking pool like Lance's own distance step.
        let nearest = tokio::task::spawn_blocking(move || -> Result<Vec<(String, f32)>> {
            let key = Float32Array::from(query);
            let distances = lance_linalg::distance::DistanceType::L2
                .batch(&key, &rows.vectors)
                .context("Failed to compute chunk distances")?;
            let allowed: Option<Vec<bool>> =
                allowed.map(|set| rows.ids.iter().map(|id| set.contains(id)).collect());
            let mut candidates: Vec<(f32, u64, u32)> = (0..rows.memory.len())
                .filter(|&i| {
                    allowed.as_ref().is_none_or(|a| a[rows.memory[i] as usize])
                        && distances.is_valid(i)
                })
                .map(|i| (distances.value(i), rows.row_ids[i], rows.memory[i]))
                .collect();
            // Lance's order: `_distance` ascending (Arrow's float order, which
            // is `total_cmp`), then `_rowid` ascending.
            let order =
                |a: &(f32, u64, u32), b: &(f32, u64, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
            if candidates.len() > k {
                candidates.select_nth_unstable_by(k, order);
                candidates.truncate(k);
            }
            Ok(candidates
                .into_iter()
                .map(|(distance, _, memory)| (rows.ids[memory as usize].clone(), distance))
                .collect())
        })
        .await
        .context("Cached vector search task failed")??;
        Ok(Some(nearest))
    }

    /// Read a chunks table for [`crate::vector_cache`]: every row's memory
    /// id, `_rowid` and vector, or [`crate::vector_cache::Cached::Indexed`]
    /// when the table has a vector index (searched through Lance).
    async fn load_chunk_vectors(table: &Table) -> Result<crate::vector_cache::Cached> {
        use crate::vector_cache::{Cached, ChunkVectors};
        use arrow_array::cast::AsArray;
        use arrow_array::types::Float32Type;
        let indexed = table
            .list_indices()
            .await
            .context("Failed to list chunk-table indices")?
            .iter()
            .any(|idx| idx.columns.iter().any(|c| c == "vector"));
        if indexed {
            return Ok(Cached::Indexed);
        }
        let mut stream = table
            .query()
            .select(crate::lance_index::project_columns(vec![
                "memory_id".into(),
                "vector".into(),
            ]))
            .with_row_id()
            .execute()
            .await
            .context("Failed to scan the chunks table")?;
        // Sized up front: growing a vector of every float by doubling
        // leaves the freed halves in the heap.
        let expected = table.count_rows(None).await.unwrap_or(0);
        let dimensions = table
            .schema()
            .await
            .ok()
            .and_then(
                |schema| match schema.field_with_name("vector").ok()?.data_type() {
                    DataType::FixedSizeList(_, n) => usize::try_from(*n).ok(),
                    _ => None,
                },
            )
            .unwrap_or(0);
        let mut index: HashMap<String, u32> = HashMap::new();
        let mut ids: Vec<String> = Vec::new();
        let mut memory: Vec<u32> = Vec::with_capacity(expected);
        let mut row_ids: Vec<u64> = Vec::with_capacity(expected);
        let mut values: Vec<f32> = Vec::with_capacity(expected.saturating_mul(dimensions));
        let mut width: Option<i32> = None;
        while let Some(batch) = stream.next().await {
            let batch = batch.context("Failed to read a chunks batch")?;
            let memory_ids = batch
                .column_by_name("memory_id")
                .and_then(|c| c.as_string_opt::<i32>())
                .context("chunks: no 'memory_id' strings")?;
            let rids = batch
                .column_by_name("_rowid")
                .and_then(|c| c.as_primitive_opt::<arrow_array::types::UInt64Type>())
                .context("chunks: no '_rowid' column")?;
            let vectors = batch
                .column_by_name("vector")
                .and_then(|c| c.as_fixed_size_list_opt())
                .context("chunks: no fixed-size 'vector' column")?;
            let dim = vectors.value_length();
            if *width.get_or_insert(dim) != dim {
                anyhow::bail!("chunks: vectors of two widths");
            }
            let floats = vectors
                .values()
                .as_primitive_opt::<Float32Type>()
                .context("chunks: vectors are not f32")?;
            let floats = floats.values();
            let dim = dim as usize;
            for i in 0..batch.num_rows() {
                // Lance leaves a row with no vector (or no row id) out of
                // the search.
                if vectors.is_null(i) || rids.is_null(i) || memory_ids.is_null(i) {
                    continue;
                }
                let id = memory_ids.value(i);
                let slot = match index.get(id) {
                    Some(&slot) => slot,
                    None => {
                        let slot = u32::try_from(ids.len()).context("chunks: too many memories")?;
                        index.insert(id.to_owned(), slot);
                        ids.push(id.to_owned());
                        slot
                    }
                };
                let start = vectors.value_offset(i) as usize;
                values.extend_from_slice(&floats[start..start + dim]);
                memory.push(slot);
                row_ids.push(rids.value(i));
            }
        }
        let width = width.unwrap_or(1);
        values.shrink_to_fit();
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            width,
            Arc::new(Float32Array::from(values)),
            None,
        )
        .context("chunks: failed to build the vector array")?;
        memory.shrink_to_fit();
        row_ids.shrink_to_fit();
        Ok(Cached::Vectors(Arc::new(ChunkVectors {
            memory,
            ids,
            row_ids,
            vectors,
        })))
    }

    /// Empty both the memories and the chunks table.
    ///
    /// Destroys all embedding vectors. Only call this when the caller can
    /// re-embed everything afterwards (or explicitly wants a full wipe) —
    /// for a metadata-only rebuild use [`Self::clear_memories`] so existing
    /// vectors survive.
    pub async fn clear(&self) -> Result<()> {
        self.clear_memories().await?;
        self.clear_chunks().await?;
        Ok(())
    }

    /// Empty only the memories (metadata) table, with the current schema.
    ///
    /// One overwrite commit: a new, empty version of the **same** dataset.
    /// The table never disappears — a drop followed by a create left a
    /// window in which a lock-free reader saw no table, and a concurrent
    /// open created an empty one over the rebuild — and a reader that opened
    /// earlier keeps its snapshot.
    ///
    /// Leaves the chunks (vectors) table untouched, so a reindex that
    /// rebuilds metadata from the markdown files does not destroy
    /// embeddings. Chunks are keyed by `memory_id`, not by table identity.
    pub async fn clear_memories(&self) -> Result<()> {
        self.connection
            .create_empty_table(&self.table_name, self.memories_schema())
            .mode(CreateTableMode::Overwrite)
            .execute()
            .await
            .context("Failed to recreate LanceDB memories table")?;

        Ok(())
    }

    /// The memories-table rows of `ids`, verbatim, for [`Self::restore_rows`].
    ///
    /// `reindex` uses this to carry the row of a memory whose file does not
    /// parse across the table clear: the file cannot be re-derived, and
    /// dropping its row would make a merge conflict delete the memory from
    /// every query.
    pub(crate) async fn snapshot_rows(&self, ids: &[String]) -> Result<Vec<RecordBatch>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let table = self.open_table().await?;
        let mut out = Vec::new();
        for group in ids.chunks(500) {
            let list = group.iter().map(lit).collect::<Vec<_>>();
            let mut stream = table
                .query()
                .only_if_expr(is_in(col("id"), list))
                .execute()
                .await
                .context("Failed to snapshot memories rows")?;
            while let Some(batch) = stream.next().await {
                let batch = batch.context("Failed to read snapshot batch")?;
                if batch.num_rows() > 0 {
                    out.push(batch);
                }
            }
        }
        Ok(out)
    }

    /// Re-insert rows taken by [`Self::snapshot_rows`], conformed to the
    /// current schema: a column the snapshot lacks is filled with nulls, an
    /// extra one is dropped. Returns how many rows were restored and how many
    /// could not be — a batch missing a **non-nullable** column has no value
    /// to fill it with, so it is not restored (a declared loss, only possible
    /// across a schema migration that adds such a column; the caller warns).
    pub(crate) async fn restore_rows(&self, batches: Vec<RecordBatch>) -> Result<(usize, usize)> {
        let schema = self.memories_schema();
        let mut conformed = Vec::new();
        let mut lost = 0;
        'batch: for batch in batches {
            let mut columns = Vec::with_capacity(schema.fields().len());
            for field in schema.fields() {
                match batch.column_by_name(field.name()) {
                    Some(c) if c.data_type() == field.data_type() => columns.push(c.clone()),
                    _ if field.is_nullable() => columns.push(arrow_array::new_null_array(
                        field.data_type(),
                        batch.num_rows(),
                    )),
                    _ => {
                        lost += batch.num_rows();
                        continue 'batch;
                    }
                }
            }
            conformed.push(RecordBatch::try_new(Arc::clone(&schema), columns)?);
        }
        let restored: usize = conformed.iter().map(RecordBatch::num_rows).sum();
        if restored > 0 {
            let table = self.open_table().await?;
            let reader =
                RecordBatchIterator::new(conformed.into_iter().map(Ok), Arc::clone(&schema));
            let mut op = table.merge_insert(&["id"]);
            op.when_matched_update_all(None);
            op.when_not_matched_insert_all();
            op.execute(Box::new(reader))
                .await
                .context("Failed to restore memories rows")?;
        }
        Ok((restored, lost))
    }

    /// The vector width of the on-disk chunks table, or `None` when the
    /// table doesn't exist (or has no vector column).
    ///
    /// `ensure_chunks_table_exists` opens an existing table AS-IS, so after
    /// a `[embeddings].dimensions` change the stored width can differ from
    /// the configured `self.dimensions` — every upsert then fails against
    /// the old schema. Callers about to re-embed everything use this to
    /// decide whether the table must be recreated first (`clear_chunks`).
    pub async fn chunks_table_dimensions(&self) -> Result<Option<usize>> {
        let connection = Arc::clone(&self.connection);
        let table = match connection
            .open_table(&self.chunks_table_name)
            .execute()
            .await
        {
            Ok(t) => t,
            Err(_) => return Ok(None),
        };
        let schema = table
            .schema()
            .await
            .context("Failed to read LanceDB chunks table schema")?;
        Ok(schema
            .field_with_name("vector")
            .ok()
            .and_then(|field| match field.data_type() {
                DataType::FixedSizeList(_, width) => Some(*width as usize),
                _ => None,
            }))
    }

    /// [`Self::clear_chunks`], sparing the vectors of the memories in `keep`.
    ///
    /// For a forced re-embed when some memory files do not parse: their
    /// vectors cannot be rebuilt from the file, and under an unchanged model
    /// they are still right. Every other chunk row is deleted (one delete
    /// commit) and every other row's `has_embedding` is reset (one update
    /// commit). The predicates are `NOT IN` lists, chunked by 500 and joined
    /// with `AND`. Requires the chunks table to exist with the right width;
    /// a missing table or a width change goes through `clear_chunks`.
    pub async fn clear_chunks_keeping(&self, keep: &[String]) -> Result<()> {
        if keep.is_empty() {
            return self.clear_chunks().await;
        }
        let not_kept = |column: &str| {
            keep.chunks(500)
                .map(|batch| !is_in(col(column), batch.iter().map(lit).collect::<Vec<_>>()))
                .reduce(|a, b| a.and(b))
                .expect("keep is not empty")
        };
        let chunks = self.open_chunks_table().await?;
        chunks
            .delete(&not_kept("memory_id"))
            .await
            .context("Failed to delete chunks outside the kept set")?;
        let filter = lancedb::expr::expr_to_sql_string(
            &col("has_embedding").eq(lit(true)).and(not_kept("id")),
        )
        .context("Failed to render the has_embedding reset filter")?;
        self.open_table()
            .await?
            .update()
            .only_if(filter)
            .column("has_embedding", "false")
            .execute()
            .await
            .context("Failed to reset has_embedding outside the kept set")?;
        Ok(())
    }

    /// Empty only the chunks (vectors) table.
    ///
    /// Recreates the table with the currently configured dimensions, so this
    /// is also the remediation path when the embedding dimensions change.
    /// Destroys all vectors — only call when a re-embed is about to follow.
    pub async fn clear_chunks(&self) -> Result<()> {
        // One overwrite commit, like `clear_memories`: the table is never
        // absent.
        self.connection
            .create_empty_table(&self.chunks_table_name, self.chunks_schema())
            .mode(CreateTableMode::Overwrite)
            .execute()
            .await
            .context("Failed to recreate LanceDB chunks table")?;

        // Every vector is gone — reset the memories-table `has_embedding`
        // mirror to match. Callers re-embed and re-set it per success;
        // without this, a memory whose re-embed then FAILS (or a crash
        // mid-loop) stays flagged `true` with zero chunks and is scored as
        // "checked, found nothing" (sem = 0.0) instead of "no evidence"
        // (sem = None) until a full reindex rebuilds the flags.
        let table = self.open_table().await?;
        table
            .update()
            .only_if("has_embedding = true")
            .column("has_embedding", "false")
            .execute()
            .await
            .context("Failed to reset has_embedding after chunk clear")?;

        Ok(())
    }

    /// Count uncompacted fragments across both tables.
    ///
    /// Cheap: LanceDB's `stats()` reads fragment metadata only, never row
    /// data, so this is safe to call on a command hot path to decide whether
    /// compaction is due. Callers should treat failures as "no pressure known"
    /// rather than an error — this only ever schedules maintenance.
    pub async fn fragmentation(&self) -> Result<Fragmentation> {
        let mut out = Fragmentation::default();
        for table in [self.open_table().await?, self.open_chunks_table().await?] {
            let stats = table
                .stats()
                .await
                .context("Failed to read LanceDB table statistics")?;
            out.small_fragments += stats.fragment_stats.num_small_fragments;
            out.total_fragments += stats.fragment_stats.num_fragments;
        }
        Ok(out)
    }

    /// Compact small fragments and prune old dataset versions for both the
    /// memories and chunks tables.
    ///
    /// Every mutating LanceDB operation (merge_insert, delete, add) commits a
    /// new immutable dataset version, so without periodic maintenance disk
    /// usage grows monotonically with write count. This runs
    /// `OptimizeAction::All`, which is compaction + version pruning + index
    /// optimization with library defaults. Version pruning keeps versions
    /// newer than 7 days (the lancedb default), which is safe for concurrent
    /// MVCC readers: a reader holding an older-than-7-days snapshot in an
    /// active query would be pathological.
    ///
    /// Returns aggregate statistics across both tables (zeroes when there is
    /// nothing to reclaim). Callers should treat failures as non-fatal —
    /// optimization is maintenance, not correctness.
    pub async fn optimize(&self) -> Result<IndexOptimizeStats> {
        let mut total = IndexOptimizeStats::default();
        let mut tables = vec![
            (self.open_table().await?, "memories"),
            (self.open_chunks_table().await?, "chunks"),
        ];
        // The derived edges table (schema 0.9.0) takes a version per edge
        // write too. Only when it exists — optimize must not create it.
        if let Some(edges) = crate::edge_index::open(&self.connection).await? {
            tables.push((edges, "edges"));
        }
        for (table, label) in tables {
            let stats = table
                .optimize(OptimizeAction::All)
                .await
                .with_context(|| format!("Failed to optimize LanceDB {label} table"))?;
            if let Some(c) = stats.compaction {
                total.fragments_removed += c.fragments_removed;
                total.files_removed += c.files_removed;
            }
            if let Some(p) = stats.prune {
                total.bytes_removed += p.bytes_removed;
                total.old_versions_removed += p.old_versions;
            }
        }

        // Opportunistically build an ANN vector index once the chunks table is
        // large enough that exhaustive flat KNN would dominate query latency.
        // Best-effort, exactly like the compaction/prune loop above: any failure
        // is logged and swallowed — indexing is a scaling optimization, not
        // correctness (search stays exact flat until an index exists). Gated on
        // VECTOR_INDEX_MIN_ROWS so every normal-sized store keeps 100%-recall
        // exact search with unchanged result ordering; only stores past the
        // threshold ever get the approximate index. `optimize` is already the
        // single maintenance entry point (gc / reindex / auto-maintain all call
        // it), so no new call site is needed.
        match self.open_chunks_table().await {
            Ok(chunks) => {
                // Scalar index on the chunks table's `memory_id`, which every
                // single-id lookup filters on (`chunks_for_memory`,
                // `has_chunks`, `delete_chunks`, and `vector_search`'s
                // `restrict_to` prefilter). Built unconditionally — unlike the
                // IVF index below there is no training-set minimum, and a BTree
                // over a high-cardinality string key is cheap.
                //
                // Note this is NOT what fixes the O(n²) in a per-memory read
                // loop: an index removes the row filter, not the per-call table
                // open, manifest read and query plan, and it is stale for rows
                // written since the last `optimize`. `chunks_for_memories` is
                // the fix for that; this helps the lookups that are genuinely
                // single-id.
                if let Err(e) = self.create_chunk_scalar_index().await {
                    tracing::warn!(
                        "optimize: chunk scalar index creation failed (continuing): {e}"
                    );
                }
                match chunks.count_rows(None).await {
                    Ok(rows) if rows >= VECTOR_INDEX_MIN_ROWS => {
                        if let Err(e) = self.create_vector_index().await {
                            tracing::warn!(
                                "optimize: vector index creation failed (continuing): {e}"
                            );
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::warn!("optimize: failed to count chunk rows for indexing: {e}");
                    }
                }
            }
            Err(e) => {
                tracing::warn!("optimize: failed to open chunks table for indexing: {e}");
            }
        }

        Ok(total)
    }

    /// Create an approximate-nearest-neighbor (IVF) index on the chunks table's
    /// `vector` column.
    ///
    /// Idempotent and graceful. Returns `Ok(())` without building anything when
    /// either documented no-op condition holds (both logged at debug):
    /// - the table has fewer than [`IVF_TRAINING_MIN_ROWS`] rows (IVF k-means
    ///   has nothing to cluster), or
    /// - an index already covers the `vector` column.
    ///
    /// Neither "too few rows" nor "already indexed" is ever surfaced as a hard
    /// error, because index creation is a best-effort scaling optimization:
    /// LanceDB falls back to exact flat KNN whenever no index is present, so a
    /// skipped build is a correctness-preserving outcome, not a failure.
    ///
    /// Uses IVF-PQ at/above [`IVF_PQ_MIN_ROWS`] (product-quantized, compact) and
    /// IVF-Flat below it (raw vectors, highest recall — PQ codebook training is
    /// unreliable with too few samples). `num_partitions` follows the LanceDB
    /// default of sqrt(rows), floored to at least 1.
    ///
    /// NOTE: an IVF index makes vector search APPROXIMATE. Callers that must
    /// preserve exact ordering rely on this only being built past
    /// [`VECTOR_INDEX_MIN_ROWS`] (see [`Self::optimize`]); the recall knobs in
    /// [`Self::vector_search`] (`nprobes` + `refine_factor`) keep recall high
    /// once it exists.
    pub async fn create_vector_index(&self) -> Result<()> {
        let table = self.open_chunks_table().await?;

        let rows = table
            .count_rows(None)
            .await
            .context("Failed to count chunk rows before vector indexing")?;
        if rows < IVF_TRAINING_MIN_ROWS {
            tracing::debug!(
                "create_vector_index: {rows} chunk rows < {IVF_TRAINING_MIN_ROWS} IVF training \
                 minimum; keeping exact flat search"
            );
            return Ok(());
        }

        // Idempotent: skip if any index already covers the vector column.
        let existing = table
            .list_indices()
            .await
            .context("Failed to list existing chunk-table indices")?;
        if existing
            .iter()
            .any(|idx| idx.columns.iter().any(|c| c == "vector"))
        {
            tracing::debug!("create_vector_index: vector index already exists; nothing to do");
            return Ok(());
        }

        // num_partitions ≈ sqrt(rows) (the LanceDB default), floored so a table
        // just past the training minimum still gets a sane cluster count.
        let num_partitions = ((rows as f64).sqrt().round() as u32).max(1);

        let index = if rows >= IVF_PQ_MIN_ROWS {
            lancedb::index::Index::IvfPq(
                lancedb::index::vector::IvfPqIndexBuilder::default().num_partitions(num_partitions),
            )
        } else {
            lancedb::index::Index::IvfFlat(
                lancedb::index::vector::IvfFlatIndexBuilder::default()
                    .num_partitions(num_partitions),
            )
        };
        let index_kind = if rows >= IVF_PQ_MIN_ROWS {
            "IVF-PQ"
        } else {
            "IVF-Flat"
        };

        table
            .create_index(&["vector"], index)
            .execute()
            .await
            .context("Failed to create IVF vector index on chunks table")?;
        tracing::debug!(
            "create_vector_index: built {index_kind} index on {rows} chunk rows \
             ({num_partitions} partitions)"
        );
        Ok(())
    }

    /// Columns projected by [`Self::list_for_filtering_where`] and its
    /// expression-driven twin. Kept in one place so the two cannot drift —
    /// `batch_to_for_filtering` reads every one of them by name.
    pub const FILTERING_COLUMNS: &'static [&'static str] = &[
        "id",
        "type",
        "physical",
        "logical",
        "tags",
        "criticality",
        "expires_at",
        "decay",
        "created_at",
        "provenance_source",
        "status",
        "has_embedding",
        "keyword_stems",
        "epistemic",
        "verified_at",
        "generality",
        "origin_task",
        "invalidated_at",
        "watch_paths",
        "audience",
    ];

    fn filtering_columns(proj: FilterProjection) -> Vec<String> {
        Self::FILTERING_COLUMNS
            .iter()
            .filter(|c| proj == FilterProjection::Full || **c != "keyword_stems")
            .map(|c| (*c).to_string())
            .collect()
    }

    /// Scalar-index plan for the memories table: one entry per column that the
    /// retrieval pushdown predicate actually filters on.
    ///
    /// Bitmap for low-cardinality string enums (`type` has 8 values,
    /// `epistemic` and `status` fewer), BTree for the ordered comparisons
    /// (`criticality >= x`, and the rfc3339 `expires_at` / `invalidated_at`
    /// range checks — those columns are lexicographically ordered because
    /// chrono writes a fixed `+00:00` offset).
    ///
    /// Deliberately NOT indexed: `tags` / `physical` / `logical` / `watch_paths`
    /// are JSON-array *strings* in Utf8 columns, not `List<Utf8>`, so LanceDB's
    /// `LabelList` index does not apply to them. See
    /// [`Self::create_tag_search_index`] for the substring route.
    pub const SCALAR_INDEX_PLAN: &'static [(&'static str, ScalarIndexKind)] = &[
        ("type", ScalarIndexKind::Bitmap),
        ("epistemic", ScalarIndexKind::Bitmap),
        ("status", ScalarIndexKind::Bitmap),
        ("criticality", ScalarIndexKind::BTree),
        ("expires_at", ScalarIndexKind::BTree),
        ("invalidated_at", ScalarIndexKind::BTree),
    ];

    /// Build the scalar indexes in [`Self::SCALAR_INDEX_PLAN`] on the memories
    /// table. Returns the column names actually built (already-indexed columns
    /// are skipped, so a second call returns an empty vec).
    ///
    /// Same best-effort contract as [`Self::create_vector_index`]: a scalar
    /// index only ever changes how fast a predicate is evaluated, never which
    /// rows it matches, so a skipped or failed build is correctness-preserving.
    pub async fn create_scalar_indexes(&self) -> Result<Vec<String>> {
        let table = self.open_table().await?;
        let existing = table
            .list_indices()
            .await
            .context("Failed to list existing memories-table indices")?;

        let mut built = Vec::new();
        for (column, kind) in Self::SCALAR_INDEX_PLAN {
            if existing
                .iter()
                .any(|idx| idx.columns.iter().any(|c| c == column))
            {
                continue;
            }
            let index = match kind {
                ScalarIndexKind::Bitmap => lancedb::index::Index::Bitmap(Default::default()),
                ScalarIndexKind::BTree => lancedb::index::Index::BTree(Default::default()),
            };
            table
                .create_index(&[*column], index)
                .execute()
                .await
                .with_context(|| format!("Failed to create {kind:?} index on `{column}`"))?;
            built.push((*column).to_string());
        }
        if !built.is_empty() {
            tracing::debug!("create_scalar_indexes: built indexes on {built:?}");
        }
        Ok(built)
    }

    /// Build a BTree index on the **chunks** table's `memory_id`.
    ///
    /// BTree rather than Bitmap: `memory_id` has one distinct value per
    /// memory, and Bitmap is documented for under ~1000 unique values. Same
    /// idempotent, best-effort contract as the other index builders — an index
    /// only changes how fast a predicate is evaluated, never which rows match,
    /// so a skipped or failed build is correctness-preserving.
    ///
    /// Adds no column and changes no on-disk schema, so it needs no
    /// `CURRENT_SCHEMA_VERSION` bump: existing stores pick it up on their next
    /// `optimize()` (gc / reindex / auto-maintain all call it).
    ///
    /// Returns `false` when an index already covers the column.
    pub async fn create_chunk_scalar_index(&self) -> Result<bool> {
        let table = self.open_chunks_table().await?;
        let existing = table
            .list_indices()
            .await
            .context("Failed to list existing chunks-table indices")?;
        if existing
            .iter()
            .any(|idx| idx.columns.iter().any(|c| c == "memory_id"))
        {
            return Ok(false);
        }
        table
            .create_index(
                &["memory_id"],
                lancedb::index::Index::BTree(Default::default()),
            )
            .execute()
            .await
            .context("Failed to create BTree index on chunks.memory_id")?;
        tracing::debug!("create_chunk_scalar_index: built BTree index on chunks.memory_id");
        Ok(true)
    }

    /// Build an FM (Ferragina–Manzini) substring index on the `tags` column.
    ///
    /// `tags` is persisted as a JSON array string (`["tag-1","group-2"]`), so a
    /// tag test is a substring test for the *quoted* token — `"tag-1"` cannot
    /// spuriously match `"tag-10"` because the closing quote is part of the
    /// needle. That makes `contains(tags, '"tag-1"')` an exact-token predicate
    /// LanceDB can push down, which is what this index accelerates.
    ///
    /// Returns `false` when an index already covers the column.
    pub async fn create_tag_search_index(&self) -> Result<bool> {
        let table = self.open_table().await?;
        let existing = table
            .list_indices()
            .await
            .context("Failed to list existing memories-table indices")?;
        if existing
            .iter()
            .any(|idx| idx.columns.iter().any(|c| c == "tags"))
        {
            return Ok(false);
        }
        table
            .create_index(&["tags"], lancedb::index::Index::Fm(Default::default()))
            .execute()
            .await
            .context("Failed to create FM index on `tags`")?;
        Ok(true)
    }

    /// The SQL predicate that tests whether `tags` contains `tag`, matching the
    /// JSON encoding written by [`Self::entries_to_batch`].
    ///
    /// Paired with [`Self::create_tag_search_index`]; correct with or without
    /// the index (it only changes speed).
    pub fn tag_contains_predicate(tag: &str) -> String {
        lancedb::expr::expr_to_sql_string(&Self::tag_contains_expr(tag)).unwrap_or_else(|_| {
            // Unreachable in practice — rendering `contains(col, <string
            // literal>)` has nothing to fail on. It is a fallback rather than
            // an `expect` because `tag` is user-supplied, and this crate's
            // contract is that no user-derived input can panic a public
            // function (the same property `fuzz/` asserts elsewhere). The
            // literal is quoted by the shared `sql::sql_str`.
            let json_token = serde_json::to_string(tag).unwrap_or_else(|_| format!("\"{tag}\""));
            format!("contains(tags, {})", crate::sql::sql_str(&json_token))
        })
    }

    /// Expression form of [`Self::tag_contains_predicate`]. The needle is the
    /// tag as `serde_json` would have written it inside the array — including
    /// the surrounding quotes, which is what makes it an exact-token match.
    pub(crate) fn tag_contains_expr(tag: &str) -> lancedb::expr::DfExpr {
        let json_token = serde_json::to_string(tag).unwrap_or_else(|_| format!("\"{tag}\""));
        lancedb::expr::contains(col("tags"), lit(json_token))
    }

    /// [`Self::list_for_filtering_where`] driven by a type-safe Datafusion
    /// expression instead of a hand-built SQL string.
    ///
    /// Same rows, same order; the difference is that the predicate carries its
    /// literals as typed values, so no caller has to get `'`-escaping right.
    /// Tests only; production code goes through the projected variant.
    #[cfg(test)]
    pub(crate) async fn list_for_filtering_where_expr(
        &self,
        predicate: lancedb::expr::DfExpr,
    ) -> Result<Vec<IndexForFiltering>> {
        self.list_for_filtering_where_expr_projected(predicate, FilterProjection::Full)
            .await
    }

    /// The filtering rows that match a typed DataFusion expression, with the
    /// columns `proj` chooses. Same rows and order as
    /// [`Self::list_for_filtering_where`]; the literals are typed values, so no
    /// caller has to get `'`-escaping right.
    pub(crate) async fn list_for_filtering_where_expr_projected(
        &self,
        predicate: lancedb::expr::DfExpr,
        proj: FilterProjection,
    ) -> Result<Vec<IndexForFiltering>> {
        let table = self.open_table().await?;
        let query = table
            .query()
            .select(crate::lance_index::project_columns(
                Self::filtering_columns(proj),
            ))
            .only_if_expr(predicate);

        let mut stream = query
            .execute()
            .await
            .context("Failed to query LanceDB table with expression filter")?;

        let mut entries = Vec::new();
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.context("Failed to read batch")?;
            entries.extend(batch_to_for_filtering(&batch)?);
        }
        Ok(entries)
    }

    // ---- Arrow conversion helpers ----

    fn entry_to_batch(&self, entry: &IndexEntry) -> Result<RecordBatch> {
        self.entries_to_batch(std::slice::from_ref(entry))
    }

    /// Build one RecordBatch holding every entry (columnar, N rows).
    fn entries_to_batch(&self, entries: &[IndexEntry]) -> Result<RecordBatch> {
        let n = entries.len();
        let mut ids = Vec::with_capacity(n);
        let mut summaries = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut statuses = Vec::with_capacity(n);
        let mut provenances = Vec::with_capacity(n);
        let mut visibilities = Vec::with_capacity(n);
        let mut criticalities = Vec::with_capacity(n);
        let mut confidences = Vec::with_capacity(n);
        let mut physicals: Vec<std::borrow::Cow<'static, str>> = Vec::with_capacity(n);
        let mut logicals: Vec<std::borrow::Cow<'static, str>> = Vec::with_capacity(n);
        let mut tags: Vec<std::borrow::Cow<'static, str>> = Vec::with_capacity(n);
        let mut created_ats = Vec::with_capacity(n);
        let mut updated_ats = Vec::with_capacity(n);
        let mut expires_ats: Vec<Option<String>> = Vec::with_capacity(n);
        let mut decays: Vec<Option<String>> = Vec::with_capacity(n);
        let mut has_embeddings = Vec::with_capacity(n);
        let mut keyword_stems = Vec::with_capacity(n);
        let mut epistemics = Vec::with_capacity(n);
        let mut verified_ats: Vec<Option<String>> = Vec::with_capacity(n);
        let mut generalities = Vec::with_capacity(n);
        let mut origin_tasks: Vec<Option<&str>> = Vec::with_capacity(n);
        let mut valid_froms: Vec<Option<String>> = Vec::with_capacity(n);
        let mut invalidated_ats: Vec<Option<String>> = Vec::with_capacity(n);
        let mut watch_paths_col: Vec<std::borrow::Cow<'static, str>> = Vec::with_capacity(n);
        let mut audiences: Vec<Option<String>> = Vec::with_capacity(n);
        let mut source_sessions_col: Vec<std::borrow::Cow<'static, str>> = Vec::with_capacity(n);
        let mut content_sha256s: Vec<Option<&str>> = Vec::with_capacity(n);
        let mut content_lens: Vec<Option<u64>> = Vec::with_capacity(n);

        for entry in entries {
            // Borrowed: the arrays copy the bytes into their own buffers, so
            // owned per-row Strings would only be built to be dropped.
            ids.push(entry.id.as_str());
            summaries.push(entry.summary.as_str());
            types.push(entry.type_.as_str());
            statuses.push(entry.status.as_str());
            provenances.push(entry.provenance_source.as_str());
            visibilities.push(entry.visibility.as_str());
            criticalities.push(entry.criticality);
            confidences.push(entry.confidence);
            physicals.push(serialize_str_vec_json(
                &entry.physical,
                "Failed to serialize physical",
            )?);
            logicals.push(serialize_str_vec_json(
                &entry.logical,
                "Failed to serialize logical",
            )?);
            tags.push(serialize_str_vec_json(
                &entry.tags,
                "Failed to serialize tags",
            )?);
            created_ats.push(entry.created_at.to_rfc3339());
            updated_ats.push(entry.updated_at.to_rfc3339());
            expires_ats.push(entry.expires_at.map(|dt| dt.to_rfc3339()));
            decays.push(match &entry.decay {
                Some(d) => Some(serde_json::to_string(d).context("Failed to serialize decay")?),
                None => None,
            });
            has_embeddings.push(entry.has_embedding);
            keyword_stems.push(
                serde_json::to_string(&entry.keyword_stems)
                    .context("Failed to serialize keyword stems")?,
            );
            epistemics.push(entry.epistemic.as_str());
            verified_ats.push(entry.verified_at.map(|dt| dt.to_rfc3339()));
            generalities.push(entry.generality.as_str());
            origin_tasks.push(entry.origin_task.as_deref());
            valid_froms.push(entry.valid_from.map(|dt| dt.to_rfc3339()));
            invalidated_ats.push(entry.invalidated_at.map(|dt| dt.to_rfc3339()));
            watch_paths_col.push(serialize_str_vec_json(
                &entry.watch_paths,
                "Failed to serialize watch_paths",
            )?);
            audiences.push(match &entry.audience {
                Some(a) => Some(serde_json::to_string(a).context("Failed to serialize audience")?),
                None => None,
            });
            source_sessions_col.push(serialize_str_vec_json(
                &entry.source_sessions,
                "Failed to serialize source_sessions",
            )?);
            content_sha256s.push(entry.content_sha256.as_deref());
            content_lens.push(entry.content_len);
        }

        let batch = RecordBatch::try_new(
            self.memories_schema(),
            vec![
                Arc::new(StringArray::from(ids)) as ArrayRef,
                Arc::new(StringArray::from(summaries)) as ArrayRef,
                Arc::new(StringArray::from(types)) as ArrayRef,
                Arc::new(StringArray::from(statuses)) as ArrayRef,
                Arc::new(StringArray::from(provenances)) as ArrayRef,
                Arc::new(StringArray::from(visibilities)) as ArrayRef,
                Arc::new(Float64Array::from(criticalities)) as ArrayRef,
                Arc::new(Float64Array::from(confidences)) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    physicals.iter().map(std::borrow::Cow::as_ref),
                )) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    logicals.iter().map(std::borrow::Cow::as_ref),
                )) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    tags.iter().map(std::borrow::Cow::as_ref),
                )) as ArrayRef,
                Arc::new(StringArray::from(created_ats)) as ArrayRef,
                Arc::new(StringArray::from(updated_ats)) as ArrayRef,
                Arc::new(StringArray::from(expires_ats)) as ArrayRef,
                Arc::new(StringArray::from(decays)) as ArrayRef,
                Arc::new(BooleanArray::from(has_embeddings)) as ArrayRef,
                Arc::new(StringArray::from(keyword_stems)) as ArrayRef,
                Arc::new(StringArray::from(epistemics)) as ArrayRef,
                Arc::new(StringArray::from(verified_ats)) as ArrayRef,
                Arc::new(StringArray::from(generalities)) as ArrayRef,
                Arc::new(StringArray::from(origin_tasks)) as ArrayRef,
                Arc::new(StringArray::from(valid_froms)) as ArrayRef,
                Arc::new(StringArray::from(invalidated_ats)) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    watch_paths_col.iter().map(std::borrow::Cow::as_ref),
                )) as ArrayRef,
                Arc::new(StringArray::from(audiences)) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    source_sessions_col.iter().map(std::borrow::Cow::as_ref),
                )) as ArrayRef,
                Arc::new(StringArray::from(content_sha256s)) as ArrayRef,
                Arc::new(UInt64Array::from(content_lens)) as ArrayRef,
            ],
        )
        .context("Failed to create RecordBatch")?;

        // `RecordBatch::try_new` validates the array count against the schema
        // at RUNTIME, not compile time, so a column added to
        // `memories_schema()` without a matching builder above fails every
        // `create` rather than the build. Fail loudly in debug so a test — any
        // test — catches it, instead of only the one that happens to write.
        debug_assert_eq!(
            batch.num_columns(),
            self.memories_schema().fields().len(),
            "entries_to_batch must supply exactly one array per memories_schema() field"
        );

        Ok(batch)
    }
}

#[inline]
fn serialize_str_vec_json(
    values: &[String],
    ctx: &'static str,
) -> Result<std::borrow::Cow<'static, str>> {
    if values.is_empty() {
        return Ok(std::borrow::Cow::Borrowed("[]"));
    }
    Ok(std::borrow::Cow::Owned(
        serde_json::to_string(values).context(ctx)?,
    ))
}

#[cold]
#[inline(never)]
fn parse_json_str_vec_slow(raw: &str, ctx: &'static str) -> Result<Vec<String>> {
    serde_json::from_str(raw).context(ctx)
}

/// Fast path for JSON string-array columns (`physical`, `logical`, `tags`,
/// `watch_paths`): avoids `serde_json` for `"[]"` and single-element unescaped
/// arrays `["..."]`, falling back to `serde_json::from_str` for everything else.
#[inline]
fn parse_json_str_vec(raw: &str, ctx: &'static str) -> Result<Vec<String>> {
    let bytes = raw.as_bytes();
    if bytes == b"[]" {
        return Ok(Vec::new());
    }
    if bytes.len() >= 4
        && bytes[0] == b'['
        && bytes[1] == b'"'
        && bytes[bytes.len() - 2] == b'"'
        && bytes[bytes.len() - 1] == b']'
    {
        let inner = &bytes[2..bytes.len() - 2];
        if memchr::memchr2(b'"', b'\\', inner).is_none() && !inner.iter().any(|&b| b < 0x20) {
            return Ok(vec![raw[2..raw.len() - 2].to_string()]);
        }
    }
    parse_json_str_vec_slow(raw, ctx)
}

#[cold]
#[inline(never)]
fn parse_rfc3339_utc_slow(s: &str, ctx: &'static str) -> Result<DateTime<Utc>> {
    Ok(chrono::DateTime::parse_from_rfc3339(s)
        .context(ctx)?
        .with_timezone(&Utc))
}

#[inline]
fn parse_2_digits(b: &[u8]) -> Option<u32> {
    let d0 = b[0].wrapping_sub(b'0');
    let d1 = b[1].wrapping_sub(b'0');
    if d0 < 10 && d1 < 10 {
        Some(u32::from(d0) * 10 + u32::from(d1))
    } else {
        None
    }
}

/// Fast path for UTC RFC 3339 timestamps written by `DateTime::to_rfc3339`
/// (`YYYY-MM-DDTHH:MM:SS[.fffffffff](Z|+00:00)`), falling back to chrono for
/// non-UTC offsets or unusual forms.
#[inline]
fn parse_rfc3339_utc_fast(s: &str, ctx: &'static str) -> Result<DateTime<Utc>> {
    let b = s.as_bytes();
    if b.len() >= 20
        && b[4] == b'-'
        && b[7] == b'-'
        && (b[10] == b'T' || b[10] == b't')
        && b[13] == b':'
        && b[16] == b':'
    {
        if let (Some(y0), Some(y1), Some(mo), Some(d), Some(h), Some(mi), Some(se)) = (
            parse_2_digits(&b[0..2]),
            parse_2_digits(&b[2..4]),
            parse_2_digits(&b[5..7]),
            parse_2_digits(&b[8..10]),
            parse_2_digits(&b[11..13]),
            parse_2_digits(&b[14..16]),
            parse_2_digits(&b[17..19]),
        ) {
            let mut idx = 19usize;
            let mut nanos = 0u32;
            let mut frac_ok = true;
            if idx < b.len() && b[idx] == b'.' {
                idx += 1;
                let frac_start = idx;
                let mut scale = 100_000_000u32;
                while idx < b.len() {
                    let dig = b[idx].wrapping_sub(b'0');
                    if dig >= 10 {
                        break;
                    }
                    if scale > 0 {
                        nanos += u32::from(dig) * scale;
                        scale /= 10;
                    } else {
                        frac_ok = false;
                        break;
                    }
                    idx += 1;
                }
                if idx == frac_start {
                    frac_ok = false;
                }
            }
            let tail = &b[idx..];
            if frac_ok && (tail == b"Z" || tail == b"z" || tail == b"+00:00") {
                let year = (y0 * 100 + y1) as i32;
                if let Some(dt) = chrono::NaiveDate::from_ymd_opt(year, mo, d)
                    .and_then(|date| date.and_hms_nano_opt(h, mi, se, nanos))
                {
                    return Ok(dt.and_utc());
                }
            }
        }
    }
    parse_rfc3339_utc_slow(s, ctx)
}

#[cold]
#[inline(never)]
fn warn_bad_decay_json(id: &str, err: &serde_json::Error) {
    tracing::warn!(
        "ignoring unparseable decay JSON for memory {} (scoring it undecayed; \
         fix the memory file and reindex): {}",
        id,
        err
    );
}

#[cold]
#[inline(never)]
fn warn_bad_audience_json(id: &str, err: &serde_json::Error) {
    tracing::warn!(
        "ignoring unparseable audience JSON for memory {} (treating it as \
         unrestricted; fix the memory file and reindex): {}",
        id,
        err
    );
}

/// Convert a RecordBatch to a Vec of IndexSummary (7 columns).
fn batch_to_summaries(batch: &RecordBatch) -> Result<Vec<IndexSummary>> {
    let ids = batch
        .column_by_name("id")
        .context("Missing 'id' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'id'")?;
    let types = batch
        .column_by_name("type")
        .context("Missing 'type' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'type'")?;
    let statuses = batch
        .column_by_name("status")
        .context("Missing 'status' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'status'")?;
    let logicals = batch
        .column_by_name("logical")
        .context("Missing 'logical' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'logical'")?;
    let criticalities = batch
        .column_by_name("criticality")
        .context("Missing 'criticality' column")?
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("Failed to cast 'criticality'")?;
    let created_ats = batch
        .column_by_name("created_at")
        .context("Missing 'created_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'created_at'")?;
    let expires_ats = batch
        .column_by_name("expires_at")
        .context("Missing 'expires_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'expires_at'")?;

    let mut entries = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        let logical = parse_json_str_vec(logicals.value(i), "Failed to parse logical scope JSON")?;
        let created_at =
            parse_rfc3339_utc_fast(created_ats.value(i), "Failed to parse created_at")?;
        let expires_at: Option<DateTime<Utc>> = if expires_ats.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                expires_ats.value(i),
                "Failed to parse expires_at",
            )?)
        };

        entries.push(IndexSummary {
            id: ids.value(i).to_string(),
            type_: parse_memory_type(types.value(i))?,
            status: parse_status(statuses.value(i))?,
            logical,
            criticality: criticalities.value(i),
            created_at,
            expires_at,
        });
    }
    Ok(entries)
}

/// Convert a RecordBatch to a Vec of IndexFilterable (15 columns).
fn batch_to_filterable(batch: &RecordBatch) -> Result<Vec<IndexFilterable>> {
    let ids = batch
        .column_by_name("id")
        .context("Missing 'id' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'id'")?;
    let epistemics = batch
        .column_by_name("epistemic")
        .context("Missing 'epistemic' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'epistemic'")?;
    let summaries = batch
        .column_by_name("summary")
        .context("Missing 'summary' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'summary'")?;
    let types = batch
        .column_by_name("type")
        .context("Missing 'type' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'type'")?;
    let statuses = batch
        .column_by_name("status")
        .context("Missing 'status' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'status'")?;
    let visibilities = batch
        .column_by_name("visibility")
        .context("Missing 'visibility' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'visibility'")?;
    let criticalities = batch
        .column_by_name("criticality")
        .context("Missing 'criticality' column")?
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("Failed to cast 'criticality'")?;
    let physicals = batch
        .column_by_name("physical")
        .context("Missing 'physical' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'physical'")?;
    let logicals = batch
        .column_by_name("logical")
        .context("Missing 'logical' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'logical'")?;
    let tags_col = batch
        .column_by_name("tags")
        .context("Missing 'tags' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'tags'")?;
    let created_ats = batch
        .column_by_name("created_at")
        .context("Missing 'created_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'created_at'")?;
    let updated_ats = batch
        .column_by_name("updated_at")
        .context("Missing 'updated_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'updated_at'")?;
    let expires_ats = batch
        .column_by_name("expires_at")
        .context("Missing 'expires_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'expires_at'")?;
    let valid_froms = batch
        .column_by_name("valid_from")
        .context("Missing 'valid_from' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'valid_from'")?;
    let invalidated_ats_col = batch
        .column_by_name("invalidated_at")
        .context("Missing 'invalidated_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'invalidated_at'")?;

    let mut entries = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        let physical =
            parse_json_str_vec(physicals.value(i), "Failed to parse physical scope JSON")?;
        let logical = parse_json_str_vec(logicals.value(i), "Failed to parse logical scope JSON")?;
        let tags = parse_json_str_vec(tags_col.value(i), "Failed to parse tags JSON")?;
        let created_at =
            parse_rfc3339_utc_fast(created_ats.value(i), "Failed to parse created_at")?;
        let updated_at =
            parse_rfc3339_utc_fast(updated_ats.value(i), "Failed to parse updated_at")?;
        let expires_at: Option<DateTime<Utc>> = if expires_ats.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                expires_ats.value(i),
                "Failed to parse expires_at",
            )?)
        };
        let valid_from: Option<DateTime<Utc>> = if valid_froms.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                valid_froms.value(i),
                "Failed to parse valid_from",
            )?)
        };
        let invalidated_at: Option<DateTime<Utc>> = if invalidated_ats_col.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                invalidated_ats_col.value(i),
                "Failed to parse invalidated_at",
            )?)
        };

        entries.push(IndexFilterable {
            id: ids.value(i).to_string(),
            type_: parse_memory_type(types.value(i))?,
            epistemic: parse_epistemic(epistemics.value(i))?,
            summary: summaries.value(i).to_string(),
            physical,
            logical,
            tags,
            criticality: criticalities.value(i),
            status: parse_status(statuses.value(i))?,
            visibility: parse_visibility(visibilities.value(i))?,
            created_at,
            updated_at,
            expires_at,
            valid_from,
            invalidated_at,
        });
    }
    Ok(entries)
}

/// Convert a RecordBatch to a Vec of IndexForFiltering (18 columns).
fn batch_to_for_filtering(batch: &RecordBatch) -> Result<Vec<IndexForFiltering>> {
    let ids = batch
        .column_by_name("id")
        .context("Missing 'id' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'id'")?;
    let types = batch
        .column_by_name("type")
        .context("Missing 'type' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'type'")?;
    let physicals = batch
        .column_by_name("physical")
        .context("Missing 'physical' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'physical'")?;
    let logicals = batch
        .column_by_name("logical")
        .context("Missing 'logical' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'logical'")?;
    let tags_col = batch
        .column_by_name("tags")
        .context("Missing 'tags' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'tags'")?;
    let criticalities = batch
        .column_by_name("criticality")
        .context("Missing 'criticality' column")?
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("Failed to cast 'criticality'")?;
    let expires_ats = batch
        .column_by_name("expires_at")
        .context("Missing 'expires_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'expires_at'")?;
    let decays = batch
        .column_by_name("decay")
        .context("Missing 'decay' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'decay'")?;
    let created_ats = batch
        .column_by_name("created_at")
        .context("Missing 'created_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'created_at'")?;
    let provenances = batch
        .column_by_name("provenance_source")
        .context("Missing 'provenance_source' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'provenance_source'")?;
    let statuses = batch
        .column_by_name("status")
        .context("Missing 'status' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'status'")?;
    let has_embeddings = batch
        .column_by_name("has_embedding")
        .context("Missing 'has_embedding' column")?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .context("Failed to cast 'has_embedding'")?;
    // Absent on a store that has not yet migrated to v0.5.0. Treated as "no
    // cache" rather than an error: the scorer recomputes, so the only cost is
    // the speed this column exists to buy.
    let keyword_stems = batch
        .column_by_name("keyword_stems")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>());
    let epistemics = batch
        .column_by_name("epistemic")
        .context("Missing 'epistemic' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'epistemic'")?;
    let verified_ats = batch
        .column_by_name("verified_at")
        .context("Missing 'verified_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'verified_at'")?;
    let generalities = batch
        .column_by_name("generality")
        .context("Missing 'generality' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'generality'")?;
    let origin_tasks = batch
        .column_by_name("origin_task")
        .context("Missing 'origin_task' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'origin_task'")?;
    let invalidated_ats = batch
        .column_by_name("invalidated_at")
        .context("Missing 'invalidated_at' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'invalidated_at'")?;
    let watch_paths_col = batch
        .column_by_name("watch_paths")
        .context("Missing 'watch_paths' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'watch_paths'")?;
    let audience_col = batch
        .column_by_name("audience")
        .context("Missing 'audience' column")?
        .as_any()
        .downcast_ref::<StringArray>()
        .context("Failed to cast 'audience'")?;

    let mut entries = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        let physical =
            parse_json_str_vec(physicals.value(i), "Failed to parse physical scope JSON")?;
        let logical = parse_json_str_vec(logicals.value(i), "Failed to parse logical scope JSON")?;
        let tags = parse_json_str_vec(tags_col.value(i), "Failed to parse tags JSON")?;
        let expires_at: Option<DateTime<Utc>> = if expires_ats.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                expires_ats.value(i),
                "Failed to parse expires_at",
            )?)
        };
        // Degrade a bad row, don't brick the store: memory files are
        // untrusted input, and a hand-edited `floor = nan` survives the
        // write side (serde_json emits non-finite floats as `null` without
        // error) but fails deserialization here. Erroring would fail the
        // whole batch — and this function feeds `list_for_filtering`, the
        // entry point of EVERY retrieval — so one corrupt memory file would
        // take down every query on the store with an error naming no
        // memory. Score the row as undecayed instead and say which one.
        let decay = if decays.is_null(i) {
            engram_types::CompactDecay::None
        } else {
            match serde_json::from_str::<Decay>(decays.value(i)) {
                Ok(d) => engram_types::CompactDecay::from_decay(Some(&d)),
                Err(e) => {
                    warn_bad_decay_json(ids.value(i), &e);
                    engram_types::CompactDecay::None
                }
            }
        };
        let created_at =
            parse_rfc3339_utc_fast(created_ats.value(i), "Failed to parse created_at")?;
        let verified_at: Option<DateTime<Utc>> = if verified_ats.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                verified_ats.value(i),
                "Failed to parse verified_at",
            )?)
        };
        let invalidated_at: Option<DateTime<Utc>> = if invalidated_ats.is_null(i) {
            None
        } else {
            Some(parse_rfc3339_utc_fast(
                invalidated_ats.value(i),
                "Failed to parse invalidated_at",
            )?)
        };
        let watch_paths =
            parse_json_str_vec(watch_paths_col.value(i), "Failed to parse watch_paths JSON")?;
        // Nullable JSON; a hand-edited unparseable value degrades to "no
        // audience restriction" rather than bricking every query on the store
        // (mirrors the `decay` degrade-don't-brick handling above).
        let audience: Option<Vec<String>> = if audience_col.is_null(i) {
            None
        } else {
            match serde_json::from_str(audience_col.value(i)) {
                Ok(a) => Some(a),
                Err(e) => {
                    warn_bad_audience_json(ids.value(i), &e);
                    None
                }
            }
        };

        entries.push(IndexForFiltering {
            id: ids.value(i).to_string(),
            type_: parse_memory_type(types.value(i))?,
            physical,
            logical,
            tags,
            criticality: criticalities.value(i),
            expires_at,
            decay,
            created_at,
            provenance_source: parse_provenance_source(provenances.value(i))?,
            status: parse_status(statuses.value(i))?,
            has_embedding: has_embeddings.value(i),
            epistemic: parse_epistemic(epistemics.value(i))?,
            verified_at,
            generality: parse_generality(generalities.value(i))?,
            origin_task: if origin_tasks.is_null(i) {
                None
            } else {
                Some(origin_tasks.value(i).to_string())
            },
            invalidated_at,
            watch_paths,
            audience,
            // A malformed value is treated the same as an absent one: the
            // scorer recomputes. Failing the whole query because a derived
            // cache did not parse would trade a speed loss for an outage.
            keyword_stems: keyword_stems.and_then(|col| {
                if col.is_null(i) {
                    None
                } else {
                    serde_json::from_str(col.value(i)).ok().map(Arc::new)
                }
            }),
        });
    }
    Ok(entries)
}

/// Project a query onto plain, top-level columns.
///
/// Equivalent to `Select::Columns(names)`, without its cost. `Select::Columns`
/// hands each name to lance backtick-quoted (`` `type` ``), and lance's
/// planner only short-cuts a name that matches a field as written: a quoted
/// one goes through the full SQL parser and a schema conversion per column,
/// which was ~20% of every query's allocations (and ~40% of a scope-only
/// one's) for a 20-column projection. `Select::Dynamic` with the bare name as
/// its own expression takes that short-cut and yields the same column under
/// the same name. Only for names that are a plain field: no dots, no
/// expressions — every caller in this crate passes literal column names.
pub(crate) fn project_columns(names: Vec<String>) -> Select {
    Select::Dynamic(names.into_iter().map(|n| (n.clone(), n)).collect())
}

// ---- String parsing helpers ----

fn parse_memory_type(s: &str) -> Result<MemoryType> {
    // Tolerant: a newer binary's type reads as `MemoryType::Other`, or every
    // list and filter on a store holding one would fail.
    // A name that cannot be interned degrades to a placeholder rather than
    // failing every list and query of the store (the row is derived and
    // never written back).
    Ok(MemoryType::from_stored(s)
        .unwrap_or(MemoryType::Other(engram_types::UnknownType::UNREADABLE)))
}

fn parse_status(s: &str) -> Result<Status> {
    match s {
        "active" => Ok(Status::Active),
        "challenged" => Ok(Status::Challenged),
        "needsreview" | "needs_review" => Ok(Status::NeedsReview),
        _ => anyhow::bail!("Unknown status: {}", s),
    }
}

fn parse_epistemic(s: &str) -> Result<Epistemic> {
    match s {
        "fact" => Ok(Epistemic::Fact),
        "observation" => Ok(Epistemic::Observation),
        "decision" => Ok(Epistemic::Decision),
        _ => anyhow::bail!("Unknown epistemic class: {}", s),
    }
}

fn parse_generality(s: &str) -> Result<Generality> {
    match s {
        "project" => Ok(Generality::Project),
        "task" => Ok(Generality::Task),
        _ => anyhow::bail!("Unknown generality: {}", s),
    }
}

fn parse_visibility(s: &str) -> Result<Visibility> {
    match s {
        "shared" => Ok(Visibility::Shared),
        "personal" => Ok(Visibility::Personal),
        _ => anyhow::bail!("Unknown visibility: {}", s),
    }
}

fn parse_provenance_source(s: &str) -> Result<ProvenanceSource> {
    match s {
        "human" => Ok(ProvenanceSource::Human),
        "agent" => Ok(ProvenanceSource::Agent),
        "inferred" => Ok(ProvenanceSource::Inferred),
        "imported" => Ok(ProvenanceSource::Imported),
        _ => anyhow::bail!("Unknown provenance source: {}", s),
    }
}

/// Read counters for the tests that pin how many index reads a write makes.
/// Process-wide, which nextest's process-per-test model makes per-test.
#[cfg(test)]
pub(crate) mod test_counters {
    use std::sync::atomic::AtomicUsize;
    /// `id_exists` + `find_ids_by_prefix`.
    pub(crate) static ID_PROBES: AtomicUsize = AtomicUsize::new(0);
    /// `has_chunks`.
    pub(crate) static CHUNK_PROBES: AtomicUsize = AtomicUsize::new(0);
    /// `count_and_logical_scopes` (the full `logical` column scan).
    pub(crate) static STATS_SCANS: AtomicUsize = AtomicUsize::new(0);
}

/// Fold one chunk's distance into its memory's best score (the max over its
/// chunks), as [`LanceIndex::vector_search`] ranks memories.
fn fold_chunk_score(score_map: &mut HashMap<String, f64>, memory_id: String, distance: f32) {
    let score = 1.0 / (1.0 + distance as f64);
    let entry = score_map.entry(memory_id).or_insert(0.0);
    if score > *entry {
        *entry = score;
    }
}

/// The memories by score, best first, cut at `limit`.
fn rank_vector_matches(score_map: HashMap<String, f64>, limit: usize) -> Vec<VectorMatch> {
    let mut matches: Vec<VectorMatch> = score_map
        .into_iter()
        .map(|(id, score)| VectorMatch { id, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    matches.truncate(limit);
    matches
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    /// Library code projects through [`project_columns`], never
    /// `Select::Columns`, whose per-column SQL parse was the largest single
    /// allocation cost on the query path (allocation audit, change c1).
    /// Comments may name it; code may not.
    #[test]
    fn no_library_code_projects_with_select_columns() {
        fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        rust_files(&root.join("src"), &mut files);
        let Ok(crates) = std::fs::read_dir(root.join("crates")) else {
            panic!("crates/ not found from {}", root.display());
        };
        for krate in crates.flatten() {
            rust_files(&krate.path().join("src"), &mut files);
        }
        assert!(
            files.len() > 50,
            "scan found too few files: {}",
            files.len()
        );
        let needle = concat!("Select::", "Columns");
        let mut hits = Vec::new();
        for file in &files {
            let text = std::fs::read_to_string(file).unwrap();
            for (n, line) in text.lines().enumerate() {
                let code = line.trim_start();
                if !code.starts_with("//") && code.contains(needle) {
                    hits.push(format!("{}:{}", file.display(), n + 1));
                }
            }
        }
        assert!(
            hits.is_empty(),
            "use project_columns instead of {needle}: {hits:?}"
        );
    }

    fn create_test_entry(id: &str) -> IndexEntry {
        let memory = Memory {
            id: id.to_string(),
            type_: MemoryType::Decision,
            epistemic: MemoryType::Decision.default_epistemic(),
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            summary: "Test summary".to_string(),
            title: None,
            content: "Test content".to_string(),
            details: None,
            physical: vec!["/".to_string()],
            logical: vec!["test.module".to_string()],
            tags: vec!["test".to_string()],
            criticality: 0.7,
            decay: None,
            provenance: Provenance::human(),
            confidence: 0.9,
            supersedes: vec![],
            status: Status::Active,
            visibility: Visibility::Shared,
            audience: None,
            source_sessions: vec![],
            challenges: vec![],
            links: vec![],
            verified_at: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            accessed_at: Utc::now(),
            expires_at: None,
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        };
        IndexEntry::without_digest(&memory)
    }

    #[tokio::test]
    async fn no_stems_projection_matches_full_except_stems() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();
        for n in 0..5 {
            let mut entry = create_test_entry(&format!("p-{n}"));
            entry.watch_paths = vec![format!("src/{n}.rs")];
            entry.tags = vec![format!("tag{n}")];
            lance.upsert(&entry).await.unwrap();
        }
        let full = lance
            .list_for_filtering_where_projected(None, FilterProjection::Full)
            .await
            .unwrap();
        let lean = lance
            .list_for_filtering_where_projected(None, FilterProjection::NoStems)
            .await
            .unwrap();
        assert_eq!(full.len(), 5);
        assert!(full.iter().all(|e| e.keyword_stems.is_some()));
        assert!(lean.iter().all(|e| e.keyword_stems.is_none()));
        let without_stems = |rows: Vec<IndexForFiltering>| -> Vec<String> {
            let mut out: Vec<String> = rows
                .into_iter()
                .map(|mut e| {
                    e.keyword_stems = None;
                    format!("{e:?}")
                })
                .collect();
            out.sort();
            out
        };
        assert_eq!(without_stems(full), without_stems(lean));
    }

    /// The row cache returns what a fresh full scan returns, and a write
    /// (a new table version) is seen by the next read.
    #[tokio::test]
    async fn the_row_cache_follows_the_table_version() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();
        let debug = |rows: Vec<IndexForFiltering>| -> Vec<String> {
            // `KeywordStems::content` is a hash map: its Debug order varies.
            let mut out: Vec<String> = rows
                .into_iter()
                .map(|mut e| {
                    let stems = e.keyword_stems.take().map(|s| {
                        let content: std::collections::BTreeMap<_, _> = s.content.iter().collect();
                        format!("{:?} {:?} {content:?} {}", s.summary, s.tags, s.content_len)
                    });
                    format!("{e:?} {stems:?}")
                })
                .collect();
            out.sort();
            out
        };
        assert!(lance.list_for_filtering_cached().await.unwrap().is_none());
        crate::row_cache::set_enabled(true);
        for n in 0..3 {
            lance
                .upsert(&create_test_entry(&format!("c-{n}")))
                .await
                .unwrap();
        }
        let scan = || async {
            lance
                .list_for_filtering_where_projected(None, FilterProjection::Full)
                .await
                .unwrap()
        };
        let first = lance.list_for_filtering_cached().await.unwrap().unwrap();
        let again = lance.list_for_filtering_cached().await.unwrap().unwrap();
        assert_eq!(debug(first), debug(scan().await));
        assert_eq!(debug(again), debug(scan().await));
        lance.upsert(&create_test_entry("c-new")).await.unwrap();
        let after = lance.list_for_filtering_cached().await.unwrap().unwrap();
        assert_eq!(after.len(), 4);
        assert_eq!(debug(after), debug(scan().await));
        lance.delete("c-0").await.unwrap();
        let deleted = lance.list_for_filtering_cached().await.unwrap().unwrap();
        assert_eq!(debug(deleted), debug(scan().await));
        crate::row_cache::set_enabled(false);
    }

    #[tokio::test]
    async fn test_lance_index_creation() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await;
        assert!(lance.is_ok());
    }

    #[tokio::test]
    async fn test_upsert_and_list() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let entry = create_test_entry("test-1");
        lance.upsert(&entry).await.unwrap();

        let entries = lance.list_filterable().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, "test-1");
        assert_eq!(entries[0].summary, "Test summary");
        assert_eq!(entries[0].visibility, Visibility::Shared);
        assert_eq!(entries[0].epistemic, engram_types::Epistemic::Decision);
    }

    /// §5.4: the filterable projection must carry the epistemic class so list
    /// output can include it (json: always; pretty: off-diagonal tag).
    #[tokio::test]
    async fn test_list_filterable_carries_off_diagonal_epistemic() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let mut entry = create_test_entry("test-offdiag");
        entry.epistemic = engram_types::Epistemic::Observation;
        lance.upsert(&entry).await.unwrap();

        let entries = lance.list_filterable().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].epistemic, engram_types::Epistemic::Observation);
    }

    /// Schema v0.4.0: the `audience` column must survive the write→read round
    /// trip through the filtering projection (where the multi-store fan-in reads
    /// it), including the None case that stores a null cell.
    #[tokio::test]
    async fn test_audience_roundtrip_through_for_filtering() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // None ⇒ null cell ⇒ reads back as None.
        let mut none_entry = create_test_entry("aud-none");
        none_entry.audience = None;
        lance.upsert(&none_entry).await.unwrap();

        // Some(list) ⇒ JSON cell ⇒ reads back intact.
        let mut some_entry = create_test_entry("aud-some");
        some_entry.audience = Some(vec!["proj-a".to_string(), "group-x".to_string()]);
        lance.upsert(&some_entry).await.unwrap();

        let entries = lance.list_for_filtering().await.unwrap();
        let by_id = |id: &str| entries.iter().find(|e| e.id == id).unwrap().clone();
        assert_eq!(by_id("aud-none").audience, None);
        assert_eq!(
            by_id("aud-some").audience,
            Some(vec!["proj-a".to_string(), "group-x".to_string()])
        );
    }

    /// Schema v0.7.0: the pin scan sees exactly the memories that cite
    /// something, with their citations intact, and skips the rest.
    #[tokio::test]
    async fn test_source_sessions_scan_returns_only_citing_memories() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let uncited = create_test_entry("src-none");
        assert!(uncited.source_sessions.is_empty());
        lance.upsert(&uncited).await.unwrap();

        let mut cited = create_test_entry("src-some");
        cited.source_sessions = vec!["sess-1".to_string(), "sess-2".to_string()];
        lance.upsert(&cited).await.unwrap();

        let links = lance.list_source_session_links().await.unwrap();
        assert_eq!(links.len(), 1, "an uncited memory must not appear");
        assert_eq!(links[0].memory_id, "src-some");
        assert_eq!(
            links[0].sessions,
            vec!["sess-1".to_string(), "sess-2".to_string()]
        );
    }

    #[tokio::test]
    async fn test_upsert_replaces_existing() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let mut entry = create_test_entry("test-1");
        lance.upsert(&entry).await.unwrap();

        entry.summary = "Updated summary".to_string();
        lance.upsert(&entry).await.unwrap();

        let entries = lance.list_filterable().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].summary, "Updated summary");
    }

    #[tokio::test]
    async fn test_delete() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let entry = create_test_entry("test-1");
        lance.upsert(&entry).await.unwrap();
        lance.delete("test-1").await.unwrap();

        assert_eq!(lance.count().await.unwrap(), 0);
    }

    /// `optimize` is the disk-space reclamation path for the append-only
    /// Lance versions. It must succeed both on freshly-created empty tables
    /// and after a burst of versioned writes (upserts, chunk writes,
    /// deletes), and must not disturb live data. Actual byte reclamation is
    /// environment-dependent (version pruning retains 7 days), so only the
    /// Ok contract and data integrity are asserted.
    #[tokio::test]
    async fn test_optimize_on_empty_and_after_writes() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // Empty tables: optimize is a safe no-op.
        let stats = lance.optimize().await.unwrap();
        assert_eq!(stats.bytes_removed, 0, "nothing to prune on a fresh index");

        // A burst of version-creating writes across both tables.
        for i in 0..5 {
            let entry = create_test_entry(&format!("opt-{i}"));
            lance.upsert(&entry).await.unwrap();
            lance
                .upsert_chunks(&format!("opt-{i}"), vec![vec![0.1f32; 384]], None)
                .await
                .unwrap();
        }
        lance.delete("opt-0").await.unwrap();
        lance.delete_chunks("opt-0").await.unwrap();

        lance.optimize().await.unwrap();

        // Live rows survive compaction.
        assert_eq!(lance.count().await.unwrap(), 4);
        assert_eq!(lance.chunks_for_memory("opt-1").await.unwrap().len(), 1);
        assert!(lance.chunks_for_memory("opt-0").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_clear() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        lance.upsert(&create_test_entry("a")).await.unwrap();
        lance.upsert(&create_test_entry("b")).await.unwrap();
        lance
            .upsert_chunks("a", vec![vec![0.1f32; 384]], None)
            .await
            .unwrap();

        lance.clear().await.unwrap();

        assert_eq!(lance.count().await.unwrap(), 0);
    }

    /// `clear_memories` must rebuild only the metadata table — embedding
    /// vectors are expensive to recompute and must survive a metadata-only
    /// reindex (the data-loss bug this split fixes).
    #[tokio::test]
    async fn test_clear_memories_preserves_chunks() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        lance.upsert(&create_test_entry("a")).await.unwrap();
        lance
            .upsert_chunks("a", vec![vec![0.1f32; 384], vec![0.2f32; 384]], None)
            .await
            .unwrap();

        lance.clear_memories().await.unwrap();

        assert_eq!(lance.count().await.unwrap(), 0, "metadata must be cleared");
        assert_eq!(
            lance.list_chunk_memory_ids().await.unwrap(),
            vec!["a".to_string()],
            "chunks must survive a metadata-only clear"
        );
        assert_eq!(
            lance.chunks_for_memory("a").await.unwrap().len(),
            2,
            "all chunk rows must survive"
        );
    }

    /// `clear_chunks` is the inverse: vectors are dropped, metadata stays.
    #[tokio::test]
    async fn test_clear_chunks_preserves_memories() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        lance.upsert(&create_test_entry("a")).await.unwrap();
        lance
            .upsert_chunks("a", vec![vec![0.1f32; 384]], None)
            .await
            .unwrap();

        lance.clear_chunks().await.unwrap();

        assert_eq!(lance.count().await.unwrap(), 1, "metadata must survive");
        assert!(
            lance.list_chunk_memory_ids().await.unwrap().is_empty(),
            "chunks must be cleared"
        );
    }

    #[tokio::test]
    async fn test_upsert_chunks() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let entry = create_test_entry("chunk-test");
        lance.upsert(&entry).await.unwrap();

        // Insert two chunks
        let chunks = vec![vec![0.1f32; 384], vec![0.2f32; 384]];
        lance
            .upsert_chunks("chunk-test", chunks, None)
            .await
            .unwrap();

        // Should be searchable
        let matches = lance
            .vector_search(vec![0.1f32; 384], 10, None)
            .await
            .unwrap();
        assert!(!matches.is_empty());
        assert_eq!(matches[0].id, "chunk-test");
    }

    /// A wrong-width vector must be rejected with a descriptive error, not
    /// crash the process: `FixedSizeListArray::new` panics on a length
    /// mismatch, and upserts often run in background ingest tasks where a
    /// panic leaves the memory stored but silently unsearchable.
    #[tokio::test]
    async fn test_upsert_chunks_dimension_mismatch_errors_cleanly() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let err = lance
            .upsert_chunks("dim-mismatch-mem", vec![vec![0.1f32; 1024]], None)
            .await
            .expect_err("wrong-width vector must return Err, not panic");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("dim-mismatch-mem"),
            "error must name the memory id: {msg}"
        );
        assert!(msg.contains("384"), "error must state expected dims: {msg}");
        assert!(msg.contains("1024"), "error must state actual dims: {msg}");

        // The index must remain usable: a correct-width upsert for the same
        // memory still works after the rejected write.
        lance
            .upsert_chunks("dim-mismatch-mem", vec![vec![0.1f32; 384]], None)
            .await
            .unwrap();
        let matches = lance
            .vector_search(vec![0.1f32; 384], 10, None)
            .await
            .unwrap();
        assert!(matches.iter().any(|m| m.id == "dim-mismatch-mem"));
    }

    /// Mixed batches are all-or-nothing: one bad chunk among good ones must
    /// reject the whole upsert (a partial write would mis-shape the
    /// FixedSizeList values buffer).
    #[tokio::test]
    async fn test_upsert_chunks_rejects_mixed_width_batch() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let err = lance
            .upsert_chunks(
                "mixed-width-mem",
                vec![vec![0.1f32; 384], vec![0.2f32; 16]],
                None,
            )
            .await
            .expect_err("a batch containing a wrong-width chunk must be rejected");
        let msg = format!("{err:#}");
        assert!(msg.contains("mixed-width-mem"), "{msg}");
        assert!(
            msg.contains("chunk 1"),
            "error must point at the bad chunk: {msg}"
        );

        // Nothing from the rejected batch was written.
        let chunks = lance.chunks_for_memory("mixed-width-mem").await.unwrap();
        assert!(chunks.is_empty());
    }

    #[tokio::test]
    async fn test_delete_chunks() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let entry = create_test_entry("del-chunk");
        lance.upsert(&entry).await.unwrap();
        lance
            .upsert_chunks("del-chunk", vec![vec![0.1f32; 384]], None)
            .await
            .unwrap();

        // Verify searchable
        let matches = lance
            .vector_search(vec![0.1f32; 384], 10, None)
            .await
            .unwrap();
        assert!(!matches.is_empty());

        // Delete chunks
        lance.delete_chunks("del-chunk").await.unwrap();

        // Should no longer appear in search
        let matches = lance
            .vector_search(vec![0.1f32; 384], 10, None)
            .await
            .unwrap();
        assert!(matches.is_empty());
    }

    #[tokio::test]
    async fn test_vector_search_max_score_aggregation() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // Memory A has two chunks: one close to query, one far
        let entry_a = create_test_entry("mem-a");
        lance.upsert(&entry_a).await.unwrap();
        let chunk_close = vec![0.5f32; 384];
        let chunk_far = vec![-0.5f32; 384];
        lance
            .upsert_chunks("mem-a", vec![chunk_close, chunk_far], None)
            .await
            .unwrap();

        // Memory B has one chunk that's moderately close
        let entry_b = create_test_entry("mem-b");
        lance.upsert(&entry_b).await.unwrap();
        let chunk_mid = vec![0.3f32; 384];
        lance
            .upsert_chunks("mem-b", vec![chunk_mid], None)
            .await
            .unwrap();

        // Search for something close to chunk_close
        let query = vec![0.5f32; 384];
        let matches = lance.vector_search(query, 10, None).await.unwrap();

        assert_eq!(matches.len(), 2);
        // mem-a should rank first (its best chunk is closer to query)
        assert_eq!(matches[0].id, "mem-a");
        assert_eq!(matches[1].id, "mem-b");
        // Max-score: mem-a's score should be from its close chunk, not averaged
        assert!(matches[0].score > matches[1].score);
    }

    /// `limit` flows in from user input: `usize::MAX` must neither overflow
    /// the 5x chunk over-fetch (debug panic / release wrap) nor exceed what
    /// LanceDB's i32 top-k plan can represent.
    #[tokio::test]
    async fn test_vector_search_huge_limit_no_panic() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        lance.upsert(&create_test_entry("mem-a")).await.unwrap();
        lance
            .upsert_chunks("mem-a", vec![vec![0.5f32; 384]], None)
            .await
            .unwrap();
        lance.upsert(&create_test_entry("mem-b")).await.unwrap();
        lance
            .upsert_chunks("mem-b", vec![vec![0.3f32; 384]], None)
            .await
            .unwrap();

        let matches = lance
            .vector_search(vec![0.5f32; 384], usize::MAX, None)
            .await
            .unwrap();
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].id, "mem-a");
    }

    /// The cached flat search (`[server] vector_cache`) returns exactly
    /// the chunks Lance's flat search returns, with bit-equal distances: for
    /// whole-store and restricted searches, at `k`s whose cut falls between
    /// chunks with equal distances (one vector in many memories, so the
    /// `_rowid` tie-break decides), across several fragments and after
    /// deletions. (`vector_search` itself is not compared: memories with
    /// equal scores come out of a `HashMap` in no fixed order.)
    #[tokio::test]
    async fn cached_vector_search_matches_lance() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let shared: Vec<f32> = (0..384).map(|_| next()).collect();
        for m in 0..40 {
            let chunks: Vec<Vec<f32>> = (0..1 + m % 4)
                .map(|c| {
                    if (m + c) % 5 == 0 {
                        // The same vector in many memories: equal distances.
                        shared.clone()
                    } else {
                        (0..384).map(|_| next()).collect()
                    }
                })
                .collect();
            let id = format!("m-{m:02}");
            lance.upsert(&create_test_entry(&id)).await.unwrap();
            lance.upsert_chunks(&id, chunks, None).await.unwrap();
        }
        for m in [3, 17, 28] {
            lance.delete_chunks(&format!("m-{m:02}")).await.unwrap();
        }
        // Lance's own chunk-level answer, as `vector_search` asks for it.
        async fn lance_chunks(
            lance: &LanceIndex,
            query: &[f32],
            k: usize,
            restrict_to: Option<&[String]>,
        ) -> Vec<(String, u32)> {
            let table = lance.open_chunks_table().await.unwrap();
            let mut q = table
                .vector_search(query.to_vec())
                .unwrap()
                .select(project_columns(vec![
                    "memory_id".into(),
                    "_distance".into(),
                ]))
                .limit(k);
            if let Some(ids) = restrict_to {
                q = q.only_if_expr(is_in(col("memory_id"), ids.iter().map(lit).collect()));
            }
            let mut out = Vec::new();
            let mut stream = q.execute().await.unwrap();
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let ids = batch["memory_id"]
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .clone();
                let d = batch["_distance"]
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .clone();
                for i in 0..batch.num_rows() {
                    out.push((ids.value(i).to_string(), d.value(i).to_bits()));
                }
            }
            out.sort();
            out
        }
        let restrict: Vec<String> = (0..40)
            .filter(|m| m % 3 != 0)
            .map(|m| format!("m-{m:02}"))
            .collect();
        let mut queries = vec![shared.clone()];
        queries.extend((0..3).map(|_| (0..384).map(|_| next()).collect::<Vec<f32>>()));
        crate::vector_cache::set_enabled(true);
        for query in &queries {
            for k in [1, 2, 3, 5, 8, 13, 40, 500] {
                for restrict_to in [None, Some(restrict.as_slice())] {
                    let expected = lance_chunks(&lance, query, k, restrict_to).await;
                    // Twice: the first call fills the cache, the second reads it.
                    for _ in 0..2 {
                        let table = lance.open_chunks_table().await.unwrap();
                        let mut cached: Vec<(String, u32)> = lance
                            .nearest_chunks_cached(&table, query, k, restrict_to)
                            .await
                            .unwrap()
                            .expect("the cache is on and the table has no index")
                            .into_iter()
                            .map(|(id, d)| (id, d.to_bits()))
                            .collect();
                        cached.sort();
                        assert_eq!(
                            cached,
                            expected,
                            "k {k}, restricted {}",
                            restrict_to.is_some()
                        );
                    }
                }
            }
        }
        // A write makes a new version: the cache must see it.
        crate::vector_cache::set_enabled(true);
        lance.delete_chunks("m-01").await.unwrap();
        let after = lance.vector_search(shared.clone(), 50, None).await.unwrap();
        assert!(after.iter().all(|m| m.id != "m-01"));
        // Built moments ago: the new version is searched through Lance
        // until `MIN_REBUILD` has passed.
        let table = lance.open_chunks_table().await.unwrap();
        assert!(lance
            .nearest_chunks_cached(&table, &shared, 50, None)
            .await
            .unwrap()
            .is_none());
        crate::vector_cache::set_enabled(false);
    }

    /// `restrict_to` pushes the candidate set down into the LanceDB
    /// predicate: only restricted ids come back, each with its real
    /// similarity score, even when ids outside the set are closer to the
    /// query (and would otherwise saturate the top-k window).
    #[tokio::test]
    async fn test_vector_search_restrict_to_subset() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // "near" is closest to the query, "mid" next, "far" farthest.
        for (id, val) in [("near", 0.5f32), ("mid", 0.3), ("far", -0.5)] {
            lance.upsert(&create_test_entry(id)).await.unwrap();
            lance
                .upsert_chunks(id, vec![vec![val; 384]], None)
                .await
                .unwrap();
        }

        let restrict = vec!["mid".to_string(), "far".to_string()];
        // limit 1: without pushdown, "near" would consume the window and
        // post-filtering would leave nothing.
        let matches = lance
            .vector_search(vec![0.5f32; 384], 1, Some(&restrict))
            .await
            .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].id, "mid", "best match WITHIN the restriction");
        assert!(matches[0].score > 0.0);

        // Both restricted ids with headroom; "near" must never appear.
        let matches = lance
            .vector_search(vec![0.5f32; 384], 10, Some(&restrict))
            .await
            .unwrap();
        let ids: Vec<&str> = matches.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["mid", "far"]);
    }

    /// An explicitly empty restriction set matches nothing (and must not
    /// generate the invalid `IN ()` predicate).
    #[tokio::test]
    async fn test_vector_search_restrict_to_empty_set() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        lance.upsert(&create_test_entry("mem-a")).await.unwrap();
        lance
            .upsert_chunks("mem-a", vec![vec![0.5f32; 384]], None)
            .await
            .unwrap();

        let matches = lance
            .vector_search(vec![0.5f32; 384], 10, Some(&[]))
            .await
            .unwrap();
        assert!(matches.is_empty());
    }

    /// Restriction ids flow through the same quote-escaping discipline as
    /// every other `only_if` site: a literal quote in an id must neither
    /// error at the SQL layer nor match the wrong row.
    #[tokio::test]
    async fn test_vector_search_restrict_to_with_quote_in_id() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let quoted = "abc'def";
        for id in [quoted, "plain"] {
            lance.upsert(&create_test_entry(id)).await.unwrap();
            lance
                .upsert_chunks(id, vec![vec![0.5f32; 384]], None)
                .await
                .unwrap();
        }

        let restrict = vec![quoted.to_string()];
        let matches = lance
            .vector_search(vec![0.5f32; 384], 10, Some(&restrict))
            .await
            .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].id, quoted);
    }

    /// Deterministic vectors from a fixed-seed xorshift64* PRNG (no external
    /// rng dependency). 384-dim random floats in [-1, 1); collisions are
    /// statistically impossible, so every generated vector is distinct.
    /// The batch read must be a drop-in for the per-memory one: same vectors,
    /// same `chunk_index` ordering, and ids with no chunks absent rather than
    /// present-and-empty (so callers can tell "no vectors" from "not asked").
    #[tokio::test]
    async fn chunks_for_memories_matches_per_memory() {
        let tmp = TempDir::new().unwrap();
        let lance = LanceIndex::new(tmp.path(), 384).await.unwrap();

        // Multi-chunk memories, written out of index order so the sort is
        // actually doing something.
        for (id, count) in [("mem-a", 3usize), ("mem-b", 1), ("mem-c", 5)] {
            let mut chunks = seeded_vectors(id.len() as u64, count, 384);
            chunks.reverse();
            lance.upsert_chunks(id, chunks, None).await.unwrap();
        }

        let ids = ["mem-a", "mem-b", "mem-c", "mem-absent"];
        let batch = lance.chunks_for_memories(&ids).await.unwrap();

        assert!(
            !batch.contains_key("mem-absent"),
            "an id with no chunks must be absent from the map, not empty"
        );
        assert_eq!(batch.len(), 3);
        for id in ["mem-a", "mem-b", "mem-c"] {
            let one = lance.chunks_for_memory(id).await.unwrap();
            assert_eq!(
                batch.get(id).expect("id present"),
                &one,
                "batch and per-memory disagree for {id}"
            );
        }
        assert_eq!(batch["mem-a"].len(), 3);
        assert_eq!(batch["mem-c"].len(), 5);
    }

    /// Empty input is an empty answer, not an `IN ()` that LanceDB rejects.
    #[tokio::test]
    async fn chunks_for_memories_empty_input_is_empty_map() {
        let tmp = TempDir::new().unwrap();
        let lance = LanceIndex::new(tmp.path(), 384).await.unwrap();
        assert!(lance.chunks_for_memories(&[]).await.unwrap().is_empty());
    }

    /// The chunks-table index is idempotent and best-effort, like its siblings.
    #[tokio::test]
    async fn chunk_scalar_index_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let lance = LanceIndex::new(tmp.path(), 384).await.unwrap();
        seed_chunks_batch(&lance, "idx", 7, 64).await;

        assert!(
            lance.create_chunk_scalar_index().await.unwrap(),
            "first call builds the index"
        );
        assert!(
            !lance.create_chunk_scalar_index().await.unwrap(),
            "second call finds it already covering memory_id and skips"
        );
        // Reads still return the same rows with the index in place — an index
        // changes speed, never which rows match.
        let got = lance.chunks_for_memories(&["idx-0000"]).await.unwrap();
        assert_eq!(got["idx-0000"].len(), 1);
    }

    fn seeded_vectors(seed: u64, n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut state = seed;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545F4914F6CDD1D);
            // Top 24 bits → [0, 1) → [-1, 1).
            ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        (0..n).map(|_| (0..dim).map(|_| next()).collect()).collect()
    }

    /// Seed `count` single-chunk memories (`{prefix}-NNNN`) into the chunks
    /// table in ONE commit. Seeding via per-memory `upsert_chunks` is one
    /// LanceDB merge_insert commit each (~0.3s), so 300-500 rows would take
    /// minutes and dominate index tests; one batched commit keeps them fast.
    async fn seed_chunks_batch(lance: &LanceIndex, prefix: &str, seed: u64, count: usize) {
        let vectors = seeded_vectors(seed, count, 384);
        let table = lance.open_chunks_table().await.unwrap();
        let schema = lance.chunks_schema();
        // Built through the production helper, not by hand: a hand-rolled batch
        // here is a second place that has to remember every chunks-table column,
        // and `RecordBatch::try_new` only complains at RUNTIME — this fixture
        // broke exactly that way when `embed_sha256` was added.
        let ids: Vec<String> = (0..count).map(|i| format!("{prefix}-{i:04}")).collect();
        let rows: Vec<(String, Vec<Vec<f32>>)> = ids
            .into_iter()
            .zip(vectors)
            .map(|(id, v)| (id, vec![v]))
            .collect();
        let batch = lance
            .chunks_batch(rows.iter().map(|(id, v)| (id.as_str(), v.as_slice(), None)))
            .unwrap();
        let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema);
        let mut op = table.merge_insert(&["memory_id", "chunk_index"]);
        op.when_not_matched_insert_all();
        op.execute(Box::new(batches)).await.unwrap();
    }

    /// The IVF index is APPROXIMATE, so this proves the index plus the
    /// `nprobes` + `refine_factor` recall knobs still return the true nearest
    /// neighbor(s). Builds ~512 distinct 384-dim vectors, records the EXACT
    /// flat-KNN top-5 for a query BEFORE any index exists, builds the index via
    /// `create_vector_index` (bypassing the 8192 opportunistic gate), then
    /// re-runs the same query and asserts the top-1 NN survives and recall@5 is
    /// >= 4/5. Fixed RNG seed → deterministic.
    #[tokio::test]
    async fn test_vector_index_preserves_recall() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // Seed 512 single-chunk memories in ONE batch commit (see helper).
        seed_chunks_batch(&lance, "mem", 0x9E3779B97F4A7C15, 512).await;

        // A deterministic query vector from a different seed (not identical to
        // any stored vector).
        let query = seeded_vectors(0xD1B54A32D192ED03, 1, 384).pop().unwrap();

        // Ground truth: exact flat KNN, since no index exists yet.
        let before = lance.vector_search(query.clone(), 5, None).await.unwrap();
        assert_eq!(before.len(), 5, "expected 5 flat-search neighbors");
        let before_ids: Vec<String> = before.iter().map(|m| m.id.clone()).collect();

        // Build the ANN index explicitly (bypasses the VECTOR_INDEX_MIN_ROWS gate).
        lance.create_vector_index().await.unwrap();

        // Same query, now with the index + recall knobs active.
        let after = lance.vector_search(query, 5, None).await.unwrap();
        assert_eq!(
            after.len(),
            5,
            "indexed search must still return 5 neighbors"
        );
        let after_ids: Vec<String> = after.iter().map(|m| m.id.clone()).collect();

        // True nearest neighbor must survive indexing.
        assert_eq!(
            after_ids[0], before_ids[0],
            "top-1 NN must survive indexing: before={before_ids:?} after={after_ids:?}"
        );

        // recall@5 must be >= 4/5.
        let overlap = after_ids
            .iter()
            .filter(|id| before_ids.contains(id))
            .count();
        assert!(
            overlap >= 4,
            "indexed recall@5 too low: {overlap}/5 (before={before_ids:?} after={after_ids:?})"
        );
    }

    /// `create_vector_index` is idempotent and a graceful no-op below the IVF
    /// training minimum: a tiny table (well under 256 rows) returns Ok without
    /// building anything, and a second call after a real build is also Ok.
    #[tokio::test]
    async fn test_create_vector_index_idempotent_and_small_store_noop() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // Empty / tiny table: no-op, no error.
        lance.create_vector_index().await.unwrap();
        seed_chunks_batch(&lance, "small", 1, 8).await;
        lance.create_vector_index().await.unwrap();
        // Search still works (exact flat) after the no-op.
        let hits = lance
            .vector_search(vec![0.1f32; 384], 3, None)
            .await
            .unwrap();
        assert!(!hits.is_empty());

        // A real build followed by a second call must both be Ok (idempotent).
        let temp_dir2 = TempDir::new().unwrap();
        let lance2 = LanceIndex::new(temp_dir2.path(), 384).await.unwrap();
        seed_chunks_batch(&lance2, "big", 2, 300).await;
        lance2.create_vector_index().await.unwrap();
        lance2.create_vector_index().await.unwrap(); // already indexed → Ok no-op
    }

    #[tokio::test]
    async fn test_search_empty_store() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let results = lance.vector_search(vec![0.1f32; 384], 10, None).await;
        assert!(results.is_ok());
        assert!(results.unwrap().is_empty());
    }

    #[test]
    fn test_entry_from_memory() {
        let memory = Memory::new(
            MemoryType::Decision,
            "Test summary",
            "Test content",
            Provenance::human(),
        );
        let entry = IndexEntry::without_digest(&memory);

        assert_eq!(entry.id, memory.id);
        assert_eq!(entry.type_, MemoryType::Decision);
        assert_eq!(entry.summary, "Test summary");
        assert_eq!(entry.visibility, Visibility::Shared);
        assert_eq!(entry.provenance_source, ProvenanceSource::Human);
        assert_eq!(entry.status, Status::Active);
    }

    #[tokio::test]
    async fn test_visibility_roundtrip() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let mut entry = create_test_entry("personal-mem");
        entry.visibility = Visibility::Personal;
        lance.upsert(&entry).await.unwrap();

        let entries = lance.list_filterable().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].visibility, Visibility::Personal);
    }

    /// Quote-handling guard: every site that puts a memory id into a LanceDB
    /// predicate (delete, find_by_prefix, chunks_for_memory, delete_chunks)
    /// now passes it as a typed `lit(..)` rather than splicing it into SQL
    /// text, so an id like `foo'bar` can neither error at the SQL layer nor
    /// silently match the wrong row. These tests drive every one of those
    /// sites with a literal quote in the id, and would catch a regression
    /// back to hand-built predicate strings.
    #[tokio::test]
    async fn test_delete_with_quote_in_id() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let quoted = "foo'bar'baz";
        let entry = create_test_entry(quoted);
        lance.upsert(&entry).await.unwrap();
        assert_eq!(lance.count().await.unwrap(), 1);

        lance.delete(quoted).await.unwrap();
        assert_eq!(lance.count().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_chunks_with_quote_in_id_round_trip() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let quoted = "abc'def";
        let entry = create_test_entry(quoted);
        lance.upsert(&entry).await.unwrap();

        let v = vec![0.5f32; 384];
        lance
            .upsert_chunks(quoted, vec![v.clone()], None)
            .await
            .unwrap();

        let read = lance.chunks_for_memory(quoted).await.unwrap();
        assert_eq!(
            read.len(),
            1,
            "must read the chunk back through quote-escape"
        );
        assert_eq!(read[0].len(), 384);

        // Delete chunks via quote-escape path as well.
        lance.delete_chunks(quoted).await.unwrap();
        let after = lance.chunks_for_memory(quoted).await.unwrap();
        assert!(after.is_empty(), "delete_chunks must round-trip the escape");
    }

    #[tokio::test]
    async fn test_find_ids_by_prefix_with_quote() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // Two ids that share a quote-bearing prefix.
        let a = "x'a";
        let b = "x'b";
        lance.upsert(&create_test_entry(a)).await.unwrap();
        lance.upsert(&create_test_entry(b)).await.unwrap();
        // A control row that must NOT match.
        lance
            .upsert(&create_test_entry("y-no-match"))
            .await
            .unwrap();

        let hits = lance.find_ids_by_prefix("x'").await.unwrap();
        let set: std::collections::HashSet<_> = hits.into_iter().collect();
        assert!(set.contains(a));
        assert!(set.contains(b));
        assert!(!set.contains("y-no-match"));
    }

    /// Typed literals fix *quoting*, not LIKE *pattern* semantics: `%` and `_`
    /// inside a caller-supplied prefix must still be matched literally, not as
    /// wildcards. `find_ids_by_prefix` escapes them for exactly this reason,
    /// and this pins that behaviour.
    #[tokio::test]
    async fn test_find_ids_by_prefix_treats_like_metacharacters_literally() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        // `a_c` must match the literal underscore, not "a<any char>c".
        lance.upsert(&create_test_entry("a_c-real")).await.unwrap();
        lance.upsert(&create_test_entry("abc-decoy")).await.unwrap();
        // `100%` must match a literal percent, not "everything after 100".
        lance.upsert(&create_test_entry("100%-real")).await.unwrap();
        lance.upsert(&create_test_entry("100-decoy")).await.unwrap();

        let underscore = lance.find_ids_by_prefix("a_c").await.unwrap();
        assert_eq!(
            underscore,
            vec!["a_c-real"],
            "`_` must not act as a single-char wildcard"
        );

        let percent = lance.find_ids_by_prefix("100%").await.unwrap();
        assert_eq!(
            percent,
            vec!["100%-real"],
            "`%` must not act as a multi-char wildcard"
        );

        // A backslash is escaped too, so it cannot neutralise the following char.
        lance.upsert(&create_test_entry("bs\\_x")).await.unwrap();
        let backslash = lance.find_ids_by_prefix("bs\\_").await.unwrap();
        assert_eq!(backslash, vec!["bs\\_x"]);
    }

    /// The batched chunk delete builds one `IN (...)` per 500 ids; drive it
    /// with a quote-bearing id to pin the typed-literal path.
    #[tokio::test]
    async fn test_delete_chunks_batch_with_quote_in_id() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let quoted = "batch'id";
        let plain = "batch-plain";
        for id in [quoted, plain] {
            lance.upsert(&create_test_entry(id)).await.unwrap();
            lance
                .upsert_chunks(id, vec![vec![0.5f32; 384]], None)
                .await
                .unwrap();
        }

        lance
            .delete_chunks_batch(&[quoted.to_string()])
            .await
            .unwrap();

        assert!(lance.chunks_for_memory(quoted).await.unwrap().is_empty());
        assert_eq!(
            lance.chunks_for_memory(plain).await.unwrap().len(),
            1,
            "the batch delete must not touch the unlisted id"
        );
    }

    /// `vector_search` bails when the query dimension doesn't match the
    /// index dimension. Lock that early-exit since it's the one place that
    /// catches caller dimension bugs before they corrupt search results.
    #[tokio::test]
    async fn test_vector_search_dimension_mismatch_errors() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 384).await.unwrap();

        let result = lance.vector_search(vec![0.1f32; 16], 5, None).await;
        assert!(result.is_err(), "wrong-dim query must error");
        let msg = format!("{:?}", result.err().unwrap());
        assert!(
            msg.contains("dimension"),
            "error must mention dimension: {}",
            msg
        );
    }

    // ---- Leverage option 1: scalar indexes -------------------------------

    /// Build an entry with the fields the scalar-index plan covers set to
    /// caller-chosen values, so a predicate can select a known subset.
    fn entry_with(id: &str, type_: MemoryType, criticality: f64, tags: &[&str]) -> IndexEntry {
        let mut entry = create_test_entry(id);
        entry.type_ = type_;
        entry.epistemic = type_.default_epistemic();
        entry.criticality = criticality;
        entry.tags = tags.iter().map(|t| (*t).to_string()).collect();
        entry
    }

    async fn seeded_index(temp: &TempDir) -> LanceIndex {
        let lance = LanceIndex::new(temp.path(), 8).await.unwrap();
        let rows = [
            ("a", MemoryType::Decision, 0.9, &["tag-1", "keep"][..]),
            ("b", MemoryType::Decision, 0.2, &["tag-10"][..]),
            ("c", MemoryType::Convention, 0.8, &["tag-1"][..]),
            ("d", MemoryType::Hazard, 0.95, &["other"][..]),
            ("e", MemoryType::Convention, 0.4, &["tag-100", "tag-1"][..]),
        ];
        for (id, t, crit, tags) in rows {
            lance.upsert(&entry_with(id, t, crit, tags)).await.unwrap();
        }
        lance
    }

    fn sorted_ids(entries: &[IndexForFiltering]) -> Vec<String> {
        let mut ids: Vec<String> = entries.iter().map(|e| e.id.clone()).collect();
        ids.sort();
        ids
    }

    /// Every planned column gets an index on first call; a second call is a
    /// no-op. Re-running `create_scalar_indexes` must never duplicate work.
    #[tokio::test]
    async fn test_create_scalar_indexes_idempotent() {
        let temp_dir = TempDir::new().unwrap();
        let lance = seeded_index(&temp_dir).await;

        let built = lance.create_scalar_indexes().await.unwrap();
        assert_eq!(
            built.len(),
            LanceIndex::SCALAR_INDEX_PLAN.len(),
            "first call should build every planned column, got {built:?}"
        );

        let again = lance.create_scalar_indexes().await.unwrap();
        assert!(
            again.is_empty(),
            "second call must build nothing, got {again:?}"
        );
    }

    /// The load-bearing safety property: an index changes only how fast a
    /// predicate is answered, never which rows it selects.
    #[tokio::test]
    async fn test_scalar_indexes_do_not_change_results() {
        let plain_dir = TempDir::new().unwrap();
        let indexed_dir = TempDir::new().unwrap();
        let plain = seeded_index(&plain_dir).await;
        let indexed = seeded_index(&indexed_dir).await;
        indexed.create_scalar_indexes().await.unwrap();

        // Exercises a Bitmap column (`type`) and a BTree column (`criticality`)
        // in one predicate.
        let predicate = Some("type IN ('decision', 'convention') AND criticality >= 0.5".into());

        let from_plain = plain
            .list_for_filtering_where(predicate.clone())
            .await
            .unwrap();
        let from_indexed = indexed.list_for_filtering_where(predicate).await.unwrap();

        assert_eq!(sorted_ids(&from_plain), vec!["a", "c"]);
        assert_eq!(sorted_ids(&from_plain), sorted_ids(&from_indexed));
    }

    // ---- Leverage option 2: typed filter expressions ----------------------

    /// The typed expression and the hand-built SQL string must select exactly
    /// the same rows — that equivalence is what makes the swap safe.
    #[tokio::test]
    async fn test_filter_expr_matches_sql_string() {
        let temp_dir = TempDir::new().unwrap();
        let lance = seeded_index(&temp_dir).await;

        let via_sql = lance
            .list_for_filtering_where(Some(
                "type IN ('decision', 'convention') AND criticality >= 0.5".into(),
            ))
            .await
            .unwrap();

        use lancedb::expr::{col, is_in, lit};
        let expr = is_in(col("type"), vec![lit("decision"), lit("convention")])
            .and(col("criticality").gt_eq(lit(0.5f64)));
        let via_expr = lance.list_for_filtering_where_expr(expr).await.unwrap();

        assert_eq!(sorted_ids(&via_sql), vec!["a", "c"]);
        assert_eq!(sorted_ids(&via_sql), sorted_ids(&via_expr));
    }

    /// A typed literal carries its own quoting, so a value containing a single
    /// quote needs no escaping discipline from the caller. The SQL-string path
    /// only survives this because every call site remembers to double the
    /// quote; the expression path cannot get it wrong.
    #[tokio::test]
    async fn test_filter_expr_handles_quotes_without_escaping() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 8).await.unwrap();

        let nasty = "it's \"quoted\" \\ weird";
        let mut entry = create_test_entry(nasty);
        entry.origin_task = Some(nasty.to_string());
        lance.upsert(&entry).await.unwrap();
        lance.upsert(&create_test_entry("plain")).await.unwrap();

        use lancedb::expr::{col, lit};
        // No escaping performed by the caller — the literal is typed data.
        let found = lance
            .list_for_filtering_where_expr(col("id").eq(lit(nasty)))
            .await
            .unwrap();

        assert_eq!(sorted_ids(&found), vec![nasty.to_string()]);
    }

    // ---- Leverage option 3: tag pushdown via the FM index -----------------

    /// `tag_contains_predicate` must select exactly the rows whose tag list
    /// contains the tag — in particular it must NOT match a tag that merely
    /// has the needle as a prefix (`tag-1` vs `tag-10` / `tag-100`). That
    /// disambiguation is what the JSON quoting buys.
    #[tokio::test]
    async fn test_tag_contains_predicate_is_exact_token() {
        let temp_dir = TempDir::new().unwrap();
        let lance = seeded_index(&temp_dir).await;

        let found = lance
            .list_for_filtering_where(Some(LanceIndex::tag_contains_predicate("tag-1")))
            .await
            .unwrap();

        assert_eq!(
            sorted_ids(&found),
            vec!["a", "c", "e"],
            "must match only rows tagged exactly `tag-1`, never `tag-10`/`tag-100`"
        );

        // And the prefix-colliding tags are still reachable on their own.
        let found_10 = lance
            .list_for_filtering_where(Some(LanceIndex::tag_contains_predicate("tag-10")))
            .await
            .unwrap();
        assert_eq!(sorted_ids(&found_10), vec!["b"]);
    }

    /// A tag containing a quote round-trips through the JSON + SQL escaping.
    #[tokio::test]
    async fn test_tag_contains_predicate_with_quote() {
        let temp_dir = TempDir::new().unwrap();
        let lance = LanceIndex::new(temp_dir.path(), 8).await.unwrap();

        let nasty = "it's-a-tag";
        lance
            .upsert(&entry_with("q", MemoryType::Decision, 0.5, &[nasty]))
            .await
            .unwrap();
        lance
            .upsert(&entry_with("z", MemoryType::Decision, 0.5, &["plain"]))
            .await
            .unwrap();

        let found = lance
            .list_for_filtering_where(Some(LanceIndex::tag_contains_predicate(nasty)))
            .await
            .unwrap();
        assert_eq!(sorted_ids(&found), vec!["q"]);
    }

    /// The FM index is idempotent and, like every other index, result-neutral.
    #[tokio::test]
    async fn test_tag_search_index_idempotent_and_result_preserving() {
        let plain_dir = TempDir::new().unwrap();
        let fm_dir = TempDir::new().unwrap();
        let plain = seeded_index(&plain_dir).await;
        let fm = seeded_index(&fm_dir).await;

        assert!(fm.create_tag_search_index().await.unwrap(), "first build");
        assert!(
            !fm.create_tag_search_index().await.unwrap(),
            "second call must be a no-op"
        );

        let pred = LanceIndex::tag_contains_predicate("tag-1");
        let from_plain = plain
            .list_for_filtering_where(Some(pred.clone()))
            .await
            .unwrap();
        let from_fm = fm.list_for_filtering_where(Some(pred)).await.unwrap();
        assert_eq!(sorted_ids(&from_plain), sorted_ids(&from_fm));
    }

    /// Only "the table does not exist" may create it. Any other open error
    /// used to be answered with an attempt to create an empty table.
    #[tokio::test]
    async fn an_open_error_other_than_not_found_does_not_create_a_table() {
        let tmp = TempDir::new().unwrap();
        LanceIndex::new(tmp.path(), 384).await.unwrap();

        // Corrupt every manifest of the memories table: it exists, and it
        // cannot be opened.
        let versions = tmp.path().join("memories.lance").join("_versions");
        let mut corrupted = 0;
        for entry in std::fs::read_dir(&versions).unwrap() {
            std::fs::write(entry.unwrap().path(), b"not a manifest").unwrap();
            corrupted += 1;
        }
        assert!(corrupted > 0);
        let before: Vec<_> = std::fs::read_dir(&versions)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();

        let err = LanceIndex::new(tmp.path(), 384)
            .await
            .err()
            .expect("an unreadable table is an error");
        let text = format!("{err:#}");
        assert!(
            text.contains("Failed to open LanceDB memories table"),
            "the open error must propagate, not a create attempt: {text}"
        );
        let after: Vec<_> = std::fs::read_dir(&versions)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(before, after, "no new table version was written");
    }
}
