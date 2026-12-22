//! Manifest file read/write operations.
//!
//! `.engramdb/manifest.toml` is committed with the shared memories, so it
//! holds only what every checkout shares: the project's name, description,
//! creation time and parent link. What describes one machine's index (the
//! schema and normalizer stamps, the embedding fingerprint, the memory
//! count) lives in the store's data dir, in [`crate::index_state`] (ST-2).
//!
//! Manifests written before that carry those fields too. They are read as
//! `legacy_*` fields, only to seed a store's index state on its first
//! writable open, and are removed from the file then. [`save_manifest`]
//! never writes them, except an empty `[stats]` table that older binaries
//! require to parse the file.

use super::error::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Current memories-table schema version. Bumped when the `memories`
/// table gains columns so an existing store can be migrated (rebuilt from its
/// `.md` files) on open. `0.2.0` added the `decay` + `has_embedding` columns
/// (R2/R3); `0.3.0` added the seven epistemic columns (`epistemic`,
/// `verified_at`, `generality`, `origin_task`, `valid_from`,
/// `invalidated_at`, `watch_paths`); `0.4.0` added the `audience` column
/// (multi-project memories); `0.5.0` added `keyword_stems`, the precomputed
/// stem index the keyword scorer reads instead of re-deriving it from every
/// memory on every query. `0.6.0` added the `conversations` table
/// (`storage::index::conversations`) beside `memories` and `chunks` — additive,
/// so the migration it triggers rewrites nothing. It does not create the
/// table either: the harvest path creates it on first use, in old and new
/// stores alike, and an empty one made here would keep the data dir from
/// `projects prune` (`paths::holds_irreplaceable_data`). `0.7.0` added
/// `source_sessions`, the harvest evidence link — the sessions a memory was
/// extracted from, which is also what pins their transcript copies against
/// budget eviction. `0.8.0` added `content_sha256` + `content_len`, the identity
/// of the `.md` bytes each row was derived from, so an in-place edit — a hand
/// edit, a `git checkout`, a restore — becomes visible to `doctor` instead of
/// hiding behind a count that did not change. `0.9.0` added the `edges` table
/// (`storage::index::edges`, stored by `backend::lmdb::edges` since 0.11) — additive
/// like `0.6.0`, but its migration does real work: the rebuild derives the table from every file's `links` and
/// mirrors the `supersedes` / `superseded_by` fields stores already carry, so
/// inbound edges are queryable the moment the store opens. A store whose manifest records an
/// older version is transparently re-indexed once on open (seconds, no
/// re-embed) and stamped up to this.
///
/// That column is also why the evidence link is a *field* rather than a join
/// table: the migration rebuilds this table from the `.md` files, so a relation
/// held only in the index is destroyed by the very mechanism that adds the
/// column. Unlike `keyword_stems` — a cache the rebuild recomputes — a citation
/// cannot be recomputed from anything.
pub const CURRENT_SCHEMA_VERSION: &str = "0.9.0";

/// The pre-migration baseline, used as the serde default so a state written
/// before the field existed parses as "needs migration" rather than failing.
pub(crate) fn default_schema_version() -> String {
    "0.1.0".to_string()
}

/// True when a store recording `stored` needs **no** schema migration — i.e. it
/// is at or ahead of [`CURRENT_SCHEMA_VERSION`].
///
/// The comparison is by semantic-version ordering, not string equality: a
/// version *behind* current (or an unparseable one) needs migration, but a
/// version *ahead* — written by a newer binary against the same store — must
/// **not** be "migrated". Reindexing a newer store with this binary's older
/// column set would rebuild the table without the newer columns and stamp the
/// version backwards, silently dropping data. When ahead, we leave it untouched.
pub fn schema_version_is_current(stored: &str) -> bool {
    match (
        parse_schema_version(stored),
        parse_schema_version(CURRENT_SCHEMA_VERSION),
    ) {
        (Some(s), Some(c)) => s >= c,
        // Unparseable stored version → treat as needing migration.
        _ => false,
    }
}

/// Whether `stored` is strictly newer than [`CURRENT_SCHEMA_VERSION`]: the
/// store was last migrated by a newer binary. Such a store is never rebuilt
/// for a normalizer difference and never stamped back down, or an older and
/// a newer binary sharing it rebuild it in turn on every open.
pub fn schema_version_is_ahead(stored: &str) -> bool {
    match (
        parse_schema_version(stored),
        parse_schema_version(CURRENT_SCHEMA_VERSION),
    ) {
        (Some(s), Some(c)) => s > c,
        _ => false,
    }
}

/// Whether a store's normalizer stamp means its `keyword_stems` must be
/// regenerated by this binary: none recorded, an older version of this
/// binary's normalizer, or another normalizer altogether. A stamp of the
/// same normalizer with a **newer** `-vN` is not stale: a newer binary
/// regenerated the stems, and rebuilding them here would make the two
/// binaries rebuild the index in turn on every open.
pub fn normalizer_is_stale(stored: Option<&str>) -> bool {
    let Some(stored) = stored else {
        return true;
    };
    if stored == engram_types::NORMALIZER_STAMP {
        return false;
    }
    match (
        split_normalizer_stamp(stored),
        split_normalizer_stamp(engram_types::NORMALIZER_STAMP),
    ) {
        (Some((base, v)), Some((cur_base, cur))) if base == cur_base => v < cur,
        _ => true,
    }
}

/// `"snowball-en+stop-v3"` → `("snowball-en+stop", 3)`.
fn split_normalizer_stamp(stamp: &str) -> Option<(&str, u64)> {
    let (base, version) = stamp.rsplit_once("-v")?;
    Some((base, version.parse().ok()?))
}

fn parse_schema_version(v: &str) -> Option<(u64, u64, u64)> {
    let mut it = v.split('.').map(|p| p.parse::<u64>().ok());
    let major = it.next()??;
    let minor = it.next().unwrap_or(Some(0))?;
    let patch = it.next().unwrap_or(Some(0))?;
    Some((major, minor, patch))
}

/// The project manifest committed in `.engramdb/manifest.toml`.
///
/// Only the shared fields are written ([`save_manifest`]). The `legacy_*`
/// fields are what a manifest written by an older binary (or by an older
/// teammate's binary, after this machine seeded its own state) records about
/// *its* index; this binary reads them only through
/// [`crate::index_state::IndexState::from_legacy`], to seed a store that has
/// no index state yet.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    /// Project name
    pub project: String,
    /// When this manifest was created
    pub created_at: DateTime<Utc>,
    /// Human-readable project description
    pub description: String,
    /// If this project is a sub-project of another project, the parent's
    /// project ID.  Primarily surfaced here for `engramdb projects info`;
    /// the registry is the source of truth for hierarchy routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_project_id: Option<String>,
    /// `schema_version` as an older binary wrote it (index state).
    #[serde(default, rename = "schema_version")]
    pub legacy_schema_version: Option<String>,
    /// `normalizer` as an older binary wrote it (index state).
    #[serde(default, rename = "normalizer")]
    pub legacy_normalizer: Option<String>,
    /// `[embedding]` as an older binary wrote it (index state).
    #[serde(default, rename = "embedding")]
    pub legacy_embedding: Option<EmbeddingFingerprint>,
    /// `[stats]` as an older binary wrote it (index state). This binary
    /// writes an empty one ([`ManifestStats::default`]), which reads as none.
    #[serde(default, rename = "stats")]
    pub legacy_stats: Option<ManifestStats>,
}

impl Manifest {
    /// Whether this manifest carries index state an older binary wrote
    /// (anything but the empty `[stats]` [`save_manifest`] writes).
    pub fn has_legacy_index_fields(&self) -> bool {
        self.legacy_schema_version.is_some()
            || self.legacy_normalizer.is_some()
            || self.legacy_embedding.is_some()
            || self
                .legacy_stats
                .as_ref()
                .is_some_and(|s| *s != ManifestStats::default())
    }
}

/// What [`save_manifest`] writes: the shared fields, then the empty
/// `[stats]` table every binary up to 0.9 requires (its `stats` field has no
/// serde default, so a manifest without it would not parse there). An
/// older binary that reads this file finds no `schema_version` and takes
/// the pre-migration default: it rebuilds its index once (seconds, no
/// re-embed) and writes its own fields back, which this binary ignores once
/// its index state exists.
#[derive(Serialize)]
struct SharedManifest<'a> {
    project: &'a str,
    created_at: &'a DateTime<Utc>,
    description: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_project_id: Option<&'a str>,
    stats: ManifestStats,
}

/// Composition id recorded when the metadata-vector embed composition is in
/// use (`embeddings.metadata_vector = true`): a per-memory
/// `"{title}. {summary}. tags: …"` row plus content-only chunks. The absent /
/// `None` composition means the legacy `"{summary} {content}"` single text —
/// which is exactly what every pre-tracking manifest deserializes to, so
/// upgraded stores are detected without a schema migration. Defined in
/// `engram-types` next to `EmbeddingsConfig::composition_id` (the single
/// config→manifest mapping); re-exported here beside the fingerprint it
/// stamps.
pub use engram_types::COMPOSITION_METADATA_V1;

/// Identity of the embedding model a store's vectors were generated with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingFingerprint {
    /// Stable model id, e.g. `onnx/all-MiniLM-L6-v2-q` or
    /// `ollama/all-minilm` (from `EmbeddingProvider::model_id`).
    pub model: String,
    /// Embedding dimensionality (also fixed in the index's vectors; kept
    /// here for diagnostics and early, clear dimension-change detection).
    pub dimensions: usize,
    /// Embed-text composition the vectors were built from. `None` = legacy
    /// `"{summary} {content}"`; [`COMPOSITION_METADATA_V1`] = metadata row +
    /// content chunks. Same model, different text — a mismatch means
    /// title/tag signal is missing from (or unexpectedly present in) stored
    /// vectors until a `reindex --embeddings-only`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition: Option<String>,
}

/// How a store's stored embedding fingerprint compares to the embedding
/// model currently in use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbeddingModelStatus {
    /// Stored vectors were produced by the model currently in use.
    Match,
    /// A different model is in use — search would mix/stale-compare vectors.
    Mismatch { stored: String, current: String },
    /// Embedding dimensionality changed (the index would refuse the vectors).
    DimensionMismatch { stored: usize, current: usize },
    /// Same model, but the embed-text composition changed (e.g. the
    /// metadata-vector default flipped on upgrade): old vectors lack the
    /// metadata row, so ranking is skewed between old and new memories.
    CompositionMismatch {
        stored: Option<String>,
        current: Option<String>,
    },
    /// Legacy store with no fingerprint — model identity unknown/unverified.
    Untracked { current: String },
}

impl EmbeddingModelStatus {
    /// Whether stored vectors are safe to search with the current model.
    pub fn is_consistent(&self) -> bool {
        matches!(self, EmbeddingModelStatus::Match)
    }
}

impl EmbeddingFingerprint {
    /// Compare this stored fingerprint against the model currently in use.
    pub fn status(
        &self,
        current_model: &str,
        current_dims: usize,
        current_composition: Option<&str>,
    ) -> EmbeddingModelStatus {
        if self.dimensions != current_dims {
            EmbeddingModelStatus::DimensionMismatch {
                stored: self.dimensions,
                current: current_dims,
            }
        } else if self.model != current_model {
            EmbeddingModelStatus::Mismatch {
                stored: self.model.clone(),
                current: current_model.to_string(),
            }
        } else if self.composition.as_deref() != current_composition {
            EmbeddingModelStatus::CompositionMismatch {
                stored: self.composition.clone(),
                current: current_composition.map(str::to_string),
            }
        } else {
            EmbeddingModelStatus::Match
        }
    }
}

/// Status of `stored` (the manifest fingerprint, or `None` for a legacy
/// store) against the model currently in use.
pub fn embedding_status(
    stored: Option<&EmbeddingFingerprint>,
    current_model: &str,
    current_dims: usize,
    current_composition: Option<&str>,
) -> EmbeddingModelStatus {
    match stored {
        Some(fp) => fp.status(current_model, current_dims, current_composition),
        None => EmbeddingModelStatus::Untracked {
            current: current_model.to_string(),
        },
    }
}

/// Memory count and logical scopes of a store's index
/// ([`crate::index_state::IndexState::stats`]; formerly `[stats]` of the
/// manifest).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestStats {
    /// Total number of memories (shared + personal)
    pub memory_count: usize,
    /// All unique logical scopes used in memories
    pub logical_scopes: Vec<String>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            project: "engramdb-project".to_string(),
            created_at: Utc::now(),
            description: "Agent memory store. See config.toml for retrieval settings.".to_string(),
            parent_project_id: None,
            legacy_schema_version: None,
            legacy_normalizer: None,
            legacy_embedding: None,
            legacy_stats: None,
        }
    }
}

/// Load manifest from manifest.toml
pub async fn load_manifest(path: &Path) -> Result<Manifest> {
    let content = crate::bounded_read::read_config_file(path).await?;
    let manifest: Manifest = toml::from_str(&content)?;
    Ok(manifest)
}

/// Save the shared fields of a manifest to manifest.toml atomically via
/// write-to-temp-then-rename. The `legacy_*` fields are never written (see
/// [`SharedManifest`]), so saving a manifest an older binary wrote removes
/// them.
pub async fn save_manifest(path: &Path, manifest: &Manifest) -> Result<()> {
    let shared = SharedManifest {
        project: &manifest.project,
        created_at: &manifest.created_at,
        description: &manifest.description,
        parent_project_id: manifest.parent_project_id.as_deref(),
        stats: ManifestStats::default(),
    };
    let content = toml::to_string_pretty(&shared)
        .map_err(|e| super::error::StorageError::Validation(e.to_string()))?;
    super::store::atomic_write(path, &content).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn normalizer_stamps_are_ordered() {
        let (base, v) = engram_types::NORMALIZER_STAMP.rsplit_once("-v").unwrap();
        let v: u64 = v.parse().unwrap();
        assert!(!normalizer_is_stale(Some(engram_types::NORMALIZER_STAMP)));
        assert!(!normalizer_is_stale(Some(&format!("{base}-v{}", v + 1))));
        assert!(normalizer_is_stale(Some(&format!(
            "{base}-v{}",
            v.saturating_sub(1)
        ))));
        assert!(normalizer_is_stale(None));
        assert!(normalizer_is_stale(Some("another-normalizer-v9")));
        assert!(normalizer_is_stale(Some("garbage")));
    }

    #[test]
    fn test_manifest_default() {
        let manifest = Manifest::default();
        assert!(!manifest.has_legacy_index_fields());
    }

    /// A manifest written by an older binary still parses, and its index
    /// fields are read as legacy ones; a manifest from before
    /// `schema_version` existed seeds the pre-migration baseline.
    #[test]
    fn legacy_manifest_fields_are_read_as_legacy() {
        let toml = r#"
project = "p"
created_at = "2020-01-01T00:00:00Z"
description = "d"
[stats]
memory_count = 3
logical_scopes = []
"#;
        let m: Manifest = toml::from_str(toml).unwrap();
        assert!(m.legacy_schema_version.is_none());
        assert!(m.has_legacy_index_fields());
        let state = crate::index_state::IndexState::from_legacy(&m).unwrap();
        assert_eq!(state.schema_version, "0.1.0");
        assert_eq!(state.stats.memory_count, 3);

        let toml = r#"
schema_version = "0.9.0"
normalizer = "x-v1"
project = "p"
created_at = "2020-01-01T00:00:00Z"
description = "d"
[stats]
memory_count = 0
logical_scopes = []
[embedding]
model = "m"
dimensions = 384
"#;
        let m: Manifest = toml::from_str(toml).unwrap();
        let state = crate::index_state::IndexState::from_legacy(&m).unwrap();
        assert_eq!(state.schema_version, "0.9.0");
        assert_eq!(state.normalizer.as_deref(), Some("x-v1"));
        assert_eq!(state.embedding.unwrap().model, "m");
    }

    /// The migration gate compares by version *ordering*, not equality: a store
    /// behind current migrates, one at/ahead of current does not (so a newer
    /// binary's store is never silently downgraded), and garbage migrates.
    #[test]
    fn schema_version_ordering_gates_migration() {
        // At current → no migration.
        assert!(schema_version_is_current(CURRENT_SCHEMA_VERSION));
        // Behind current → needs migration.
        assert!(!schema_version_is_current("0.1.0"));
        assert!(!schema_version_is_current("0.1.9"));
        assert!(!schema_version_is_current("0.2.0"));
        assert!(!schema_version_is_current("0.3.0")); // pre-audience, behind 0.4.0
        assert!(!schema_version_is_current("0.5.0")); // pre-conversations, behind 0.6.0
        assert!(!schema_version_is_current("0.6.0")); // pre-source_sessions, behind 0.7.0
        assert!(!schema_version_is_current("0.8.0")); // pre-edges, behind 0.9.0

        // Ahead of current → must NOT migrate (no silent downgrade).
        assert!(schema_version_is_current("0.10.0"));
        assert!(schema_version_is_current("1.0.0"));
        // Short / unparseable forms.
        assert!(!schema_version_is_current("0.3")); // 0.3.0, behind 0.4.0
        assert!(!schema_version_is_current("0.2")); // 0.2.0, behind
        assert!(!schema_version_is_current("garbage"));
        assert!(!schema_version_is_current(""));
    }

    #[tokio::test]
    async fn test_save_load_roundtrip() {
        let dir = tempdir().unwrap();
        let manifest_path = dir.path().join("manifest.toml");

        let original = Manifest {
            project: "test_project".to_string(),
            description: "Test description".to_string(),
            parent_project_id: Some("abc".to_string()),
            ..Default::default()
        };

        save_manifest(&manifest_path, &original).await.unwrap();
        let loaded = load_manifest(&manifest_path).await.unwrap();

        assert_eq!(loaded.project, original.project);
        assert_eq!(loaded.description, original.description);
        assert_eq!(loaded.parent_project_id, original.parent_project_id);
        assert_eq!(loaded.created_at, original.created_at);
        assert!(!loaded.has_legacy_index_fields());
    }

    /// ST-2: the committed manifest carries no index state, only the empty
    /// `[stats]` an older binary needs to parse it. Saving a manifest an
    /// older binary wrote drops its index fields.
    #[tokio::test]
    async fn saved_manifest_carries_no_index_state_but_stays_readable_by_old_binaries() {
        /// The 0.9 shape of the manifest: `stats` is required there.
        #[derive(Deserialize)]
        #[allow(dead_code)]
        struct OldManifest {
            #[serde(default = "default_schema_version")]
            schema_version: String,
            project: String,
            created_at: DateTime<Utc>,
            description: String,
            stats: ManifestStats,
        }
        let dir = tempdir().unwrap();
        let path = dir.path().join("manifest.toml");
        let mut m = Manifest {
            project: "p".to_string(),
            ..Default::default()
        };
        m.legacy_schema_version = Some("0.9.0".into());
        m.legacy_normalizer = Some("n-v1".into());
        m.legacy_embedding = Some(EmbeddingFingerprint {
            model: "m".into(),
            dimensions: 384,
            composition: None,
        });
        m.legacy_stats = Some(ManifestStats {
            memory_count: 12,
            logical_scopes: vec!["a".into()],
        });
        save_manifest(&path, &m).await.unwrap();

        let raw = tokio::fs::read_to_string(&path).await.unwrap();
        for key in [
            "schema_version",
            "normalizer",
            "embedding",
            "memory_count = 12",
        ] {
            assert!(!raw.contains(key), "{key} written:\n{raw}");
        }
        let old: OldManifest = toml::from_str(&raw).expect("an old binary parses it");
        assert_eq!(old.schema_version, "0.1.0", "an old binary migrates once");
        assert_eq!(old.stats, ManifestStats::default());
        assert!(!load_manifest(&path)
            .await
            .unwrap()
            .has_legacy_index_fields());
    }

    #[tokio::test]
    async fn test_load_manifest_file_not_found() {
        let result = load_manifest(Path::new("/nonexistent/path/manifest.toml")).await;
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            super::super::error::StorageError::Io(_)
        ));
    }

    #[tokio::test]
    async fn test_load_manifest_invalid_toml() {
        let dir = tempdir().unwrap();
        let manifest_path = dir.path().join("manifest.toml");

        tokio::fs::write(&manifest_path, "invalid { toml content")
            .await
            .unwrap();

        let result = load_manifest(&manifest_path).await;
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            super::super::error::StorageError::Toml(_)
        ));
    }

    // --- Embedding model-identity lifecycle (silent-corruption guards) ---

    #[test]
    fn embedding_status_truth_table() {
        let fp = EmbeddingFingerprint {
            model: "onnx/all-MiniLM-L6-v2-q".to_string(),
            dimensions: 384,
            composition: None,
        };

        // Match: same model, same dims, same (legacy) composition.
        assert_eq!(
            embedding_status(Some(&fp), "onnx/all-MiniLM-L6-v2-q", 384, None),
            EmbeddingModelStatus::Match
        );
        assert!(embedding_status(Some(&fp), "onnx/all-MiniLM-L6-v2-q", 384, None).is_consistent());

        // Mismatch: same dims, different model.
        assert_eq!(
            embedding_status(Some(&fp), "onnx/all-MiniLM-L6-v2", 384, None),
            EmbeddingModelStatus::Mismatch {
                stored: "onnx/all-MiniLM-L6-v2-q".to_string(),
                current: "onnx/all-MiniLM-L6-v2".to_string(),
            }
        );

        // DimensionMismatch must win even when the model name ALSO differs
        // (arm priority: dimensions checked before model — a regression here
        // would misclassify a schema-breaking change as a soft Mismatch).
        assert_eq!(
            embedding_status(Some(&fp), "onnx/nomic-embed-text-v1.5", 768, None),
            EmbeddingModelStatus::DimensionMismatch {
                stored: 384,
                current: 768,
            }
        );

        // CompositionMismatch: same model + dims, composition changed — the
        // upgrade path (legacy-stamped store, metadata-vector default on).
        assert_eq!(
            embedding_status(
                Some(&fp),
                "onnx/all-MiniLM-L6-v2-q",
                384,
                Some(COMPOSITION_METADATA_V1)
            ),
            EmbeddingModelStatus::CompositionMismatch {
                stored: None,
                current: Some(COMPOSITION_METADATA_V1.to_string()),
            }
        );
        // ...and the reverse (user turned the flag off after stamping).
        let fp_meta = EmbeddingFingerprint {
            composition: Some(COMPOSITION_METADATA_V1.to_string()),
            ..fp.clone()
        };
        assert_eq!(
            embedding_status(Some(&fp_meta), "onnx/all-MiniLM-L6-v2-q", 384, None),
            EmbeddingModelStatus::CompositionMismatch {
                stored: Some(COMPOSITION_METADATA_V1.to_string()),
                current: None,
            }
        );
        // Matching metadata-v1 composition on both sides is consistent.
        assert!(embedding_status(
            Some(&fp_meta),
            "onnx/all-MiniLM-L6-v2-q",
            384,
            Some(COMPOSITION_METADATA_V1)
        )
        .is_consistent());
        // A model swap outranks the composition delta (one remediation
        // message, the more severe one).
        assert_eq!(
            embedding_status(
                Some(&fp),
                "onnx/all-MiniLM-L6-v2",
                384,
                Some(COMPOSITION_METADATA_V1)
            ),
            EmbeddingModelStatus::Mismatch {
                stored: "onnx/all-MiniLM-L6-v2-q".to_string(),
                current: "onnx/all-MiniLM-L6-v2".to_string(),
            }
        );

        // Untracked: legacy store, no fingerprint.
        assert_eq!(
            embedding_status(None, "onnx/all-MiniLM-L6-v2-q", 384, None),
            EmbeddingModelStatus::Untracked {
                current: "onnx/all-MiniLM-L6-v2-q".to_string(),
            }
        );

        // Only Match is consistent.
        for s in [
            EmbeddingModelStatus::Mismatch {
                stored: "a".into(),
                current: "b".into(),
            },
            EmbeddingModelStatus::DimensionMismatch {
                stored: 1,
                current: 2,
            },
            EmbeddingModelStatus::CompositionMismatch {
                stored: None,
                current: Some(COMPOSITION_METADATA_V1.to_string()),
            },
            EmbeddingModelStatus::Untracked {
                current: "x".into(),
            },
        ] {
            assert!(!s.is_consistent(), "{s:?} must not be consistent");
        }
    }
}
