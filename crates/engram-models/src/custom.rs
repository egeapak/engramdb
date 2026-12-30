//! Custom user-trained `.engw` model discovery, SHA-256 verification, and
//! pure-Rust `engram-infer` providers (`EngwReranker`, `EngwNliProvider`, and
//! custom `EngwEmbeddingProvider` loader).
//!
//! Reads `<custom_models_dir>/manifest.toml` written by `engram-train`. Any
//! missing file, path traversal attempt, SHA-256 mismatch, or smoke-test
//! failure logs a `tracing::warn!` and returns `None` so callers fall back
//! cleanly to stock weights.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use engram_infer::{CrossEncoder, EngwReader, ModelKind, Workspace};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

use crate::embeddings::EngwEmbeddingProvider;
use crate::nli::{NliProvider, NliResult};
use crate::rerank::{RerankScore, Reranker};

const DEFAULT_MAX_TOKENS: usize = 512;

#[derive(Debug, Deserialize)]
struct CustomManifest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    #[serde(default)]
    roles: BTreeMap<String, RoleManifest>,
}

fn default_schema_version() -> u32 {
    1
}

#[derive(Debug, Deserialize)]
struct RoleManifest {
    active: Option<String>,
    #[serde(default)]
    versions: Vec<VersionEntry>,
}

#[derive(Debug, Deserialize)]
struct VersionEntry {
    id: String,
    base_model: String,
    engw_file: String,
    tokenizer_file: String,
    sha256: String,
    #[serde(default)]
    adapter_file: Option<String>,
    #[serde(default)]
    adapter_sha256: Option<String>,
    #[serde(default = "default_adapter_strength")]
    adapter_strength: f32,
    /// `"active"` | `"inactive"` | `"rejected"` (written by `engram-train`).
    /// A `rejected` entry is never loaded, even when a hand-edited manifest
    /// names it as `active`.
    #[serde(default)]
    status: Option<String>,
    /// The encoder width `engram-train` recorded: an embedding model's vector
    /// width, checked against `[embeddings].dimensions` before the model is
    /// used.
    #[serde(default)]
    hidden_size: Option<usize>,
}

impl VersionEntry {
    fn rejected(&self) -> bool {
        self.status.as_deref() == Some("rejected")
    }
}

fn default_adapter_strength() -> f32 {
    1.0
}

const MAX_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;
const MAX_TOKENIZER_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ADAPTER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ENGW_BYTES: u64 = 512 * 1024 * 1024;

/// Verified custom `.engw` artifact (plus optional standalone `.engl` LoRA
/// adapter and `tokenizer.json`) resolved from `manifest.toml`, carrying
/// verified bytes to avoid TOCTOU or double reads.
#[derive(Debug, Clone)]
pub struct ResolvedCustomModel {
    pub version_id: String,
    pub base_model: String,
    pub engw_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub sha256: String,
    pub engw_bytes: Vec<u8>,
    pub tokenizer_bytes: Vec<u8>,
    pub adapter_bytes: Option<Vec<u8>>,
    pub adapter_sha256: Option<String>,
    pub adapter_strength: f32,
}

impl ResolvedCustomModel {
    /// Stable model identifier for `EmbeddingFingerprint` mismatch detection
    /// (e.g. `engw/custom/minilm-l6@a1b2c3d4`, `engw/custom/minilm-l6@a1b2c3d4+e5f60708`,
    /// or `engw/custom/minilm-l6@a1b2c3d4+e5f60708@0.500` when `adapter_strength != 1.0`).
    /// When `adapter_strength == 0.0`, the adapter is a no-op so the base ID is returned.
    pub fn fingerprint_model_id(&self) -> String {
        format_model_id(
            &self.base_model,
            &self.sha256,
            self.adapter_sha256.as_deref(),
            self.adapter_strength,
        )
    }
}

/// The one formatting of a custom model's id, shared by the verified
/// [`ResolvedCustomModel::fingerprint_model_id`] and the manifest-only
/// [`active_custom_model_in`], so the id a load reports and the id a key or a
/// fingerprint expects can only differ when the files do not match the
/// manifest. Hex digests are lower-cased.
fn format_model_id(
    base_model: &str,
    sha256: &str,
    adapter_sha256: Option<&str>,
    adapter_strength: f32,
) -> String {
    let short: String = sha256
        .chars()
        .take(8)
        .collect::<String>()
        .to_ascii_lowercase();
    if let Some(adapter_sha) = adapter_sha256 {
        if adapter_strength == 0.0 {
            return format!("engw/custom/{base_model}@{short}");
        }
        let ashort: String = adapter_sha
            .chars()
            .take(8)
            .collect::<String>()
            .to_ascii_lowercase();
        if (adapter_strength - 1.0).abs() <= f32::EPSILON {
            format!("engw/custom/{base_model}@{short}+{ashort}")
        } else {
            format!("engw/custom/{base_model}@{short}+{ashort}@{adapter_strength:.3}")
        }
    } else {
        format!("engw/custom/{base_model}@{short}")
    }
}

/// Resolves `<global_data_dir>/models/custom`, overridable via `ENGRAMDB_CUSTOM_MODELS_DIR`.
pub fn custom_models_dir() -> Result<PathBuf> {
    if let Ok(v) = std::env::var("ENGRAMDB_CUSTOM_MODELS_DIR") {
        if !v.trim().is_empty() {
            return Ok(PathBuf::from(v));
        }
    }
    Ok(engram_storage::paths::global_data_dir()?
        .join("models")
        .join("custom"))
}

fn safe_subpath(dir: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || p.is_absolute() {
        bail!("custom manifest path '{rel}' must be relative");
    }
    let mut cur = dir.to_path_buf();
    for c in p.components() {
        match c {
            Component::Normal(seg) => {
                cur.push(seg);
                let meta = fs::symlink_metadata(&cur).with_context(|| {
                    format!("stat custom manifest path component {}", cur.display())
                })?;
                if meta.file_type().is_symlink() {
                    bail!(
                        "custom manifest path '{rel}' traverses a symlink at {}",
                        cur.display()
                    );
                }
            }
            _ => bail!("custom manifest path '{rel}' contains disallowed component"),
        }
    }
    Ok(cur)
}

#[cfg(test)]
thread_local! {
    /// A path whose open fails with EIO on this thread (tests: an I/O error
    /// root's permissions cannot produce).
    static FAIL_OPEN: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn read_regular_file_capped(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let lmeta = fs::symlink_metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if lmeta.file_type().is_symlink() || !lmeta.is_file() {
        bail!("{} is not a regular non-symlink file", path.display());
    }
    #[cfg(test)]
    if FAIL_OPEN.with(|f| f.borrow().as_deref() == Some(path)) {
        return Err(std::io::Error::from_raw_os_error(5))
            .context(format!("open {}", path.display()));
    }
    let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("fstat {}", path.display()))?;
    if !meta.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if lmeta.dev() != meta.dev() || lmeta.ino() != meta.ino() {
            bail!(
                "{} changed during open (possible symlink swap)",
                path.display()
            );
        }
    }
    if meta.len() > max_bytes {
        bail!(
            "{} exceeds size limit ({} > {max_bytes} bytes)",
            path.display(),
            meta.len()
        );
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .with_context(|| format!("read {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!("{} exceeded size limit ({max_bytes} bytes)", path.display());
    }
    Ok(buf)
}

fn sha256_bytes_and_hex(bytes: &[u8]) -> ([u8; 32], String) {
    let digest = Sha256::digest(bytes);
    let mut raw = [0u8; 32];
    raw.copy_from_slice(&digest);
    let hex = engram_types::hex::lower_hex(&raw);
    (raw, hex)
}

/// Resolves and SHA-256-verifies the active custom model for `role` (`"embed"`,
/// `"rerank"`, or `"nli"`) in `dir`. Returns `None` (logging a warning on
/// corruption) so callers always fall back safely to stock weights.
pub fn resolve_active_custom_model_in(dir: &Path, role: &str) -> Option<ResolvedCustomModel> {
    let manifest = read_manifest(dir)?;
    resolve_entry(dir, role, &manifest)
}

/// Reads and parses `<dir>/manifest.toml`. `None` when there is none (silent)
/// or when it cannot be read, parsed or has another schema (warned).
fn read_manifest(dir: &Path) -> Option<CustomManifest> {
    let manifest_raw_path = dir.join("manifest.toml");
    if fs::symlink_metadata(&manifest_raw_path).is_err() {
        return None;
    }
    let manifest_path = match safe_subpath(dir, "manifest.toml") {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                path = %manifest_raw_path.display(),
                error = %e,
                "Invalid custom model manifest path; falling back to stock weights"
            );
            return None;
        }
    };
    let manifest_bytes = match read_regular_file_capped(&manifest_path, MAX_MANIFEST_BYTES) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(
                path = %manifest_path.display(),
                error = %e,
                "Failed to read custom model manifest; falling back to stock weights"
            );
            return None;
        }
    };
    let raw = match String::from_utf8(manifest_bytes) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(
                path = %manifest_path.display(),
                error = %e,
                "Custom model manifest is not valid UTF-8; falling back to stock weights"
            );
            return None;
        }
    };
    let manifest: CustomManifest = match toml::from_str(&raw) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(
                path = %manifest_path.display(),
                error = %e,
                "Failed to parse custom model manifest; falling back to stock weights"
            );
            return None;
        }
    };
    if manifest.schema_version != 1 {
        tracing::warn!(
            schema_version = manifest.schema_version,
            "Unsupported custom model manifest schema_version; falling back to stock weights"
        );
        return None;
    }
    Some(manifest)
}

/// The active entry of `role` in `manifest`, or `None` (warned when the
/// manifest names an entry it does not hold, or a rejected one).
fn active_entry<'m>(manifest: &'m CustomManifest, role: &str) -> Option<&'m VersionEntry> {
    let rm = manifest.roles.get(role)?;
    let active_id = rm.active.as_deref()?;
    let Some(entry) = rm.versions.iter().find(|v| v.id == active_id) else {
        tracing::warn!(
            role,
            active_id,
            "Active custom model version missing from manifest; falling back to stock weights"
        );
        return None;
    };
    if entry.rejected() {
        tracing::warn!(
            role,
            active_id,
            "Active custom model version is marked rejected; falling back to stock weights"
        );
        return None;
    }
    Some(entry)
}

/// Why an active entry did not resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unresolved {
    /// Nothing active for the role (or the entry is rejected or missing).
    Inactive,
    /// The file system refused (open, stat, read, a symlinked or vanished
    /// path): may succeed on the next attempt, so it is never recorded.
    Transient,
    /// The bytes or the entry are wrong (digest mismatch, unparseable
    /// adapter, bad adapter fields): the same files fail the same way.
    Permanent,
}

/// Reads and verifies the active entry of `role` in `manifest`.
fn resolve_entry(dir: &Path, role: &str, manifest: &CustomManifest) -> Option<ResolvedCustomModel> {
    resolve_entry_detailed(dir, role, manifest).ok()
}

fn resolve_entry_detailed(
    dir: &Path,
    role: &str,
    manifest: &CustomManifest,
) -> std::result::Result<ResolvedCustomModel, Unresolved> {
    let Some(entry) = active_entry(manifest, role) else {
        return Err(Unresolved::Inactive);
    };

    let engw_path = match safe_subpath(dir, &entry.engw_file) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(role, error = %e, "Invalid custom .engw path; falling back to stock");
            return Err(Unresolved::Transient);
        }
    };
    let tokenizer_path = match safe_subpath(dir, &entry.tokenizer_file) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(role, error = %e, "Invalid custom tokenizer path; falling back to stock");
            return Err(Unresolved::Transient);
        }
    };
    let tokenizer_bytes = match read_regular_file_capped(&tokenizer_path, MAX_TOKENIZER_BYTES) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(
                role,
                path = %tokenizer_path.display(),
                error = %e,
                "Failed to read custom tokenizer; falling back to stock"
            );
            return Err(Unresolved::Transient);
        }
    };
    let engw_bytes = match read_regular_file_capped(&engw_path, MAX_ENGW_BYTES) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(
                role,
                path = %engw_path.display(),
                error = %e,
                "Failed to read custom .engw; falling back to stock"
            );
            return Err(Unresolved::Transient);
        }
    };
    let (base_digest, actual_sha) = sha256_bytes_and_hex(&engw_bytes);
    if !actual_sha.eq_ignore_ascii_case(&entry.sha256) {
        tracing::warn!(
            role,
            expected = %entry.sha256,
            actual = %actual_sha,
            "Custom .engw SHA-256 mismatch; falling back to stock weights"
        );
        return Err(Unresolved::Permanent);
    }

    let (adapter_bytes, adapter_sha256) = if let Some(ref adapter_rel) = entry.adapter_file {
        if !entry.adapter_strength.is_finite() {
            tracing::warn!(
                role,
                strength = entry.adapter_strength,
                "Non-finite custom adapter_strength; falling back to stock weights"
            );
            return Err(Unresolved::Permanent);
        }
        let Some(ref expected_adapter_sha) = entry.adapter_sha256 else {
            tracing::warn!(
                role,
                "Custom manifest entry has adapter_file without adapter_sha256; falling back to stock"
            );
            return Err(Unresolved::Permanent);
        };
        let adapter_path = match safe_subpath(dir, adapter_rel) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(role, error = %e, "Invalid custom .engl path; falling back to stock");
                return Err(Unresolved::Transient);
            }
        };
        let bytes = match read_regular_file_capped(&adapter_path, MAX_ADAPTER_BYTES) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    role,
                    path = %adapter_path.display(),
                    error = %e,
                    "Failed to read custom .engl; falling back to stock"
                );
                return Err(Unresolved::Transient);
            }
        };
        let (_, actual_adapter_sha) = sha256_bytes_and_hex(&bytes);
        if !actual_adapter_sha.eq_ignore_ascii_case(expected_adapter_sha) {
            tracing::warn!(
                role,
                expected = %expected_adapter_sha,
                actual = %actual_adapter_sha,
                "Custom .engl SHA-256 mismatch; falling back to stock weights"
            );
            return Err(Unresolved::Permanent);
        }
        let parsed_adapter = match engram_infer::LoraAdapter::from_bytes(&bytes) {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!(
                    role,
                    error = %e,
                    "Failed to parse custom .engl adapter; falling back to stock weights"
                );
                return Err(Unresolved::Permanent);
            }
        };
        if let Err(e) = parsed_adapter.verify_base_sha256(&base_digest) {
            tracing::warn!(
                role,
                error = %e,
                "Custom .engl base_sha256 mismatch against base .engw; falling back to stock weights"
            );
            return Err(Unresolved::Permanent);
        }
        (Some(bytes), Some(actual_adapter_sha))
    } else {
        (None, None)
    };

    Ok(ResolvedCustomModel {
        version_id: entry.id.clone(),
        base_model: entry.base_model.clone(),
        engw_path,
        tokenizer_path,
        sha256: actual_sha,
        engw_bytes,
        tokenizer_bytes,
        adapter_bytes,
        adapter_sha256,
        adapter_strength: entry.adapter_strength,
    })
}

/// Resolves the active custom model for `role` from the default `custom_models_dir()`.
pub fn resolve_active_custom_model(role: &str) -> Option<ResolvedCustomModel> {
    let dir = custom_models_dir().ok()?;
    resolve_active_custom_model_in(&dir, role)
}

/// What the manifest says is active for a role, read **without** reading or
/// hashing the weights: cheap enough to run on every provider lookup.
///
/// `model_id` is the id the loaded model reports
/// ([`ResolvedCustomModel::fingerprint_model_id`]) when its files match the
/// manifest, so it can key a cache entry and stand in a store's embedding
/// fingerprint before anything is loaded. A load verifies the SHA-256 digests
/// and refuses a model whose id differs from the one asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveCustomModel {
    /// The manifest entry's `id` (for messages).
    pub version_id: String,
    /// The id the verified model reports: base model, the first 8 hex digits
    /// of the `.engw` SHA-256 and, with an adapter, of the `.engl` SHA-256
    /// and its strength.
    pub model_id: String,
    /// The encoder width the manifest records, when it records one.
    pub hidden_size: Option<usize>,
    /// The entry's files (weights, tokenizer, adapter): their identity is
    /// part of a load-failure record, so replacing them retries the load.
    files: Vec<PathBuf>,
}

/// The active entry of `role` (`"embed"`, `"rerank"`, `"nli"`) in
/// `<dir>/manifest.toml`, checked without reading the weights: the entry
/// exists and is not rejected, its digests are 64 hex digits, and its files
/// are regular files (no symlink) within the size limits. `None` falls back to
/// the built-in model; every reason but "no manifest" / "nothing active" is
/// warned.
pub fn active_custom_model_in(dir: &Path, role: &str) -> Option<ActiveCustomModel> {
    let manifest = read_manifest(dir)?;
    active_from_manifest(dir, role, &manifest)
}

fn active_from_manifest(
    dir: &Path,
    role: &str,
    manifest: &CustomManifest,
) -> Option<ActiveCustomModel> {
    let entry = active_entry(manifest, role)?;
    let is_digest = |d: &str| d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit());
    if !is_digest(&entry.sha256)
        || entry
            .adapter_sha256
            .as_deref()
            .is_some_and(|d| !is_digest(d))
    {
        tracing::warn!(
            role,
            version = %entry.id,
            "Custom model manifest entry has a malformed SHA-256; falling back to stock weights"
        );
        return None;
    }
    if entry.adapter_file.is_some()
        && (entry.adapter_sha256.is_none() || !entry.adapter_strength.is_finite())
    {
        tracing::warn!(
            role,
            version = %entry.id,
            "Custom model manifest entry has an adapter without a digest or with a non-finite \
             strength; falling back to stock weights"
        );
        return None;
    }
    let mut files = vec![
        (&entry.engw_file, MAX_ENGW_BYTES),
        (&entry.tokenizer_file, MAX_TOKENIZER_BYTES),
    ];
    if let Some(adapter) = &entry.adapter_file {
        files.push((adapter, MAX_ADAPTER_BYTES));
    }
    let mut paths = Vec::with_capacity(files.len());
    for (rel, max) in files {
        let ok = safe_subpath(dir, rel).and_then(|path| {
            let meta = fs::symlink_metadata(&path)?;
            if !meta.is_file() || meta.len() > max {
                bail!(
                    "{} is not a regular file within {max} bytes",
                    path.display()
                );
            }
            Ok(path)
        });
        if let Ok(path) = &ok {
            paths.push(path.clone());
        }
        if let Err(e) = ok {
            tracing::warn!(
                role,
                version = %entry.id,
                error = %e,
                "Custom model file unusable; falling back to stock weights"
            );
            return None;
        }
    }
    Some(ActiveCustomModel {
        version_id: entry.id.clone(),
        model_id: format_model_id(
            &entry.base_model,
            &entry.sha256,
            entry
                .adapter_file
                .as_ref()
                .and(entry.adapter_sha256.as_deref()),
            entry.adapter_strength,
        ),
        hidden_size: entry.hidden_size,
        files: paths,
    })
}

/// The manifest's identity on disk: a rewrite (`engram-train` writes it
/// through a temp file and a rename) changes the inode, the size or the
/// modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ManifestStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    dev: u64,
}

impl ManifestStamp {
    fn of(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            dev: meta.dev(),
        }
    }
}

impl ManifestStamp {
    /// A text form that is the same in every process (for the load-failure
    /// record, which other processes read).
    fn token(&self) -> String {
        let modified = self
            .modified
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        #[cfg(unix)]
        return format!("{}:{modified}:{}:{}", self.len, self.ino, self.dev);
        #[cfg(not(unix))]
        format!("{}:{modified}", self.len)
    }
}

type ActiveByRole = BTreeMap<String, ActiveCustomModel>;

/// Per manifest directory: the stamp the manifest had and what was active
/// in it then. A lookup costs one `stat` while the manifest is unchanged, so
/// provider resolution can ask on every request and still pick up an
/// `activate` / `rollback` on the next one.
type Memo = std::sync::Mutex<BTreeMap<PathBuf, (ManifestStamp, Arc<ActiveByRole>)>>;

fn memo() -> &'static Memo {
    static MEMO: std::sync::OnceLock<Memo> = std::sync::OnceLock::new();
    MEMO.get_or_init(Default::default)
}

/// [`active_custom_model_in`], memoized per manifest stamp (so the warnings
/// for a broken manifest are logged once per change, not per request). No
/// manifest costs one failed `stat`.
pub fn active_custom_model_cached_in(dir: &Path, role: &str) -> Option<ActiveCustomModel> {
    let meta = fs::symlink_metadata(dir.join("manifest.toml")).ok()?;
    let stamp = ManifestStamp::of(&meta);
    let found = active_for_stamp(dir, role, stamp)?;
    if load_failed(dir, role, &found, stamp) {
        return None;
    }
    Some(found)
}

fn active_for_stamp(dir: &Path, role: &str, stamp: ManifestStamp) -> Option<ActiveCustomModel> {
    let mut memo = memo().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((seen, active)) = memo.get(dir) {
        if *seen == stamp {
            return active.get(role).cloned();
        }
    }
    let active: ActiveByRole = match read_manifest(dir) {
        Some(manifest) => manifest
            .roles
            .keys()
            .filter_map(|r| Some((r.clone(), active_from_manifest(dir, r, &manifest)?)))
            .collect(),
        None => ActiveByRole::new(),
    };
    let found = active.get(role).cloned();
    memo.insert(dir.to_path_buf(), (stamp, Arc::new(active)));
    found
}

// --- Load failures -------------------------------------------------------
//
// A model the manifest names active but that does not load because of what
// it *is* (digest mismatch, unparseable weights or adapter, a failed smoke
// check, a version activated with `--force-activate` that produces NaN) must
// stop being "active" for every reader, not only for the loader: otherwise
// the cache key and the expected store fingerprint keep naming the custom
// model while the built-in one serves, `doctor` asks for a reindex that
// cannot help, and cross-store equalization stays on. So such a failure is
// recorded, in this process and in `<dir>/load-failed/<role>` for other
// processes (the daemon loads, the CLI's `doctor` reads).
//
// The record names the model id, the manifest's identity and each of the
// entry's files' identities (size, mtime, inode), all read **before** the
// load: a manifest rewrite (`engram-train activate`, `rollback`) or a
// replaced file makes it stale, and the next lookup tries again. A
// re-activation racing the failed load therefore leaves a record under the
// old manifest identity, which the new one does not match. File-system
// errors (EMFILE, EIO, a vanished or symlinked path) are never recorded:
// they may not repeat. A file read mid-copy fails its digest and is
// recorded, but under the identity it had then, which the finished copy
// changes.

const FAILED_DIR: &str = "load-failed";

/// The identity of everything a load read: the manifest and the entry's
/// files. `None` when one of them cannot be `stat`ed.
fn load_identity(stamp: ManifestStamp, files: &[PathBuf]) -> Option<String> {
    let mut out = stamp.token();
    for path in files {
        let meta = fs::symlink_metadata(path).ok()?;
        out.push(' ');
        out.push_str(&ManifestStamp::of(&meta).token());
    }
    Some(out)
}

fn failure_record(model_id: &str, identity: &str) -> String {
    format!("{model_id}\n{identity}\n")
}

/// Records made by this process: `(dir, role, record)`. Kept even when the
/// file cannot be written.
fn local_failures(
) -> &'static std::sync::Mutex<std::collections::HashSet<(PathBuf, String, String)>> {
    static FAILED: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<(PathBuf, String, String)>>,
    > = std::sync::OnceLock::new();
    FAILED.get_or_init(Default::default)
}

/// Whether loading `active` for `role` failed, here or in another process,
/// with the manifest at `stamp` and the entry's files as they are now. Costs
/// one `stat` of the record while there is none; otherwise the files are
/// `stat`ed and a few bytes read.
fn load_failed(dir: &Path, role: &str, active: &ActiveCustomModel, stamp: ManifestStamp) -> bool {
    let path = dir.join(FAILED_DIR).join(role);
    let shared = fs::symlink_metadata(&path).is_ok();
    let local = {
        let failures = local_failures().lock().unwrap_or_else(|e| e.into_inner());
        failures
            .iter()
            .any(|(d, r, _)| d.as_path() == dir && r == role)
    };
    if !shared && !local {
        return false;
    }
    let Some(identity) = load_identity(stamp, &active.files) else {
        return false;
    };
    let record = failure_record(&active.model_id, &identity);
    if local
        && local_failures()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&(dir.to_path_buf(), role.to_string(), record.clone()))
    {
        return true;
    }
    shared && read_regular_file_capped(&path, 4096).is_ok_and(|bytes| bytes == record.as_bytes())
}

/// Records that `model_id` failed to load for `role` with the manifest and
/// files at `identity` (read before the load). Writing the shared record is
/// best effort (warned).
fn mark_load_failed(dir: &Path, role: &str, model_id: &str, identity: &str) {
    let record = failure_record(model_id, identity);
    local_failures()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((dir.to_path_buf(), role.to_string(), record.clone()));
    let write = || -> Result<()> {
        let failed_dir = safe_subpath_create(dir, FAILED_DIR)?;
        let mut tmp = tempfile::NamedTempFile::new_in(&failed_dir)?;
        std::io::Write::write_all(&mut tmp, record.as_bytes())?;
        engram_storage::replace_file::persist_replacing(tmp, &failed_dir.join(role))?;
        Ok(())
    };
    match write() {
        Ok(()) => tracing::warn!(
            role,
            model = model_id,
            "Custom model failed to load; using the built-in model until the manifest or its \
             files change"
        ),
        Err(e) => tracing::warn!(
            role,
            model = model_id,
            error = %e,
            "Custom model failed to load and the failure could not be recorded for other \
             processes; using the built-in model in this one"
        ),
    }
}

/// `<dir>/<name>`, created if missing; refused when it is a symlink or not a
/// directory.
fn safe_subpath_create(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => Ok(path),
        Ok(_) => bail!("{} is not a directory", path.display()),
        Err(_) => {
            fs::create_dir(&path).with_context(|| format!("create {}", path.display()))?;
            Ok(path)
        }
    }
}

/// Forgets this process's failure records (tests: what another process
/// sees).
#[cfg(test)]
fn forget_local_failures() {
    local_failures()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// [`active_custom_model_cached_in`] for the default [`custom_models_dir`].
pub fn active_custom_model(role: &str) -> Option<ActiveCustomModel> {
    let dir = custom_models_dir().ok()?;
    active_custom_model_cached_in(&dir, role)
}

/// Loads the active model of `role` in `dir` with `build`, after checking
/// it is the one `expected_id` names ([`ActiveCustomModel::model_id`]) and
/// verifying its files. A manifest rewritten between the lookup and the load
/// gives `None` (warned) instead of a model under another id. A failure the
/// same files would repeat (digest, parse, `build` returning `None`) is
/// recorded under the identity read before the load; a file-system error is
/// not.
fn load_expected<T>(
    dir: &Path,
    role: &str,
    expected_id: &str,
    build: impl FnOnce(&ResolvedCustomModel) -> Option<T>,
) -> Option<T> {
    let stamp = ManifestStamp::of(&fs::symlink_metadata(dir.join("manifest.toml")).ok()?);
    let manifest = read_manifest(dir)?;
    let active = active_from_manifest(dir, role, &manifest)?;
    if active.model_id != expected_id {
        tracing::warn!(
            role,
            expected = expected_id,
            found = %active.model_id,
            "The active custom model changed while loading; falling back to stock weights"
        );
        return None;
    }
    // Read before the files are, so a record never names a later state.
    let identity = load_identity(stamp, &active.files)?;
    match resolve_entry_detailed(dir, role, &manifest) {
        Ok(resolved) => {
            let built = build(&resolved);
            if built.is_none() {
                mark_load_failed(dir, role, expected_id, &identity);
            }
            built
        }
        Err(Unresolved::Permanent) => {
            mark_load_failed(dir, role, expected_id, &identity);
            None
        }
        Err(Unresolved::Transient | Unresolved::Inactive) => None,
    }
}

/// Loads the custom embedding model `expected_id` names from `dir`
/// (verified, smoke-checked, synchronously: safe to call from a blocking
/// thread or a sync loader). `max_tokens` is the chunk window of the built-in
/// model it replaces, so chunking does not change with the model.
pub fn load_custom_embedding_provider_expected_in(
    dir: &Path,
    expected_id: &str,
    max_tokens: usize,
) -> Option<EngwEmbeddingProvider> {
    load_expected(dir, "embed", expected_id, |resolved| {
        build_custom_embedding(resolved, max_tokens)
    })
}

fn build_custom_embedding(
    resolved: &ResolvedCustomModel,
    max_tokens: usize,
) -> Option<EngwEmbeddingProvider> {
    let provider = match EngwEmbeddingProvider::from_engw_with_lora_bytes(
        &resolved.engw_bytes,
        resolved.adapter_bytes.as_deref(),
        resolved.adapter_strength,
        &resolved.tokenizer_bytes,
        resolved.fingerprint_model_id(),
        max_tokens,
    ) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                version = %resolved.version_id,
                error = %e,
                "Failed to load custom embed .engw; falling back to stock"
            );
            return None;
        }
    };
    // Smoke-check 1 embedding for finite, non-zero unit-norm output.
    match provider.embed_one_sync("smoke check") {
        Ok(vec) => {
            let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
            if !vec.is_empty() && vec.iter().all(|x| x.is_finite()) && norm_sq > 0.25 {
                Some(provider)
            } else {
                tracing::warn!(
                    version = %resolved.version_id,
                    norm_sq,
                    "Custom embed .engw failed smoke check (non-finite/zero); falling back to stock"
                );
                None
            }
        }
        Err(e) => {
            tracing::warn!(
                version = %resolved.version_id,
                error = %e,
                "Custom embed .engw failed smoke check; falling back to stock"
            );
            None
        }
    }
}

/// [`load_custom_embedding_provider_expected_in`] from [`custom_models_dir`].
pub fn load_custom_embedding_provider_expected(
    expected_id: &str,
    max_tokens: usize,
) -> Option<EngwEmbeddingProvider> {
    let dir = custom_models_dir().ok()?;
    load_custom_embedding_provider_expected_in(&dir, expected_id, max_tokens)
}

/// Loads the active custom embedding `.engw` (plus optional `.engl` LoRA adapter)
/// from `dir`, runs a 1-input finite/unit-norm smoke check, and returns an
/// [`EngwEmbeddingProvider`] whose `model_name()` encodes the base hash, adapter
/// hash, and strength (triggering automatic `EmbeddingFingerprint` mismatch
/// detection when switching vector spaces).
pub async fn load_custom_embedding_provider_in(dir: &Path) -> Option<EngwEmbeddingProvider> {
    let resolved = resolve_active_custom_model_in(dir, "embed")?;
    build_custom_embedding(&resolved, DEFAULT_MAX_TOKENS)
}

/// Pure-Rust `engram-infer` cross-encoder reranker (`#![forbid(unsafe_code)]` kernel).
pub struct EngwReranker {
    ce: Arc<CrossEncoder>,
    tokenizer: Arc<Tokenizer>,
    workspace: Arc<std::sync::Mutex<Workspace>>,
}

impl EngwReranker {
    pub fn from_files(engw_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        let bytes = fs::read(engw_path).with_context(|| format!("read {}", engw_path.display()))?;
        let tok_bytes = fs::read(tokenizer_path)
            .with_context(|| format!("read {}", tokenizer_path.display()))?;
        Self::from_engw_bytes(&bytes, &tok_bytes)
    }

    pub fn from_engw_bytes(engw_bytes: &[u8], tokenizer_bytes: &[u8]) -> Result<Self> {
        Self::from_engw_with_lora_bytes(engw_bytes, None, 1.0, tokenizer_bytes)
    }

    pub fn from_engw_with_lora_bytes(
        engw_bytes: &[u8],
        lora_bytes: Option<&[u8]>,
        strength: f32,
        tokenizer_bytes: &[u8],
    ) -> Result<Self> {
        let hdr = EngwReader::parse(engw_bytes)
            .context("parse reranker .engw header")?
            .header();
        if !matches!(hdr.model_kind, ModelKind::Bert | ModelKind::JinaBert) {
            bail!(
                "EngwReranker supports Bert/JinaBert cross-encoders, got {:?}",
                hdr.model_kind
            );
        }
        let ce = if let Some(lb) = lora_bytes {
            CrossEncoder::from_engw_with_lora(engw_bytes, lb, strength)
                .context("load reranker .engw + .engl")?
        } else {
            CrossEncoder::from_engw(engw_bytes).context("load reranker .engw")?
        };
        check_positions(hdr.model_kind, &ce)?;
        if ce.head.num_labels != 1 {
            bail!(
                "EngwReranker requires 1-logit CrossEncoder, got num_labels={}",
                ce.head.num_labels
            );
        }
        let max_len = ce
            .encoder
            .position_embeddings
            .as_ref()
            .map_or(DEFAULT_MAX_TOKENS, |p| p.rows().min(DEFAULT_MAX_TOKENS));
        let mut tok = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| anyhow!("parse reranker tokenizer: {e}"))?;
        tok.with_padding(None);
        tok.with_truncation(Some(TruncationParams {
            max_length: max_len,
            strategy: TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("configure truncation: {e}"))?;
        Ok(Self {
            ce: Arc::new(ce),
            tokenizer: Arc::new(tok),
            workspace: Arc::new(std::sync::Mutex::new(Workspace::default())),
        })
    }

    /// Loads the active custom reranker from `dir` using the verified bytes and
    /// runs a finite-output smoke check (with safe `None` fallback).
    pub fn try_load_custom_in(dir: &Path) -> Option<Arc<dyn Reranker>> {
        let resolved = resolve_active_custom_model_in(dir, "rerank")?;
        Self::from_resolved(&resolved)
    }

    /// Loads the custom model `expected_id` names
    /// ([`ActiveCustomModel::model_id`]) from `dir`; `None` (warned) when the
    /// active model is another one or does not verify.
    pub fn try_load_custom_expected_in(dir: &Path, expected_id: &str) -> Option<Arc<dyn Reranker>> {
        load_expected(dir, "rerank", expected_id, Self::from_resolved)
    }

    /// [`Self::try_load_custom_expected_in`] from [`custom_models_dir`].
    pub fn try_load_custom_expected(expected_id: &str) -> Option<Arc<dyn Reranker>> {
        let dir = custom_models_dir().ok()?;
        Self::try_load_custom_expected_in(&dir, expected_id)
    }

    fn from_resolved(resolved: &ResolvedCustomModel) -> Option<Arc<dyn Reranker>> {
        match Self::from_engw_with_lora_bytes(
            &resolved.engw_bytes,
            resolved.adapter_bytes.as_deref(),
            resolved.adapter_strength,
            &resolved.tokenizer_bytes,
        ) {
            Ok(r) => {
                let ok = encode_pair_checked(&r.ce, &r.tokenizer, "smoke", "check")
                    .map(|pair| score_pairs(&r.ce, &[pair])[0][0].is_finite())
                    .unwrap_or(false);
                if ok {
                    Some(Arc::new(r))
                } else {
                    tracing::warn!(
                        version = %resolved.version_id,
                        "Custom rerank .engw failed smoke check; falling back to stock"
                    );
                    None
                }
            }
            Err(e) => {
                tracing::warn!(
                    version = %resolved.version_id,
                    error = %e,
                    "Failed to load custom rerank .engw; falling back to stock"
                );
                None
            }
        }
    }

    pub fn try_load_custom() -> Option<Arc<dyn Reranker>> {
        let dir = custom_models_dir().ok()?;
        Self::try_load_custom_in(&dir)
    }
}

#[async_trait]
impl Reranker for EngwReranker {
    async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<RerankScore>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let ce = Arc::clone(&self.ce);
        let tok = Arc::clone(&self.tokenizer);
        let ws = Arc::clone(&self.workspace);
        let q = query.to_string();
        let docs = documents.to_vec();
        tokio::task::spawn_blocking(move || {
            let pairs = docs
                .iter()
                .map(|doc| encode_pair_checked(&ce, &tok, &q, doc))
                .collect::<Result<Vec<_>>>()?;
            let mut ws = ws.lock().unwrap_or_else(|e| e.into_inner());
            Ok(score_pairs_with(&ce, &pairs, &mut ws)
                .into_iter()
                .enumerate()
                .map(|(index, logits)| RerankScore {
                    index,
                    score: logits[0],
                })
                .collect())
        })
        .await
        .context("EngwReranker task panicked")?
    }
}

/// Pure-Rust `engram-infer` 3-class NLI contradiction detector.
pub struct EngwNliProvider {
    ce: Arc<CrossEncoder>,
    tokenizer: Arc<Tokenizer>,
    workspace: Arc<std::sync::Mutex<Workspace>>,
}

impl EngwNliProvider {
    pub fn from_files(engw_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        let bytes = fs::read(engw_path).with_context(|| format!("read {}", engw_path.display()))?;
        let tok_bytes = fs::read(tokenizer_path)
            .with_context(|| format!("read {}", tokenizer_path.display()))?;
        Self::from_engw_bytes(&bytes, &tok_bytes)
    }

    pub fn from_engw_bytes(engw_bytes: &[u8], tokenizer_bytes: &[u8]) -> Result<Self> {
        Self::from_engw_with_lora_bytes(engw_bytes, None, 1.0, tokenizer_bytes)
    }

    pub fn from_engw_with_lora_bytes(
        engw_bytes: &[u8],
        lora_bytes: Option<&[u8]>,
        strength: f32,
        tokenizer_bytes: &[u8],
    ) -> Result<Self> {
        let hdr = EngwReader::parse(engw_bytes)
            .context("parse NLI .engw header")?
            .header();
        if !matches!(
            hdr.model_kind,
            ModelKind::Bert | ModelKind::JinaBert | ModelKind::DebertaV3
        ) {
            bail!(
                "EngwNliProvider supports Bert/JinaBert/DeBERTa cross-encoders, got {:?}",
                hdr.model_kind
            );
        }
        let ce = if let Some(lb) = lora_bytes {
            CrossEncoder::from_engw_with_lora(engw_bytes, lb, strength)
                .context("load NLI .engw + .engl")?
        } else {
            CrossEncoder::from_engw(engw_bytes).context("load NLI .engw")?
        };
        check_positions(hdr.model_kind, &ce)?;
        if ce.head.num_labels != 3 {
            bail!(
                "EngwNliProvider requires 3-class CrossEncoder, got num_labels={}",
                ce.head.num_labels
            );
        }
        let max_len = ce
            .encoder
            .position_embeddings
            .as_ref()
            .map(|p| p.rows())
            .or(ce.encoder.relative.as_ref().map(|r| r.max_len()))
            .map_or(DEFAULT_MAX_TOKENS, |n| n.min(DEFAULT_MAX_TOKENS));
        let mut tok = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| anyhow!("parse NLI tokenizer: {e}"))?;
        tok.with_padding(None);
        tok.with_truncation(Some(TruncationParams {
            max_length: max_len,
            strategy: TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("configure truncation: {e}"))?;
        Ok(Self {
            ce: Arc::new(ce),
            tokenizer: Arc::new(tok),
            workspace: Arc::new(std::sync::Mutex::new(Workspace::default())),
        })
    }

    pub fn try_load_custom_in(dir: &Path) -> Option<Arc<dyn NliProvider>> {
        let resolved = resolve_active_custom_model_in(dir, "nli")?;
        Self::from_resolved(&resolved)
    }

    /// Loads the custom model `expected_id` names
    /// ([`ActiveCustomModel::model_id`]) from `dir`; `None` (warned) when the
    /// active model is another one or does not verify.
    pub fn try_load_custom_expected_in(
        dir: &Path,
        expected_id: &str,
    ) -> Option<Arc<dyn NliProvider>> {
        load_expected(dir, "nli", expected_id, Self::from_resolved)
    }

    /// [`Self::try_load_custom_expected_in`] from [`custom_models_dir`].
    pub fn try_load_custom_expected(expected_id: &str) -> Option<Arc<dyn NliProvider>> {
        let dir = custom_models_dir().ok()?;
        Self::try_load_custom_expected_in(&dir, expected_id)
    }

    fn from_resolved(resolved: &ResolvedCustomModel) -> Option<Arc<dyn NliProvider>> {
        match Self::from_engw_with_lora_bytes(
            &resolved.engw_bytes,
            resolved.adapter_bytes.as_deref(),
            resolved.adapter_strength,
            &resolved.tokenizer_bytes,
        ) {
            Ok(p) => {
                let ok = encode_pair_checked(&p.ce, &p.tokenizer, "smoke", "check")
                    .map(|pair| {
                        score_pairs(&p.ce, &[pair])[0]
                            .iter()
                            .all(|logit| logit.is_finite())
                    })
                    .unwrap_or(false);
                if ok {
                    Some(Arc::new(p))
                } else {
                    tracing::warn!(
                        version = %resolved.version_id,
                        "Custom NLI .engw failed smoke check; falling back to stock"
                    );
                    None
                }
            }
            Err(e) => {
                tracing::warn!(
                    version = %resolved.version_id,
                    error = %e,
                    "Failed to load custom NLI .engw; falling back to stock"
                );
                None
            }
        }
    }

    pub fn try_load_custom() -> Option<Arc<dyn NliProvider>> {
        let dir = custom_models_dir().ok()?;
        Self::try_load_custom_in(&dir)
    }
}

#[async_trait]
impl NliProvider for EngwNliProvider {
    async fn classify(&self, premise: &str, hypothesis: &str) -> Result<NliResult> {
        let mut out = self.classify_batch(&[(premise, hypothesis)]).await?;
        out.pop().context("empty NLI batch result")
    }

    async fn classify_batch(&self, pairs: &[(&str, &str)]) -> Result<Vec<NliResult>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let ce = Arc::clone(&self.ce);
        let tok = Arc::clone(&self.tokenizer);
        let ws = Arc::clone(&self.workspace);
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(p, h)| ((*p).to_string(), (*h).to_string()))
            .collect();
        tokio::task::spawn_blocking(move || {
            let encoded = owned
                .iter()
                .map(|(premise, hypothesis)| encode_pair_checked(&ce, &tok, premise, hypothesis))
                .collect::<Result<Vec<_>>>()?;
            let mut ws = ws.lock().unwrap_or_else(|e| e.into_inner());
            Ok(score_pairs_with(&ce, &encoded, &mut ws)
                .iter()
                .map(|logits| {
                    // The labels are [contradiction, entailment, neutral].
                    let p = engram_infer::softmax3([logits[0], logits[1], logits[2]]);
                    NliResult::from_probs(p[1], p[2], p[0])
                })
                .collect())
        })
        .await
        .context("EngwNliProvider task panicked")?
    }
}

/// A file must carry the positions of its architecture: without them the
/// encoder would score with no notion of order.
fn check_positions(kind: ModelKind, ce: &CrossEncoder) -> Result<()> {
    let missing = match kind {
        ModelKind::JinaBert => ce.encoder.alibi_slopes.is_none(),
        ModelKind::DebertaV3 => ce.encoder.relative.is_none(),
        _ => false,
    };
    if missing {
        bail!("{kind:?} .engw without its position data; convert the model again");
    }
    Ok(())
}

/// The logits of each tokenized pair. The JinaBERT graph has no segment input
/// and uses segment 0 for every token.
fn score_pairs(ce: &CrossEncoder, pairs: &[(Vec<usize>, Vec<usize>)]) -> Vec<Vec<f32>> {
    score_pairs_with(ce, pairs, &mut Workspace::default())
}

fn score_pairs_with(
    ce: &CrossEncoder,
    pairs: &[(Vec<usize>, Vec<usize>)],
    ws: &mut Workspace,
) -> Vec<Vec<f32>> {
    let segments = ce.encoder.alibi_slopes.is_none();
    let pairs: Vec<(&[usize], Option<&[usize]>)> = pairs
        .iter()
        .map(|(ids, types)| (ids.as_slice(), segments.then_some(types.as_slice())))
        .collect();
    ce.score_batch(&pairs, ws)
}

fn encode_pair_checked(
    ce: &CrossEncoder,
    tok: &Tokenizer,
    a: &str,
    b: &str,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let enc = tok
        .encode((a, b), true)
        .map_err(|e| anyhow!("tokenize pair failed: {e}"))?;
    let vocab_size = ce.encoder.word_embeddings.rows();
    let type_rows = ce.encoder.token_type_embeddings.as_ref().map(|t| t.rows());
    let pos_rows = ce.encoder.position_embeddings.as_ref().map(|p| p.rows());

    let mut ids = Vec::with_capacity(enc.len());
    let mut types = Vec::with_capacity(enc.len());
    for ((&id, &ty), &m) in enc
        .get_ids()
        .iter()
        .zip(enc.get_type_ids().iter())
        .zip(enc.get_attention_mask().iter())
    {
        if m != 0 {
            let uid = id as usize;
            let uty = ty as usize;
            if uid >= vocab_size {
                bail!("token id {uid} >= vocab {vocab_size}");
            }
            if let Some(tr) = type_rows {
                if uty >= tr {
                    bail!("token type {uty} >= type_rows {tr}");
                }
            }
            ids.push(uid);
            types.push(uty);
        }
    }
    if ids.is_empty() {
        ids.push(0);
        types.push(0);
    }
    if let Some(pr) = pos_rows {
        if ids.len() > pr {
            bail!("seq len {} > pos_rows {pr}", ids.len());
        }
    }
    Ok((ids, types))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::EmbeddingProvider;
    use engram_infer::{
        Activation, ClassifierHead, EmbeddingTable, Encoder, EncoderConfig, EncoderLayer, Linear,
        NormKind, NormWeights,
    };

    const TINY_TOK_JSON: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "rust": 3, "smoke": 4, "check": 5},
        "unk_token": "[UNK]"
      }
    }"#;

    fn tiny_encoder() -> Encoder {
        let cfg = EncoderConfig {
            hidden_size: 8,
            num_heads: 2,
            intermediate_size: 16,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        Encoder {
            config: cfg,
            word_embeddings: EmbeddingTable::new_f32(
                8,
                (0..16 * 8).map(|i| (i as f32 * 0.37).sin() * 0.2).collect(),
            ),
            position_embeddings: Some(EmbeddingTable::new_f32(8, vec![0.01; 16 * 8])),
            token_type_embeddings: Some(EmbeddingTable::new_f32(8, vec![0.0; 2 * 8])),
            alibi_slopes: None,
            relative: None,
            emb_norm: Some(NormWeights {
                gamma: vec![1.0; 8],
                beta: vec![0.0; 8],
            }),
            layers: vec![EncoderLayer {
                query: Linear::new_f32(8, 8, vec![0.05; 64], Some(vec![0.0; 8])),
                key: Linear::new_f32(8, 8, vec![0.05; 64], Some(vec![0.0; 8])),
                value: Linear::new_f32(8, 8, vec![0.05; 64], Some(vec![0.0; 8])),
                attn_out: Linear::new_f32(8, 8, vec![0.05; 64], Some(vec![0.0; 8])),
                attn_norm: NormWeights {
                    gamma: vec![1.0; 8],
                    beta: vec![0.0; 8],
                },
                ffn_up: Linear::new_f32(8, 16, vec![0.05; 128], Some(vec![0.0; 16])),
                ffn_down: Linear::new_f32(16, 8, vec![0.05; 128], Some(vec![0.0; 8])),
                ffn_norm: NormWeights {
                    gamma: vec![1.0; 8],
                    beta: vec![0.0; 8],
                },
            }],
        }
    }

    #[tokio::test]
    async fn custom_manifest_resolves_verifies_sha_and_runs_rerank_and_nli() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();

        // 1. Register a 1-logit reranker and a 3-class NLI CrossEncoder in manifest.toml.
        let rerank_ce = CrossEncoder {
            encoder: tiny_encoder(),
            head: ClassifierHead::new(
                None,
                Linear::new_f32(8, 1, vec![0.1; 8], Some(vec![0.2])),
                1,
            ),
        };
        let rerank_bytes = rerank_ce.to_engw(ModelKind::Bert);
        let rerank_sha = sha256_hex(&rerank_bytes);
        fs::create_dir_all(dir.join("rerank/v1")).unwrap();
        fs::write(dir.join("rerank/v1/model.engw"), &rerank_bytes).unwrap();
        fs::write(dir.join("rerank/v1/tokenizer.json"), TINY_TOK_JSON).unwrap();

        let nli_ce = CrossEncoder {
            encoder: tiny_encoder(),
            head: ClassifierHead::new(
                None,
                Linear::new_f32(8, 3, vec![0.1; 24], Some(vec![0.1, 0.2, -0.1])),
                3,
            ),
        };
        let nli_bytes = nli_ce.to_engw(ModelKind::Bert);
        let nli_sha = sha256_hex(&nli_bytes);
        fs::create_dir_all(dir.join("nli/v1")).unwrap();
        fs::write(dir.join("nli/v1/model.engw"), &nli_bytes).unwrap();
        fs::write(dir.join("nli/v1/tokenizer.json"), TINY_TOK_JSON).unwrap();

        let manifest_toml = format!(
            r#"
schema_version = 1

[roles.rerank]
active = "v1"
[[roles.rerank.versions]]
id = "v1"
base_model = "ms-marco-minilm-l6"
engw_file = "rerank/v1/model.engw"
tokenizer_file = "rerank/v1/tokenizer.json"
sha256 = "{rerank_sha}"

[roles.nli]
active = "v1"
[[roles.nli.versions]]
id = "v1"
base_model = "nli-minilm-l6"
engw_file = "nli/v1/model.engw"
tokenizer_file = "nli/v1/tokenizer.json"
sha256 = "{nli_sha}"
"#
        );
        fs::write(dir.join("manifest.toml"), manifest_toml).unwrap();

        let reranker = EngwReranker::try_load_custom_in(dir).expect("load custom reranker");
        let scores = reranker
            .rerank("hello", &["world".into(), "rust".into()])
            .await
            .unwrap();
        assert_eq!(scores.len(), 2);
        assert!(scores.iter().all(|s| s.score.is_finite()));

        let nli = EngwNliProvider::try_load_custom_in(dir).expect("load custom NLI");
        let res = nli.classify("hello rust", "world").await.unwrap();
        let sum = res.entailment + res.neutral + res.contradiction;
        assert!((sum - 1.0).abs() < 1e-4);

        // Corrupting the .engw triggers SHA-256 mismatch -> safe None fallback.
        fs::write(dir.join("rerank/v1/model.engw"), b"corrupted").unwrap();
        assert!(EngwReranker::try_load_custom_in(dir).is_none());
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        sha256_bytes_and_hex(bytes).1
    }

    #[tokio::test]
    async fn custom_manifest_loads_engl_adapter_checks_base_sha_and_encodes_strength_fingerprint() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        fs::create_dir_all(dir.join("bases")).unwrap();
        fs::create_dir_all(dir.join("embed/v1")).unwrap();

        let base_enc = tiny_encoder();
        let base_bytes = base_enc.to_engw(ModelKind::Bert);
        let (base_digest, base_sha) = sha256_bytes_and_hex(&base_bytes);
        fs::write(dir.join("bases/base.engw"), &base_bytes).unwrap();
        fs::write(dir.join("embed/v1/tokenizer.json"), TINY_TOK_JSON).unwrap();

        let h = base_enc.config.hidden_size;
        let adapter = engram_infer::LoraAdapter {
            num_layers: 1,
            hidden_size: h,
            base_sha256: base_digest,
            entries: vec![engram_infer::LoraEntry {
                layer_idx: 0,
                proj: engram_infer::LoraProj::Query,
                rank: 2,
                in_features: h,
                out_features: h,
                alpha: 4.0,
                a: vec![0.05; 2 * h],
                b: vec![0.05; h * 2],
            }],
            head_overrides: vec![],
        };
        let adapter_bytes = adapter.to_bytes().unwrap();
        let adapter_sha = sha256_hex(&adapter_bytes);
        fs::write(dir.join("embed/v1/adapter.engl"), &adapter_bytes).unwrap();

        // Uppercase hex in manifest must normalize to lowercase in fingerprint_model_id
        let manifest_toml = format!(
            r#"
schema_version = 1

[roles.embed]
active = "v1"

[[roles.embed.versions]]
id = "v1"
base_model = "minilm-l6"
engw_file = "bases/base.engw"
tokenizer_file = "embed/v1/tokenizer.json"
sha256 = "{}"
adapter_file = "embed/v1/adapter.engl"
adapter_sha256 = "{}"
adapter_strength = 0.5
"#,
            base_sha.to_ascii_uppercase(),
            adapter_sha.to_ascii_uppercase()
        );
        fs::write(dir.join("manifest.toml"), manifest_toml).unwrap();

        let resolved = resolve_active_custom_model_in(dir, "embed").expect("resolve .engl");
        assert_eq!(
            resolved.fingerprint_model_id(),
            format!(
                "engw/custom/minilm-l6@{}+{}@0.500",
                &base_sha[..8],
                &adapter_sha[..8]
            )
        );
        let provider = load_custom_embedding_provider_in(dir)
            .await
            .expect("load adapted embedding provider");
        let v = provider.embed("hello rust").await.unwrap();
        assert_eq!(v.len(), h);

        // Wrong base_sha256 inside .engl must be rejected cleanly
        let mut wrong_adapter = adapter;
        wrong_adapter.base_sha256 = [0xFF; 32];
        let wrong_bytes = wrong_adapter.to_bytes().unwrap();
        let wrong_sha = sha256_hex(&wrong_bytes);
        fs::write(dir.join("embed/v1/adapter.engl"), &wrong_bytes).unwrap();
        let bad_manifest = format!(
            r#"
schema_version = 1
[roles.embed]
active = "v1"
[[roles.embed.versions]]
id = "v1"
base_model = "minilm-l6"
engw_file = "bases/base.engw"
tokenizer_file = "embed/v1/tokenizer.json"
sha256 = "{base_sha}"
adapter_file = "embed/v1/adapter.engl"
adapter_sha256 = "{wrong_sha}"
adapter_strength = 1.0
"#
        );
        fs::write(dir.join("manifest.toml"), bad_manifest).unwrap();
        assert!(resolve_active_custom_model_in(dir, "embed").is_none());
    }

    /// Writes a 1-logit reranker and an `embed` encoder under `dir` and a
    /// manifest naming them active; returns (rerank sha, embed sha).
    fn write_rerank_and_embed(dir: &Path, embed_status: &str) -> (String, String) {
        let rerank_ce = CrossEncoder {
            encoder: tiny_encoder(),
            head: ClassifierHead::new(
                None,
                Linear::new_f32(8, 1, vec![0.1; 8], Some(vec![0.2])),
                1,
            ),
        };
        let rerank_bytes = rerank_ce.to_engw(ModelKind::Bert);
        let embed_bytes = tiny_encoder().to_engw(ModelKind::Bert);
        let (rsha, esha) = (sha256_hex(&rerank_bytes), sha256_hex(&embed_bytes));
        fs::create_dir_all(dir.join("m")).unwrap();
        fs::write(dir.join("m/rerank.engw"), &rerank_bytes).unwrap();
        fs::write(dir.join("m/embed.engw"), &embed_bytes).unwrap();
        fs::write(dir.join("m/tokenizer.json"), TINY_TOK_JSON).unwrap();
        let manifest = format!(
            r#"
schema_version = 1
[roles.rerank]
active = "r1"
[[roles.rerank.versions]]
id = "r1"
base_model = "tiny"
engw_file = "m/rerank.engw"
tokenizer_file = "m/tokenizer.json"
sha256 = "{rsha}"
status = "active"

[roles.embed]
active = "e1"
[[roles.embed.versions]]
id = "e1"
base_model = "tiny"
engw_file = "m/embed.engw"
tokenizer_file = "m/tokenizer.json"
sha256 = "{esha}"
hidden_size = 8
status = "{embed_status}"
"#
        );
        let tmp = dir.join("manifest.tmp");
        fs::write(&tmp, manifest).unwrap();
        fs::rename(&tmp, dir.join("manifest.toml")).unwrap();
        (rsha, esha)
    }

    /// The manifest-only id is the id the verified model reports, so a cache
    /// key and a store fingerprint computed without loading name the model
    /// a load produces; a load asked for another id refuses.
    #[tokio::test]
    async fn manifest_only_id_matches_the_loaded_model_and_a_stale_id_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let (rsha, esha) = write_rerank_and_embed(dir, "active");

        let rerank = active_custom_model_in(dir, "rerank").expect("active rerank");
        assert_eq!(rerank.model_id, format!("engw/custom/tiny@{}", &rsha[..8]));
        assert_eq!(
            rerank.model_id,
            resolve_active_custom_model_in(dir, "rerank")
                .unwrap()
                .fingerprint_model_id()
        );
        assert!(EngwReranker::try_load_custom_expected_in(dir, &rerank.model_id).is_some());
        assert!(
            EngwReranker::try_load_custom_expected_in(dir, "engw/custom/tiny@00000000").is_none(),
            "a key naming another version must not load this one"
        );

        let embed = active_custom_model_in(dir, "embed").expect("active embed");
        assert_eq!(embed.hidden_size, Some(8));
        let provider = load_custom_embedding_provider_expected_in(dir, &embed.model_id, 64)
            .expect("custom embedding loads synchronously");
        assert_eq!(
            provider.model_id(),
            format!("engw/custom/tiny@{}", &esha[..8])
        );
        // Pool members share the loaded weights and embed alike.
        let member = provider.share_weights().expect("shares weights");
        assert_eq!(member.model_id(), provider.model_id());
        assert_eq!(
            provider.embed_one_sync("hello rust").unwrap(),
            member.embed("hello rust").await.unwrap()
        );
    }

    /// A rejected entry is never loaded, even when a hand-edited manifest
    /// names it active; a missing weight file is caught before any load.
    #[test]
    fn rejected_and_missing_entries_fall_back() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        write_rerank_and_embed(dir, "rejected");
        assert!(active_custom_model_in(dir, "embed").is_none());
        assert!(resolve_active_custom_model_in(dir, "embed").is_none());
        assert!(active_custom_model_in(dir, "rerank").is_some());

        fs::remove_file(dir.join("m/rerank.engw")).unwrap();
        assert!(active_custom_model_in(dir, "rerank").is_none());
        assert!(active_custom_model_in(dir, "nli").is_none(), "no such role");
    }

    /// The memo answers from one `stat` and sees a rewrite (a rollback to
    /// stock here) on the next lookup.
    #[test]
    fn the_memo_sees_a_rollback() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        write_rerank_and_embed(dir, "active");
        let first = active_custom_model_cached_in(dir, "rerank").expect("active");
        assert_eq!(active_custom_model_cached_in(dir, "rerank"), Some(first));

        let path = dir.join("manifest.toml");
        let text = fs::read_to_string(&path)
            .unwrap()
            .replace("active = \"r1\"\n", "");
        let tmpf = dir.join("manifest.tmp");
        fs::write(&tmpf, text).unwrap();
        fs::rename(&tmpf, &path).unwrap();
        assert_eq!(active_custom_model_cached_in(dir, "rerank"), None);
        assert!(active_custom_model_cached_in(dir, "embed").is_some());
    }

    /// A model the manifest names active but that does not load stops being
    /// active for every reader, in this process and (through the record) in
    /// others, until the manifest is rewritten.
    #[test]
    fn a_failed_load_is_recorded_until_the_manifest_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let garbage = b"not an engw file";
        let sha = sha256_hex(garbage);
        fs::create_dir_all(dir.join("m")).unwrap();
        fs::write(dir.join("m/bad.engw"), garbage).unwrap();
        fs::write(dir.join("m/tokenizer.json"), TINY_TOK_JSON).unwrap();
        let manifest = format!(
            "schema_version = 1\n[roles.embed]\nactive = \"e1\"\n[[roles.embed.versions]]\n\
             id = \"e1\"\nbase_model = \"tiny\"\nengw_file = \"m/bad.engw\"\n\
             tokenizer_file = \"m/tokenizer.json\"\nsha256 = \"{sha}\"\n"
        );
        let write_manifest = || {
            let t = dir.join("manifest.tmp");
            fs::write(&t, &manifest).unwrap();
            fs::rename(&t, dir.join("manifest.toml")).unwrap();
        };
        write_manifest();

        let active = active_custom_model_cached_in(dir, "embed").expect("named active");
        assert!(load_custom_embedding_provider_expected_in(dir, &active.model_id, 64).is_none());
        assert_eq!(
            active_custom_model_cached_in(dir, "embed"),
            None,
            "the failed model is no longer active in this process"
        );
        forget_local_failures();
        assert_eq!(
            active_custom_model_cached_in(dir, "embed"),
            None,
            "nor in another process, which reads the record"
        );

        // Re-activating (a manifest rewrite) tries the model again.
        write_manifest();
        assert_eq!(active_custom_model_cached_in(dir, "embed"), Some(active));
    }

    /// A manifest naming `m/bad.engw` (bytes that match its digest but are
    /// no `.engw`) as the active embedding model, written by temp + rename
    /// like `engram-train` does. Returns the writer, for a re-activation.
    fn write_unloadable_embed(dir: &Path) -> impl Fn() + '_ {
        let garbage = b"not an engw file";
        let sha = sha256_hex(garbage);
        fs::create_dir_all(dir.join("m")).unwrap();
        fs::write(dir.join("m/bad.engw"), garbage).unwrap();
        fs::write(dir.join("m/tokenizer.json"), TINY_TOK_JSON).unwrap();
        let manifest = format!(
            "schema_version = 1\n[roles.embed]\nactive = \"e1\"\n[[roles.embed.versions]]\n\
             id = \"e1\"\nbase_model = \"tiny\"\nengw_file = \"m/bad.engw\"\n\
             tokenizer_file = \"m/tokenizer.json\"\nsha256 = \"{sha}\"\n"
        );
        let write = move || {
            let t = dir.join("manifest.tmp");
            fs::write(&t, &manifest).unwrap();
            fs::rename(&t, dir.join("manifest.toml")).unwrap();
        };
        write();
        write
    }

    #[test]
    fn an_io_error_is_not_recorded_but_a_broken_model_is() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let _write = write_unloadable_embed(dir);
        let active = active_custom_model_cached_in(dir, "embed").expect("named active");

        // EIO reading the tokenizer: nothing says the next read fails too.
        FAIL_OPEN.with(|f| *f.borrow_mut() = Some(dir.join("m/tokenizer.json")));
        assert!(load_custom_embedding_provider_expected_in(dir, &active.model_id, 64).is_none());
        FAIL_OPEN.with(|f| *f.borrow_mut() = None);
        assert!(!dir.join(FAILED_DIR).join("embed").exists());
        assert_eq!(
            active_custom_model_cached_in(dir, "embed").as_ref(),
            Some(&active),
            "an I/O error leaves the model active"
        );

        // The same files without the I/O error fail for what they are.
        assert!(load_custom_embedding_provider_expected_in(dir, &active.model_id, 64).is_none());
        assert!(dir.join(FAILED_DIR).join("embed").exists());
        assert_eq!(active_custom_model_cached_in(dir, "embed"), None);
    }

    #[test]
    fn replacing_the_weights_retries_a_failed_model() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let _write = write_unloadable_embed(dir);
        let active = active_custom_model_cached_in(dir, "embed").expect("named active");
        assert!(load_custom_embedding_provider_expected_in(dir, &active.model_id, 64).is_none());
        assert_eq!(active_custom_model_cached_in(dir, "embed"), None);

        // A finished copy of the file (new inode, same manifest): tried again,
        // here and in another process.
        let bytes = fs::read(dir.join("m/bad.engw")).unwrap();
        fs::write(dir.join("m/bad.engw.tmp"), &bytes).unwrap();
        fs::rename(dir.join("m/bad.engw.tmp"), dir.join("m/bad.engw")).unwrap();
        assert_eq!(
            active_custom_model_cached_in(dir, "embed").as_ref(),
            Some(&active)
        );
        forget_local_failures();
        assert_eq!(active_custom_model_cached_in(dir, "embed"), Some(active));
    }

    #[test]
    fn a_reactivation_during_a_failed_load_is_not_recorded_against() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let write = write_unloadable_embed(dir);
        let active = active_custom_model_cached_in(dir, "embed").expect("named active");

        // The manifest is rewritten after the files were read and before the
        // failure is recorded.
        let built = load_expected(dir, "embed", &active.model_id, |_| {
            write();
            None::<()>
        });
        assert!(built.is_none());
        assert!(
            dir.join(FAILED_DIR).join("embed").exists(),
            "the failure is recorded, under the identity read before the load"
        );
        assert_eq!(
            active_custom_model_cached_in(dir, "embed").as_ref(),
            Some(&active),
            "which the re-activated manifest does not match"
        );
        forget_local_failures();
        assert_eq!(active_custom_model_cached_in(dir, "embed"), Some(active));
    }
}
