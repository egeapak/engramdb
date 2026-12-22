//! Atomic custom model manifest (`<custom_models_dir>/manifest.toml`) for
//! versioning, SHA-256 verification, activation, and rollback of user-trained
//! `.engw` weights (`embed`, `rerank`, `nli`).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ingest::{custom_models_dir, ensure_private_dir};

/// Model role managed by `engram-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    Embed,
    Rerank,
    Nli,
}

impl ModelRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Rerank => "rerank",
            Self::Nli => "nli",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "embed" | "embeddings" => Ok(Self::Embed),
            "rerank" | "reranker" => Ok(Self::Rerank),
            "nli" => Ok(Self::Nli),
            other => bail!("unknown model role '{other}' (expected embed, rerank, or nli)"),
        }
    }
}

/// Metadata recorded for one trained `.engw` candidate/version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelVersionEntry {
    pub id: String,
    pub role: ModelRole,
    pub base_model: String,
    /// Relative path inside `<custom_models_dir>` (e.g. `embed/v123/model.engw` or `bases/<sha16>.engw`).
    pub engw_file: String,
    /// Relative path inside `<custom_models_dir>` (e.g. `embed/v123/tokenizer.json`).
    pub tokenizer_file: String,
    pub sha256: String,
    /// Optional standalone `.engl` LoRA adapter applied to `engw_file` at load time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_file: Option<String>,
    /// SHA-256 hex digest of `adapter_file` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_sha256: Option<String>,
    /// Scaling factor applied to the LoRA adapter at load time (default `1.0`).
    #[serde(default = "default_adapter_strength")]
    pub adapter_strength: f32,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub created_unix: u64,
    /// `"active"` | `"inactive"` | `"rejected"`
    pub status: String,
    #[serde(default)]
    pub notes: String,
}

fn default_adapter_strength() -> f32 {
    1.0
}

/// Per-role tracking inside `manifest.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoleManifest {
    pub active: Option<String>,
    #[serde(default)]
    pub versions: Vec<ModelVersionEntry>,
}

/// Top-level `<custom_models_dir>/manifest.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CustomModelManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub roles: BTreeMap<String, RoleManifest>,
}

fn default_schema_version() -> u32 {
    1
}

/// Ensures `rel` is a safe relative sub-path (no root, no `..`, no prefix) and
/// checks every path prefix under `dir` so intermediate symlinks cannot escape `dir`.
fn safe_subpath(dir: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || p.is_absolute() {
        bail!("manifest path '{rel}' must be a non-empty relative path");
    }
    let mut cur = dir.to_path_buf();
    for c in p.components() {
        match c {
            Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        bail!(
                            "manifest path '{rel}' traverses a symlink at {}",
                            cur.display()
                        );
                    }
                }
            }
            _ => bail!("manifest path '{rel}' contains disallowed component"),
        }
    }
    Ok(cur)
}

/// Atomically writes `bytes` to `target` in `parent_dir` using temp file + sync_all + rename.
fn write_atomic(parent_dir: &Path, target: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(parent_dir)
        .with_context(|| format!("create temp file in {}", parent_dir.display()))?;
    tmp.write_all(bytes).context("write temp file")?;
    tmp.flush().context("flush temp file")?;
    tmp.as_file().sync_all().context("sync temp file")?;
    crate::replace_file::persist_replacing(tmp, target)
        .map_err(|e| anyhow::anyhow!("persist {}: {}", target.display(), e.error))?;
    Ok(())
}

fn validate_status(status: &str) -> Result<()> {
    match status {
        "active" | "inactive" | "rejected" => Ok(()),
        other => bail!(
            "invalid manifest version status '{other}' (expected active, inactive, or rejected)"
        ),
    }
}

impl CustomModelManifest {
    pub fn load_from(dir: &Path) -> Result<Self> {
        let path = dir.join("manifest.toml");
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    schema_version: 1,
                    roles: BTreeMap::new(),
                });
            }
            Err(e) => return Err(e).with_context(|| format!("stat {}", path.display())),
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!("refusing to load symlinked manifest {}", path.display());
            }
            Ok(_) => {}
        }
        let raw = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parse {}", path.display()))
    }

    pub fn load_default() -> Result<(PathBuf, Self)> {
        let dir = custom_models_dir()?;
        let m = Self::load_from(&dir)?;
        Ok((dir, m))
    }

    /// Takes the lock every change of `dir`'s manifest runs under, and reads the
    /// manifest again. A training that ran for hours may hold a copy from
    /// before another run registered its version, and saving that copy would
    /// drop the version. The lock ends when the returned file is dropped; it
    /// must not be taken twice in one call chain.
    fn lock_and_reload(&mut self, dir: &Path) -> Result<fs::File> {
        ensure_private_dir(dir)?;
        let path = dir.join("manifest.lock");
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        file.lock()
            .with_context(|| format!("lock {}", path.display()))?;
        *self = Self::load_from(dir)?;
        Ok(file)
    }

    /// Atomically persists `manifest.toml` inside `dir` (temp file + sync +
    /// rename). The caller holds the lock ([`Self::lock_and_reload`]).
    fn save_to(&self, dir: &Path) -> Result<()> {
        ensure_private_dir(dir)?;
        let content = toml::to_string_pretty(self).context("serialize manifest.toml")?;
        write_atomic(dir, &dir.join("manifest.toml"), content.as_bytes())
    }

    /// Copies a trained `.engw` + `tokenizer.json` into `<dir>/<role>/<version>/`,
    /// verifies its SHA-256 and `.engw` header, and optionally activates it.
    #[allow(clippy::too_many_arguments)]
    pub fn register_version(
        &mut self,
        dir: &Path,
        role: ModelRole,
        base_model: &str,
        engw_src: &Path,
        tokenizer_src: &Path,
        activate: bool,
        notes: &str,
    ) -> Result<ModelVersionEntry> {
        let status = if activate { "active" } else { "inactive" };
        self.register_version_with_status(
            dir,
            role,
            base_model,
            engw_src,
            tokenizer_src,
            status,
            notes,
        )
    }

    /// Same as [`Self::register_version`] with an explicit initial `status`
    /// (`"active"`, `"inactive"`, or `"rejected"`). Rejected entries are skipped
    /// by [`Self::rollback`].
    #[allow(clippy::too_many_arguments)]
    pub fn register_version_with_status(
        &mut self,
        dir: &Path,
        role: ModelRole,
        base_model: &str,
        engw_src: &Path,
        tokenizer_src: &Path,
        status: &str,
        notes: &str,
    ) -> Result<ModelVersionEntry> {
        validate_status(status)?;
        let activate = status == "active";
        let engw_bytes =
            fs::read(engw_src).with_context(|| format!("read {}", engw_src.display()))?;
        let tok_bytes =
            fs::read(tokenizer_src).with_context(|| format!("read {}", tokenizer_src.display()))?;
        let reader = engram_infer::EngwReader::parse(&engw_bytes)
            .context("validate trained .engw header before registration")?;
        let hdr = reader.header();
        let sha256 = sha256_hex(&engw_bytes);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _lock = self.lock_and_reload(dir)?;
        let base_id = format!("v{now}-{}", &sha256[..8]);

        let rm = self.roles.entry(role.as_str().to_string()).or_default();
        let mut version_id = base_id.clone();
        let mut suffix = 2usize;
        while rm.versions.iter().any(|v| v.id == version_id) {
            version_id = format!("{base_id}-{suffix}");
            suffix += 1;
        }

        ensure_private_dir(dir)?;
        let role_dir = dir.join(role.as_str());
        ensure_private_dir(&role_dir)?;
        let ver_dir = role_dir.join(&version_id);
        ensure_private_dir(&ver_dir)?;
        let engw_rel = format!("{}/{}/model.engw", role.as_str(), version_id);
        let tok_rel = format!("{}/{}/tokenizer.json", role.as_str(), version_id);

        write_atomic(&ver_dir, &ver_dir.join("model.engw"), &engw_bytes)?;
        write_atomic(&ver_dir, &ver_dir.join("tokenizer.json"), &tok_bytes)?;

        let entry = ModelVersionEntry {
            id: version_id.clone(),
            role,
            base_model: base_model.to_string(),
            engw_file: engw_rel,
            tokenizer_file: tok_rel,
            sha256,
            adapter_file: None,
            adapter_sha256: None,
            adapter_strength: 1.0,
            hidden_size: hdr.config.hidden_size,
            num_layers: hdr.num_layers,
            created_unix: now,
            status: status.to_string(),
            notes: notes.to_string(),
        };

        if activate {
            for v in &mut rm.versions {
                if v.status == "active" {
                    v.status = "inactive".to_string();
                }
            }
            rm.active = Some(version_id);
        }
        rm.versions.push(entry.clone());
        self.save_to(dir)?;
        Ok(entry)
    }

    /// Registers a standalone `.engl` LoRA adapter against a deduplicated base
    /// `.engw` stored under `<custom_models_dir>/bases/<sha16>.engw`.
    ///
    /// Multiple adapter versions share one immutable base `.engw`, making
    /// version history tiny (~300 KiB per adapter) and rollback instant.
    #[allow(clippy::too_many_arguments)]
    pub fn register_adapter_version_with_status(
        &mut self,
        dir: &Path,
        role: ModelRole,
        base_model: &str,
        base_engw_src: &Path,
        adapter_engl_src: &Path,
        strength: f32,
        tokenizer_src: &Path,
        status: &str,
        notes: &str,
    ) -> Result<ModelVersionEntry> {
        validate_status(status)?;
        if !strength.is_finite() {
            bail!("adapter_strength must be finite (got {strength})");
        }
        let activate = status == "active";
        let base_bytes =
            fs::read(base_engw_src).with_context(|| format!("read {}", base_engw_src.display()))?;
        let adapter_bytes = fs::read(adapter_engl_src)
            .with_context(|| format!("read {}", adapter_engl_src.display()))?;
        let tok_bytes =
            fs::read(tokenizer_src).with_context(|| format!("read {}", tokenizer_src.display()))?;

        let reader = engram_infer::EngwReader::parse(&base_bytes)
            .context("validate base .engw header before registration")?;
        let hdr = reader.header();
        let adapter = engram_infer::LoraAdapter::from_bytes(&adapter_bytes)
            .context("validate .engl adapter before registration")?;

        let base_digest_arr: [u8; 32] = {
            let d = Sha256::digest(&base_bytes);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&d);
            arr
        };
        adapter
            .verify_base_sha256(&base_digest_arr)
            .context("verify .engl base_sha256 matches base .engw")?;

        // Verify the base + adapter pair actually loads cleanly for the target role.
        match role {
            ModelRole::Embed => {
                let _ = engram_infer::Encoder::from_engw_with_lora(
                    &base_bytes,
                    &adapter_bytes,
                    strength,
                )
                .context("verify embed .engw + .engl compatibility")?;
            }
            ModelRole::Rerank => {
                let ce = engram_infer::CrossEncoder::from_engw_with_lora(
                    &base_bytes,
                    &adapter_bytes,
                    strength,
                )
                .context("verify rerank .engw + .engl compatibility")?;
                if ce.head.num_labels != 1 {
                    bail!(
                        "rerank .engw + .engl requires 1-logit head, got {}",
                        ce.head.num_labels
                    );
                }
            }
            ModelRole::Nli => {
                let ce = engram_infer::CrossEncoder::from_engw_with_lora(
                    &base_bytes,
                    &adapter_bytes,
                    strength,
                )
                .context("verify NLI .engw + .engl compatibility")?;
                if ce.head.num_labels != 3 {
                    bail!(
                        "NLI .engw + .engl requires 3-class head, got {}",
                        ce.head.num_labels
                    );
                }
            }
        }

        let base_sha256 = sha256_hex(&base_bytes);
        let adapter_sha256 = sha256_hex(&adapter_bytes);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _lock = self.lock_and_reload(dir)?;
        let base_id = format!("v{now}-lora-{}", &adapter_sha256[..8]);

        let rm = self.roles.entry(role.as_str().to_string()).or_default();
        let mut version_id = base_id.clone();
        let mut suffix = 2usize;
        while rm.versions.iter().any(|v| v.id == version_id) {
            version_id = format!("{base_id}-{suffix}");
            suffix += 1;
        }

        ensure_private_dir(dir)?;
        let bases_dir = dir.join("bases");
        ensure_private_dir(&bases_dir)?;
        let base_rel = format!("bases/{}.engw", &base_sha256[..16]);
        let base_dst = bases_dir.join(format!("{}.engw", &base_sha256[..16]));
        let need_write_base = match fs::symlink_metadata(&base_dst) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!(
                    "refusing to reuse symlinked base model {}",
                    base_dst.display()
                );
            }
            Ok(meta) if meta.is_file() => {
                let existing = fs::read(&base_dst)
                    .with_context(|| format!("verify existing {}", base_dst.display()))?;
                sha256_hex(&existing) != base_sha256
            }
            _ => true,
        };
        if need_write_base {
            write_atomic(&bases_dir, &base_dst, &base_bytes)?;
        }

        let role_dir = dir.join(role.as_str());
        ensure_private_dir(&role_dir)?;
        let ver_dir = role_dir.join(&version_id);
        ensure_private_dir(&ver_dir)?;
        let adapter_rel = format!("{}/{}/adapter.engl", role.as_str(), version_id);
        let tok_rel = format!("{}/{}/tokenizer.json", role.as_str(), version_id);

        write_atomic(&ver_dir, &ver_dir.join("adapter.engl"), &adapter_bytes)?;
        write_atomic(&ver_dir, &ver_dir.join("tokenizer.json"), &tok_bytes)?;

        let entry = ModelVersionEntry {
            id: version_id.clone(),
            role,
            base_model: base_model.to_string(),
            engw_file: base_rel,
            tokenizer_file: tok_rel,
            sha256: base_sha256,
            adapter_file: Some(adapter_rel),
            adapter_sha256: Some(adapter_sha256),
            adapter_strength: strength,
            hidden_size: hdr.config.hidden_size,
            num_layers: hdr.num_layers,
            created_unix: now,
            status: status.to_string(),
            notes: notes.to_string(),
        };

        if activate {
            for v in &mut rm.versions {
                if v.status == "active" {
                    v.status = "inactive".to_string();
                }
            }
            rm.active = Some(version_id);
        }
        rm.versions.push(entry.clone());
        self.save_to(dir)?;
        Ok(entry)
    }

    /// Activates an existing registered version for `role` after verifying its
    /// relative paths, tokenizer presence, and SHA-256 checksum(s).
    pub fn activate(&mut self, dir: &Path, role: ModelRole, version_id: &str) -> Result<()> {
        let _lock = self.lock_and_reload(dir)?;
        self.activate_locked(dir, role, version_id)
    }

    fn activate_locked(&mut self, dir: &Path, role: ModelRole, version_id: &str) -> Result<()> {
        let rm = self.roles.get_mut(role.as_str()).with_context(|| {
            format!("no custom versions registered for role '{}'", role.as_str())
        })?;
        let target = rm
            .versions
            .iter()
            .find(|v| v.id == version_id)
            .with_context(|| {
                format!(
                    "version '{version_id}' not found for role '{}'",
                    role.as_str()
                )
            })?
            .clone();

        let engw_path = safe_subpath(dir, &target.engw_file)?;
        let tok_path = safe_subpath(dir, &target.tokenizer_file)?;
        if !tok_path.is_file() {
            bail!(
                "missing tokenizer file for version '{version_id}': {}",
                tok_path.display()
            );
        }
        let bytes =
            fs::read(&engw_path).with_context(|| format!("read {}", engw_path.display()))?;
        let actual_sha = sha256_hex(&bytes);
        if !actual_sha.eq_ignore_ascii_case(&target.sha256) {
            bail!(
                "SHA-256 mismatch for {}: expected {}, got {}",
                engw_path.display(),
                target.sha256,
                actual_sha
            );
        }
        if let Some(ref adapter_rel) = target.adapter_file {
            if !target.adapter_strength.is_finite() {
                bail!(
                    "version '{version_id}' has non-finite adapter_strength ({})",
                    target.adapter_strength
                );
            }
            let adapter_path = safe_subpath(dir, adapter_rel)?;
            let expected_adapter_sha = target.adapter_sha256.as_deref().with_context(|| {
                format!("version '{version_id}' has adapter_file but missing adapter_sha256")
            })?;
            let adapter_bytes = fs::read(&adapter_path)
                .with_context(|| format!("read {}", adapter_path.display()))?;
            let actual_adapter_sha = sha256_hex(&adapter_bytes);
            if !actual_adapter_sha.eq_ignore_ascii_case(expected_adapter_sha) {
                bail!(
                    "adapter SHA-256 mismatch for {}: expected {}, got {}",
                    adapter_path.display(),
                    expected_adapter_sha,
                    actual_adapter_sha
                );
            }
        }

        for v in &mut rm.versions {
            if v.id == version_id {
                v.status = "active".to_string();
            } else if v.status == "active" {
                v.status = "inactive".to_string();
            }
        }
        rm.active = Some(version_id.to_string());
        self.save_to(dir)
    }

    /// Rolls back `role` either to stock (`to_stock = true`), to a specific `version`,
    /// or to the strictly earlier non-rejected version in history (falling back to stock).
    pub fn rollback(
        &mut self,
        dir: &Path,
        role: ModelRole,
        to_stock: bool,
        version: Option<&str>,
    ) -> Result<Option<String>> {
        let _lock = self.lock_and_reload(dir)?;
        if let Some(vid) = version {
            self.activate_locked(dir, role, vid)?;
            return Ok(Some(vid.to_string()));
        }
        if to_stock {
            if let Some(rm) = self.roles.get_mut(role.as_str()) {
                for v in &mut rm.versions {
                    if v.status == "active" {
                        v.status = "inactive".to_string();
                    }
                }
                rm.active = None;
                self.save_to(dir)?;
            }
            return Ok(None);
        }
        let rm = self.roles.get_mut(role.as_str()).with_context(|| {
            format!("no custom versions registered for role '{}'", role.as_str())
        })?;
        // Already at stock: stay at stock (never wrap around to the newest version).
        let Some(active_id) = rm.active.as_deref() else {
            return Ok(None);
        };
        let Some(current_idx) = rm.versions.iter().position(|v| v.id == active_id) else {
            // Active id missing from versions list -> fall back cleanly to stock.
            for v in &mut rm.versions {
                if v.status == "active" {
                    v.status = "inactive".to_string();
                }
            }
            rm.active = None;
            self.save_to(dir)?;
            return Ok(None);
        };
        // Walk strictly earlier than the active version so repeated rollbacks progress backward.
        let prev = rm.versions[..current_idx]
            .iter()
            .rev()
            .find(|v| v.status != "rejected")
            .map(|v| v.id.clone());
        match prev {
            Some(vid) => {
                self.activate_locked(dir, role, &vid)?;
                Ok(Some(vid))
            }
            None => {
                for v in &mut rm.versions {
                    if v.status == "active" {
                        v.status = "inactive".to_string();
                    }
                }
                rm.active = None;
                self.save_to(dir)?;
                Ok(None)
            }
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_infer::{Activation, EncoderConfig, EngwHeader, EngwWriter, ModelKind, NormKind};

    fn tiny_engw_bytes() -> Vec<u8> {
        let hdr = EngwHeader {
            model_kind: ModelKind::Bert,
            config: EncoderConfig {
                hidden_size: 8,
                num_heads: 2,
                intermediate_size: 16,
                norm: NormKind::LayerNorm { eps: 1e-12 },
                activation: Activation::Gelu,
            },
            num_layers: 1,
            flags: 0,
        };
        let mut w = EngwWriter::new(hdr);
        for i in 0..8 {
            w.add_f32(format!("dummy{i}"), vec![4], &[1.0, 2.0, 3.0, 4.0]);
        }
        w.finish()
    }

    /// Two training runs that end at the same time: each read the manifest
    /// before the other wrote it.
    #[test]
    fn concurrent_changes_keep_every_version() {
        let tmp = tempfile::tempdir().unwrap();
        let src_engw = tmp.path().join("src.engw");
        let src_tok = tmp.path().join("tokenizer.json");
        fs::write(&src_engw, tiny_engw_bytes()).unwrap();
        fs::write(&src_tok, "{}").unwrap();
        let models_dir = tmp.path().join("custom");
        let start = std::sync::Barrier::new(8);
        let ids: Vec<String> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..8)
                .map(|i| {
                    let (start, models_dir) = (&start, &models_dir);
                    let (src_engw, src_tok) = (&src_engw, &src_tok);
                    scope.spawn(move || {
                        let mut m = CustomModelManifest::load_from(models_dir).unwrap();
                        start.wait();
                        let role = if i % 2 == 0 {
                            ModelRole::Embed
                        } else {
                            ModelRole::Rerank
                        };
                        m.register_version(models_dir, role, "base", src_engw, src_tok, true, "")
                            .unwrap()
                            .id
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        let m = CustomModelManifest::load_from(&models_dir).unwrap();
        for (i, id) in ids.iter().enumerate() {
            let role = if i % 2 == 0 { "embed" } else { "rerank" };
            assert!(m.roles[role].versions.iter().any(|v| v.id == *id), "{id}");
        }
        for rm in m.roles.values() {
            assert_eq!(rm.versions.len(), 4);
            let active: Vec<_> = rm
                .versions
                .iter()
                .filter(|v| v.status == "active")
                .collect();
            assert_eq!(active.len(), 1);
            assert_eq!(Some(&active[0].id), rm.active.as_ref());
        }
    }

    #[test]
    fn manifest_register_activate_and_rollback_walks_history_without_ping_pong() {
        let tmp = tempfile::tempdir().unwrap();
        let src_engw = tmp.path().join("src.engw");
        let src_tok = tmp.path().join("tokenizer.json");
        fs::write(&src_engw, tiny_engw_bytes()).unwrap();
        fs::write(&src_tok, "{}").unwrap();

        let models_dir = tmp.path().join("custom");
        let mut m = CustomModelManifest::load_from(&models_dir).unwrap();
        let v1 = m
            .register_version(
                &models_dir,
                ModelRole::Embed,
                "minilm-l6",
                &src_engw,
                &src_tok,
                true,
                "v1",
            )
            .unwrap();
        let v2 = m
            .register_version(
                &models_dir,
                ModelRole::Embed,
                "minilm-l6",
                &src_engw,
                &src_tok,
                true,
                "v2",
            )
            .unwrap();
        assert_ne!(
            v1.id, v2.id,
            "same-second same-hash registrations must disambiguate IDs"
        );
        assert_eq!(m.roles["embed"].active.as_deref(), Some(v2.id.as_str()));

        // Rollback walks strictly backward: v2 -> v1 -> stock (None).
        let r1 = m
            .rollback(&models_dir, ModelRole::Embed, false, None)
            .unwrap();
        assert_eq!(r1.as_deref(), Some(v1.id.as_str()));
        let r2 = m
            .rollback(&models_dir, ModelRole::Embed, false, None)
            .unwrap();
        assert!(r2.is_none());

        // Path traversal is rejected.
        assert!(safe_subpath(&models_dir, "../escape.engw").is_err());
        assert!(safe_subpath(&models_dir, "/etc/passwd").is_err());

        // Re-activating v2 works and passes SHA-256 + tokenizer check.
        m.activate(&models_dir, ModelRole::Embed, &v2.id).unwrap();
        assert_eq!(m.roles["embed"].active.as_deref(), Some(v2.id.as_str()));
    }
}
