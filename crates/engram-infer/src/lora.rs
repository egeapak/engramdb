//! Standalone `.engl` (Engram LoRA) adapter format and load-time weight merging.
//!
//! Storing LoRA adapters separately from the immutable base `.engw` weights
//! gives three advantages:
//! 1. **Tiny artifacts**: a `rank=8` `q,v` MiniLM-L6 adapter is ~288 KiB instead
//!    of duplicating a ~22 MiB `.engw` per training run.
//! 2. **Instant revert / fix / tuning**: swap, remove, or scale an adapter
//!    (`strength` in `apply_lora`) at load time without touching the base model
//!    or accumulating repeated uint8 re-quantization drift.
//! 3. **Zero inference overhead**: deltas `W_eff = W_0 + strength * (alpha / r) * B @ A`
//!    are folded once at load time (preserving `F32` or `U8` storage), so the
//!    hot `fearless_simd` inference kernels run unchanged.

use std::collections::HashSet;

use crate::format::FormatError;
use crate::heads::{ClassifierHead, CrossEncoder};
use crate::transformer::{Encoder, Linear};

const ENGL_MAGIC: &[u8; 4] = b"ENGL";
const ENGL_VERSION: u32 = 1;
const MAX_LORA_ENTRIES: usize = 4096;
const MAX_LORA_RANK: usize = 1024;
const MAX_HEAD_OVERRIDES: usize = 2;
const MAX_TENSOR_FLOATS: usize = 64 * 1024 * 1024;

/// Which projection inside an [`crate::EncoderLayer`] a LoRA entry adapts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LoraProj {
    Query = 0,
    Key = 1,
    Value = 2,
    AttnOut = 3,
    FfnUp = 4,
    FfnDown = 5,
}

impl LoraProj {
    fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::Query),
            1 => Ok(Self::Key),
            2 => Ok(Self::Value),
            3 => Ok(Self::AttnOut),
            4 => Ok(Self::FfnUp),
            5 => Ok(Self::FfnDown),
            _ => Err(FormatError::InvalidHeader(format!(
                "unknown .engl LoraProj tag {v}"
            ))),
        }
    }
}

/// A single low-rank adapter entry: `delta_W = (alpha / rank) * B @ A`.
///
/// Layouts:
/// - `a`: `[rank, in_features]` row-major
/// - `b`: `[out_features, rank]` row-major
#[derive(Debug, Clone, PartialEq)]
pub struct LoraEntry {
    pub layer_idx: usize,
    pub proj: LoraProj,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraEntry {
    /// Validates internal dimensions, size caps, and finiteness of `alpha`, `a`, and `b`.
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.rank == 0 || self.rank > MAX_LORA_RANK {
            return Err(FormatError::InvalidHeader(format!(
                "invalid LoRA rank {}",
                self.rank
            )));
        }
        if self.in_features == 0 || self.out_features == 0 {
            return Err(FormatError::InvalidHeader(format!(
                "invalid LoRA dims {}x{}",
                self.out_features, self.in_features
            )));
        }
        if !self.alpha.is_finite() {
            return Err(FormatError::InvalidHeader(
                "non-finite LoRA alpha".to_string(),
            ));
        }
        let expected_a = self
            .rank
            .checked_mul(self.in_features)
            .ok_or_else(|| FormatError::InvalidHeader("LoRA A size overflow".into()))?;
        let expected_b = self
            .out_features
            .checked_mul(self.rank)
            .ok_or_else(|| FormatError::InvalidHeader("LoRA B size overflow".into()))?;
        if expected_a > MAX_TENSOR_FLOATS || expected_b > MAX_TENSOR_FLOATS {
            return Err(FormatError::InvalidHeader(
                "LoRA tensor exceeds maximum element count".into(),
            ));
        }
        if self.a.len() != expected_a {
            return Err(FormatError::InvalidHeader(format!(
                "LoRA A len {} != rank*in ({expected_a})",
                self.a.len()
            )));
        }
        if self.b.len() != expected_b {
            return Err(FormatError::InvalidHeader(format!(
                "LoRA B len {} != out*rank ({expected_b})",
                self.b.len()
            )));
        }
        if self.a.iter().any(|v| !v.is_finite()) || self.b.iter().any(|v| !v.is_finite()) {
            return Err(FormatError::InvalidHeader(
                "LoRA adapter contains non-finite weights".into(),
            ));
        }
        Ok(())
    }
}

/// Which head linear layer a [`HeadOverride`] replaces (for trained NLI / classifier heads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HeadKind {
    Pooler = 0,
    Classifier = 1,
}

impl HeadKind {
    fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::Pooler),
            1 => Ok(Self::Classifier),
            _ => Err(FormatError::InvalidHeader(format!(
                "unknown .engl HeadKind tag {v}"
            ))),
        }
    }
}

/// Full weight/bias replacement (or linear blend for `0 < strength < 1`) for a
/// trained [`crate::ClassifierHead`] linear layer.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadOverride {
    pub kind: HeadKind,
    pub in_features: usize,
    pub out_features: usize,
    pub weight_nt: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl HeadOverride {
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.in_features == 0 || self.out_features == 0 {
            return Err(FormatError::InvalidHeader(format!(
                "invalid head override dims {}x{}",
                self.out_features, self.in_features
            )));
        }
        let expected = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| FormatError::InvalidHeader("head override size overflow".into()))?;
        if expected > MAX_TENSOR_FLOATS {
            return Err(FormatError::InvalidHeader(
                "head override weight exceeds maximum element count".into(),
            ));
        }
        if self.weight_nt.len() != expected {
            return Err(FormatError::InvalidHeader(format!(
                "head override weight len {} != {expected}",
                self.weight_nt.len()
            )));
        }
        if self.weight_nt.iter().any(|v| !v.is_finite()) {
            return Err(FormatError::InvalidHeader(
                "head override weight contains non-finite values".into(),
            ));
        }
        if let Some(b) = &self.bias {
            if b.len() != self.out_features || b.iter().any(|v| !v.is_finite()) {
                return Err(FormatError::InvalidHeader(
                    "head override bias has invalid length or non-finite values".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Complete standalone `.engl` LoRA adapter bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    pub num_layers: usize,
    pub hidden_size: usize,
    /// Optional SHA-256 of the base `.engw` file (all-zero = unspecified).
    pub base_sha256: [u8; 32],
    pub entries: Vec<LoraEntry>,
    pub head_overrides: Vec<HeadOverride>,
}

fn to_u32(v: usize, label: &str) -> Result<u32, FormatError> {
    u32::try_from(v)
        .map_err(|_| FormatError::InvalidHeader(format!("{label} ({v}) exceeds u32::MAX")))
}

impl LoraAdapter {
    /// Verifies `self.base_sha256` against the SHA-256 digest of the loaded
    /// base `.engw` bytes. An all-zero `base_sha256` is treated as unspecified.
    pub fn verify_base_sha256(&self, actual_base_sha256: &[u8; 32]) -> Result<(), FormatError> {
        if self.base_sha256 != [0u8; 32] && &self.base_sha256 != actual_base_sha256 {
            return Err(FormatError::InvalidHeader(
                "LoRA adapter base_sha256 does not match the loaded base .engw".into(),
            ));
        }
        Ok(())
    }

    /// Validates all entries, head overrides, and uniqueness constraints.
    pub fn validate(&self) -> Result<(), FormatError> {
        if self.entries.len() > MAX_LORA_ENTRIES {
            return Err(FormatError::InvalidHeader(format!(
                "too many LoRA entries ({})",
                self.entries.len()
            )));
        }
        if self.head_overrides.len() > MAX_HEAD_OVERRIDES {
            return Err(FormatError::InvalidHeader(format!(
                "too many head overrides ({})",
                self.head_overrides.len()
            )));
        }
        let mut seen_entries = HashSet::with_capacity(self.entries.len());
        for e in &self.entries {
            e.validate()?;
            if !seen_entries.insert((e.layer_idx, e.proj)) {
                return Err(FormatError::InvalidHeader(format!(
                    "duplicate LoRA entry for layer {} {:?}",
                    e.layer_idx, e.proj
                )));
            }
        }
        let mut seen_heads = HashSet::with_capacity(self.head_overrides.len());
        for h in &self.head_overrides {
            h.validate()?;
            if !seen_heads.insert(h.kind) {
                return Err(FormatError::InvalidHeader(format!(
                    "duplicate head override for {:?}",
                    h.kind
                )));
            }
        }
        Ok(())
    }

    /// Serializes the adapter into the compact binary `.engl` v1 format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        self.validate()?;

        let mut out = Vec::new();
        out.extend_from_slice(ENGL_MAGIC);
        out.extend_from_slice(&ENGL_VERSION.to_le_bytes());
        out.extend_from_slice(&to_u32(self.num_layers, "num_layers")?.to_le_bytes());
        out.extend_from_slice(&to_u32(self.hidden_size, "hidden_size")?.to_le_bytes());
        out.extend_from_slice(&self.base_sha256);
        out.extend_from_slice(&to_u32(self.entries.len(), "entries.len")?.to_le_bytes());

        for e in &self.entries {
            out.extend_from_slice(&to_u32(e.layer_idx, "layer_idx")?.to_le_bytes());
            out.push(e.proj as u8);
            out.extend_from_slice(&to_u32(e.rank, "rank")?.to_le_bytes());
            out.extend_from_slice(&to_u32(e.in_features, "in_features")?.to_le_bytes());
            out.extend_from_slice(&to_u32(e.out_features, "out_features")?.to_le_bytes());
            out.extend_from_slice(&e.alpha.to_le_bytes());
            for &v in &e.a {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &e.b {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        out.extend_from_slice(
            &to_u32(self.head_overrides.len(), "head_overrides.len")?.to_le_bytes(),
        );
        for h in &self.head_overrides {
            out.push(h.kind as u8);
            out.extend_from_slice(&to_u32(h.out_features, "head out_features")?.to_le_bytes());
            out.extend_from_slice(&to_u32(h.in_features, "head in_features")?.to_le_bytes());
            out.push(u8::from(h.bias.is_some()));
            for &v in &h.weight_nt {
                out.extend_from_slice(&v.to_le_bytes());
            }
            if let Some(b) = &h.bias {
                for &v in b {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    /// Parses and validates a `.engl` v1 adapter from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_exact(4)?;
        if magic != ENGL_MAGIC {
            return Err(FormatError::BadMagic);
        }
        let version = cur.read_u32()?;
        if version != ENGL_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let num_layers = cur.read_u32()? as usize;
        let hidden_size = cur.read_u32()? as usize;
        let mut base_sha256 = [0u8; 32];
        base_sha256.copy_from_slice(cur.read_exact(32)?);

        let num_entries = cur.read_u32()? as usize;
        if num_entries > MAX_LORA_ENTRIES {
            return Err(FormatError::InvalidHeader(format!(
                "LoRA entry count {num_entries} exceeds limit {MAX_LORA_ENTRIES}"
            )));
        }

        let mut entries = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            let layer_idx = cur.read_u32()? as usize;
            let proj = LoraProj::from_u8(cur.read_u8()?)?;
            let rank = cur.read_u32()? as usize;
            let in_features = cur.read_u32()? as usize;
            let out_features = cur.read_u32()? as usize;
            let alpha = cur.read_f32()?;
            if rank == 0 || rank > MAX_LORA_RANK || in_features == 0 || out_features == 0 {
                return Err(FormatError::InvalidHeader(format!(
                    "invalid LoRA entry dims rank={rank}, {out_features}x{in_features}"
                )));
            }
            let a_len = rank
                .checked_mul(in_features)
                .ok_or_else(|| FormatError::InvalidHeader("LoRA A size overflow".into()))?;
            let b_len = out_features
                .checked_mul(rank)
                .ok_or_else(|| FormatError::InvalidHeader("LoRA B size overflow".into()))?;
            if a_len > MAX_TENSOR_FLOATS || b_len > MAX_TENSOR_FLOATS {
                return Err(FormatError::InvalidHeader(
                    "LoRA tensor exceeds maximum element count".into(),
                ));
            }
            let a = cur.read_f32_vec(a_len)?;
            let b = cur.read_f32_vec(b_len)?;
            let entry = LoraEntry {
                layer_idx,
                proj,
                rank,
                in_features,
                out_features,
                alpha,
                a,
                b,
            };
            entry.validate()?;
            entries.push(entry);
        }

        let num_head_overrides = cur.read_u32()? as usize;
        if num_head_overrides > MAX_HEAD_OVERRIDES {
            return Err(FormatError::InvalidHeader(format!(
                "head override count {num_head_overrides} exceeds limit {MAX_HEAD_OVERRIDES}"
            )));
        }
        let mut head_overrides = Vec::with_capacity(num_head_overrides);
        for _ in 0..num_head_overrides {
            let kind = HeadKind::from_u8(cur.read_u8()?)?;
            let out_features = cur.read_u32()? as usize;
            let in_features = cur.read_u32()? as usize;
            let has_bias = match cur.read_u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(FormatError::InvalidHeader(format!(
                        "invalid has_bias flag {other}"
                    )))
                }
            };
            let w_len = out_features
                .checked_mul(in_features)
                .ok_or_else(|| FormatError::InvalidHeader("head override size overflow".into()))?;
            if w_len == 0 || w_len > MAX_TENSOR_FLOATS {
                return Err(FormatError::InvalidHeader(
                    "head override weight size out of bounds".into(),
                ));
            }
            let weight_nt = cur.read_f32_vec(w_len)?;
            let bias = if has_bias {
                Some(cur.read_f32_vec(out_features)?)
            } else {
                None
            };
            let h = HeadOverride {
                kind,
                in_features,
                out_features,
                weight_nt,
                bias,
            };
            h.validate()?;
            head_overrides.push(h);
        }

        if !cur.is_empty() {
            return Err(FormatError::InvalidHeader(format!(
                "trailing {} bytes in .engl adapter",
                cur.remaining()
            )));
        }

        let adapter = Self {
            num_layers,
            hidden_size,
            base_sha256,
            entries,
            head_overrides,
        };
        adapter.validate()?;
        Ok(adapter)
    }
}

/// Applies `W += scale * (B @ A)` to a [`Linear`] layer at load time.
///
/// Preserves the layer's storage format (`F32` stays `F32`; `U8` dequantizes,
/// folds the delta in `f32`, and re-quantizes back to `U8` so inference stays
/// full uint8 SIMD speed with zero runtime adapter overhead). Leaves `linear`
/// untouched if validation or finite-output checks fail.
pub fn apply_lora_to_linear(
    linear: &mut Linear,
    entry: &LoraEntry,
    strength: f32,
) -> Result<(), FormatError> {
    if !strength.is_finite() {
        return Err(FormatError::InvalidHeader(
            "LoRA strength must be finite".into(),
        ));
    }
    entry.validate()?;
    if linear.in_features() != entry.in_features || linear.out_features() != entry.out_features {
        return Err(FormatError::InvalidHeader(format!(
            "LoRA shape mismatch: layer is {}x{}, adapter is {}x{}",
            linear.out_features(),
            linear.in_features(),
            entry.out_features,
            entry.in_features
        )));
    }

    let scale = (entry.alpha / entry.rank as f32) * strength;
    if !scale.is_finite() {
        return Err(FormatError::InvalidHeader(
            "LoRA effective scale overflowed to non-finite".into(),
        ));
    }
    if scale == 0.0 {
        return Ok(());
    }

    let was_u8 = matches!(linear, Linear::U8 { .. });
    // Build into a fresh f32 copy so an overflow error never mutates `linear`.
    let mut f32_layer = linear.to_f32();
    if let Linear::F32 {
        in_features,
        out_features,
        weight_nt,
        ..
    } = &mut f32_layer
    {
        let r = entry.rank;
        let in_f = *in_features;
        let out_f = *out_features;
        for o in 0..out_f {
            let b_row = &entry.b[o * r..(o + 1) * r];
            let w_row = &mut weight_nt[o * in_f..(o + 1) * in_f];
            for (k, &b_ok) in b_row.iter().enumerate() {
                let coeff = scale * b_ok;
                if coeff == 0.0 {
                    continue;
                }
                if !coeff.is_finite() {
                    return Err(FormatError::InvalidHeader(
                        "LoRA merge coefficient overflowed to non-finite".into(),
                    ));
                }
                let a_row = &entry.a[k * in_f..(k + 1) * in_f];
                for (w, &a_ki) in w_row.iter_mut().zip(a_row.iter()) {
                    *w += coeff * a_ki;
                }
            }
            if w_row.iter().any(|v| !v.is_finite()) {
                return Err(FormatError::InvalidHeader(
                    "LoRA merge produced non-finite weight".into(),
                ));
            }
        }
    }

    *linear = if was_u8 {
        f32_layer.quantize_u8()
    } else {
        f32_layer
    };
    Ok(())
}

fn blend_linear_override(
    target: &Linear,
    h: &HeadOverride,
    strength: f32,
) -> Result<Linear, FormatError> {
    let was_u8 = matches!(target, Linear::U8 { .. });
    let replacement = if (strength - 1.0).abs() <= f32::EPSILON {
        Linear::new_f32(
            h.in_features,
            h.out_features,
            h.weight_nt.clone(),
            h.bias.clone(),
        )
    } else {
        let base_f32 = target.to_f32();
        let Linear::F32 {
            weight_nt: base_w,
            bias: base_b,
            ..
        } = base_f32
        else {
            unreachable!("to_f32 always returns Linear::F32");
        };
        let keep = 1.0 - strength;
        let mut blended_w = Vec::with_capacity(base_w.len());
        for (&bw, &ow) in base_w.iter().zip(&h.weight_nt) {
            let v = keep * bw + strength * ow;
            if !v.is_finite() {
                return Err(FormatError::InvalidHeader(
                    "blended head override produced non-finite weight".into(),
                ));
            }
            blended_w.push(v);
        }
        let blended_b = match (&base_b, &h.bias) {
            (Some(bb), Some(ob)) => {
                let mut out = Vec::with_capacity(bb.len());
                for (&x, &y) in bb.iter().zip(ob) {
                    let v = keep * x + strength * y;
                    if !v.is_finite() {
                        return Err(FormatError::InvalidHeader(
                            "blended head override produced non-finite bias".into(),
                        ));
                    }
                    out.push(v);
                }
                Some(out)
            }
            (None, Some(ob)) => Some(ob.iter().map(|&y| strength * y).collect()),
            (Some(bb), None) => Some(bb.iter().map(|&x| keep * x).collect()),
            (None, None) => None,
        };
        Linear::new_f32(h.in_features, h.out_features, blended_w, blended_b)
    };
    Ok(if was_u8 {
        replacement.quantize_u8()
    } else {
        replacement
    })
}

impl Encoder {
    fn validate_lora_compat(
        &self,
        adapter: &LoraAdapter,
        strength: f32,
    ) -> Result<(), FormatError> {
        if !strength.is_finite() {
            return Err(FormatError::InvalidHeader(
                "LoRA strength must be finite".into(),
            ));
        }
        adapter.validate()?;
        if self.relative.is_some() {
            return Err(FormatError::InvalidHeader(
                "LoRA adapters do not support relative positions (DeBERTa)".into(),
            ));
        }
        if adapter.num_layers != self.layers.len() {
            return Err(FormatError::InvalidHeader(format!(
                "LoRA num_layers ({}) != encoder layers ({})",
                adapter.num_layers,
                self.layers.len()
            )));
        }
        if adapter.hidden_size != self.config.hidden_size {
            return Err(FormatError::InvalidHeader(format!(
                "LoRA hidden_size ({}) != encoder hidden_size ({})",
                adapter.hidden_size, self.config.hidden_size
            )));
        }
        let num_layers = self.layers.len();
        for entry in &adapter.entries {
            let layer = self.layers.get(entry.layer_idx).ok_or_else(|| {
                FormatError::InvalidHeader(format!(
                    "LoRA layer_idx {} out of range (num_layers={num_layers})",
                    entry.layer_idx
                ))
            })?;
            let target = match entry.proj {
                LoraProj::Query => &layer.query,
                LoraProj::Key => &layer.key,
                LoraProj::Value => &layer.value,
                LoraProj::AttnOut => &layer.attn_out,
                LoraProj::FfnUp => &layer.ffn_up,
                LoraProj::FfnDown => &layer.ffn_down,
            };
            if target.in_features() != entry.in_features
                || target.out_features() != entry.out_features
            {
                return Err(FormatError::InvalidHeader(format!(
                    "LoRA shape mismatch at layer {} {:?}: layer is {}x{}, adapter is {}x{}",
                    entry.layer_idx,
                    entry.proj,
                    target.out_features(),
                    target.in_features(),
                    entry.out_features,
                    entry.in_features
                )));
            }
            let scale = (entry.alpha / entry.rank as f32) * strength;
            if !scale.is_finite() {
                return Err(FormatError::InvalidHeader(
                    "LoRA effective scale overflowed to non-finite".into(),
                ));
            }
        }
        Ok(())
    }

    /// Applies a [`LoraAdapter`] to this encoder's linear projections in-place at load time.
    ///
    /// Pre-validates all entries before mutating any weights so errors leave
    /// the encoder unchanged.
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<(), FormatError> {
        self.validate_lora_compat(adapter, strength)?;
        if strength == 0.0 {
            return Ok(());
        }
        for entry in &adapter.entries {
            let layer = &mut self.layers[entry.layer_idx];
            let target = match entry.proj {
                LoraProj::Query => &mut layer.query,
                LoraProj::Key => &mut layer.key,
                LoraProj::Value => &mut layer.value,
                LoraProj::AttnOut => &mut layer.attn_out,
                LoraProj::FfnUp => &mut layer.ffn_up,
                LoraProj::FfnDown => &mut layer.ffn_down,
            };
            apply_lora_to_linear(target, entry, strength)?;
        }
        Ok(())
    }

    /// Loads a base `.engw` encoder and folds a `.engl` LoRA adapter at load time.
    pub fn from_engw_with_lora(
        base_engw: &[u8],
        lora_engl: &[u8],
        strength: f32,
    ) -> Result<Self, FormatError> {
        let mut enc = Self::from_engw(base_engw)?;
        let adapter = LoraAdapter::from_bytes(lora_engl)?;
        enc.apply_lora(&adapter, strength)?;
        Ok(enc)
    }
}

impl CrossEncoder {
    /// Applies a [`LoraAdapter`] (backbone LoRA deltas + optional head overrides) in-place.
    ///
    /// Pre-validates both backbone entries and head overrides before mutating
    /// any weights. For `0 < strength < 1`, head overrides linearly interpolate
    /// between the base head and the override; negative `strength` is rejected
    /// when `head_overrides` is non-empty.
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<(), FormatError> {
        self.encoder.validate_lora_compat(adapter, strength)?;
        if !adapter.head_overrides.is_empty() && strength < 0.0 {
            return Err(FormatError::InvalidHeader(
                "negative LoRA strength is not supported with head_overrides".into(),
            ));
        }
        for h in &adapter.head_overrides {
            let target = match h.kind {
                HeadKind::Pooler => self.head.pooler.as_ref().ok_or_else(|| {
                    FormatError::InvalidHeader(
                        "adapter has Pooler override but CrossEncoder has no pooler".into(),
                    )
                })?,
                HeadKind::Classifier => &self.head.classifier,
            };
            if target.in_features() != h.in_features || target.out_features() != h.out_features {
                return Err(FormatError::InvalidHeader(format!(
                    "head override {:?} shape mismatch: model is {}x{}, adapter is {}x{}",
                    h.kind,
                    target.out_features(),
                    target.in_features(),
                    h.out_features,
                    h.in_features
                )));
            }
        }
        if strength == 0.0 {
            return Ok(());
        }

        // Compute blended heads first so any numerical error aborts before mutating anything.
        let mut new_pooler: Option<Linear> = None;
        let mut new_classifier: Option<Linear> = None;
        for h in &adapter.head_overrides {
            match h.kind {
                HeadKind::Pooler => {
                    let base = self.head.pooler.as_ref().expect("validated above");
                    new_pooler = Some(blend_linear_override(base, h, strength)?);
                }
                HeadKind::Classifier => {
                    new_classifier =
                        Some(blend_linear_override(&self.head.classifier, h, strength)?);
                }
            }
        }

        self.encoder.apply_lora(adapter, strength)?;
        if let Some(p) = new_pooler {
            self.head.pooler = Some(p);
        }
        if let Some(c) = new_classifier {
            self.head.classifier = c;
        }
        Ok(())
    }

    /// Loads a base `.engw` cross-encoder (or an encoder-only `.engw` when the
    /// `.engl` adapter provides a `Classifier` [`HeadOverride`], e.g. `<30M`
    /// MiniLM-based NLI adapters) and folds the `.engl` LoRA adapter at load time.
    pub fn from_engw_with_lora(
        base_engw: &[u8],
        lora_engl: &[u8],
        strength: f32,
    ) -> Result<Self, FormatError> {
        let adapter = LoraAdapter::from_bytes(lora_engl)?;
        match Self::from_engw(base_engw) {
            Ok(mut ce) => {
                ce.apply_lora(&adapter, strength)?;
                Ok(ce)
            }
            Err(FormatError::MissingTensor(ref name)) if name == "head.cls.weight" => {
                if !strength.is_finite() || strength <= 0.0 {
                    return Err(FormatError::InvalidHeader(
                        "encoder-only base .engw requires strength > 0.0 to attach adapter Classifier head".into(),
                    ));
                }
                let mut enc = Encoder::from_engw(base_engw)?;
                let cls_h = adapter
                    .head_overrides
                    .iter()
                    .find(|h| h.kind == HeadKind::Classifier)
                    .ok_or_else(|| FormatError::MissingTensor("head.cls.weight".to_string()))?;
                let pooler_h = adapter
                    .head_overrides
                    .iter()
                    .find(|h| h.kind == HeadKind::Pooler);
                let pooler = if let Some(ph) = pooler_h {
                    if ph.in_features != enc.config.hidden_size {
                        return Err(FormatError::InvalidHeader(format!(
                            "pooler override in_features ({}) != hidden_size ({})",
                            ph.in_features, enc.config.hidden_size
                        )));
                    }
                    Some(Linear::new_f32(
                        ph.in_features,
                        ph.out_features,
                        ph.weight_nt.clone(),
                        ph.bias.clone(),
                    ))
                } else {
                    None
                };
                let expected_cls_in = pooler
                    .as_ref()
                    .map_or(enc.config.hidden_size, Linear::out_features);
                if cls_h.in_features != expected_cls_in {
                    return Err(FormatError::InvalidHeader(format!(
                        "classifier override in_features ({}) != expected ({expected_cls_in})",
                        cls_h.in_features
                    )));
                }
                enc.apply_lora(&adapter, strength)?;
                let cls_lin = Linear::new_f32(
                    cls_h.in_features,
                    cls_h.out_features,
                    cls_h.weight_nt.clone(),
                    cls_h.bias.clone(),
                );
                let head = ClassifierHead::new(pooler, cls_lin, cls_h.out_features);
                Ok(Self { encoder: enc, head })
            }
            Err(e) => Err(e),
        }
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self.pos.checked_add(n).ok_or(FormatError::Truncated)?;
        if end > self.buf.len() {
            return Err(FormatError::Truncated);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, FormatError> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, FormatError> {
        let byte_len = count.checked_mul(4).ok_or(FormatError::Truncated)?;
        let raw = self.read_exact(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::ModelKind;
    use crate::transformer::{
        Activation, EmbeddingTable, EncoderConfig, EncoderLayer, NormKind, NormWeights,
    };

    fn tiny_linear(in_f: usize, out_f: usize, seed: f32) -> Linear {
        let w = (0..out_f * in_f)
            .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.25)
            .collect();
        let b = (0..out_f)
            .map(|i| (i as f32 * 0.07 + seed).cos() * 0.05)
            .collect();
        Linear::new_f32(in_f, out_f, w, Some(b))
    }

    fn tiny_encoder() -> Encoder {
        let h = 16;
        let inter = 32;
        let norm = || NormWeights {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };
        let layer = EncoderLayer {
            query: tiny_linear(h, h, 1.0),
            key: tiny_linear(h, h, 2.0),
            value: tiny_linear(h, h, 3.0),
            attn_out: tiny_linear(h, h, 4.0),
            attn_norm: norm(),
            ffn_up: tiny_linear(h, inter, 5.0),
            ffn_down: tiny_linear(inter, h, 6.0),
            ffn_norm: norm(),
        };
        Encoder {
            config: EncoderConfig {
                hidden_size: h,
                num_heads: 4,
                intermediate_size: inter,
                norm: NormKind::LayerNorm { eps: 1e-12 },
                activation: Activation::Gelu,
            },
            word_embeddings: EmbeddingTable::new_f32(
                h,
                (0..32 * h).map(|i| (i as f32 * 0.03).sin() * 0.2).collect(),
            ),
            position_embeddings: Some(EmbeddingTable::new_f32(
                h,
                (0..16 * h).map(|i| (i as f32 * 0.05).cos() * 0.1).collect(),
            )),
            token_type_embeddings: Some(EmbeddingTable::new_f32(h, vec![0.0; 2 * h])),
            alibi_slopes: None,
            relative: None,
            emb_norm: Some(norm()),
            layers: vec![layer],
        }
    }

    #[test]
    fn engl_round_trip_exact_manual_merge_non_square_and_zero_strength_reverts() {
        let base = tiny_encoder();
        let h = base.config.hidden_size;
        let inter = base.config.intermediate_size;
        let r = 4;
        // Non-square FfnUp: in=h (16), out=inter (32)
        let a: Vec<f32> = (0..r * h).map(|i| (i as f32 * 0.11).sin() * 0.2).collect();
        let b: Vec<f32> = (0..inter * r)
            .map(|i| (i as f32 * 0.17).cos() * 0.2)
            .collect();

        let adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: h,
            base_sha256: [0xAB; 32],
            entries: vec![LoraEntry {
                layer_idx: 0,
                proj: LoraProj::FfnUp,
                rank: r,
                in_features: h,
                out_features: inter,
                alpha: 8.0,
                a: a.clone(),
                b: b.clone(),
            }],
            head_overrides: vec![],
        };

        assert!(adapter.verify_base_sha256(&[0xAB; 32]).is_ok());
        assert!(adapter.verify_base_sha256(&[0xCD; 32]).is_err());

        let bytes = adapter.to_bytes().expect("serialize .engl");
        let parsed = LoraAdapter::from_bytes(&bytes).expect("parse .engl");
        assert_eq!(parsed, adapter);

        // strength = 0.0 is an exact revert to base
        let mut reverted = base.clone();
        reverted.apply_lora(&parsed, 0.0).unwrap();
        let tokens = [1usize, 5, 9, 2];
        let mut ws = crate::Workspace::default();
        let base_emb = base.embed(&tokens, None, &mut ws);
        let rev_emb = reverted.embed(&tokens, None, &mut ws);
        assert_eq!(base_emb, rev_emb);

        // Exact manual merge comparison on non-square FfnUp weights
        let mut adapted_f32 = base.clone();
        adapted_f32.apply_lora(&parsed, 1.0).unwrap();
        let Linear::F32 {
            weight_nt: base_w, ..
        } = &base.layers[0].ffn_up
        else {
            panic!("expected F32");
        };
        let Linear::F32 {
            weight_nt: got_w, ..
        } = &adapted_f32.layers[0].ffn_up
        else {
            panic!("expected F32");
        };
        let scale = 8.0f32 / r as f32;
        for o in 0..inter {
            for i in 0..h {
                let mut delta = 0.0f32;
                for k in 0..r {
                    delta += b[o * r + k] * a[k * h + i];
                }
                let expected = base_w[o * h + i] + scale * delta;
                assert!((got_w[o * h + i] - expected).abs() < 1e-6);
            }
        }

        let emb_f32 = adapted_f32.embed(&tokens, None, &mut ws);
        let mut adapted_u8 = base.quantize_u8();
        adapted_u8.apply_lora(&parsed, 1.0).unwrap();
        let emb_u8 = adapted_u8.embed(&tokens, None, &mut ws);
        let cos: f32 = emb_f32.iter().zip(&emb_u8).map(|(x, y)| x * y).sum();
        assert!(cos > 0.995, "u8 load-time LoRA merge cosine={cos}");
    }

    #[test]
    fn cross_encoder_from_encoder_only_base_with_classifier_override_and_atomic_errors() {
        let base = tiny_encoder();
        let h = base.config.hidden_size;
        let base_engw = base.to_engw(ModelKind::Bert);

        let adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: h,
            base_sha256: [0; 32],
            entries: vec![LoraEntry {
                layer_idx: 0,
                proj: LoraProj::Query,
                rank: 2,
                in_features: h,
                out_features: h,
                alpha: 4.0,
                a: vec![0.05; 2 * h],
                b: vec![0.05; h * 2],
            }],
            head_overrides: vec![HeadOverride {
                kind: HeadKind::Classifier,
                in_features: h,
                out_features: 3,
                weight_nt: (0..3 * h).map(|i| (i as f32 * 0.1).sin() * 0.2).collect(),
                bias: Some(vec![0.1, -0.1, 0.0]),
            }],
        };
        let lora_bytes = adapter.to_bytes().unwrap();

        // Loads an NLI 3-class CrossEncoder from an encoder-only base .engw + .engl!
        let ce = CrossEncoder::from_engw_with_lora(&base_engw, &lora_bytes, 1.0).unwrap();
        assert_eq!(ce.head.num_labels, 3);
        let mut ws = crate::Workspace::default();
        let probs = ce.nli_probs(&[1, 2, 3], None, None, &mut ws);
        assert!(probs.iter().all(|p| p.is_finite()));
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // strength=0.0 on encoder-only base fails cleanly (no base classifier head).
        assert!(CrossEncoder::from_engw_with_lora(&base_engw, &lora_bytes, 0.0).is_err());

        // Atomic failure: bad second entry leaves encoder weights untouched.
        let mut enc_copy = base.clone();
        let mut ws2 = crate::Workspace::default();
        let before = enc_copy.embed(&[1, 2, 3], None, &mut ws2);
        let bad_adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: h,
            base_sha256: [0; 32],
            entries: vec![
                LoraEntry {
                    layer_idx: 0,
                    proj: LoraProj::Query,
                    rank: 2,
                    in_features: h,
                    out_features: h,
                    alpha: 4.0,
                    a: vec![0.1; 2 * h],
                    b: vec![0.1; h * 2],
                },
                LoraEntry {
                    layer_idx: 0,
                    proj: LoraProj::Value,
                    rank: 2,
                    in_features: h + 1, // shape mismatch
                    out_features: h,
                    alpha: 4.0,
                    a: vec![0.1; 2 * (h + 1)],
                    b: vec![0.1; h * 2],
                },
            ],
            head_overrides: vec![],
        };
        assert!(enc_copy.apply_lora(&bad_adapter, 1.0).is_err());
        let after = enc_copy.embed(&[1, 2, 3], None, &mut ws2);
        assert_eq!(before, after, "failed apply_lora must not partially mutate");
    }

    #[test]
    fn rejects_corrupt_duplicate_and_non_finite_engl() {
        assert!(LoraAdapter::from_bytes(b"NOPE").is_err());
        assert!(LoraAdapter::from_bytes(b"ENGL\x02\x00\x00\x00").is_err());
        let entry = LoraEntry {
            layer_idx: 0,
            proj: LoraProj::Value,
            rank: 2,
            in_features: 4,
            out_features: 4,
            alpha: 4.0,
            a: vec![0.1; 8],
            b: vec![0.2; 8],
        };
        // Duplicate (layer_idx, proj) rejected
        let dup = LoraAdapter {
            num_layers: 1,
            hidden_size: 4,
            base_sha256: [0; 32],
            entries: vec![entry.clone(), entry.clone()],
            head_overrides: vec![],
        };
        assert!(dup.to_bytes().is_err());

        let adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: 4,
            base_sha256: [0; 32],
            entries: vec![entry],
            head_overrides: vec![],
        };
        let mut bytes = adapter.to_bytes().unwrap();
        assert!(LoraAdapter::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        bytes.push(0);
        assert!(LoraAdapter::from_bytes(&bytes).is_err());
    }
}
