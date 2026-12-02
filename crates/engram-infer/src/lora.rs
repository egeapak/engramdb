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

use crate::format::FormatError;
use crate::heads::CrossEncoder;
use crate::transformer::{Encoder, Linear};

const ENGL_MAGIC: &[u8; 4] = b"ENGL";
const ENGL_VERSION: u32 = 1;
const MAX_LORA_ENTRIES: usize = 4096;
const MAX_LORA_RANK: usize = 1024;
const MAX_HEAD_OVERRIDES: usize = 4;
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
    /// Validates internal dimensions and finiteness of `alpha`, `a`, and `b`.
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

/// Full weight/bias replacement for a trained [`crate::ClassifierHead`] linear layer.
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

impl LoraAdapter {
    /// Serializes the adapter into the compact binary `.engl` v1 format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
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
        for e in &self.entries {
            e.validate()?;
        }
        for h in &self.head_overrides {
            h.validate()?;
        }

        let mut out = Vec::new();
        out.extend_from_slice(ENGL_MAGIC);
        out.extend_from_slice(&ENGL_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_size as u32).to_le_bytes());
        out.extend_from_slice(&self.base_sha256);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for e in &self.entries {
            out.extend_from_slice(&(e.layer_idx as u32).to_le_bytes());
            out.push(e.proj as u8);
            out.extend_from_slice(&(e.rank as u32).to_le_bytes());
            out.extend_from_slice(&(e.in_features as u32).to_le_bytes());
            out.extend_from_slice(&(e.out_features as u32).to_le_bytes());
            out.extend_from_slice(&e.alpha.to_le_bytes());
            for &v in &e.a {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &e.b {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        out.extend_from_slice(&(self.head_overrides.len() as u32).to_le_bytes());
        for h in &self.head_overrides {
            out.push(h.kind as u8);
            out.extend_from_slice(&(h.out_features as u32).to_le_bytes());
            out.extend_from_slice(&(h.in_features as u32).to_le_bytes());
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

        Ok(Self {
            num_layers,
            hidden_size,
            base_sha256,
            entries,
            head_overrides,
        })
    }
}

/// Applies `W += scale * (B @ A)` to a [`Linear`] layer at load time.
///
/// Preserves the layer's storage format (`F32` stays `F32`; `U8` dequantizes,
/// folds the delta in `f32`, and re-quantizes back to `U8` so inference stays
/// full uint8 SIMD speed with zero runtime adapter overhead).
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
    if strength == 0.0 {
        return Ok(());
    }

    let scale = (entry.alpha / entry.rank as f32) * strength;
    let was_u8 = matches!(linear, Linear::U8 { .. });
    let mut f32_layer = if was_u8 {
        linear.to_f32()
    } else {
        std::mem::replace(linear, Linear::new_f32(1, 1, vec![0.0], None))
    };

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
                let a_row = &entry.a[k * in_f..(k + 1) * in_f];
                for (w, &a_ki) in w_row.iter_mut().zip(a_row.iter()) {
                    *w += coeff * a_ki;
                }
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

impl Encoder {
    /// Applies a [`LoraAdapter`] to this encoder's linear projections in-place at load time.
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<(), FormatError> {
        if !strength.is_finite() {
            return Err(FormatError::InvalidHeader(
                "LoRA strength must be finite".into(),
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
            let layer = self.layers.get_mut(entry.layer_idx).ok_or_else(|| {
                FormatError::InvalidHeader(format!(
                    "LoRA layer_idx {} out of range (num_layers={num_layers})",
                    entry.layer_idx
                ))
            })?;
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
    pub fn apply_lora(&mut self, adapter: &LoraAdapter, strength: f32) -> Result<(), FormatError> {
        self.encoder.apply_lora(adapter, strength)?;
        if strength == 0.0 {
            return Ok(());
        }
        for h in &adapter.head_overrides {
            h.validate()?;
            let target = match h.kind {
                HeadKind::Pooler => self.head.pooler.as_mut().ok_or_else(|| {
                    FormatError::InvalidHeader(
                        "adapter has Pooler override but CrossEncoder has no pooler".into(),
                    )
                })?,
                HeadKind::Classifier => &mut self.head.classifier,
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
            let was_u8 = matches!(target, Linear::U8 { .. });
            let replacement = Linear::new_f32(
                h.in_features,
                h.out_features,
                h.weight_nt.clone(),
                h.bias.clone(),
            );
            *target = if was_u8 {
                replacement.quantize_u8()
            } else {
                replacement
            };
        }
        Ok(())
    }

    /// Loads a base `.engw` cross-encoder and folds a `.engl` LoRA adapter at load time.
    pub fn from_engw_with_lora(
        base_engw: &[u8],
        lora_engl: &[u8],
        strength: f32,
    ) -> Result<Self, FormatError> {
        let mut ce = Self::from_engw(base_engw)?;
        let adapter = LoraAdapter::from_bytes(lora_engl)?;
        ce.apply_lora(&adapter, strength)?;
        Ok(ce)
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
            emb_norm: Some(norm()),
            layers: vec![layer],
        }
    }

    #[test]
    fn engl_round_trip_and_load_time_apply_matches_manual_merge_and_zero_strength_reverts() {
        let base = tiny_encoder();
        let h = base.config.hidden_size;
        let r = 4;
        let a: Vec<f32> = (0..r * h).map(|i| (i as f32 * 0.11).sin() * 0.2).collect();
        let b: Vec<f32> = (0..h * r).map(|i| (i as f32 * 0.17).cos() * 0.2).collect();

        let adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: h,
            base_sha256: [0xAB; 32],
            entries: vec![LoraEntry {
                layer_idx: 0,
                proj: LoraProj::Query,
                rank: r,
                in_features: h,
                out_features: h,
                alpha: 8.0,
                a,
                b,
            }],
            head_overrides: vec![],
        };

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

        // strength = 1.0 changes embedding and matches u8 round-trip closely
        let mut adapted_f32 = base.clone();
        adapted_f32.apply_lora(&parsed, 1.0).unwrap();
        let emb_f32 = adapted_f32.embed(&tokens, None, &mut ws);
        let diff: f32 = base_emb
            .iter()
            .zip(&emb_f32)
            .map(|(x, y)| (x - y).abs())
            .sum();
        assert!(diff > 1e-3, "LoRA should change output, diff={diff}");

        let mut adapted_u8 = base.quantize_u8();
        adapted_u8.apply_lora(&parsed, 1.0).unwrap();
        let emb_u8 = adapted_u8.embed(&tokens, None, &mut ws);
        let cos: f32 = emb_f32.iter().zip(&emb_u8).map(|(x, y)| x * y).sum();
        assert!(cos > 0.995, "u8 load-time LoRA merge cosine={cos}");
    }

    #[test]
    fn rejects_corrupt_or_truncated_engl() {
        assert!(LoraAdapter::from_bytes(b"NOPE").is_err());
        assert!(LoraAdapter::from_bytes(b"ENGL\x02\x00\x00\x00").is_err());
        let adapter = LoraAdapter {
            num_layers: 1,
            hidden_size: 4,
            base_sha256: [0; 32],
            entries: vec![LoraEntry {
                layer_idx: 0,
                proj: LoraProj::Value,
                rank: 2,
                in_features: 4,
                out_features: 4,
                alpha: 4.0,
                a: vec![0.1; 8],
                b: vec![0.2; 8],
            }],
            head_overrides: vec![],
        };
        let mut bytes = adapter.to_bytes().unwrap();
        assert!(LoraAdapter::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        bytes.push(0);
        assert!(LoraAdapter::from_bytes(&bytes).is_err());
    }
}
