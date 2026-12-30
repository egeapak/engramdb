//! Offline `.engw` binary weight format for trimmed, pre-packed models.
//!
//! Layout (all integers little-endian):
//! - **Header** (36 bytes):
//!   - `magic`: `b"ENGW"` (4 bytes)
//!   - `version`: `u32` (currently `1`)
//!   - `model_kind`: `u8`, `norm_kind`: `u8`, `activation`: `u8`, `flags`: `u8`
//!   - `hidden_size`: `u32`, `num_heads`: `u32`, `intermediate_size`: `u32`, `num_layers`: `u32`
//!   - `norm_eps`: `f32`
//!   - `tensor_count`: `u32`
//! - **Tensor directory**: `tensor_count` entries, each containing:
//!   - `name_len: u16`, `name: [u8; name_len]` (UTF-8)
//!   - `dtype: u8` (`0 = F32`, `1 = U8`, `2 = I32`)
//!   - `has_qparams: u8` (+ `scale: f32`, `zero_point: u8` when `1`)
//!   - `rank: u8`, `dims: [u32; rank]`
//!   - `data_offset: u64` (64-byte aligned), `data_len: u64`
//! - **Tensor data**: 64-byte aligned little-endian byte blobs (non-overlapping).

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::kernels::QuantParams;
use crate::transformer::{Activation, EncoderConfig, NormKind};

pub const ENGW_MAGIC: &[u8; 4] = b"ENGW";
pub const ENGW_VERSION: u32 = 1;
const DATA_ALIGN: usize = 64;

/// Supported model architecture tags in `.engw` headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ModelKind {
    Bert = 0,
    JinaBert = 1,
    DebertaV3 = 2,
    T5Encoder = 3,
    T5Decoder = 4,
    T5Seq2Seq = 5,
}

impl ModelKind {
    fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::Bert),
            1 => Ok(Self::JinaBert),
            2 => Ok(Self::DebertaV3),
            3 => Ok(Self::T5Encoder),
            4 => Ok(Self::T5Decoder),
            5 => Ok(Self::T5Seq2Seq),
            _ => Err(FormatError::InvalidHeader(format!(
                "unknown model_kind {v}"
            ))),
        }
    }
}

/// Element data types stored in `.engw` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DType {
    F32 = 0,
    U8 = 1,
    I32 = 2,
}

impl DType {
    pub fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::U8 => 1,
        }
    }

    fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::U8),
            2 => Ok(Self::I32),
            _ => Err(FormatError::InvalidHeader(format!("unknown dtype {v}"))),
        }
    }
}

/// Errors returned when reading or validating `.engw` weight files.
#[derive(Debug, Error)]
pub enum FormatError {
    #[error("invalid .engw magic")]
    BadMagic,
    #[error("unsupported .engw version {0} (expected {ENGW_VERSION})")]
    UnsupportedVersion(u32),
    #[error("truncated .engw file")]
    Truncated,
    #[error("invalid .engw header: {0}")]
    InvalidHeader(String),
    #[error("invalid tensor '{name}': {reason}")]
    InvalidTensor { name: String, reason: String },
    #[error("missing required tensor '{0}'")]
    MissingTensor(String),
    #[error("duplicate tensor '{0}'")]
    DuplicateTensor(String),
}

/// Decoded `.engw` file header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngwHeader {
    pub model_kind: ModelKind,
    pub config: EncoderConfig,
    pub num_layers: usize,
    pub flags: u8,
}

/// One tensor entry in a `.engw` file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub qparams: Option<QuantParams>,
    pub offset: usize,
    pub len: usize,
}

struct PendingTensor {
    name: String,
    dtype: DType,
    dims: Vec<usize>,
    qparams: Option<QuantParams>,
    bytes: Vec<u8>,
}

fn checked_shape_elems(dims: &[usize]) -> usize {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .expect("tensor shape overflow")
}

/// Builds a `.engw` binary blob in memory.
pub struct EngwWriter {
    header: EngwHeader,
    names: HashSet<String>,
    tensors: Vec<PendingTensor>,
}

impl EngwWriter {
    pub fn new(header: EngwHeader) -> Self {
        Self {
            header,
            names: HashSet::new(),
            tensors: Vec::new(),
        }
    }

    fn push_tensor(&mut self, tensor: PendingTensor) {
        assert!(
            self.names.insert(tensor.name.clone()),
            "duplicate tensor name '{}'",
            tensor.name
        );
        self.tensors.push(tensor);
    }

    pub fn add_f32(&mut self, name: impl Into<String>, dims: Vec<usize>, data: &[f32]) {
        assert_eq!(checked_shape_elems(&dims), data.len());
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_tensor(PendingTensor {
            name: name.into(),
            dtype: DType::F32,
            dims,
            qparams: None,
            bytes,
        });
    }

    pub fn add_u8(
        &mut self,
        name: impl Into<String>,
        dims: Vec<usize>,
        data: &[u8],
        qparams: Option<QuantParams>,
    ) {
        assert_eq!(checked_shape_elems(&dims), data.len());
        if let Some(qp) = qparams {
            assert!(
                qp.scale.is_finite() && qp.scale > 0.0,
                "invalid QuantParams scale {}",
                qp.scale
            );
        }
        self.push_tensor(PendingTensor {
            name: name.into(),
            dtype: DType::U8,
            dims,
            qparams,
            bytes: data.to_vec(),
        });
    }

    pub fn add_i32(&mut self, name: impl Into<String>, dims: Vec<usize>, data: &[i32]) {
        assert_eq!(checked_shape_elems(&dims), data.len());
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_tensor(PendingTensor {
            name: name.into(),
            dtype: DType::I32,
            dims,
            qparams: None,
            bytes,
        });
    }

    /// Serializes header, directory, and 64-byte-aligned tensor payloads.
    pub fn finish(self) -> Vec<u8> {
        let (norm_tag, norm_eps) = match self.header.config.norm {
            NormKind::LayerNorm { eps } => (0u8, eps),
            NormKind::RmsNorm { eps } => (1u8, eps),
        };
        let act_tag = match self.header.config.activation {
            Activation::Gelu => 0u8,
            Activation::Relu => 1u8,
            Activation::GeGlu => 2u8,
        };

        let header_size = 36usize;
        let dir_size: usize = self
            .tensors
            .iter()
            .map(|t| {
                2 + t.name.len()
                    + 1
                    + 1
                    + if t.qparams.is_some() { 5 } else { 0 }
                    + 1
                    + t.dims.len() * 4
                    + 16
            })
            .sum();

        let mut cur_offset = align_up(header_size + dir_size, DATA_ALIGN);
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            offsets.push(cur_offset);
            cur_offset = align_up(cur_offset + t.bytes.len(), DATA_ALIGN);
        }

        let hidden_u32 =
            u32::try_from(self.header.config.hidden_size).expect("hidden_size fits in u32");
        let heads_u32 = u32::try_from(self.header.config.num_heads).expect("num_heads fits in u32");
        let inter_u32 = u32::try_from(self.header.config.intermediate_size)
            .expect("intermediate_size fits in u32");
        let layers_u32 = u32::try_from(self.header.num_layers).expect("num_layers fits in u32");
        let tcount_u32 = u32::try_from(self.tensors.len()).expect("tensor_count fits in u32");

        let mut out = Vec::with_capacity(cur_offset);
        // Header (36 bytes).
        out.extend_from_slice(ENGW_MAGIC);
        out.extend_from_slice(&ENGW_VERSION.to_le_bytes());
        out.push(self.header.model_kind as u8);
        out.push(norm_tag);
        out.push(act_tag);
        out.push(self.header.flags);
        out.extend_from_slice(&hidden_u32.to_le_bytes());
        out.extend_from_slice(&heads_u32.to_le_bytes());
        out.extend_from_slice(&inter_u32.to_le_bytes());
        out.extend_from_slice(&layers_u32.to_le_bytes());
        out.extend_from_slice(&norm_eps.to_le_bytes());
        out.extend_from_slice(&tcount_u32.to_le_bytes());
        debug_assert_eq!(out.len(), header_size);

        // Directory.
        for (t, &off) in self.tensors.iter().zip(&offsets) {
            let name_bytes = t.name.as_bytes();
            let name_len = u16::try_from(name_bytes.len()).expect("tensor name fits in u16");
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.push(t.dtype as u8);
            if let Some(qp) = t.qparams {
                out.push(1);
                out.extend_from_slice(&qp.scale.to_le_bytes());
                out.push(qp.zero_point);
            } else {
                out.push(0);
            }
            let rank = u8::try_from(t.dims.len()).expect("tensor rank fits in u8");
            out.push(rank);
            for &d in &t.dims {
                let d_u32 = u32::try_from(d).expect("tensor dim fits in u32");
                out.extend_from_slice(&d_u32.to_le_bytes());
            }
            out.extend_from_slice(&(off as u64).to_le_bytes());
            out.extend_from_slice(&(t.bytes.len() as u64).to_le_bytes());
        }
        debug_assert_eq!(out.len(), header_size + dir_size);

        // Aligned payloads.
        for (t, &off) in self.tensors.iter().zip(&offsets) {
            out.resize(off, 0);
            out.extend_from_slice(&t.bytes);
        }
        out
    }
}

/// Validated zero-copy reader over a `.engw` byte buffer.
pub struct EngwReader<'a> {
    data: &'a [u8],
    header: EngwHeader,
    tensors: HashMap<String, TensorInfo>,
}

impl<'a> EngwReader<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, FormatError> {
        let mut c = Cursor::new(data);
        let magic = c.read_bytes(4)?;
        if magic != ENGW_MAGIC {
            return Err(FormatError::BadMagic);
        }
        let version = c.read_u32()?;
        if version != ENGW_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let model_kind = ModelKind::from_u8(c.read_u8()?)?;
        let norm_tag = c.read_u8()?;
        let act_tag = c.read_u8()?;
        let flags = c.read_u8()?;
        if flags != 0 {
            return Err(FormatError::InvalidHeader(format!(
                "unsupported header flags 0x{flags:02x}"
            )));
        }
        let hidden_size = c.read_u32()? as usize;
        let num_heads = c.read_u32()? as usize;
        let intermediate_size = c.read_u32()? as usize;
        let num_layers = c.read_u32()? as usize;
        let norm_eps = c.read_f32()?;
        let tensor_count = c.read_u32()? as usize;

        if hidden_size == 0 || num_heads == 0 || intermediate_size == 0 || num_heads > hidden_size {
            return Err(FormatError::InvalidHeader(format!(
                "invalid hidden_size={hidden_size} / num_heads={num_heads} / intermediate_size={intermediate_size}"
            )));
        }
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            return Err(FormatError::InvalidHeader(format!(
                "invalid norm_eps={norm_eps}"
            )));
        }
        // Each encoder layer requires at least 8 tensors (6 weights + 2 norm gammas).
        if num_layers
            .checked_mul(8)
            .is_none_or(|min_t| min_t > tensor_count)
        {
            return Err(FormatError::InvalidHeader(format!(
                "num_layers={num_layers} exceeds tensor_count={tensor_count}"
            )));
        }
        let norm = match norm_tag {
            0 => NormKind::LayerNorm { eps: norm_eps },
            1 => NormKind::RmsNorm { eps: norm_eps },
            _ => {
                return Err(FormatError::InvalidHeader(format!(
                    "unknown norm_kind {norm_tag}"
                )))
            }
        };
        let activation = match act_tag {
            0 => Activation::Gelu,
            1 => Activation::Relu,
            2 => Activation::GeGlu,
            _ => {
                return Err(FormatError::InvalidHeader(format!(
                    "unknown activation {act_tag}"
                )))
            }
        };

        let header = EngwHeader {
            model_kind,
            config: EncoderConfig {
                hidden_size,
                num_heads,
                intermediate_size,
                norm,
                activation,
            },
            num_layers,
            flags,
        };

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name_len = c.read_u16()? as usize;
            let name_bytes = c.read_bytes(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| FormatError::InvalidHeader(format!("invalid tensor name utf-8: {e}")))?
                .to_string();
            let dtype = DType::from_u8(c.read_u8()?)?;
            let has_qp = c.read_u8()?;
            let qparams = match has_qp {
                0 => None,
                1 => {
                    if dtype != DType::U8 {
                        return Err(FormatError::InvalidTensor {
                            name,
                            reason: format!("qparams only valid for U8, got {dtype:?}"),
                        });
                    }
                    let scale = c.read_f32()?;
                    let zero_point = c.read_u8()?;
                    if !scale.is_finite() || scale < f32::MIN_POSITIVE || !(1.0 / scale).is_finite()
                    {
                        return Err(FormatError::InvalidTensor {
                            name,
                            reason: format!("invalid qparams scale {scale}"),
                        });
                    }
                    Some(QuantParams { scale, zero_point })
                }
                _ => {
                    return Err(FormatError::InvalidTensor {
                        name,
                        reason: format!("invalid has_qparams flag {has_qp}"),
                    })
                }
            };
            let rank = c.read_u8()? as usize;
            let mut dims = Vec::with_capacity(rank);
            let mut elems = 1usize;
            for _ in 0..rank {
                let d = c.read_u32()? as usize;
                elems = elems
                    .checked_mul(d)
                    .ok_or_else(|| FormatError::InvalidTensor {
                        name: name.clone(),
                        reason: "shape overflow".into(),
                    })?;
                dims.push(d);
            }
            let offset_u64 = c.read_u64()?;
            let len_u64 = c.read_u64()?;
            let offset = usize::try_from(offset_u64).map_err(|_| FormatError::InvalidTensor {
                name: name.clone(),
                reason: "offset out of range".into(),
            })?;
            let len = usize::try_from(len_u64).map_err(|_| FormatError::InvalidTensor {
                name: name.clone(),
                reason: "length out of range".into(),
            })?;
            if !offset.is_multiple_of(DATA_ALIGN) {
                return Err(FormatError::InvalidTensor {
                    name,
                    reason: format!("payload offset {offset} is not {DATA_ALIGN}-byte aligned"),
                });
            }
            let expected_len =
                elems
                    .checked_mul(dtype.elem_size())
                    .ok_or_else(|| FormatError::InvalidTensor {
                        name: name.clone(),
                        reason: "byte size overflow".into(),
                    })?;
            if len != expected_len {
                return Err(FormatError::InvalidTensor {
                    name,
                    reason: format!("byte len {len} != shape bytes {expected_len}"),
                });
            }
            let end = offset
                .checked_add(len)
                .ok_or_else(|| FormatError::InvalidTensor {
                    name: name.clone(),
                    reason: "offset + len overflow".into(),
                })?;
            if end > data.len() {
                return Err(FormatError::InvalidTensor {
                    name,
                    reason: format!("payload {offset}..{end} exceeds file size {}", data.len()),
                });
            }
            ranges.push((offset, end));
            let info = TensorInfo {
                name: name.clone(),
                dtype,
                dims,
                qparams,
                offset,
                len,
            };
            if tensors.insert(name.clone(), info).is_some() {
                return Err(FormatError::DuplicateTensor(name));
            }
        }

        // Ensure no tensor payload overlaps the header/directory or another tensor.
        // Lexicographic sort guarantees empty tensors (off, off) precede (off, off+N).
        let dir_end = c.pos;
        ranges.sort_unstable();
        let mut prev_end = dir_end;
        for (start, end) in ranges {
            if start < prev_end {
                return Err(FormatError::InvalidHeader(format!(
                    "overlapping or out-of-bounds tensor payload at offset {start} (previous end {prev_end})"
                )));
            }
            prev_end = end;
        }

        Ok(Self {
            data,
            header,
            tensors,
        })
    }

    pub fn header(&self) -> EngwHeader {
        self.header
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, FormatError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
        if info.dtype != DType::F32 {
            return Err(FormatError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected F32, got {:?}", info.dtype),
            });
        }
        let raw = &self.data[info.offset..info.offset + info.len];
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn get_u8(&self, name: &str) -> Result<(&'a [u8], Option<QuantParams>), FormatError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
        if info.dtype != DType::U8 {
            return Err(FormatError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected U8, got {:?}", info.dtype),
            });
        }
        Ok((
            &self.data[info.offset..info.offset + info.len],
            info.qparams,
        ))
    }

    pub fn get_i32(&self, name: &str) -> Result<Vec<i32>, FormatError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
        if info.dtype != DType::I32 {
            return Err(FormatError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected I32, got {:?}", info.dtype),
            });
        }
        let raw = &self.data[info.offset..info.offset + info.len];
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }
}

fn align_up(v: usize, align: usize) -> usize {
    v.checked_next_multiple_of(align)
        .expect("align_up overflow")
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self.pos.checked_add(n).ok_or(FormatError::Truncated)?;
        if end > self.data.len() {
            return Err(FormatError::Truncated);
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, FormatError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, FormatError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, FormatError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, FormatError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_engw_tensors_and_alignment() {
        let header = EngwHeader {
            model_kind: ModelKind::Bert,
            config: EncoderConfig {
                hidden_size: 384,
                num_heads: 12,
                intermediate_size: 1536,
                norm: NormKind::LayerNorm { eps: 1e-12 },
                activation: Activation::Gelu,
            },
            num_layers: 0,
            flags: 0,
        };
        let mut w = EngwWriter::new(header);
        w.add_f32("bias", vec![4], &[1.0, -2.5, 3.25, 0.0]);
        let qp = QuantParams {
            scale: 0.015,
            zero_point: 128,
        };
        w.add_u8("weight", vec![2, 4], &[1, 2, 3, 4, 5, 6, 7, 8], Some(qp));
        w.add_i32("col_sums", vec![2], &[10, 26]);
        let bytes = w.finish();

        let r = EngwReader::parse(&bytes).expect("parse engw");
        assert_eq!(r.header(), header);
        assert_eq!(r.tensor_count(), 3);
        assert_eq!(r.info("weight").unwrap().offset % DATA_ALIGN, 0);
        assert_eq!(r.get_f32("bias").unwrap(), vec![1.0, -2.5, 3.25, 0.0]);
        let (u8_data, got_qp) = r.get_u8("weight").unwrap();
        assert_eq!(u8_data, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(got_qp, Some(qp));
        assert_eq!(r.get_i32("col_sums").unwrap(), vec![10, 26]);
    }

    #[test]
    fn rejects_corrupt_truncated_or_oom_engw() {
        assert!(matches!(
            EngwReader::parse(b"NOPE0000"),
            Err(FormatError::BadMagic)
        ));
        assert!(matches!(
            EngwReader::parse(b"ENGW\x02\x00\x00\x00"),
            Err(FormatError::UnsupportedVersion(2))
        ));
        assert!(matches!(
            EngwReader::parse(b"ENGW\x01\x00\x00\x00"),
            Err(FormatError::Truncated)
        ));

        // Crafted header claiming u32::MAX layers with 0 tensors must be rejected.
        let mut bad = Vec::new();
        bad.extend_from_slice(ENGW_MAGIC);
        bad.extend_from_slice(&ENGW_VERSION.to_le_bytes());
        bad.extend_from_slice(&[0, 0, 0, 0]); // kind, norm, act, flags
        bad.extend_from_slice(&384u32.to_le_bytes());
        bad.extend_from_slice(&12u32.to_le_bytes());
        bad.extend_from_slice(&1536u32.to_le_bytes());
        bad.extend_from_slice(&u32::MAX.to_le_bytes()); // num_layers
        bad.extend_from_slice(&1e-12f32.to_le_bytes());
        bad.extend_from_slice(&0u32.to_le_bytes()); // tensor_count
        assert!(matches!(
            EngwReader::parse(&bad),
            Err(FormatError::InvalidHeader(_))
        ));
    }
}
