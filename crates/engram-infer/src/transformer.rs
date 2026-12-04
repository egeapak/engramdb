//! Minimal reusable Transformer encoder built solely on [`crate::kernels`].
//!
//! Designed to cover the shared backbone across EngramDB's models (MiniLM,
//! JinaBERT reranker, DeBERTa-v3 NLI, T5 encoder) with pluggable norm,
//! activation, optional attention bias (ALiBi / relative position), fp32 or
//! dynamically quantized uint8 weights & embedding tables, and `.engw`
//! serialization.

use crate::format::{DType, EngwHeader, EngwReader, EngwWriter, FormatError, ModelKind};
use crate::kernels::{
    add_in_place, add_layer_norm, add_rms_norm, attention_scratch_len_parallel,
    dynamic_quant_params, layer_norm_in_place, linear_f32, linear_u8, linear_u8_prequant_rows,
    mean_pool_l2, multi_head_attention, quantize_activations_i16, quantize_u8, rms_norm_in_place,
    Epilogue, PackedU8, QuantParams,
};
use std::sync::OnceLock;

/// Quantizes each sequence of a batch on its own (`bounds` are the row
/// offsets of the sequences, `0` first and `m` last), so every row gets the
/// parameters its sequence gets alone. Fills `scratch.qa`, `scratch.row_sums`
/// and one `scratch.qps` entry per row.
fn quantize_segments(x: &[f32], bounds: &[usize], k: usize, scratch: &mut LinearScratch) {
    let m = *bounds.last().unwrap_or(&0);
    if scratch.qa.len() < m * k {
        scratch.qa.resize(m * k, 0);
    }
    if scratch.row_sums.len() < m {
        scratch.row_sums.resize(m, 0);
    }
    scratch.qps.clear();
    for w in bounds.windows(2) {
        let (r0, r1) = (w[0], w[1]);
        let qp = quantize_activations_i16(
            &x[r0 * k..r1 * k],
            r1 - r0,
            k,
            &mut scratch.qa[r0 * k..r1 * k],
            &mut scratch.row_sums[r0..r1],
        );
        scratch.qps.extend(std::iter::repeat_n(qp, r1 - r0));
    }
}

/// The packed copy of a `u8` layer's weights, packing it on first use, when
/// the CPU runs the packed kernel.
fn packed_for<'a>(
    cell: &'a OnceLock<PackedU8>,
    weight_nt: &[u8],
    k: usize,
    n: usize,
) -> Option<&'a PackedU8> {
    PackedU8::supported(k).then(|| cell.get_or_init(|| PackedU8::pack(weight_nt, k, n)))
}

/// Normalization variant used by a transformer block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormKind {
    LayerNorm { eps: f32 },
    RmsNorm { eps: f32 },
}

/// Feed-forward activation variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    Relu,
}

impl Activation {
    fn as_epilogue(self) -> Epilogue {
        match self {
            Self::Gelu => Epilogue::Gelu,
            Self::Relu => Epilogue::Relu,
        }
    }
}

/// Structural configuration of an encoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub norm: NormKind,
    pub activation: Activation,
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
}

/// Normalization weights (`beta` is empty for RMSNorm).
#[derive(Debug, Clone)]
pub struct NormWeights {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

/// An embedding lookup table `[rows, dim]`, either fp32 or uint8 (dequantized
/// per looked-up row to save 4x RAM).
#[derive(Debug, Clone)]
pub enum EmbeddingTable {
    F32 {
        dim: usize,
        data: Vec<f32>,
    },
    U8 {
        dim: usize,
        data: Vec<u8>,
        qp: QuantParams,
    },
}

impl EmbeddingTable {
    pub fn new_f32(dim: usize, data: Vec<f32>) -> Self {
        assert!(dim > 0 && data.len().is_multiple_of(dim) && !data.is_empty());
        Self::F32 { dim, data }
    }

    pub fn new_u8(dim: usize, data: Vec<u8>, qp: QuantParams) -> Self {
        assert!(dim > 0 && data.len().is_multiple_of(dim) && !data.is_empty());
        Self::U8 { dim, data, qp }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::F32 { dim, .. } | Self::U8 { dim, .. } => *dim,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { dim, data } => data.len() / dim,
            Self::U8 { dim, data, .. } => data.len() / dim,
        }
    }

    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::U8 { data, .. } => data.len(),
        }
    }

    /// Quantizes an fp32 embedding table to uint8 (4x smaller).
    pub fn quantize_u8(&self) -> Self {
        match self {
            Self::U8 { .. } => self.clone(),
            Self::F32 { dim, data } => {
                let qp = dynamic_quant_params(data);
                let mut q = vec![0u8; data.len()];
                // Quantize row-by-row so `quantize_u8`'s internal i32 sum never overflows
                // on large vocabularies (e.g. 30k-128k tokens).
                for (src, dst) in data.chunks_exact(*dim).zip(q.chunks_exact_mut(*dim)) {
                    let _ = quantize_u8(src, qp, dst);
                }
                Self::U8 {
                    dim: *dim,
                    data: q,
                    qp,
                }
            }
        }
    }

    /// Dequantizes an embedding table to fp32 (or clones if already fp32).
    pub fn to_f32(&self) -> Self {
        match self {
            Self::F32 { .. } => self.clone(),
            Self::U8 { dim, data, qp } => {
                let zp = i32::from(qp.zero_point);
                let scale = qp.scale;
                let out = data
                    .iter()
                    .map(|&q| ((i32::from(q) - zp) as f32) * scale)
                    .collect();
                Self::F32 {
                    dim: *dim,
                    data: out,
                }
            }
        }
    }

    /// Truncates the table to its first `keep_rows` rows (`1 <= keep_rows <= rows()`).
    pub fn truncate_rows(&mut self, keep_rows: usize) {
        assert!(
            keep_rows >= 1 && keep_rows <= self.rows(),
            "truncate_rows({keep_rows}) out of range 1..={}",
            self.rows()
        );
        match self {
            Self::F32 { dim, data } => data.truncate(keep_rows * *dim),
            Self::U8 { dim, data, .. } => data.truncate(keep_rows * *dim),
        }
    }

    /// Copies row `idx` into `dst` (dequantizing on the fly if `U8`).
    pub fn write_row(&self, idx: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { dim, data } => {
                debug_assert_eq!(dst.len(), *dim);
                dst.copy_from_slice(&data[idx * dim..(idx + 1) * dim]);
            }
            Self::U8 { dim, data, qp } => {
                assert_eq!(dst.len(), *dim);
                let zp = i32::from(qp.zero_point);
                let scale = qp.scale;
                for (o, &q) in dst.iter_mut().zip(&data[idx * dim..(idx + 1) * dim]) {
                    *o = ((i32::from(q) - zp) as f32) * scale;
                }
            }
        }
    }

    /// Adds row `idx` into `dst` (dequantizing on the fly if `U8`).
    pub fn add_row(&self, idx: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { dim, data } => {
                assert_eq!(dst.len(), *dim);
                add_in_place(dst, &data[idx * dim..(idx + 1) * dim]);
            }
            Self::U8 { dim, data, qp } => {
                assert_eq!(dst.len(), *dim);
                let zp = i32::from(qp.zero_point);
                let scale = qp.scale;
                for (o, &q) in dst.iter_mut().zip(&data[idx * dim..(idx + 1) * dim]) {
                    *o += ((i32::from(q) - zp) as f32) * scale;
                }
            }
        }
    }

    fn write_engw(&self, w: &mut EngwWriter, name: &str) {
        match self {
            Self::F32 { dim, data } => {
                w.add_f32(name, vec![data.len() / dim, *dim], data);
            }
            Self::U8 { dim, data, qp } => {
                w.add_u8(name, vec![data.len() / dim, *dim], data, Some(*qp));
            }
        }
    }

    fn read_engw(r: &EngwReader<'_>, name: &str, expected_dim: usize) -> Result<Self, FormatError> {
        let info = r
            .info(name)
            .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
        if info.dims.len() != 2 || info.dims[0] == 0 || info.dims[1] != expected_dim {
            return Err(FormatError::InvalidTensor {
                name: name.to_string(),
                reason: format!("expected [rows>0, {expected_dim}], got {:?}", info.dims),
            });
        }
        match info.dtype {
            DType::F32 => Ok(Self::F32 {
                dim: expected_dim,
                data: r.get_f32(name)?,
            }),
            DType::U8 => {
                let (bytes, qp) = r.get_u8(name)?;
                let qp = qp.ok_or_else(|| FormatError::InvalidTensor {
                    name: name.to_string(),
                    reason: "u8 embedding table missing QuantParams".into(),
                })?;
                Ok(Self::U8 {
                    dim: expected_dim,
                    data: bytes.to_vec(),
                    qp,
                })
            }
            other => Err(FormatError::InvalidTensor {
                name: name.to_string(),
                reason: format!("unsupported embedding table dtype {other:?}"),
            }),
        }
    }
}

/// A linear projection `y = x @ W^T + b` stored in `[out_features, in_features]`
/// layout, either in fp32 or trimmed dynamically quantized uint8.
#[derive(Debug, Clone)]
pub enum Linear {
    F32 {
        in_features: usize,
        out_features: usize,
        weight_nt: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
    U8 {
        in_features: usize,
        out_features: usize,
        weight_nt: Vec<u8>,
        qp: QuantParams,
        col_sums: Vec<i32>,
        bias: Option<Vec<f32>>,
        /// `weight_nt` packed for the `u8 × i8` dot-product kernel, built on
        /// the first forward pass when the CPU runs that kernel.
        packed: OnceLock<PackedU8>,
    },
}

impl Linear {
    pub fn new_f32(
        in_features: usize,
        out_features: usize,
        weight_nt: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(weight_nt.len(), out_features * in_features);
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_features);
        }
        Self::F32 {
            in_features,
            out_features,
            weight_nt,
            bias,
        }
    }

    pub fn new_u8(
        in_features: usize,
        out_features: usize,
        weight_nt: Vec<u8>,
        qp: QuantParams,
        col_sums: Vec<i32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(weight_nt.len(), out_features * in_features);
        assert_eq!(col_sums.len(), out_features);
        assert!(
            in_features <= crate::kernels::MAX_U8_DOT_K,
            "u8 linear in_features {in_features} exceeds MAX_U8_DOT_K ({})",
            crate::kernels::MAX_U8_DOT_K
        );
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_features);
        }
        Self::U8 {
            in_features,
            out_features,
            weight_nt,
            qp,
            col_sums,
            bias,
            packed: OnceLock::new(),
        }
    }

    /// Quantizes an fp32 linear layer into uint8 with precomputed column sums
    /// (4x smaller weight footprint).
    pub fn quantize_u8(&self) -> Self {
        match self {
            Self::U8 { .. } => self.clone(),
            Self::F32 {
                in_features,
                out_features,
                weight_nt,
                bias,
            } => {
                let k = *in_features;
                let n = *out_features;
                let qp = dynamic_quant_params(weight_nt);
                let mut q = vec![0u8; n * k];
                let mut col_sums = vec![0i32; n];
                for c in 0..n {
                    col_sums[c] = quantize_u8(
                        &weight_nt[c * k..(c + 1) * k],
                        qp,
                        &mut q[c * k..(c + 1) * k],
                    );
                }
                Self::U8 {
                    in_features: k,
                    out_features: n,
                    weight_nt: q,
                    qp,
                    col_sums,
                    bias: bias.clone(),
                    packed: OnceLock::new(),
                }
            }
        }
    }

    /// Dequantizes this linear layer into fp32 `(weight_nt, bias)` where
    /// `weight_nt` has shape `[out_features, in_features]`.
    pub fn to_f32_weights(&self) -> (Vec<f32>, Option<Vec<f32>>) {
        match self {
            Self::F32 {
                weight_nt, bias, ..
            } => (weight_nt.clone(), bias.clone()),
            Self::U8 {
                weight_nt,
                qp,
                bias,
                ..
            } => {
                let zp = i32::from(qp.zero_point);
                let scale = qp.scale;
                let w = weight_nt
                    .iter()
                    .map(|&q| ((i32::from(q) - zp) as f32) * scale)
                    .collect();
                (w, bias.clone())
            }
        }
    }

    /// Converts this linear layer to fp32 (or clones if already fp32).
    pub fn to_f32(&self) -> Self {
        let (w, b) = self.to_f32_weights();
        Self::new_f32(self.in_features(), self.out_features(), w, b)
    }

    /// Selects a subset of output rows `row_indices` (producing `[row_indices.len(), in_features]`),
    /// preserving `F32` or `U8` representation.
    pub fn select_rows(&self, row_indices: &[usize]) -> Self {
        assert!(!row_indices.is_empty(), "select_rows requires >= 1 row");
        let k = self.in_features();
        let n = self.out_features();
        let new_n = row_indices.len();
        match self {
            Self::F32 {
                weight_nt, bias, ..
            } => {
                let mut w = Vec::with_capacity(new_n * k);
                for &r in row_indices {
                    assert!(r < n, "row index {r} out of range 0..{n}");
                    w.extend_from_slice(&weight_nt[r * k..(r + 1) * k]);
                }
                let b = bias
                    .as_ref()
                    .map(|bv| row_indices.iter().map(|&r| bv[r]).collect());
                Self::new_f32(k, new_n, w, b)
            }
            Self::U8 {
                weight_nt,
                qp,
                col_sums,
                bias,
                ..
            } => {
                let mut w = Vec::with_capacity(new_n * k);
                let mut cs = Vec::with_capacity(new_n);
                for &r in row_indices {
                    assert!(r < n, "row index {r} out of range 0..{n}");
                    w.extend_from_slice(&weight_nt[r * k..(r + 1) * k]);
                    cs.push(col_sums[r]);
                }
                let b = bias
                    .as_ref()
                    .map(|bv| row_indices.iter().map(|&r| bv[r]).collect());
                Self::new_u8(k, new_n, w, *qp, cs, b)
            }
        }
    }

    /// Selects a subset of input columns `col_indices` (producing `[out_features, col_indices.len()]`),
    /// preserving `F32` or `U8` representation and recomputing `col_sums` for `U8`.
    pub fn select_cols(&self, col_indices: &[usize]) -> Self {
        assert!(!col_indices.is_empty(), "select_cols requires >= 1 col");
        let k = self.in_features();
        let n = self.out_features();
        let new_k = col_indices.len();
        for &c in col_indices {
            assert!(c < k, "col index {c} out of range 0..{k}");
        }
        match self {
            Self::F32 {
                weight_nt, bias, ..
            } => {
                let mut w = Vec::with_capacity(n * new_k);
                for r in 0..n {
                    let row = &weight_nt[r * k..(r + 1) * k];
                    for &c in col_indices {
                        w.push(row[c]);
                    }
                }
                Self::new_f32(new_k, n, w, bias.clone())
            }
            Self::U8 {
                weight_nt,
                qp,
                bias,
                ..
            } => {
                let mut w = Vec::with_capacity(n * new_k);
                let mut cs = Vec::with_capacity(n);
                for r in 0..n {
                    let row = &weight_nt[r * k..(r + 1) * k];
                    let mut sum = 0i32;
                    for &c in col_indices {
                        let q = row[c];
                        w.push(q);
                        sum += i32::from(q);
                    }
                    cs.push(sum);
                }
                Self::new_u8(new_k, n, w, *qp, cs, bias.clone())
            }
        }
    }

    pub fn is_u8(&self) -> bool {
        matches!(self, Self::U8 { .. })
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::F32 { in_features, .. } | Self::U8 { in_features, .. } => *in_features,
        }
    }

    pub fn out_features(&self) -> usize {
        match self {
            Self::F32 { out_features, .. } | Self::U8 { out_features, .. } => *out_features,
        }
    }

    /// Approximate weight storage in bytes.
    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::F32 { weight_nt, .. } => weight_nt.len() * std::mem::size_of::<f32>(),
            Self::U8 { weight_nt, .. } => weight_nt.len(),
        }
    }

    /// [`Self::forward`] over a batch of sequences stacked by rows, `bounds`
    /// their row offsets (`0` first, `m` last). Each sequence is quantized on
    /// its own, so its rows come out as they do alone.
    pub fn forward_segments(
        &self,
        x: &[f32],
        bounds: &[usize],
        epilogue: Epilogue,
        scratch: &mut LinearScratch,
        out: &mut [f32],
    ) {
        let m = *bounds.last().unwrap_or(&0);
        if bounds.len() <= 2 || !self.is_u8() {
            return self.forward(x, m, epilogue, scratch, out);
        }
        quantize_segments(x, bounds, self.in_features(), scratch);
        let qps = std::mem::take(&mut scratch.qps);
        self.forward_prequant_u8(
            &scratch.qa[..m * self.in_features()],
            &scratch.row_sums[..m],
            &qps,
            m,
            epilogue,
            out,
        );
        scratch.qps = qps;
    }

    pub fn forward(
        &self,
        x: &[f32],
        m: usize,
        epilogue: Epilogue,
        scratch: &mut LinearScratch,
        out: &mut [f32],
    ) {
        match self {
            Self::F32 {
                in_features,
                out_features,
                weight_nt,
                bias,
            } => linear_f32(
                x,
                weight_nt,
                bias.as_deref(),
                m,
                *in_features,
                *out_features,
                epilogue,
                out,
            ),
            Self::U8 {
                in_features,
                out_features,
                weight_nt,
                qp,
                col_sums,
                bias,
                packed,
            } => {
                let packed = packed_for(packed, weight_nt, *in_features, *out_features);
                let need_qa = m * *in_features;
                if scratch.qa.len() < need_qa {
                    scratch.qa.resize(need_qa, 0);
                }
                if scratch.row_sums.len() < m {
                    scratch.row_sums.resize(m, 0);
                }
                linear_u8(
                    x,
                    weight_nt,
                    *qp,
                    col_sums,
                    bias.as_deref(),
                    m,
                    *in_features,
                    *out_features,
                    epilogue,
                    packed,
                    &mut scratch.qa,
                    &mut scratch.row_sums,
                    out,
                );
            }
        }
    }

    fn forward_prequant_u8(
        &self,
        qa_i16: &[i16],
        row_sums: &[i32],
        a_qp: &[QuantParams],
        m: usize,
        epilogue: Epilogue,
        out: &mut [f32],
    ) {
        let Self::U8 {
            in_features,
            out_features,
            weight_nt,
            qp,
            col_sums,
            bias,
            packed,
        } = self
        else {
            unreachable!("forward_prequant_u8 called on non-U8 linear");
        };
        let packed = packed_for(packed, weight_nt, *in_features, *out_features);
        linear_u8_prequant_rows(
            qa_i16,
            row_sums,
            a_qp,
            weight_nt,
            *qp,
            col_sums,
            bias.as_deref(),
            m,
            *in_features,
            *out_features,
            epilogue,
            packed,
            out,
        );
    }

    pub(crate) fn write_engw(&self, w: &mut EngwWriter, prefix: &str) {
        match self {
            Self::F32 {
                in_features,
                out_features,
                weight_nt,
                bias,
            } => {
                w.add_f32(
                    format!("{prefix}.weight"),
                    vec![*out_features, *in_features],
                    weight_nt,
                );
                if let Some(b) = bias {
                    w.add_f32(format!("{prefix}.bias"), vec![*out_features], b);
                }
            }
            Self::U8 {
                in_features,
                out_features,
                weight_nt,
                qp,
                col_sums,
                bias,
                ..
            } => {
                w.add_u8(
                    format!("{prefix}.weight"),
                    vec![*out_features, *in_features],
                    weight_nt,
                    Some(*qp),
                );
                w.add_i32(format!("{prefix}.col_sums"), vec![*out_features], col_sums);
                if let Some(b) = bias {
                    w.add_f32(format!("{prefix}.bias"), vec![*out_features], b);
                }
            }
        }
    }

    pub(crate) fn read_engw(
        r: &EngwReader<'_>,
        prefix: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<Self, FormatError> {
        let wname = format!("{prefix}.weight");
        let info = r
            .info(&wname)
            .ok_or_else(|| FormatError::MissingTensor(wname.clone()))?;
        if info.dims != [expected_out, expected_in] {
            return Err(FormatError::InvalidTensor {
                name: wname,
                reason: format!(
                    "expected shape [{expected_out}, {expected_in}], got {:?}",
                    info.dims
                ),
            });
        }
        let bname = format!("{prefix}.bias");
        let bias = if r.info(&bname).is_some() {
            let b = r.get_f32(&bname)?;
            if b.len() != expected_out {
                return Err(FormatError::InvalidTensor {
                    name: bname,
                    reason: format!("expected bias len {expected_out}, got {}", b.len()),
                });
            }
            Some(b)
        } else {
            None
        };
        match info.dtype {
            DType::F32 => Ok(Self::F32 {
                in_features: expected_in,
                out_features: expected_out,
                weight_nt: r.get_f32(&wname)?,
                bias,
            }),
            DType::U8 => {
                if expected_in > crate::kernels::MAX_U8_DOT_K {
                    return Err(FormatError::InvalidTensor {
                        name: wname,
                        reason: format!(
                            "u8 linear in_features {expected_in} exceeds MAX_U8_DOT_K ({})",
                            crate::kernels::MAX_U8_DOT_K
                        ),
                    });
                }
                let (bytes, qp) = r.get_u8(&wname)?;
                let qp = qp.ok_or_else(|| FormatError::InvalidTensor {
                    name: wname,
                    reason: "u8 linear weight missing QuantParams".into(),
                })?;
                let cs_name = format!("{prefix}.col_sums");
                let col_sums = r.get_i32(&cs_name)?;
                if col_sums.len() != expected_out {
                    return Err(FormatError::InvalidTensor {
                        name: cs_name,
                        reason: format!(
                            "expected col_sums len {expected_out}, got {}",
                            col_sums.len()
                        ),
                    });
                }
                let max_col_sum = (expected_in as i64) * 255;
                if col_sums
                    .iter()
                    .any(|&s| i64::from(s) < 0 || i64::from(s) > max_col_sum)
                {
                    return Err(FormatError::InvalidTensor {
                        name: cs_name,
                        reason: format!("col_sums out of valid range [0, {max_col_sum}]"),
                    });
                }
                Ok(Self::U8 {
                    in_features: expected_in,
                    out_features: expected_out,
                    weight_nt: bytes.to_vec(),
                    qp,
                    col_sums,
                    bias,
                    packed: OnceLock::new(),
                })
            }
            other => Err(FormatError::InvalidTensor {
                name: wname,
                reason: format!("unsupported linear weight dtype {other:?}"),
            }),
        }
    }
}

/// One Post-LN Transformer encoder layer.
#[derive(Debug, Clone)]
pub struct EncoderLayer {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub attn_out: Linear,
    pub attn_norm: NormWeights,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
    pub ffn_norm: NormWeights,
}

impl EncoderLayer {
    /// Converts all 6 linear projections in this layer to uint8.
    pub fn quantize_u8(&self) -> Self {
        Self {
            query: self.query.quantize_u8(),
            key: self.key.quantize_u8(),
            value: self.value.quantize_u8(),
            attn_out: self.attn_out.quantize_u8(),
            attn_norm: self.attn_norm.clone(),
            ffn_up: self.ffn_up.quantize_u8(),
            ffn_down: self.ffn_down.quantize_u8(),
            ffn_norm: self.ffn_norm.clone(),
        }
    }

    /// Converts all 6 linear projections in this layer to fp32.
    pub fn to_f32(&self) -> Self {
        Self {
            query: self.query.to_f32(),
            key: self.key.to_f32(),
            value: self.value.to_f32(),
            attn_out: self.attn_out.to_f32(),
            attn_norm: self.attn_norm.clone(),
            ffn_up: self.ffn_up.to_f32(),
            ffn_down: self.ffn_down.to_f32(),
            ffn_norm: self.ffn_norm.clone(),
        }
    }

    pub fn weight_bytes(&self) -> usize {
        self.query.weight_bytes()
            + self.key.weight_bytes()
            + self.value.weight_bytes()
            + self.attn_out.weight_bytes()
            + self.ffn_up.weight_bytes()
            + self.ffn_down.weight_bytes()
    }
}

/// Scratch buffers used solely by quantized linear projections.
#[derive(Debug, Default)]
pub struct LinearScratch {
    qa: Vec<i16>,
    row_sums: Vec<i32>,
    qps: Vec<QuantParams>,
}

/// Reusable scratch buffers for a forward pass (zero per-layer allocations).
#[derive(Debug, Default)]
pub struct Workspace {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    tmp: Vec<f32>,
    x2: Vec<f32>,
    inter: Vec<f32>,
    attn_scratch: Vec<f32>,
    pub(crate) linear: LinearScratch,
}

impl Workspace {
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        seq: usize,
        max_seq: usize,
        hidden: usize,
        attn_dim: usize,
        heads: usize,
        head_dim: usize,
        intermediate: usize,
    ) {
        let mh = seq * hidden;
        let ma = seq * attn_dim;
        let mi = seq * intermediate;
        self.q.resize(ma, 0.0);
        self.k.resize(ma, 0.0);
        self.v.resize(ma, 0.0);
        self.ctx.resize(ma, 0.0);
        self.tmp.resize(mh, 0.0);
        self.x2.resize(mh, 0.0);
        self.inter.resize(mi, 0.0);
        self.attn_scratch.resize(
            attention_scratch_len_parallel(max_seq, heads, head_dim),
            0.0,
        );
        self.linear
            .qa
            .resize(seq * hidden.max(attn_dim).max(intermediate), 0);
        self.linear.row_sums.resize(seq, 0);
    }
}

/// A standalone, trimmed Transformer encoder (e.g., MiniLM / JinaBERT backbone).
#[derive(Debug, Clone)]
pub struct Encoder {
    pub config: EncoderConfig,
    /// `[vocab_size, hidden_size]`
    pub word_embeddings: EmbeddingTable,
    /// Optional `[max_pos, hidden_size]` absolute position embeddings.
    pub position_embeddings: Option<EmbeddingTable>,
    /// Optional `[type_vocab_size, hidden_size]` segment embeddings (BERT).
    pub token_type_embeddings: Option<EmbeddingTable>,
    /// Optional embedding normalization (BERT).
    pub emb_norm: Option<NormWeights>,
    pub layers: Vec<EncoderLayer>,
}

impl Encoder {
    /// Effective attention projection width (`num_heads * head_dim`), which may
    /// be smaller than `config.hidden_size` after [`Self::trim_heads`].
    pub fn attn_dim(&self) -> usize {
        self.layers
            .first()
            .map_or(self.config.hidden_size, |l| l.query.out_features())
    }

    /// Effective per-head dimension derived from actual layer projections.
    pub fn head_dim(&self) -> usize {
        self.attn_dim() / self.config.num_heads
    }

    /// Trims the encoder to its first `keep_layers` layers (e.g. L12 -> L6).
    pub fn trim_layers(&mut self, keep_layers: usize) {
        self.layers.truncate(keep_layers);
    }

    /// Selects an explicit ordered subset of layers by index (e.g. `&[0, 2, 4, 6, 8, 11]`
    /// for strided layer pruning).
    pub fn keep_layers(&mut self, indices: &[usize]) {
        assert!(!indices.is_empty(), "keep_layers requires >= 1 layer index");
        let n = self.layers.len();
        for &idx in indices {
            assert!(idx < n, "layer index {idx} out of range 0..{n}");
        }
        let selected: Vec<EncoderLayer> = indices.iter().map(|&i| self.layers[i].clone()).collect();
        self.layers = selected;
    }

    /// Prunes each layer's self-attention to the top `keep_heads` heads ranked by
    /// combined Q/K/V/O L2 weight magnitude, preserving `hidden_size` and `head_dim`.
    pub fn trim_heads(&mut self, keep_heads: usize) {
        let cur_heads = self.config.num_heads;
        assert!(
            keep_heads >= 1 && keep_heads <= cur_heads,
            "trim_heads({keep_heads}) out of range 1..={cur_heads}"
        );
        if keep_heads == cur_heads {
            return;
        }
        for layer in &mut self.layers {
            let attn_dim = layer.query.out_features();
            assert!(
                attn_dim.is_multiple_of(cur_heads),
                "attn_dim {attn_dim} not divisible by num_heads {cur_heads}"
            );
            let head_dim = attn_dim / cur_heads;
            let (qw, _) = layer.query.to_f32_weights();
            let (kw, _) = layer.key.to_f32_weights();
            let (vw, _) = layer.value.to_f32_weights();
            let (ow, _) = layer.attn_out.to_f32_weights();
            let h = self.config.hidden_size;

            // Score each head h_idx by (||Q_h||_2 + ||K_h||_2 + ||V_h||_2) * ||O_h||_2.
            let mut scores: Vec<(usize, f64)> = (0..cur_heads)
                .map(|hi| {
                    let r0 = hi * head_dim;
                    let r1 = r0 + head_dim;
                    let q_n = l2_norm_sq(&qw[r0 * h..r1 * h]).sqrt();
                    let k_n = l2_norm_sq(&kw[r0 * h..r1 * h]).sqrt();
                    let v_n = l2_norm_sq(&vw[r0 * h..r1 * h]).sqrt();
                    let mut o_sq = 0.0f64;
                    for out_r in 0..h {
                        let row = &ow[out_r * attn_dim..(out_r + 1) * attn_dim];
                        o_sq += l2_norm_sq(&row[r0..r1]);
                    }
                    (hi, (q_n + k_n + v_n) * o_sq.sqrt())
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut kept_heads: Vec<usize> = scores
                .into_iter()
                .take(keep_heads)
                .map(|(hi, _)| hi)
                .collect();
            kept_heads.sort_unstable();

            let mut row_idx = Vec::with_capacity(keep_heads * head_dim);
            for hi in kept_heads {
                row_idx.extend(hi * head_dim..(hi + 1) * head_dim);
            }
            layer.query = layer.query.select_rows(&row_idx);
            layer.key = layer.key.select_rows(&row_idx);
            layer.value = layer.value.select_rows(&row_idx);
            layer.attn_out = layer.attn_out.select_cols(&row_idx);
        }
        self.config.num_heads = keep_heads;
    }

    /// Prunes each layer's FFN intermediate width to the top `keep_inter` neurons
    /// ranked by `||ffn_up[j, :]||_2 * ||ffn_down[:, j]||_2`.
    pub fn trim_intermediate(&mut self, keep_inter: usize) {
        let cur_inter = self.config.intermediate_size;
        assert!(
            keep_inter >= 1 && keep_inter <= cur_inter,
            "trim_intermediate({keep_inter}) out of range 1..={cur_inter}"
        );
        if keep_inter == cur_inter {
            return;
        }
        let h = self.config.hidden_size;
        for layer in &mut self.layers {
            let (up_w, _) = layer.ffn_up.to_f32_weights();
            let (dn_w, _) = layer.ffn_down.to_f32_weights();
            let mut dn_col_sq = vec![0.0f64; cur_inter];
            for r in 0..h {
                let row = &dn_w[r * cur_inter..(r + 1) * cur_inter];
                for (j, &v) in row.iter().enumerate() {
                    let vf = f64::from(v);
                    dn_col_sq[j] += vf * vf;
                }
            }
            let mut scores: Vec<(usize, f64)> = (0..cur_inter)
                .map(|j| {
                    let up_n = l2_norm_sq(&up_w[j * h..(j + 1) * h]).sqrt();
                    (j, up_n * dn_col_sq[j].sqrt())
                })
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut kept: Vec<usize> = scores
                .into_iter()
                .take(keep_inter)
                .map(|(j, _)| j)
                .collect();
            kept.sort_unstable();

            layer.ffn_up = layer.ffn_up.select_rows(&kept);
            layer.ffn_down = layer.ffn_down.select_cols(&kept);
        }
        self.config.intermediate_size = keep_inter;
    }

    /// Truncates `position_embeddings` (if present) to at most `max_pos` rows.
    pub fn trim_max_positions(&mut self, max_pos: usize) {
        if let Some(pos) = &mut self.position_embeddings {
            let keep = max_pos.min(pos.rows());
            pos.truncate_rows(keep);
        }
    }

    /// Truncates `word_embeddings` to at most `max_vocab` rows.
    pub fn trim_vocab(&mut self, max_vocab: usize) {
        let keep = max_vocab.min(self.word_embeddings.rows());
        self.word_embeddings.truncate_rows(keep);
    }

    /// Quantizes all encoder layers and embedding tables to uint8.
    pub fn quantize_u8(&self) -> Self {
        Self {
            config: self.config,
            word_embeddings: self.word_embeddings.quantize_u8(),
            position_embeddings: self
                .position_embeddings
                .as_ref()
                .map(EmbeddingTable::quantize_u8),
            token_type_embeddings: self
                .token_type_embeddings
                .as_ref()
                .map(EmbeddingTable::quantize_u8),
            emb_norm: self.emb_norm.clone(),
            layers: self.layers.iter().map(EncoderLayer::quantize_u8).collect(),
        }
    }

    /// Converts all encoder layers and embedding tables to fp32.
    pub fn to_f32(&self) -> Self {
        Self {
            config: self.config,
            word_embeddings: self.word_embeddings.to_f32(),
            position_embeddings: self
                .position_embeddings
                .as_ref()
                .map(EmbeddingTable::to_f32),
            token_type_embeddings: self
                .token_type_embeddings
                .as_ref()
                .map(EmbeddingTable::to_f32),
            emb_norm: self.emb_norm.clone(),
            layers: self.layers.iter().map(EncoderLayer::to_f32).collect(),
        }
    }

    /// Total linear weight bytes across all layers.
    pub fn layer_weight_bytes(&self) -> usize {
        self.layers.iter().map(EncoderLayer::weight_bytes).sum()
    }

    /// Serializes this encoder into the offline `.engw` binary format.
    pub fn to_engw(&self, model_kind: ModelKind) -> Vec<u8> {
        let header = EngwHeader {
            model_kind,
            config: self.config,
            num_layers: self.layers.len(),
            flags: 0,
        };
        let mut w = EngwWriter::new(header);
        self.write_engw_tensors(&mut w);
        w.finish()
    }

    pub(crate) fn write_engw_tensors(&self, w: &mut EngwWriter) {
        self.word_embeddings.write_engw(w, "emb.word");
        if let Some(pos) = &self.position_embeddings {
            pos.write_engw(w, "emb.pos");
        }
        if let Some(tt) = &self.token_type_embeddings {
            tt.write_engw(w, "emb.type");
        }
        if let Some(norm) = &self.emb_norm {
            write_norm(w, "emb.norm", norm);
        }
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("l{i}");
            l.query.write_engw(w, &format!("{p}.q"));
            l.key.write_engw(w, &format!("{p}.k"));
            l.value.write_engw(w, &format!("{p}.v"));
            l.attn_out.write_engw(w, &format!("{p}.ao"));
            write_norm(w, &format!("{p}.an"), &l.attn_norm);
            l.ffn_up.write_engw(w, &format!("{p}.fu"));
            l.ffn_down.write_engw(w, &format!("{p}.fd"));
            write_norm(w, &format!("{p}.fn"), &l.ffn_norm);
        }
    }

    /// Loads an encoder from an offline `.engw` byte buffer.
    pub fn from_engw(bytes: &[u8]) -> Result<Self, FormatError> {
        let r = EngwReader::parse(bytes)?;
        Self::from_engw_reader(&r)
    }

    pub(crate) fn from_engw_reader(r: &EngwReader<'_>) -> Result<Self, FormatError> {
        let hdr = r.header();
        let cfg = hdr.config;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let word_embeddings = EmbeddingTable::read_engw(r, "emb.word", h)?;
        let position_embeddings = if r.info("emb.pos").is_some() {
            Some(EmbeddingTable::read_engw(r, "emb.pos", h)?)
        } else {
            None
        };
        let token_type_embeddings = if r.info("emb.type").is_some() {
            Some(EmbeddingTable::read_engw(r, "emb.type", h)?)
        } else {
            None
        };
        let emb_norm = if r.info("emb.norm.g").is_some() {
            Some(read_norm(r, "emb.norm", h, cfg.norm)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(hdr.num_layers);
        for i in 0..hdr.num_layers {
            let p = format!("l{i}");
            let q_name = format!("{p}.q.weight");
            let q_info = r
                .info(&q_name)
                .ok_or_else(|| FormatError::MissingTensor(q_name.clone()))?;
            if q_info.dims.len() != 2 || q_info.dims[1] != h {
                return Err(FormatError::InvalidTensor {
                    name: q_name,
                    reason: format!("expected [attn_dim, {h}], got {:?}", q_info.dims),
                });
            }
            let attn_dim = q_info.dims[0];
            if attn_dim == 0 || attn_dim > h || !attn_dim.is_multiple_of(cfg.num_heads) {
                return Err(FormatError::InvalidTensor {
                    name: q_name,
                    reason: format!(
                        "invalid attn_dim={attn_dim} for hidden={h}, num_heads={}",
                        cfg.num_heads
                    ),
                });
            }
            layers.push(EncoderLayer {
                query: Linear::read_engw(r, &format!("{p}.q"), h, attn_dim)?,
                key: Linear::read_engw(r, &format!("{p}.k"), h, attn_dim)?,
                value: Linear::read_engw(r, &format!("{p}.v"), h, attn_dim)?,
                attn_out: Linear::read_engw(r, &format!("{p}.ao"), attn_dim, h)?,
                attn_norm: read_norm(r, &format!("{p}.an"), h, cfg.norm)?,
                ffn_up: Linear::read_engw(r, &format!("{p}.fu"), h, inter)?,
                ffn_down: Linear::read_engw(r, &format!("{p}.fd"), inter, h)?,
                ffn_norm: read_norm(r, &format!("{p}.fn"), h, cfg.norm)?,
            });
        }

        Ok(Self {
            config: cfg,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            emb_norm,
            layers,
        })
    }

    /// Runs the encoder on `token_ids` (using segment 0 if `token_type_embeddings`
    /// is present) and returns `[seq_len, hidden_size]` token representations.
    pub fn forward(
        &self,
        token_ids: &[usize],
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> Vec<f32> {
        self.forward_with_types(token_ids, None, attn_bias, ws)
    }

    /// Runs the encoder with explicit optional `token_types` (segment IDs).
    pub fn forward_with_types(
        &self,
        token_ids: &[usize],
        token_types: Option<&[usize]>,
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> Vec<f32> {
        // Run the whole pass on a pool thread. Each split inside it is then
        // a local job the idle workers steal, instead of a job injected from
        // outside the pool, which costs this thread a sleep and a wake-up
        // per step (a pass has ~80 of them).
        self.in_pool(|| {
            self.forward_pass(token_ids, token_types, attn_bias, &[0, token_ids.len()], ws)
        })
    }

    /// Runs the encoder over a batch of sequences in one pass and returns
    /// their hidden rows stacked in order (`Σ len × hidden_size`). Each
    /// sequence's rows have the bits [`Self::forward`] gives it alone: it is
    /// quantized and attended on its own, only the multiplies are shared.
    pub fn forward_batch(&self, seqs: &[&[usize]], ws: &mut Workspace) -> Vec<f32> {
        let mut bounds = Vec::with_capacity(seqs.len() + 1);
        bounds.push(0);
        for s in seqs {
            bounds.push(bounds[bounds.len() - 1] + s.len());
        }
        let ids: Vec<usize> = seqs.iter().flat_map(|s| s.iter().copied()).collect();
        self.in_pool(|| self.forward_pass(&ids, None, None, &bounds, ws))
    }

    /// Runs `f` on a rayon pool thread. Each split inside it is then a local
    /// job the idle workers steal, instead of a job injected from outside
    /// the pool, which costs this thread a sleep and a wake-up per step (a
    /// pass has ~80 of them).
    fn in_pool(&self, f: impl FnOnce() -> Vec<f32> + Send) -> Vec<f32> {
        #[cfg(feature = "parallel")]
        if rayon::current_thread_index().is_none() && rayon::current_num_threads() > 1 {
            let mut out = Vec::new();
            rayon::scope(|_| out = f());
            return out;
        }
        f()
    }

    /// `bounds`: the row offsets of the sequences in `token_ids`, `0` first
    /// and `token_ids.len()` last. `attn_bias` needs a single sequence.
    fn forward_pass(
        &self,
        token_ids: &[usize],
        token_types: Option<&[usize]>,
        attn_bias: Option<&[f32]>,
        bounds: &[usize],
        ws: &mut Workspace,
    ) -> Vec<f32> {
        let seq = token_ids.len();
        assert!(
            bounds.len() >= 2 && bounds[0] == 0 && bounds[bounds.len() - 1] == seq,
            "bounds must run from 0 to the token count"
        );
        assert!(
            bounds.len() == 2 || attn_bias.is_none(),
            "attn_bias needs a single sequence"
        );
        let max_seq = bounds.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        // Position of each row within its own sequence.
        let positions: Vec<usize> = bounds.windows(2).flat_map(|w| 0..w[1] - w[0]).collect();
        let h = self.config.hidden_size;
        if seq == 0 {
            return Vec::new();
        }
        let vocab_size = self.word_embeddings.rows();
        for (pos, &tok) in token_ids.iter().enumerate() {
            assert!(
                tok < vocab_size,
                "token_id {tok} at position {pos} out of vocab range (0..{vocab_size})"
            );
        }
        if let Some(pos_emb) = &self.position_embeddings {
            let max_pos = pos_emb.rows();
            assert!(
                max_seq <= max_pos,
                "sequence length {max_seq} exceeds position_embeddings max_pos ({max_pos})"
            );
        }
        if let Some(tt_ids) = token_types {
            assert_eq!(tt_ids.len(), seq, "token_types length mismatch");
            if let Some(tt_emb) = &self.token_type_embeddings {
                let tt_rows = tt_emb.rows();
                for (pos, &tid) in tt_ids.iter().enumerate() {
                    assert!(
                        tid < tt_rows,
                        "token_type {tid} at position {pos} out of range (0..{tt_rows})"
                    );
                }
            }
        }

        let heads = self.config.num_heads;
        assert!(heads > 0, "num_heads must be >= 1");
        if self.layers.is_empty() {
            // 0-layer encoder: return normalized embeddings directly without
            // allocating layer scratch (also prevents OOM from crafted headers).
            let mut x = vec![0.0f32; seq * h];
            for (pos, &tok) in token_ids.iter().enumerate() {
                let dst = &mut x[pos * h..(pos + 1) * h];
                self.word_embeddings.write_row(tok, dst);
                if let Some(tt_emb) = &self.token_type_embeddings {
                    let tid = token_types.map_or(0, |t| t[pos]);
                    tt_emb.add_row(tid, dst);
                }
                if let Some(pos_emb) = &self.position_embeddings {
                    pos_emb.add_row(positions[pos], dst);
                }
            }
            if let Some(norm) = &self.emb_norm {
                apply_norm(&mut x, h, norm, self.config.norm);
            }
            return x;
        }
        let max_attn_dim = self
            .layers
            .iter()
            .map(|l| l.query.out_features())
            .max()
            .unwrap_or(h);
        let max_head_dim = max_attn_dim / heads;
        let inter = self.config.intermediate_size;

        ws.ensure(seq, max_seq, h, max_attn_dim, heads, max_head_dim, inter);
        let mut x = vec![0.0f32; seq * h];

        // Match BERT ONNX order: word + token_type, then position, then LayerNorm.
        for (pos, &tok) in token_ids.iter().enumerate() {
            let dst = &mut x[pos * h..(pos + 1) * h];
            self.word_embeddings.write_row(tok, dst);
            if let Some(tt_emb) = &self.token_type_embeddings {
                let tid = token_types.map_or(0, |t| t[pos]);
                tt_emb.add_row(tid, dst);
            }
            if let Some(pos_emb) = &self.position_embeddings {
                pos_emb.add_row(positions[pos], dst);
            }
        }
        if let Some(norm) = &self.emb_norm {
            apply_norm(&mut x, h, norm, self.config.norm);
        }

        let mh = seq * h;
        let mi = seq * inter;
        let ffn_epi = self.config.activation.as_epilogue();

        for layer in &self.layers {
            let attn_dim = layer.query.out_features();
            debug_assert!(attn_dim.is_multiple_of(heads));
            let head_dim = attn_dim / heads;
            let ma = seq * attn_dim;
            if layer.query.is_u8() && layer.key.is_u8() && layer.value.is_u8() {
                quantize_segments(&x, bounds, h, &mut ws.linear);
                let qa = &ws.linear.qa[..mh];
                let rsums = &ws.linear.row_sums[..seq];
                let a_qp = &ws.linear.qps[..];
                layer.query.forward_prequant_u8(
                    qa,
                    rsums,
                    a_qp,
                    seq,
                    Epilogue::None,
                    &mut ws.q[..ma],
                );
                layer.key.forward_prequant_u8(
                    qa,
                    rsums,
                    a_qp,
                    seq,
                    Epilogue::None,
                    &mut ws.k[..ma],
                );
                layer.value.forward_prequant_u8(
                    qa,
                    rsums,
                    a_qp,
                    seq,
                    Epilogue::None,
                    &mut ws.v[..ma],
                );
            } else {
                layer.query.forward_segments(
                    &x,
                    bounds,
                    Epilogue::None,
                    &mut ws.linear,
                    &mut ws.q[..ma],
                );
                layer.key.forward_segments(
                    &x,
                    bounds,
                    Epilogue::None,
                    &mut ws.linear,
                    &mut ws.k[..ma],
                );
                layer.value.forward_segments(
                    &x,
                    bounds,
                    Epilogue::None,
                    &mut ws.linear,
                    &mut ws.v[..ma],
                );
            }

            for w in bounds.windows(2) {
                let (a0, a1) = (w[0] * attn_dim, w[1] * attn_dim);
                multi_head_attention(
                    &ws.q[a0..a1],
                    &ws.k[a0..a1],
                    &ws.v[a0..a1],
                    w[1] - w[0],
                    heads,
                    head_dim,
                    attn_bias,
                    &mut ws.attn_scratch,
                    &mut ws.ctx[a0..a1],
                );
            }

            layer.attn_out.forward_segments(
                &ws.ctx[..ma],
                bounds,
                Epilogue::None,
                &mut ws.linear,
                &mut ws.tmp[..mh],
            );

            residual_and_norm(
                &ws.tmp[..mh],
                &x,
                &layer.attn_norm,
                self.config.norm,
                &mut ws.x2[..mh],
            );

            layer.ffn_up.forward_segments(
                &ws.x2[..mh],
                bounds,
                ffn_epi,
                &mut ws.linear,
                &mut ws.inter[..mi],
            );

            layer.ffn_down.forward_segments(
                &ws.inter[..mi],
                bounds,
                Epilogue::None,
                &mut ws.linear,
                &mut ws.tmp[..mh],
            );

            residual_and_norm(
                &ws.tmp[..mh],
                &ws.x2[..mh],
                &layer.ffn_norm,
                self.config.norm,
                &mut x,
            );
        }

        x
    }

    /// Runs [`Self::forward`] and returns a single L2-normalized mean-pooled
    /// embedding vector of length `hidden_size`.
    pub fn embed(
        &self,
        token_ids: &[usize],
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> Vec<f32> {
        let rows = self.forward(token_ids, attn_bias, ws);
        let mut out = vec![0.0f32; self.config.hidden_size];
        mean_pool_l2(&rows, token_ids.len(), self.config.hidden_size, &mut out);
        out
    }
}

fn l2_norm_sq(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

fn write_norm(w: &mut EngwWriter, prefix: &str, norm: &NormWeights) {
    w.add_f32(format!("{prefix}.g"), vec![norm.gamma.len()], &norm.gamma);
    if !norm.beta.is_empty() {
        w.add_f32(format!("{prefix}.b"), vec![norm.beta.len()], &norm.beta);
    }
}

fn read_norm(
    r: &EngwReader<'_>,
    prefix: &str,
    hidden: usize,
    kind: NormKind,
) -> Result<NormWeights, FormatError> {
    let gname = format!("{prefix}.g");
    let gamma = r.get_f32(&gname)?;
    if gamma.len() != hidden {
        return Err(FormatError::InvalidTensor {
            name: gname,
            reason: format!("expected gamma len {hidden}, got {}", gamma.len()),
        });
    }
    let beta = match kind {
        NormKind::LayerNorm { .. } => {
            let bname = format!("{prefix}.b");
            let b = r.get_f32(&bname)?;
            if b.len() != hidden {
                return Err(FormatError::InvalidTensor {
                    name: bname,
                    reason: format!("expected beta len {hidden}, got {}", b.len()),
                });
            }
            b
        }
        NormKind::RmsNorm { .. } => Vec::new(),
    };
    Ok(NormWeights { gamma, beta })
}

fn apply_norm(x: &mut [f32], hidden: usize, w: &NormWeights, kind: NormKind) {
    match kind {
        NormKind::LayerNorm { eps } => {
            for row in x.chunks_exact_mut(hidden) {
                layer_norm_in_place(row, &w.gamma, &w.beta, eps);
            }
        }
        NormKind::RmsNorm { eps } => {
            for row in x.chunks_exact_mut(hidden) {
                rms_norm_in_place(row, &w.gamma, eps);
            }
        }
    }
}

fn residual_and_norm(a: &[f32], b: &[f32], w: &NormWeights, kind: NormKind, out: &mut [f32]) {
    match kind {
        NormKind::LayerNorm { eps } => add_layer_norm(a, b, &w.gamma, &w.beta, eps, out),
        NormKind::RmsNorm { eps } => add_rms_norm(a, b, &w.gamma, eps, out),
    }
}

/// Computes standard ALiBi slopes (Press et al., 2022 / JinaBERT) for any
/// positive `heads`, handling non-power-of-2 counts (such as 12) via the
/// interleaved half-step schedule.
pub fn alibi_slopes(heads: usize) -> Vec<f32> {
    if heads == 0 {
        return Vec::new();
    }
    let closest_pow2 = 1usize << (usize::BITS - 1 - heads.leading_zeros());
    let base = 2.0f32.powf(-8.0 / (closest_pow2 as f32));
    let mut slopes = Vec::with_capacity(heads);
    for i in 1..=closest_pow2 {
        slopes.push(base.powi(i as i32));
    }
    if closest_pow2 < heads {
        let extra_base = 2.0f32.powf(-8.0 / ((2 * closest_pow2) as f32));
        for i in 0..(heads - closest_pow2) {
            slopes.push(extra_base.powi((2 * i + 1) as i32));
        }
    }
    slopes
}

/// Computes symmetric ALiBi attention bias `[heads, seq, seq]` as used by
/// JinaBERT cross-encoders (`-slope_h * |i - j|`).
pub fn alibi_bias(heads: usize, seq_len: usize) -> Vec<f32> {
    let slopes = alibi_slopes(heads);
    let mut out = vec![0.0f32; heads * seq_len * seq_len];
    for (h, &slope) in slopes.iter().enumerate() {
        let base = h * seq_len * seq_len;
        for i in 0..seq_len {
            for j in 0..seq_len {
                let dist = i.abs_diff(j) as f32;
                out[base + i * seq_len + j] = -slope * dist;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dot_f32;

    fn det_vec(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 29 + seed * 43) % 97) as f32 - 48.0) / 120.0)
            .collect()
    }

    fn synthetic_encoder(
        cfg: EncoderConfig,
        vocab: usize,
        max_pos: usize,
        num_layers: usize,
    ) -> Encoder {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let make_norm = |s: usize| NormWeights {
            gamma: vec![1.0; h],
            beta: if matches!(cfg.norm, NormKind::LayerNorm { .. }) {
                det_vec(h, s)
            } else {
                Vec::new()
            },
        };
        let layers = (0..num_layers)
            .map(|l| {
                let base = (l + 1) * 10;
                EncoderLayer {
                    query: Linear::new_f32(
                        h,
                        h,
                        det_vec(h * h, base + 1),
                        Some(det_vec(h, base + 2)),
                    ),
                    key: Linear::new_f32(
                        h,
                        h,
                        det_vec(h * h, base + 3),
                        Some(det_vec(h, base + 4)),
                    ),
                    value: Linear::new_f32(
                        h,
                        h,
                        det_vec(h * h, base + 5),
                        Some(det_vec(h, base + 6)),
                    ),
                    attn_out: Linear::new_f32(
                        h,
                        h,
                        det_vec(h * h, base + 7),
                        Some(det_vec(h, base + 8)),
                    ),
                    attn_norm: make_norm(base + 9),
                    ffn_up: Linear::new_f32(
                        h,
                        inter,
                        det_vec(inter * h, base + 10),
                        Some(det_vec(inter, base + 11)),
                    ),
                    ffn_down: Linear::new_f32(
                        inter,
                        h,
                        det_vec(h * inter, base + 12),
                        Some(det_vec(h, base + 13)),
                    ),
                    ffn_norm: make_norm(base + 14),
                }
            })
            .collect();

        Encoder {
            config: cfg,
            word_embeddings: EmbeddingTable::new_f32(h, det_vec(vocab * h, 1)),
            position_embeddings: Some(EmbeddingTable::new_f32(h, det_vec(max_pos * h, 2))),
            token_type_embeddings: Some(EmbeddingTable::new_f32(h, det_vec(2 * h, 4))),
            emb_norm: Some(make_norm(3)),
            layers,
        }
    }

    #[test]
    fn alibi_slopes_match_standard_pow2_and_non_pow2() {
        let s8 = alibi_slopes(8);
        assert_eq!(s8.len(), 8);
        assert!((s8[0] - 0.5).abs() < 1e-6);
        assert!((s8[7] - 2.0f32.powi(-8)).abs() < 1e-6);

        let s12 = alibi_slopes(12);
        assert_eq!(s12.len(), 12);
        assert!((s12[0] - 0.5).abs() < 1e-6);
        assert!((s12[8] - 2.0f32.powf(-0.5)).abs() < 1e-6);
        assert!((s12[9] - 2.0f32.powf(-1.5)).abs() < 1e-6);
    }

    #[test]
    fn a_batch_returns_the_bits_of_each_sequence_alone() {
        let cfg = EncoderConfig {
            hidden_size: 64,
            num_heads: 4,
            intermediate_size: 128,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let f32_enc = synthetic_encoder(cfg, 64, 32, 2);
        let u8_enc = f32_enc.quantize_u8();
        let seqs: [&[usize]; 4] = [
            &[1, 5, 12, 3, 27, 2],
            &[7],
            &[30, 2, 9],
            &[4, 4, 4, 8, 1, 0, 3, 11, 2],
        ];
        for enc in [&f32_enc, &u8_enc] {
            let mut ws = Workspace::default();
            let batch = enc.forward_batch(&seqs, &mut ws);
            let mut alone = Vec::new();
            for s in seqs {
                alone.extend(enc.forward(s, None, &mut ws));
            }
            assert_eq!(batch, alone);
        }
    }

    #[test]
    fn bert_encoder_f32_and_u8_agree_and_trim_works() {
        let cfg = EncoderConfig {
            hidden_size: 64,
            num_heads: 4,
            intermediate_size: 128,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let mut enc_f32 = synthetic_encoder(cfg, 64, 32, 4);
        let enc_u8 = enc_f32.quantize_u8();
        assert_eq!(
            enc_f32.layer_weight_bytes(),
            enc_u8.layer_weight_bytes() * 4
        );
        assert_eq!(
            enc_f32.word_embeddings.weight_bytes(),
            enc_u8.word_embeddings.weight_bytes() * 4
        );

        let tokens = [1, 5, 12, 3, 27, 2];
        let mut ws = Workspace::default();
        let v_f32 = enc_f32.embed(&tokens, None, &mut ws);
        let v_u8 = enc_u8.embed(&tokens, None, &mut ws);

        let norm = dot_f32(&v_f32, &v_f32).sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        let cos = dot_f32(&v_f32, &v_u8);
        assert!(cos > 0.99, "u8 vs f32 encoder cosine={cos}");

        let engw_u8 = enc_u8.to_engw(ModelKind::Bert);
        let reloaded = Encoder::from_engw(&engw_u8).expect("reload u8 engw");
        let v_reloaded = reloaded.embed(&tokens, None, &mut ws);
        assert_eq!(v_u8, v_reloaded, ".engw round-trip must be bit-identical");

        let full_bytes = enc_f32.layer_weight_bytes();
        enc_f32.trim_layers(2);
        assert_eq!(enc_f32.layers.len(), 2);
        assert_eq!(enc_f32.layer_weight_bytes() * 2, full_bytes);
        let engw_trimmed = enc_f32.to_engw(ModelKind::Bert);
        let reloaded_trimmed = Encoder::from_engw(&engw_trimmed).expect("reload trimmed");
        assert_eq!(reloaded_trimmed.layers.len(), 2);
        assert_eq!(
            enc_f32.embed(&tokens, None, &mut ws),
            reloaded_trimmed.embed(&tokens, None, &mut ws)
        );
    }

    #[test]
    fn rms_norm_relu_and_alibi_encoder_runs() {
        let cfg = EncoderConfig {
            hidden_size: 32,
            num_heads: 4,
            intermediate_size: 64,
            norm: NormKind::RmsNorm { eps: 1e-6 },
            activation: Activation::Relu,
        };
        let enc = synthetic_encoder(cfg, 32, 16, 2);
        let tokens = [0, 4, 9, 15];
        let bias = alibi_bias(cfg.num_heads, tokens.len());
        let mut ws = Workspace::default();
        let v = enc.embed(&tokens, Some(&bias), &mut ws);
        let norm = dot_f32(&v, &v).sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let engw = enc.to_engw(ModelKind::T5Encoder);
        let reloaded = Encoder::from_engw(&engw).expect("reload rmsnorm engw");
        assert_eq!(v, reloaded.embed(&tokens, Some(&bias), &mut ws));
    }

    #[test]
    fn structural_trimming_levers_round_trip_f32_and_u8() {
        let cfg = EncoderConfig {
            hidden_size: 48,
            num_heads: 6,
            intermediate_size: 96,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let base_f32 = synthetic_encoder(cfg, 64, 32, 4);
        let base_u8 = base_f32.quantize_u8();

        for mut enc in [base_f32, base_u8] {
            enc.keep_layers(&[0, 3]);
            enc.trim_heads(5); // 5 does not divide 48 — tests pruned attn_dim=40!
            enc.trim_intermediate(64);
            enc.trim_max_positions(16);
            enc.trim_vocab(32);

            assert_eq!(enc.layers.len(), 2);
            assert_eq!(enc.config.num_heads, 5);
            assert_eq!(enc.config.intermediate_size, 64);
            assert_eq!(enc.layers[0].query.out_features(), 40);
            assert_eq!(enc.layers[0].attn_out.in_features(), 40);
            assert_eq!(enc.layers[0].ffn_up.out_features(), 64);
            assert_eq!(enc.layers[0].ffn_down.in_features(), 64);
            assert_eq!(enc.position_embeddings.as_ref().unwrap().rows(), 16);
            assert_eq!(enc.word_embeddings.rows(), 32);

            let tokens = [1, 5, 12, 3, 27, 2];
            let mut ws = Workspace::default();
            let v1 = enc.embed(&tokens, None, &mut ws);
            assert!((dot_f32(&v1, &v1).sqrt() - 1.0).abs() < 1e-5);

            let bytes = enc.to_engw(ModelKind::Bert);
            let reloaded = Encoder::from_engw(&bytes).expect("reload trimmed engw");
            let v2 = reloaded.embed(&tokens, None, &mut ws);
            assert_eq!(v1, v2, "trimmed .engw round-trip must be bit-identical");
        }
    }
}
