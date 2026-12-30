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
    dynamic_quant_params, geglu, layer_norm_in_place, linear_f32, mean_pool_l2,
    multi_head_attention, quantize_u8, rms_norm_in_place, Epilogue, QuantParams,
};
use crate::relative::RelativePositions;
use engram_kernels::encoder_pass::{
    run_u8_encoder_pass, PassAttention, PassBuffers, PassFfn, PassNorm, RelativeAttention,
    U8LayerRef,
};
use engram_kernels::kernels::math::{
    min_max as kernel_min_max, quantize_rows_fast as kernel_quantize_rows_fast,
};
use engram_kernels::kernels::qgemm::{
    pad_k, qgemm as kernel_qgemm, Epilogue as KernelEpilogue, Isa, PackedWeights, QuantizedRows,
};
use engram_kernels::kernels::quant::{params_from_range as kernel_params_from_range, QParams};
use engram_kernels::team::Team;

#[inline]
fn to_kqp(qp: QuantParams) -> QParams {
    QParams {
        scale: qp.scale,
        zero_point: qp.zero_point,
    }
}

#[inline]
fn to_kepi(epilogue: Epilogue) -> KernelEpilogue {
    match epilogue {
        Epilogue::None => KernelEpilogue::Plain,
        Epilogue::Gelu => KernelEpilogue::Gelu,
        Epilogue::Relu => KernelEpilogue::Relu,
    }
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
    /// `ffn_up` has twice `intermediate_size` outputs: `GELU(first half) ·
    /// second half` (JinaBERT).
    GeGlu,
}

impl Activation {
    /// What the `ffn_up` multiply applies to its own output.
    fn as_epilogue(self) -> Epilogue {
        match self {
            Self::Gelu => Epilogue::Gelu,
            Self::Relu => Epilogue::Relu,
            Self::GeGlu => Epilogue::None,
        }
    }

    fn as_pass_ffn(self) -> PassFfn {
        match self {
            Self::Gelu | Self::Relu => PassFfn::Fused(to_kepi(self.as_epilogue())),
            Self::GeGlu => PassFfn::GeGlu,
        }
    }

    /// Outputs of `ffn_up` for a feed-forward of width `intermediate_size`.
    pub fn up_width(self, intermediate_size: usize) -> usize {
        match self {
            Self::Gelu | Self::Relu => intermediate_size,
            Self::GeGlu => 2 * intermediate_size,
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
        /// Unused when `packed.per_col` is set.
        qp: QuantParams,
        bias: Option<Vec<f32>>,
        packed: PackedWeights,
    },
}

impl Linear {
    /// A uint8 layer with a scale and a zero point per output, as the ONNX
    /// export of the jina reranker has. One shared pair gives the same layer
    /// as [`Self::new_u8`].
    pub fn new_u8_per_output(
        in_features: usize,
        out_features: usize,
        weight_nt: &[u8],
        scales: &[f32],
        zero_points: &[u8],
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert!(
            in_features <= crate::kernels::MAX_U8_DOT_K,
            "u8 linear in_features {in_features} exceeds MAX_U8_DOT_K ({})",
            crate::kernels::MAX_U8_DOT_K
        );
        assert_eq!(weight_nt.len(), out_features * in_features);
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_features);
        }
        let mut weight_kn = vec![0u8; weight_nt.len()];
        for (o, row) in weight_nt.chunks_exact(in_features).enumerate() {
            for (i, &w) in row.iter().enumerate() {
                weight_kn[i * out_features + o] = w;
            }
        }
        let packed = PackedWeights::pack_per_column(
            &weight_kn,
            in_features,
            out_features,
            scales,
            zero_points,
            Isa::detect(),
        );
        Self::U8 {
            in_features,
            out_features,
            qp: QuantParams {
                scale: packed.q.scale,
                zero_point: packed.q.zero_point,
            },
            bias,
            packed,
        }
    }

    /// The scale and zero point of output `o` of a uint8 layer.
    fn output_qp(packed: &PackedWeights, qp: QuantParams, o: usize) -> (f32, i32) {
        match &packed.per_col {
            Some(c) => (c.scales[o], c.zero_points[o]),
            None => (qp.scale, i32::from(qp.zero_point)),
        }
    }

    /// The uint8 layer of `weight_nt`, whose output `i` is output `source[i]`
    /// of `packed` and keeps its quantization.
    fn u8_like(
        packed: &PackedWeights,
        qp: QuantParams,
        source: &[usize],
        in_features: usize,
        weight_nt: Vec<u8>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        let n = source.len();
        if packed.per_col.is_some() {
            let (scales, zero_points): (Vec<f32>, Vec<u8>) = source
                .iter()
                .map(|&o| {
                    let (s, z) = Self::output_qp(packed, qp, o);
                    (s, z as u8)
                })
                .unzip();
            return Self::new_u8_per_output(
                in_features,
                n,
                &weight_nt,
                &scales,
                &zero_points,
                bias,
            );
        }
        let col_sums = weight_nt
            .chunks_exact(in_features)
            .map(|row| row.iter().map(|&w| i32::from(w)).sum())
            .collect();
        Self::new_u8(in_features, n, weight_nt, qp, col_sums, bias)
    }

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
        let packed = PackedWeights::pack_nt(
            &weight_nt,
            in_features,
            out_features,
            to_kqp(qp),
            Isa::detect(),
        );
        Self::U8 {
            in_features,
            out_features,
            qp,
            bias,
            packed,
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
                for c in 0..n {
                    let _ = quantize_u8(
                        &weight_nt[c * k..(c + 1) * k],
                        qp,
                        &mut q[c * k..(c + 1) * k],
                    );
                }
                let packed = PackedWeights::pack_nt(&q, k, n, to_kqp(qp), Isa::detect());
                Self::U8 {
                    in_features: k,
                    out_features: n,
                    qp,
                    bias: bias.clone(),
                    packed,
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
                packed, qp, bias, ..
            } => {
                let mut w = Vec::with_capacity(packed.n * packed.k);
                for (o, row) in packed.unpack_nt().chunks_exact(packed.k.max(1)).enumerate() {
                    let (scale, zp) = Self::output_qp(packed, *qp, o);
                    w.extend(row.iter().map(|&q| ((i32::from(q) - zp) as f32) * scale));
                }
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
                packed, qp, bias, ..
            } => {
                let weight_nt = packed.unpack_nt();
                let mut w = Vec::with_capacity(new_n * k);
                for &r in row_indices {
                    assert!(r < n, "row index {r} out of range 0..{n}");
                    w.extend_from_slice(&weight_nt[r * k..(r + 1) * k]);
                }
                let b = bias
                    .as_ref()
                    .map(|bv| row_indices.iter().map(|&r| bv[r]).collect());
                Self::u8_like(packed, *qp, row_indices, k, w, b)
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
                packed, qp, bias, ..
            } => {
                let weight_nt = packed.unpack_nt();
                let mut w = Vec::with_capacity(n * new_k);
                for row in weight_nt.chunks_exact(k) {
                    w.extend(col_indices.iter().map(|&c| row[c]));
                }
                let outputs: Vec<usize> = (0..n).collect();
                Self::u8_like(packed, *qp, &outputs, new_k, w, bias.clone())
            }
        }
    }

    pub fn is_u8(&self) -> bool {
        matches!(self, Self::U8 { .. })
    }

    pub fn bias(&self) -> Option<&[f32]> {
        match self {
            Self::F32 { bias, .. } | Self::U8 { bias, .. } => bias.as_deref(),
        }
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
            Self::U8 {
                in_features,
                out_features,
                ..
            } => in_features * out_features,
        }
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
                bias,
                packed,
                ..
            } => {
                let k = *in_features;
                let kp = pad_k(k);
                let need_qa = m * kp;
                if scratch.qa_u8.len() < need_qa {
                    scratch.qa_u8.resize(need_qa, 0);
                }
                if scratch.row_sums.len() < m {
                    scratch.row_sums.resize(m, 0);
                }
                if scratch.row_q.len() < m {
                    scratch.row_q.resize(
                        m,
                        QParams {
                            scale: 1.0,
                            zero_point: 0,
                        },
                    );
                }
                let (lo, hi) = kernel_min_max(x);
                let q = kernel_params_from_range(lo, hi);
                kernel_quantize_rows_fast(
                    x,
                    k,
                    kp,
                    q.scale,
                    q.zero_point,
                    &mut scratch.qa_u8[..need_qa],
                    &mut scratch.row_sums[..m],
                );
                scratch.row_q[..m].fill(q);
                let qrows = QuantizedRows {
                    data: &scratch.qa_u8[..need_qa],
                    row_sums: &scratch.row_sums[..m],
                    m,
                    row_q: &scratch.row_q[..m],
                };
                kernel_qgemm(&qrows, packed, bias.as_deref(), to_kepi(epilogue), out);
            }
        }
    }

    fn forward_prequant_u8(&self, qrows: &QuantizedRows<'_>, epilogue: Epilogue, out: &mut [f32]) {
        let Self::U8 { bias, packed, .. } = self else {
            unreachable!("forward_prequant_u8 called on non-U8 linear");
        };
        kernel_qgemm(qrows, packed, bias.as_deref(), to_kepi(epilogue), out);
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
                qp,
                bias,
                packed,
            } => {
                let weight_nt = packed.unpack_nt();
                w.add_u8(
                    format!("{prefix}.weight"),
                    vec![*out_features, *in_features],
                    &weight_nt,
                    packed.per_col.is_none().then_some(*qp),
                );
                if let Some(c) = &packed.per_col {
                    let zero_points: Vec<u8> = c.zero_points.iter().map(|&z| z as u8).collect();
                    w.add_f32(format!("{prefix}.scales"), vec![*out_features], &c.scales);
                    w.add_u8(
                        format!("{prefix}.zero_points"),
                        vec![*out_features],
                        &zero_points,
                        None,
                    );
                }
                w.add_i32(
                    format!("{prefix}.col_sums"),
                    vec![*out_features],
                    &packed.col_sums,
                );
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
                let scales_name = format!("{prefix}.scales");
                if qp.is_none() && r.info(&scales_name).is_some() {
                    let scales = r.get_f32(&scales_name)?;
                    let zp_name = format!("{prefix}.zero_points");
                    let (zero_points, _) = r.get_u8(&zp_name)?;
                    if scales.len() != expected_out || zero_points.len() != expected_out {
                        return Err(FormatError::InvalidTensor {
                            name: scales_name,
                            reason: format!(
                                "expected {expected_out} scales and zero points, got {} and {}",
                                scales.len(),
                                zero_points.len()
                            ),
                        });
                    }
                    if let Some(bad) = scales.iter().find(|s| !s.is_normal() || **s < 0.0) {
                        return Err(FormatError::InvalidTensor {
                            name: scales_name,
                            reason: format!("invalid scale {bad}"),
                        });
                    }
                    return Ok(Self::new_u8_per_output(
                        expected_in,
                        expected_out,
                        bytes,
                        &scales,
                        zero_points,
                        bias,
                    ));
                }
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
                let packed = PackedWeights::pack_nt(
                    bytes,
                    expected_in,
                    expected_out,
                    to_kqp(qp),
                    Isa::detect(),
                );
                Ok(Self::U8 {
                    in_features: expected_in,
                    out_features: expected_out,
                    qp,
                    bias,
                    packed,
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
    qa_u8: Vec<u8>,
    row_sums: Vec<i32>,
    row_q: Vec<QParams>,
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
    pass_bufs: PassBuffers,
    team: Option<Team>,
}

impl Workspace {
    /// Creates a workspace bound to a dedicated thread team of `threads`
    /// threads (`1` runs strictly on the caller's thread).
    pub fn with_threads(threads: usize) -> Self {
        Self {
            team: Some(Team::new(threads)),
            ..Self::default()
        }
    }

    fn ensure(
        &mut self,
        seq: usize,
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
        self.attn_scratch
            .resize(attention_scratch_len_parallel(seq, heads, head_dim), 0.0);
        self.linear
            .qa_u8
            .resize(seq * pad_k(hidden.max(attn_dim).max(intermediate)), 0);
        self.linear.row_sums.resize(seq, 0);
        self.linear.row_q.resize(
            seq,
            QParams {
                scale: 1.0,
                zero_point: 0,
            },
        );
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
    /// ALiBi: `slope · |i − j|` is added to the attention scores of each head,
    /// instead of position embeddings (JinaBERT; the slopes are negative).
    pub alibi_slopes: Option<Vec<f32>>,
    /// Relative positions in the attention scores (DeBERTa-v3), instead of
    /// position embeddings. Only for uint8 layers, whose pass computes them.
    pub relative: Option<RelativePositions>,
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
        assert!(
            self.alibi_slopes.is_none() && self.relative.is_none(),
            "trim_heads: the ALiBi slopes or relative positions are made for every head"
        );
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
        assert!(
            self.config.activation != Activation::GeGlu,
            "trim_intermediate does not support the gated feed-forward"
        );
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
            alibi_slopes: self.alibi_slopes.clone(),
            relative: self.relative.clone(),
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
            alibi_slopes: self.alibi_slopes.clone(),
            relative: self.relative.clone(),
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
        if let Some(slopes) = &self.alibi_slopes {
            w.add_f32("attn.alibi", vec![slopes.len()], slopes);
        }
        if let Some(relative) = &self.relative {
            relative.write_engw(w);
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
        let alibi_slopes = if r.info("attn.alibi").is_some() {
            let slopes = r.get_f32("attn.alibi")?;
            if slopes.len() != cfg.num_heads || slopes.iter().any(|s| !s.is_finite()) {
                return Err(FormatError::InvalidTensor {
                    name: "attn.alibi".into(),
                    reason: format!("expected {} finite slopes: {slopes:?}", cfg.num_heads),
                });
            }
            Some(slopes)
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
                ffn_up: Linear::read_engw(
                    r,
                    &format!("{p}.fu"),
                    h,
                    cfg.activation.up_width(inter),
                )?,
                ffn_down: Linear::read_engw(r, &format!("{p}.fd"), inter, h)?,
                ffn_norm: read_norm(r, &format!("{p}.fn"), h, cfg.norm)?,
            });
        }

        let relative = match cfg.norm {
            NormKind::LayerNorm { eps } => RelativePositions::read_engw(r, eps, &layers)?,
            NormKind::RmsNorm { .. } => None,
        };
        let encoder = Self {
            config: cfg,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            alibi_slopes,
            relative,
            emb_norm,
            layers,
        };
        if encoder.relative.is_some() && encoder.borrow_u8_layers().is_none() {
            return Err(FormatError::InvalidHeader(
                "relative positions need uint8 layers".into(),
            ));
        }
        Ok(encoder)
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
        let seq = token_ids.len();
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
                seq <= max_pos,
                "sequence length {seq} exceeds position_embeddings max_pos ({max_pos})"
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
            self.write_embeddings(token_ids, token_types, &mut x);
            if let Some(norm) = &self.emb_norm {
                apply_norm(&mut x, h, norm, self.config.norm);
            }
            return x;
        }
        assert!(
            attn_bias.is_none() || (self.alibi_slopes.is_none() && self.relative.is_none()),
            "this encoder has its own attention bias: pass no attn_bias"
        );
        if let Some(bias) = attn_bias {
            assert_eq!(
                bias.len(),
                heads * seq * seq,
                "attn_bias len {} != heads ({heads}) * seq ({seq}) * seq ({seq})",
                bias.len()
            );
        }
        // Fast path: when every layer is U8, run the entire forward pass on a
        // spin-barriered `Team` using `engram-kernels` (AVX2 / AVX-VNNI /
        // AVX-512 VNNI / AMX / NEON / udot / i8mm) with zero per-op Rayon
        // wake-ups.
        if let Some(u8_layers) = self.borrow_u8_layers() {
            let mut x = vec![0.0f32; seq * h];
            self.write_embeddings(token_ids, token_types, &mut x);
            self.run_u8_pass(&u8_layers, &[seq], attn_bias, &mut x, ws);
            return x;
        }

        assert!(
            self.relative.is_none(),
            "relative positions need uint8 layers"
        );
        let max_attn_dim = self
            .layers
            .iter()
            .map(|l| l.query.out_features())
            .max()
            .unwrap_or(h);
        let max_head_dim = max_attn_dim / heads;
        let inter = self.config.intermediate_size;

        ws.ensure(seq, h, max_attn_dim, heads, max_head_dim, inter);
        let mut x = vec![0.0f32; seq * h];

        self.write_embeddings(token_ids, token_types, &mut x);
        if let Some(norm) = &self.emb_norm {
            apply_norm(&mut x, h, norm, self.config.norm);
        }

        let mh = seq * h;
        let mi = seq * inter;
        let ffn_epi = self.config.activation.as_epilogue();
        let mut gated = match self.config.activation {
            Activation::GeGlu => vec![0.0f32; 2 * mi],
            Activation::Gelu | Activation::Relu => Vec::new(),
        };
        let alibi_matrix = self
            .alibi_slopes
            .as_ref()
            .map(|slopes| alibi_bias_of(slopes, seq));
        let attn_bias = attn_bias.or(alibi_matrix.as_deref());

        for layer in &self.layers {
            let attn_dim = layer.query.out_features();
            debug_assert!(attn_dim.is_multiple_of(heads));
            let head_dim = attn_dim / heads;
            let ma = seq * attn_dim;
            if layer.query.is_u8() && layer.key.is_u8() && layer.value.is_u8() {
                let kp = pad_k(h);
                let (lo, hi) = kernel_min_max(&x);
                let q = kernel_params_from_range(lo, hi);
                kernel_quantize_rows_fast(
                    &x,
                    h,
                    kp,
                    q.scale,
                    q.zero_point,
                    &mut ws.linear.qa_u8[..seq * kp],
                    &mut ws.linear.row_sums[..seq],
                );
                ws.linear.row_q[..seq].fill(q);
                let qrows = QuantizedRows {
                    data: &ws.linear.qa_u8[..seq * kp],
                    row_sums: &ws.linear.row_sums[..seq],
                    m: seq,
                    row_q: &ws.linear.row_q[..seq],
                };
                layer
                    .query
                    .forward_prequant_u8(&qrows, Epilogue::None, &mut ws.q[..ma]);
                layer
                    .key
                    .forward_prequant_u8(&qrows, Epilogue::None, &mut ws.k[..ma]);
                layer
                    .value
                    .forward_prequant_u8(&qrows, Epilogue::None, &mut ws.v[..ma]);
            } else {
                layer
                    .query
                    .forward(&x, seq, Epilogue::None, &mut ws.linear, &mut ws.q[..ma]);
                layer
                    .key
                    .forward(&x, seq, Epilogue::None, &mut ws.linear, &mut ws.k[..ma]);
                layer
                    .value
                    .forward(&x, seq, Epilogue::None, &mut ws.linear, &mut ws.v[..ma]);
            }

            multi_head_attention(
                &ws.q[..ma],
                &ws.k[..ma],
                &ws.v[..ma],
                seq,
                heads,
                head_dim,
                attn_bias,
                &mut ws.attn_scratch,
                &mut ws.ctx[..ma],
            );

            layer.attn_out.forward(
                &ws.ctx[..ma],
                seq,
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

            let up_out = match self.config.activation {
                Activation::GeGlu => &mut gated[..],
                Activation::Gelu | Activation::Relu => &mut ws.inter[..mi],
            };
            layer
                .ffn_up
                .forward(&ws.x2[..mh], seq, ffn_epi, &mut ws.linear, up_out);
            if self.config.activation == Activation::GeGlu {
                for (row, out) in gated
                    .chunks_exact(2 * inter)
                    .zip(ws.inter[..mi].chunks_exact_mut(inter))
                {
                    let (gate, up) = row.split_at(inter);
                    geglu(gate, up, out);
                }
            }

            layer.ffn_down.forward(
                &ws.inter[..mi],
                seq,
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

    /// Writes word + segment + position embeddings of `token_ids` into `x`, in
    /// the order the BERT ONNX graph adds them.
    fn write_embeddings(&self, token_ids: &[usize], token_types: Option<&[usize]>, x: &mut [f32]) {
        let rows = x.chunks_exact_mut(self.config.hidden_size);
        for ((pos, &tok), dst) in token_ids.iter().enumerate().zip(rows) {
            self.word_embeddings.write_row(tok, dst);
            if let Some(tt_emb) = &self.token_type_embeddings {
                tt_emb.add_row(token_types.map_or(0, |t| t[pos]), dst);
            }
            if let Some(pos_emb) = &self.position_embeddings {
                pos_emb.add_row(pos, dst);
            }
        }
    }

    /// One pass of all layers on the thread team over the embeddings `x` of
    /// the sequences `seq_lens`, packed without padding.
    fn run_u8_pass(
        &self,
        layers: &[U8LayerRef<'_>],
        seq_lens: &[usize],
        attn_bias: Option<&[f32]>,
        x: &mut [f32],
        ws: &mut Workspace,
    ) {
        let rel_layers = self.relative.as_ref().map(RelativePositions::projected);
        let relative = self
            .relative
            .as_ref()
            .zip(rel_layers.as_deref())
            .map(|(rel, layers)| RelativeAttention {
                layers,
                rows: rel.rows(),
                index: rel.index(),
            });
        let attention = match (attn_bias, &self.alibi_slopes, &relative) {
            (Some(bias), _, _) => PassAttention::Bias(bias),
            (None, Some(slopes), _) => PassAttention::Alibi(slopes),
            (None, None, Some(relative)) => PassAttention::Relative(relative),
            (None, None, None) => PassAttention::Plain,
        };
        let norm = match self.config.norm {
            NormKind::LayerNorm { eps } => PassNorm::LayerNorm { eps },
            NormKind::RmsNorm { eps } => PassNorm::RmsNorm { eps },
        };
        let emb_norm = self
            .emb_norm
            .as_ref()
            .map(|n| (n.gamma.as_slice(), n.beta.as_slice()));
        run_u8_encoder_pass(
            ws.team.as_ref().unwrap_or_else(|| Team::global()),
            layers,
            self.config.hidden_size,
            self.config.num_heads,
            self.config.intermediate_size,
            norm,
            self.config.activation.as_pass_ffn(),
            emb_norm,
            seq_lens,
            attention,
            x,
            &mut ws.pass_bufs,
        );
    }

    /// Runs several sequences (with their segment ids) in one pass and returns
    /// their rows one after the other, `[Σ len, hidden_size]`. Each sequence
    /// gets the rows [`Self::forward_with_types`] gives it alone. `None` for an
    /// encoder that is not all uint8, which has no packed pass.
    pub(crate) fn forward_packed(
        &self,
        seqs: &[(&[usize], Option<&[usize]>)],
        ws: &mut Workspace,
    ) -> Option<Vec<f32>> {
        let layers = self.borrow_u8_layers().filter(|l| !l.is_empty())?;
        let h = self.config.hidden_size;
        let vocab = self.word_embeddings.rows();
        let max_pos = self.position_embeddings.as_ref().map(EmbeddingTable::rows);
        let lens: Vec<usize> = seqs.iter().map(|(ids, _)| ids.len()).collect();
        let mut x = vec![0.0f32; lens.iter().sum::<usize>() * h];
        let mut rest = x.as_mut_slice();
        for &(ids, types) in seqs {
            if let Some(mp) = max_pos {
                assert!(
                    ids.len() <= mp,
                    "seq len {} exceeds position_embeddings rows {mp}",
                    ids.len()
                );
            }
            if let Some(tok) = ids.iter().find(|&&tok| tok >= vocab) {
                panic!("token id {tok} out of range 0..{vocab}");
            }
            if let Some(types) = types {
                assert_eq!(types.len(), ids.len(), "token_types length mismatch");
            }
            let (rows, tail) = rest.split_at_mut(ids.len() * h);
            self.write_embeddings(ids, types, rows);
            rest = tail;
        }
        if !x.is_empty() {
            self.run_u8_pass(&layers, &lens, None, &mut x, ws);
        }
        Some(x)
    }

    fn borrow_u8_layers(&self) -> Option<Vec<U8LayerRef<'_>>> {
        let mut out = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let Linear::U8 {
                packed: query_w,
                bias: query_b,
                ..
            } = &l.query
            else {
                return None;
            };
            let Linear::U8 {
                packed: key_w,
                bias: key_b,
                ..
            } = &l.key
            else {
                return None;
            };
            let Linear::U8 {
                packed: value_w,
                bias: value_b,
                ..
            } = &l.value
            else {
                return None;
            };
            let Linear::U8 {
                packed: attn_out_w,
                bias: attn_out_b,
                ..
            } = &l.attn_out
            else {
                return None;
            };
            let Linear::U8 {
                packed: ffn_up_w,
                bias: ffn_up_b,
                ..
            } = &l.ffn_up
            else {
                return None;
            };
            let Linear::U8 {
                packed: ffn_down_w,
                bias: ffn_down_b,
                ..
            } = &l.ffn_down
            else {
                return None;
            };
            out.push(U8LayerRef {
                query_w,
                query_b: query_b.as_deref(),
                key_w,
                key_b: key_b.as_deref(),
                value_w,
                value_b: value_b.as_deref(),
                attn_out_w,
                attn_out_b: attn_out_b.as_deref(),
                attn_norm_gamma: &l.attn_norm.gamma,
                attn_norm_beta: &l.attn_norm.beta,
                ffn_up_w,
                ffn_up_b: ffn_up_b.as_deref(),
                ffn_down_w,
                ffn_down_b: ffn_down_b.as_deref(),
                ffn_norm_gamma: &l.ffn_norm.gamma,
                ffn_norm_beta: &l.ffn_norm.beta,
            });
        }
        Some(out)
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

    /// Runs a batch of token sequences packed contiguously (zero padding
    /// tokens) and returns one L2-normalized mean-pooled embedding per
    /// sequence.
    ///
    /// The sequences are grouped into runs of at most [`MAX_TOKENS_PER_RUN`]
    /// tokens. For all-U8 encoders, the sequences of a run share one packed
    /// `[run_tokens, *]` QGEMM per linear layer while keeping dynamic
    /// quantization ranges and self-attention strictly per-sequence (so each
    /// text's vector is invariant to batching and to the run split).
    pub fn embed_batch(&self, seqs: &[&[usize]], ws: &mut Workspace) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(seqs.len());
        let mut i = 0;
        while i < seqs.len() {
            let mut j = i + 1;
            let mut tokens = seqs[i].len();
            while j < seqs.len() && tokens + seqs[j].len() <= MAX_TOKENS_PER_RUN {
                tokens += seqs[j].len();
                j += 1;
            }
            out.extend(self.embed_run(&seqs[i..j], ws));
            i = j;
        }
        out
    }

    /// One packed pass over `seqs` (see [`Encoder::embed_batch`]).
    fn embed_run(&self, seqs: &[&[usize]], ws: &mut Workspace) -> Vec<Vec<f32>> {
        if seqs.is_empty() {
            return Vec::new();
        }
        if seqs.len() == 1 {
            return vec![self.embed(seqs[0], None, ws)];
        }
        let packed: Vec<_> = seqs.iter().map(|&ids| (ids, None)).collect();
        let Some(x) = self.forward_packed(&packed, ws) else {
            return seqs.iter().map(|s| self.embed(s, None, ws)).collect();
        };
        let h = self.config.hidden_size;
        let mut out = Vec::with_capacity(seqs.len());
        let mut row_off = 0usize;
        for len in seqs.iter().map(|s| s.len()) {
            let mut emb = vec![0.0f32; h];
            if len > 0 {
                mean_pool_l2(&x[row_off * h..(row_off + len) * h], len, h, &mut emb);
            }
            out.push(emb);
            row_off += len;
        }
        out
    }
}

/// Most tokens [`Encoder::embed_batch`] packs into one pass; longer batches
/// are split into consecutive runs (a sequence is never split, so a single
/// longer sequence still runs alone). A bigger pass costs more per token
/// once its working set leaves the cache: on a 4-vCPU Sapphire Rapids,
/// 16 documents in one pass took about 1.15x the time of 512-token runs at one
/// thread. Runs of 256 to 768 tokens all measured within noise.
pub const MAX_TOKENS_PER_RUN: usize = 512;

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
    let slopes: Vec<f32> = alibi_slopes(heads).iter().map(|s| -s).collect();
    alibi_bias_of(&slopes, seq_len)
}

/// The `[heads, seq, seq]` matrix that `slope · |i − j|` stands for.
fn alibi_bias_of(slopes: &[f32], seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; slopes.len() * seq_len * seq_len];
    for (h, &slope) in slopes.iter().enumerate() {
        let base = h * seq_len * seq_len;
        for i in 0..seq_len {
            for j in 0..seq_len {
                let dist = i.abs_diff(j) as f32;
                out[base + i * seq_len + j] = slope * dist;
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
            alibi_slopes: None,
            relative: None,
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

    #[test]
    fn embed_batch_and_thread_invariance() {
        let cfg = EncoderConfig {
            hidden_size: 64,
            num_heads: 4,
            intermediate_size: 128,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let enc = synthetic_encoder(cfg, 64, 32, 3).quantize_u8();
        let s0 = [1usize, 5, 12, 3, 27];
        let s1 = [2usize, 8, 19, 4, 11, 22, 7, 15, 30, 6, 9, 14, 21];
        let s2 = [3usize, 10, 17, 25, 4, 18, 29, 1];
        let seqs: [&[usize]; 3] = [&s0, &s1, &s2];

        let mut ws1 = Workspace::with_threads(1);
        let mut ws2 = Workspace::with_threads(2);

        let singles_1t: Vec<Vec<f32>> = seqs.iter().map(|s| enc.embed(s, None, &mut ws1)).collect();
        let batch_1t = enc.embed_batch(&seqs, &mut ws1);
        let batch_2t = enc.embed_batch(&seqs, &mut ws2);

        for i in 0..seqs.len() {
            assert_eq!(
                singles_1t[i], batch_1t[i],
                "packed batch must match single-sequence output bit-for-bit (seq {i})"
            );
            assert_eq!(
                batch_1t[i], batch_2t[i],
                "2-thread Team output must match 1-thread output bit-for-bit (seq {i})"
            );
        }
    }

    #[test]
    fn embed_batch_splits_long_batches_into_runs_without_changing_vectors() {
        let cfg = EncoderConfig {
            hidden_size: 64,
            num_heads: 4,
            intermediate_size: 128,
            norm: NormKind::LayerNorm { eps: 1e-12 },
            activation: Activation::Gelu,
        };
        let enc = synthetic_encoder(cfg, 64, 32, 2).quantize_u8();
        // 60 sequences of 9..=32 tokens: well over MAX_TOKENS_PER_RUN in
        // total, so the batch runs as several packed passes.
        let owned: Vec<Vec<usize>> = (0..60)
            .map(|i| {
                (0..9 + (i * 7) % 24)
                    .map(|t| (i * 13 + t * 5) % 64)
                    .collect()
            })
            .collect();
        let total: usize = owned.iter().map(Vec::len).sum();
        assert!(total > 2 * MAX_TOKENS_PER_RUN, "test needs several runs");
        let seqs: Vec<&[usize]> = owned.iter().map(Vec::as_slice).collect();

        let mut ws = Workspace::with_threads(2);
        let singles: Vec<Vec<f32>> = seqs.iter().map(|s| enc.embed(s, None, &mut ws)).collect();
        let batch = enc.embed_batch(&seqs, &mut ws);
        assert_eq!(batch.len(), seqs.len());
        for (i, (a, b)) in singles.iter().zip(&batch).enumerate() {
            assert_eq!(a, b, "run-split batch must match the single pass (seq {i})");
        }
    }
}
