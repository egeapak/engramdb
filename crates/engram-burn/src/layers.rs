//! Building blocks shared by the models: embedding tables, linear layers
//! (uint8 or fp32, read from the ONNX graph) and layer norms.

use anyhow::{bail, Context, Result};
#[cfg(feature = "fp32-reference")]
use burn::tensor::{module, Tensor};

use crate::kernels::qgemm::{Isa, PackedWeights};
use crate::kernels::quant::QParams;
use crate::onnx::{DataType, OnnxGraph};
#[cfg(feature = "fp32-reference")]
use crate::tensor::from_vec;

/// One embedding table, uint8 (dequantized per row on lookup) or fp32.
pub(crate) enum Table {
    Quant {
        data: Vec<u8>,
        dim: usize,
        q: QParams,
    },
    F32 {
        data: Vec<f32>,
        dim: usize,
    },
}

impl Table {
    pub(crate) fn load(g: &OnnxGraph, name: &str) -> Result<Self> {
        if let Ok(t) = g.get(name) {
            let dim = *t.dims.last().context("table rank")?;
            return Ok(Self::F32 {
                data: t.to_f32()?,
                dim,
            });
        }
        let t = g.get(&format!("{name}_quantized"))?;
        let dim = *t.dims.last().context("table rank")?;
        let q = QParams {
            scale: g.get(&format!("{name}_scale"))?.scalar_f32()?,
            zero_point: g.get(&format!("{name}_zero_point"))?.scalar_u8()?,
        };
        Ok(Self::Quant {
            data: t.to_u8()?,
            dim,
            q,
        })
    }

    pub(crate) fn dim(&self) -> usize {
        match self {
            Self::Quant { dim, .. } | Self::F32 { dim, .. } => *dim,
        }
    }

    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Quant { data, dim, .. } => data.len() / dim,
            Self::F32 { data, dim } => data.len() / dim,
        }
    }

    /// Adds row `i` into `out` (`DequantizeLinear`: `(q - zp) * scale`).
    #[inline]
    pub(crate) fn add_row(&self, i: usize, out: &mut [f32]) {
        match self {
            Self::Quant { data, dim, q } => {
                let zp = i32::from(q.zero_point);
                for (o, &v) in out.iter_mut().zip(&data[i * dim..(i + 1) * dim]) {
                    *o += (i32::from(v) - zp) as f32 * q.scale;
                }
            }
            Self::F32 { data, dim } => {
                for (o, &v) in out.iter_mut().zip(&data[i * dim..(i + 1) * dim]) {
                    *o += v;
                }
            }
        }
    }

    /// The dot product of row `i` (dequantized value by value, as
    /// `DequantizeLinear` then `MatMul`) with `y`.
    pub(crate) fn dot_row(&self, i: usize, y: &[f32]) -> f32 {
        match self {
            Self::Quant { data, dim, q } => {
                let zp = i32::from(q.zero_point);
                let (s, row) = (q.scale, &data[i * dim..(i + 1) * dim]);
                lane_dot(row, y, |v: &u8| (i32::from(*v) - zp) as f32 * s)
            }
            Self::F32 { data, dim } => lane_dot(&data[i * dim..(i + 1) * dim], y, |v: &f32| *v),
        }
    }

    /// Writes row `i` into `out`.
    #[inline]
    pub(crate) fn write_row(&self, i: usize, out: &mut [f32]) {
        out.fill(0.0);
        self.add_row(i, out);
    }
}

/// `Σ value(row[c]) · y[c]` over 16 accumulators, so it vectorizes.
#[inline]
pub(crate) fn lane_dot<T>(row: &[T], y: &[f32], value: impl Fn(&T) -> f32) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0f32; LANES];
    let ((rc, rr), (yc, yr)) = (row.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    for (r, x) in rc.iter().zip(yc) {
        for ((a, w), &x) in acc.iter_mut().zip(r).zip(x) {
            *a += value(w) * x;
        }
    }
    let tail: f32 = rr.iter().zip(yr).map(|(w, &x)| value(w) * x).sum();
    acc.iter().sum::<f32>() + tail
}

/// A linear layer `y = x · W + b`, `W` stored `[in, out]` as ONNX's `MatMul`
/// right-hand side.
// A few dozen per model, built once: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Linear {
    Quant {
        w: PackedWeights,
        bias: Vec<f32>,
    },
    #[cfg(feature = "fp32-reference")]
    F32 {
        w: Tensor<2>,
        bias: Tensor<1>,
    },
}

impl Linear {
    /// Finds the `MatMul` (fp32) or `MatMulInteger` (uint8) node whose name
    /// starts with `prefix` (e.g. `/encoder/layer.0/attention/self/query/`)
    /// and loads its weight, plus the bias initializer `bias`.
    pub(crate) fn load(g: &OnnxGraph, prefix: &str, bias: &str, isa: Isa) -> Result<Self> {
        Self::load_opt(g, prefix, Some(bias), isa)
    }

    /// [`Linear::load`] for a layer that may have no bias (`None`).
    pub(crate) fn load_opt(
        g: &OnnxGraph,
        prefix: &str,
        bias: Option<&str>,
        isa: Isa,
    ) -> Result<Self> {
        let node = g
            .nodes
            .iter()
            .find(|n| {
                n.name.starts_with(prefix)
                    && (n.op_type == "MatMul" || n.op_type == "MatMulInteger")
            })
            .with_context(|| format!("no MatMul under {prefix}"))?;
        let bias_v = match bias {
            Some(b) => g.get(b)?.to_f32()?,
            None => Vec::new(),
        };
        let wname = node.inputs.get(1).context("MatMul without weight")?;
        let w = g.get(wname)?;
        let [k, n] = w.dims[..] else {
            bail!("weight {wname} is not 2-D: {:?}", w.dims);
        };
        if bias.is_some() && bias_v.len() != n {
            bail!("bias {bias:?} has {} values for {n} outputs", bias_v.len());
        }
        match (node.op_type.as_str(), w.dtype) {
            #[cfg(feature = "fp32-reference")]
            ("MatMul", DataType::F32) => Ok(Self::F32 {
                w: from_vec(w.to_f32()?, [k, n]),
                bias: from_vec(bias_v, [n]),
            }),
            #[cfg(not(feature = "fp32-reference"))]
            ("MatMul", DataType::F32) => {
                bail!("fp32 models need engram-burn's `fp32-reference` feature")
            }
            // int8 weights are shifted to uint8 (`to_u8_shifted`) with their
            // zero points, which keeps every `w − zw` and so the result.
            ("MatMulInteger", DataType::U8 | DataType::I8) => {
                let base = wname
                    .strip_suffix("_quantized")
                    .with_context(|| format!("unexpected quantized weight name {wname}"))?;
                let zp_name = node
                    .inputs
                    .get(3)
                    .context("MatMulInteger without zero point")?;
                let scales = g.get(&format!("{base}_scale"))?.to_f32()?;
                let zp = g.get(zp_name)?;
                if zp.dtype != w.dtype {
                    bail!("weight {wname}: zero point of type {:?}", zp.dtype);
                }
                let zps = zp.to_u8_shifted()?;
                let w = match (scales.len(), zps.len()) {
                    (1, 1) => {
                        let q = QParams {
                            scale: scales[0],
                            zero_point: zps[0],
                        };
                        PackedWeights::pack(&w.to_u8_shifted()?, k, n, q, isa)
                    }
                    (s, z) if s == n && z == n => PackedWeights::pack_per_column(
                        &w.to_u8_shifted()?,
                        k,
                        n,
                        &scales,
                        &zps,
                        isa,
                    ),
                    (s, z) => {
                        bail!("weight {wname}: {s} scales and {z} zero points for {n} columns")
                    }
                };
                Ok(Self::Quant { w, bias: bias_v })
            }
            (op, dt) => bail!("unsupported {op} weight of type {dt:?} under {prefix}"),
        }
    }

    pub(crate) fn is_quant(&self) -> bool {
        matches!(self, Self::Quant { .. })
    }

    /// `(inputs, outputs)`.
    pub(crate) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Quant { w, .. } => (w.k, w.n),
            #[cfg(feature = "fp32-reference")]
            Self::F32 { w, .. } => {
                let [k, n] = w.dims();
                (k, n)
            }
        }
    }
}

pub(crate) struct LayerNorm {
    #[cfg(feature = "fp32-reference")]
    pub(crate) gamma: Tensor<1>,
    #[cfg(feature = "fp32-reference")]
    pub(crate) beta: Tensor<1>,
    /// The same values as plain slices, for the fused kernels.
    pub(crate) g: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

impl LayerNorm {
    pub(crate) fn load(g: &OnnxGraph, name: &str) -> Result<Self> {
        let gamma = g.get(&format!("{name}.weight"))?.to_f32()?;
        let beta = g.get(&format!("{name}.bias"))?.to_f32()?;
        let n = gamma.len();
        #[cfg(not(feature = "fp32-reference"))]
        let _ = n;
        Ok(Self {
            #[cfg(feature = "fp32-reference")]
            gamma: from_vec(gamma.clone(), [n]),
            #[cfg(feature = "fp32-reference")]
            beta: from_vec(beta.clone(), [n]),
            g: gamma,
            b: beta,
        })
    }

    #[cfg(feature = "fp32-reference")]
    pub(crate) fn forward(&self, x: Tensor<2>, eps: f64) -> Tensor<2> {
        module::layer_norm(x, self.gamma.clone(), Some(self.beta.clone()), eps)
    }
}

/// Each sequence's length under a right-padded `[batch, seq]` mask.
pub(crate) fn right_padded_lens(batch: usize, seq: usize, mask: &[u32]) -> Result<Vec<usize>> {
    let mut lens = Vec::with_capacity(batch);
    for row in mask.chunks_exact(seq.max(1)).take(batch) {
        let len = row.iter().take_while(|&&v| v != 0).count();
        if row[len..].iter().any(|&v| v != 0) {
            bail!("attention mask is not right-padded");
        }
        lens.push(len);
    }
    // `seq == 0`: every sequence is empty.
    lens.resize(batch, 0);
    Ok(lens)
}
