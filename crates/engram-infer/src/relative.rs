//! The relative positions of DeBERTa-v3's disentangled attention.
//!
//! The model has one table of relative embeddings. Each layer projects it with
//! its key and query weights; the products do not depend on the input, so they
//! are computed once, when the model loads.

use engram_kernels::encoder_pass::REL_PAD;
use engram_kernels::kernels::math;

use crate::format::{EngwReader, EngwWriter, FormatError};
use crate::transformer::{EncoderLayer, Linear, NormWeights};

/// The fp32 query and key weights (`[in, out]`) that project the relative
/// embeddings in one layer. The biases are those of the layer.
#[derive(Debug, Clone)]
pub struct RelativeWeights {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
}

/// Relative position embeddings and what each layer makes of them.
#[derive(Debug, Clone)]
pub struct RelativePositions {
    span: usize,
    max_len: usize,
    /// `[2 · span, hidden]`, before the norm.
    embeddings: Vec<f32>,
    norm: NormWeights,
    weights: Vec<RelativeWeights>,
    /// The row of each `i − j`, from `−(max_len − 1)` to `max_len − 1`.
    index: Vec<u16>,
    /// Per layer the projected keys and queries, transposed.
    projected: Vec<(Vec<f32>, Vec<f32>)>,
}

impl RelativePositions {
    /// `span` is the model's `position_buckets`, `max_len` its longest input.
    pub fn new(
        span: usize,
        max_len: usize,
        embeddings: Vec<f32>,
        norm: NormWeights,
        norm_eps: f32,
        weights: Vec<RelativeWeights>,
        layers: &[EncoderLayer],
    ) -> Result<Self, String> {
        let hidden = norm.gamma.len();
        // The rows are `u16`, and `log_bucket` divides by half the span.
        if !(2..=16384).contains(&span) || !(2..=65536).contains(&max_len) {
            return Err(format!("position span {span}, longest input {max_len}"));
        }
        if hidden == 0 || norm.beta.len() != hidden || embeddings.len() != 2 * span * hidden {
            return Err(format!(
                "{} relative embedding values for {} rows of {hidden}",
                embeddings.len(),
                2 * span
            ));
        }
        if weights.len() != layers.len() {
            return Err(format!(
                "relative weights of {} layers for {} layers",
                weights.len(),
                layers.len()
            ));
        }
        let mut rel = embeddings.clone();
        math::layer_norm(&mut rel, &norm.gamma, &norm.beta, norm_eps);
        let mut projected = Vec::with_capacity(layers.len());
        for (i, (w, l)) in weights.iter().zip(layers).enumerate() {
            let part = |w: &[f32], of: &Linear| match of.bias() {
                Some(b) if b.len() == hidden && w.len() == hidden * hidden => {
                    Ok(transposed(&project(&rel, w, b), hidden))
                }
                _ => Err(format!("layer {i}: relative weights of the wrong size")),
            };
            projected.push((part(&w.key, &l.key)?, part(&w.query, &l.query)?));
        }
        let (s, m) = (span as i64, max_len as i64);
        let index = (1 - m..m)
            .map(|rel| (log_bucket(rel, s, m) + s).clamp(0, 2 * s - 1) as u16)
            .collect();
        Ok(Self {
            span,
            max_len,
            embeddings,
            norm,
            weights,
            index,
            projected,
        })
    }

    /// The longest input.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    pub(crate) fn rows(&self) -> usize {
        2 * self.span
    }

    pub(crate) fn index(&self) -> &[u16] {
        &self.index
    }

    pub(crate) fn projected(&self) -> Vec<(&[f32], &[f32])> {
        self.projected
            .iter()
            .map(|(k, q)| (k.as_slice(), q.as_slice()))
            .collect()
    }

    pub(crate) fn write_engw(&self, w: &mut EngwWriter) {
        let h = self.norm.gamma.len();
        w.add_i32(
            "rel.params",
            vec![2],
            &[self.span as i32, self.max_len as i32],
        );
        w.add_f32("rel.emb", vec![self.rows(), h], &self.embeddings);
        w.add_f32("rel.norm.g", vec![h], &self.norm.gamma);
        w.add_f32("rel.norm.b", vec![h], &self.norm.beta);
        for (i, l) in self.weights.iter().enumerate() {
            w.add_f32(format!("l{i}.rel_q"), vec![h, h], &l.query);
            w.add_f32(format!("l{i}.rel_k"), vec![h, h], &l.key);
        }
    }

    /// `None` when the file has no relative positions.
    pub(crate) fn read_engw(
        r: &EngwReader<'_>,
        norm_eps: f32,
        layers: &[EncoderLayer],
    ) -> Result<Option<Self>, FormatError> {
        if r.info("rel.params").is_none() {
            return Ok(None);
        }
        let invalid = |reason: String| FormatError::InvalidTensor {
            name: "rel.params".into(),
            reason,
        };
        let params = r.get_i32("rel.params")?;
        let size = |i: usize| params.get(i).and_then(|&v| usize::try_from(v).ok());
        let (Some(span), Some(max_len), 2) = (size(0), size(1), params.len()) else {
            return Err(invalid(format!("unexpected values {params:?}")));
        };
        let norm = NormWeights {
            gamma: r.get_f32("rel.norm.g")?,
            beta: r.get_f32("rel.norm.b")?,
        };
        let weights = (0..layers.len())
            .map(|i| {
                Ok(RelativeWeights {
                    query: r.get_f32(&format!("l{i}.rel_q"))?,
                    key: r.get_f32(&format!("l{i}.rel_k"))?,
                })
            })
            .collect::<Result<_, FormatError>>()?;
        let embeddings = r.get_f32("rel.emb")?;
        Self::new(span, max_len, embeddings, norm, norm_eps, weights, layers)
            .map(Some)
            .map_err(invalid)
    }
}

/// DeBERTa's log-bucketed relative position (`make_log_bucket_position`), with
/// the ONNX graph's f32 arithmetic: exact within `±span / 2`, logarithmic
/// beyond, up to `max_position`.
fn log_bucket(rel: i64, span: i64, max_position: i64) -> i64 {
    let mid = span / 2;
    let abs = if rel < mid && rel > -mid {
        mid - 1
    } else {
        rel.abs()
    };
    if abs <= mid {
        return rel;
    }
    // ln((max_position − 1) / mid), rounded once to f32 as the exporter
    // stored it.
    let log_ratio = (((max_position - 1) as f64) / mid as f64).ln() as f32;
    let log_pos =
        ((abs as f32 / mid as f32).ln() / log_ratio * (mid - 1) as f32).ceil() + mid as f32;
    (log_pos * rel.signum() as f32) as i64
}

/// `x · w + b` for the rows of `x`, `w` `[n, n]` with `n = b.len()`.
fn project(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let n = b.len();
    let mut out = vec![0f32; x.len()];
    math::matmul_acc(x, n, w, n, &mut out);
    // The graph adds the bias after the multiply.
    for row in out.chunks_exact_mut(n) {
        for (o, &bv) in row.iter_mut().zip(b) {
            *o += bv;
        }
    }
    out
}

/// `[rows, hidden]` → `[hidden][rows + REL_PAD]`.
fn transposed(x: &[f32], hidden: usize) -> Vec<f32> {
    let stride = x.len() / hidden + REL_PAD;
    let mut out = vec![0f32; hidden * stride];
    for (r, row) in x.chunks_exact(hidden).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * stride + r] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_buckets_are_exact_near_and_logarithmic_far() {
        for rel in -128..=128 {
            assert_eq!(log_bucket(rel, 256, 512), rel);
        }
        let far: Vec<i64> = (129..512).map(|r| log_bucket(r, 256, 512)).collect();
        assert!(far.is_sorted() && far[0] >= 129 && far[far.len() - 1] <= 255);
        for rel in 1..512 {
            assert_eq!(log_bucket(-rel, 256, 512), -log_bucket(rel, 256, 512));
        }
    }
}
