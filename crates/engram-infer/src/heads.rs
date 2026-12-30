//! Task-specific heads and attention-bias schedules shared across EngramDB's
//! non-embedding models:
//! - Reranker (`jina-reranker-v1-turbo-en`): 1-logit [`ClassifierHead`] + ALiBi.
//! - NLI (`nli-deberta-v3-xsmall`): 3-logit [`ClassifierHead`] + softmax.
//! - Title generation (`t5-small`): T5 relative-position buckets & causal mask.

use crate::format::{EngwHeader, EngwReader, EngwWriter, FormatError, ModelKind};
use crate::kernels::{softmax_in_place, Epilogue};
use crate::transformer::{Encoder, Linear, LinearScratch, Workspace};

/// The probabilities of three NLI logits.
pub fn softmax3(mut logits: [f32; 3]) -> [f32; 3] {
    let max = logits[0].max(logits[1]).max(logits[2]);
    logits = logits.map(|v| (v - max).exp());
    // Divide: `1 / sum` rounds differently, and a probability is compared
    // against a threshold.
    let sum = logits[0] + logits[1] + logits[2];
    logits.map(|e| e / sum)
}

/// Activation between the pooler and the classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolerActivation {
    /// BERT.
    Tanh,
    /// DeBERTa.
    Gelu,
}

/// Classification / scoring head applied to the `[CLS]` (row 0) hidden state.
#[derive(Debug, Clone)]
pub struct ClassifierHead {
    /// Optional dense + [`Self::pooler_activation`] before the classifier.
    pub pooler: Option<Linear>,
    pub pooler_activation: PoolerActivation,
    /// Final projection `[pooler_out_or_hidden -> num_labels]`.
    pub classifier: Linear,
    pub num_labels: usize,
}

impl ClassifierHead {
    pub fn new(pooler: Option<Linear>, classifier: Linear, num_labels: usize) -> Self {
        assert!(num_labels > 0, "num_labels must be > 0");
        assert_eq!(
            classifier.out_features(),
            num_labels,
            "classifier out_features ({}) != num_labels ({num_labels})",
            classifier.out_features()
        );
        if let Some(p) = &pooler {
            assert_eq!(
                p.out_features(),
                classifier.in_features(),
                "pooler out_features ({}) != classifier in_features ({})",
                p.out_features(),
                classifier.in_features()
            );
        }
        Self {
            pooler,
            pooler_activation: PoolerActivation::Tanh,
            classifier,
            num_labels,
        }
    }

    pub fn quantize_u8(&self) -> Self {
        Self {
            pooler: self.pooler.as_ref().map(Linear::quantize_u8),
            classifier: self.classifier.quantize_u8(),
            num_labels: self.num_labels,
            pooler_activation: self.pooler_activation,
        }
    }

    pub fn to_f32(&self) -> Self {
        Self {
            pooler: self.pooler.as_ref().map(Linear::to_f32),
            classifier: self.classifier.to_f32(),
            num_labels: self.num_labels,
            pooler_activation: self.pooler_activation,
        }
    }

    /// Computes raw logits from the `[CLS]` token (first `hidden_size` floats of `hidden_rows`).
    pub fn score_cls(
        &self,
        hidden_rows: &[f32],
        hidden_size: usize,
        scratch: &mut LinearScratch,
    ) -> Vec<f32> {
        assert!(
            hidden_rows.len() >= hidden_size && hidden_size > 0,
            "hidden_rows len {} < hidden_size {hidden_size}",
            hidden_rows.len()
        );
        let cls = &hidden_rows[..hidden_size];
        let mut pooled = Vec::new();
        let feat = if let Some(pooler) = &self.pooler {
            assert_eq!(pooler.in_features(), hidden_size);
            pooled.resize(pooler.out_features(), 0.0);
            match self.pooler_activation {
                PoolerActivation::Tanh => {
                    pooler.forward(cls, 1, Epilogue::None, scratch, &mut pooled);
                    for v in &mut pooled {
                        *v = v.tanh();
                    }
                }
                PoolerActivation::Gelu => {
                    pooler.forward(cls, 1, Epilogue::Gelu, scratch, &mut pooled);
                }
            }
            pooled.as_slice()
        } else {
            assert_eq!(self.classifier.in_features(), hidden_size);
            cls
        };
        let mut logits = vec![0.0f32; self.num_labels];
        self.classifier
            .forward(feat, 1, Epilogue::None, scratch, &mut logits);
        logits
    }

    /// Single-logit reranker score (e.g. `ms-marco-MiniLM-L-6-v2` / `jina-reranker-v1-turbo-en`).
    pub fn rerank_logit(
        &self,
        hidden_rows: &[f32],
        hidden_size: usize,
        scratch: &mut LinearScratch,
    ) -> f32 {
        assert_eq!(self.num_labels, 1, "rerank_logit requires num_labels == 1");
        self.score_cls(hidden_rows, hidden_size, scratch)[0]
    }

    /// 3-class NLI probabilities `[contradiction, entailment, neutral]`.
    pub fn nli_probs(
        &self,
        hidden_rows: &[f32],
        hidden_size: usize,
        scratch: &mut LinearScratch,
    ) -> [f32; 3] {
        assert_eq!(self.num_labels, 3, "nli_probs requires num_labels == 3");
        let mut logits = self.score_cls(hidden_rows, hidden_size, scratch);
        softmax_in_place(&mut logits);
        [logits[0], logits[1], logits[2]]
    }
}

/// Most tokens [`CrossEncoder::score_batch`] packs into one pass, to bound the
/// working memory. Runs of 512 tokens were slower on four threads
/// (`docs/contributors/benchmarks.md`).
pub const PAIR_TOKENS_PER_RUN: usize = 2048;

/// Combined Transformer [`Encoder`] + [`ClassifierHead`] for cross-encoder
/// reranking (`num_labels == 1`) and NLI contradiction detection (`num_labels == 3`).
///
/// Serializes cleanly into standard `.engw` v1 files by appending `head.pooler.*`
/// (optional) and `head.cls.*` tensors alongside the encoder backbone.
#[derive(Debug, Clone)]
pub struct CrossEncoder {
    pub encoder: Encoder,
    pub head: ClassifierHead,
}

impl CrossEncoder {
    pub fn quantize_u8(&self) -> Self {
        Self {
            encoder: self.encoder.quantize_u8(),
            head: self.head.quantize_u8(),
        }
    }

    pub fn to_f32(&self) -> Self {
        Self {
            encoder: self.encoder.to_f32(),
            head: self.head.to_f32(),
        }
    }

    pub fn to_engw(&self, model_kind: ModelKind) -> Vec<u8> {
        let header = EngwHeader {
            model_kind,
            config: self.encoder.config,
            num_layers: self.encoder.layers.len(),
            flags: 0,
        };
        let mut w = EngwWriter::new(header);
        self.encoder.write_engw_tensors(&mut w);
        if let Some(pooler) = &self.head.pooler {
            pooler.write_engw(&mut w, "head.pooler");
        }
        self.head.classifier.write_engw(&mut w, "head.cls");
        w.finish()
    }

    pub fn from_engw(bytes: &[u8]) -> Result<Self, FormatError> {
        let r = EngwReader::parse(bytes)?;
        let encoder = Encoder::from_engw_reader(&r)?;
        let h = encoder.config.hidden_size;

        let (pooler, cls_in) = if let Some(p_info) = r.info("head.pooler.weight") {
            if p_info.dims.len() != 2 || p_info.dims[0] == 0 || p_info.dims[1] != h {
                return Err(FormatError::InvalidTensor {
                    name: "head.pooler.weight".into(),
                    reason: format!("expected [out>0, {h}], got {:?}", p_info.dims),
                });
            }
            let p_out = p_info.dims[0];
            (Some(Linear::read_engw(&r, "head.pooler", h, p_out)?), p_out)
        } else {
            (None, h)
        };

        let cls_info = r
            .info("head.cls.weight")
            .ok_or_else(|| FormatError::MissingTensor("head.cls.weight".into()))?;
        if cls_info.dims.len() != 2 || cls_info.dims[0] == 0 || cls_info.dims[1] != cls_in {
            return Err(FormatError::InvalidTensor {
                name: "head.cls.weight".into(),
                reason: format!("expected [num_labels>0, {cls_in}], got {:?}", cls_info.dims),
            });
        }
        let num_labels = cls_info.dims[0];
        let classifier = Linear::read_engw(&r, "head.cls", cls_in, num_labels)?;
        let mut head = ClassifierHead::new(pooler, classifier, num_labels);
        if r.header().model_kind == ModelKind::DebertaV3 {
            head.pooler_activation = PoolerActivation::Gelu;
        }
        Ok(Self { encoder, head })
    }

    /// Runs the encoder + classification head on a tokenized pair and returns raw logits.
    pub fn score_pair(
        &self,
        token_ids: &[usize],
        token_types: Option<&[usize]>,
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> Vec<f32> {
        let rows = self
            .encoder
            .forward_with_types(token_ids, token_types, attn_bias, ws);
        self.head
            .score_cls(&rows, self.encoder.config.hidden_size, &mut ws.linear)
    }

    /// Raw logits of several tokenized pairs (with their segment ids), in
    /// packed passes of at most [`PAIR_TOKENS_PER_RUN`] tokens. A pair gets the
    /// logits [`Self::score_pair`] gives it alone.
    pub fn score_batch(
        &self,
        pairs: &[(&[usize], Option<&[usize]>)],
        ws: &mut Workspace,
    ) -> Vec<Vec<f32>> {
        let h = self.encoder.config.hidden_size;
        let mut out = Vec::with_capacity(pairs.len());
        let mut rest = pairs;
        while !rest.is_empty() {
            let mut tokens = 0;
            let fit = rest
                .iter()
                .take_while(|(ids, _)| {
                    tokens += ids.len();
                    tokens <= PAIR_TOKENS_PER_RUN
                })
                .count();
            let (run, tail) = rest.split_at(fit.max(1));
            rest = tail;
            let Some(rows) = self.encoder.forward_packed(run, ws) else {
                out.extend(
                    run.iter()
                        .map(|&(ids, types)| self.score_pair(ids, types, None, ws)),
                );
                continue;
            };
            let mut at = 0;
            for (ids, _) in run {
                out.push(self.head.score_cls(&rows[at * h..], h, &mut ws.linear));
                at += ids.len();
            }
        }
        out
    }

    /// Single-logit reranker score for a `(query, document)` token pair.
    pub fn rerank_logit(
        &self,
        token_ids: &[usize],
        token_types: Option<&[usize]>,
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> f32 {
        assert_eq!(
            self.head.num_labels, 1,
            "rerank_logit requires num_labels == 1"
        );
        self.score_pair(token_ids, token_types, attn_bias, ws)[0]
    }

    /// 3-class NLI probabilities `[contradiction, entailment, neutral]`.
    pub fn nli_probs(
        &self,
        token_ids: &[usize],
        token_types: Option<&[usize]>,
        attn_bias: Option<&[f32]>,
        ws: &mut Workspace,
    ) -> [f32; 3] {
        assert_eq!(
            self.head.num_labels, 3,
            "nli_probs requires num_labels == 3"
        );
        let mut logits = self.score_pair(token_ids, token_types, attn_bias, ws);
        softmax_in_place(&mut logits);
        [logits[0], logits[1], logits[2]]
    }
}

/// Computes T5's logarithmic relative-position bucket index (Raffel et al., 2020).
///
/// Uses `unsigned_abs` so even `relative_position == isize::MIN` never overflows.
pub fn t5_relative_position_bucket(
    relative_position: isize,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    assert!(num_buckets >= 2 && max_distance >= 2);
    assert!(
        !bidirectional || num_buckets.is_multiple_of(2),
        "bidirectional T5 relative_position_bucket requires even num_buckets"
    );
    let (bucket, half_buckets, dist) = if bidirectional {
        let half = num_buckets / 2;
        let b = if relative_position > 0 { half } else { 0 };
        (b, half, relative_position.unsigned_abs())
    } else {
        let d = if relative_position < 0 {
            relative_position.unsigned_abs()
        } else {
            0
        };
        (0, num_buckets, d)
    };

    let max_exact = (half_buckets / 2).max(1);
    if dist < max_exact {
        bucket + dist
    } else if max_distance <= max_exact {
        bucket + (half_buckets - 1)
    } else {
        let ratio =
            (dist as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln();
        let val_if_large = max_exact + (ratio * (half_buckets - max_exact) as f32) as usize;
        bucket + val_if_large.min(half_buckets - 1)
    }
}

/// Builds a `[heads, seq_len, seq_len]` T5 relative-position attention bias from
/// `bucket_weights` of shape `[num_buckets, heads]`.
pub fn t5_relative_position_bias(
    seq_len: usize,
    heads: usize,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
    bucket_weights: &[f32],
) -> Vec<f32> {
    assert_eq!(bucket_weights.len(), num_buckets * heads);
    let mut out = vec![0.0f32; heads * seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            let b = t5_relative_position_bucket(
                j as isize - i as isize,
                bidirectional,
                num_buckets,
                max_distance,
            );
            for h in 0..heads {
                out[h * seq_len * seq_len + i * seq_len + j] = bucket_weights[b * heads + h];
            }
        }
    }
    out
}

/// Builds an upper-triangular causal attention bias `[heads, seq_len, seq_len]`
/// (`0.0` for `j <= i`, `f32::NEG_INFINITY` for `j > i`) for decoder self-attention.
pub fn causal_attention_bias(heads: usize, seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * seq_len * seq_len];
    for h in 0..heads {
        let base = h * seq_len * seq_len;
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                out[base + i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::{
        Activation, EmbeddingTable, EncoderConfig, EncoderLayer, NormKind, NormWeights,
    };

    #[test]
    fn reranker_and_nli_classifier_heads_work_f32_and_u8() {
        let h = 16;
        let hidden_rows: Vec<f32> = (0..3 * h).map(|i| (i as f32 - 10.0) / 20.0).collect();

        // 1-logit reranker head (f32 + u8 with fresh LinearScratch::default()).
        let rerank_head = ClassifierHead::new(
            None,
            Linear::new_f32(h, 1, vec![0.1; h], Some(vec![0.25])),
            1,
        );
        let mut scratch = LinearScratch::default();
        let s_f32 = rerank_head.rerank_logit(&hidden_rows, h, &mut scratch);
        let s_u8 =
            rerank_head
                .quantize_u8()
                .rerank_logit(&hidden_rows, h, &mut LinearScratch::default());
        assert!(s_f32.is_finite() && (s_f32 - s_u8).abs() < 0.05);

        // 3-logit NLI head with tanh pooler (f32 + u8).
        let nli_head = ClassifierHead::new(
            Some(Linear::new_f32(h, h, vec![0.05; h * h], Some(vec![0.0; h]))),
            Linear::new_f32(
                h,
                3,
                (0..3 * h).map(|i| (i as f32 - 20.0) / 50.0).collect(),
                Some(vec![0.1, -0.2, 0.3]),
            ),
            3,
        );
        let probs = nli_head.nli_probs(&hidden_rows, h, &mut scratch);
        let probs_u8 =
            nli_head
                .quantize_u8()
                .nli_probs(&hidden_rows, h, &mut LinearScratch::default());
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((probs_u8.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn t5_buckets_edge_cases_and_causal_mask() {
        assert_eq!(t5_relative_position_bucket(0, true, 32, 128), 0);
        let b_pos = t5_relative_position_bucket(5, true, 32, 128);
        let b_neg = t5_relative_position_bucket(-5, true, 32, 128);
        assert!((16..32).contains(&b_pos));
        assert!(b_neg < 16);

        // Extreme negative / small max_distance must not overflow or divide by zero.
        assert_eq!(t5_relative_position_bucket(isize::MIN, true, 32, 128), 15);
        assert_eq!(t5_relative_position_bucket(isize::MIN, false, 32, 128), 31);
        assert_eq!(t5_relative_position_bucket(20, true, 32, 8), 31);

        assert_eq!(t5_relative_position_bucket(10, false, 32, 128), 0);
        assert!(t5_relative_position_bucket(-10, false, 32, 128) > 0);

        let weights = vec![0.1f32; 32 * 4];
        let bias = t5_relative_position_bias(6, 4, true, 32, 128, &weights);
        assert_eq!(bias.len(), 4 * 6 * 6);

        let causal = causal_attention_bias(2, 4);
        assert_eq!(causal[0], 0.0);
        assert_eq!(causal[1], f32::NEG_INFINITY);
        assert_eq!(causal[4], 0.0);
        assert_eq!(causal[5], 0.0);
        assert_eq!(causal[6], f32::NEG_INFINITY);
    }

    #[test]
    fn cross_encoder_engw_round_trip() {
        let h = 16;
        let inter = 32;
        let synth = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(31) + seed * 17) % 83) as f32 - 41.0) * 0.02)
                .collect()
        };
        let mk_lin = |i: usize, o: usize, s: usize| {
            Linear::new_f32(i, o, synth(i * o, s), Some(synth(o, s + 1)))
        };
        let mk_norm = || NormWeights {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };
        let enc = Encoder {
            config: EncoderConfig {
                hidden_size: h,
                num_heads: 2,
                intermediate_size: inter,
                norm: NormKind::LayerNorm { eps: 1e-12 },
                activation: Activation::Gelu,
            },
            word_embeddings: EmbeddingTable::new_f32(h, synth(16 * h, 1)),
            position_embeddings: Some(EmbeddingTable::new_f32(h, synth(16 * h, 2))),
            token_type_embeddings: Some(EmbeddingTable::new_f32(h, synth(2 * h, 3))),
            alibi_slopes: None,
            relative: None,
            emb_norm: Some(mk_norm()),
            layers: vec![EncoderLayer {
                query: mk_lin(h, h, 10),
                key: mk_lin(h, h, 12),
                value: mk_lin(h, h, 14),
                attn_out: mk_lin(h, h, 16),
                attn_norm: mk_norm(),
                ffn_up: mk_lin(h, inter, 18),
                ffn_down: mk_lin(inter, h, 20),
                ffn_norm: mk_norm(),
            }],
        };
        let head = ClassifierHead::new(Some(mk_lin(h, h, 30)), mk_lin(h, 1, 32), 1);
        let ce = CrossEncoder { encoder: enc, head }.quantize_u8();
        let bytes = ce.to_engw(ModelKind::Bert);
        let reloaded = CrossEncoder::from_engw(&bytes).expect("reload CrossEncoder");
        let mut ws = Workspace::default();
        let s1 = ce.rerank_logit(&[1, 3, 5, 2], Some(&[0, 0, 1, 1]), None, &mut ws);
        let s2 = reloaded.rerank_logit(&[1, 3, 5, 2], Some(&[0, 0, 1, 1]), None, &mut ws);
        assert_eq!(
            s1, s2,
            "CrossEncoder .engw round-trip must be bit-identical"
        );
    }

    /// A small JinaBERT-shaped cross-encoder: ALiBi, a gated feed-forward and
    /// weights quantized per output.
    fn jina_like() -> CrossEncoder {
        let (h, inter) = (16, 24);
        let floats = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 31 + seed * 17) % 83) as f32 - 41.0) * 0.02)
                .collect()
        };
        let lin = |k: usize, n: usize, seed: usize, bias: bool| {
            let w: Vec<u8> = (0..k * n)
                .map(|i| ((i * 37 + seed * 11) % 256) as u8)
                .collect();
            let scales: Vec<f32> = (0..n).map(|o| 0.002 + o as f32 * 1e-4).collect();
            let zero_points: Vec<u8> = (0..n).map(|o| (120 + o % 9) as u8).collect();
            let bias = bias.then(|| floats(n, seed));
            Linear::new_u8_per_output(k, n, &w, &scales, &zero_points, bias)
        };
        let norm = || NormWeights {
            gamma: vec![1.0; h],
            beta: vec![0.0; h],
        };
        let layer = |s: usize| EncoderLayer {
            query: lin(h, h, s, true),
            key: lin(h, h, s + 1, true),
            value: lin(h, h, s + 2, true),
            attn_out: lin(h, h, s + 3, true),
            attn_norm: norm(),
            ffn_up: lin(h, 2 * inter, s + 4, false),
            ffn_down: lin(inter, h, s + 5, true),
            ffn_norm: norm(),
        };
        CrossEncoder {
            encoder: Encoder {
                config: EncoderConfig {
                    hidden_size: h,
                    num_heads: 2,
                    intermediate_size: inter,
                    norm: NormKind::LayerNorm { eps: 1e-12 },
                    activation: Activation::GeGlu,
                },
                word_embeddings: EmbeddingTable::new_f32(h, floats(32 * h, 1)).quantize_u8(),
                position_embeddings: None,
                token_type_embeddings: Some(EmbeddingTable::new_f32(h, floats(2 * h, 3))),
                alibi_slopes: Some(vec![-0.5, -0.125]),
                relative: None,
                emb_norm: Some(norm()),
                layers: vec![layer(10), layer(20)],
            },
            head: ClassifierHead::new(Some(lin(h, h, 30, true)), lin(h, 1, 40, true), 1),
        }
    }

    #[test]
    fn a_jinabert_encoder_survives_engw_and_batches() {
        let ce = jina_like();
        let reloaded = CrossEncoder::from_engw(&ce.to_engw(ModelKind::JinaBert)).unwrap();
        assert_eq!(reloaded.encoder.alibi_slopes, ce.encoder.alibi_slopes);
        assert_eq!(reloaded.encoder.config, ce.encoder.config);

        let mut ws = Workspace::default();
        // The last pair is longer than one run may be.
        let long: Vec<usize> = (0..PAIR_TOKENS_PER_RUN + 5).map(|i| i % 32).collect();
        let pairs: [&[usize]; 4] = [&[1, 3, 5, 2], &[7], &[9, 8, 7, 6, 5, 4, 3], &long];
        let batch: Vec<_> = pairs.iter().map(|&ids| (ids, None)).collect();
        let scores = reloaded.score_batch(&batch, &mut ws);
        assert_eq!(scores.len(), pairs.len());
        for (ids, score) in pairs.iter().zip(&scores) {
            let alone = ce.score_pair(ids, None, None, &mut ws);
            assert_eq!(&alone, score, "{} tokens", ids.len());
        }
        assert_ne!(
            ce.score_pair(&[1, 3, 5, 2], None, None, &mut ws),
            ce.score_pair(&[1, 5, 3, 2], None, None, &mut ws),
            "the order of the tokens must matter"
        );
        // The fp32 copy runs the other code path; only the activations'
        // rounding differs.
        let fp32 = ce.to_f32().score_pair(&[1, 3, 5, 2], None, None, &mut ws)[0];
        let uint8 = ce.score_pair(&[1, 3, 5, 2], None, None, &mut ws)[0];
        assert!((fp32 - uint8).abs() < 0.05, "{fp32} {uint8}");
    }

    #[test]
    fn per_output_quantization_survives_selection() {
        let l = &jina_like().encoder.layers[0].query;
        let (w, b) = l.to_f32_weights();
        let k = l.in_features();
        let (rows, rb) = l.select_rows(&[3, 0]).to_f32_weights();
        assert_eq!(rows, [&w[3 * k..4 * k], &w[..k]].concat());
        assert_eq!(
            rb.unwrap(),
            [b.as_ref().unwrap()[3], b.as_ref().unwrap()[0]]
        );
        let (cols, _) = l.select_cols(&[5, 1]).to_f32_weights();
        let expected: Vec<f32> = w.chunks_exact(k).flat_map(|r| [r[5], r[1]]).collect();
        assert_eq!(cols, expected);
    }
}
