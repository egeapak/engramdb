//! Zero-runtime pure-Rust T5 encoder-decoder (`T5ForConditionalGeneration`)
//! inference, KV-cached greedy decoding, `.engw` serialization, and ONNX
//! converter with structural trimming (`--trim-enc-layers`, `--trim-dec-layers`,
//! `--trim-intermediate`, `--quantize-u8`).

use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::convert::ConvertError;
use crate::format::{DType, EngwHeader, EngwReader, EngwWriter, FormatError, ModelKind};
use crate::heads::{t5_relative_position_bias, t5_relative_position_bucket};
use crate::kernels::{
    self, dynamic_quant_params, quantize_u8, rms_norm_in_place, Epilogue, MAX_U8_DOT_K,
};
use crate::onnx_reader::{OnnxDType, OnnxGraph, OnnxTensor};
use crate::transformer::{
    Activation, EmbeddingTable, EncoderConfig, Linear, LinearScratch, NormKind,
};

/// Architectural configuration for a T5 encoder-decoder model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct T5Config {
    pub d_model: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub num_enc_layers: usize,
    pub num_dec_layers: usize,
    pub rel_num_buckets: usize,
    pub rel_max_distance: usize,
    pub norm_eps: f32,
    pub pad_token_id: usize,
    pub eos_token_id: usize,
    pub decoder_start_token_id: usize,
}

impl T5Config {
    pub fn attn_dim(&self) -> usize {
        self.num_heads * self.d_kv
    }
}

/// One T5 encoder block: Pre-RMSNorm self-attention + Pre-RMSNorm ReLU FFN.
#[derive(Debug, Clone)]
pub struct T5EncoderLayer {
    pub attn_norm: Vec<f32>,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub ffn_norm: Vec<f32>,
    pub wi: Linear,
    pub wo: Linear,
}

impl T5EncoderLayer {
    pub fn quantize_u8(&self) -> Self {
        Self {
            attn_norm: self.attn_norm.clone(),
            q: self.q.quantize_u8(),
            k: self.k.quantize_u8(),
            v: self.v.quantize_u8(),
            o: self.o.quantize_u8(),
            ffn_norm: self.ffn_norm.clone(),
            wi: self.wi.quantize_u8(),
            wo: self.wo.quantize_u8(),
        }
    }
}

/// One T5 decoder block: Pre-RMSNorm causal self-attention, Pre-RMSNorm
/// encoder-decoder cross-attention, and Pre-RMSNorm ReLU FFN.
#[derive(Debug, Clone)]
pub struct T5DecoderLayer {
    pub self_attn_norm: Vec<f32>,
    pub self_q: Linear,
    pub self_k: Linear,
    pub self_v: Linear,
    pub self_o: Linear,
    pub cross_attn_norm: Vec<f32>,
    pub cross_q: Linear,
    pub cross_k: Linear,
    pub cross_v: Linear,
    pub cross_o: Linear,
    pub ffn_norm: Vec<f32>,
    pub wi: Linear,
    pub wo: Linear,
}

impl T5DecoderLayer {
    pub fn quantize_u8(&self) -> Self {
        Self {
            self_attn_norm: self.self_attn_norm.clone(),
            self_q: self.self_q.quantize_u8(),
            self_k: self.self_k.quantize_u8(),
            self_v: self.self_v.quantize_u8(),
            self_o: self.self_o.quantize_u8(),
            cross_attn_norm: self.cross_attn_norm.clone(),
            cross_q: self.cross_q.quantize_u8(),
            cross_k: self.cross_k.quantize_u8(),
            cross_v: self.cross_v.quantize_u8(),
            cross_o: self.cross_o.quantize_u8(),
            ffn_norm: self.ffn_norm.clone(),
            wi: self.wi.quantize_u8(),
            wo: self.wo.quantize_u8(),
        }
    }
}

/// Complete T5 encoder-decoder model with tied token embeddings / LM head.
#[derive(Debug, Clone)]
pub struct T5Model {
    pub config: T5Config,
    shared_embeddings: EmbeddingTable,
    /// Precomputed per-row u8 sums of `shared_embeddings` for fast SIMD LM-head argmax.
    shared_row_sums: Vec<i32>,
    pub enc_rel_bias: Vec<f32>,
    pub enc_layers: Vec<T5EncoderLayer>,
    pub enc_final_norm: Vec<f32>,
    pub dec_rel_bias: Vec<f32>,
    pub dec_layers: Vec<T5DecoderLayer>,
    pub dec_final_norm: Vec<f32>,
}

fn compute_emb_row_sums(emb: &EmbeddingTable) -> Vec<i32> {
    match emb {
        EmbeddingTable::F32 { .. } => Vec::new(),
        EmbeddingTable::U8 { dim, data, .. } => {
            let rows = data.len() / (*dim).max(1);
            let mut sums = Vec::with_capacity(rows);
            for r in 0..rows {
                let s: i32 = data[r * dim..(r + 1) * dim]
                    .iter()
                    .map(|&b| i32::from(b))
                    .sum();
                sums.push(s);
            }
            sums
        }
    }
}

impl T5Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: T5Config,
        shared_embeddings: EmbeddingTable,
        enc_rel_bias: Vec<f32>,
        enc_layers: Vec<T5EncoderLayer>,
        enc_final_norm: Vec<f32>,
        dec_rel_bias: Vec<f32>,
        dec_layers: Vec<T5DecoderLayer>,
        dec_final_norm: Vec<f32>,
    ) -> Self {
        let shared_row_sums = compute_emb_row_sums(&shared_embeddings);
        Self {
            config,
            shared_embeddings,
            shared_row_sums,
            enc_rel_bias,
            enc_layers,
            enc_final_norm,
            dec_rel_bias,
            dec_layers,
            dec_final_norm,
        }
    }

    /// Read-only access to the shared token embedding / tied LM-head table.
    pub fn shared_embeddings(&self) -> &EmbeddingTable {
        &self.shared_embeddings
    }

    /// Returns a u8-quantized copy of all projections and the shared embedding table.
    pub fn quantize_u8(&self) -> Self {
        Self::new(
            self.config,
            self.shared_embeddings.quantize_u8(),
            self.enc_rel_bias.clone(),
            self.enc_layers.iter().map(|l| l.quantize_u8()).collect(),
            self.enc_final_norm.clone(),
            self.dec_rel_bias.clone(),
            self.dec_layers.iter().map(|l| l.quantize_u8()).collect(),
            self.dec_final_norm.clone(),
        )
    }

    /// Runs the T5 encoder stack on `input_ids`, returning `[seq_len, d_model]`.
    pub fn encode(&self, input_ids: &[usize]) -> Vec<f32> {
        let seq = input_ids.len();
        let d = self.config.d_model;
        let attn_d = self.config.attn_dim();
        let heads = self.config.num_heads;
        let head_dim = self.config.d_kv;
        let d_ff = self.config.d_ff;
        let eps = self.config.norm_eps;
        if seq == 0 {
            return Vec::new();
        }

        let vocab = self.shared_embeddings.rows();
        let mut hidden = vec![0.0f32; seq * d];
        for (t, &id) in input_ids.iter().enumerate() {
            assert!(
                id < vocab,
                "T5 encoder input token id {id} out of range (vocab={vocab})"
            );
            self.shared_embeddings
                .write_row(id, &mut hidden[t * d..(t + 1) * d]);
        }

        // Compute T5 encoder relative position bias ONCE (shared across all layers).
        let rel_bias = t5_relative_position_bias(
            seq,
            heads,
            true,
            self.config.rel_num_buckets,
            self.config.rel_max_distance,
            &self.enc_rel_bias,
        );

        let mut normed = vec![0.0f32; seq * d];
        let mut q = vec![0.0f32; seq * attn_d];
        let mut k = vec![0.0f32; seq * attn_d];
        let mut v = vec![0.0f32; seq * attn_d];
        let mut attn_ctx = vec![0.0f32; seq * attn_d];
        let mut proj = vec![0.0f32; seq * d];
        let mut ffn_mid = vec![0.0f32; seq * d_ff];
        let mut scratch = LinearScratch::default();

        for layer in &self.enc_layers {
            // 1. Pre-RMSNorm + unscaled multi-head self-attention + residual.
            normed.copy_from_slice(&hidden);
            for t in 0..seq {
                rms_norm_in_place(&mut normed[t * d..(t + 1) * d], &layer.attn_norm, eps);
            }
            layer
                .q
                .forward(&normed, seq, Epilogue::None, &mut scratch, &mut q);
            layer
                .k
                .forward(&normed, seq, Epilogue::None, &mut scratch, &mut k);
            layer
                .v
                .forward(&normed, seq, Epilogue::None, &mut scratch, &mut v);

            // T5 attention does NOT scale QK by 1/sqrt(d_kv).
            t5_full_attention(
                &q,
                &k,
                &v,
                seq,
                seq,
                heads,
                head_dim,
                Some(&rel_bias),
                &mut attn_ctx,
            );

            layer
                .o
                .forward(&attn_ctx, seq, Epilogue::None, &mut scratch, &mut proj);
            kernels::add_in_place(&mut hidden, &proj);

            // 2. Pre-RMSNorm + ReLU FFN + residual.
            normed.copy_from_slice(&hidden);
            for t in 0..seq {
                rms_norm_in_place(&mut normed[t * d..(t + 1) * d], &layer.ffn_norm, eps);
            }
            layer
                .wi
                .forward(&normed, seq, Epilogue::Relu, &mut scratch, &mut ffn_mid);
            layer
                .wo
                .forward(&ffn_mid, seq, Epilogue::None, &mut scratch, &mut proj);
            kernels::add_in_place(&mut hidden, &proj);
        }

        // Final encoder RMSNorm.
        for t in 0..seq {
            rms_norm_in_place(&mut hidden[t * d..(t + 1) * d], &self.enc_final_norm, eps);
        }
        hidden
    }

    /// Runs KV-cached greedy decoding from `input_ids`, returning generated
    /// token IDs (excluding the initial `decoder_start_token_id` and trailing
    /// `eos_token_id`).
    pub fn greedy_decode(&self, input_ids: &[usize], max_new_tokens: usize) -> Vec<usize> {
        if input_ids.is_empty() || max_new_tokens == 0 {
            return Vec::new();
        }
        let enc_hidden = self.encode(input_ids);
        let enc_len = input_ids.len();
        self.greedy_decode_from_encoder(&enc_hidden, enc_len, max_new_tokens)
    }

    /// Runs KV-cached greedy decoding given precomputed `enc_hidden` (`[enc_len, d_model]`).
    pub fn greedy_decode_from_encoder(
        &self,
        enc_hidden: &[f32],
        enc_len: usize,
        max_new_tokens: usize,
    ) -> Vec<usize> {
        if enc_len == 0 || max_new_tokens == 0 {
            return Vec::new();
        }
        let d = self.config.d_model;
        assert_eq!(
            enc_hidden.len(),
            enc_len * d,
            "enc_hidden len {} != enc_len ({enc_len}) * d_model ({d})",
            enc_hidden.len()
        );
        let attn_d = self.config.attn_dim();
        let heads = self.config.num_heads;
        let head_dim = self.config.d_kv;
        let d_ff = self.config.d_ff;
        let eps = self.config.norm_eps;
        let num_dec = self.dec_layers.len();
        let mut scratch = LinearScratch::default();

        // Precompute cross-attention K and V for every decoder layer ONCE.
        let mut cross_k_cache: Vec<Vec<f32>> = Vec::with_capacity(num_dec);
        let mut cross_v_cache: Vec<Vec<f32>> = Vec::with_capacity(num_dec);
        for layer in &self.dec_layers {
            let mut ck = vec![0.0f32; enc_len * attn_d];
            let mut cv = vec![0.0f32; enc_len * attn_d];
            layer
                .cross_k
                .forward(enc_hidden, enc_len, Epilogue::None, &mut scratch, &mut ck);
            layer
                .cross_v
                .forward(enc_hidden, enc_len, Epilogue::None, &mut scratch, &mut cv);
            cross_k_cache.push(ck);
            cross_v_cache.push(cv);
        }

        // Incremental self-attention KV cache per decoder layer: `[step_count, attn_d]`.
        let mut self_k_cache: Vec<Vec<f32>> = (0..num_dec)
            .map(|_| Vec::with_capacity(max_new_tokens * attn_d))
            .collect();
        let mut self_v_cache: Vec<Vec<f32>> = (0..num_dec)
            .map(|_| Vec::with_capacity(max_new_tokens * attn_d))
            .collect();

        let mut h = vec![0.0f32; d];
        let mut normed = vec![0.0f32; d];
        let mut q = vec![0.0f32; attn_d];
        let mut k = vec![0.0f32; attn_d];
        let mut v = vec![0.0f32; attn_d];
        let mut attn_ctx = vec![0.0f32; attn_d];
        let mut proj = vec![0.0f32; d];
        let mut ffn_mid = vec![0.0f32; d_ff];
        let mut scores = Vec::with_capacity(enc_len.max(max_new_tokens));

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut cur_token = self.config.decoder_start_token_id;
        let lm_scale = (d as f32).powf(-0.5);

        for step in 0..max_new_tokens {
            self.shared_embeddings.write_row(cur_token, &mut h);
            let cur_len = step + 1;

            for (li, layer) in self.dec_layers.iter().enumerate() {
                // 1. Pre-RMSNorm + causal incremental self-attention.
                normed.copy_from_slice(&h);
                rms_norm_in_place(&mut normed, &layer.self_attn_norm, eps);
                layer
                    .self_q
                    .forward(&normed, 1, Epilogue::None, &mut scratch, &mut q);
                layer
                    .self_k
                    .forward(&normed, 1, Epilogue::None, &mut scratch, &mut k);
                layer
                    .self_v
                    .forward(&normed, 1, Epilogue::None, &mut scratch, &mut v);
                self_k_cache[li].extend_from_slice(&k);
                self_v_cache[li].extend_from_slice(&v);

                t5_single_query_attention(
                    &q,
                    &self_k_cache[li],
                    &self_v_cache[li],
                    cur_len,
                    heads,
                    head_dim,
                    Some((
                        step,
                        self.config.rel_num_buckets,
                        self.config.rel_max_distance,
                        &self.dec_rel_bias,
                    )),
                    &mut scores,
                    &mut attn_ctx,
                );
                layer
                    .self_o
                    .forward(&attn_ctx, 1, Epilogue::None, &mut scratch, &mut proj);
                kernels::add_in_place(&mut h, &proj);

                // 2. Pre-RMSNorm + encoder-decoder cross-attention (cached K/V).
                normed.copy_from_slice(&h);
                rms_norm_in_place(&mut normed, &layer.cross_attn_norm, eps);
                layer
                    .cross_q
                    .forward(&normed, 1, Epilogue::None, &mut scratch, &mut q);
                t5_single_query_attention(
                    &q,
                    &cross_k_cache[li],
                    &cross_v_cache[li],
                    enc_len,
                    heads,
                    head_dim,
                    None,
                    &mut scores,
                    &mut attn_ctx,
                );
                layer
                    .cross_o
                    .forward(&attn_ctx, 1, Epilogue::None, &mut scratch, &mut proj);
                kernels::add_in_place(&mut h, &proj);

                // 3. Pre-RMSNorm + ReLU FFN.
                normed.copy_from_slice(&h);
                rms_norm_in_place(&mut normed, &layer.ffn_norm, eps);
                layer
                    .wi
                    .forward(&normed, 1, Epilogue::Relu, &mut scratch, &mut ffn_mid);
                layer
                    .wo
                    .forward(&ffn_mid, 1, Epilogue::None, &mut scratch, &mut proj);
                kernels::add_in_place(&mut h, &proj);
            }

            // Final decoder RMSNorm + T5 d_model^-0.5 scaling + tied LM head argmax.
            rms_norm_in_place(&mut h, &self.dec_final_norm, eps);
            for x in &mut h {
                *x *= lm_scale;
            }
            let next_id = self.lm_head_argmax(&h);
            if next_id == self.config.eos_token_id {
                break;
            }
            generated.push(next_id);
            cur_token = next_id;
        }
        generated
    }

    /// Computes `argmax_v (shared_embeddings[v] · h)` using tiled SIMD kernels
    /// (`argmax_u8_rows` / `argmax_f32_rows`), parallelized across coarse
    /// vocabulary chunks.
    pub fn lm_head_argmax(&self, h: &[f32]) -> usize {
        const CHUNK: usize = 512;
        match &self.shared_embeddings {
            EmbeddingTable::F32 { dim, data } => {
                let d = *dim;
                let vocab = data.len() / d;
                if vocab == 0 {
                    return 0;
                }
                #[cfg(feature = "parallel")]
                {
                    let n_chunks = vocab.div_ceil(CHUNK);
                    (0..n_chunks)
                        .into_par_iter()
                        .map(|ci| {
                            let start = ci * CHUNK;
                            let end = (start + CHUNK).min(vocab);
                            let (local_idx, score) = engram_kernels::kernels::math::argmax_f32_rows(
                                &data[start * d..end * d],
                                d,
                                h,
                            );
                            (start + local_idx, score)
                        })
                        .reduce(
                            || (0, f32::NEG_INFINITY),
                            |a, b| {
                                if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                                    b
                                } else {
                                    a
                                }
                            },
                        )
                        .0
                }
                #[cfg(not(feature = "parallel"))]
                {
                    engram_kernels::kernels::math::argmax_f32_rows(data, d, h).0
                }
            }
            EmbeddingTable::U8 { dim, data, .. } => {
                let d = *dim;
                let vocab = data.len() / d;
                if vocab == 0 {
                    return 0;
                }
                let qp_h = dynamic_quant_params(h);
                let mut h_u8 = vec![0u8; d];
                let _sum_h = quantize_u8(h, qp_h, &mut h_u8);
                let zp_h = i32::from(qp_h.zero_point);
                #[cfg(feature = "parallel")]
                {
                    let n_chunks = vocab.div_ceil(CHUNK);
                    (0..n_chunks)
                        .into_par_iter()
                        .map(|ci| {
                            let start = ci * CHUNK;
                            let end = (start + CHUNK).min(vocab);
                            let (local_idx, score) = engram_kernels::kernels::math::argmax_u8_rows(
                                &data[start * d..end * d],
                                &self.shared_row_sums[start..end],
                                d,
                                &h_u8,
                                zp_h,
                            );
                            (start + local_idx, score)
                        })
                        .reduce(
                            || (0, i32::MIN),
                            |a, b| {
                                if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                                    b
                                } else {
                                    a
                                }
                            },
                        )
                        .0
                }
                #[cfg(not(feature = "parallel"))]
                {
                    engram_kernels::kernels::math::argmax_u8_rows(
                        data,
                        &self.shared_row_sums,
                        d,
                        &h_u8,
                        zp_h,
                    )
                    .0
                }
            }
        }
    }

    /// Serializes the full T5 encoder-decoder model into a single `.engw` blob
    /// (`ModelKind::T5Seq2Seq`).
    pub fn to_engw(&self) -> Vec<u8> {
        let hdr = EngwHeader {
            model_kind: ModelKind::T5Seq2Seq,
            config: EncoderConfig {
                hidden_size: self.config.d_model,
                num_heads: self.config.num_heads,
                intermediate_size: self.config.d_ff,
                norm: NormKind::RmsNorm {
                    eps: self.config.norm_eps,
                },
                activation: Activation::Relu,
            },
            num_layers: self.enc_layers.len(),
            flags: 0,
        };
        let mut w = EngwWriter::new(hdr);
        let to_i32 = |v: usize, label: &str| -> i32 {
            i32::try_from(v).unwrap_or_else(|_| panic!("T5 metadata '{label}'={v} overflows i32"))
        };
        let meta = [
            to_i32(self.enc_layers.len(), "num_enc_layers"),
            to_i32(self.dec_layers.len(), "num_dec_layers"),
            to_i32(self.config.d_kv, "d_kv"),
            to_i32(self.config.rel_num_buckets, "rel_num_buckets"),
            to_i32(self.config.rel_max_distance, "rel_max_distance"),
            to_i32(self.config.pad_token_id, "pad_token_id"),
            to_i32(self.config.eos_token_id, "eos_token_id"),
            to_i32(self.config.decoder_start_token_id, "decoder_start_token_id"),
        ];
        w.add_i32("t5.meta", vec![meta.len()], &meta);
        write_embedding(&mut w, "shared.weight", &self.shared_embeddings);
        w.add_f32(
            "enc.rel_bias",
            vec![self.config.rel_num_buckets, self.config.num_heads],
            &self.enc_rel_bias,
        );
        for (i, l) in self.enc_layers.iter().enumerate() {
            let p = format!("enc.l{i}");
            w.add_f32(
                format!("{p}.attn_norm"),
                vec![l.attn_norm.len()],
                &l.attn_norm,
            );
            write_linear(&mut w, &format!("{p}.q"), &l.q);
            write_linear(&mut w, &format!("{p}.k"), &l.k);
            write_linear(&mut w, &format!("{p}.v"), &l.v);
            write_linear(&mut w, &format!("{p}.o"), &l.o);
            w.add_f32(format!("{p}.ffn_norm"), vec![l.ffn_norm.len()], &l.ffn_norm);
            write_linear(&mut w, &format!("{p}.wi"), &l.wi);
            write_linear(&mut w, &format!("{p}.wo"), &l.wo);
        }
        w.add_f32(
            "enc.final_norm",
            vec![self.enc_final_norm.len()],
            &self.enc_final_norm,
        );

        w.add_f32(
            "dec.rel_bias",
            vec![self.config.rel_num_buckets, self.config.num_heads],
            &self.dec_rel_bias,
        );
        for (i, l) in self.dec_layers.iter().enumerate() {
            let p = format!("dec.l{i}");
            w.add_f32(
                format!("{p}.self_attn_norm"),
                vec![l.self_attn_norm.len()],
                &l.self_attn_norm,
            );
            write_linear(&mut w, &format!("{p}.self_q"), &l.self_q);
            write_linear(&mut w, &format!("{p}.self_k"), &l.self_k);
            write_linear(&mut w, &format!("{p}.self_v"), &l.self_v);
            write_linear(&mut w, &format!("{p}.self_o"), &l.self_o);
            w.add_f32(
                format!("{p}.cross_attn_norm"),
                vec![l.cross_attn_norm.len()],
                &l.cross_attn_norm,
            );
            write_linear(&mut w, &format!("{p}.cross_q"), &l.cross_q);
            write_linear(&mut w, &format!("{p}.cross_k"), &l.cross_k);
            write_linear(&mut w, &format!("{p}.cross_v"), &l.cross_v);
            write_linear(&mut w, &format!("{p}.cross_o"), &l.cross_o);
            w.add_f32(format!("{p}.ffn_norm"), vec![l.ffn_norm.len()], &l.ffn_norm);
            write_linear(&mut w, &format!("{p}.wi"), &l.wi);
            write_linear(&mut w, &format!("{p}.wo"), &l.wo);
        }
        w.add_f32(
            "dec.final_norm",
            vec![self.dec_final_norm.len()],
            &self.dec_final_norm,
        );
        w.finish()
    }

    /// Loads a [`T5Model`] from a `.engw` byte slice (`ModelKind::T5Seq2Seq`).
    pub fn from_engw(bytes: &[u8]) -> Result<Self, FormatError> {
        let r = EngwReader::parse(bytes)?;
        let hdr = r.header();
        if hdr.model_kind != ModelKind::T5Seq2Seq {
            return Err(FormatError::InvalidHeader(format!(
                "expected ModelKind::T5Seq2Seq, got {:?}",
                hdr.model_kind
            )));
        }
        let norm_eps = match hdr.config.norm {
            NormKind::RmsNorm { eps } => eps,
            other => {
                return Err(FormatError::InvalidHeader(format!(
                    "T5Seq2Seq requires NormKind::RmsNorm, got {other:?}"
                )));
            }
        };
        if hdr.config.activation != Activation::Relu {
            return Err(FormatError::InvalidHeader(format!(
                "T5Seq2Seq requires Activation::Relu, got {:?}",
                hdr.config.activation
            )));
        }
        let meta = r.get_i32("t5.meta")?;
        if meta.len() != 8 || meta.iter().any(|&v| v < 0) {
            return Err(FormatError::InvalidTensor {
                name: "t5.meta".into(),
                reason: format!("expected 8 non-negative i32 entries, got {meta:?}"),
            });
        }
        let num_enc_layers = meta[0] as usize;
        let num_dec_layers = meta[1] as usize;
        let d_kv = meta[2] as usize;
        let rel_num_buckets = meta[3] as usize;
        let rel_max_distance = meta[4] as usize;
        if num_enc_layers != hdr.num_layers {
            return Err(FormatError::InvalidHeader(format!(
                "t5.meta num_enc_layers ({num_enc_layers}) != header num_layers ({})",
                hdr.num_layers
            )));
        }
        // Each encoder layer has >= 8 tensors and each decoder layer has >= 13 tensors;
        // bounding against tensor_count prevents OOM on crafted headers.
        if num_enc_layers == 0
            || num_dec_layers == 0
            || num_enc_layers > r.tensor_count()
            || num_dec_layers > r.tensor_count()
        {
            return Err(FormatError::InvalidHeader(format!(
                "invalid T5 layer counts enc={num_enc_layers} dec={num_dec_layers} for {} tensors",
                r.tensor_count()
            )));
        }
        if d_kv == 0
            || rel_num_buckets < 2
            || !rel_num_buckets.is_multiple_of(2)
            || rel_max_distance < 2
        {
            return Err(FormatError::InvalidHeader(format!(
                "invalid T5 attention config: d_kv={d_kv}, rel_num_buckets={rel_num_buckets}, rel_max_distance={rel_max_distance}"
            )));
        }
        let attn_d = hdr
            .config
            .num_heads
            .checked_mul(d_kv)
            .ok_or_else(|| FormatError::InvalidHeader("T5 attn_dim overflow".into()))?;
        let expected_rb = rel_num_buckets
            .checked_mul(hdr.config.num_heads)
            .ok_or_else(|| FormatError::InvalidHeader("T5 rel_bias size overflow".into()))?;

        let config = T5Config {
            d_model: hdr.config.hidden_size,
            d_kv,
            num_heads: hdr.config.num_heads,
            d_ff: hdr.config.intermediate_size,
            num_enc_layers,
            num_dec_layers,
            rel_num_buckets,
            rel_max_distance,
            norm_eps,
            pad_token_id: meta[5] as usize,
            eos_token_id: meta[6] as usize,
            decoder_start_token_id: meta[7] as usize,
        };
        let shared_embeddings = read_embedding(&r, "shared.weight", config.d_model)?;
        let vocab = shared_embeddings.rows();
        if config.pad_token_id >= vocab
            || config.eos_token_id >= vocab
            || config.decoder_start_token_id >= vocab
        {
            return Err(FormatError::InvalidHeader(format!(
                "T5 special token id out of range for vocab={vocab}: pad={} eos={} start={}",
                config.pad_token_id, config.eos_token_id, config.decoder_start_token_id
            )));
        }
        let enc_rel_bias = r.get_f32("enc.rel_bias")?;
        if enc_rel_bias.len() != expected_rb {
            return Err(FormatError::InvalidTensor {
                name: "enc.rel_bias".into(),
                reason: format!("expected {expected_rb} elems, got {}", enc_rel_bias.len()),
            });
        }
        let _ = attn_d;
        let attn_d = config.attn_dim();
        let mut enc_layers = Vec::with_capacity(config.num_enc_layers);
        for i in 0..config.num_enc_layers {
            let p = format!("enc.l{i}");
            enc_layers.push(T5EncoderLayer {
                attn_norm: read_norm(&r, &format!("{p}.attn_norm"), config.d_model)?,
                q: read_linear(&r, &format!("{p}.q"), config.d_model, attn_d)?,
                k: read_linear(&r, &format!("{p}.k"), config.d_model, attn_d)?,
                v: read_linear(&r, &format!("{p}.v"), config.d_model, attn_d)?,
                o: read_linear(&r, &format!("{p}.o"), attn_d, config.d_model)?,
                ffn_norm: read_norm(&r, &format!("{p}.ffn_norm"), config.d_model)?,
                wi: read_linear(&r, &format!("{p}.wi"), config.d_model, config.d_ff)?,
                wo: read_linear(&r, &format!("{p}.wo"), config.d_ff, config.d_model)?,
            });
        }
        let enc_final_norm = read_norm(&r, "enc.final_norm", config.d_model)?;

        let dec_rel_bias = r.get_f32("dec.rel_bias")?;
        if dec_rel_bias.len() != expected_rb {
            return Err(FormatError::InvalidTensor {
                name: "dec.rel_bias".into(),
                reason: format!("expected {expected_rb} elems, got {}", dec_rel_bias.len()),
            });
        }
        let mut dec_layers = Vec::with_capacity(config.num_dec_layers);
        for i in 0..config.num_dec_layers {
            let p = format!("dec.l{i}");
            dec_layers.push(T5DecoderLayer {
                self_attn_norm: read_norm(&r, &format!("{p}.self_attn_norm"), config.d_model)?,
                self_q: read_linear(&r, &format!("{p}.self_q"), config.d_model, attn_d)?,
                self_k: read_linear(&r, &format!("{p}.self_k"), config.d_model, attn_d)?,
                self_v: read_linear(&r, &format!("{p}.self_v"), config.d_model, attn_d)?,
                self_o: read_linear(&r, &format!("{p}.self_o"), attn_d, config.d_model)?,
                cross_attn_norm: read_norm(&r, &format!("{p}.cross_attn_norm"), config.d_model)?,
                cross_q: read_linear(&r, &format!("{p}.cross_q"), config.d_model, attn_d)?,
                cross_k: read_linear(&r, &format!("{p}.cross_k"), config.d_model, attn_d)?,
                cross_v: read_linear(&r, &format!("{p}.cross_v"), config.d_model, attn_d)?,
                cross_o: read_linear(&r, &format!("{p}.cross_o"), attn_d, config.d_model)?,
                ffn_norm: read_norm(&r, &format!("{p}.ffn_norm"), config.d_model)?,
                wi: read_linear(&r, &format!("{p}.wi"), config.d_model, config.d_ff)?,
                wo: read_linear(&r, &format!("{p}.wo"), config.d_ff, config.d_model)?,
            });
        }
        let dec_final_norm = read_norm(&r, "dec.final_norm", config.d_model)?;

        Ok(Self::new(
            config,
            shared_embeddings,
            enc_rel_bias,
            enc_layers,
            enc_final_norm,
            dec_rel_bias,
            dec_layers,
            dec_final_norm,
        ))
    }
}

/// Unscaled T5 full multi-head attention (`[q_len, heads*head_dim]` × `[kv_len, heads*head_dim]`).
#[allow(clippy::too_many_arguments)]
fn t5_full_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    heads: usize,
    head_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use engram_kernels::kernels::attention::{general_scratch_len, head_general_safe, Head};

    let attn_d = heads * head_dim;
    out.fill(0.0);
    if q_len == 0 || kv_len == 0 || heads == 0 || head_dim == 0 {
        return;
    }
    let scr_len = general_scratch_len(head_dim, kv_len);
    // Write each head directly into its disjoint column range in `out` (single reusable
    // scratch buffer, zero intermediate `h_out` copies).
    let mut scratch = vec![0.0f32; scr_len];
    for h in 0..heads {
        let h_bias = bias.map(|b| {
            let start = h * q_len * kv_len;
            &b[start..start + q_len * kv_len]
        });
        let a = Head {
            q,
            q_stride: attn_d,
            k,
            v,
            kv_stride: attn_d,
            off: h * head_dim,
            d: head_dim,
            nq: q_len,
            nk: kv_len,
            div: 1.0,
            bias: h_bias,
            alibi: None,
            causal: None,
            out_stride: attn_d,
        };
        head_general_safe(&a, &mut scratch, out);
    }
}

/// Unscaled T5 single-query attention (`q: [heads*head_dim]`, `k/v: [kv_len, heads*head_dim]`).
#[allow(clippy::too_many_arguments)]
fn t5_single_query_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    heads: usize,
    head_dim: usize,
    causal_rel_bias: Option<(usize, usize, usize, &[f32])>,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) {
    scores.resize(kv_len, 0.0);
    // Relative position buckets depend only on (j, step), not on head index.
    let buckets: Vec<usize> = if let Some((step, num_buckets, max_dist, _)) = causal_rel_bias {
        (0..kv_len)
            .map(|j| {
                t5_relative_position_bucket(
                    j as isize - step as isize,
                    false,
                    num_buckets,
                    max_dist,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let rb = causal_rel_bias.map(|(_, _, _, r)| r);
    engram_kernels::kernels::attention::single_query_attention(
        q, k, v, kv_len, heads, head_dim, &buckets, rb, scores, out,
    );
}

fn write_embedding(w: &mut EngwWriter, name: &str, emb: &EmbeddingTable) {
    match emb {
        EmbeddingTable::F32 { dim, data } => {
            w.add_f32(name, vec![data.len() / (*dim).max(1), *dim], data);
        }
        EmbeddingTable::U8 { dim, data, qp } => {
            w.add_u8(
                name,
                vec![data.len() / (*dim).max(1), *dim],
                data,
                Some(*qp),
            );
        }
    }
}

fn read_embedding(
    r: &EngwReader<'_>,
    name: &str,
    expected_dim: usize,
) -> Result<EmbeddingTable, FormatError> {
    let info = r
        .info(name)
        .ok_or_else(|| FormatError::MissingTensor(name.to_string()))?;
    if info.dims.len() != 2 || info.dims[0] == 0 || info.dims[1] != expected_dim {
        return Err(FormatError::InvalidTensor {
            name: name.to_string(),
            reason: format!("expected [vocab>0, {expected_dim}], got {:?}", info.dims),
        });
    }
    match info.dtype {
        DType::F32 => Ok(EmbeddingTable::F32 {
            dim: expected_dim,
            data: r.get_f32(name)?,
        }),
        DType::U8 => {
            if expected_dim > MAX_U8_DOT_K {
                return Err(FormatError::InvalidTensor {
                    name: name.to_string(),
                    reason: format!(
                        "u8 embedding dim {expected_dim} exceeds MAX_U8_DOT_K ({MAX_U8_DOT_K})"
                    ),
                });
            }
            let (raw, qp) = r.get_u8(name)?;
            let qp = qp.ok_or_else(|| FormatError::InvalidTensor {
                name: name.to_string(),
                reason: "missing qparams for U8 embedding".into(),
            })?;
            Ok(EmbeddingTable::U8 {
                dim: expected_dim,
                data: raw.to_vec(),
                qp,
            })
        }
        other => Err(FormatError::InvalidTensor {
            name: name.to_string(),
            reason: format!("unsupported embedding dtype {other:?}"),
        }),
    }
}

fn read_norm(r: &EngwReader<'_>, name: &str, dim: usize) -> Result<Vec<f32>, FormatError> {
    let v = r.get_f32(name)?;
    if v.len() != dim {
        return Err(FormatError::InvalidTensor {
            name: name.to_string(),
            reason: format!("expected {dim} norm weights, got {}", v.len()),
        });
    }
    Ok(v)
}

fn write_linear(w: &mut EngwWriter, prefix: &str, l: &Linear) {
    l.write_engw(w, prefix);
}

fn read_linear(
    r: &EngwReader<'_>,
    prefix: &str,
    expected_in: usize,
    expected_out: usize,
) -> Result<Linear, FormatError> {
    Linear::read_engw(r, prefix, expected_in, expected_out)
}

// ---------------------------------------------------------------------------
// ONNX -> T5Model converter with structural trimming
// ---------------------------------------------------------------------------

/// Options controlling T5 ONNX -> `.engw` conversion and structural trimming.
#[derive(Debug, Clone, Default)]
pub struct T5ConvertOptions {
    /// Keep only the first `N` encoder layers (default: all).
    pub trim_enc_layers: Option<usize>,
    /// Keep only the first `N` decoder layers (default: all).
    pub trim_dec_layers: Option<usize>,
    /// Trim FFN `d_ff` to the top-`N` highest-L2-norm neurons (default: all).
    pub trim_intermediate: Option<usize>,
    /// Quantize linear projections & shared embeddings to `u8` (default: false).
    pub quantize_u8: bool,
}

#[derive(Debug, serde::Deserialize)]
struct T5JsonConfig {
    d_model: usize,
    d_kv: usize,
    num_heads: usize,
    d_ff: usize,
    num_layers: usize,
    #[serde(default)]
    num_decoder_layers: Option<usize>,
    #[serde(default = "default_rel_buckets")]
    relative_attention_num_buckets: usize,
    #[serde(default = "default_rel_max_dist")]
    relative_attention_max_distance: usize,
    #[serde(default = "default_t5_eps")]
    layer_norm_epsilon: f32,
    #[serde(default)]
    pad_token_id: usize,
    #[serde(default = "default_eos")]
    eos_token_id: usize,
    #[serde(default)]
    decoder_start_token_id: usize,
}

fn default_rel_buckets() -> usize {
    32
}
fn default_rel_max_dist() -> usize {
    128
}
fn default_t5_eps() -> f32 {
    1e-6
}
fn default_eos() -> usize {
    1
}

/// Imports a HuggingFace/Xenova/Optimum T5 encoder + decoder ONNX pair into a
/// unified [`T5Model`], optionally trimming encoder/decoder depth, FFN width,
/// and quantizing to `u8`.
pub fn import_t5_onnx(
    encoder_onnx: &[u8],
    decoder_onnx: &[u8],
    config_json: &str,
    opts: T5ConvertOptions,
) -> Result<T5Model, ConvertError> {
    let jcfg: T5JsonConfig = serde_json::from_str(config_json)?;
    if jcfg.d_model == 0
        || jcfg.d_kv == 0
        || jcfg.num_heads == 0
        || jcfg.d_ff == 0
        || jcfg.relative_attention_num_buckets < 2
        || !jcfg.relative_attention_num_buckets.is_multiple_of(2)
        || jcfg.relative_attention_max_distance < 2
    {
        return Err(ConvertError::InvalidModel(format!(
            "invalid T5 config.json dimensions: d_model={}, d_kv={}, num_heads={}, d_ff={}, rel_buckets={}, rel_max_dist={}",
            jcfg.d_model,
            jcfg.d_kv,
            jcfg.num_heads,
            jcfg.d_ff,
            jcfg.relative_attention_num_buckets,
            jcfg.relative_attention_max_distance
        )));
    }
    let orig_enc = jcfg.num_layers;
    let orig_dec = jcfg.num_decoder_layers.unwrap_or(jcfg.num_layers);
    if orig_enc == 0 || orig_dec == 0 {
        return Err(ConvertError::InvalidModel(format!(
            "T5 config.json requires >= 1 encoder and decoder layer (got {orig_enc}E+{orig_dec}D)"
        )));
    }
    let keep_enc = match opts.trim_enc_layers {
        Some(n) if n == 0 || n > orig_enc => {
            return Err(ConvertError::InvalidModel(format!(
                "trim_enc_layers={n} out of range 1..={orig_enc}"
            )));
        }
        Some(n) => n,
        None => orig_enc,
    };
    let keep_dec = match opts.trim_dec_layers {
        Some(n) if n == 0 || n > orig_dec => {
            return Err(ConvertError::InvalidModel(format!(
                "trim_dec_layers={n} out of range 1..={orig_dec}"
            )));
        }
        Some(n) => n,
        None => orig_dec,
    };
    let keep_ff = match opts.trim_intermediate {
        Some(n) if n == 0 || n > jcfg.d_ff => {
            return Err(ConvertError::InvalidModel(format!(
                "trim_intermediate={n} out of range 1..={}",
                jcfg.d_ff
            )));
        }
        Some(n) => n,
        None => jcfg.d_ff,
    };

    let enc_graph = OnnxGraph::parse(encoder_onnx)?;
    let dec_graph = OnnxGraph::parse(decoder_onnx)?;

    let d = jcfg.d_model;
    let attn_d = jcfg
        .num_heads
        .checked_mul(jcfg.d_kv)
        .ok_or_else(|| ConvertError::InvalidModel("attn_dim overflow".into()))?;
    let orig_ff = jcfg.d_ff;

    // Shared token embedding `[vocab, d_model]`.
    let shared_f32 = load_maybe_quantized_2d(&enc_graph, "shared.weight")
        .or_else(|_| load_maybe_quantized_2d(&dec_graph, "shared.weight"))?;
    if shared_f32.1 != d || shared_f32.0.is_empty() {
        return Err(ConvertError::InvalidModel(format!(
            "shared.weight dim {} != d_model {d} (or empty)",
            shared_f32.1
        )));
    }
    let vocab = shared_f32.0.len() / d;
    if jcfg.pad_token_id >= vocab
        || jcfg.eos_token_id >= vocab
        || jcfg.decoder_start_token_id >= vocab
    {
        return Err(ConvertError::InvalidModel(format!(
            "T5 special token id out of range for vocab={vocab}: pad={} eos={} start={}",
            jcfg.pad_token_id, jcfg.eos_token_id, jcfg.decoder_start_token_id
        )));
    }
    let shared_emb = EmbeddingTable::F32 {
        dim: d,
        data: shared_f32.0,
    };

    // Relative position biases `[num_buckets, num_heads]`.
    let expected_rb = jcfg
        .relative_attention_num_buckets
        .checked_mul(jcfg.num_heads)
        .ok_or_else(|| ConvertError::InvalidModel("rel_bias size overflow".into()))?;
    let enc_rel_bias = load_maybe_quantized_2d(
        &enc_graph,
        "block.0.layer.0.SelfAttention.relative_attention_bias.weight",
    )
    .or_else(|_| {
        load_maybe_quantized_2d(
            &enc_graph,
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        )
    })?
    .0;
    if enc_rel_bias.len() != expected_rb {
        return Err(ConvertError::InvalidModel(format!(
            "enc relative_attention_bias len {} != {expected_rb}",
            enc_rel_bias.len()
        )));
    }
    let dec_rel_bias = load_maybe_quantized_2d(
        &dec_graph,
        "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
    )
    .or_else(|_| {
        load_maybe_quantized_2d(
            &dec_graph,
            "block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        )
    })?
    .0;
    if dec_rel_bias.len() != expected_rb {
        return Err(ConvertError::InvalidModel(format!(
            "dec relative_attention_bias len {} != {expected_rb}",
            dec_rel_bias.len()
        )));
    }

    let enc_matmuls = index_matmul_weights(&enc_graph);
    let dec_matmuls = index_matmul_weights(&dec_graph);

    let mut enc_layers = Vec::with_capacity(keep_enc);
    for i in 0..keep_enc {
        let attn_norm = load_norm_any(
            &enc_graph,
            &[
                &format!("block.{i}.layer.0.layer_norm.weight"),
                &format!("encoder.block.{i}.layer.0.layer_norm.weight"),
            ],
            d,
        )?;
        let ffn_norm = load_norm_any(
            &enc_graph,
            &[
                &format!("block.{i}.layer.1.layer_norm.weight"),
                &format!("encoder.block.{i}.layer.1.layer_norm.weight"),
            ],
            d,
        )?;
        let q = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/q"),
            d,
            attn_d,
        )?;
        let k = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/k"),
            d,
            attn_d,
        )?;
        let v = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/v"),
            d,
            attn_d,
        )?;
        let o = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/o"),
            attn_d,
            d,
        )?;
        let wi_full = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.1/DenseReluDense/wi"),
            d,
            orig_ff,
        )?;
        let wo_full = load_t5_linear(
            &enc_graph,
            &enc_matmuls,
            &format!("block.{i}/layer.1/DenseReluDense/wo"),
            orig_ff,
            d,
        )?;
        let (wi, wo) = if keep_ff < orig_ff {
            trim_ffn_pair(&wi_full, &wo_full, keep_ff)
        } else {
            (wi_full, wo_full)
        };
        enc_layers.push(T5EncoderLayer {
            attn_norm,
            q,
            k,
            v,
            o,
            ffn_norm,
            wi,
            wo,
        });
    }
    let enc_final_norm = load_norm_any(
        &enc_graph,
        &["final_layer_norm.weight", "encoder.final_layer_norm.weight"],
        d,
    )?;

    let mut dec_layers = Vec::with_capacity(keep_dec);
    for i in 0..keep_dec {
        let self_attn_norm = load_norm_any(
            &dec_graph,
            &[
                &format!("decoder.block.{i}.layer.0.layer_norm.weight"),
                &format!("block.{i}.layer.0.layer_norm.weight"),
            ],
            d,
        )?;
        let cross_attn_norm = load_norm_any(
            &dec_graph,
            &[
                &format!("decoder.block.{i}.layer.1.layer_norm.weight"),
                &format!("block.{i}.layer.1.layer_norm.weight"),
            ],
            d,
        )?;
        let ffn_norm = load_norm_any(
            &dec_graph,
            &[
                &format!("decoder.block.{i}.layer.2.layer_norm.weight"),
                &format!("block.{i}.layer.2.layer_norm.weight"),
            ],
            d,
        )?;
        let self_q = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/q"),
            d,
            attn_d,
        )?;
        let self_k = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/k"),
            d,
            attn_d,
        )?;
        let self_v = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/v"),
            d,
            attn_d,
        )?;
        let self_o = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.0/SelfAttention/o"),
            attn_d,
            d,
        )?;
        let cross_q = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.1/EncDecAttention/q"),
            d,
            attn_d,
        )?;
        let cross_k = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.1/EncDecAttention/k"),
            d,
            attn_d,
        )?;
        let cross_v = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.1/EncDecAttention/v"),
            d,
            attn_d,
        )?;
        let cross_o = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.1/EncDecAttention/o"),
            attn_d,
            d,
        )?;
        let wi_full = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.2/DenseReluDense/wi"),
            d,
            orig_ff,
        )?;
        let wo_full = load_t5_linear(
            &dec_graph,
            &dec_matmuls,
            &format!("block.{i}/layer.2/DenseReluDense/wo"),
            orig_ff,
            d,
        )?;
        let (wi, wo) = if keep_ff < orig_ff {
            trim_ffn_pair(&wi_full, &wo_full, keep_ff)
        } else {
            (wi_full, wo_full)
        };
        dec_layers.push(T5DecoderLayer {
            self_attn_norm,
            self_q,
            self_k,
            self_v,
            self_o,
            cross_attn_norm,
            cross_q,
            cross_k,
            cross_v,
            cross_o,
            ffn_norm,
            wi,
            wo,
        });
    }
    let dec_final_norm = load_norm_any(
        &dec_graph,
        &["decoder.final_layer_norm.weight", "final_layer_norm.weight"],
        d,
    )?;

    let config = T5Config {
        d_model: d,
        d_kv: jcfg.d_kv,
        num_heads: jcfg.num_heads,
        d_ff: keep_ff,
        num_enc_layers: keep_enc,
        num_dec_layers: keep_dec,
        rel_num_buckets: jcfg.relative_attention_num_buckets,
        rel_max_distance: jcfg.relative_attention_max_distance,
        norm_eps: jcfg.layer_norm_epsilon,
        pad_token_id: jcfg.pad_token_id,
        eos_token_id: jcfg.eos_token_id,
        decoder_start_token_id: jcfg.decoder_start_token_id,
    };

    let model = T5Model::new(
        config,
        shared_emb,
        enc_rel_bias,
        enc_layers,
        enc_final_norm,
        dec_rel_bias,
        dec_layers,
        dec_final_norm,
    );
    Ok(if opts.quantize_u8 {
        model.quantize_u8()
    } else {
        model
    })
}

/// Convenience helper: converts a T5 encoder + decoder ONNX pair directly into
/// `.engw` bytes.
pub fn convert_t5_onnx_to_engw(
    encoder_onnx: &[u8],
    decoder_onnx: &[u8],
    config_json: &str,
    opts: T5ConvertOptions,
) -> Result<Vec<u8>, ConvertError> {
    let model = import_t5_onnx(encoder_onnx, decoder_onnx, config_json, opts)?;
    Ok(model.to_engw())
}

/// Maps MatMul / MatMulInteger node names to their weight initializer name.
fn index_matmul_weights(graph: &OnnxGraph) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for node in &graph.nodes {
        if (node.op_type == "MatMulInteger" || node.op_type == "MatMul") && node.inputs.len() >= 2 {
            let w_name = &node.inputs[1];
            if graph.initializers.contains_key(w_name) {
                map.insert(node.name.clone(), w_name.clone());
            }
        }
    }
    map
}

fn load_norm_any(
    graph: &OnnxGraph,
    candidates: &[&str],
    expected_dim: usize,
) -> Result<Vec<f32>, ConvertError> {
    for name in candidates {
        if let Ok(t) = graph.get(name) {
            let v = t.to_f32()?;
            if v.len() != expected_dim {
                return Err(ConvertError::InvalidModel(format!(
                    "norm '{name}' len {} != {expected_dim}",
                    v.len()
                )));
            }
            return Ok(v);
        }
    }
    Err(ConvertError::InvalidModel(format!(
        "missing norm tensor: {}",
        candidates.join(" | ")
    )))
}

/// Loads a 2D tensor `[rows, cols]` that may be stored either as raw `F32` or
/// as `name_quantized` + `name_scale` + `name_zero_point` (`U8` or `I8`,
/// per-tensor or per-column).
fn load_maybe_quantized_2d(
    graph: &OnnxGraph,
    base_name: &str,
) -> Result<(Vec<f32>, usize), ConvertError> {
    if let Ok(t) = graph.get(base_name) {
        if t.dims.len() != 2 {
            return Err(ConvertError::InvalidModel(format!(
                "expected 2D tensor '{base_name}', got {:?}",
                t.dims
            )));
        }
        return Ok((t.to_f32()?, t.dims[1]));
    }
    let q_name = format!("{base_name}_quantized");
    if let Ok(qt) = graph.get(&q_name) {
        let f32_vals = dequantize_tensor_2d(
            graph,
            qt,
            &format!("{base_name}_scale"),
            &format!("{base_name}_zero_point"),
        )?;
        return Ok((f32_vals, qt.dims[1]));
    }
    Err(ConvertError::InvalidModel(format!(
        "missing tensor '{base_name}'"
    )))
}

fn dequantize_tensor_2d(
    graph: &OnnxGraph,
    qt: &OnnxTensor,
    scale_name: &str,
    zp_name: &str,
) -> Result<Vec<f32>, ConvertError> {
    if qt.dims.len() != 2 {
        return Err(ConvertError::InvalidModel(format!(
            "expected 2D quantized tensor '{}', got {:?}",
            qt.name, qt.dims
        )));
    }
    let rows = qt.dims[0];
    let cols = qt.dims[1];
    let scales = graph.get(scale_name)?.to_f32()?;
    let zp_tensor = graph.get(zp_name)?;

    let per_col = scales.len() == cols;
    if !per_col && scales.len() != 1 {
        return Err(ConvertError::InvalidModel(format!(
            "scale '{}' len {} is neither 1 nor cols={cols}",
            scale_name,
            scales.len()
        )));
    }

    let mut out = vec![0.0f32; rows * cols];
    match qt.dtype {
        OnnxDType::U8 => {
            let q = qt.to_u8()?;
            let zps = zp_tensor.to_u8()?;
            if zps.len() != 1 && zps.len() != cols {
                return Err(ConvertError::InvalidModel(format!(
                    "zero_point '{zp_name}' len {} is neither 1 nor cols={cols}",
                    zps.len()
                )));
            }
            let zp_per_col = zps.len() == cols;
            for r in 0..rows {
                for c in 0..cols {
                    let s = if per_col { scales[c] } else { scales[0] };
                    let z = if zp_per_col { zps[c] } else { zps[0] } as i32;
                    out[r * cols + c] = (q[r * cols + c] as i32 - z) as f32 * s;
                }
            }
        }
        OnnxDType::I8 => {
            let q = qt.to_i8()?;
            let zps = zp_tensor.to_i8()?;
            if zps.len() != 1 && zps.len() != cols {
                return Err(ConvertError::InvalidModel(format!(
                    "zero_point '{zp_name}' len {} is neither 1 nor cols={cols}",
                    zps.len()
                )));
            }
            let zp_per_col = zps.len() == cols;
            for r in 0..rows {
                for c in 0..cols {
                    let s = if per_col { scales[c] } else { scales[0] };
                    let z = if zp_per_col { zps[c] } else { zps[0] } as i32;
                    out[r * cols + c] = (q[r * cols + c] as i32 - z) as f32 * s;
                }
            }
        }
        other => {
            return Err(ConvertError::InvalidModel(format!(
                "unsupported quantized dtype {other:?} for '{}'",
                qt.name
            )));
        }
    }
    Ok(out)
}

fn load_t5_linear(
    graph: &OnnxGraph,
    matmuls: &HashMap<String, String>,
    path_substr: &str,
    in_features: usize,
    out_features: usize,
) -> Result<Linear, ConvertError> {
    let needle = format!("{path_substr}/MatMul");
    let matches: Vec<(&String, &String)> = matmuls
        .iter()
        .filter(|(node_name, _)| node_name.contains(&needle))
        .collect();
    let w_name = match matches.as_slice() {
        [] => {
            return Err(ConvertError::InvalidModel(format!(
                "missing node '{needle}'"
            )))
        }
        [(_, w)] => *w,
        many => {
            return Err(ConvertError::InvalidModel(format!(
                "ambiguous node match for '{needle}': {} matches",
                many.len()
            )));
        }
    };

    let wt = graph.get(w_name)?;
    if wt.dims != [in_features, out_features] {
        return Err(ConvertError::InvalidModel(format!(
            "linear '{path_substr}' weight '{w_name}' dims {:?} != [{in_features}, {out_features}]",
            wt.dims
        )));
    }

    // ONNX MatMul stores `[in_features, out_features]`; dequantize to f32 if needed.
    let w_kn = match wt.dtype {
        OnnxDType::F32 => wt.to_f32()?,
        OnnxDType::U8 | OnnxDType::I8 => {
            let stem = w_name.strip_suffix("_quantized").unwrap_or(w_name);
            dequantize_tensor_2d(
                graph,
                wt,
                &format!("{stem}_scale"),
                &format!("{stem}_zero_point"),
            )?
        }
        other => {
            return Err(ConvertError::InvalidModel(format!(
                "unsupported weight dtype {other:?} for '{w_name}'"
            )));
        }
    };

    // Transpose `[in_features, out_features]` -> `[out_features, in_features]` for Linear.
    let mut w_nk = vec![0.0f32; out_features * in_features];
    for r in 0..in_features {
        for c in 0..out_features {
            w_nk[c * in_features + r] = w_kn[r * out_features + c];
        }
    }
    Ok(Linear::new_f32(in_features, out_features, w_nk, None))
}

/// Trims an FFN `(wi: [d_ff, d_model], wo: [d_model, d_ff])` pair to the top
/// `keep_ff` neurons ranked by combined L2 norm (`||wi[j,:]||_2 * ||wo[:,j]||_2`).
fn trim_ffn_pair(wi: &Linear, wo: &Linear, keep_ff: usize) -> (Linear, Linear) {
    let d_model = wi.in_features();
    let d_ff = wi.out_features();
    let (wi_w, _) = wi.to_f32_weights();
    let (wo_w, _) = wo.to_f32_weights();

    let mut scores: Vec<(usize, f32)> = (0..d_ff)
        .map(|j| {
            let wi_sq: f32 = wi_w[j * d_model..(j + 1) * d_model]
                .iter()
                .map(|x| x * x)
                .sum();
            let mut wo_sq = 0.0f32;
            for r in 0..d_model {
                let v = wo_w[r * d_ff + j];
                wo_sq += v * v;
            }
            (j, wi_sq.sqrt() * wo_sq.sqrt())
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<usize> = scores.into_iter().take(keep_ff).map(|(j, _)| j).collect();
    kept.sort_unstable();

    let mut new_wi = Vec::with_capacity(keep_ff * d_model);
    for &j in &kept {
        new_wi.extend_from_slice(&wi_w[j * d_model..(j + 1) * d_model]);
    }
    let mut new_wo = vec![0.0f32; d_model * keep_ff];
    for r in 0..d_model {
        for (new_j, &old_j) in kept.iter().enumerate() {
            new_wo[r * keep_ff + new_j] = wo_w[r * d_ff + old_j];
        }
    }
    (
        Linear::new_f32(d_model, keep_ff, new_wi, None),
        Linear::new_f32(keep_ff, d_model, new_wo, None),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_t5() -> T5Model {
        let cfg = T5Config {
            d_model: 16,
            d_kv: 8,
            num_heads: 2,
            d_ff: 32,
            num_enc_layers: 2,
            num_dec_layers: 2,
            rel_num_buckets: 8,
            rel_max_distance: 16,
            norm_eps: 1e-6,
            pad_token_id: 0,
            eos_token_id: 1,
            decoder_start_token_id: 0,
        };
        let vocab = 64;
        let det = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) * 0.04)
                .collect()
        };
        let lin = |i: usize, o: usize, s: usize| Linear::new_f32(i, o, det(i * o, s), None);
        let shared = EmbeddingTable::F32 {
            dim: cfg.d_model,
            data: det(vocab * cfg.d_model, 1),
        };
        let enc_layers = (0..cfg.num_enc_layers)
            .map(|l| T5EncoderLayer {
                attn_norm: vec![1.0; cfg.d_model],
                q: lin(cfg.d_model, cfg.attn_dim(), 10 + l),
                k: lin(cfg.d_model, cfg.attn_dim(), 20 + l),
                v: lin(cfg.d_model, cfg.attn_dim(), 30 + l),
                o: lin(cfg.attn_dim(), cfg.d_model, 40 + l),
                ffn_norm: vec![1.0; cfg.d_model],
                wi: lin(cfg.d_model, cfg.d_ff, 50 + l),
                wo: lin(cfg.d_ff, cfg.d_model, 60 + l),
            })
            .collect();
        let dec_layers = (0..cfg.num_dec_layers)
            .map(|l| T5DecoderLayer {
                self_attn_norm: vec![1.0; cfg.d_model],
                self_q: lin(cfg.d_model, cfg.attn_dim(), 70 + l),
                self_k: lin(cfg.d_model, cfg.attn_dim(), 80 + l),
                self_v: lin(cfg.d_model, cfg.attn_dim(), 90 + l),
                self_o: lin(cfg.attn_dim(), cfg.d_model, 100 + l),
                cross_attn_norm: vec![1.0; cfg.d_model],
                cross_q: lin(cfg.d_model, cfg.attn_dim(), 110 + l),
                cross_k: lin(cfg.d_model, cfg.attn_dim(), 120 + l),
                cross_v: lin(cfg.d_model, cfg.attn_dim(), 130 + l),
                cross_o: lin(cfg.attn_dim(), cfg.d_model, 140 + l),
                ffn_norm: vec![1.0; cfg.d_model],
                wi: lin(cfg.d_model, cfg.d_ff, 150 + l),
                wo: lin(cfg.d_ff, cfg.d_model, 160 + l),
            })
            .collect();
        T5Model::new(
            cfg,
            shared,
            det(cfg.rel_num_buckets * cfg.num_heads, 2),
            enc_layers,
            vec![1.0; cfg.d_model],
            det(cfg.rel_num_buckets * cfg.num_heads, 3),
            dec_layers,
            vec![1.0; cfg.d_model],
        )
    }

    #[test]
    fn t5_engw_round_trip_f32_and_u8_decode() {
        let model = tiny_t5();
        let input = [5usize, 12, 7, 1];
        let f32_ids = model.greedy_decode(&input, 6);
        assert!(!f32_ids.is_empty() && f32_ids.len() <= 6);

        // F32 .engw round-trip must produce identical tokens.
        let bytes_f32 = model.to_engw();
        let reloaded_f32 = T5Model::from_engw(&bytes_f32).expect("reload f32 T5 engw");
        assert_eq!(reloaded_f32.greedy_decode(&input, 6), f32_ids);

        // U8 .engw round-trip must load cleanly and produce valid token IDs.
        let model_u8 = model.quantize_u8();
        let bytes_u8 = model_u8.to_engw();
        let reloaded_u8 = T5Model::from_engw(&bytes_u8).expect("reload u8 T5 engw");
        let u8_ids = reloaded_u8.greedy_decode(&input, 6);
        assert!(!u8_ids.is_empty() && u8_ids.len() <= 6);
        assert!(bytes_u8.len() < bytes_f32.len());
    }

    #[test]
    fn t5_single_query_attention_matches_full_causal_attention() {
        let heads = 2;
        let head_dim = 8;
        let attn_d = heads * head_dim;
        let seq = 4;
        let rel_buckets = 8;
        let rel_max = 16;
        let det = |n: usize, s: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 13 + s) % 19) as f32 * 0.05 - 0.4)
                .collect()
        };
        let q = det(seq * attn_d, 1);
        let k = det(seq * attn_d, 2);
        let v = det(seq * attn_d, 3);
        let rb = det(rel_buckets * heads, 4);

        let mut bias = t5_relative_position_bias(seq, heads, false, rel_buckets, rel_max, &rb);
        let causal = crate::heads::causal_attention_bias(heads, seq);
        for (b, c) in bias.iter_mut().zip(causal.iter()) {
            *b += *c;
        }
        let mut full_out = vec![0.0f32; seq * attn_d];
        t5_full_attention(
            &q,
            &k,
            &v,
            seq,
            seq,
            heads,
            head_dim,
            Some(&bias),
            &mut full_out,
        );

        let mut scores = Vec::new();
        let mut step_out = vec![0.0f32; attn_d];
        for step in 0..seq {
            t5_single_query_attention(
                &q[step * attn_d..(step + 1) * attn_d],
                &k[..(step + 1) * attn_d],
                &v[..(step + 1) * attn_d],
                step + 1,
                heads,
                head_dim,
                Some((step, rel_buckets, rel_max, &rb)),
                &mut scores,
                &mut step_out,
            );
            for (a, b) in full_out[step * attn_d..(step + 1) * attn_d]
                .iter()
                .zip(step_out.iter())
            {
                assert!((a - b).abs() < 1e-5, "step {step} mismatch: {a} vs {b}");
            }
        }
    }
}
