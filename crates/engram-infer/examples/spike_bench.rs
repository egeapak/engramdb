//! Multi-architecture benchmark for `engram-infer` (`fearless_simd`, zero `unsafe`):
//! - MiniLM-L12 (12L, H=384, A=12, I=1536, LayerNorm + GELU)
//! - MiniLM-L6  (6L,  H=384, A=12, I=1536, LayerNorm + GELU)
//! - Jina-Turbo (6L,  H=384, A=12, I=1536, ALiBi + 1-logit rerank head)
//! - T5-small   (6L,  H=512, A=8,  I=2048, RMSNorm + ReLU + rel-pos bias)
use std::time::Instant;

use engram_infer::kernels::{gelu_in_place, layer_norm_in_place, softmax_in_place};
use engram_infer::{
    alibi_bias, t5_relative_position_bias, Activation, ClassifierHead, EmbeddingTable, Encoder,
    EncoderConfig, EncoderLayer, Linear, LinearScratch, ModelKind, NormKind, NormWeights,
    Workspace,
};

fn best_ms(mut f: impl FnMut(), reps: usize) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn det_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 29 + seed * 43) % 97) as f32 - 48.0) / 120.0)
        .collect()
}

fn build_encoder(cfg: EncoderConfig, num_layers: usize, with_pos: bool) -> Encoder {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let has_beta = matches!(cfg.norm, NormKind::LayerNorm { .. });
    let make_norm = |s: usize| NormWeights {
        gamma: vec![1.0; h],
        beta: if has_beta { det_vec(h, s) } else { Vec::new() },
    };
    let layers = (0..num_layers)
        .map(|l| {
            let b = (l + 1) * 10;
            let bias = |n: usize, s: usize| has_beta.then(|| det_vec(n, s));
            EncoderLayer {
                query: Linear::new_f32(h, h, det_vec(h * h, b + 1), bias(h, b + 2)),
                key: Linear::new_f32(h, h, det_vec(h * h, b + 3), bias(h, b + 4)),
                value: Linear::new_f32(h, h, det_vec(h * h, b + 5), bias(h, b + 6)),
                attn_out: Linear::new_f32(h, h, det_vec(h * h, b + 7), bias(h, b + 8)),
                attn_norm: make_norm(b + 9),
                ffn_up: Linear::new_f32(h, inter, det_vec(inter * h, b + 10), bias(inter, b + 11)),
                ffn_down: Linear::new_f32(inter, h, det_vec(h * inter, b + 12), bias(h, b + 13)),
                ffn_norm: make_norm(b + 14),
            }
        })
        .collect();
    Encoder {
        config: cfg,
        word_embeddings: EmbeddingTable::new_f32(h, det_vec(256 * h, 1)),
        position_embeddings: with_pos.then(|| EmbeddingTable::new_f32(h, det_vec(256 * h, 2))),
        token_type_embeddings: None,
        alibi_slopes: None,
        relative: None,
        emb_norm: with_pos.then(|| make_norm(3)),
        layers,
    }
}

fn main() {
    // 1. Elementwise kernels.
    let n = 186 * 1536;
    let src = det_vec(n, 7);
    let mut x = src.clone();
    let gelu_ms = best_ms(
        || {
            x.copy_from_slice(&src);
            gelu_in_place(&mut x);
        },
        30,
    );
    println!(
        "gelu {n} values: {gelu_ms:.3} ms ({:.2} ns/value)",
        gelu_ms * 1e6 / n as f64
    );

    let sc_src = det_vec(186, 8);
    let mut sc = sc_src.clone();
    let sm_ms = best_ms(
        || {
            for _ in 0..186 * 12 {
                sc.copy_from_slice(&sc_src);
                softmax_in_place(&mut sc);
            }
        },
        20,
    );
    println!("softmax 186x12 rows of 186: {sm_ms:.3} ms");

    let gamma = vec![1.0; 384];
    let beta = vec![0.0; 384];
    let ln_src = det_vec(384, 9);
    let mut ln = ln_src.clone();
    let ln_ms = best_ms(
        || {
            for _ in 0..186 {
                ln.copy_from_slice(&ln_src);
                layer_norm_in_place(&mut ln, &gamma, &beta, 1e-12);
            }
        },
        30,
    );
    println!("layer_norm 186x384: {ln_ms:.3} ms");

    let tokens16: Vec<usize> = (0..16).collect();
    let tokens128: Vec<usize> = (0..128).collect();
    let mut ws = Workspace::default();

    // 2. MiniLM-L12 & L6 (BERT).
    let bert_cfg = EncoderConfig {
        hidden_size: 384,
        num_heads: 12,
        intermediate_size: 1536,
        norm: NormKind::LayerNorm { eps: 1e-12 },
        activation: Activation::Gelu,
    };
    let l12_u8 = build_encoder(bert_cfg, 12, true).quantize_u8();
    let l12_engw = l12_u8.to_engw(ModelKind::Bert);
    let l12_load = best_ms(
        || {
            std::hint::black_box(Encoder::from_engw(&l12_engw).unwrap());
        },
        5,
    );
    let l12_q16 = best_ms(
        || {
            std::hint::black_box(l12_u8.embed(&tokens16, None, &mut ws));
        },
        8,
    );
    let l12_d128 = best_ms(
        || {
            std::hint::black_box(l12_u8.embed(&tokens128, None, &mut ws));
        },
        3,
    );
    println!(
        "MiniLM-L12 u8 ({:.1} MiB .engw, load {l12_load:.1} ms): 16-tok={l12_q16:.2} ms, 128-tok={l12_d128:.2} ms",
        l12_engw.len() as f64 / (1024.0 * 1024.0)
    );

    let mut l6_u8 = l12_u8;
    l6_u8.trim_layers(6);
    let l6_q16 = best_ms(
        || {
            std::hint::black_box(l6_u8.embed(&tokens16, None, &mut ws));
        },
        8,
    );
    let l6_d128 = best_ms(
        || {
            std::hint::black_box(l6_u8.embed(&tokens128, None, &mut ws));
        },
        3,
    );
    println!("MiniLM-L6  u8 (trimmed 6L): 16-tok={l6_q16:.2} ms, 128-tok={l6_d128:.2} ms");

    // 3. Jina-Turbo-6L reranker (ALiBi + 1-logit CLS head, 64-tok pair).
    let tokens64: Vec<usize> = (0..64).collect();
    let alibi64 = alibi_bias(12, 64);
    let rerank_head = ClassifierHead::new(
        None,
        Linear::new_f32(384, 1, det_vec(384, 99), Some(vec![0.0])),
        1,
    );
    let mut head_scratch = LinearScratch::default();
    let jina_64 = best_ms(
        || {
            let rows = l6_u8.forward(&tokens64, Some(&alibi64), &mut ws);
            std::hint::black_box(rerank_head.rerank_logit(&rows, 384, &mut head_scratch));
        },
        5,
    );
    println!("Jina-Turbo-6L u8 rerank pair (64 tok, ALiBi): {jina_64:.2} ms/pair");

    // 4. T5-small encoder (6L, H=512, A=8, I=2048, RMSNorm + ReLU + rel-pos bias).
    let t5_cfg = EncoderConfig {
        hidden_size: 512,
        num_heads: 8,
        intermediate_size: 2048,
        norm: NormKind::RmsNorm { eps: 1e-6 },
        activation: Activation::Relu,
    };
    let t5_u8 = build_encoder(t5_cfg, 6, false).quantize_u8();
    let t5_buckets = det_vec(32 * 8, 55);
    let t5_bias64 = t5_relative_position_bias(64, 8, true, 32, 128, &t5_buckets);
    let t5_64 = best_ms(
        || {
            std::hint::black_box(t5_u8.forward(&tokens64, Some(&t5_bias64), &mut ws));
        },
        5,
    );
    println!(
        "T5-small encoder 6L u8 ({:.1} MiB weights, 64 tok): {t5_64:.2} ms",
        t5_u8.layer_weight_bytes() as f64 / (1024.0 * 1024.0)
    );
}
