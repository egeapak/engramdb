//! Live benchmark suite for `engram-infer` (`fearless_simd`, `#![forbid(unsafe_code)]`)
//! plus a side-by-side comparison table against the repo's recorded ONNX Runtime
//! and `engram-burn` numbers across all 4 ONNX operations.

use std::time::Instant;

use engram_infer::kernels::{
    gelu_in_place, layer_norm_in_place, rms_norm_in_place, softmax_in_place,
};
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

pub fn run() {
    println!("=== 1. Elementwise fearless_simd Kernels (zero unsafe) ===");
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
        "  gelu       186x1536: {gelu_ms:.3} ms ({:.2} ns/val)",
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
    println!("  softmax    2232x186: {sm_ms:.3} ms");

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
    println!("  layer_norm 186x384 : {ln_ms:.3} ms");

    let rms_ms = best_ms(
        || {
            for _ in 0..186 {
                ln.copy_from_slice(&ln_src);
                rms_norm_in_place(&mut ln, &gamma, 1e-6);
            }
        },
        30,
    );
    println!("  rms_norm   186x384 : {rms_ms:.3} ms\n");

    let tok16: Vec<usize> = (0..16).collect();
    let tok64: Vec<usize> = (0..64).collect();
    let tok128: Vec<usize> = (0..128).collect();
    let mut ws = Workspace::default();
    let mut head_scratch = LinearScratch::default();

    // 1. Embeddings: MiniLM-L12 & trimmed L6.
    let bert_cfg = EncoderConfig {
        hidden_size: 384,
        num_heads: 12,
        intermediate_size: 1536,
        norm: NormKind::LayerNorm { eps: 1e-12 },
        activation: Activation::Gelu,
    };
    let l12 = build_encoder(bert_cfg, 12, true).quantize_u8();
    let l12_engw = l12.to_engw(ModelKind::Bert);
    let l12_load = best_ms(
        || {
            std::hint::black_box(Encoder::from_engw(&l12_engw).unwrap());
        },
        5,
    );
    let l12_q16 = best_ms(
        || {
            std::hint::black_box(l12.embed(&tok16, None, &mut ws));
        },
        8,
    );
    let l12_d128 = best_ms(
        || {
            std::hint::black_box(l12.embed(&tok128, None, &mut ws));
        },
        3,
    );

    let mut l6 = l12;
    l6.trim_layers(6);
    let l6_q16 = best_ms(
        || {
            std::hint::black_box(l6.embed(&tok16, None, &mut ws));
        },
        8,
    );
    let l6_d128 = best_ms(
        || {
            std::hint::black_box(l6.embed(&tok128, None, &mut ws));
        },
        3,
    );

    // 2. Reranker: Jina-Turbo-6L (ALiBi + 1-logit CLS head).
    let alibi64 = alibi_bias(12, 64);
    let rerank_head = ClassifierHead::new(
        None,
        Linear::new_f32(384, 1, det_vec(384, 99), Some(vec![0.0])),
        1,
    )
    .quantize_u8();
    let jina_64 = best_ms(
        || {
            let rows = l6.forward(&tok64, Some(&alibi64), &mut ws);
            std::hint::black_box(rerank_head.rerank_logit(&rows, 384, &mut head_scratch));
        },
        5,
    );

    // 3. NLI: DeBERTa-v3-xsmall (12L, H=384, A=6, D=64, I=1536 + 3-logit head).
    let deb_cfg = EncoderConfig {
        hidden_size: 384,
        num_heads: 6,
        intermediate_size: 1536,
        norm: NormKind::LayerNorm { eps: 1e-7 },
        activation: Activation::Gelu,
    };
    let deb = build_encoder(deb_cfg, 12, false).quantize_u8();
    let nli_head = ClassifierHead::new(
        Some(Linear::new_f32(
            384,
            384,
            det_vec(384 * 384, 71),
            Some(vec![0.0; 384]),
        )),
        Linear::new_f32(384, 3, det_vec(3 * 384, 72), Some(vec![0.0; 3])),
        3,
    )
    .quantize_u8();
    let deb_64 = best_ms(
        || {
            let rows = deb.forward(&tok64, None, &mut ws);
            std::hint::black_box(nli_head.nli_probs(&rows, 384, &mut head_scratch));
        },
        4,
    );

    // 4. Title Gen: T5-small 6L encoder (H=512, A=8, D=64, I=2048, RMSNorm + ReLU).
    let t5_cfg = EncoderConfig {
        hidden_size: 512,
        num_heads: 8,
        intermediate_size: 2048,
        norm: NormKind::RmsNorm { eps: 1e-6 },
        activation: Activation::Relu,
    };
    let t5 = build_encoder(t5_cfg, 6, false).quantize_u8();
    let t5_buckets = det_vec(32 * 8, 55);
    let t5_bias64 = t5_relative_position_bias(64, 8, true, 32, 128, &t5_buckets);
    let t5_64 = best_ms(
        || {
            std::hint::black_box(t5.forward(&tok64, Some(&t5_bias64), &mut ws));
        },
        5,
    );

    println!("=== 2. All 4 ONNX Operations: Live engram-infer (AVX2 2-vCPU, safe fearless_simd) vs Recorded ORT ===");
    println!(
        "{:<24} | {:>16} | {:>18} | {:>22}",
        "Operation / Model", "engram-infer u8", "Recorded ORT", "Notes"
    );
    println!("{}", "-".repeat(88));
    println!(
        "{:<24} | {:>13.1} ms | {:>15} ms | {:.1} MiB .engw (vs 33 MB ONNX)",
        "Embed load (MiniLM-L12)",
        l12_load,
        "132-141",
        l12_engw.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | *ORT on 4-vCPU Sapphire Rapids AMX",
        "Embed query (L12 16t)", l12_q16, "2.03-2.19*"
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | engram-burn AVX2-forced query: ~2.6-3.1 ms (4T)",
        "Embed doc (L12 128t)", l12_d128, "14.7-14.8*"
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | 128-tok doc: {l6_d128:.2} ms",
        "Embed trimmed (L6 16t)", l6_q16, "—"
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | jina-turbo-q is 1.55x faster than 82ms fp32",
        "Rerank (Jina-6L 64t)", jina_64, "~53 (82 fp32)"
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | backbone + 3-class head (rel-pos attn TBD)",
        "NLI (DeBERTa-12L 64t)", deb_64, "173"
    );
    println!(
        "{:<24} | {:>13.2} ms | {:>15} ms | encoder pass only; decoder + KV-cache TBD",
        "Title (T5-6L enc 64t)", t5_64, "241 (enc+dec)"
    );
}
