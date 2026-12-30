//! Reproducible performance & numerical-parity benchmark for `engram-infer`.
//!
//! Usage:
//!   cargo run --release -p engram-infer --example infer_bench -- [path/to/model.engw]
use std::path::PathBuf;
use std::time::Instant;

use engram_infer::{
    Activation, EmbeddingTable, Encoder, EncoderConfig, EncoderLayer, Linear, NormKind,
    NormWeights, Workspace,
};

fn median_ms(mut f: impl FnMut(), warmup: usize, reps: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn synthetic_minilm_l12_u8() -> Encoder {
    let cfg = EncoderConfig {
        hidden_size: 384,
        num_heads: 12,
        intermediate_size: 1536,
        norm: NormKind::LayerNorm { eps: 1e-12 },
        activation: Activation::Gelu,
    };
    let det = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 29 + seed * 43) % 97) as f32 - 48.0) / 120.0)
            .collect()
    };
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let make_norm = |s: usize| NormWeights {
        gamma: vec![1.0; h],
        beta: det(h, s),
    };
    let layers = (0..12)
        .map(|l| {
            let b = (l + 1) * 10;
            EncoderLayer {
                query: Linear::new_f32(h, h, det(h * h, b + 1), Some(det(h, b + 2))).quantize_u8(),
                key: Linear::new_f32(h, h, det(h * h, b + 3), Some(det(h, b + 4))).quantize_u8(),
                value: Linear::new_f32(h, h, det(h * h, b + 5), Some(det(h, b + 6))).quantize_u8(),
                attn_out: Linear::new_f32(h, h, det(h * h, b + 7), Some(det(h, b + 8)))
                    .quantize_u8(),
                attn_norm: make_norm(b + 9),
                ffn_up: Linear::new_f32(h, inter, det(inter * h, b + 10), Some(det(inter, b + 11)))
                    .quantize_u8(),
                ffn_down: Linear::new_f32(inter, h, det(h * inter, b + 12), Some(det(h, b + 13)))
                    .quantize_u8(),
                ffn_norm: make_norm(b + 14),
            }
        })
        .collect();
    Encoder {
        config: cfg,
        word_embeddings: EmbeddingTable::new_f32(h, det(512 * h, 1)).quantize_u8(),
        position_embeddings: Some(EmbeddingTable::new_f32(h, det(512 * h, 2))),
        token_type_embeddings: Some(EmbeddingTable::new_f32(h, det(2 * h, 3))),
        alibi_slopes: None,
        relative: None,
        emb_norm: Some(make_norm(4)),
        layers,
    }
}

fn main() {
    let enc = if let Some(path) = std::env::args().nth(1) {
        let p = PathBuf::from(path);
        let bytes = std::fs::read(&p).expect("read .engw");
        println!("Loaded {}", p.display());
        Encoder::from_engw(&bytes).expect("parse .engw")
    } else {
        println!("Using synthetic MiniLM-L12-u8");
        synthetic_minilm_l12_u8()
    };

    let vocab = enc.word_embeddings.rows();
    let mk_tokens = |len: usize, seed: usize| -> Vec<usize> {
        (0..len)
            .map(|i| ((i * 37 + seed * 13 + 101) % (vocab - 2)) + 1)
            .collect()
    };

    let q10 = mk_tokens(10, 1);
    let d256 = mk_tokens(256, 2);
    let batch16: Vec<Vec<usize>> = (0..16).map(|i| mk_tokens(128, 10 + i)).collect();

    let mut ws = Workspace::default();

    let emb_q10 = enc.embed(&q10, None, &mut ws);
    let q10_ms = median_ms(
        || {
            let _ = enc.embed(&q10, None, &mut ws);
        },
        3,
        15,
    );

    let emb_d256 = enc.embed(&d256, None, &mut ws);
    let d256_ms = median_ms(
        || {
            let _ = enc.embed(&d256, None, &mut ws);
        },
        2,
        7,
    );

    let batch_refs: Vec<&[usize]> = batch16.iter().map(Vec::as_slice).collect();
    let single0 = enc.embed(&batch16[0], None, &mut ws);
    let packed_out = enc.embed_batch(&batch_refs, &mut ws);
    let max_diff = single0
        .iter()
        .zip(&packed_out[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "packed batch diverged from single-seq: max_diff={max_diff}"
    );

    let batch_unbatched_ms = median_ms(
        || {
            for seq in &batch16 {
                let _ = enc.embed(seq, None, &mut ws);
            }
        },
        1,
        3,
    );

    let batch_packed_ms = median_ms(
        || {
            let _ = enc.embed_batch(&batch_refs, &mut ws);
        },
        1,
        3,
    );

    println!(
        "query  (m=10):             {q10_ms:7.2} ms   first4={:.5?}",
        &emb_q10[..4]
    );
    println!(
        "doc    (m=256):            {d256_ms:7.2} ms   first4={:.5?}",
        &emb_d256[..4]
    );
    println!("batch  (16x128 unbatched): {batch_unbatched_ms:7.2} ms");
    println!(
        "batch  (16x128 packed):    {batch_packed_ms:7.2} ms   (max_diff vs single={max_diff:.2e})"
    );

    // Standalone Linear::U8::forward (m=192, k=384, n=1536) — exercises quantize + qgemm.
    let mut scratch = engram_infer::LinearScratch::default();
    let lin_x: Vec<f32> = (0..192 * 384)
        .map(|i| (((i * 7919) % 2001) as f32 / 300.0) - 3.3)
        .collect();
    let mut lin_out = vec![0.0f32; 192 * 1536];
    let lin_ms = median_ms(
        || {
            enc.layers[0].ffn_up.forward(
                &lin_x,
                192,
                engram_infer::Epilogue::Gelu,
                &mut scratch,
                &mut lin_out,
            );
        },
        3,
        15,
    );
    println!("linear_u8_fwd (192x384x1536): {lin_ms:6.2} ms");

    // Synthetic T5-small U8 (6 enc + 6 dec, d=512, heads=8, d_kv=64, d_ff=2048, vocab=32128).
    let t5_cfg = engram_infer::T5Config {
        d_model: 512,
        d_kv: 64,
        num_heads: 8,
        d_ff: 2048,
        num_enc_layers: 2,
        num_dec_layers: 2,
        rel_num_buckets: 32,
        rel_max_distance: 128,
        norm_eps: 1e-6,
        pad_token_id: 0,
        eos_token_id: 1,
        decoder_start_token_id: 0,
    };
    let det = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 29 + seed * 43) % 97) as f32 - 48.0) / 120.0)
            .collect()
    };
    let mk_lin =
        |i: usize, o: usize, s: usize| Linear::new_f32(i, o, det(i * o, s), None).quantize_u8();
    let shared =
        EmbeddingTable::new_f32(t5_cfg.d_model, det(8192 * t5_cfg.d_model, 1)).quantize_u8();
    let enc_layers = (0..t5_cfg.num_enc_layers)
        .map(|l| engram_infer::T5EncoderLayer {
            attn_norm: vec![1.0; t5_cfg.d_model],
            q: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 10 + l),
            k: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 20 + l),
            v: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 30 + l),
            o: mk_lin(t5_cfg.attn_dim(), t5_cfg.d_model, 40 + l),
            ffn_norm: vec![1.0; t5_cfg.d_model],
            wi: mk_lin(t5_cfg.d_model, t5_cfg.d_ff, 50 + l),
            wo: mk_lin(t5_cfg.d_ff, t5_cfg.d_model, 60 + l),
        })
        .collect();
    let dec_layers = (0..t5_cfg.num_dec_layers)
        .map(|l| engram_infer::T5DecoderLayer {
            self_attn_norm: vec![1.0; t5_cfg.d_model],
            self_q: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 70 + l),
            self_k: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 80 + l),
            self_v: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 90 + l),
            self_o: mk_lin(t5_cfg.attn_dim(), t5_cfg.d_model, 100 + l),
            cross_attn_norm: vec![1.0; t5_cfg.d_model],
            cross_q: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 110 + l),
            cross_k: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 120 + l),
            cross_v: mk_lin(t5_cfg.d_model, t5_cfg.attn_dim(), 130 + l),
            cross_o: mk_lin(t5_cfg.attn_dim(), t5_cfg.d_model, 140 + l),
            ffn_norm: vec![1.0; t5_cfg.d_model],
            wi: mk_lin(t5_cfg.d_model, t5_cfg.d_ff, 150 + l),
            wo: mk_lin(t5_cfg.d_ff, t5_cfg.d_model, 160 + l),
        })
        .collect();
    let t5 = engram_infer::T5Model::new(
        t5_cfg,
        shared,
        det(t5_cfg.rel_num_buckets * t5_cfg.num_heads, 2),
        enc_layers,
        vec![1.0; t5_cfg.d_model],
        det(t5_cfg.rel_num_buckets * t5_cfg.num_heads, 3),
        dec_layers,
        vec![1.0; t5_cfg.d_model],
    );
    let t5_in: Vec<usize> = (0..128).map(|i| ((i * 37 + 17) % 8000) + 2).collect();
    let t5_enc_ms = median_ms(
        || {
            let out = t5.encode(&t5_in);
            std::hint::black_box(out);
        },
        1,
        5,
    );
    let t5_gen_ms = median_ms(
        || {
            let out = t5.greedy_decode(&t5_in, 8);
            std::hint::black_box(out);
        },
        1,
        5,
    );
    let h512 = det(t5_cfg.d_model, 99);
    let t5_lm_ms = median_ms(
        || {
            let id = t5.lm_head_argmax(&h512);
            std::hint::black_box(id);
        },
        2,
        10,
    );
    println!("t5_encode (2L, m=128):     {t5_enc_ms:7.2} ms");
    println!("t5_generate (2L, 8 tok):   {t5_gen_ms:7.2} ms");
    println!("t5_lm_head (8192x512):     {t5_lm_ms:7.2} ms");
}
