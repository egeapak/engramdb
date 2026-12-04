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
}
