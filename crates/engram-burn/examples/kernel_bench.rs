//! Times single kernels on synthetic data (development aid).
use std::time::Instant;

use engram_burn::kernels::attention::{head, head_general, scratch_len, AttnShape, Head};
use engram_burn::kernels::math;

fn best(mut f: impl FnMut(), reps: usize) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64() * 1e3);
    }
    b
}

fn main() {
    let n = 186 * 1536;
    let src: Vec<f32> = (0..n)
        .map(|i| ((i * 7919) % 2001) as f32 / 300.0 - 3.3)
        .collect();
    let mut x = src.clone();
    let t = best(
        || {
            x.copy_from_slice(&src);
            math::gelu(&mut x)
        },
        50,
    );
    println!(
        "gelu {n} values: {t:.3} ms ({:.2} ns/value)",
        t * 1e6 / n as f64
    );

    let s = AttnShape {
        batch: 1,
        seq: 186,
        heads: 12,
        head_dim: 32,
    };
    let m = s.seq * s.hidden();
    let q: Vec<f32> = (0..m)
        .map(|i| ((i * 31) % 97) as f32 / 50.0 - 1.0)
        .collect();
    let k: Vec<f32> = (0..m)
        .map(|i| ((i * 17) % 89) as f32 / 40.0 - 1.0)
        .collect();
    let v: Vec<f32> = (0..m)
        .map(|i| ((i * 13) % 83) as f32 / 30.0 - 1.0)
        .collect();
    let mut out = vec![0f32; m];
    let mut scr = vec![0f32; scratch_len(s)];
    let t = best(
        || {
            for h in 0..12 {
                unsafe { head(s, 0, h, &q, &k, &v, 186, &mut scr, out.as_mut_ptr()) }
            }
        },
        50,
    );
    println!("attention 12 heads × 186 tokens: {t:.3} ms");
    let mut sc: Vec<f32> = (0..186).map(|i| i as f32 / 20.0).collect();
    let t = best(
        || {
            for _ in 0..186 * 12 {
                math::softmax(&mut sc)
            }
        },
        50,
    );
    println!("softmax 186×12 rows of 186: {t:.3} ms");

    // A biased head of 64 (DeBERTa's): 6 heads of 186 tokens.
    let bias: Vec<f32> = (0..186 * 186)
        .map(|i| ((i * 7) % 13) as f32 / 10.0)
        .collect();
    let mut scr = vec![0f32; 2 * 64 * 192 + 4 * 192 + 186 * 65];
    let t = best(
        || {
            for h in 0..6 {
                let a = Head {
                    q: &q,
                    q_stride: 384,
                    k: &k,
                    v: &v,
                    kv_stride: 384,
                    off: h * 64,
                    d: 64,
                    nq: 186,
                    nk: 186,
                    div: 8.0,
                    bias: Some(&bias),
                    alibi: None,
                    causal: None,
                    out_stride: 384,
                };
                unsafe { head_general(&a, &mut scr, out.as_mut_ptr()) }
            }
        },
        50,
    );
    println!("biased attention 6 heads of 64 × 186 tokens: {t:.3} ms");

    // Dynamic activation quantization: 192 × 384 rows (FFN/QKV input).
    let (qm, qk) = (192usize, 384usize);
    let qkp = engram_burn::kernels::qgemm::pad_k(qk);
    let qx: Vec<f32> = (0..qm * qk)
        .map(|i| ((i * 7919) % 2001) as f32 / 300.0 - 3.3)
        .collect();
    let mut qout = vec![0u8; qm * qkp];
    let mut qsums = vec![0i32; qm];
    let t = best(
        || {
            let (lo, hi) = math::min_max(&qx);
            let qp = engram_burn::kernels::quant::params_from_range(lo, hi);
            math::quantize_rows_fast(&qx, qk, qkp, qp.scale, qp.zero_point, &mut qout, &mut qsums);
        },
        100,
    );
    println!("quantize_rows_fast 192×384: {t:.3} ms");

    // Fused residual add + layer norm: 192 × 384.
    let mut ln_out = vec![0f32; qm * qk];
    let ln_g = vec![1.0f32; qk];
    let ln_b = vec![0.01f32; qk];
    let t = best(
        || {
            math::add_layer_norm(&qx, &qx, &ln_g, &ln_b, 1e-12, &mut ln_out);
        },
        100,
    );
    println!("add_layer_norm 192×384: {t:.3} ms");

    // Weight packing: 384 × 1536.
    let pw_src: Vec<u8> = (0..384 * 1536).map(|i| ((i * 7919) % 251) as u8).collect();
    let qp = engram_burn::kernels::quant::QParams {
        scale: 0.01,
        zero_point: 128,
    };
    let isa = engram_burn::kernels::qgemm::Isa::available()
        .into_iter()
        .last()
        .unwrap();
    let t = best(
        || {
            let pw = engram_burn::kernels::qgemm::PackedWeights::pack(&pw_src, 384, 1536, qp, isa);
            std::hint::black_box(pw);
        },
        20,
    );
    println!("PackedWeights::pack 384×1536 ({isa:?}): {t:.3} ms");

    // SpinBarrier: 2000 barriers across 2 threads (mirrors ~20 MiniLM passes).
    let team = engram_burn::team::Team::new(2);
    let t = best(
        || {
            team.run(|m| {
                for _ in 0..2000 {
                    m.sync();
                }
            });
        },
        20,
    );
    println!("SpinBarrier 2000×2T: {t:.3} ms");
}
