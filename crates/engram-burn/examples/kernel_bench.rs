//! Times single kernels on synthetic data (development aid).
use std::time::Instant;

use engram_burn::kernels::attention::{head, scratch_len, AttnShape};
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
}
