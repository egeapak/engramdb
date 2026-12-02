//! Single-thread int8 GEMM throughput per kernel (development aid).
use engram_burn::kernels::qgemm::{pad_k, qgemm_panels, Isa, PackedWeights, QuantizedRows};
use engram_burn::kernels::quant::QParams;
use std::time::Instant;

fn main() {
    let (m, k, n) = (192usize, 384usize, 1536usize);
    let kp = pad_k(k);
    let w: Vec<u8> = (0..k * n).map(|i| ((i * 7919) % 251) as u8).collect();
    let a: Vec<u8> = (0..m * kp).map(|i| ((i * 104729) % 241) as u8).collect();
    let row_sums: Vec<i32> = a
        .chunks(kp)
        .map(|r| r.iter().map(|&v| i32::from(v)).sum())
        .collect();
    let q = QParams {
        scale: 0.01,
        zero_point: 128,
    };
    let row_q = vec![q; m];
    let qa = QuantizedRows {
        data: &a,
        row_sums: &row_sums,
        m,
        row_q: &row_q,
    };
    let mut out = vec![0f32; m * n];
    for isa in Isa::available() {
        let pw = PackedWeights::pack(&w, k, n, q, isa);
        let mut best = f64::MAX;
        for _ in 0..30 {
            let t = Instant::now();
            unsafe { qgemm_panels(&qa, &pw, None, out.as_mut_ptr(), 0, pw.panels()) };
            best = best.min(t.elapsed().as_secs_f64());
        }
        let gmac = (m * k * n) as f64 / best / 1e9;
        println!("{isa:?}: {:.3} ms, {gmac:.1} GMAC/s", best * 1e3);
    }
}
