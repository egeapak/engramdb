//! Criterion (and CodSpeed) benchmarks of the inference kernels, on
//! synthetic data: no model file, no network, no thread pool.
//!
//! `cargo bench -p engram-kernels --bench kernels`
//!
//! The shapes are the ones the local models run: MiniLM-L12 (hidden 384,
//! 12 heads of 32, intermediate 1536), a query of 16 tokens and a document
//! of 128. Every benchmark runs on one thread (`Team::new(1)`), so a number
//! measures the kernel and not the scheduler, and so the CodSpeed CPU
//! simulation (which runs threads one after another) measures the same
//! work as a local run.
//!
//! The int8 kernels take the best instruction set the CPU offers
//! (`Isa::detect`, which honours `ENGRAMDB_BURN_ISA`). Under CodSpeed's CPU
//! simulation that is AVX2: the simulator offers no AVX-512, VNNI or AMX.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use engram_kernels::encoder_pass::{
    run_u8_encoder_pass, PassAttention, PassBuffers, PassFfn, PassNorm, U8LayerRef,
};
use engram_kernels::kernels::attention::{
    general_scratch_len, head, head_general_safe, scratch_len, AttnShape, Head,
};
use engram_kernels::kernels::math;
use engram_kernels::kernels::qgemm::{pad_k, qgemm, Epilogue, Isa, PackedWeights, QuantizedRows};
use engram_kernels::kernels::quant::{params_from_range, QParams};
use engram_kernels::team::Team;

const HIDDEN: usize = 384;
const HEADS: usize = 12;
const INTER: usize = 1536;
const LAYERS: usize = 12;
/// A short query and a typical memory document, in tokens.
const SEQS: [(&str, usize); 2] = [("query16", 16), ("doc128", 128)];

/// Deterministic floats in about `[-3.3, 3.4]`.
fn floats(n: usize, mul: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * mul) % 2001) as f32 / 300.0 - 3.3)
        .collect()
}

fn bytes(n: usize, mul: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * mul) % 251) as u8).collect()
}

const WQ: QParams = QParams {
    scale: 0.01,
    zero_point: 128,
};

/// Quantized activations `[m, k]`, owned.
struct Rows {
    data: Vec<u8>,
    sums: Vec<i32>,
    q: Vec<QParams>,
    m: usize,
}

impl Rows {
    fn new(m: usize, k: usize) -> Self {
        let kp = pad_k(k);
        let data = bytes(m * kp, 104_729);
        let sums = data
            .chunks(kp)
            .map(|r| r.iter().map(|&v| i32::from(v)).sum())
            .collect();
        Self {
            data,
            sums,
            q: vec![WQ; m],
            m,
        }
    }

    fn view(&self) -> QuantizedRows<'_> {
        QuantizedRows {
            data: &self.data,
            row_sums: &self.sums,
            m: self.m,
            row_q: &self.q,
        }
    }
}

fn bench_qgemm(c: &mut Criterion) {
    let isa = Isa::detect();
    let mut g = c.benchmark_group("qgemm");
    // (name, k, n): the attention projections and the two feed-forward ones.
    let shapes = [
        ("proj_384x384", HIDDEN, HIDDEN),
        ("ffn_up_384x1536", HIDDEN, INTER),
        ("ffn_down_1536x384", INTER, HIDDEN),
    ];
    for (seq_name, m) in SEQS {
        for (name, k, n) in shapes {
            let w = PackedWeights::pack(&bytes(k * n, 7919), k, n, WQ, isa);
            let a = Rows::new(m, k);
            let bias = floats(n, 13);
            let mut out = vec![0f32; m * n];
            g.throughput(Throughput::Elements((m * k * n) as u64));
            g.bench_function(BenchmarkId::new(name, seq_name), |b| {
                b.iter(|| {
                    qgemm(
                        black_box(&a.view()),
                        &w,
                        Some(&bias),
                        Epilogue::Plain,
                        &mut out,
                    );
                    black_box(&out);
                })
            });
        }
    }
    // The feed-forward up projection with GELU fused into the epilogue.
    let (m, k, n) = (128, HIDDEN, INTER);
    let w = PackedWeights::pack(&bytes(k * n, 7919), k, n, WQ, isa);
    let a = Rows::new(m, k);
    let bias = floats(n, 13);
    let mut out = vec![0f32; m * n];
    g.throughput(Throughput::Elements((m * k * n) as u64));
    g.bench_function("ffn_up_gelu/doc128", |b| {
        b.iter(|| {
            qgemm(
                black_box(&a.view()),
                &w,
                Some(&bias),
                Epilogue::Gelu,
                &mut out,
            );
            black_box(&out);
        })
    });
    g.finish();

    // Packing runs once per weight at model load, 72 times for MiniLM-L12.
    let mut g = c.benchmark_group("pack");
    let src = bytes(HIDDEN * INTER, 7919);
    g.bench_function("pack_384x1536", |b| {
        b.iter(|| black_box(PackedWeights::pack(black_box(&src), HIDDEN, INTER, WQ, isa)))
    });
    g.finish();
}

fn bench_elementwise(c: &mut Criterion) {
    let mut g = c.benchmark_group("elementwise");
    let m = 128;

    // Dynamic quantization of a projection's input.
    let (k, kp) = (HIDDEN, pad_k(HIDDEN));
    let x = floats(m * k, 7919);
    let mut q = vec![0u8; m * kp];
    let mut sums = vec![0i32; m];
    g.throughput(Throughput::Elements((m * k) as u64));
    g.bench_function("quantize_rows/doc128x384", |b| {
        b.iter(|| {
            let (lo, hi) = math::min_max(black_box(&x));
            let p = params_from_range(lo, hi);
            math::quantize_rows_fast(&x, k, kp, p.scale, p.zero_point, &mut q, &mut sums);
            black_box(&q);
        })
    });

    // Residual add + layer norm, after attention and after the feed-forward.
    let y = floats(m * k, 31);
    let gamma = vec![1.0f32; k];
    let beta = vec![0.01f32; k];
    let mut out = vec![0f32; m * k];
    g.bench_function("add_layer_norm/doc128x384", |b| {
        b.iter(|| {
            math::add_layer_norm(black_box(&x), &y, &gamma, &beta, 1e-12, &mut out);
            black_box(&out);
        })
    });
    // T5's RMS norm.
    g.bench_function("add_rms_norm/doc128x384", |b| {
        b.iter(|| {
            math::add_rms_norm(black_box(&x), &y, &gamma, 1e-6, &mut out);
            black_box(&out);
        })
    });

    // GELU over the feed-forward's intermediate activations.
    let src = floats(m * INTER, 7919);
    let mut buf = src.clone();
    g.throughput(Throughput::Elements((m * INTER) as u64));
    g.bench_function("gelu/doc128x1536", |b| {
        b.iter(|| {
            buf.copy_from_slice(&src);
            math::gelu(black_box(&mut buf));
        })
    });

    // Softmax over a row of attention scores, once per query row and head.
    let row: Vec<f32> = (0..m).map(|i| i as f32 / 20.0).collect();
    let mut rows = row.repeat(HEADS);
    g.throughput(Throughput::Elements((m * HEADS) as u64));
    g.bench_function("softmax/12x128", |b| {
        b.iter(|| {
            for r in rows.chunks_exact_mut(m) {
                r.copy_from_slice(&row);
                math::softmax(black_box(r));
            }
        })
    });

    // T5's tied output layer: the decoder state against every row of the
    // shared embedding table (32,128 rows of 512), once per generated token
    // (`EmbeddingTable::dot_rows` in engram-burn).
    let d = 512;
    let n = 32_128;
    let stored = bytes(n * d, 7919);
    let qv = floats(d, 31);
    let mut scores = vec![0f32; n];
    g.throughput(Throughput::Elements((n * d) as u64));
    g.bench_function("dot_u8_rows/t5_lm_head", |b| {
        b.iter(|| {
            math::dot_u8_rows_f32(black_box(&stored), d, &qv, 0.01, 128, &mut scores);
            black_box(&scores);
        })
    });
    let stored_f = floats(n * d, 7919);
    g.bench_function("dot_f32_rows/t5_lm_head", |b| {
        b.iter(|| {
            math::dot_f32_rows(black_box(&stored_f), d, &qv, &mut scores);
            black_box(&scores);
        })
    });
    g.finish();
}

fn bench_attention(c: &mut Criterion) {
    let mut g = c.benchmark_group("attention");
    for (name, seq) in SEQS {
        // Every head of one MiniLM layer (head size 32, the dedicated kernel).
        let s = AttnShape {
            batch: 1,
            seq,
            heads: HEADS,
            head_dim: 32,
        };
        let m = seq * s.hidden();
        let (q, k, v) = (floats(m, 31), floats(m, 17), floats(m, 13));
        let mut out = vec![0f32; m];
        let mut scr = vec![0f32; scratch_len(s)];
        g.bench_function(BenchmarkId::new("minilm_12x32", name), |b| {
            b.iter(|| {
                for h in 0..HEADS {
                    // SAFETY: `out` holds `seq * hidden` floats, which is what
                    // `head` writes for batch 0; `scr` is `scratch_len(s)`.
                    unsafe {
                        head(
                            s,
                            0,
                            h,
                            black_box(&q),
                            &k,
                            &v,
                            seq,
                            &mut scr,
                            out.as_mut_ptr(),
                        )
                    }
                }
                black_box(&out);
            })
        });

        // The general kernel with a relative-position bias: DeBERTa's
        // 6 heads of 64 (the NLI model; T5-small has 8 heads of 64).
        let bias = (0..seq * seq)
            .map(|i| ((i * 7) % 13) as f32 / 10.0)
            .collect::<Vec<_>>();
        let mut scr = vec![0f32; general_scratch_len(64, seq)];
        g.bench_function(BenchmarkId::new("biased_6x64", name), |b| {
            b.iter(|| {
                for h in 0..6 {
                    let a = Head {
                        q: black_box(&q),
                        q_stride: HIDDEN,
                        k: &k,
                        v: &v,
                        kv_stride: HIDDEN,
                        off: h * 64,
                        d: 64,
                        nq: seq,
                        nk: seq,
                        div: 8.0,
                        bias: Some(&bias),
                        alibi: None,
                        causal: None,
                        out_stride: HIDDEN,
                    };
                    head_general_safe(&a, &mut scr, &mut out);
                }
                black_box(&out);
            })
        });
    }
    g.finish();
}

/// Synthetic MiniLM-L12 weights (the values do not matter for the timing).
struct Layer {
    w: [PackedWeights; 6],
    b: Vec<Vec<f32>>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl Layer {
    fn new(isa: Isa, seed: usize) -> Self {
        let pack = |k: usize, n: usize, mul: usize| {
            PackedWeights::pack(&bytes(k * n, mul + seed), k, n, WQ, isa)
        };
        Self {
            w: [
                pack(HIDDEN, HIDDEN, 7919),
                pack(HIDDEN, HIDDEN, 7927),
                pack(HIDDEN, HIDDEN, 7933),
                pack(HIDDEN, HIDDEN, 7937),
                pack(HIDDEN, INTER, 7949),
                pack(INTER, HIDDEN, 7951),
            ],
            b: [HIDDEN, HIDDEN, HIDDEN, HIDDEN, INTER, HIDDEN]
                .iter()
                .enumerate()
                .map(|(i, &n)| floats(n, 13 + i).iter().map(|v| v * 0.01).collect())
                .collect(),
            gamma: vec![1.0; HIDDEN],
            beta: vec![0.0; HIDDEN],
        }
    }

    fn view(&self) -> U8LayerRef<'_> {
        U8LayerRef {
            query_w: &self.w[0],
            query_b: Some(&self.b[0]),
            key_w: &self.w[1],
            key_b: Some(&self.b[1]),
            value_w: &self.w[2],
            value_b: Some(&self.b[2]),
            attn_out_w: &self.w[3],
            attn_out_b: Some(&self.b[3]),
            attn_norm_gamma: &self.gamma,
            attn_norm_beta: &self.beta,
            ffn_up_w: &self.w[4],
            ffn_up_b: Some(&self.b[4]),
            ffn_down_w: &self.w[5],
            ffn_down_b: Some(&self.b[5]),
            ffn_norm_gamma: &self.gamma,
            ffn_norm_beta: &self.beta,
        }
    }
}

/// A whole MiniLM-L12 forward pass, as the embedding model runs it, minus
/// tokenization and pooling.
fn bench_encoder_pass(c: &mut Criterion) {
    let isa = Isa::detect();
    let layers: Vec<Layer> = (0..LAYERS).map(|i| Layer::new(isa, i)).collect();
    let refs: Vec<U8LayerRef<'_>> = layers.iter().map(Layer::view).collect();
    let team = Team::new(1);
    let gamma = vec![1.0f32; HIDDEN];
    let beta = vec![0.0f32; HIDDEN];
    let mut g = c.benchmark_group("encoder_pass");
    g.sample_size(10);
    let cases: [(&str, &[usize]); 3] = [
        ("minilm_l12/query16", &[16]),
        ("minilm_l12/doc128", &[128]),
        // A packed batch: four documents in one pass.
        ("minilm_l12/batch4x64", &[64, 64, 64, 64]),
    ];
    for (name, lens) in cases {
        let total: usize = lens.iter().sum();
        let src = floats(total * HIDDEN, 7919);
        let mut x = src.clone();
        let mut bufs = PassBuffers::default();
        g.throughput(Throughput::Elements(total as u64));
        g.bench_function(name, |b| {
            b.iter(|| {
                x.copy_from_slice(&src);
                run_u8_encoder_pass(
                    &team,
                    &refs,
                    HIDDEN,
                    HEADS,
                    INTER,
                    PassNorm::LayerNorm { eps: 1e-12 },
                    PassFfn::Fused(Epilogue::Gelu),
                    Some((&gamma, &beta)),
                    black_box(lens),
                    PassAttention::Plain,
                    &mut x,
                    &mut bufs,
                );
                black_box(&x);
            })
        });
    }
    g.finish();
}

/// The stored-vector search kernel: one int8 query against 1,000 stored
/// vectors of 384 values (a cold scan of a small store).
fn bench_dot_i8(c: &mut Criterion) {
    use engram_kernels::kernels::dot_i8::{dot, quantize};
    let mut q = Vec::new();
    quantize(&floats(HIDDEN, 7), &mut q);
    let stored: Vec<Vec<i8>> = (0..1000)
        .map(|i| {
            let mut v = Vec::new();
            quantize(&floats(HIDDEN, 11 + i), &mut v);
            v
        })
        .collect();
    let mut g = c.benchmark_group("dot_i8");
    g.throughput(Throughput::Elements(stored.len() as u64));
    g.bench_function("query_x1000_dim384", |b| {
        b.iter(|| {
            let mut best = i32::MIN;
            for v in &stored {
                best = best.max(dot(black_box(&q), v));
            }
            black_box(best)
        })
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_dot_i8,
    bench_qgemm,
    bench_elementwise,
    bench_attention,
    bench_encoder_pass
);
criterion_main!(benches);
