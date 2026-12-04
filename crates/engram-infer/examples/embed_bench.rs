//! Latency of the `engram-infer` MiniLM embedder on the eval corpus, the same
//! workloads as `engram-burn`'s `burn_bench`: one query, one document, and a
//! batch of 16 documents, tokenization included.
//!
//! `cargo run --release -p engram-infer --example embed_bench`
//!
//! Reads the `.engw` the `engw` provider writes next to the cached ONNX file
//! (`ENGW` overrides the path) and that model's `tokenizer.json`. `ITERS`
//! sets the repetitions, `RAYON_NUM_THREADS` the thread count. The printed
//! digest covers every vector bit, so a change that keeps it kept the output.
//! `BATCH=1` embeds each batch of 16 in one pass.

use std::path::PathBuf;
use std::time::Instant;

use engram_infer::kernels::mean_pool_l2;
use engram_infer::{Encoder, Workspace};
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

fn p50(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Model {
    encoder: Encoder,
    tokenizer: Tokenizer,
    /// `BATCH=1`: embed several texts in one pass (`Encoder::forward_batch`).
    batch: bool,
}

impl Model {
    fn tokens(&self, text: &str) -> (Vec<usize>, Vec<usize>) {
        let enc = self.tokenizer.encode(text, true).expect("tokenize");
        let mut ids = Vec::new();
        let mut types = Vec::new();
        for ((&id, &ty), &m) in enc
            .get_ids()
            .iter()
            .zip(enc.get_type_ids())
            .zip(enc.get_attention_mask())
        {
            if m != 0 {
                ids.push(id as usize);
                types.push(ty as usize);
            }
        }
        (ids, types)
    }

    fn embed(&self, texts: &[&str], ws: &mut Workspace) -> Vec<Vec<f32>> {
        let h = self.encoder.config.hidden_size;
        if self.batch && texts.len() > 1 {
            let toks: Vec<Vec<usize>> = texts.iter().map(|t| self.tokens(t).0).collect();
            let seqs: Vec<&[usize]> = toks.iter().map(Vec::as_slice).collect();
            let rows = self.encoder.forward_batch(&seqs, ws);
            let mut r0 = 0;
            return toks
                .iter()
                .map(|t| {
                    let mut out = vec![0.0f32; h];
                    mean_pool_l2(&rows[r0 * h..(r0 + t.len()) * h], t.len(), h, &mut out);
                    r0 += t.len();
                    out
                })
                .collect();
        }
        texts
            .iter()
            .map(|t| {
                let (ids, types) = self.tokens(t);
                let rows = self
                    .encoder
                    .forward_with_types(&ids, Some(&types), None, ws);
                let mut out = vec![0.0f32; h];
                mean_pool_l2(&rows, ids.len(), h, &mut out);
                out
            })
            .collect()
    }
}

fn main() {
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("HOME"))
                .join(".cache/engramdb/models/models--Xenova--all-MiniLM-L12-v2/snapshots/main")
        });
    let engw = std::env::var("ENGW")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dir.join("onnx/model_uint8.onnx.engw"));
    let t = Instant::now();
    let bytes = std::fs::read(&engw).expect("read .engw (run the engw provider once to create it)");
    let encoder = Encoder::from_engw(&bytes).expect("load .engw");
    let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: 256,
            strategy: TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .expect("truncation");
    let batch = std::env::var("BATCH").as_deref() == Ok("1");
    let model = Model {
        encoder,
        tokenizer,
        batch,
    };
    eprintln!("load {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let data: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/data/embed_eval.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let docs: Vec<String> = data["memories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| format!("{}. {} {}", s(m, "title"), s(m, "summary"), s(m, "content")))
        .collect();
    let queries: Vec<String> = data["queries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| s(q, "text"))
        .collect();
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);

    let mut ws = Workspace::default();
    let t = Instant::now();
    model.embed(&[&queries[0]], &mut ws);
    eprintln!("first call {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    for q in queries.iter().take(5) {
        model.embed(&[q], &mut ws);
    }

    // Output digest: queries one at a time, documents in batches of 16 (the
    // order `burn_bench`'s `ONLY=dump` writes).
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut vecs = Vec::new();
    for q in &queries {
        vecs.extend(model.embed(&[q], &mut ws));
    }
    for c in docs.chunks(16) {
        let r: Vec<&str> = c.iter().map(String::as_str).collect();
        vecs.extend(model.embed(&r, &mut ws));
    }
    for v in &vecs {
        for x in v {
            digest = (digest ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3);
        }
    }
    if let Ok(out) = std::env::var("OUT") {
        std::fs::write(out, serde_json::to_string(&vecs).unwrap()).unwrap();
    }

    let time = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        t.elapsed().as_secs_f64() * 1e3
    };
    let mut tq = Vec::new();
    let mut td = Vec::new();
    let mut tb = Vec::new();
    for _ in 0..iters {
        for q in &queries {
            tq.push(time(&mut || {
                model.embed(&[q], &mut ws);
            }));
        }
        for d in &docs {
            td.push(time(&mut || {
                model.embed(&[d], &mut ws);
            }));
        }
        for c in docs.chunks(16) {
            let r: Vec<&str> = c.iter().map(String::as_str).collect();
            tb.push(time(&mut || {
                model.embed(&r, &mut ws);
            }));
        }
    }
    println!("query p50 {:.2} ms", p50(tq));
    println!("doc p50 {:.2} ms", p50(td.clone()));
    println!("batch16 p50 {:.2} ms", p50(tb));
    println!("all docs {:.1} ms", td.iter().sum::<f64>() / iters as f64);
    println!("digest {digest:016x}");
}
