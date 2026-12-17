//! Criterion (and CodSpeed) benchmarks of the `engram-infer` encoder (the
//! `engw` embedding provider's engine) on the real MiniLM-L12 model:
//! conversion from ONNX, one query, one document and a batch of 16.
//!
//! `cargo bench -p engram-infer --bench encoder`
//!
//! The model is read from the EngramDB model cache
//! (`ENGRAMDB_MODEL_CACHE_DIR`, else `~/.cache/engramdb/models`) and is
//! converted in memory, the way the `engw` provider converts it; nothing is
//! downloaded or written. A missing model skips the benchmarks with a note,
//! unless `ENGRAMDB_BENCH_REQUIRE_MODELS=1`. One thread unless
//! `ENGRAMDB_BENCH_THREADS` says otherwise. Tokenization is outside the
//! timed part: `engram-burn`'s `models` bench times it with the model.

use std::hint::black_box;
use std::path::{Path, PathBuf};

use criterion::{criterion_group, criterion_main, Criterion};
use engram_infer::kernels::mean_pool_l2;
use engram_infer::{import_bert_onnx, ConvertOptions, Encoder, Workspace};
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

fn cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("ENGRAMDB_MODEL_CACHE_DIR") {
        return PathBuf::from(d);
    }
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    if cfg!(target_os = "macos") {
        home.join("Library/Caches/engramdb/models")
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache"))
            .join("engramdb/models")
    }
}

fn threads() -> usize {
    std::env::var("ENGRAMDB_BENCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

fn token_ids(tok: &Tokenizer, text: &str) -> Vec<usize> {
    let enc = tok.encode(text, true).expect("tokenize");
    enc.get_ids()
        .iter()
        .zip(enc.get_attention_mask())
        .filter(|(_, &m)| m != 0)
        .map(|(&id, _)| id as usize)
        .collect()
}

fn embed_one(enc: &Encoder, ids: &[usize], ws: &mut Workspace) -> Vec<f32> {
    let h = enc.config.hidden_size;
    let rows = enc.forward(ids, None, ws);
    let mut out = vec![0f32; h];
    mean_pool_l2(&rows, ids.len(), h, &mut out);
    out
}

fn bench_encoder(c: &mut Criterion) {
    // Hugging Face's cache layout: `refs/main` names the snapshot directory
    // (a commit hash after a real download, `main` when staged by hand).
    let root = cache_dir().join("models--Xenova--all-MiniLM-L12-v2");
    let rev = std::fs::read_to_string(root.join("refs/main")).unwrap_or_else(|_| "main".into());
    let dir = root.join("snapshots").join(rev.trim());
    let onnx = dir.join("onnx/model_uint8.onnx");
    if !onnx.is_file() || !dir.join("tokenizer.json").is_file() {
        let msg = format!("MiniLM-L12 is not in the model cache ({})", dir.display());
        if std::env::var("ENGRAMDB_BENCH_REQUIRE_MODELS").as_deref() == Ok("1") {
            panic!("{msg}");
        }
        eprintln!("skipping {msg}");
        return;
    }
    let onnx_bytes = std::fs::read(&onnx).expect("read ONNX");
    let config = std::fs::read_to_string(dir.join("config.json")).expect("read config.json");
    let encoder =
        import_bert_onnx(&onnx_bytes, &config, ConvertOptions::default()).expect("convert");
    let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: 256,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .expect("truncation");

    let data: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/data/embed_eval.json"),
        )
        .expect("read examples/data/embed_eval.json"),
    )
    .expect("parse embed_eval.json");
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let docs: Vec<String> = data["memories"]
        .as_array()
        .expect("memories")
        .iter()
        .map(|m| format!("{}. {} {}", s(m, "title"), s(m, "summary"), s(m, "content")))
        .collect();
    let query = token_ids(&tok, data["queries"][0]["text"].as_str().expect("query"));
    let doc = token_ids(&tok, &docs[0]);
    let batch: Vec<Vec<usize>> = docs.iter().take(16).map(|d| token_ids(&tok, d)).collect();
    let batch_refs: Vec<&[usize]> = batch.iter().map(Vec::as_slice).collect();

    let mut ws = Workspace::with_threads(threads());
    let mut g = c.benchmark_group("engw_minilm_l12");
    g.sample_size(10);
    g.bench_function("query", |b| {
        b.iter(|| black_box(embed_one(&encoder, black_box(&query), &mut ws)))
    });
    g.bench_function("doc", |b| {
        b.iter(|| black_box(embed_one(&encoder, black_box(&doc), &mut ws)))
    });
    g.bench_function("batch16", |b| {
        b.iter(|| black_box(encoder.embed_batch(black_box(&batch_refs), &mut ws)))
    });
    g.bench_function("convert_onnx", |b| {
        b.iter(|| {
            black_box(
                import_bert_onnx(black_box(&onnx_bytes), &config, ConvertOptions::default())
                    .expect("convert"),
            )
        })
    });
    g.finish();
}

criterion_group!(benches, bench_encoder);
criterion_main!(benches);
