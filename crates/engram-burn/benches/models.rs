//! Criterion (and CodSpeed) benchmarks of every local model, end to end
//! (tokenization included), on the real model files.
//!
//! `cargo bench -p engram-burn --no-default-features --bench models`
//!
//! The models come from the EngramDB model cache
//! (`ENGRAMDB_MODEL_CACHE_DIR`, else `~/.cache/engramdb/models`), staged as
//! `.claude/CLAUDE.md` describes; this bench downloads nothing. A model that
//! is not cached is skipped with a note, unless
//! `ENGRAMDB_BENCH_REQUIRE_MODELS=1`, which makes it a failure (CI sets it,
//! so a bench cannot vanish without anyone noticing).
//!
//! Every model runs on one thread unless `ENGRAMDB_BENCH_THREADS` says
//! otherwise: one thread measures the kernels and not the scheduler, and
//! CodSpeed's CPU simulation runs threads one after another anyway.

use std::hint::black_box;
use std::path::{Path, PathBuf};

use criterion::{criterion_group, criterion_main, Criterion};
use engram_burn::embed::ModelFiles;
use engram_burn::{Embedder, Pooling};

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

/// The snapshot directory of a cached Hugging Face repository, if `files`
/// are all there.
fn model_dir(repo: &str, files: &[&str]) -> Option<PathBuf> {
    // Hugging Face's cache layout: `refs/main` names the snapshot directory
    // (a commit hash after a real download, `main` when staged by hand).
    let root = cache_dir().join(format!("models--{}", repo.replace('/', "--")));
    let rev = std::fs::read_to_string(root.join("refs/main")).unwrap_or_else(|_| "main".into());
    let dir = root.join("snapshots").join(rev.trim());
    let missing: Vec<&&str> = files.iter().filter(|f| !dir.join(f).is_file()).collect();
    if missing.is_empty() {
        return Some(dir);
    }
    let msg = format!("{repo} is not in the model cache ({missing:?} missing)");
    if std::env::var("ENGRAMDB_BENCH_REQUIRE_MODELS").as_deref() == Ok("1") {
        panic!("{msg}");
    }
    eprintln!("skipping {msg}");
    None
}

fn threads() -> usize {
    std::env::var("ENGRAMDB_BENCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
}

/// The eval corpus the inference examples use: memories as the embedding
/// provider renders them, and the queries.
struct Corpus {
    docs: Vec<String>,
    queries: Vec<String>,
}

fn corpus() -> Corpus {
    let data: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/data/embed_eval.json"),
        )
        .expect("read examples/data/embed_eval.json"),
    )
    .expect("parse embed_eval.json");
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    Corpus {
        docs: data["memories"]
            .as_array()
            .expect("memories")
            .iter()
            .map(|m| format!("{}. {} {}", s(m, "title"), s(m, "summary"), s(m, "content")))
            .collect(),
        queries: data["queries"]
            .as_array()
            .expect("queries")
            .iter()
            .map(|q| s(q, "text"))
            .collect(),
    }
}

fn bench_embed(c: &mut Criterion) {
    let files = [
        "onnx/model_uint8.onnx",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ];
    let Some(dir) = model_dir("Xenova/all-MiniLM-L12-v2", &files) else {
        return;
    };
    let paths: Vec<PathBuf> = files.iter().map(|f| dir.join(f)).collect();
    let mf = ModelFiles {
        onnx: &paths[0],
        config: &paths[1],
        tokenizer: &paths[2],
        tokenizer_config: &paths[3],
        special_tokens_map: &paths[4],
    };
    // `load` builds its team with `Team::default_threads()`, read from this
    // variable: without it the `load` bench would time a pool of every core.
    if std::env::var_os("ENGRAMDB_BURN_THREADS").is_none()
        && std::env::var_os("ENGRAMDB_INFER_THREADS").is_none()
    {
        std::env::set_var("ENGRAMDB_BURN_THREADS", threads().to_string());
    }
    let mut e = Embedder::load(&mf, 256, Pooling::Mean).expect("load MiniLM-L12");
    e.set_threads(threads());
    let corpus = corpus();
    let query = corpus.queries[0].as_str();
    let doc = corpus.docs[0].as_str();
    let batch: Vec<&str> = corpus.docs.iter().take(16).map(String::as_str).collect();

    let mut g = c.benchmark_group("embed_minilm_l12");
    g.sample_size(10);
    g.bench_function("query", |b| {
        b.iter(|| black_box(e.embed(black_box(&[query])).expect("embed")))
    });
    g.bench_function("doc", |b| {
        b.iter(|| black_box(e.embed(black_box(&[doc])).expect("embed")))
    });
    g.bench_function("batch16", |b| {
        b.iter(|| black_box(e.embed(black_box(&batch)).expect("embed")))
    });
    g.finish();

    let mut g = c.benchmark_group("load");
    g.sample_size(10);
    g.bench_function("minilm_l12", |b| {
        b.iter(|| black_box(Embedder::load(&mf, 256, Pooling::Mean).expect("load")))
    });
    g.finish();
}

fn bench_nli(c: &mut Criterion) {
    let file = "onnx/model_quantized.onnx";
    let Some(dir) = model_dir(
        "Xenova/nli-deberta-v3-xsmall",
        &[file, "config.json", "tokenizer.json"],
    ) else {
        return;
    };
    let mut model = engram_burn::nli::load_dir(&dir, file).expect("load NLI");
    model.set_threads(threads());
    let corpus = corpus();
    let one = [(
        "The service stores its sessions in Postgres.",
        "The service does not use Postgres.",
    )];
    // What a create checks: the new memory against its nearest neighbours.
    let pairs: Vec<(&str, &str)> = corpus.docs[1..9]
        .iter()
        .map(|d| (corpus.docs[0].as_str(), d.as_str()))
        .collect();
    let mut g = c.benchmark_group("nli_deberta_xsmall");
    g.sample_size(10);
    g.bench_function("pair", |b| {
        b.iter(|| black_box(model.classify(black_box(&one)).expect("classify")))
    });
    g.bench_function("pairs8", |b| {
        b.iter(|| black_box(model.classify(black_box(&pairs)).expect("classify")))
    });
    g.finish();
}

fn bench_rerank(c: &mut Criterion) {
    let file = "onnx/model_uint8.onnx";
    let Some(dir) = model_dir(
        "jinaai/jina-reranker-v1-turbo-en",
        &[
            file,
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    ) else {
        return;
    };
    let mut model = engram_burn::rerank::load_dir(&dir, file).expect("load reranker");
    model.set_threads(threads());
    let corpus = corpus();
    let docs: Vec<&str> = corpus.docs.iter().take(10).map(String::as_str).collect();
    let mut g = c.benchmark_group("rerank_jina_turbo");
    g.sample_size(10);
    // The engine reranks its top candidates in one call.
    g.bench_function("query_x10", |b| {
        b.iter(|| {
            black_box(
                model
                    .score(black_box(&corpus.queries[0]), &docs)
                    .expect("score"),
            )
        })
    });
    g.finish();
}

fn bench_t5(c: &mut Criterion) {
    let (enc, dec) = (
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_quantized.onnx",
    );
    let Some(dir) = model_dir(
        "Xenova/t5-small",
        &[enc, dec, "config.json", "tokenizer.json"],
    ) else {
        return;
    };
    let mut model = engram_burn::t5::load_dir(&dir, enc, dec).expect("load T5");
    model.set_threads(threads());
    let corpus = corpus();
    let ids: Vec<u32> = model
        .tokenizer()
        .encode(format!("summarize: {}", corpus.docs[0]), true)
        .expect("tokenize")
        .get_ids()
        .iter()
        .copied()
        .take(128)
        .collect();
    let mut g = c.benchmark_group("t5_small");
    g.sample_size(10);
    // A title: the encoder once, then up to 16 decoder steps.
    g.bench_function("title16", |b| {
        b.iter(|| black_box(model.generate(black_box(&ids), 16).expect("generate")))
    });
    g.finish();
}

criterion_group!(benches, bench_embed, bench_nli, bench_rerank, bench_t5);
criterion_main!(benches);
