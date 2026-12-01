//! Latency of the Burn embedder on the eval corpus: one query, one document
//! and a batch of 16 documents, with the per-stage profile.
//!
//! `cargo run --release -p engram-burn --example burn_bench`
//! Set `ENGRAMDB_BURN_PROFILE=1` for the stage times, `RAYON_NUM_THREADS`
//! for the thread count, `ITERS` for repetitions.

use std::path::PathBuf;
use std::time::Instant;

use engram_burn::embed::ModelFiles;
use engram_burn::{Embedder, Pooling};

fn p50(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            dirs_home()
                .join(".cache/engramdb/models/models--Xenova--all-MiniLM-L12-v2/snapshots/main")
        });
    let onnx =
        dir.join(std::env::var("MODEL_FILE").unwrap_or_else(|_| "onnx/model_uint8.onnx".into()));
    let files = ModelFiles {
        onnx: &onnx,
        config: &dir.join("config.json"),
        tokenizer: &dir.join("tokenizer.json"),
        tokenizer_config: &dir.join("tokenizer_config.json"),
        special_tokens_map: &dir.join("special_tokens_map.json"),
    };
    let t = Instant::now();
    let e = Embedder::load(&files, 256, Pooling::Mean)?;
    eprintln!("load {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/data/embed_eval.json"
    ))?)?;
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
    let only = std::env::var("ONLY").unwrap_or_default();

    if let Some(ms) = std::env::var("SLEEP_MS").ok().and_then(|v| v.parse().ok()) {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
    let t = Instant::now();
    e.embed(&[&queries[0]])?;
    eprintln!("first call {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    e.embed(&[&docs[0]])?;
    eprintln!("first document {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    for q in queries.iter().take(5) {
        e.embed(&[q])?;
    }
    if only == "lengths" {
        // p50 time of each document alone, by token count, longest last.
        let mut rows = Vec::new();
        for d in &docs {
            let n = e.token_count(d)?;
            let mut v = Vec::new();
            for _ in 0..iters.max(5) {
                let t = Instant::now();
                e.embed(&[d.as_str()])?;
                v.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let stages = engram_burn::profile::take();
            if n == 256 && std::env::var("ALL").is_ok() {
                let st: Vec<String> = stages
                    .iter()
                    .map(|(k, v)| format!("{k}={:.1}", v / iters.max(5) as f64))
                    .collect();
                println!("doc p50 {:.2}: {}", p50(v.clone()), st.join(" "));
            }
            rows.push((n, p50(v)));
        }
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if std::env::var("ALL").is_ok() {
            for r in &rows {
                println!("{} {:.2}", r.0, r.1);
            }
        }
        for chunk in rows.chunks(rows.len().div_ceil(10)) {
            let n = chunk.iter().map(|r| r.0).sum::<usize>() / chunk.len();
            let ms = chunk.iter().map(|r| r.1).sum::<f64>() / chunk.len() as f64;
            println!("{n:>4} tokens  {ms:>6.2} ms");
        }
        return Ok(());
    }
    engram_burn::profile::take();
    let time = |f: &mut dyn FnMut() -> anyhow::Result<()>| -> anyhow::Result<f64> {
        let t = Instant::now();
        f()?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    };
    if only == "dump" {
        // Same vectors the inference-engines harness keeps: documents in
        // batches of 16, queries one at a time.
        let mut doc_vecs = Vec::new();
        for chunk in docs.chunks(16) {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            doc_vecs.extend(e.embed(&refs)?);
        }
        let mut query_vecs = Vec::new();
        for q in &queries {
            query_vecs.extend(e.embed(&[q])?);
        }
        let mut worst = 0f32;
        for (d, v) in docs.iter().zip(&doc_vecs) {
            let alone = e.embed(&[d])?.remove(0);
            for (a, b) in alone.iter().zip(v) {
                worst = worst.max((a - b).abs());
            }
        }
        println!("largest difference, batch vs alone: {worst:e}");
        let out = std::env::var("OUT").unwrap_or_else(|_| "burn_vectors.json".into());
        std::fs::write(
            &out,
            serde_json::json!({"query_vecs": query_vecs, "doc_vecs": doc_vecs}).to_string(),
        )?;
        println!("wrote {out}");
        return Ok(());
    }
    if only == "probe" {
        for d in docs.iter().take(5) {
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(time(&mut || e.embed(&[d]).map(drop))?);
            }
            println!("doc ({} chars): best {best:.1} ms", d.len());
        }
        report();
    }
    if only.is_empty() || only == "query" {
        let mut v = Vec::new();
        for _ in 0..iters {
            for q in &queries {
                v.push(time(&mut || e.embed(&[q]).map(drop))?);
            }
        }
        println!("query p50 {:.2} ms", p50(v));
        report();
    }
    if only.is_empty() || only == "doc" {
        let mut v = Vec::new();
        for _ in 0..iters {
            for d in &docs {
                v.push(time(&mut || e.embed(&[d]).map(drop))?);
            }
        }
        println!("doc p50 {:.2} ms", p50(v));
        report();
    }
    if only.is_empty() || only == "batch" {
        let refs: Vec<&str> = docs.iter().take(16).map(String::as_str).collect();
        let mut v = Vec::new();
        for _ in 0..iters * 4 {
            v.push(time(&mut || e.embed(&refs).map(drop))?);
        }
        println!("batch16 p50 {:.2} ms", p50(v));
        report();
    }
    Ok(())
}

fn report() {
    for (stage, ms) in engram_burn::profile::take() {
        if ms > 0.0 {
            println!("  {stage}: {ms:.1} ms");
        }
    }
}

fn dirs_home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/root".into()))
}
