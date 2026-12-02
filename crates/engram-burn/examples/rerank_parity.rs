//! Scores (query, document) pairs with the Burn cross-encoder and writes the
//! token ids and scores as JSON, for a comparison with ONNX Runtime.
//!
//! `cargo run --release -p engram-burn --example rerank_parity > out.json`
//! (`MODEL_DIR` overrides the model directory.)

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(
                ".cache/engramdb/models/models--jinaai--jina-reranker-v1-turbo-en/snapshots/main",
            )
        });
    let model = engram_burn::rerank::load_dir(&dir, "onnx/model_uint8.onnx")?;
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/data/embed_eval.json"
    ))?)?;
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let docs: Vec<String> = data["memories"]
        .as_array()
        .unwrap()
        .iter()
        .take(24)
        .map(|m| format!("{}. {} {}", s(m, "title"), s(m, "summary"), s(m, "content")))
        .collect();
    let queries = [
        "how do I restart the daemon",
        "why does the embedding test fail in the sandbox",
        "where are personal memories stored",
    ];
    let mut out = Vec::new();
    for q in queries {
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let t = std::time::Instant::now();
        let scores = model.score(q, &refs)?;
        eprintln!("{q:?}: {} pairs in {:?}", refs.len(), t.elapsed());
        let t = std::time::Instant::now();
        let alone: Vec<f32> = refs
            .iter()
            .map(|d| model.score(q, &[d]).map(|v| v[0]))
            .collect::<anyhow::Result<_>>()?;
        eprintln!("  one by one in {:?}", t.elapsed());
        let ids = model.tokenize(q, &refs)?;
        out.push(serde_json::json!({"query": q, "ids": ids, "scores": scores, "alone": alone}));
    }
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
