//! Classifies (premise, hypothesis) pairs with the Burn NLI model and writes
//! the token ids and logits as JSON, for a comparison with ONNX Runtime.
//!
//! `cargo run --release -p engram-burn --example nli_parity > out.json`
//! (`MODEL_DIR` overrides the model directory.)

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".cache/engramdb/models/models--Xenova--nli-deberta-v3-xsmall/snapshots/main")
        });
    let t = std::time::Instant::now();
    let model = engram_burn::nli::load_dir(&dir, "onnx/model_quantized.onnx")?;
    eprintln!("loaded in {:?}", t.elapsed());
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/data/embed_eval.json"
    ))?)?;
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let texts: Vec<String> = data["memories"]
        .as_array()
        .unwrap()
        .iter()
        .take(12)
        .map(|m| format!("{} {}", s(m, "summary"), s(m, "content")))
        .collect();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for (i, a) in texts.iter().enumerate() {
        for b in texts.iter().skip(i + 1).take(3) {
            pairs.push((a.clone(), b.clone()));
        }
    }
    pairs.push((
        "The service uses Postgres.".into(),
        "The service does not use Postgres.".into(),
    ));
    pairs.push((
        "The cache lives in Redis.".into(),
        "Redis holds the cache.".into(),
    ));
    let refs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let t = std::time::Instant::now();
    let logits = model.classify(&refs)?;
    eprintln!("{} pairs in {:?}", refs.len(), t.elapsed());
    for (stage, ms) in engram_burn::profile::take() {
        eprintln!("  {stage}: {ms:.1} ms (all threads)");
    }
    let alone: Vec<Vec<f32>> = refs
        .iter()
        .map(|p| model.classify(&[*p]).map(|v| v[0].clone()))
        .collect::<anyhow::Result<_>>()?;
    let ids = model.tokenize(&refs)?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({"ids": ids, "logits": logits, "alone": alone}))?
    );
    Ok(())
}
