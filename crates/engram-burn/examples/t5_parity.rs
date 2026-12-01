//! Generates titles with the Burn T5 and writes the input ids, generated ids
//! and titles as JSON, for a comparison with ONNX Runtime.
//!
//! `cargo run --release -p engram-burn --example t5_parity > out.json`
//! (`MODEL_DIR` overrides the model directory.)

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".cache/engramdb/models/models--Xenova--t5-small/snapshots/main")
        });
    let model = engram_burn::t5::load_dir(
        &dir,
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_quantized.onnx",
    )?;
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/data/embed_eval.json"
    ))?)?;
    let s = |v: &serde_json::Value, k: &str| v[k].as_str().unwrap_or("").to_string();
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let mut out = Vec::new();
    let mut total = std::time::Duration::ZERO;
    for m in data["memories"].as_array().unwrap().iter().take(limit) {
        let text = format!("{} {}", s(m, "summary"), s(m, "content"));
        let enc = model
            .tokenizer()
            .encode(format!("summarize: {text}"), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().iter().copied().take(128).collect();
        if enc.get_ids().len() > 128 {
            *ids.last_mut().unwrap() = 1;
        }
        if let Ok(path) = std::env::var(format!("DUMP_{}", out.len())) {
            let e = model.encode(&ids)?;
            let logits = model.decode(&e, &[0])?;
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(path, bytes)?;
        }
        let t = std::time::Instant::now();
        let gen = model.generate(&ids, 16)?;
        total += t.elapsed();
        let title = model
            .tokenizer()
            .decode(&gen, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        out.push(serde_json::json!({"ids": ids, "gen": gen, "title": title.trim()}));
    }
    eprintln!("{} titles in {total:?}", out.len());
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
