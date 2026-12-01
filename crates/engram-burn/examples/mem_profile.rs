//! Resident memory of the Burn embedder at each stage: process start, the
//! encoder loaded, the tokenizer loaded, one query, one document, a batch of
//! 16 documents and the whole corpus. Prints RSS, its anonymous (heap) part
//! and the peak (`VmHWM`) after each stage, in MiB (Linux only).
//!
//! `cargo run --release -p engram-burn --example mem_profile`
//! Set `BREAKDOWN=1` to load the encoder and the tokenizer alone first,
//! `DUMP=<file>` to write every vector (to `cmp` two builds).
//! Set `RESET_PEAK=1` to reset the peak before each stage (needs a kernel
//! that accepts `5` in `/proc/self/clear_refs`), so each line shows that
//! stage's own peak.

use std::path::PathBuf;

use engram_burn::bert::Bert;
use engram_burn::embed::{load_tokenizer, ModelFiles};
use engram_burn::{Embedder, Pooling};

fn status(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn report(stage: &str) {
    println!(
        "{stage:<28} rss {:>6.1}  anon {:>6.1}  peak {:>6.1}",
        status("VmRSS:"),
        status("RssAnon:"),
        status("VmHWM:")
    );
    if std::env::var_os("RESET_PEAK").is_some() {
        let _ = std::fs::write("/proc/self/clear_refs", "5");
    }
}

fn main() -> anyhow::Result<()> {
    report("start");
    let dir = std::env::var("MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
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
    // `BREAKDOWN=1`: the encoder and the tokenizer loaded alone first (the
    // freed heap then serves the embedder's load, so its line reads low).
    if std::env::var_os("BREAKDOWN").is_some() {
        let bert = Bert::load(files.onnx, files.config)?;
        report("encoder alone");
        let tok = load_tokenizer(&files, 256)?;
        report("+ tokenizer");
        drop((bert, tok));
        report("both dropped");
    }
    let e = Embedder::load(&files, 256, Pooling::Mean)?;
    report("embedder loaded");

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
    let docs: Vec<&str> = docs.iter().map(String::as_str).collect();
    report("corpus read");

    e.embed(&["how do I restart the daemon"])?;
    report("one query");
    e.embed(&docs[..1])?;
    report("one document");
    e.embed(&docs[..16.min(docs.len())])?;
    report("batch of 16");
    for chunk in docs.chunks(16) {
        e.embed(chunk)?;
    }
    report("whole corpus");
    let all: Vec<&str> = docs.iter().cycle().take(64).copied().collect();
    e.embed(&all)?;
    report("one call, 64 documents");
    // `DUMP=<file>`: every document's vector, alone and in batches of 16, as
    // little-endian f32, to check a memory change leaves the output
    // bit-identical (`cmp` two dumps).
    if let Some(path) = std::env::var_os("DUMP") {
        let mut bytes = Vec::new();
        let mut put = |vs: Vec<Vec<f32>>| {
            for x in vs.iter().flatten() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        };
        for d in &docs {
            put(e.embed(&[d])?);
        }
        for chunk in docs.chunks(16) {
            put(e.embed(chunk)?);
        }
        put(e.embed(&all)?);
        std::fs::write(path, bytes)?;
    }
    Ok(())
}
