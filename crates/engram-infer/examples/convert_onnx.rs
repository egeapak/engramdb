//! Offline CLI tool to convert a BERT/MiniLM ONNX export + `config.json` into
//! a trimmed, pre-packed `.engw` binary weight file.
//!
//! Usage:
//!   cargo run --release -p engram-infer --example convert_onnx -- \
//!       <model.onnx> <config.json> <output.engw> [--trim-layers N] [--quantize-u8]

use std::env;
use std::fs;
use std::process;

use engram_infer::{convert_bert_onnx_to_engw, ConvertOptions};

fn usage() {
    eprintln!(
        "Usage: convert_onnx <model.onnx> <config.json> <output.engw> [--trim-layers N] [--quantize-u8]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut opts = ConvertOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage();
                process::exit(0);
            }
            "--trim-layers" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--trim-layers requires a positive integer");
                    process::exit(2);
                };
                let n: usize = val.parse().unwrap_or_else(|e| {
                    eprintln!("invalid --trim-layers '{val}': {e}");
                    process::exit(2);
                });
                if n == 0 {
                    eprintln!("--trim-layers must be >= 1");
                    process::exit(2);
                }
                opts.trim_layers = Some(n);
            }
            s if s.starts_with("--trim-layers=") => {
                let val = &s["--trim-layers=".len()..];
                let n: usize = val.parse().unwrap_or_else(|e| {
                    eprintln!("invalid --trim-layers '{val}': {e}");
                    process::exit(2);
                });
                if n == 0 {
                    eprintln!("--trim-layers must be >= 1");
                    process::exit(2);
                }
                opts.trim_layers = Some(n);
            }
            "--quantize-u8" => opts.quantize_u8 = true,
            other if other.starts_with('-') => {
                eprintln!("unknown option '{other}'");
                usage();
                process::exit(2);
            }
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }

    if positional.len() != 3 {
        usage();
        process::exit(2);
    }
    let [onnx_path, config_path, out_path] = positional.as_slice() else {
        unreachable!();
    };

    let onnx_bytes = fs::read(onnx_path).unwrap_or_else(|e| {
        eprintln!("read {onnx_path}: {e}");
        process::exit(1);
    });
    let config_json = fs::read_to_string(config_path).unwrap_or_else(|e| {
        eprintln!("read {config_path}: {e}");
        process::exit(1);
    });
    let engw = convert_bert_onnx_to_engw(&onnx_bytes, &config_json, opts).unwrap_or_else(|e| {
        eprintln!("convert failed: {e}");
        process::exit(1);
    });
    fs::write(out_path, &engw).unwrap_or_else(|e| {
        eprintln!("write {out_path}: {e}");
        process::exit(1);
    });
    println!(
        "Wrote {out_path}: {:.2} MiB (from {:.2} MiB ONNX)",
        engw.len() as f64 / (1024.0 * 1024.0),
        onnx_bytes.len() as f64 / (1024.0 * 1024.0),
    );
}
