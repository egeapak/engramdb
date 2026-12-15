//! EngramDB developer automation (`cargo xtask ...`):
//! - `cargo xtask engw <model.onnx> <config.json> <out.engw> [--trim-layers N] [--quantize-u8]`
//! - `cargo xtask codegen <preset-or-engw> [--out <file.rs>] [--name <StructName>]`
//! - `cargo xtask bench`
//! - `cargo xtask sync-soak [secs]` (the sync convergence soak, default 3600 s)

mod bench;
mod codegen;

use engram_train::{eval, lora, prepare};

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use anyhow::{bail, Context, Result};
use engram_infer::{convert_bert_onnx_to_engw, ConvertOptions, Encoder, EngwReader};

fn usage() {
    eprintln!(
        "Usage:
  cargo xtask engw <model.onnx> <config.json> <out.engw> [--classifier] [--trim-layers N] [--keep-layers 0,2,4] [--trim-heads N] [--trim-intermediate N] [--max-pos N] [--trim-vocab N] [--quantize-u8]
  cargo xtask engw-t5 <encoder.onnx> <decoder.onnx> <config.json> <out.engw> [--trim-enc-layers N] [--trim-dec-layers N] [--trim-intermediate N] [--quantize-u8]
  cargo xtask codegen <minilm-l12|minilm-l6|jina-turbo|deberta-xsmall|t5-small|path.engw> [--out <file.rs>] [--name <StructName>]
  cargo xtask lora-prepare <memories-dir-or-json> <out-dir> [--val-ratio 0.15] [--max-negatives 3] [--exclude-eval <eval.json>] [--seed 42]
  cargo xtask lora-train <base.engw> <tokenizer.json> <train.jsonl> <out.engw> [--rank 8] [--alpha 16] [--targets q,v] [--epochs 4] [--batch-size 16] [--lr 3e-4] [--max-tokens 128] [--f32]
  cargo xtask lora-rerank <base.engw> <tokenizer.json> <train.jsonl> <out.engw> [--rank 8] [--alpha 16] [--targets q,v] [--epochs 3] [--batch-size 16] [--lr 2e-4] [--max-tokens 128] [--f32]
  cargo xtask lora-nli <base.engw> <tokenizer.json> <nli_train.jsonl> <out.engw> [--rank 8] [--alpha 16] [--targets q,v] [--epochs 6] [--batch-size 16] [--lr 5e-4] [--max-tokens 96] [--f32]
  cargo xtask eval <model.engw> <tokenizer.json> [corpus.json] [--reranker <rerank.engw> <tok.json>] [--rerank-top-k 15]
  cargo xtask eval-nli <nli.engw> <tokenizer.json> <nli_eval.jsonl>
  cargo xtask eval-t5 <t5.engw> <tokenizer.json> [--max-new-tokens 16]
  cargo xtask bench
  cargo xtask sync-soak [secs]"
    );
}

fn main() {
    if let Err(e) = run() {
        eprintln!("xtask error: {e:#}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
        process::exit(2);
    };
    match cmd {
        "-h" | "--help" => {
            usage();
            Ok(())
        }
        "engw" => cmd_engw(&args[1..]),
        "engw-t5" => cmd_engw_t5(&args[1..]),
        "codegen" => cmd_codegen(&args[1..]),
        "lora-prepare" => cmd_lora_prepare(&args[1..]),
        "lora-train" => cmd_lora_train(&args[1..], LoraMode::Embed),
        "lora-rerank" => cmd_lora_train(&args[1..], LoraMode::Rerank),
        "lora-nli" => cmd_lora_train(&args[1..], LoraMode::Nli),
        "eval" => cmd_eval(&args[1..]),
        "eval-nli" => cmd_eval_nli(&args[1..]),
        "eval-t5" => cmd_eval_t5(&args[1..]),
        "bench" => {
            bench::run();
            Ok(())
        }
        "sync-soak" => cmd_sync_soak(&args[1..]),
        other => {
            eprintln!("unknown subcommand '{other}'");
            usage();
            process::exit(2);
        }
    }
}

/// The sync convergence soak (server plan §14, Phase 5): a server and four
/// devices as real processes, random writes and syncs for `secs` (default
/// 3600), then byte-equal files and equal folds on every device. It is the
/// ignored `sync::sync_soak` test of `engram-cli`, run in the `eval` profile.
fn cmd_sync_soak(args: &[String]) -> Result<()> {
    let secs = match args.first() {
        Some(s) => s
            .parse::<u64>()
            .with_context(|| format!("seconds, not {s:?}"))?,
        None => 3600,
    };
    let status = process::Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args([
            "nextest",
            "run",
            "--cargo-profile",
            "eval",
            "-p",
            "engram-cli",
            "--test",
            "cli",
            "--run-ignored",
            "only",
            "-E",
            "test(=sync::sync_soak)",
            "--no-capture",
        ])
        .env("SYNC_SOAK_SECS", secs.to_string())
        .status()
        .context("run cargo nextest")?;
    if !status.success() {
        bail!("the sync soak failed");
    }
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let mut embed_lora: Option<String> = None;
    let mut rerank_model: Option<String> = None;
    let mut rerank_tok: Option<String> = None;
    let mut rerank_lora: Option<String> = None;
    let mut rerank_top_k: usize = 15;
    let mut strength: f32 = 1.0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--lora" => {
                i += 1;
                embed_lora = Some(
                    args.get(i)
                        .context("--lora requires <adapter.engl>")?
                        .clone(),
                );
            }
            "--reranker" => {
                i += 1;
                rerank_model = Some(
                    args.get(i)
                        .context("--reranker requires <rerank.engw> <tokenizer.json>")?
                        .clone(),
                );
                i += 1;
                rerank_tok = Some(
                    args.get(i)
                        .context("--reranker requires <rerank.engw> <tokenizer.json>")?
                        .clone(),
                );
            }
            "--reranker-lora" => {
                i += 1;
                rerank_lora = Some(
                    args.get(i)
                        .context("--reranker-lora requires <adapter.engl>")?
                        .clone(),
                );
            }
            "--strength" => {
                i += 1;
                let v = args.get(i).context("--strength requires a float value")?;
                strength = v.parse().context("parse --strength")?;
                if !strength.is_finite() {
                    bail!("--strength must be finite");
                }
            }
            "--rerank-top-k" => {
                i += 1;
                let v = args.get(i).context("--rerank-top-k requires a value")?;
                rerank_top_k = v.parse().context("parse --rerank-top-k")?;
                if rerank_top_k == 0 {
                    bail!("--rerank-top-k must be >= 1");
                }
            }
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    if rerank_lora.is_some() && rerank_model.is_none() {
        bail!("--reranker-lora requires --reranker <rerank.engw> <tokenizer.json>");
    }
    if positional.len() < 2 || positional.len() > 3 {
        bail!("eval requires <model.engw> <tokenizer.json> [corpus.json]");
    }
    let corpus = positional
        .get(2)
        .map(String::as_str)
        .unwrap_or("tools/eval-corpus/engramdb_eval.json");
    let rerank = match (&rerank_model, &rerank_tok) {
        (Some(m), Some(t)) => Some((m.as_str(), t.as_str(), rerank_top_k)),
        _ => None,
    };
    eval::run_with_reranker_and_lora(
        &positional[0],
        embed_lora.as_deref(),
        &positional[1],
        corpus,
        rerank,
        rerank_lora.as_deref(),
        strength,
    )
}

fn cmd_engw(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let mut opts = ConvertOptions::default();
    let mut classifier = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |flag: &str, idx: &mut usize| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg {
            "--trim-layers" => {
                let val = next_val("--trim-layers", &mut i)?;
                opts.trim_layers = Some(val.parse().context("parse --trim-layers")?);
            }
            s if s.starts_with("--trim-layers=") => {
                let val = &s["--trim-layers=".len()..];
                opts.trim_layers = Some(val.parse().context("parse --trim-layers")?);
            }
            "--keep-layers" => {
                let val = next_val("--keep-layers", &mut i)?;
                opts.keep_layer_indices = Some(parse_usize_list(&val)?);
            }
            s if s.starts_with("--keep-layers=") => {
                let val = &s["--keep-layers=".len()..];
                opts.keep_layer_indices = Some(parse_usize_list(val)?);
            }
            "--trim-heads" => {
                let val = next_val("--trim-heads", &mut i)?;
                opts.trim_heads = Some(val.parse().context("parse --trim-heads")?);
            }
            s if s.starts_with("--trim-heads=") => {
                let val = &s["--trim-heads=".len()..];
                opts.trim_heads = Some(val.parse().context("parse --trim-heads")?);
            }
            "--trim-intermediate" => {
                let val = next_val("--trim-intermediate", &mut i)?;
                opts.trim_intermediate = Some(val.parse().context("parse --trim-intermediate")?);
            }
            s if s.starts_with("--trim-intermediate=") => {
                let val = &s["--trim-intermediate=".len()..];
                opts.trim_intermediate = Some(val.parse().context("parse --trim-intermediate")?);
            }
            "--max-pos" => {
                let val = next_val("--max-pos", &mut i)?;
                opts.max_positions = Some(val.parse().context("parse --max-pos")?);
            }
            s if s.starts_with("--max-pos=") => {
                let val = &s["--max-pos=".len()..];
                opts.max_positions = Some(val.parse().context("parse --max-pos")?);
            }
            "--trim-vocab" => {
                let val = next_val("--trim-vocab", &mut i)?;
                opts.trim_vocab = Some(val.parse().context("parse --trim-vocab")?);
            }
            s if s.starts_with("--trim-vocab=") => {
                let val = &s["--trim-vocab=".len()..];
                opts.trim_vocab = Some(val.parse().context("parse --trim-vocab")?);
            }
            "--quantize-u8" => opts.quantize_u8 = true,
            "--classifier" => classifier = true,
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    if positional.len() != 3 {
        bail!("engw requires <model.onnx> <config.json> <out.engw>");
    }
    let [onnx_path, cfg_path, out_path] = positional.as_slice() else {
        unreachable!();
    };
    let onnx_bytes = fs::read(onnx_path).with_context(|| format!("read {onnx_path}"))?;
    let cfg_json = fs::read_to_string(cfg_path).with_context(|| format!("read {cfg_path}"))?;
    if classifier {
        let engw =
            engram_infer::convert_bert_classifier_onnx_to_engw(&onnx_bytes, &cfg_json, opts)?;
        let ce = engram_infer::CrossEncoder::from_engw(&engw)
            .context("verify generated classifier .engw")?;
        fs::write(out_path, &engw).with_context(|| format!("write {out_path}"))?;
        println!(
            "Wrote {out_path}: {:.2} MiB ({}L, H={}, heads={}, inter={}, vocab={}, labels={}, from {:.2} MiB ONNX)",
            engw.len() as f64 / (1024.0 * 1024.0),
            ce.encoder.layers.len(),
            ce.encoder.config.hidden_size,
            ce.encoder.config.num_heads,
            ce.encoder.config.intermediate_size,
            ce.encoder.word_embeddings.rows(),
            ce.head.num_labels,
            onnx_bytes.len() as f64 / (1024.0 * 1024.0),
        );
    } else {
        let engw = convert_bert_onnx_to_engw(&onnx_bytes, &cfg_json, opts)?;
        let enc = Encoder::from_engw(&engw).context("verify generated .engw")?;
        fs::write(out_path, &engw).with_context(|| format!("write {out_path}"))?;
        println!(
            "Wrote {out_path}: {:.2} MiB ({}L, H={}, heads={}, inter={}, vocab={}, from {:.2} MiB ONNX)",
            engw.len() as f64 / (1024.0 * 1024.0),
            enc.layers.len(),
            enc.config.hidden_size,
            enc.config.num_heads,
            enc.config.intermediate_size,
            enc.word_embeddings.rows(),
            onnx_bytes.len() as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

fn parse_usize_list(s: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            bail!("empty entry in list '{s}'");
        }
        out.push(
            p.parse::<usize>()
                .with_context(|| format!("parse '{p}' in '{s}'"))?,
        );
    }
    Ok(out)
}

fn cmd_codegen(args: &[String]) -> Result<()> {
    let mut target: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut custom_name: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).context("--out requires a path")?.clone());
            }
            "--name" => {
                i += 1;
                custom_name = Some(
                    args.get(i)
                        .context("--name requires an identifier")?
                        .clone(),
                );
            }
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => {
                if target.is_some() {
                    bail!("unexpected extra argument '{pos}'");
                }
                target = Some(pos.to_string());
            }
        }
        i += 1;
    }
    let target = target.context("codegen requires a preset name or .engw file path")?;
    let (default_name, hdr, attn_dim) = if Path::new(&target).exists() {
        let bytes = fs::read(&target).with_context(|| format!("read {target}"))?;
        let r = EngwReader::parse(&bytes).context("parse .engw header")?;
        let hdr = r.header();
        if hdr.model_kind == engram_infer::ModelKind::T5Seq2Seq {
            bail!("codegen generates Encoder wrappers and does not support ModelKind::T5Seq2Seq");
        }
        let enc = Encoder::from_engw(&bytes).context("parse .engw layers")?;
        ("GeneratedModel", hdr, enc.attn_dim())
    } else if target.ends_with(".engw") || target.contains('/') || target.contains('\\') {
        bail!("model file not found: {target}");
    } else {
        let (ident, hdr) = codegen::preset_header(&target)?;
        (ident, hdr, hdr.config.hidden_size)
    };
    let name = custom_name.as_deref().unwrap_or(default_name);
    let code = codegen::generate_rust_module(name, hdr, attn_dim)?;
    if let Some(path) = out_path {
        fs::write(&path, &code).with_context(|| format!("write {path}"))?;
        println!("Generated {name} -> {path} ({} bytes)", code.len());
    } else {
        print!("{code}");
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum LoraMode {
    Embed,
    Rerank,
    Nli,
}

fn cmd_eval_nli(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos),
        }
    }
    if positional.len() != 3 {
        bail!("eval-nli requires <nli.engw> <tokenizer.json> <nli_eval.jsonl>");
    }
    eval::run_nli(positional[0], positional[1], positional[2])
}

fn cmd_engw_t5(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let mut opts = engram_infer::T5ConvertOptions::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |flag: &str, idx: &mut usize| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--trim-enc-layers" => {
                let v = next_val("--trim-enc-layers", &mut i)?;
                opts.trim_enc_layers = Some(v.parse().context("parse --trim-enc-layers")?);
            }
            s if s.starts_with("--trim-enc-layers=") => {
                let v = &s["--trim-enc-layers=".len()..];
                opts.trim_enc_layers = Some(v.parse().context("parse --trim-enc-layers")?);
            }
            "--trim-dec-layers" => {
                let v = next_val("--trim-dec-layers", &mut i)?;
                opts.trim_dec_layers = Some(v.parse().context("parse --trim-dec-layers")?);
            }
            s if s.starts_with("--trim-dec-layers=") => {
                let v = &s["--trim-dec-layers=".len()..];
                opts.trim_dec_layers = Some(v.parse().context("parse --trim-dec-layers")?);
            }
            "--trim-intermediate" => {
                let v = next_val("--trim-intermediate", &mut i)?;
                opts.trim_intermediate = Some(v.parse().context("parse --trim-intermediate")?);
            }
            s if s.starts_with("--trim-intermediate=") => {
                let v = &s["--trim-intermediate=".len()..];
                opts.trim_intermediate = Some(v.parse().context("parse --trim-intermediate")?);
            }
            "--quantize-u8" => opts.quantize_u8 = true,
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    if positional.len() != 4 {
        bail!("engw-t5 requires <encoder.onnx> <decoder.onnx> <config.json> <out.engw>");
    }
    let enc_bytes = fs::read(&positional[0]).with_context(|| format!("read {}", positional[0]))?;
    let dec_bytes = fs::read(&positional[1]).with_context(|| format!("read {}", positional[1]))?;
    let cfg_json =
        fs::read_to_string(&positional[2]).with_context(|| format!("read {}", positional[2]))?;
    let engw = engram_infer::convert_t5_onnx_to_engw(&enc_bytes, &dec_bytes, &cfg_json, opts)?;
    let model = engram_infer::T5Model::from_engw(&engw).context("verify generated T5 .engw")?;
    fs::write(&positional[3], &engw).with_context(|| format!("write {}", positional[3]))?;
    println!(
        "Wrote {}: {:.2} MiB ({}E+{}D, d_model={}, heads={}, d_ff={}, vocab={}, from {:.2} MiB ONNX pair)",
        positional[3],
        engw.len() as f64 / (1024.0 * 1024.0),
        model.enc_layers.len(),
        model.dec_layers.len(),
        model.config.d_model,
        model.config.num_heads,
        model.config.d_ff,
        model.shared_embeddings().rows(),
        (enc_bytes.len() + dec_bytes.len()) as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

fn cmd_eval_t5(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let mut max_new_tokens: usize = 16;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--max-new-tokens" => {
                i += 1;
                let v = args.get(i).context("--max-new-tokens requires a value")?;
                max_new_tokens = v.parse().context("parse --max-new-tokens")?;
                if max_new_tokens == 0 {
                    bail!("--max-new-tokens must be >= 1");
                }
            }
            s if s.starts_with("--max-new-tokens=") => {
                let v = &s["--max-new-tokens=".len()..];
                max_new_tokens = v.parse().context("parse --max-new-tokens")?;
                if max_new_tokens == 0 {
                    bail!("--max-new-tokens must be >= 1");
                }
            }
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos),
        }
        i += 1;
    }
    if positional.len() != 2 {
        bail!("eval-t5 requires <t5.engw> <tokenizer.json>");
    }
    eval::run_t5(positional[0], positional[1], max_new_tokens)
}

fn cmd_lora_prepare(args: &[String]) -> Result<()> {
    let mut positional = Vec::new();
    let mut cfg = prepare::PrepareConfig::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |flag: &str, idx: &mut usize| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--val-ratio" => {
                let v = next_val("--val-ratio", &mut i)?;
                cfg.val_ratio = v.parse().context("parse --val-ratio")?;
            }
            s if s.starts_with("--val-ratio=") => {
                let v = &s["--val-ratio=".len()..];
                cfg.val_ratio = v.parse().context("parse --val-ratio")?;
            }
            "--max-negatives" => {
                let v = next_val("--max-negatives", &mut i)?;
                cfg.max_negatives = v.parse().context("parse --max-negatives")?;
            }
            s if s.starts_with("--max-negatives=") => {
                let v = &s["--max-negatives=".len()..];
                cfg.max_negatives = v.parse().context("parse --max-negatives")?;
            }
            "--seed" => {
                let v = next_val("--seed", &mut i)?;
                cfg.seed = v.parse().context("parse --seed")?;
            }
            s if s.starts_with("--seed=") => {
                let v = &s["--seed=".len()..];
                cfg.seed = v.parse().context("parse --seed")?;
            }
            "--exclude-eval" => {
                let v = next_val("--exclude-eval", &mut i)?;
                cfg.exclude_eval_paths.push(v);
            }
            s if s.starts_with("--exclude-eval=") => {
                let v = &s["--exclude-eval=".len()..];
                cfg.exclude_eval_paths.push(v.to_string());
            }
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos),
        }
        i += 1;
    }
    if positional.len() != 2 {
        bail!("lora-prepare requires <memories-dir-or-json> <out-dir>");
    }
    prepare::run_prepare(positional[0], positional[1], &cfg)
}

fn cmd_lora_train(args: &[String], mode: LoraMode) -> Result<()> {
    let mut positional = Vec::new();
    let mut cfg = lora::LoraTrainConfig::default();
    match mode {
        LoraMode::Embed => {}
        LoraMode::Rerank => {
            cfg.epochs = 3;
            cfg.lr = 2e-4;
        }
        LoraMode::Nli => {
            cfg.epochs = 6;
            cfg.lr = 5e-4;
            cfg.max_tokens = 96;
        }
    }
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |flag: &str, idx: &mut usize| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg {
            "--rank" => {
                let v = next_val("--rank", &mut i)?;
                cfg.rank = v.parse().context("parse --rank")?;
            }
            "--alpha" => {
                let v = next_val("--alpha", &mut i)?;
                cfg.alpha = v.parse().context("parse --alpha")?;
            }
            "--targets" => {
                let v = next_val("--targets", &mut i)?;
                cfg.targets = lora::LoraTargets::parse(&v)?;
            }
            "--epochs" => {
                let v = next_val("--epochs", &mut i)?;
                cfg.epochs = v.parse().context("parse --epochs")?;
            }
            "--batch-size" => {
                let v = next_val("--batch-size", &mut i)?;
                cfg.batch_size = v.parse().context("parse --batch-size")?;
            }
            "--lr" => {
                let v = next_val("--lr", &mut i)?;
                cfg.lr = v.parse().context("parse --lr")?;
            }
            "--temperature" => {
                let v = next_val("--temperature", &mut i)?;
                cfg.temperature = v.parse().context("parse --temperature")?;
            }
            "--max-tokens" => {
                let v = next_val("--max-tokens", &mut i)?;
                cfg.max_tokens = v.parse().context("parse --max-tokens")?;
            }
            "--seed" => {
                let v = next_val("--seed", &mut i)?;
                cfg.seed = v.parse().context("parse --seed")?;
            }
            "--f32" => cfg.quantize_u8 = false,
            "--quantize-u8" => cfg.quantize_u8 = true,
            other if other.starts_with('-') => bail!("unknown option '{other}'"),
            pos => positional.push(pos.to_string()),
        }
        i += 1;
    }
    if positional.len() != 4 {
        bail!("lora-train/lora-rerank/lora-nli requires <base.engw> <tokenizer.json> <train.jsonl> <out.engw>");
    }
    if cfg.rank == 0 || cfg.batch_size == 0 || cfg.epochs == 0 || cfg.max_tokens == 0 {
        bail!("--rank, --batch-size, --epochs, and --max-tokens must all be >= 1");
    }
    if !cfg.alpha.is_finite()
        || cfg.alpha <= 0.0
        || !cfg.temperature.is_finite()
        || cfg.temperature <= 0.0
    {
        bail!("--alpha and --temperature must be finite and > 0");
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        bail!("--lr must be finite and > 0");
    }
    match mode {
        LoraMode::Embed => lora::run_train(
            &positional[0],
            &positional[1],
            &positional[2],
            &positional[3],
            &cfg,
        ),
        LoraMode::Rerank => lora::run_train_rerank(
            &positional[0],
            &positional[1],
            &positional[2],
            &positional[3],
            &cfg,
        ),
        LoraMode::Nli => lora::run_train_nli(
            &positional[0],
            &positional[1],
            &positional[2],
            &positional[3],
            &cfg,
        ),
    }
}
