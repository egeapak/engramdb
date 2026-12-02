//! `engram-train` — optional standalone binary for local, offline,
//! privacy-preserving LoRA fine-tuning over indexed EngramDB projects.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use serde::Deserialize;

use engram_train::ingest::{discover_memory_dirs, ensure_private_dir, IngestOptions};
use engram_train::lora::{LoraTargets, LoraTrainConfig};
use engram_train::manifest::{CustomModelManifest, ModelRole};
use engram_train::prepare::PrepareConfig;

#[derive(Parser)]
#[command(
    name = "engram-train",
    version,
    about = "Local, offline LoRA fine-tuning for EngramDB (.engw / .engl) models"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

/// Optional TOML training config file (`--config train.toml`).
/// Any field omitted falls back to role defaults; CLI flags always override.
#[derive(Debug, Default, Deserialize)]
struct TrainConfigFile {
    rank: Option<usize>,
    alpha: Option<f32>,
    targets: Option<String>,
    epochs: Option<usize>,
    batch_size: Option<usize>,
    lr: Option<f64>,
    weight_decay: Option<f32>,
    temperature: Option<f32>,
    margin: Option<f32>,
    warmup_ratio: Option<f32>,
    max_tokens: Option<usize>,
    max_hard_negatives: Option<usize>,
    max_steps: Option<usize>,
    seed: Option<u64>,
    strength: Option<f32>,
    f32: Option<bool>,
}

/// Shared LoRA hyperparameters accepted by `embed`, `rerank`, and `nli`.
#[derive(Args, Debug, Clone)]
struct CommonLoraArgs {
    /// Optional TOML config file providing default hyperparameters (CLI flags override)
    #[arg(long)]
    config: Option<PathBuf>,
    /// LoRA rank r (higher rank = more capacity; e.g. 8, 16, 32)
    #[arg(long)]
    rank: Option<usize>,
    /// LoRA scaling alpha (defaults to 2 * rank when omitted)
    #[arg(long)]
    alpha: Option<f32>,
    /// Comma-separated projection targets: q,k,v,o,ffn_up,ffn_down (or "all")
    #[arg(long)]
    targets: Option<String>,
    /// Training epochs
    #[arg(long)]
    epochs: Option<usize>,
    /// Batch size
    #[arg(long)]
    batch_size: Option<usize>,
    /// Peak learning rate
    #[arg(long)]
    lr: Option<f64>,
    /// AdamW weight decay
    #[arg(long)]
    weight_decay: Option<f32>,
    /// Linear warmup ratio in [0.0, 0.5]
    #[arg(long)]
    warmup_ratio: Option<f32>,
    /// Max input sequence length in tokens
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Optional step budget cap for bounded CPU training
    #[arg(long)]
    max_steps: Option<usize>,
    /// Deterministic RNG seed
    #[arg(long)]
    seed: Option<u64>,
    /// Also save a standalone `.engl` LoRA adapter to this path (or pass `--out foo.engl` for adapter-only)
    #[arg(long)]
    adapter_out: Option<PathBuf>,
    /// Load-time LoRA adapter strength used for self-eval and manifest registration (default 1.0)
    #[arg(long)]
    strength: Option<f32>,
    /// Keep merged `.engw` weights in fp32 instead of uint8
    #[arg(long)]
    f32: bool,
}

struct RoleDefaults {
    epochs: usize,
    lr: f64,
    max_tokens: usize,
}

fn resolve_lora_cfg(
    args: &CommonLoraArgs,
    defaults: RoleDefaults,
    temperature_cli: Option<f32>,
    margin_cli: Option<f32>,
    max_hard_negatives_cli: Option<usize>,
) -> Result<(LoraTrainConfig, f32)> {
    let file_cfg = if let Some(ref p) = args.config {
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("read train config {}", p.display()))?;
        toml::from_str::<TrainConfigFile>(&raw)
            .with_context(|| format!("parse train config {}", p.display()))?
    } else {
        TrainConfigFile::default()
    };

    let rank = args.rank.or(file_cfg.rank).unwrap_or(8);
    let alpha = args.alpha.or(file_cfg.alpha).unwrap_or((rank as f32) * 2.0);
    let targets_str = args
        .targets
        .as_deref()
        .or(file_cfg.targets.as_deref())
        .unwrap_or("q,v");
    let epochs = args.epochs.or(file_cfg.epochs).unwrap_or(defaults.epochs);
    let batch_size = args.batch_size.or(file_cfg.batch_size).unwrap_or(16);
    let lr = args.lr.or(file_cfg.lr).unwrap_or(defaults.lr);
    let weight_decay = args.weight_decay.or(file_cfg.weight_decay).unwrap_or(0.01);
    let temperature = temperature_cli.or(file_cfg.temperature).unwrap_or(0.05);
    let margin = margin_cli.or(file_cfg.margin).unwrap_or(1.0);
    let warmup_ratio = args.warmup_ratio.or(file_cfg.warmup_ratio).unwrap_or(0.1);
    let max_tokens = args
        .max_tokens
        .or(file_cfg.max_tokens)
        .unwrap_or(defaults.max_tokens);
    let max_hard_negatives = max_hard_negatives_cli
        .or(file_cfg.max_hard_negatives)
        .unwrap_or(1);
    let max_steps = args.max_steps.or(file_cfg.max_steps);
    let seed = args.seed.or(file_cfg.seed).unwrap_or(42);
    let strength = args.strength.or(file_cfg.strength).unwrap_or(1.0);
    let f32_mode = args.f32 || file_cfg.f32.unwrap_or(false);

    if rank == 0 || epochs == 0 || batch_size == 0 || max_tokens == 0 {
        bail!("--rank, --epochs, --batch-size, and --max-tokens must all be >= 1");
    }
    if max_steps == Some(0) {
        bail!("--max-steps must be >= 1");
    }
    if !alpha.is_finite() || alpha <= 0.0 || !lr.is_finite() || lr <= 0.0 {
        bail!("--alpha and --lr must be finite and > 0");
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        bail!("--temperature must be finite and > 0");
    }
    if !margin.is_finite() || margin <= 0.0 {
        bail!("--margin must be finite and > 0");
    }
    if !warmup_ratio.is_finite() || !(0.0..=0.5).contains(&warmup_ratio) {
        bail!("--warmup-ratio must be in [0.0, 0.5]");
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        bail!("--weight-decay must be finite and >= 0");
    }
    if !strength.is_finite() {
        bail!("--strength must be finite");
    }

    let cfg = LoraTrainConfig {
        rank,
        alpha,
        targets: LoraTargets::parse(targets_str)?,
        epochs,
        batch_size,
        lr,
        weight_decay,
        temperature,
        margin,
        warmup_ratio,
        max_tokens,
        max_hard_negatives,
        max_steps,
        quantize_u8: !f32_mode,
        seed,
        adapter_out: args
            .adapter_out
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
    };
    Ok((cfg, strength))
}

fn is_engl_path(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("engl"))
}

#[derive(Subcommand)]
enum Command {
    /// Prepare leakage-free train/val JSONL pairs from indexed projects or an export file
    Prepare {
        /// Optional explicit directory of .md files or JSON/JSONL export (if omitted, discovers from registry.json)
        #[arg(long)]
        source: Option<PathBuf>,
        /// Ingest all registered projects from registry.json
        #[arg(long)]
        all_projects: bool,
        /// Specific project path or project_id (repeatable)
        #[arg(long = "project")]
        projects: Vec<String>,
        /// Include personal project memories (opt-in)
        #[arg(long)]
        include_personal: bool,
        /// Include subscribed group & global memories (opt-in)
        #[arg(long)]
        include_groups: bool,
        /// Output directory (created with 0700 permissions on Unix)
        #[arg(short, long)]
        out: PathBuf,
        /// Held-out validation split ratio in [0.0, 1.0)
        #[arg(long, default_value_t = 0.15)]
        val_ratio: f64,
        /// Hard negatives mined per example
        #[arg(long, default_value_t = 3)]
        max_negatives: usize,
        /// Eval JSON files to exclude for zero-leakage guarantee (repeatable)
        #[arg(long = "exclude-eval")]
        exclude_eval: Vec<String>,
        /// Deterministic split seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Fine-tune an embedding encoder (.engw) with LoRA (saves `.engl` adapter or merged `.engw`)
    Embed {
        /// Base .engw encoder path
        #[arg(long)]
        base: PathBuf,
        /// Base model name label for manifest metadata
        #[arg(long, default_value = "minilm-l6")]
        base_name: String,
        /// Tokenizer JSON path
        #[arg(long)]
        tokenizer: PathBuf,
        /// Training JSONL path (from `engram-train prepare`)
        #[arg(long)]
        train: PathBuf,
        /// Output path: `.engl` for standalone reversible LoRA adapter, or `.engw` for merged weights
        #[arg(short, long)]
        out: PathBuf,
        /// InfoNCE contrastive temperature (default 0.05)
        #[arg(long)]
        temperature: Option<f32>,
        /// Hard negatives sampled per example per step (rotated across epochs, default 1)
        #[arg(long)]
        max_hard_negatives: Option<usize>,
        /// Optional held-out val.jsonl for pre-activation self-eval gate
        #[arg(long)]
        val: Option<PathBuf>,
        /// Register and activate in <custom_models_dir>/manifest.toml after training
        #[arg(long)]
        activate: bool,
        /// Activate even if the held-out self-eval gate detects no gain
        #[arg(long)]
        force_activate: bool,
        #[command(flatten)]
        lora: CommonLoraArgs,
    },
    /// Fine-tune a cross-encoder reranker (.engw) with LoRA (zero reindex required!)
    Rerank {
        #[arg(long)]
        base: PathBuf,
        #[arg(long, default_value = "ms-marco-minilm-l6")]
        base_name: String,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        train: PathBuf,
        /// Output path: `.engl` for standalone reversible LoRA adapter, or `.engw` for merged weights
        #[arg(short, long)]
        out: PathBuf,
        /// Pairwise ranking margin (default 1.0)
        #[arg(long)]
        margin: Option<f32>,
        /// Optional held-out val.jsonl for pre-activation pairwise self-eval gate
        #[arg(long)]
        val: Option<PathBuf>,
        #[arg(long)]
        activate: bool,
        /// Activate even if the held-out self-eval gate detects no gain
        #[arg(long)]
        force_activate: bool,
        #[command(flatten)]
        lora: CommonLoraArgs,
    },
    /// Fine-tune a 3-class NLI contradiction detector (.engw) with LoRA (zero reindex required!)
    Nli {
        #[arg(long)]
        base: PathBuf,
        #[arg(long, default_value = "nli-minilm-l6")]
        base_name: String,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        train: PathBuf,
        /// Output path: `.engl` for standalone reversible LoRA adapter, or `.engw` for merged weights
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        activate: bool,
        #[command(flatten)]
        lora: CommonLoraArgs,
    },
    /// Show active custom models and version history per role
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Activate a previously registered custom model version
    Activate { role: String, version: String },
    /// Roll back a role to the previous custom version or to stock weights
    Rollback {
        role: String,
        #[arg(long)]
        to_stock: bool,
        #[arg(long, conflicts_with = "to_stock")]
        version: Option<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Prepare {
            source,
            all_projects,
            projects,
            include_personal,
            include_groups,
            out,
            val_ratio,
            max_negatives,
            exclude_eval,
            seed,
        } => {
            ensure_private_dir(&out)?;
            let cfg = PrepareConfig {
                val_ratio,
                max_negatives,
                seed,
                exclude_eval_paths: exclude_eval,
            };
            if let Some(src) = source {
                engram_train::prepare::run_prepare(
                    &src.to_string_lossy(),
                    &out.to_string_lossy(),
                    &cfg,
                )?;
            } else {
                let dirs = discover_memory_dirs(&IngestOptions {
                    all_projects,
                    projects,
                    include_personal,
                    include_groups,
                })?;
                if dirs.is_empty() {
                    bail!("no memory directories found (pass --all-projects, --project <path>, or --source <path>)");
                }
                let staging = out.join(".staging_memories");
                ensure_private_dir(&staging)?;
                let mut copied = 0usize;
                for (i, d) in dirs.iter().enumerate() {
                    let sub = staging.join(format!("p{i:03}"));
                    ensure_private_dir(&sub)?;
                    copy_md_tree(d, &sub)?;
                    copied += 1;
                }
                println!(
                    "Discovered {copied} memory store(s) from registry.json; preparing leakage-free dataset..."
                );
                let res = engram_train::prepare::run_prepare(
                    &staging.to_string_lossy(),
                    &out.to_string_lossy(),
                    &cfg,
                );
                let _ = std::fs::remove_dir_all(&staging);
                res?;
            }
            Ok(())
        }
        Command::Embed {
            base,
            base_name,
            tokenizer,
            train,
            out,
            temperature,
            max_hard_negatives,
            val,
            activate,
            force_activate,
            lora,
        } => {
            let (cfg, strength) = resolve_lora_cfg(
                &lora,
                RoleDefaults {
                    epochs: 4,
                    lr: 1e-4,
                    max_tokens: 128,
                },
                temperature,
                None,
                max_hard_negatives,
            )?;
            engram_train::lora::run_train(
                &base.to_string_lossy(),
                &tokenizer.to_string_lossy(),
                &train.to_string_lossy(),
                &out.to_string_lossy(),
                &cfg,
            )?;
            let out_is_engl = is_engl_path(&out);
            let mut gate_passed = true;
            let mut gate_notes = format!(
                "trained via engram-train embed (r={}, alpha={:.1}, lr={:.1e})",
                cfg.rank, cfg.alpha, cfg.lr
            );
            if let Some(val_path) = val.as_ref() {
                let base_m = engram_train::eval::eval_embed_jsonl_gate(
                    &base.to_string_lossy(),
                    &tokenizer.to_string_lossy(),
                    &val_path.to_string_lossy(),
                )?;
                let cand_m = if out_is_engl {
                    engram_train::eval::eval_embed_jsonl_gate_with_lora(
                        &base.to_string_lossy(),
                        Some(&out.to_string_lossy()),
                        strength,
                        &tokenizer.to_string_lossy(),
                        &val_path.to_string_lossy(),
                    )?
                } else {
                    engram_train::eval::eval_embed_jsonl_gate(
                        &out.to_string_lossy(),
                        &tokenizer.to_string_lossy(),
                        &val_path.to_string_lossy(),
                    )?
                };
                println!(
                    "Self-eval gate (n={}, body-only): base MRR@10={:.3} (P@1={:.3}, R@5={:.3}) -> cand MRR@10={:.3} (P@1={:.3}, R@5={:.3})",
                    cand_m.queries,
                    base_m.mrr_at_10,
                    base_m.p_at_1,
                    base_m.r_at_5,
                    cand_m.mrr_at_10,
                    cand_m.p_at_1,
                    cand_m.r_at_5,
                );
                gate_passed =
                    cand_m.mrr_at_10 >= base_m.mrr_at_10 && cand_m.r_at_5 + 0.01 >= base_m.r_at_5;
                println!("  gate: {}", if gate_passed { "PASS" } else { "REJECT" });
                gate_notes = format!(
                    "r={} val(n={}): MRR@10 {:.3}->{:.3}, R@5 {:.3}->{:.3}",
                    cfg.rank,
                    cand_m.queries,
                    base_m.mrr_at_10,
                    cand_m.mrr_at_10,
                    base_m.r_at_5,
                    cand_m.r_at_5
                );
            }
            if activate || force_activate {
                let should_activate = gate_passed || force_activate;
                let status = if should_activate {
                    "active"
                } else {
                    "rejected"
                };
                let (dir, mut m) = CustomModelManifest::load_default()?;
                let entry = if out_is_engl {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Embed,
                        &base_name,
                        &base,
                        &out,
                        strength,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                } else if let Some(ref adapter_p) = lora.adapter_out {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Embed,
                        &base_name,
                        &base,
                        adapter_p,
                        strength,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                } else {
                    m.register_version_with_status(
                        &dir,
                        ModelRole::Embed,
                        &base_name,
                        &out,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                };
                if should_activate {
                    println!(
                        "Activated custom embed model {} ({})",
                        entry.id,
                        dir.display()
                    );
                    println!("NOTE: Embedding space changed — run `engramdb daemon restart && engramdb reindex --embeddings-only` on indexed projects.");
                } else {
                    bail!(
                        "self-eval gate did not improve over stock ({gate_notes}); registered {} as rejected (pass --force-activate to override)",
                        entry.id
                    );
                }
            }
            Ok(())
        }
        Command::Rerank {
            base,
            base_name,
            tokenizer,
            train,
            out,
            margin,
            val,
            activate,
            force_activate,
            lora,
        } => {
            let (cfg, strength) = resolve_lora_cfg(
                &lora,
                RoleDefaults {
                    epochs: 3,
                    lr: 5e-5,
                    max_tokens: 128,
                },
                None,
                margin,
                None,
            )?;
            engram_train::lora::run_train_rerank(
                &base.to_string_lossy(),
                &tokenizer.to_string_lossy(),
                &train.to_string_lossy(),
                &out.to_string_lossy(),
                &cfg,
            )?;
            let out_is_engl = is_engl_path(&out);
            let mut gate_passed = true;
            let mut gate_notes = format!(
                "trained via engram-train rerank (r={}, alpha={:.1}, lr={:.1e})",
                cfg.rank, cfg.alpha, cfg.lr
            );
            if let Some(val_path) = val.as_ref() {
                let base_m = engram_train::eval::eval_rerank_jsonl_gate(
                    &base.to_string_lossy(),
                    &tokenizer.to_string_lossy(),
                    &val_path.to_string_lossy(),
                    200,
                )?;
                let cand_m = if out_is_engl {
                    engram_train::eval::eval_rerank_jsonl_gate_with_lora(
                        &base.to_string_lossy(),
                        Some(&out.to_string_lossy()),
                        strength,
                        &tokenizer.to_string_lossy(),
                        &val_path.to_string_lossy(),
                        200,
                    )?
                } else {
                    engram_train::eval::eval_rerank_jsonl_gate(
                        &out.to_string_lossy(),
                        &tokenizer.to_string_lossy(),
                        &val_path.to_string_lossy(),
                        200,
                    )?
                };
                println!(
                    "Self-eval gate (n={} triples): base win={:.3} (margin={:+.3}) -> cand win={:.3} (margin={:+.3})",
                    cand_m.triples,
                    base_m.pairwise_win_rate,
                    base_m.mean_margin,
                    cand_m.pairwise_win_rate,
                    cand_m.mean_margin,
                );
                gate_passed = cand_m.pairwise_win_rate > base_m.pairwise_win_rate
                    || (cand_m.pairwise_win_rate == base_m.pairwise_win_rate
                        && cand_m.mean_margin >= base_m.mean_margin);
                println!("  gate: {}", if gate_passed { "PASS" } else { "REJECT" });
                gate_notes = format!(
                    "r={} val(n={}): win {:.3}->{:.3}, margin {:+.3}->{:+.3}",
                    cfg.rank,
                    cand_m.triples,
                    base_m.pairwise_win_rate,
                    cand_m.pairwise_win_rate,
                    base_m.mean_margin,
                    cand_m.mean_margin
                );
            }
            if activate || force_activate {
                let should_activate = gate_passed || force_activate;
                let status = if should_activate {
                    "active"
                } else {
                    "rejected"
                };
                let (dir, mut m) = CustomModelManifest::load_default()?;
                let entry = if out_is_engl {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Rerank,
                        &base_name,
                        &base,
                        &out,
                        strength,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                } else if let Some(ref adapter_p) = lora.adapter_out {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Rerank,
                        &base_name,
                        &base,
                        adapter_p,
                        strength,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                } else {
                    m.register_version_with_status(
                        &dir,
                        ModelRole::Rerank,
                        &base_name,
                        &out,
                        &tokenizer,
                        status,
                        &gate_notes,
                    )?
                };
                if should_activate {
                    println!(
                        "Activated custom reranker {} (zero reindex required)",
                        entry.id
                    );
                } else {
                    bail!(
                        "self-eval gate did not improve over stock ({gate_notes}); registered {} as rejected (pass --force-activate to override)",
                        entry.id
                    );
                }
            }
            Ok(())
        }
        Command::Nli {
            base,
            base_name,
            tokenizer,
            train,
            out,
            activate,
            lora,
        } => {
            let (cfg, strength) = resolve_lora_cfg(
                &lora,
                RoleDefaults {
                    epochs: 6,
                    lr: 5e-4,
                    max_tokens: 96,
                },
                None,
                None,
                None,
            )?;
            engram_train::lora::run_train_nli(
                &base.to_string_lossy(),
                &tokenizer.to_string_lossy(),
                &train.to_string_lossy(),
                &out.to_string_lossy(),
                &cfg,
            )?;
            if activate {
                let (dir, mut m) = CustomModelManifest::load_default()?;
                let notes = format!(
                    "trained via engram-train nli (r={}, alpha={:.1})",
                    cfg.rank, cfg.alpha
                );
                let entry = if is_engl_path(&out) {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Nli,
                        &base_name,
                        &base,
                        &out,
                        strength,
                        &tokenizer,
                        "active",
                        &notes,
                    )?
                } else if let Some(ref adapter_p) = lora.adapter_out {
                    m.register_adapter_version_with_status(
                        &dir,
                        ModelRole::Nli,
                        &base_name,
                        &base,
                        adapter_p,
                        strength,
                        &tokenizer,
                        "active",
                        &notes,
                    )?
                } else {
                    m.register_version_with_status(
                        &dir,
                        ModelRole::Nli,
                        &base_name,
                        &out,
                        &tokenizer,
                        "active",
                        &notes,
                    )?
                };
                println!(
                    "Activated custom NLI model {} (zero reindex required)",
                    entry.id
                );
            }
            Ok(())
        }
        Command::Status { json } => {
            let (dir, m) = CustomModelManifest::load_default()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&m)?);
            } else {
                println!("Custom models dir: {}", dir.display());
                for role in [ModelRole::Embed, ModelRole::Rerank, ModelRole::Nli] {
                    if let Some(rm) = m.roles.get(role.as_str()) {
                        println!(
                            "  {:6}: active={} ({} versions)",
                            role.as_str(),
                            rm.active.as_deref().unwrap_or("stock"),
                            rm.versions.len()
                        );
                    } else {
                        println!("  {:6}: active=stock (0 custom versions)", role.as_str());
                    }
                }
            }
            Ok(())
        }
        Command::Activate { role, version } => {
            let r = ModelRole::parse(&role)?;
            let (dir, mut m) = CustomModelManifest::load_default()?;
            m.activate(&dir, r, &version)?;
            println!("Activated {} -> {}", r.as_str(), version);
            if r == ModelRole::Embed {
                println!("NOTE: Embedding space changed — run `engramdb daemon restart && engramdb reindex --embeddings-only`.");
            }
            Ok(())
        }
        Command::Rollback {
            role,
            to_stock,
            version,
        } => {
            let r = ModelRole::parse(&role)?;
            let (dir, mut m) = CustomModelManifest::load_default()?;
            let active = m.rollback(&dir, r, to_stock, version.as_deref())?;
            println!(
                "Rolled back {} -> {}",
                r.as_str(),
                active.as_deref().unwrap_or("stock")
            );
            Ok(())
        }
    }
}

fn copy_md_tree(src: &std::path::Path, dst: &std::path::Path) -> Result<()> {
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let p = entry.path();
        if ft.is_dir() {
            let sub = dst.join(entry.file_name());
            std::fs::create_dir_all(&sub)?;
            copy_md_tree(&p, &sub)?;
        } else if ft.is_file() && p.extension().is_some_and(|e| e == "md") {
            std::fs::copy(&p, dst.join(entry.file_name()))?;
        }
    }
    Ok(())
}
