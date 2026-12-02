//! Retrieval quality evaluation (`cargo xtask eval`) of any `.engw` model
//! against `tools/eval-corpus/engramdb_eval.json`.
//!
//! Computes P@1, R@5, MRR@10, and nDCG@10 overall and per query archetype
//! (`title_echo`, `keyword`, `tag_only`, `natural`, `paraphrase`,
//! `buried_fact`, `distractor_trap`) using max-pooled field/chunk vectors
//! (matching `LanceIndex::vector_search`).

use std::collections::HashMap;
use std::fs;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use engram_infer::kernels::dot_f32;
use engram_infer::{Encoder, Workspace};
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

const MAX_TOKENS: usize = 256;
const ARCHETYPE_ORDER: &[&str] = &[
    "title_echo",
    "keyword",
    "tag_only",
    "natural",
    "paraphrase",
    "buried_fact",
    "distractor_trap",
];

#[derive(Debug, Deserialize)]
struct EvalCorpus {
    memories: Vec<EvalMemory>,
    queries: Vec<EvalQuery>,
}

#[derive(Debug, Deserialize)]
struct EvalMemory {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct EvalQuery {
    #[allow(dead_code)]
    id: String,
    text: String,
    archetype: String,
    relevant: HashMap<String, u32>,
}

#[derive(Default, Clone, Copy)]
struct Metrics {
    n: usize,
    p_at_1: f64,
    r_at_5: f64,
    mrr_at_10: f64,
    ndcg_at_10: f64,
}

impl Metrics {
    fn add(&mut self, p1: f64, r5: f64, mrr: f64, ndcg: f64) {
        self.n += 1;
        self.p_at_1 += p1;
        self.r_at_5 += r5;
        self.mrr_at_10 += mrr;
        self.ndcg_at_10 += ndcg;
    }

    fn avg(&self) -> (f64, f64, f64, f64) {
        let d = self.n.max(1) as f64;
        (
            self.p_at_1 / d,
            self.r_at_5 / d,
            self.mrr_at_10 / d,
            self.ndcg_at_10 / d,
        )
    }
}

fn embed_text(
    enc: &Encoder,
    model_kind: engram_infer::ModelKind,
    tok: &Tokenizer,
    text: &str,
    ws: &mut Workspace,
) -> Result<Vec<f32>> {
    let encoding = tok
        .encode(text, true)
        .map_err(|e| anyhow!("tokenize failed: {e}"))?;
    let mask = encoding.get_attention_mask();
    let raw_ids = encoding.get_ids();
    let raw_types = encoding.get_type_ids();
    let vocab_size = enc.word_embeddings.rows();
    let mut ids = Vec::with_capacity(raw_ids.len());
    let mut types = Vec::with_capacity(raw_types.len());
    for ((&id, &ty), &m) in raw_ids.iter().zip(raw_types.iter()).zip(mask.iter()) {
        if m != 0 {
            let uid = id as usize;
            if uid >= vocab_size {
                anyhow::bail!(
                    "token id {uid} exceeds model vocab size {vocab_size} (was model converted with --trim-vocab?)"
                );
            }
            ids.push(uid);
            types.push(ty as usize);
        }
    }
    if ids.is_empty() {
        return Ok(vec![0.0f32; enc.config.hidden_size]);
    }
    let alibi = matches!(model_kind, engram_infer::ModelKind::JinaBert)
        .then(|| engram_infer::alibi_bias(enc.config.num_heads, ids.len()));
    let rows = enc.forward_with_types(&ids, Some(&types), alibi.as_deref(), ws);
    let mut out = vec![0.0f32; enc.config.hidden_size];
    engram_infer::kernels::mean_pool_l2(&rows, ids.len(), enc.config.hidden_size, &mut out);
    Ok(out)
}

/// Splits long content into ~800-char overlapping chunks (approximating 256-token
/// windows) so buried facts in 1,400–1,800 char memories are embedded.
fn memory_views(m: &EvalMemory) -> Vec<String> {
    let mut views = Vec::new();
    let mut header = String::new();
    if !m.title.is_empty() {
        header.push_str(&m.title);
    }
    if !m.tags.is_empty() {
        if !header.is_empty() {
            header.push('\n');
        }
        header.push_str(&m.tags.join(" "));
    }
    if !header.is_empty() {
        views.push(header);
    }
    if !m.summary.is_empty() && m.summary != m.content {
        views.push(m.summary.clone());
    }
    if !m.content.is_empty() {
        let chars: Vec<char> = m.content.chars().collect();
        let chunk_len = 800usize;
        let stride = 650usize;
        let mut start = 0;
        while start < chars.len() {
            let end = (start + chunk_len).min(chars.len());
            views.push(chars[start..end].iter().collect());
            if end == chars.len() {
                break;
            }
            start += stride;
        }
    }
    if views.is_empty() {
        views.push(String::new());
    }
    views
}

pub fn run_with_reranker(
    model_path: &str,
    tokenizer_path: &str,
    corpus_path: &str,
    reranker: Option<(&str, &str, usize)>,
) -> Result<()> {
    run_with_reranker_and_lora(
        model_path,
        None,
        tokenizer_path,
        corpus_path,
        reranker,
        None,
        1.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_with_reranker_and_lora(
    model_path: &str,
    embed_lora_path: Option<&str>,
    tokenizer_path: &str,
    corpus_path: &str,
    reranker: Option<(&str, &str, usize)>,
    reranker_lora_path: Option<&str>,
    strength: f32,
) -> Result<()> {
    let t_load = Instant::now();
    let engw_bytes = fs::read(model_path).with_context(|| format!("read {model_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&engw_bytes)
        .context("parse .engw header")?
        .header();
    let enc = if let Some(lp) = embed_lora_path {
        let lb = fs::read(lp).with_context(|| format!("read embed lora {lp}"))?;
        Encoder::from_engw_with_lora(&engw_bytes, &lb, strength).context("load .engw + .engl")?
    } else {
        Encoder::from_engw(&engw_bytes).context("load .engw")?
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let max_len = enc
        .position_embeddings
        .as_ref()
        .map_or(MAX_TOKENS, |p| p.rows().min(MAX_TOKENS));

    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let loaded_reranker = if let Some((rm_path, rt_path, top_k)) = reranker {
        let t_r = Instant::now();
        let rb = fs::read(rm_path).with_context(|| format!("read reranker {rm_path}"))?;
        let r_hdr = engram_infer::EngwReader::parse(&rb)
            .context("parse reranker .engw header")?
            .header();
        let ce = if let Some(rlp) = reranker_lora_path {
            let rlb = fs::read(rlp).with_context(|| format!("read reranker lora {rlp}"))?;
            engram_infer::CrossEncoder::from_engw_with_lora(&rb, &rlb, strength)
                .context("load reranker .engw + .engl")?
        } else {
            engram_infer::CrossEncoder::from_engw(&rb).context("load reranker .engw")?
        };
        if ce.head.num_labels != 1 {
            anyhow::bail!(
                "reranker expects num_labels == 1, got {}",
                ce.head.num_labels
            );
        }
        let r_load_ms = t_r.elapsed().as_secs_f64() * 1e3;
        let r_max = ce
            .encoder
            .position_embeddings
            .as_ref()
            .map_or(MAX_TOKENS, |p| p.rows().min(MAX_TOKENS));
        let mut rtok = Tokenizer::from_file(rt_path)
            .map_err(|e| anyhow!("load reranker tokenizer {rt_path}: {e}"))?;
        rtok.with_padding(None);
        rtok.with_truncation(Some(TruncationParams {
            max_length: r_max,
            strategy: TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("configure reranker truncation: {e}"))?;
        Some((ce, r_hdr.model_kind, rtok, top_k, r_load_ms, rm_path))
    } else {
        None
    };

    let corpus_json =
        fs::read_to_string(corpus_path).with_context(|| format!("read {corpus_path}"))?;
    let corpus: EvalCorpus = serde_json::from_str(&corpus_json).context("parse eval corpus")?;

    let mut ws = Workspace::default();
    let mut embed_ms_total = 0.0f64;
    let mut texts_embedded = 0usize;

    type MemViews<'a> = (&'a str, Vec<(String, Vec<f32>)>);
    let mut mem_vecs: Vec<MemViews<'_>> = Vec::with_capacity(corpus.memories.len());
    for m in &corpus.memories {
        let views = memory_views(m);
        let mut vecs = Vec::with_capacity(views.len());
        for v in views {
            let t0 = Instant::now();
            let emb = embed_text(&enc, hdr.model_kind, &tok, &v, &mut ws)?;
            embed_ms_total += t0.elapsed().as_secs_f64() * 1e3;
            vecs.push((v, emb));
            texts_embedded += 1;
        }
        mem_vecs.push((m.id.as_str(), vecs));
    }

    let mut overall = Metrics::default();
    let mut by_arch: HashMap<String, Metrics> = HashMap::new();
    let mut rerank_pairs = 0usize;
    let mut rerank_ms_total = 0.0f64;

    for q in &corpus.queries {
        let t0 = Instant::now();
        let qv = embed_text(&enc, hdr.model_kind, &tok, &q.text, &mut ws)?;
        embed_ms_total += t0.elapsed().as_secs_f64() * 1e3;
        texts_embedded += 1;

        let mut scored: Vec<(&str, f32, &str)> = mem_vecs
            .iter()
            .map(|(id, vecs)| {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_text = "";
                for (txt, v) in vecs {
                    let s = dot_f32(&qv, v);
                    if s > best_score {
                        best_score = s;
                        best_text = txt.as_str();
                    }
                }
                (*id, best_score, best_text)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        if let Some((ref ce, r_kind, ref rtok, top_k, _, _)) = loaded_reranker {
            let k = top_k.min(scored.len());
            let t_rr = Instant::now();
            let vocab_size = ce.encoder.word_embeddings.rows();
            let type_rows = ce.encoder.token_type_embeddings.as_ref().map(|t| t.rows());
            let pos_rows = ce.encoder.position_embeddings.as_ref().map(|p| p.rows());
            for item in &mut scored[..k] {
                let encoding = rtok
                    .encode((q.text.as_str(), item.2), true)
                    .map_err(|e| anyhow!("rerank tokenize failed: {e}"))?;
                let mut ids = Vec::with_capacity(encoding.len());
                let mut types = Vec::with_capacity(encoding.len());
                for ((&id, &ty), &m) in encoding
                    .get_ids()
                    .iter()
                    .zip(encoding.get_type_ids().iter())
                    .zip(encoding.get_attention_mask().iter())
                {
                    if m != 0 {
                        let uid = id as usize;
                        let uty = ty as usize;
                        if uid >= vocab_size {
                            anyhow::bail!("rerank token id {uid} >= vocab {vocab_size}");
                        }
                        if let Some(tr) = type_rows {
                            if uty >= tr {
                                anyhow::bail!("rerank token type id {uty} >= type_rows {tr}");
                            }
                        }
                        ids.push(uid);
                        types.push(uty);
                    }
                }
                if ids.is_empty() {
                    item.1 = f32::NEG_INFINITY;
                    continue;
                }
                if let Some(pr) = pos_rows {
                    if ids.len() > pr {
                        anyhow::bail!("rerank sequence len {} > pos_rows {pr}", ids.len());
                    }
                }
                let alibi = matches!(r_kind, engram_infer::ModelKind::JinaBert)
                    .then(|| engram_infer::alibi_bias(ce.encoder.config.num_heads, ids.len()));
                item.1 = ce.rerank_logit(&ids, Some(&types), alibi.as_deref(), &mut ws);
                rerank_pairs += 1;
            }
            rerank_ms_total += t_rr.elapsed().as_secs_f64() * 1e3;
            scored[..k].sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let total_rel = q.relevant.values().filter(|&&g| g > 0).count().max(1) as f64;
        let grade = |id: &str| -> u32 { *q.relevant.get(id).unwrap_or(&0) };

        let p1 = if !scored.is_empty() && grade(scored[0].0) > 0 {
            1.0
        } else {
            0.0
        };
        let hits5 = scored
            .iter()
            .take(5)
            .filter(|(id, _, _)| grade(id) > 0)
            .count() as f64;
        let r5 = hits5 / total_rel;

        let mrr = scored
            .iter()
            .take(10)
            .enumerate()
            .find_map(|(rank, (id, _, _))| (grade(id) > 0).then(|| 1.0 / (rank as f64 + 1.0)))
            .unwrap_or(0.0);

        let dcg: f64 = scored
            .iter()
            .take(10)
            .enumerate()
            .map(|(rank, (id, _, _))| {
                let g = grade(id) as f64;
                if g > 0.0 {
                    (2.0f64.powf(g) - 1.0) / (rank as f64 + 2.0).log2()
                } else {
                    0.0
                }
            })
            .sum();
        let mut ideal_grades: Vec<u32> = q.relevant.values().copied().filter(|&g| g > 0).collect();
        ideal_grades.sort_unstable_by(|a, b| b.cmp(a));
        let idcg: f64 = ideal_grades
            .iter()
            .take(10)
            .enumerate()
            .map(|(rank, &g)| (2.0f64.powf(g as f64) - 1.0) / (rank as f64 + 2.0).log2())
            .sum();
        let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };

        overall.add(p1, r5, mrr, ndcg);
        by_arch
            .entry(q.archetype.clone())
            .or_default()
            .add(p1, r5, mrr, ndcg);
    }

    let embed_ms = embed_ms_total;
    let ms_per_text = embed_ms / texts_embedded.max(1) as f64;
    let (p1, r5, mrr, ndcg) = overall.avg();

    println!(
        "Model: {model_path} ({}L, H={}, load {load_ms:.1} ms)",
        enc.layers.len(),
        enc.config.hidden_size
    );
    println!(
        "Embedded {texts_embedded} texts in {:.2} s ({ms_per_text:.1} ms/text)",
        embed_ms / 1000.0
    );
    if let Some((ref ce, _, _, top_k, r_load_ms, rm_path)) = loaded_reranker {
        println!(
            "Reranker: {rm_path} ({}L, H={}, top_k={top_k}, load {r_load_ms:.1} ms, {rerank_pairs} pairs in {:.2} s = {:.1} ms/pair)",
            ce.encoder.layers.len(),
            ce.encoder.config.hidden_size,
            rerank_ms_total / 1000.0,
            rerank_ms_total / rerank_pairs.max(1) as f64,
        );
    }
    println!();
    println!("=== OVERALL (n={}) ===", overall.n);
    println!("  P@1={p1:.3}  R@5={r5:.3}  MRR@10={mrr:.3}  nDCG@10={ndcg:.3}");
    println!("  (ORT baseline from RESULTS.txt: P@1=0.806  R@5=0.799  MRR=0.767  nDCG=0.799)\n");

    println!("=== BY ARCHETYPE ===");
    println!(
        "{:<16} {:>4} {:>8} {:>8} {:>8} {:>8}",
        "archetype", "n", "P@1", "R@5", "MRR@10", "nDCG@10"
    );
    println!("{}", "-".repeat(58));
    for &arch in ARCHETYPE_ORDER {
        if let Some(m) = by_arch.get(arch) {
            let (ap1, ar5, amrr, andcg) = m.avg();
            println!(
                "{arch:<16} {:>4} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
                m.n, ap1, ar5, amrr, andcg
            );
        }
    }
    let mut extra_arches: Vec<&String> = by_arch
        .keys()
        .filter(|k| !ARCHETYPE_ORDER.contains(&k.as_str()))
        .collect();
    extra_arches.sort();
    for arch in extra_arches {
        if let Some(m) = by_arch.get(arch) {
            let (ap1, ar5, amrr, andcg) = m.avg();
            println!(
                "{arch:<16} {:>4} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
                m.n, ap1, ar5, amrr, andcg
            );
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct NliEvalRow {
    premise: String,
    hypothesis: String,
    label: usize,
}

/// Evaluates a 3-class NLI [`engram_infer::CrossEncoder`] `.engw` on a JSONL
/// dataset (`{"premise": ..., "hypothesis": ..., "label": 0|1|2}`), reporting
/// overall accuracy, contradiction precision/recall, cold load, and `ms/pair`.
pub fn run_nli(model_path: &str, tokenizer_path: &str, data_jsonl_path: &str) -> Result<()> {
    let t_load = Instant::now();
    let bytes = fs::read(model_path).with_context(|| format!("read {model_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&bytes)
        .context("parse NLI .engw header")?
        .header();
    let ce = engram_infer::CrossEncoder::from_engw(&bytes).context("load NLI .engw")?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    if ce.head.num_labels != 3 {
        anyhow::bail!(
            "eval-nli expects num_labels == 3, got {}",
            ce.head.num_labels
        );
    }

    let max_len = ce
        .encoder
        .position_embeddings
        .as_ref()
        .map_or(MAX_TOKENS, |p| p.rows().min(MAX_TOKENS));
    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let raw =
        fs::read_to_string(data_jsonl_path).with_context(|| format!("read {data_jsonl_path}"))?;
    let vocab_size = ce.encoder.word_embeddings.rows();
    let type_rows = ce.encoder.token_type_embeddings.as_ref().map(|t| t.rows());
    let pos_rows = ce.encoder.position_embeddings.as_ref().map(|p| p.rows());

    let mut ws = Workspace::default();
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut contra_tp = 0usize;
    let mut contra_fp = 0usize;
    let mut contra_fn = 0usize;
    let mut infer_ms = 0.0f64;

    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: NliEvalRow = serde_json::from_str(trimmed)
            .with_context(|| format!("parse NLI eval JSONL line {}", line_no + 1))?;
        if row.label > 2 {
            anyhow::bail!(
                "invalid NLI label {} on line {} (expected 0=contradiction, 1=entailment, 2=neutral)",
                row.label,
                line_no + 1
            );
        }
        let enc = tok
            .encode((row.premise.as_str(), row.hypothesis.as_str()), true)
            .map_err(|e| anyhow!("tokenize NLI pair failed: {e}"))?;
        let mut ids = Vec::with_capacity(enc.len());
        let mut types = Vec::with_capacity(enc.len());
        for ((&id, &ty), &m) in enc
            .get_ids()
            .iter()
            .zip(enc.get_type_ids().iter())
            .zip(enc.get_attention_mask().iter())
        {
            if m != 0 {
                let uid = id as usize;
                let uty = ty as usize;
                if uid >= vocab_size {
                    anyhow::bail!("NLI token id {uid} >= vocab {vocab_size}");
                }
                if let Some(tr) = type_rows {
                    if uty >= tr {
                        anyhow::bail!("NLI token type {uty} >= type_rows {tr}");
                    }
                }
                ids.push(uid);
                types.push(uty);
            }
        }
        if ids.is_empty() {
            ids.push(0);
            types.push(0);
        }
        if let Some(pr) = pos_rows {
            if ids.len() > pr {
                anyhow::bail!("NLI seq len {} > pos_rows {pr}", ids.len());
            }
        }
        let t0 = Instant::now();
        let alibi = matches!(hdr.model_kind, engram_infer::ModelKind::JinaBert)
            .then(|| engram_infer::alibi_bias(ce.encoder.config.num_heads, ids.len()));
        let probs = ce.nli_probs(&ids, Some(&types), alibi.as_deref(), &mut ws);
        infer_ms += t0.elapsed().as_secs_f64() * 1e3;

        let pred = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(2);
        total += 1;
        if pred == row.label {
            correct += 1;
        }
        match (pred == 0, row.label == 0) {
            (true, true) => contra_tp += 1,
            (true, false) => contra_fp += 1,
            (false, true) => contra_fn += 1,
            (false, false) => {}
        }
    }

    if total == 0 {
        anyhow::bail!("NLI eval dataset {data_jsonl_path} is empty");
    }

    let acc = correct as f64 / total as f64;
    let pred_contra = contra_tp + contra_fp;
    let gold_contra = contra_tp + contra_fn;
    let c_prec = contra_tp as f64 / pred_contra.max(1) as f64;
    let c_rec = contra_tp as f64 / gold_contra.max(1) as f64;
    println!(
        "NLI Model: {model_path} ({}L, H={}, load {load_ms:.1} ms)",
        ce.encoder.layers.len(),
        ce.encoder.config.hidden_size
    );
    println!(
        "Scored {total} pairs in {:.2} s ({:.1} ms/pair)",
        infer_ms / 1000.0,
        infer_ms / total as f64
    );
    println!(
        "Accuracy={acc:.3} ({correct}/{total})  Contradiction P={c_prec:.3} ({contra_tp}/{pred_contra}) R={c_rec:.3} ({contra_tp}/{gold_contra})"
    );
    Ok(())
}

/// Benchmarks a unified T5 `.engw` (`ModelKind::T5Seq2Seq`) on 8 representative
/// EngramDB memories, reporting cold load, per-title latency, and generated titles.
pub fn run_t5(model_path: &str, tokenizer_path: &str, max_new_tokens: usize) -> Result<()> {
    const SAMPLES: &[&str] = &[
        "PostgreSQL 16 primary database runs with synchronous replication enabled across two availability zones to prevent data loss during failover.",
        "Session tokens expire after 15 minutes of inactivity and require full re-authentication via OAuth2 PKCE flow.",
        "Kafka consumers commit offsets manually only after downstream database transactions succeed to guarantee at-least-once processing.",
        "The Rust inference crate forbids unsafe code using #![forbid(unsafe_code)] and uses fearless_simd for AVX2 and NEON kernels.",
        "HNSW vector index uses M=16 neighbors per node and ef_construction=200 for high recall on 384-dimensional embeddings.",
        "LoRA adapters are merged back into base weights during export so runtime inference incurs zero extra overhead.",
        "Kubernetes liveness probes check /healthz every 10 seconds and restart containers after three consecutive failures.",
        "Invoice totals are stored as integer minor units in cents and floating-point arithmetic is never used for monetary amounts.",
    ];

    let t_load = Instant::now();
    let bytes = fs::read(model_path).with_context(|| format!("read {model_path}"))?;
    let model = engram_infer::T5Model::from_engw(&bytes).context("load T5 .engw")?;
    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let vocab = model.shared_embeddings().rows();
    let run_one = |text: &str| -> Result<(String, Vec<usize>)> {
        let prompt = format!("summarize: {text}");
        let enc = tok
            .encode(prompt.as_str(), true)
            .map_err(|e| anyhow!("T5 tokenize failed: {e}"))?;
        let active: Vec<usize> = enc
            .get_ids()
            .iter()
            .zip(enc.get_attention_mask().iter())
            .filter_map(|(&id, &m)| (m != 0).then_some(id as usize))
            .collect();
        let truncated = active.len() > 512;
        let mut ids: Vec<usize> = active.into_iter().take(512).collect();
        if truncated {
            if let Some(last) = ids.last_mut() {
                *last = model.config.eos_token_id;
            }
        }
        for &id in &ids {
            if id >= vocab {
                anyhow::bail!("T5 input token id {id} >= vocab {vocab}");
            }
        }
        let gen = model.greedy_decode(&ids, max_new_tokens);
        let gen_u32: Vec<u32> = gen.iter().map(|&x| x as u32).collect();
        let raw = tok
            .decode(&gen_u32, true)
            .map_err(|e| anyhow!("T5 decode failed: {e}"))?;
        let title = raw.split_whitespace().take(6).collect::<Vec<_>>().join(" ");
        Ok((title, gen))
    };

    // Warmup
    let _ = run_one(SAMPLES[0])?;

    let mut results = Vec::with_capacity(SAMPLES.len());
    let t0 = Instant::now();
    for sample in SAMPLES {
        results.push(run_one(sample)?);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!(
        "T5 Model: {model_path} ({:.2} MiB, {}E+{}D, d_model={}, d_ff={}, load {load_ms:.1} ms)",
        bytes.len() as f64 / (1024.0 * 1024.0),
        model.enc_layers.len(),
        model.dec_layers.len(),
        model.config.d_model,
        model.config.d_ff,
    );
    for (i, (title, ids)) in results.iter().enumerate() {
        println!("  [{i}] {title:?}  (ids={ids:?})");
    }
    println!(
        "T5 .engw: {} titles in {:.1} ms ({:.1} ms/title)",
        SAMPLES.len(),
        total_ms,
        total_ms / SAMPLES.len() as f64
    );
    Ok(())
}

#[derive(Debug, Deserialize)]
struct ValPairRow {
    query: String,
    positive: String,
    #[serde(default)]
    negatives: Vec<String>,
}

/// Metrics returned by the query-stripped held-out embedding self-eval gate.
#[derive(Debug, Clone, Copy)]
pub struct EmbedGateMetrics {
    pub p_at_1: f64,
    pub r_at_5: f64,
    pub mrr_at_10: f64,
    pub queries: usize,
}

/// Evaluates an embedding `.engw` (optionally with a load-time `.engl` LoRA adapter)
/// on a held-out `val.jsonl` using ONLY the query-stripped `positive` bodies as the
/// candidate pool (preventing trivial title/summary verbatim matches).
pub fn eval_embed_jsonl_gate(
    model_path: &str,
    tokenizer_path: &str,
    val_jsonl_path: &str,
) -> Result<EmbedGateMetrics> {
    eval_embed_jsonl_gate_with_lora(model_path, None, 1.0, tokenizer_path, val_jsonl_path)
}

/// Evaluates an embedding `.engw` with an optional `.engl` LoRA adapter applied at load time.
pub fn eval_embed_jsonl_gate_with_lora(
    model_path: &str,
    lora_path: Option<&str>,
    strength: f32,
    tokenizer_path: &str,
    val_jsonl_path: &str,
) -> Result<EmbedGateMetrics> {
    let bytes = fs::read(model_path).with_context(|| format!("read {model_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&bytes)
        .context("parse .engw header")?
        .header();
    let enc = if let Some(lp) = lora_path {
        let lora_bytes = fs::read(lp).with_context(|| format!("read {lp}"))?;
        Encoder::from_engw_with_lora(&bytes, &lora_bytes, strength)
            .context("load .engw + .engl encoder")?
    } else {
        Encoder::from_engw(&bytes).context("load .engw encoder")?
    };
    let max_len = enc
        .position_embeddings
        .as_ref()
        .map_or(MAX_TOKENS, |p| p.rows().min(MAX_TOKENS));
    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let raw =
        fs::read_to_string(val_jsonl_path).with_context(|| format!("read {val_jsonl_path}"))?;
    let mut rows = Vec::new();
    for (ln, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let r: ValPairRow =
            serde_json::from_str(t).with_context(|| format!("parse val JSONL line {}", ln + 1))?;
        rows.push(r);
    }
    if rows.len() < 2 {
        anyhow::bail!(
            "val.jsonl needs >= 2 rows for self-eval (got {})",
            rows.len()
        );
    }

    let mut ws = Workspace::default();
    let mut doc_index: HashMap<String, usize> = HashMap::new();
    let mut doc_embs: Vec<Vec<f32>> = Vec::new();
    let mut row_doc_idx: Vec<usize> = Vec::with_capacity(rows.len());
    let mut query_embs: Vec<Vec<f32>> = Vec::with_capacity(rows.len());
    for r in &rows {
        let di = if let Some(&existing) = doc_index.get(&r.positive) {
            existing
        } else {
            let idx = doc_embs.len();
            doc_embs.push(embed_text(
                &enc,
                hdr.model_kind,
                &tok,
                &r.positive,
                &mut ws,
            )?);
            doc_index.insert(r.positive.clone(), idx);
            idx
        };
        row_doc_idx.push(di);
        query_embs.push(embed_text(&enc, hdr.model_kind, &tok, &r.query, &mut ws)?);
    }
    if doc_embs.len() < 2 {
        anyhow::bail!(
            "val.jsonl needs >= 2 distinct positive bodies for self-eval (got {})",
            doc_embs.len()
        );
    }

    let n = rows.len();
    let num_docs = doc_embs.len();
    let mut p1 = 0.0f64;
    let mut r5 = 0.0f64;
    let mut mrr10 = 0.0f64;
    for i in 0..n {
        let target_doc = row_doc_idx[i];
        let mut scored: Vec<(usize, f32)> = (0..num_docs)
            .map(|j| (j, dot_f32(&query_embs[i], &doc_embs[j])))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let rank = scored
            .iter()
            .position(|&(j, _)| j == target_doc)
            .unwrap_or(num_docs);
        if rank == 0 {
            p1 += 1.0;
        }
        if rank < 5 {
            r5 += 1.0;
        }
        if rank < 10 {
            mrr10 += 1.0 / (rank + 1) as f64;
        }
    }

    Ok(EmbedGateMetrics {
        p_at_1: p1 / n as f64,
        r_at_5: r5 / n as f64,
        mrr_at_10: mrr10 / n as f64,
        queries: n,
    })
}

/// Metrics returned by the pairwise reranker self-eval gate.
#[derive(Debug, Clone, Copy)]
pub struct RerankGateMetrics {
    pub pairwise_win_rate: f64,
    pub mean_margin: f64,
    pub triples: usize,
}

/// Evaluates a reranker `.engw` on `(query, positive, negative)` triples from
/// `val.jsonl`, measuring pairwise win rate (`s_pos > s_neg`) and mean margin.
pub fn eval_rerank_jsonl_gate(
    model_path: &str,
    tokenizer_path: &str,
    val_jsonl_path: &str,
    max_triples: usize,
) -> Result<RerankGateMetrics> {
    eval_rerank_jsonl_gate_with_lora(
        model_path,
        None,
        1.0,
        tokenizer_path,
        val_jsonl_path,
        max_triples,
    )
}

/// Evaluates a reranker `.engw` with an optional `.engl` LoRA adapter applied at load time.
pub fn eval_rerank_jsonl_gate_with_lora(
    model_path: &str,
    lora_path: Option<&str>,
    strength: f32,
    tokenizer_path: &str,
    val_jsonl_path: &str,
    max_triples: usize,
) -> Result<RerankGateMetrics> {
    if max_triples == 0 {
        anyhow::bail!("max_triples must be >= 1 for rerank self-eval");
    }
    let bytes = fs::read(model_path).with_context(|| format!("read {model_path}"))?;
    let hdr = engram_infer::EngwReader::parse(&bytes)
        .context("parse reranker .engw header")?
        .header();
    let ce = if let Some(lp) = lora_path {
        let lora_bytes = fs::read(lp).with_context(|| format!("read {lp}"))?;
        engram_infer::CrossEncoder::from_engw_with_lora(&bytes, &lora_bytes, strength)
            .context("load reranker .engw + .engl")?
    } else {
        engram_infer::CrossEncoder::from_engw(&bytes).context("load reranker .engw")?
    };
    if ce.head.num_labels != 1 {
        anyhow::bail!(
            "eval_rerank_jsonl_gate requires 1-logit reranker, got num_labels={}",
            ce.head.num_labels
        );
    }
    let max_len = ce
        .encoder
        .position_embeddings
        .as_ref()
        .map_or(MAX_TOKENS, |p| p.rows().min(MAX_TOKENS));
    let mut tok = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("load tokenizer {tokenizer_path}: {e}"))?;
    tok.with_padding(None);
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len,
        strategy: TruncationStrategy::LongestFirst,
        ..Default::default()
    }))
    .map_err(|e| anyhow!("configure truncation: {e}"))?;

    let vocab_size = ce.encoder.word_embeddings.rows();
    let type_rows = ce.encoder.token_type_embeddings.as_ref().map(|t| t.rows());
    let pos_rows = ce.encoder.position_embeddings.as_ref().map(|p| p.rows());
    let mut ws = Workspace::default();
    let mut score_pair = |q: &str, d: &str| -> Result<f32> {
        let enc = tok
            .encode((q, d), true)
            .map_err(|e| anyhow!("tokenize rerank pair: {e}"))?;
        let mut ids = Vec::with_capacity(enc.len());
        let mut types = Vec::with_capacity(enc.len());
        for ((&id, &ty), &m) in enc
            .get_ids()
            .iter()
            .zip(enc.get_type_ids().iter())
            .zip(enc.get_attention_mask().iter())
        {
            if m != 0 {
                let uid = id as usize;
                let uty = ty as usize;
                if uid >= vocab_size {
                    anyhow::bail!("token id {uid} >= vocab {vocab_size}");
                }
                if let Some(tr) = type_rows {
                    if uty >= tr {
                        anyhow::bail!("token type {uty} >= type_rows {tr}");
                    }
                }
                ids.push(uid);
                types.push(uty);
            }
        }
        if ids.is_empty() {
            ids.push(0);
            types.push(0);
        }
        if let Some(pr) = pos_rows {
            if ids.len() > pr {
                anyhow::bail!("seq len {} > pos_rows {pr}", ids.len());
            }
        }
        let alibi = matches!(hdr.model_kind, engram_infer::ModelKind::JinaBert)
            .then(|| engram_infer::alibi_bias(ce.encoder.config.num_heads, ids.len()));
        Ok(ce.rerank_logit(&ids, Some(&types), alibi.as_deref(), &mut ws))
    };

    let raw =
        fs::read_to_string(val_jsonl_path).with_context(|| format!("read {val_jsonl_path}"))?;
    let mut wins = 0usize;
    let mut total = 0usize;
    let mut margin_sum = 0.0f64;
    for (ln, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let r: ValPairRow =
            serde_json::from_str(t).with_context(|| format!("parse val JSONL line {}", ln + 1))?;
        if r.negatives.is_empty() {
            continue;
        }
        let s_pos = score_pair(&r.query, &r.positive)?;
        for neg in &r.negatives {
            if total >= max_triples {
                break;
            }
            let s_neg = score_pair(&r.query, neg)?;
            if s_pos > s_neg {
                wins += 1;
            }
            margin_sum += (s_pos - s_neg) as f64;
            total += 1;
        }
        if total >= max_triples {
            break;
        }
    }
    if total == 0 {
        anyhow::bail!(
            "val.jsonl contains no (query, positive, negative) triples for rerank self-eval"
        );
    }
    Ok(RerankGateMetrics {
        pairwise_win_rate: wins as f64 / total as f64,
        mean_margin: margin_sum / total as f64,
        triples: total,
    })
}
