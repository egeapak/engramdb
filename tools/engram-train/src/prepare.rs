//! `cargo xtask lora-prepare` — harvests real EngramDB memories (from a
//! directory of `.md` memory files or a JSON/JSONL export) into leakage-free
//! `(query, positive, hard_negatives)` JSONL train/val splits ready for
//! `cargo xtask lora-train` and `cargo xtask lora-rerank`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};

/// Configuration for `cargo xtask lora-prepare`.
#[derive(Debug, Clone)]
pub struct PrepareConfig {
    pub val_ratio: f64,
    pub max_negatives: usize,
    pub seed: u64,
    pub exclude_eval_paths: Vec<String>,
}

impl Default for PrepareConfig {
    fn default() -> Self {
        Self {
            val_ratio: 0.15,
            max_negatives: 3,
            seed: 42,
            exclude_eval_paths: Vec::new(),
        }
    }
}

/// Deserializes a field that may be encoded as either a single string or a list of strings.
fn deserialize_string_or_vec<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
        Null,
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(s) if s.is_empty() => Vec::new(),
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
        OneOrMany::Null => Vec::new(),
    })
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawMemory {
    #[serde(default)]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    content: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    tags: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    logical: Vec<String>,
    #[serde(default)]
    project: String,
}

#[derive(Debug, Deserialize)]
struct EvalMemoryExclusion {
    #[serde(default)]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    content: String,
}

#[derive(Debug, Deserialize)]
struct EvalCorpusFile {
    #[serde(default)]
    memories: Vec<EvalMemoryExclusion>,
    #[serde(default)]
    queries: Vec<EvalQuery>,
}

#[derive(Debug, Deserialize)]
struct EvalQuery {
    #[serde(default)]
    text: String,
    #[serde(default)]
    query: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LoraTrainRow {
    query: String,
    positive: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    negatives: Vec<String>,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pair_type: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    memory_id: String,
}

#[derive(Debug, Serialize)]
struct PrepareStats {
    total_loaded: usize,
    dropped_short_or_empty: usize,
    dropped_eval_leakage: usize,
    dropped_duplicate_id: usize,
    dropped_eval_query_pairs: usize,
    kept_memories: usize,
    train_memories: usize,
    val_memories: usize,
    train_pairs: usize,
    val_pairs: usize,
    title_keyword_pairs: usize,
    semantic_summary_pairs: usize,
    eval_files_checked: Vec<String>,
}

pub fn run_prepare(source: &str, out_dir: &str, cfg: &PrepareConfig) -> Result<()> {
    if !cfg.val_ratio.is_finite() || cfg.val_ratio < 0.0 || cfg.val_ratio >= 1.0 {
        bail!("--val-ratio must be in [0.0, 1.0), got {}", cfg.val_ratio);
    }

    let raw_memories = load_memories(Path::new(source))?;
    let total_loaded = raw_memories.len();
    if total_loaded == 0 {
        bail!("no memories found in '{source}'");
    }

    // Build leakage exclusion sets from explicit --exclude-eval files plus default eval corpora if present.
    let mut eval_paths = cfg.exclude_eval_paths.clone();
    for default_eval in [
        "tools/eval-corpus/engramdb_eval.json",
        "tools/eval-corpus/engramdb_eval_hard.json",
    ] {
        if Path::new(default_eval).exists() && !eval_paths.iter().any(|p| p == default_eval) {
            eval_paths.push(default_eval.to_string());
        }
    }
    let exclusions = load_eval_exclusions(&eval_paths)?;

    let mut dropped_short = 0usize;
    let mut dropped_leakage = 0usize;
    let mut dropped_duplicate_id = 0usize;
    let mut kept: Vec<RawMemory> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();

    for (idx, mut m) in raw_memories.into_iter().enumerate() {
        m.title = m.title.trim().to_string();
        m.summary = m.summary.trim().to_string();
        m.content = m.content.replace("\r\n", "\n").trim().to_string();
        if m.id.trim().is_empty() {
            m.id = format!("mem_{idx:06}");
        }
        let body_len = m.content.len().max(m.summary.len());
        if body_len < 30 || (m.title.is_empty() && m.summary.is_empty() && m.content.len() < 80) {
            dropped_short += 1;
            continue;
        }
        let norm_title = normalize_text(&m.title);
        let norm_content_prefix = normalize_prefix(&m.content, 120);
        let norm_summary_prefix = normalize_prefix(&m.summary, 120);
        if exclusions.ids.contains(&m.id)
            || (!norm_title.is_empty() && exclusions.titles.contains(&norm_title))
            || (!norm_content_prefix.is_empty()
                && exclusions.snippets.contains(&norm_content_prefix))
            || (!norm_summary_prefix.is_empty()
                && exclusions.snippets.contains(&norm_summary_prefix))
        {
            dropped_leakage += 1;
            continue;
        }
        if !seen_ids.insert(m.id.clone()) {
            dropped_duplicate_id += 1;
            continue;
        }
        kept.push(m);
    }

    if kept.len() < 2 {
        bail!(
            "need at least 2 non-excluded memories after filtering (loaded={total_loaded}, short={dropped_short}, leakage={dropped_leakage}, dup={dropped_duplicate_id}, kept={})",
            kept.len()
        );
    }

    // Precompute document text and token sets for hard-negative mining.
    let docs: Vec<String> = kept.iter().map(format_memory_doc).collect();
    let token_sets: Vec<HashSet<String>> = docs.iter().map(|d| tokenize_words(d)).collect();

    // Deterministic memory-ID split (disjoint train vs val memories, zero cross-split leakage).
    let mut is_val = vec![false; kept.len()];
    for (i, m) in kept.iter().enumerate() {
        let h = fnv1a_hash(m.id.as_bytes(), cfg.seed);
        let frac = (h as f64) / (u64::MAX as f64);
        is_val[i] = frac < cfg.val_ratio;
    }
    // Guarantee non-empty train split, and when val_ratio > 0 with >= 2 memories, non-empty val split.
    if is_val.iter().all(|&v| v) {
        is_val[0] = false;
    } else if cfg.val_ratio > 0.0 && kept.len() >= 2 && is_val.iter().all(|&v| !v) {
        let last = kept.len() - 1;
        is_val[last] = true;
    }

    let mut train_rows = Vec::new();
    let mut val_rows = Vec::new();
    let mut title_keyword_pairs = 0usize;
    let mut semantic_summary_pairs = 0usize;
    let mut dropped_eval_query_pairs = 0usize;

    for (i, m) in kept.iter().enumerate() {
        // Mine hard negatives ONLY from the same split (so val docs never leak into train negatives!).
        let neg_indices = mine_hard_negatives(i, &kept, &token_sets, &is_val, cfg.max_negatives);
        let negatives: Vec<String> = neg_indices.iter().map(|&ni| docs[ni].clone()).collect();
        let pairs = build_pairs_for_memory(i, m, &docs[i], cfg.seed);

        for (query, positive, pair_type) in pairs {
            // Drop any generated query that matches a held-out eval query.
            let norm_q = normalize_text(&query);
            if !norm_q.is_empty() && exclusions.queries.contains(&norm_q) {
                dropped_eval_query_pairs += 1;
                continue;
            }
            if pair_type == "title_keyword" {
                title_keyword_pairs += 1;
            } else {
                semantic_summary_pairs += 1;
            }
            let row = LoraTrainRow {
                query,
                positive,
                negatives: negatives.clone(),
                pair_type: pair_type.to_string(),
                memory_id: m.id.clone(),
            };
            if is_val[i] {
                val_rows.push(row);
            } else {
                train_rows.push(row);
            }
        }
    }

    if train_rows.is_empty() {
        bail!(
            "no training pairs could be generated from {source} (kept={} memories; add titles, summaries, or multi-paragraph content)",
            kept.len()
        );
    }

    let out = Path::new(out_dir);
    fs::create_dir_all(out).with_context(|| format!("create output dir {out_dir}"))?;
    write_jsonl(&out.join("train.jsonl"), &train_rows)?;
    write_jsonl(&out.join("val.jsonl"), &val_rows)?;

    let val_memories = is_val.iter().filter(|&&v| v).count();
    let train_memories = kept.len() - val_memories;
    let stats = PrepareStats {
        total_loaded,
        dropped_short_or_empty: dropped_short,
        dropped_eval_leakage: dropped_leakage,
        dropped_duplicate_id,
        dropped_eval_query_pairs,
        kept_memories: kept.len(),
        train_memories,
        val_memories,
        train_pairs: train_rows.len(),
        val_pairs: val_rows.len(),
        title_keyword_pairs,
        semantic_summary_pairs,
        eval_files_checked: eval_paths,
    };
    let stats_json = serde_json::to_string_pretty(&stats)?;
    fs::write(out.join("stats.json"), &stats_json)
        .with_context(|| format!("write {out_dir}/stats.json"))?;

    println!(
        "Prepared LoRA dataset in {out_dir}: {} train pairs ({train_memories} memories), {} val pairs ({val_memories} memories)",
        train_rows.len(),
        val_rows.len(),
    );
    println!(
        "  loaded={total_loaded}, dropped_short={dropped_short}, dropped_eval_leakage={dropped_leakage}, dropped_dup={dropped_duplicate_id}, dropped_eval_queries={dropped_eval_query_pairs}, mix: title/keyword={title_keyword_pairs}, semantic/summary={semantic_summary_pairs}"
    );
    Ok(())
}

fn write_jsonl(path: &Path, rows: &[LoraTrainRow]) -> Result<()> {
    let mut buf = String::new();
    for r in rows {
        buf.push_str(&serde_json::to_string(r)?);
        buf.push('\n');
    }
    fs::write(path, buf).with_context(|| format!("write {}", path.display()))
}

struct EvalExclusions {
    ids: HashSet<String>,
    titles: HashSet<String>,
    snippets: HashSet<String>,
    queries: HashSet<String>,
}

fn load_eval_exclusions(paths: &[String]) -> Result<EvalExclusions> {
    let mut ids = HashSet::new();
    let mut titles = HashSet::new();
    let mut snippets = HashSet::new();
    let mut queries = HashSet::new();
    for p in paths {
        let raw = fs::read_to_string(p).with_context(|| format!("read eval corpus {p}"))?;
        let trimmed = raw.trim_start_matches('\u{feff}');
        let corpus: EvalCorpusFile =
            serde_json::from_str(trimmed).with_context(|| format!("parse eval corpus {p}"))?;
        for m in corpus.memories {
            if !m.id.is_empty() {
                ids.insert(m.id);
            }
            let nt = normalize_text(&m.title);
            if !nt.is_empty() {
                titles.insert(nt);
            }
            let nc = normalize_prefix(&m.content, 120);
            if !nc.is_empty() {
                snippets.insert(nc);
            }
            let ns = normalize_prefix(&m.summary, 120);
            if !ns.is_empty() {
                snippets.insert(ns);
            }
        }
        for q in corpus.queries {
            let qt = normalize_text(if !q.text.is_empty() {
                &q.text
            } else {
                &q.query
            });
            if !qt.is_empty() {
                queries.insert(qt);
            }
        }
    }
    Ok(EvalExclusions {
        ids,
        titles,
        snippets,
        queries,
    })
}

#[derive(Debug, Deserialize)]
struct MemoriesWrapper {
    memories: Vec<RawMemory>,
}

fn load_memories(source: &Path) -> Result<Vec<RawMemory>> {
    if source.is_dir() {
        let mut files = Vec::new();
        collect_md_files(source, &mut files)?;
        files.sort();
        let mut out = Vec::with_capacity(files.len());
        for f in files {
            match fs::read_to_string(&f) {
                Ok(raw) => {
                    if let Some(m) = parse_markdown_memory(&raw, source, &f) {
                        out.push(m);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "warning: skipping unreadable markdown file {}: {e}",
                        f.display()
                    );
                }
            }
        }
        return Ok(out);
    }

    let raw = fs::read_to_string(source).with_context(|| format!("read {}", source.display()))?;
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let out: Vec<RawMemory> = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSON array {}", source.display()))?;
        return Ok(out);
    }
    if trimmed.starts_with('{') {
        // Distinguish a single JSON object with `"memories": [...]` from JSONL.
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if val.get("memories").is_some() {
                let wrapped: MemoriesWrapper = serde_json::from_value(val)
                    .with_context(|| format!("parse memories JSON object {}", source.display()))?;
                return Ok(wrapped.memories);
            }
        }
        // JSONL: one RawMemory object per line.
        let mut out = Vec::new();
        for (ln, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let m: RawMemory = serde_json::from_str(l)
                .with_context(|| format!("parse JSONL memory line {}", ln + 1))?;
            out.push(m);
        }
        return Ok(out);
    }
    bail!("unsupported memory source format: {}", source.display())
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let path = entry.path();
        // Use file_type() (does not follow symlinks) to avoid cyclic symlink recursion.
        if ft.is_dir() {
            collect_md_files(&path, out)?;
        } else if ft.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Parses an EngramDB markdown memory file with YAML frontmatter (`--- ... ---`).
fn parse_markdown_memory(raw: &str, root: &Path, path: &Path) -> Option<RawMemory> {
    let mut m = RawMemory::default();
    let normalized = raw.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let body = if let Some(rest) = normalized.strip_prefix("---\n") {
        // Find a standalone closing `---` line.
        let mut fm_lines = Vec::new();
        let mut body_offset: Option<usize> = None;
        let mut pos = 0usize;
        for line in rest.split_inclusive('\n') {
            let trimmed_line = line.trim_end_matches('\n');
            pos += line.len();
            if trimmed_line == "---" {
                body_offset = Some(pos);
                break;
            }
            fm_lines.push(trimmed_line);
        }
        if let Some(off) = body_offset {
            parse_frontmatter_fields(&fm_lines, &mut m);
            &rest[off..]
        } else {
            normalized.as_str()
        }
    } else {
        normalized.as_str()
    };

    m.content = body.trim().to_string();
    if m.id.is_empty() {
        let rel = path.strip_prefix(root).unwrap_or(path);
        m.id = rel.with_extension("").to_string_lossy().replace('\\', "/");
    }
    if m.content.is_empty() && m.summary.is_empty() {
        None
    } else {
        Some(m)
    }
}

fn parse_frontmatter_fields(lines: &[&str], m: &mut RawMemory) {
    let mut current_list: Option<&str> = None;
    let mut current_block: Option<(&str, Vec<String>)> = None;

    let flush_block = |block: &mut Option<(&str, Vec<String>)>, m: &mut RawMemory| {
        if let Some((key, buf)) = block.take() {
            let joined = buf.join(" ").trim().to_string();
            if !joined.is_empty() {
                match key {
                    "title" => m.title = joined,
                    "summary" => m.summary = joined,
                    _ => {}
                }
            }
        }
    };

    for &line in lines {
        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        let t = line.trim();

        if let Some((_, ref mut buf)) = current_block {
            if is_indented || t.is_empty() {
                if !t.is_empty() {
                    buf.push(t.to_string());
                }
                continue;
            } else {
                flush_block(&mut current_block, m);
            }
        }

        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(item) = t.strip_prefix("- ") {
            let val = unquote(item.trim());
            match current_list {
                Some("tags") if !val.is_empty() => m.tags.push(val),
                Some("logical") if !val.is_empty() => m.logical.push(val),
                _ => {}
            }
            continue;
        }
        // Ignore nested indented keys (e.g. `metadata:\n  id: ...`) so they never overwrite top-level fields.
        if is_indented {
            continue;
        }

        current_list = None;
        let Some((key, val)) = t.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        if matches!(val, "|" | ">" | "|-" | ">-") && matches!(key, "title" | "summary") {
            current_block = Some((key, Vec::new()));
            continue;
        }
        match key {
            "id" => m.id = unquote(val),
            "title" => m.title = unquote(val),
            "summary" => m.summary = unquote(val),
            "project" => m.project = unquote(val),
            "tags" => {
                if val.is_empty() {
                    current_list = Some("tags");
                } else {
                    m.tags.extend(parse_inline_list(val));
                }
            }
            "logical" => {
                if val.is_empty() {
                    current_list = Some("logical");
                } else {
                    m.logical.extend(parse_inline_list(val));
                }
            }
            _ => {}
        }
    }
    flush_block(&mut current_block, m);
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        s[1..s.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
    } else if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_string()
    }
}

fn parse_inline_list(val: &str) -> Vec<String> {
    let inner = val
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(val);
    inner
        .split(',')
        .map(unquote)
        .filter(|s| !s.is_empty())
        .collect()
}

fn format_memory_doc(m: &RawMemory) -> String {
    let mut parts = Vec::new();
    if !m.title.is_empty() {
        parts.push(m.title.as_str());
    }
    if !m.summary.is_empty() && !m.content.starts_with(&m.summary) {
        parts.push(m.summary.as_str());
    }
    if !m.content.is_empty() {
        parts.push(m.content.as_str());
    }
    parts.join("\n")
}

/// Builds a ~20% title/keyword + ~80% semantic/summary/body pair mix for one memory.
fn build_pairs_for_memory(
    idx: usize,
    m: &RawMemory,
    full_doc: &str,
    seed: u64,
) -> Vec<(String, String, &'static str)> {
    let mut pairs = Vec::new();
    let h = fnv1a_hash(m.id.as_bytes(), seed ^ 0x9e37_79b9_7f4a_7c15);

    // 1. Semantic summary -> content pair (when summary is informative and distinct).
    if m.summary.len() >= 20 && !m.content.is_empty() && m.summary != m.content {
        if let Some(rest) = m.content.strip_prefix(&m.summary) {
            let trimmed_rest = rest.trim();
            if trimmed_rest.len() >= 25 {
                pairs.push((
                    m.summary.clone(),
                    trimmed_rest.to_string(),
                    "summary_to_body",
                ));
            }
        } else if m.content.len() >= 20 {
            pairs.push((m.summary.clone(), m.content.clone(), "summary_to_body"));
        }
    }

    // 2. Split multi-paragraph body into lead-claim -> detail pair.
    let paragraphs: Vec<&str> = m
        .content
        .split("\n\n")
        .map(str::trim)
        .filter(|p| p.len() >= 25)
        .collect();
    if paragraphs.len() >= 2 {
        let q = paragraphs[0].to_string();
        let pos = paragraphs[1..].join("\n\n");
        if pos.len() >= 25 && q != m.summary {
            pairs.push((q, pos, "lead_to_detail"));
        }
    }

    // 3. ~20% title + tags keyword pair (or fallback if no semantic pair was built).
    let include_title =
        pairs.is_empty() || h.is_multiple_of(5) || (idx.is_multiple_of(5) && pairs.len() == 1);
    if include_title && !m.title.is_empty() {
        let q = if m.tags.is_empty() {
            m.title.clone()
        } else {
            let tag_str = m
                .tags
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            format!("{} ({})", m.title, tag_str)
        };
        let pos = if !m.content.is_empty() {
            m.content.clone()
        } else {
            full_doc.to_string()
        };
        if pos.len() >= 20 && q != pos {
            pairs.push((q, pos, "title_keyword"));
        }
    }

    pairs
}

/// Mines top-`max_negatives` lexically/topically closest distinct memories from
/// the SAME split (`is_val[j] == is_val[i]`).
fn mine_hard_negatives(
    i: usize,
    memories: &[RawMemory],
    token_sets: &[HashSet<String>],
    is_val: &[bool],
    max_negatives: usize,
) -> Vec<usize> {
    if max_negatives == 0 {
        return Vec::new();
    }
    let my_split = is_val[i];
    let my_tokens = &token_sets[i];
    let my_tags: HashSet<&str> = memories[i].tags.iter().map(String::as_str).collect();
    let my_logical: HashSet<&str> = memories[i].logical.iter().map(String::as_str).collect();

    let mut scored: Vec<(usize, f64)> = Vec::new();
    for (j, other) in memories.iter().enumerate() {
        if j == i || is_val[j] != my_split {
            continue;
        }
        let inter = my_tokens.intersection(&token_sets[j]).count() as f64;
        let union = (my_tokens.len() + token_sets[j].len()) as f64 - inter;
        let jaccard = if union > 0.0 { inter / union } else { 0.0 };
        let tag_overlap = other
            .tags
            .iter()
            .filter(|t| my_tags.contains(t.as_str()))
            .count() as f64
            * 0.15;
        let logical_overlap = other
            .logical
            .iter()
            .filter(|l| my_logical.contains(l.as_str()))
            .count() as f64
            * 0.25;
        let same_proj = if !memories[i].project.is_empty() && memories[i].project == other.project {
            0.10
        } else {
            0.0
        };
        scored.push((j, jaccard + tag_overlap + logical_overlap + same_proj));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(max_negatives)
        .map(|(j, _)| j)
        .collect()
}

fn normalize_text(s: &str) -> String {
    s.split_whitespace()
        .map(|w| w.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

fn normalize_prefix(s: &str, max_chars: usize) -> String {
    normalize_text(s).chars().take(max_chars).collect()
}

fn tokenize_words(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_lowercase())
        .collect()
}

fn fnv1a_hash(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_markdown_frontmatter_and_enforces_disjoint_splits_and_leakage_guard() {
        // Test CRLF, multiline YAML block scalar, and nested key immunity.
        let md = "---\r\nid: mem_a\r\ntitle: \"WAL mode in SQLite\"\r\nsummary: |\r\n  SQLite WAL allows concurrent readers\r\n  alongside one writer.\r\nmetadata:\r\n  id: nested_should_be_ignored\r\ntags: [sqlite, concurrency]\r\nlogical:\r\n  - db.storage\r\n---\r\nEnabling SQLite WAL mode lets concurrent readers query without blocking the writer.\r\n\r\nCheckpoint runs automatically every 1000 pages to keep the WAL file bounded.\r\n";
        let m = parse_markdown_memory(md, Path::new("."), Path::new("mem_a.md")).expect("parse md");
        assert_eq!(m.id, "mem_a");
        assert_eq!(m.title, "WAL mode in SQLite");
        assert_eq!(
            m.summary,
            "SQLite WAL allows concurrent readers alongside one writer."
        );
        assert_eq!(m.tags, vec!["sqlite", "concurrency"]);
        assert_eq!(m.logical, vec!["db.storage"]);

        // Horizontal rule `----` at start of file must NOT drop the file.
        let hr_md = "----\nPlain markdown body without frontmatter that is long enough to keep.\n";
        let m_hr =
            parse_markdown_memory(hr_md, Path::new("."), Path::new("sub/note.md")).expect("hr");
        assert_eq!(m_hr.id, "sub/note");
        assert!(m_hr.content.contains("Plain markdown body"));

        let tmp =
            std::env::temp_dir().join(format!("engram_lora_prepare_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let src_dir = tmp.join("memories");
        let out_dir = tmp.join("out");
        fs::create_dir_all(&src_dir).unwrap();

        for i in 0..10 {
            let content = format!(
                "---\nid: m{i}\ntitle: \"Topic {i} architecture note\"\nsummary: \"Summary explaining how subsystem {i} handles retries and timeouts.\"\ntags: [rust, sub{i}]\n---\nSubsystem {i} uses bounded exponential backoff with jitter for transient network failures.\n\nCircuit breakers trip after five consecutive upstream 5xx errors in subsystem {i}.\n"
            );
            fs::write(src_dir.join(format!("m{i}.md")), content).unwrap();
        }
        // Eval exclusion file with string `logical` (matching engramdb_eval_hard.json) + eval query matching m2's summary.
        let eval_path = tmp.join("eval.json");
        fs::write(
            &eval_path,
            r#"{"memories":[{"id":"m0","title":"other","logical":"single_str","content":"x"},{"id":"other_id","title":"Topic 1 architecture note","logical":["arr"],"content":"y"}],"queries":[{"text":"Summary explaining how subsystem 2 handles retries and timeouts."}]}"#,
        )
        .unwrap();

        let cfg = PrepareConfig {
            val_ratio: 0.25,
            max_negatives: 2,
            seed: 42,
            exclude_eval_paths: vec![eval_path.to_string_lossy().into_owned()],
        };
        run_prepare(src_dir.to_str().unwrap(), out_dir.to_str().unwrap(), &cfg).unwrap();

        let train_raw = fs::read_to_string(out_dir.join("train.jsonl")).unwrap();
        let val_raw = fs::read_to_string(out_dir.join("val.jsonl")).unwrap();
        let train: Vec<LoraTrainRow> = train_raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let val: Vec<LoraTrainRow> = val_raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert!(!train.is_empty());
        assert!(!val.is_empty());
        let train_ids: HashSet<&str> = train.iter().map(|r| r.memory_id.as_str()).collect();
        let val_ids: HashSet<&str> = val.iter().map(|r| r.memory_id.as_str()).collect();
        // Zero eval leakage (m0 and m1 excluded; m2's eval-matching query dropped).
        assert!(!train_ids.contains("m0") && !val_ids.contains("m0"));
        assert!(!train_ids.contains("m1") && !val_ids.contains("m1"));
        for r in train.iter().chain(val.iter()) {
            assert_ne!(
                r.query,
                "Summary explaining how subsystem 2 handles retries and timeouts."
            );
            for neg in &r.negatives {
                assert_ne!(neg, &r.positive);
            }
        }
        // Strict train/val memory-ID disjointness.
        assert!(train_ids.is_disjoint(&val_ids));

        // Verify real repo eval corpora parse cleanly with load_eval_exclusions.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let real_evals: Vec<String> = [
            repo_root.join("tools/eval-corpus/engramdb_eval.json"),
            repo_root.join("tools/eval-corpus/engramdb_eval_hard.json"),
        ]
        .into_iter()
        .filter(|p| p.exists())
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
        if !real_evals.is_empty() {
            let ex = load_eval_exclusions(&real_evals).expect("parse real eval corpora");
            assert!(!ex.ids.is_empty() && !ex.queries.is_empty());
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
