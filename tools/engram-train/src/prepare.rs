//! `cargo xtask lora-prepare` — harvests real EngramDB memories (from a
//! directory of `.md` memory files or a JSON/JSONL export) into leakage-free
//! `(query, positive, hard_negatives)` JSONL train/val splits ready for
//! `cargo xtask lora-train` and `cargo xtask lora-rerank`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Deserializer, Serialize};

use crate::ingest::{create_private_dirs, read_memory_file, write_private_file};
use crate::memory_file;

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
pub(crate) fn deserialize_string_or_vec<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<String>, D::Error>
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

/// The memory types training uses: the ones a memory file can have, without
/// handoffs. A handoff is a note about one session's work, and a type this
/// build does not know may be another such note.
const TRAINABLE_TYPES: [&str; 8] = [
    "decision",
    "convention",
    "hazard",
    "context",
    "intent",
    "relationship",
    "debug",
    "preference",
];

#[derive(Debug, Clone, Default, Deserialize)]
struct RawMemory {
    #[serde(default)]
    id: String,
    /// Absent in a hand-made export, which counts as trainable.
    #[serde(default, rename = "type")]
    type_: Option<String>,
    /// Set (to anything but `null`) once the memory is no longer true.
    #[serde(default)]
    invalidated_at: Option<serde_json::Value>,
    #[serde(default)]
    title: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    content: String,
    /// Added to `content` once the eval exclusions were checked.
    #[serde(default)]
    details: Option<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    tags: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    logical: Vec<String>,
    #[serde(default)]
    project: String,
}

impl RawMemory {
    fn is_trainable_type(&self) -> bool {
        self.type_.as_deref().is_none_or(|t| {
            TRAINABLE_TYPES
                .iter()
                .any(|known| t.trim().eq_ignore_ascii_case(known))
        })
    }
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
    dropped_invalidated: usize,
    dropped_handoff_or_unknown_type: usize,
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

fn check_config(cfg: &PrepareConfig) -> Result<()> {
    if !cfg.val_ratio.is_finite() || cfg.val_ratio < 0.0 || cfg.val_ratio >= 1.0 {
        bail!("--val-ratio must be in [0.0, 1.0), got {}", cfg.val_ratio);
    }
    Ok(())
}

pub fn run_prepare(source: &str, out_dir: &str, cfg: &PrepareConfig) -> Result<()> {
    check_config(cfg)?;
    prepare_loaded(load_memories(Path::new(source))?, source, out_dir, cfg)
}

/// [`run_prepare`] over the memory directories of several stores, each read
/// where it is.
pub fn run_prepare_stores(dirs: &[PathBuf], out_dir: &str, cfg: &PrepareConfig) -> Result<()> {
    remove_old_staging(Path::new(out_dir))?;
    check_config(cfg)?;
    prepare_loaded(load_memory_dirs(dirs)?, "the memory stores", out_dir, cfg)
}

/// Earlier versions copied every memory into `<out>/.staging_memories` first.
/// A run that was cut short left the copies there, personal ones too, and the
/// next run trained on them. Nothing is copied now, and such a rest is
/// removed.
fn remove_old_staging(out: &Path) -> Result<()> {
    let staging = out.join(".staging_memories");
    if fs::symlink_metadata(&staging).is_ok_and(|m| m.is_dir()) {
        fs::remove_dir_all(&staging)
            .with_context(|| format!("remove the memory copies in {}", staging.display()))?;
        eprintln!(
            "Removed {}: memory copies an interrupted run of an earlier version left",
            staging.display()
        );
    }
    Ok(())
}

fn prepare_loaded(
    raw_memories: Vec<RawMemory>,
    source: &str,
    out_dir: &str,
    cfg: &PrepareConfig,
) -> Result<()> {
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

    let mut dropped_invalidated = 0usize;
    let mut dropped_type = 0usize;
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
        if m.invalidated_at.is_some() {
            dropped_invalidated += 1;
            continue;
        }
        if !m.is_trainable_type() {
            dropped_type += 1;
            continue;
        }
        let details = m
            .details
            .take()
            .map(|d| d.replace("\r\n", "\n").trim().to_string())
            .filter(|d| !d.is_empty());
        let body_len =
            (m.content.len() + details.as_ref().map_or(0, String::len)).max(m.summary.len());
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
        if let Some(details) = details {
            if !m.content.is_empty() {
                m.content.push_str("\n\n");
            }
            m.content.push_str(&details);
        }
        kept.push(m);
    }

    if kept.len() < 2 {
        bail!(
            "need at least 2 non-excluded memories after filtering (loaded={total_loaded}, invalidated={dropped_invalidated}, handoff_or_unknown_type={dropped_type}, short={dropped_short}, leakage={dropped_leakage}, dup={dropped_duplicate_id}, kept={})",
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
    create_private_dirs(out)?;
    write_jsonl(&out.join("train.jsonl"), &train_rows)?;
    write_jsonl(&out.join("val.jsonl"), &val_rows)?;

    let val_memories = is_val.iter().filter(|&&v| v).count();
    let train_memories = kept.len() - val_memories;
    let stats = PrepareStats {
        total_loaded,
        dropped_invalidated,
        dropped_handoff_or_unknown_type: dropped_type,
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
    write_private_file(&out.join("stats.json"), stats_json.as_bytes())?;

    println!(
        "Prepared LoRA dataset in {out_dir}: {} train pairs ({train_memories} memories), {} val pairs ({val_memories} memories)",
        train_rows.len(),
        val_rows.len(),
    );
    println!(
        "  loaded={total_loaded}, dropped_invalidated={dropped_invalidated}, dropped_handoff_or_unknown_type={dropped_type}, dropped_short={dropped_short}, dropped_eval_leakage={dropped_leakage}, dropped_dup={dropped_duplicate_id}, dropped_eval_queries={dropped_eval_query_pairs}, mix: title/keyword={title_keyword_pairs}, semantic/summary={semantic_summary_pairs}"
    );
    Ok(())
}

fn write_jsonl(path: &Path, rows: &[LoraTrainRow]) -> Result<()> {
    let mut buf = String::new();
    for r in rows {
        buf.push_str(&serde_json::to_string(r)?);
        buf.push('\n');
    }
    write_private_file(path, buf.as_bytes())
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

/// Reads the memory files of every directory. A file that cannot be read or
/// parsed is left out with a warning that names it.
fn load_memory_dirs(dirs: &[PathBuf]) -> Result<Vec<RawMemory>> {
    let mut out = Vec::new();
    for (i, dir) in dirs.iter().enumerate() {
        let mut files = Vec::new();
        collect_md_files(dir, &mut files)?;
        files.sort();
        for f in files {
            let parsed = read_memory_file(&f).and_then(|raw| parse_markdown_memory(&raw, dir, &f));
            match parsed {
                Ok((Some(mut m), has_own_id)) => {
                    // A file without an id is named by its path in its store,
                    // which another store can repeat.
                    if !has_own_id && dirs.len() > 1 {
                        m.id = format!("p{i:03}/{}", m.id);
                    }
                    out.push(m);
                }
                Ok((None, _)) => {}
                Err(e) => eprintln!("warning: skipping memory file {}: {e:#}", f.display()),
            }
        }
    }
    Ok(out)
}

fn load_memories(source: &Path) -> Result<Vec<RawMemory>> {
    if source.is_dir() {
        return load_memory_dirs(&[source.to_path_buf()]);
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
        // file_type() does not follow links: a clone can hold a link to any
        // file, and a linked directory can be a cycle.
        if ft.is_symlink() {
            eprintln!("warning: skipping {}: it is a link", path.display());
        } else if ft.is_dir() {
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

/// Parses a markdown memory file: the V2 format `engramdb` writes, the older
/// one with every field in the YAML frontmatter, or a plain note. The flag
/// says if the file named its own id. `None` for a file with no text.
fn parse_markdown_memory(raw: &str, root: &Path, path: &Path) -> Result<(Option<RawMemory>, bool)> {
    let mut m = RawMemory::default();
    let normalized = raw.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let (frontmatter, body) = split_frontmatter(&normalized)?;
    match frontmatter.and_then(memory_file::format_version) {
        Some(memory_file::FORMAT_VERSION) => {
            let f = memory_file::read_v2(frontmatter.unwrap_or_default(), body)?;
            m = RawMemory {
                id: f.id,
                type_: Some(f.type_),
                invalidated_at: f.invalidated_at.map(serde_json::Value::String),
                title: f.title.unwrap_or_default(),
                summary: f.summary,
                content: f.content,
                details: f.details,
                tags: f.tags,
                logical: f.logical,
                project: String::new(),
            };
        }
        Some(v) => bail!("memory file format {v} is not known to this version"),
        None => {
            if memory_file::has_hidden_block(&normalized) {
                bail!("a memory file whose frontmatter or version cannot be read");
            }
            if let Some(fm) = frontmatter {
                let f = memory_file::read_old_frontmatter(fm)?;
                m = RawMemory {
                    id: f.id.unwrap_or_default(),
                    type_: f.type_,
                    invalidated_at: f.invalidated_at.map(serde_json::Value::String),
                    title: one_line(f.title),
                    summary: one_line(f.summary),
                    tags: f.tags,
                    logical: f.logical,
                    project: f.project.unwrap_or_default(),
                    ..RawMemory::default()
                };
            }
            let mut sections = memory_file::body_sections(body);
            if let Some(content) = sections.remove("Content").filter(|_| frontmatter.is_some()) {
                m.content = content;
                m.details = sections.remove("Details");
                if let Some(title) = sections.remove("__h1__") {
                    m.title = title;
                }
            } else {
                m.content = body.trim().to_string();
            }
        }
    }

    let has_own_id = !m.id.is_empty();
    if !has_own_id {
        let rel = path.strip_prefix(root).unwrap_or(path);
        m.id = rel.with_extension("").to_string_lossy().replace('\\', "/");
    }
    let empty = m.content.is_empty() && m.summary.is_empty();
    Ok(((!empty).then_some(m), has_own_id))
}

/// A frontmatter value on one line (it can be a YAML block).
fn one_line(value: Option<String>) -> String {
    let value = value.unwrap_or_default();
    let lines = value.lines().map(str::trim).filter(|l| !l.is_empty());
    lines.collect::<Vec<_>>().join(" ")
}

/// The frontmatter between two `---` lines, if the first line with text is
/// one, and the rest. A frontmatter that never closes is an error.
fn split_frontmatter(text: &str) -> Result<(Option<&str>, &str)> {
    let mut start = None;
    let mut pos = 0usize;
    for line in text.split_inclusive('\n') {
        let end = pos + line.len();
        match start {
            None if line.trim().is_empty() => {}
            None if line.trim_end() == "---" => start = Some(end),
            None => return Ok((None, text)),
            Some(start) if line.trim_end() == "---" => {
                return Ok((Some(&text[start..pos]), &text[end..]));
            }
            Some(_) => {}
        }
        pos = end;
    }
    if start.is_some() {
        bail!("the frontmatter is never closed by a `---` line");
    }
    Ok((None, text))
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
        let parse = |raw: &str, path: &str| {
            let (m, _) = parse_markdown_memory(raw, Path::new("."), Path::new(path)).unwrap();
            m.expect("a memory")
        };
        let m = parse(md, "mem_a.md");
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
        let m_hr = parse(hr_md, "sub/note.md");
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

    fn read_rows(path: &Path) -> Vec<LoraTrainRow> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// A dataset made from files the `engramdb` writer wrote (see
    /// `memory_file`): the text the app embeds, and nothing of the file's
    /// structure.
    #[test]
    fn a_dataset_from_real_memory_files_holds_only_memory_text() {
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/memories");
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        let cfg = PrepareConfig {
            val_ratio: 0.5,
            ..PrepareConfig::default()
        };
        run_prepare(testdata.to_str().unwrap(), out.to_str().unwrap(), &cfg).unwrap();

        let mut rows = read_rows(&out.join("train.jsonl"));
        rows.extend(read_rows(&out.join("val.jsonl")));
        let ids: HashSet<&str> = rows.iter().map(|r| r.memory_id.as_str()).collect();
        assert_eq!(
            ids,
            HashSet::from(["train-titled", "train-untitled"]),
            "an invalidated memory and a handoff are not used"
        );
        let pair = rows
            .iter()
            .find(|r| r.memory_id == "train-titled" && r.pair_type == "summary_to_body")
            .expect("the main kind of pair");
        assert_eq!(
            pair.query,
            "The Kafka consumer retries a failed batch three times, then parks it."
        );
        assert!(pair.positive.starts_with("Retries use exponential backoff"));
        assert!(pair.positive.ends_with("for a manual replay."));
        for row in &rows {
            for text in [&row.query, &row.positive]
                .into_iter()
                .chain(&row.negatives)
            {
                for structure in [
                    "engramdb",
                    "**",
                    "Criticality",
                    "2026-",
                    "secret",
                    "## Content",
                ] {
                    assert!(!text.contains(structure), "{structure:?} in {text:?}");
                }
            }
        }
        let stats: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("stats.json")).unwrap()).unwrap();
        assert_eq!(stats["dropped_invalidated"], 1);
        assert_eq!(stats["dropped_handoff_or_unknown_type"], 1);
    }

    #[test]
    fn exclude_eval_matches_real_files_by_content_and_summary() {
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/memories");
        let memories = load_memories(&testdata).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        for (field, text) in [
            (
                "content",
                &memories
                    .iter()
                    .find(|m| m.id == "train-untitled")
                    .unwrap()
                    .content,
            ),
            (
                "summary",
                &memories
                    .iter()
                    .find(|m| m.id == "train-titled")
                    .unwrap()
                    .summary,
            ),
        ] {
            let eval = tmp.path().join(format!("{field}.json"));
            let corpus = serde_json::json!({ "memories": [{ field: text }] });
            fs::write(&eval, corpus.to_string()).unwrap();
            let cfg = PrepareConfig {
                exclude_eval_paths: vec![eval.to_string_lossy().into_owned()],
                ..PrepareConfig::default()
            };
            let out = tmp.path().join("out");
            let err = run_prepare(testdata.to_str().unwrap(), out.to_str().unwrap(), &cfg)
                .expect_err("one memory is left");
            assert!(err.to_string().contains("leakage=1"), "{field}: {err}");
        }
    }

    /// Copies an interrupted run of an earlier version left behind, with
    /// memories this run was not asked to use.
    #[test]
    fn a_leftover_staging_directory_is_removed_and_never_trained_on() {
        let tmp = tempfile::tempdir().unwrap();
        let store = tmp.path().join("store");
        fs::create_dir(&store).unwrap();
        for i in 0..4 {
            fs::write(
                store.join(format!("m{i}.md")),
                format!("---\nid: m{i}\ntitle: Shared {i}\n---\nThe shared text number {i}, long enough to be kept.\n"),
            )
            .unwrap();
        }
        let out = tmp.path().join("out");
        let old = out.join(".staging_memories/p000");
        fs::create_dir_all(&old).unwrap();
        fs::write(
            old.join("personal.md"),
            "---\nid: personal\ntitle: Mine\n---\nA personal memory that must not reach the dataset.\n",
        )
        .unwrap();

        run_prepare_stores(&[store], out.to_str().unwrap(), &PrepareConfig::default()).unwrap();

        assert!(!out.join(".staging_memories").exists());
        for file in ["train.jsonl", "val.jsonl"] {
            assert!(read_rows(&out.join(file))
                .iter()
                .all(|r| r.memory_id != "personal"));
        }
    }

    /// The older format: every field in the frontmatter, the text in the same
    /// `## ` sections.
    #[test]
    fn an_old_format_file_is_read_by_section() {
        let raw = "---\nid: old\ntype: hazard\nsummary: Old summary text.\ninvalidated_at: null\ntags:\n- db\n---\n\n# Old title\n\n## Content\n\nThe content.\n\n## Details\n\nThe details.\n";
        let (m, own_id) = parse_markdown_memory(raw, Path::new("."), Path::new("old.md")).unwrap();
        let m = m.unwrap();
        assert!(own_id && m.is_trainable_type() && m.invalidated_at.is_none());
        assert_eq!(
            (m.title.as_str(), m.content.as_str()),
            ("Old title", "The content.")
        );
        assert_eq!(m.details.as_deref(), Some("The details."));
        assert_eq!(m.tags, ["db"]);
    }

    fn parse_text(raw: &str) -> Result<Option<RawMemory>> {
        parse_markdown_memory(raw, Path::new("."), Path::new("note.md")).map(|(m, _)| m)
    }

    /// Files `engramdb` reads or refuses, that an earlier reader took for
    /// plain notes: their provenance and hidden block became training text.
    #[test]
    fn a_memory_file_is_never_read_as_a_plain_note() {
        let good = include_str!("../testdata/memories/invalidated.md").replace("\r\n", "\n");

        for blank in ["\n", "\n  \n", "\u{feff}\n"] {
            let m = parse_text(&format!("{blank}{good}")).unwrap().unwrap();
            assert!(m.invalidated_at.is_some(), "{blank:?}");
            assert_eq!(m.content, "This is the content.");
        }

        let unclosed = good.replacen("Active\n---\n", "Active\n", 1);
        assert_ne!(unclosed, good);
        assert!(parse_text(&unclosed).is_err(), "no closing ---");
        // The same without a hidden block.
        assert!(parse_text("---\nid: a\n\nThe text of a memory.\n").is_err());

        for version in ["\"2\"", "'2'", "two"] {
            let odd = good.replacen("version: 2", &format!("version: {version}"), 1);
            assert!(parse_text(&odd).is_err(), "version: {version}");
        }
        let (_, no_frontmatter) = good.split_once("\n---\n").unwrap();
        assert!(parse_text(no_frontmatter).is_err(), "no frontmatter");
    }

    /// Both sides of a conflict hold a whole trailer; the memory is invalid
    /// on one of them.
    #[test]
    fn a_conflict_around_the_trailer_is_an_error() {
        let good = include_str!("../testdata/memories/invalidated.md").replace("\r\n", "\n");
        let (head, trailer) = good.split_at(good.find("- **Updated:**").unwrap());
        let theirs = trailer.replace("invalidated_at: 2026-02-01T09:30:00Z\n", "");
        assert_ne!(theirs, trailer);
        let conflict = |head: &str| {
            format!(
                "{head}<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> theirs\n",
                trailer.trim_end(),
                theirs.trim_end()
            )
        };
        assert!(parse_text(&conflict(head)).is_err());
        // A heading underline in the text is not a conflict.
        let text = good.replace("This is the content.", "A heading\n=======\nText.");
        let m = parse_text(&text).unwrap().unwrap();
        assert_eq!(m.content, "A heading\n=======\nText.");
    }

    /// The hidden block of a hand-edited file can share its line with text.
    #[test]
    fn an_inline_metadata_block_still_invalidates() {
        let raw = "---\nversion: 2\nid: a\ntype: hazard\nstatus: Active\n---\n\n# Summary\n\n\
                   ## Content\n\nText.\n\n<!-- engramdb invalidated_at: 2026-02-01T09:30:00Z -->\n";
        assert!(parse_text(raw).unwrap().unwrap().invalidated_at.is_some());
    }

    #[test]
    fn an_old_format_frontmatter_is_read_as_yaml() {
        let m = parse_text(
            "---\nid: 42\ntype: hazard\ntitle: null\nsummary: \"A \\u00e9 and\\ta tab\"\n\
             tags: null\nlogical: [\"a, b\"]\n---\nThe text.\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!((m.id.as_str(), m.title.as_str()), ("42", ""));
        assert_eq!(m.summary, "A \u{e9} and\ta tab");
        assert_eq!(m.logical, ["a, b"]);
        assert!(m.tags.is_empty());
        assert!(parse_text("---\n# only a comment\n---\nThe text.\n").is_ok());

        let conflict =
            "---\nid: a\ntype: hazard\n<<<<<<< HEAD\ninvalidated_at: 2026-02-01T09:30:00Z\n\
                        =======\ninvalidated_at: null\n>>>>>>> theirs\n---\nThe text.\n";
        assert!(parse_text(conflict).is_err());
    }

    /// A clone can hold links: a memory file is read only when it is a
    /// regular file of a bounded size.
    #[test]
    fn linked_and_oversized_memory_files_are_skipped() {
        let tmp = tempfile::tempdir().unwrap();
        let store = tmp.path().join("memories");
        fs::create_dir(&store).unwrap();
        let note = "---\nid: good\n---\nThe text of a memory.\n";
        fs::write(store.join("good.md"), note).unwrap();
        fs::File::create(store.join("large.md"))
            .unwrap()
            .set_len(crate::ingest::MAX_MEMORY_FILE_BYTES + 1)
            .unwrap();
        #[cfg(unix)]
        {
            let secret = tmp.path().join("secret.md");
            fs::write(&secret, note.replace("good", "secret")).unwrap();
            std::os::unix::fs::symlink(&secret, store.join("link.md")).unwrap();
            assert!(crate::ingest::read_memory_file(&store.join("link.md")).is_err());
            assert!(crate::ingest::read_memory_file(Path::new("/dev/null")).is_err());
        }
        let large = crate::ingest::read_memory_file(&store.join("large.md")).unwrap_err();
        assert!(large.to_string().contains("limit"), "{large}");
        let found = load_memory_dirs(&[store]).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "good");
    }
}
