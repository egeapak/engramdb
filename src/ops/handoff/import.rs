//! `handoff import`: bring the handoff plugin's files into the store once
//! (plan D17).
//!
//! It reads `<dir>/.claude/handoffs/*.md` (open), every `.md` in a
//! subfolder of it (archived: imported closed, reason `archived`) and the
//! legacy `<dir>/.claude/handoff.md` (open). Each file keeps its name (when
//! it has the generated shape and is free; a taken one gets a number), its
//! sections, its `saved-by-session` and `loaded-by-sessions` frontmatter and
//! its Current State; the origin is `import`. A file whose SHA-256 a
//! handoff already records is skipped, so a second run adds nothing. The
//! files stay where they are.
//!
//! The files are someone else's text: they are opened without following a
//! symlink, read up to [`MAX_FILE_BYTES`], and go through the same section
//! checks as a save. A missing required section is filled with "Unknown"
//! (a missing section means unknown, never "none"); a file over the hard
//! line limit is skipped and reported, never cut.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::Serialize;

use super::read::Handoffs;
use super::save::{free_name, save, Imported, Predecessors, SaveInput, IMPORT_SHA256};
use super::{git, names, sections};
use crate::ops::usage::Surface;
use crate::retrieval::RetrievalEngine;
use crate::storage::handoff_state;
use crate::storage::transcripts::is_valid_session_id;
use crate::storage::MemoryStore;
use crate::types::{EngramConfig, HandoffMeta};

/// Larger files are skipped: 800 lines of prose is far below this.
pub const MAX_FILE_BYTES: u64 = 1 << 20;

/// How deep archived subfolders are walked.
const MAX_DEPTH: usize = 3;

/// At most this many files are read in one run.
const MAX_FILES: usize = 2000;

use crate::types::handoff::close_reason::ARCHIVED;

/// One file brought in.
#[derive(Debug, Clone, Serialize)]
pub struct ImportedFile {
    pub path: PathBuf,
    /// Empty in a dry run.
    pub id: String,
    pub name: String,
    pub closed: bool,
}

/// One file left out, and why.
#[derive(Debug, Clone, Serialize)]
pub struct SkippedFile {
    pub path: PathBuf,
    pub reason: String,
}

/// What `handoff import` did.
#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    pub imported: Vec<ImportedFile>,
    /// Files a handoff already holds.
    pub already: usize,
    pub skipped: Vec<SkippedFile>,
    /// What went wrong after a file was imported (it stands).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub dry_run: bool,
}

/// One file found, before it is read.
struct Found {
    path: PathBuf,
    archived: bool,
}

/// Import the handoff files under `dir`.
pub async fn import(
    store: &MemoryStore,
    engine: Option<&RetrievalEngine>,
    config: &EngramConfig,
    dir: &Path,
    dry_run: bool,
) -> Result<ImportReport> {
    let mut report = ImportReport {
        imported: Vec::new(),
        already: 0,
        skipped: Vec::new(),
        warnings: Vec::new(),
        dry_run,
    };
    let found = find_files(dir, &mut report.skipped);
    let hs = Handoffs::read(store).await?;
    // The ledger outlives gc, which deletes old closed handoffs; the live
    // handoffs' own record covers a ledger lost with `.engramdb/state/`.
    let mut known: HashSet<String> = handoff_state::imported_hashes(&store.project_dir)
        .map_err(|e| anyhow::anyhow!("cannot read the import record: {e}"))?;
    known.extend(
        hs.all
            .iter()
            .filter_map(|m| m.handoff.as_ref())
            .filter_map(|h| h.extra.get(IMPORT_SHA256))
            .filter_map(|v| v.as_str().map(str::to_string)),
    );
    let mut taken = hs.names();
    for f in found {
        let bytes = match read_capped(&f.path) {
            Ok(b) => b,
            Err(reason) => {
                report.skipped.push(SkippedFile {
                    path: f.path,
                    reason,
                });
                continue;
            }
        };
        let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
        // The body only: the plugin rewrites the frontmatter on every load,
        // which must not make the file new.
        let sha = sha256_hex(split_frontmatter(&text).1.as_bytes());
        if !known.insert(sha.clone()) {
            report.already += 1;
            continue;
        }
        let parsed = parse_file(&text, &config.handoff);
        let stem = f
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| names::looks_like_name(s));
        let mut input = SaveInput::new(parsed.content);
        input.origin = HandoffMeta::ORIGIN_IMPORT.to_string();
        input.predecessors = Predecessors::None;
        input.session_id = parsed.saved_by;
        input.git = Some(parsed.state);
        input.imported = Some(Imported {
            name: stem.clone(),
            saved_at: parsed.saved_at,
            loaded_by_sessions: parsed.loaded_by,
            closed_reason: f.archived.then(|| ARCHIVED.to_string()),
            sha256: sha.clone(),
        });
        if dry_run {
            if let Err(e) = sections::check(
                &sections::strip_current_state(&input.content),
                &config.handoff,
            ) {
                report.skipped.push(SkippedFile {
                    path: f.path,
                    reason: format!("{e:#}"),
                });
                continue;
            }
            let name = free_name(stem.as_deref(), &taken);
            taken.insert(name.clone());
            report.imported.push(ImportedFile {
                path: f.path,
                id: String::new(),
                name,
                closed: f.archived,
            });
            continue;
        }
        match save(store, engine, config, input, Surface::Cli).await {
            Ok(r) => {
                let shown = f.path.display().to_string();
                if let Err(e) = handoff_state::record_imported(&store.project_dir, &sha) {
                    report.warnings.push(format!(
                        "{shown}: imported, but not recorded as imported ({e}); a later import skips it only while its handoff exists"
                    ));
                }
                report
                    .warnings
                    .extend(r.warnings.iter().map(|w| format!("{shown}: {w}")));
                report.imported.push(ImportedFile {
                    path: f.path,
                    id: r.id,
                    name: r.name,
                    closed: f.archived,
                });
            }
            Err(e) => report.skipped.push(SkippedFile {
                path: f.path,
                reason: format!("{e:#}"),
            }),
        }
    }
    Ok(report)
}

/// The files to import, sorted, archived ones last. A symlink is never
/// followed (reported instead).
fn find_files(dir: &Path, skipped: &mut Vec<SkippedFile>) -> Vec<Found> {
    let claude = dir.join(".claude");
    let mut out = Vec::new();
    // `.claude` itself must be a plain folder: a symlink there would lead
    // the reads out of the checkout.
    match std::fs::symlink_metadata(&claude) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            skipped.push(SkippedFile {
                path: claude,
                reason: "not a plain folder (a symlink is not followed)".into(),
            });
            return out;
        }
        Err(_) => return out,
    }
    let legacy = claude.join("handoff.md");
    if is_plain_file(&legacy, skipped) {
        out.push(Found {
            path: legacy,
            archived: false,
        });
    }
    let root = claude.join("handoffs");
    walk(&root, 0, &mut out, skipped);
    out.sort_by(|a, b| a.archived.cmp(&b.archived).then(a.path.cmp(&b.path)));
    if out.len() > MAX_FILES {
        skipped.push(SkippedFile {
            path: root,
            reason: format!(
                "more than {MAX_FILES} files: only the first {MAX_FILES} were read; run import again for the rest"
            ),
        });
        out.truncate(MAX_FILES);
    }
    out
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<Found>, skipped: &mut Vec<SkippedFile>) {
    // `symlink_metadata`: a symlinked handoffs folder is not walked.
    match std::fs::symlink_metadata(dir) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => {
            skipped.push(SkippedFile {
                path: dir.to_path_buf(),
                reason: "not a plain folder (a symlink is not followed)".into(),
            });
            return;
        }
        Err(_) => return,
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            if depth < MAX_DEPTH {
                walk(&path, depth + 1, out, skipped);
            } else {
                skipped.push(SkippedFile {
                    path,
                    reason: format!("folder deeper than {MAX_DEPTH} levels: not read"),
                });
            }
        } else if path.extension().is_some_and(|x| x == "md") {
            if ft.is_file() {
                out.push(Found {
                    path,
                    archived: depth > 0,
                });
            } else {
                skipped.push(SkippedFile {
                    path,
                    reason: "not a plain file (a symlink is not followed)".into(),
                });
            }
        }
        // One past the cap, so `find_files` can tell that some were left.
        if out.len() > MAX_FILES {
            return;
        }
    }
}

fn is_plain_file(path: &Path, skipped: &mut Vec<SkippedFile>) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.is_file() => true,
        Ok(_) => {
            skipped.push(SkippedFile {
                path: path.to_path_buf(),
                reason: "not a plain file (a symlink is not followed)".into(),
            });
            false
        }
        Err(_) => false,
    }
}

/// The file's bytes: never through a symlink, never a FIFO, at most
/// [`MAX_FILE_BYTES`].
fn read_capped(path: &Path) -> std::result::Result<Vec<u8>, String> {
    use std::io::Read as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| format!("cannot open: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("cannot read: {e}"))?;
    if !meta.is_file() {
        return Err("not a plain file".into());
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("larger than {} KiB", MAX_FILE_BYTES / 1024));
    }
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read: {e}"))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(format!("larger than {} KiB", MAX_FILE_BYTES / 1024));
    }
    Ok(bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    crate::types::hex::lower_hex(&hasher.finalize())
}

/// What one file says.
#[derive(Debug, Default)]
struct ParsedFile {
    /// The `##` sections (Current State included; save strips it), with
    /// every missing required section filled with "Unknown".
    content: String,
    saved_by: Option<String>,
    loaded_by: Vec<String>,
    state: git::GitState,
    saved_at: Option<DateTime<Utc>>,
}

fn parse_file(text: &str, cfg: &crate::types::HandoffConfig) -> ParsedFile {
    let (front, body) = split_frontmatter(text);
    let mut out = ParsedFile::default();
    if let Some(front) = front {
        read_frontmatter(front, &mut out);
    }
    // Text before the first `##` heading (the plugin's `# Session Handoff`
    // title) is not a section.
    let parsed = sections::parse(body);
    let mut content = String::new();
    // A required section that is there but empty (the plugin's template can
    // leave one) is filled below like a missing one, so it is left out here.
    for s in parsed.iter().filter(|s| {
        !s.heading.is_empty()
            && !(sections::is_blank(s.body)
                && cfg
                    .required
                    .iter()
                    .any(|r| r.eq_ignore_ascii_case(s.heading)))
    }) {
        if !content.is_empty() {
            content.push_str("\n\n");
        }
        content.push_str("## ");
        content.push_str(s.heading);
        content.push('\n');
        content.push_str(s.body);
    }
    if let Some(state) = sections::find(&parsed, sections::CURRENT_STATE) {
        read_current_state(state, &mut out);
    }
    for name in &cfg.required {
        if sections::find(&parsed, name).is_none_or(sections::is_blank) {
            content.push_str(&format!(
                "\n\n## {name}\nUnknown: the imported file had no {name} section."
            ));
        }
    }
    out.content = content.trim().to_string();
    out
}

/// The YAML frontmatter, if the file starts with one, and the rest.
fn split_frontmatter(text: &str) -> (Option<&str>, &str) {
    let Some(rest) = text.strip_prefix("---\n") else {
        return (None, text);
    };
    match rest.find("\n---\n") {
        Some(end) => (Some(&rest[..end]), &rest[end + 5..]),
        None => match rest.strip_suffix("\n---") {
            Some(front) => (Some(front), ""),
            None => (None, text),
        },
    }
}

/// `saved-by-session: <id>` and `loaded-by-sessions:` followed by `  - <id>`
/// lines (or an inline `[a, b]` list). Ids that are not session ids are
/// dropped.
fn read_frontmatter(front: &str, out: &mut ParsedFile) {
    let clean = |s: &str| s.trim().trim_matches(['"', '\'']).to_string();
    let mut in_loaded = false;
    for line in front.lines() {
        if let Some(item) = line.trim_start().strip_prefix("- ") {
            if in_loaded {
                let id = clean(item);
                if is_valid_session_id(&id) && !out.loaded_by.contains(&id) {
                    out.loaded_by.push(id);
                }
            }
            continue;
        }
        in_loaded = false;
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "saved-by-session" => {
                let id = clean(value);
                if is_valid_session_id(&id) {
                    out.saved_by = Some(id);
                }
            }
            "loaded-by-sessions" => {
                let v = value.trim();
                if let Some(list) = v.strip_prefix('[').and_then(|v| v.strip_suffix(']')) {
                    for id in list.split(',').map(clean) {
                        if is_valid_session_id(&id) && !out.loaded_by.contains(&id) {
                            out.loaded_by.push(id);
                        }
                    }
                } else {
                    in_loaded = v.is_empty();
                }
            }
            _ => {}
        }
    }
}

/// `- **Key**: value` lines. Prose is tolerated: a branch is its first
/// token, a HEAD the first hex word, "N/A" is nothing.
fn read_current_state(body: &str, out: &mut ParsedFile) {
    for line in body.lines() {
        let line = line.trim().trim_start_matches(['-', '*']).trim();
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim().trim_matches('*').trim().to_ascii_lowercase();
        let value = value.trim().trim_start_matches('*').trim();
        if value.is_empty() || value.to_ascii_lowercase().starts_with("n/a") {
            continue;
        }
        let first = value
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_matches(['`', '"', '\'', ',', '(', ')']);
        match key.as_str() {
            "branch" if !first.is_empty() => out.state.branch = Some(first.to_string()),
            "base branch" if !first.is_empty() => out.state.base_branch = Some(first.to_string()),
            "head" => {
                out.state.head = value
                    .split(|c: char| !c.is_ascii_hexdigit())
                    .find(|w| (7..=64).contains(&w.len()))
                    .map(str::to_string);
            }
            "status" => {
                let v = value.to_ascii_lowercase();
                // Negations first: "not clean", "unclean", "no uncommitted
                // changes".
                let negated = |w: &str| {
                    ["not ", "un", "no "]
                        .iter()
                        .any(|n| v.contains(&format!("{n}{w}")))
                };
                out.state.status = if v.contains("staged") && !negated("staged") {
                    Some("staged".into())
                } else if v.contains("uncommitted") && !negated("uncommitted") {
                    Some("uncommitted".into())
                } else if (v.contains("clean") && !negated("clean"))
                    || negated("uncommitted")
                    || v.starts_with("no changes")
                {
                    Some("clean".into())
                } else if negated("clean") {
                    Some("uncommitted".into())
                } else {
                    None
                };
            }
            "commits since base" => out.state.commits_since_base = first.parse().ok(),
            "saved at" => {
                out.saved_at = DateTime::parse_from_rfc3339(first)
                    .ok()
                    .map(|t| t.with_timezone(&Utc));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HandoffConfig;

    const PLUGIN_FILE: &str = "---\nsaved-by-session: 11111111-2222-3333-4444-555555555555\nloaded-by-sessions:\n  - 66666666-7777-8888-9999-000000000000\n  - not a session id!\n---\n# Session Handoff\n\n## What Was Worked On\nThe parser.\n\n## Lessons Learned\nNone\n\n## Open Task List\n- [ ] write tests\n\n## In Progress\nNone\n\n## Current State\n- **Branch**: `feat/parser` (pushed)\n- **Base branch**: main\n- **HEAD**: 0123456789abcdef0123456789abcdef01234567\n- **Status**: uncommitted changes\n- **Commits since base**: 3\n- **Saved at**: 2026-11-30T10:00:00Z\n\n## Notes\nNone\n";

    #[test]
    fn a_plugin_file_keeps_its_sessions_sections_and_state() {
        let p = parse_file(PLUGIN_FILE, &HandoffConfig::default());
        assert_eq!(
            p.saved_by.as_deref(),
            Some("11111111-2222-3333-4444-555555555555")
        );
        assert_eq!(p.loaded_by, ["66666666-7777-8888-9999-000000000000"]);
        assert_eq!(p.state.branch.as_deref(), Some("feat/parser"));
        assert_eq!(p.state.base_branch.as_deref(), Some("main"));
        assert_eq!(
            p.state.head.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
        assert_eq!(p.state.status.as_deref(), Some("uncommitted"));
        assert_eq!(p.state.commits_since_base, Some(3));
        assert_eq!(
            p.saved_at.map(|t| t.to_rfc3339()),
            Some("2026-11-30T10:00:00+00:00".into())
        );
        assert!(p.content.starts_with("## What Was Worked On\nThe parser."));
        assert!(!p.content.contains("# Session Handoff"));
    }

    #[test]
    fn a_missing_required_section_reads_as_unknown() {
        let p = parse_file("## Notes\nhi\n", &HandoffConfig::default());
        for name in &HandoffConfig::default().required {
            assert!(
                p.content.contains(&format!("## {name}\nUnknown")),
                "{name}: {}",
                p.content
            );
        }
    }

    #[test]
    fn status_lines_respect_negation() {
        let status = |line: &str| {
            let mut p = ParsedFile::default();
            read_current_state(&format!("- **Status**: {line}"), &mut p);
            p.state.status
        };
        assert_eq!(status("clean").as_deref(), Some("clean"));
        assert_eq!(status("Working tree clean").as_deref(), Some("clean"));
        assert_eq!(status("No uncommitted changes").as_deref(), Some("clean"));
        assert_eq!(status("not clean").as_deref(), Some("uncommitted"));
        assert_eq!(
            status("uncommitted changes").as_deref(),
            Some("uncommitted")
        );
        assert_eq!(status("staged changes").as_deref(), Some("staged"));
        assert_eq!(status("no, 3 files modified"), None);
    }

    #[test]
    fn frontmatter_needs_both_fences() {
        assert_eq!(split_frontmatter("---\na: b\n---\nbody").0, Some("a: b"));
        assert_eq!(split_frontmatter("---\na: b\nbody").0, None);
        assert_eq!(split_frontmatter("body").1, "body");
    }
}
