//! A reader for the memory files `engramdb` writes (format V2), and for the
//! `## ` sections the older V1 files share with it.
//!
//! The writer is `crates/engram-storage/src/memory_file/`. This is a second,
//! smaller reader because that crate brings LMDB's C source, Tokio and rayon
//! with it. It reads only what training uses: the title, the summary, the
//! content, the details, the tags and the logical scopes, plus the type and
//! `invalidated_at`, which decide if a memory is used at all. Scores, file
//! scopes, provenance (with its dates and session ids) and the rest of the
//! hidden block never leave this module.
//!
//! `testdata/memories/` holds files the real writer made; the test
//! `engram_train_fixtures_match_the_writer` in engram-storage fails when the
//! writer's output moves away from them.

use std::collections::HashMap;

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;

const HIDDEN_META_START: &str = "<!-- engramdb";
const HIDDEN_META_END: &str = "-->";

/// The format version this module reads.
pub const FORMAT_VERSION: u32 = 2;

/// What training reads of one V2 memory file.
#[derive(Debug, Default, PartialEq)]
pub struct MemoryFile {
    pub id: String,
    pub type_: String,
    pub title: Option<String>,
    pub summary: String,
    pub content: String,
    pub details: Option<String>,
    pub logical: Vec<String>,
    pub tags: Vec<String>,
    pub invalidated_at: Option<String>,
}

#[derive(Deserialize)]
struct Frontmatter {
    id: String,
    #[serde(rename = "type")]
    type_: String,
    #[serde(default)]
    title: Option<String>,
}

#[derive(Default, Deserialize)]
struct HiddenMeta {
    #[serde(default)]
    invalidated_at: Option<String>,
}

/// What training reads of the frontmatter of a V1 file (every field in it) or
/// of a plain note. Unlike a V2 file, any field can be missing or `null`.
#[derive(Default, Deserialize)]
#[serde(default)]
pub struct OldFrontmatter {
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub type_: Option<String>,
    pub title: Option<String>,
    pub summary: Option<String>,
    pub project: Option<String>,
    #[serde(deserialize_with = "crate::prepare::deserialize_string_or_vec")]
    pub tags: Vec<String>,
    #[serde(deserialize_with = "crate::prepare::deserialize_string_or_vec")]
    pub logical: Vec<String>,
    pub invalidated_at: Option<String>,
}

/// Reads the frontmatter of a file that is not V2.
pub fn read_old_frontmatter(frontmatter: &str) -> Result<OldFrontmatter> {
    if frontmatter.lines().any(is_conflict_marker) {
        bail!("unresolved merge conflict in the frontmatter");
    }
    let is_blank = |l: &str| l.trim().is_empty() || l.trim_start().starts_with('#');
    if frontmatter.lines().all(is_blank) {
        return Ok(OldFrontmatter::default());
    }
    yaml(frontmatter).context("frontmatter")
}

/// Whether a line of the text opens the hidden block that every V2 file ends
/// with. A file that has one and does not read as V2 is damaged, not a note.
pub fn has_hidden_block(text: &str) -> bool {
    text.lines()
        .any(|l| l.trim_start().starts_with(HIDDEN_META_START))
}

/// A git merge-conflict marker line (`is_conflict_marker` in the writer's
/// crate).
fn is_conflict_marker(line: &str) -> bool {
    let line = line.trim_end();
    line == "======="
        || ["<<<<<<<", ">>>>>>>", "|||||||"].iter().any(|m| {
            line.strip_prefix(m)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
        })
}

/// The `version:` line of a frontmatter. A V1 file has none.
pub fn format_version(frontmatter: &str) -> Option<u32> {
    frontmatter
        .lines()
        .find_map(|l| l.trim().strip_prefix("version:"))
        .and_then(|v| v.trim().parse().ok())
}

/// Reads a V2 file from its frontmatter and body, both with `\n` line ends.
pub fn read_v2(frontmatter: &str, body: &str) -> Result<MemoryFile> {
    let fm: Frontmatter = yaml(frontmatter).context("frontmatter")?;
    let hidden = hidden_meta(body)?;
    let mut sections = body_sections(body);
    let h1 = sections.remove("__h1__").unwrap_or_default();
    // With a title the heading is the title, and the summary has its own line.
    let summary = if fm.title.is_some() {
        summary_line(body).unwrap_or_default()
    } else {
        h1
    };
    let scope = sections.remove("Scope").unwrap_or_default();
    Ok(MemoryFile {
        id: fm.id,
        type_: fm.type_,
        title: fm.title,
        summary,
        content: sections.remove("Content").unwrap_or_default(),
        details: sections.remove("Details").filter(|d| !d.is_empty()),
        logical: list_field(&scope, "Logical"),
        tags: list_field(&scope, "Tags"),
        invalidated_at: hidden.invalidated_at,
    })
}

fn yaml<T: DeserializeOwned>(input: &str) -> Result<T> {
    // No snippet: an error must not print the memory's text.
    let options = serde_saphyr::options! {
        with_snippet: false,
    };
    Ok(serde_saphyr::from_str_with_options(input, options)?)
}

/// The last `<!-- engramdb` block of the body. A block that is not closed or
/// does not parse is an error, as it is for `engramdb`: it may say that the
/// memory is no longer valid. So is a conflict marker after the last
/// `## Provenance` (without one, in the block): a conflict around two whole
/// trailers would otherwise pick a side. In the text before it, `=======` is
/// an ordinary heading underline.
fn hidden_meta(body: &str) -> Result<HiddenMeta> {
    let lines: Vec<&str> = body.lines().collect();
    let open = lines.iter().rposition(|l| is_hidden_start(l));
    let trailer = lines
        .iter()
        .rposition(|l| l.trim_end() == "## Provenance")
        .or(open)
        .unwrap_or(lines.len());
    if lines[trailer..].iter().any(|l| is_conflict_marker(l)) {
        bail!("unresolved merge conflict in the engramdb metadata");
    }
    let Some(open) = open else {
        // A hand-edited file can have the block inside a line; text that only
        // mentions the marker does not parse and is no block.
        return Ok(body
            .split_once(HIDDEN_META_START)
            .and_then(|(_, rest)| rest.split_once(HIDDEN_META_END))
            .and_then(|(meta, _)| yaml(meta.trim()).ok())
            .unwrap_or_default());
    };
    let rest = &lines[open + 1..];
    let Some(close) = rest.iter().position(|l| l.trim_end() == HIDDEN_META_END) else {
        bail!("the engramdb metadata block is never closed");
    };
    let text = rest[..close].join("\n");
    if text.trim().is_empty() {
        return Ok(HiddenMeta::default());
    }
    yaml(&text).context("engramdb metadata block")
}

fn is_hidden_start(line: &str) -> bool {
    line.trim_end() == HIDDEN_META_START
}

/// Records one section's text, without blank lines at its ends. The first
/// section of a name wins.
fn add_section<'a>(sections: &mut HashMap<&'a str, String>, name: &'a str, lines: &[&str]) {
    let start = lines
        .iter()
        .position(|l| !l.trim().is_empty())
        .unwrap_or(lines.len());
    let text = lines[start..].join("\n").trim_end().to_string();
    sections.entry(name).or_insert(text);
}

/// The body's `## ` sections by name (the first of each name), and its first
/// heading as `__h1__`. The hidden block is skipped, and lines the writer
/// escaped with a backslash get their own text back.
pub fn body_sections(body: &str) -> HashMap<&str, String> {
    let mut sections: HashMap<&str, String> = HashMap::new();
    let mut current: Option<(&str, Vec<&str>)> = None;
    let mut in_hidden = false;
    for line in body.split('\n') {
        if in_hidden {
            in_hidden = line.trim_end() != HIDDEN_META_END;
        } else if is_hidden_start(line) {
            in_hidden = true;
        } else if let Some(name) = line.strip_prefix("## ") {
            if let Some((name, lines)) = current.take() {
                add_section(&mut sections, name, &lines);
            }
            current = Some((name.trim(), Vec::new()));
        } else if line.starts_with("<!--") || line.starts_with("-->") {
            // A stray comment line of an old file; the writer escapes these.
        } else if let Some((_, lines)) = current.as_mut() {
            lines.push(unescape(line));
        } else if let Some(heading) = line.strip_prefix("# ") {
            sections
                .entry("__h1__")
                .or_insert_with(|| heading.trim().to_string());
        }
    }
    if let Some((name, lines)) = current {
        add_section(&mut sections, name, &lines);
    }
    sections
}

/// Whether the writer escapes this line with a backslash.
fn is_structural(line: &str) -> bool {
    line == ">"
        || ["# ", "## ", "<!--", "-->", "> "]
            .iter()
            .any(|p| line.starts_with(p))
}

/// Strips the one backslash the writer put before a structural line.
fn unescape(line: &str) -> &str {
    match line.strip_prefix('\\') {
        Some(rest) if is_structural(line.trim_start_matches('\\')) => rest,
        _ => line,
    }
}

/// The `**Summary:** …` line between the title heading and the first section.
fn summary_line(body: &str) -> Option<String> {
    body.lines()
        .take_while(|l| !l.starts_with("## "))
        .find_map(|l| l.trim().strip_prefix("**Summary:** "))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// The items of a `` - **Tags:** `a`, `b` `` line. Without backticks (an old
/// or hand-written file) the commas separate them.
fn list_field(section: &str, field: &str) -> Vec<String> {
    let marker = format!("**{field}:**");
    let Some(value) = section.lines().find_map(|l| {
        let l = l.trim_start();
        let l = l.strip_prefix('-').map_or(l, str::trim_start);
        l.strip_prefix(&marker)
    }) else {
        return Vec::new();
    };
    let items: Vec<&str> = if value.contains('`') {
        // Odd pieces are inside backticks; an unclosed last one is dropped.
        let pieces: Vec<&str> = value.split('`').collect();
        let closed = pieces.len() - 1;
        (1..closed).step_by(2).map(|i| pieces[i]).collect()
    } else {
        value.split(',').collect()
    };
    items
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(raw: &str) -> Result<MemoryFile> {
        let raw = raw.replace("\r\n", "\n");
        let (fm, body) = raw
            .strip_prefix("---\n")
            .and_then(|r| r.split_once("\n---\n"))
            .expect("frontmatter fences");
        assert_eq!(format_version(fm), Some(FORMAT_VERSION));
        read_v2(fm, body)
    }

    #[test]
    fn reads_every_used_field_of_files_the_writer_made() {
        let m = read(include_str!("../testdata/memories/titled.md")).unwrap();
        assert_eq!(
            m,
            MemoryFile {
                id: "train-titled".into(),
                type_: "decision".into(),
                title: Some("Retries: \"bounded\" #1".into()),
                summary: "The Kafka consumer retries a failed batch three times, then parks it."
                    .into(),
                content: "Retries use exponential backoff with jitter, capped at thirty seconds.\
                          \n\n## Not a section\n\n> A quoted line that belongs to the content.\n\
                          \\## An escaped heading the author typed."
                    .into(),
                details: Some(
                    "Parked batches go to the dead letter topic for a manual replay.".into()
                ),
                logical: vec!["messaging.consumer".into()],
                tags: vec!["kafka".into(), "retry, backoff".into()],
                invalidated_at: None,
            }
        );

        let m = read(include_str!("../testdata/memories/untitled.md")).unwrap();
        assert_eq!(m.title, None);
        assert_eq!(
            m.summary,
            "Every public function of the parser crate returns a typed error."
        );
        assert_eq!(
            m.content,
            "Use the crate's own error enum and never a boxed one in a public signature."
        );
        assert_eq!(m.details, None);
        assert!(m.tags.is_empty() && m.logical.is_empty());

        let m = read(include_str!("../testdata/memories/invalidated.md")).unwrap();
        assert!(m.invalidated_at.is_some());
        let m = read(include_str!("../testdata/memories/handoff.md")).unwrap();
        assert_eq!(m.type_, "handoff");
    }

    #[test]
    fn a_broken_metadata_block_is_an_error() {
        let good = include_str!("../testdata/memories/invalidated.md").replace("\r\n", "\n");
        let unclosed = good.trim_end().strip_suffix("-->").unwrap();
        assert!(read(unclosed).is_err());
        let conflicted = good.replace(
            "invalidated_at:",
            "<<<<<<< HEAD\ninvalidated_at: x\n=======\ninvalidated_at:",
        );
        assert!(read(&conflicted).is_err());
    }
}
