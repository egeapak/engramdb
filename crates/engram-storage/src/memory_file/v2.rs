//! V2 format: minimal YAML frontmatter + structured markdown sections.
//!
//! ```text
//! ---
//! version: 2
//! id: <uuid>
//! type: <memory_type>
//! status: <status>
//! ---
//!
//! # <summary>
//!
//! ## Content
//! <content text>
//!
//! ## Details
//! <optional details>
//!
//! ## Scope
//! - **Files:** `src/db/**`
//! - **Tags:** database, transactions
//! - **Criticality:** 0.95
//! - **Confidence:** 1.0
//!
//! ## Provenance
//! - **Source:** human
//! - **Created:** 2026-01-15T10:00:00Z
//!
//! <!-- engramdb
//! visibility: shared
//! accessed_at: "2026-01-15T10:00:00Z"
//! -->
//! ```
//!
//! # Content escaping
//!
//! The free-text sections (`## Content`, `## Details`) may themselves contain
//! markdown that looks like this format's structure. To keep files round-trip
//! safe, the writer prefixes any structural-looking content line (`# `, `## `,
//! `<!--`, `-->`, `> `) with a single backslash, and the parser strips it back
//! off; a content line that already carries such an escape gains one more
//! backslash (`\## x` is written as `\\## x`). The hidden `<!-- engramdb -->`
//! block is only recognized as the *last* line-anchored marker in the file —
//! where the writer puts it. Files written before escaping existed still parse
//! (they contain no escapes); see `helpers` module docs for details.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::helpers::{
    escape_body_text_into, format_provenance_source, parse_body_sections, parse_datetime_field,
    parse_list_field, parse_provenance_section, parse_score_field, sanitize_list_item,
    sanitize_single_line, split_frontmatter, HIDDEN_META_END, HIDDEN_META_START,
};
use super::{yaml, MemoryParser, MemoryWriter, CURRENT_FORMAT_VERSION};
use crate::error::{Result, StorageError};
use engram_types::{
    Challenge, Decay, Epistemic, HandoffMeta, Link, Memory, MemoryType, Status, Validity,
    Visibility,
};

// ---------------------------------------------------------------------------
// Frontmatter structs
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct MinimalFrontmatter {
    version: u32,
    id: String,
    #[serde(rename = "type")]
    type_: MemoryType,
    status: Status,
    /// Epistemic class. Frontmatter (not hidden meta) because it is
    /// human-meaningful and human-editable, like `type`/`status`. Written
    /// only when off-diagonal (`!= type_.default_epistemic()`), so files
    /// carrying the type-derived default round-trip byte-identically to
    /// files written before the field existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    epistemic: Option<Epistemic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
}

#[derive(Serialize, Deserialize, Default)]
struct HiddenMeta {
    visibility: Option<Visibility>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accessed_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    valid_while: Option<Validity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    valid_from: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decay: Option<Decay>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    supersedes: Vec<String>,
    /// Multi-project audience (per-memory sharing precision). `None` ⇒ visible
    /// to the whole store's group. Machine metadata, so it lives in the hidden
    /// block rather than the human-facing frontmatter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    audience: Option<Vec<String>>,
    /// Sessions this memory was extracted from (schema v0.7.0). In the hidden
    /// block rather than the `## Provenance` section because it is a machine
    /// relation — it is what exempts a transcript copy from eviction — and
    /// because the provenance section is parsed as single-valued `**Field:**`
    /// lines, which cannot carry a list.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    source_sessions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    challenges: Vec<Challenge>,
    /// Outbound typed edges (schema v0.9.0). Last, so a file without edges
    /// is byte-identical to one written before the field existed, and a file
    /// with them only grows at the end of the block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    links: Vec<Link>,
    /// Handoffs only (see `Memory::handoff`). After `links`, so a file that
    /// is not a handoff is byte-identical to one written before they existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    handoff: Option<HandoffMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    predecessors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    successors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    loaded_by_sessions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    closed_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    closed_reason: Option<String>,
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

/// Parser for the V2 structured markdown format.
pub struct V2Parser;

impl MemoryParser for V2Parser {
    fn parse(&self, content: &str) -> Result<Memory> {
        let (frontmatter, body) = split_frontmatter(content)?;
        parse_v2(frontmatter, body, &|| None)
    }

    fn parse_with_fallback(
        &self,
        content: &str,
        fallback_created: &dyn Fn() -> Option<chrono::DateTime<Utc>>,
    ) -> Result<Memory> {
        let (frontmatter, body) = split_frontmatter(content)?;
        parse_v2(frontmatter, body, fallback_created)
    }

    fn version(&self) -> Option<u32> {
        Some(CURRENT_FORMAT_VERSION)
    }
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Writer that produces the V2 structured markdown format.
pub struct V2Writer;

impl MemoryWriter for V2Writer {
    fn write(&self, memory: &Memory) -> Result<String> {
        write_v2(memory)
    }

    fn version(&self) -> Option<u32> {
        Some(CURRENT_FORMAT_VERSION)
    }
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

pub(super) fn parse_v2(
    frontmatter: &str,
    body: &str,
    fallback_created: &dyn Fn() -> Option<chrono::DateTime<Utc>>,
) -> Result<Memory> {
    let fm: MinimalFrontmatter = yaml::from_str(frontmatter)?;
    super::validate_id_shape(&fm.id)?;

    let mut sections = parse_body_sections(body);

    let h1 = sections.remove("__h1__").unwrap_or_default();
    // When title is set, H1 is the title and summary is in a **Summary:** line.
    // Never fall back to the H1 here: for a titled memory the H1 *is* the
    // title, so a memory whose summary is legitimately empty would acquire the
    // title on re-parse and the write would stop being a fixed point (#62).
    let summary = if fm.title.is_some() {
        extract_bold_field(body, "Summary").unwrap_or_default()
    } else {
        h1
    };
    let content = sections.remove("Content").unwrap_or_default();
    let details = sections.remove("Details").filter(|s| !s.is_empty());

    // Parse scope
    let scope_text = sections.get("Scope").map(String::as_str).unwrap_or("");
    let physical = parse_list_field(scope_text, "Files");
    let logical = parse_list_field(scope_text, "Logical");
    let tags = parse_list_field(scope_text, "Tags");
    let criticality = parse_score_field(scope_text, "Criticality").unwrap_or(0.5);
    let confidence = parse_score_field(scope_text, "Confidence").unwrap_or(0.8);
    let visibility_from_scope = visibility_from_scope_text(scope_text);

    // Parse provenance
    let prov_text = sections.get("Provenance").map(String::as_str).unwrap_or("");
    let provenance = parse_provenance_section(prov_text);
    // A file with no `Created` (hand-written, or cut by a merge) takes the
    // caller's fallback — the file's mtime on every store path — and only
    // then "now": a fresh `now` per parse gave the same file a different
    // `created_at`/`updated_at` on every read, which no newest-wins
    // comparison survives.
    let created_at = parse_datetime_field(prov_text, "Created")
        .or_else(fallback_created)
        .unwrap_or_else(Utc::now);
    let updated_at = parse_datetime_field(prov_text, "Updated").unwrap_or(created_at);

    // Parse hidden metadata
    let hidden = parse_hidden_meta(body)?;

    Ok(Memory {
        id: fm.id,
        type_: fm.type_,
        epistemic: fm.epistemic.unwrap_or_else(|| fm.type_.default_epistemic()),
        // An all-empty Validity is meaningless; normalize it away on read so
        // hand-edited files can't smuggle one into the domain model.
        valid_while: hidden.valid_while.filter(|v| !v.is_empty()),
        valid_from: hidden.valid_from,
        invalidated_at: hidden.invalidated_at,
        superseded_by: hidden.superseded_by,
        title: fm.title,
        summary,
        content,
        details,
        physical,
        logical,
        tags,
        criticality,
        confidence,
        decay: hidden.decay,
        provenance,
        supersedes: hidden.supersedes,
        status: fm.status,
        visibility: hidden.visibility.unwrap_or(visibility_from_scope),
        // Normalize an empty audience away on read so a hand-edited file can't
        // smuggle a "visible to nobody" list into the domain model.
        audience: hidden.audience.filter(|a| !a.is_empty()),
        // Dropped rather than trusted when it is not a plain session id: this
        // value is later joined into a transcript path by the pin lookup, and
        // a memory file is hand-editable and travels with a clone.
        source_sessions: hidden
            .source_sessions
            .into_iter()
            .filter(|s| crate::transcripts::is_valid_session_id(s))
            .collect(),
        challenges: hidden.challenges,
        links: hidden.links,
        verified_at: hidden.verified_at,
        created_at,
        updated_at,
        accessed_at: hidden.accessed_at.unwrap_or(updated_at),
        expires_at: hidden.expires_at,
        handoff: hidden.handoff,
        // Ids and session ids from a hand-editable file: a path-hostile one
        // is dropped, as `source_sessions` does.
        predecessors: keep_ids(hidden.predecessors),
        successors: keep_ids(hidden.successors),
        loaded_by_sessions: hidden
            .loaded_by_sessions
            .into_iter()
            .filter(|s| crate::transcripts::is_valid_session_id(s))
            .collect(),
        closed_at: hidden.closed_at,
        closed_reason: hidden.closed_reason,
    })
}

/// The memory ids of a list read from a file, without a path-hostile one.
fn keep_ids(ids: Vec<String>) -> Vec<String> {
    ids.into_iter()
        .filter(|id| super::validate_id_shape(id).is_ok())
        .collect()
}

/// [`MinimalFrontmatter`] by reference, for the writer: the same fields under
/// the same names and attributes, so it serializes to the same bytes without
/// copying the id and title.
#[derive(Serialize)]
struct MinimalFrontmatterRef<'a> {
    version: u32,
    id: &'a str,
    #[serde(rename = "type")]
    type_: MemoryType,
    status: Status,
    #[serde(skip_serializing_if = "Option::is_none")]
    epistemic: Option<Epistemic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<&'a str>,
}

/// [`HiddenMeta`] by reference, for the writer (see
/// [`MinimalFrontmatterRef`]). Field order and attributes must stay in step
/// with `HiddenMeta`: the order is the order in the file.
#[derive(Serialize)]
struct HiddenMetaRef<'a> {
    visibility: Option<Visibility>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accessed_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    valid_while: Option<&'a Validity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    valid_from: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    superseded_by: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decay: Option<&'a Decay>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    supersedes: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    audience: Option<&'a [String]>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    source_sessions: &'a [String],
    #[serde(skip_serializing_if = "<[Challenge]>::is_empty")]
    challenges: &'a [Challenge],
    #[serde(skip_serializing_if = "<[Link]>::is_empty")]
    links: &'a [Link],
    #[serde(skip_serializing_if = "Option::is_none")]
    handoff: Option<&'a HandoffMeta>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    predecessors: &'a [String],
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    successors: &'a [String],
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    loaded_by_sessions: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    closed_at: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    closed_reason: Option<&'a str>,
}

/// Compile-time guard that keeps the borrowed writer structs in step with the
/// owned ones. Both destructures list every field with no `..`, so a field
/// added to [`MinimalFrontmatter`] or [`HiddenMeta`] fails the build here
/// until the matching `*Ref` field exists. A field the writer forgets is
/// otherwise parsed on read and erased on the next rewrite. Field order is
/// checked at run time by `ref_structs_serialize_like_the_owned_structs`.
#[cfg(test)]
impl MinimalFrontmatter {
    fn as_ref(&self) -> MinimalFrontmatterRef<'_> {
        let MinimalFrontmatter {
            version,
            id,
            type_,
            status,
            epistemic,
            title,
        } = self;
        MinimalFrontmatterRef {
            version: *version,
            id,
            type_: *type_,
            status: *status,
            epistemic: *epistemic,
            title: title.as_deref(),
        }
    }
}

#[cfg(test)]
impl HiddenMeta {
    fn as_ref(&self) -> HiddenMetaRef<'_> {
        let HiddenMeta {
            visibility,
            accessed_at,
            verified_at,
            expires_at,
            valid_while,
            valid_from,
            invalidated_at,
            superseded_by,
            decay,
            supersedes,
            audience,
            source_sessions,
            challenges,
            links,
            handoff,
            predecessors,
            successors,
            loaded_by_sessions,
            closed_at,
            closed_reason,
        } = self;
        HiddenMetaRef {
            visibility: *visibility,
            accessed_at: *accessed_at,
            verified_at: *verified_at,
            expires_at: *expires_at,
            valid_while: valid_while.as_ref(),
            valid_from: *valid_from,
            invalidated_at: *invalidated_at,
            superseded_by: superseded_by.as_deref(),
            decay: decay.as_ref(),
            supersedes,
            audience: audience.as_deref(),
            source_sessions,
            challenges,
            links,
            handoff: handoff.as_ref(),
            predecessors,
            successors,
            loaded_by_sessions,
            closed_at: *closed_at,
            closed_reason: closed_reason.as_deref(),
        }
    }
}

fn write_v2(memory: &Memory) -> Result<String> {
    use std::fmt::Write as _;

    // Typical files are a few hundred bytes of structure around the text.
    let mut out = String::with_capacity(
        512 + memory.content.len() + memory.details.as_ref().map_or(0, String::len),
    );

    // -- Minimal YAML frontmatter --
    out.push_str("---\n");
    let fm = MinimalFrontmatterRef {
        version: CURRENT_FORMAT_VERSION,
        id: &memory.id,
        type_: memory.type_,
        status: memory.status,
        // Omitted at the default only for the types from before handoffs.
        // Handoffs and every later type always write it, so a binary that
        // does not know a type never has to guess that type's default.
        epistemic: (memory.epistemic != memory.type_.default_epistemic()
            || !memory.type_.is_known()
            || memory.type_ == MemoryType::Handoff)
            .then_some(memory.epistemic),
        title: memory.title.as_deref(),
    };
    out.push_str(&yaml::to_string(&fm)?);
    out.push_str("---\n\n");

    // -- H1: title (if set) or summary --
    //
    // Heading and summary are single-line constructs: collapse any embedded
    // newlines (see `sanitize_single_line`) so a hostile/malformed value
    // can't inject structural lines (`## Content`, `<!-- engramdb`) into the
    // body and shadow the real sections on re-parse.
    //
    // `write!` into a `String` cannot fail.
    let heading = sanitize_single_line(memory.title.as_deref().unwrap_or(&memory.summary));
    let _ = write!(out, "# {heading}\n\n");

    // When title is used as H1, write summary separately so it round-trips
    if memory.title.is_some() {
        let _ = write!(
            out,
            "**Summary:** {}\n\n",
            sanitize_single_line(&memory.summary)
        );
    }

    // -- ## Content --
    out.push_str("## Content\n\n");
    escape_body_text_into(&mut out, &memory.content);
    out.push('\n');

    // -- ## Details (optional) --
    if let Some(details) = &memory.details {
        out.push_str("\n## Details\n\n");
        escape_body_text_into(&mut out, details);
        out.push('\n');
    }

    // -- ## Scope --
    //
    // List items are backtick-delimited on a single structural line, so each
    // item is passed through `sanitize_list_item` (newlines collapsed,
    // delimiter backticks stripped) and empties are dropped — otherwise a
    // pathological item would desynchronize write→parse→write. Note an item
    // list also decides line presence: a list whose every item sanitizes
    // away writes no line at all, matching what a re-parse yields.
    //
    // Tags are backtick-wrapped like Files/Logical so a tag containing a
    // comma survives the round trip (the parser splits plain values on
    // commas).
    let list_line = |out: &mut String, label: &str, items: &[String]| {
        let mut first = true;
        for item in items {
            let item = sanitize_list_item(item);
            if item.is_empty() {
                continue;
            }
            if first {
                let _ = write!(out, "- **{label}:** ");
                first = false;
            } else {
                out.push_str(", ");
            }
            out.push('`');
            out.push_str(&item);
            out.push('`');
        }
        if !first {
            out.push('\n');
        }
    };
    out.push_str("\n## Scope\n\n");
    list_line(&mut out, "Files", &memory.physical);
    list_line(&mut out, "Logical", &memory.logical);
    list_line(&mut out, "Tags", &memory.tags);
    let _ = writeln!(out, "- **Criticality:** {}", memory.criticality);
    let _ = writeln!(out, "- **Confidence:** {}", memory.confidence);
    if memory.visibility == Visibility::Personal {
        out.push_str("- **Visibility:** personal\n");
    }

    // -- ## Provenance --
    out.push_str("\n## Provenance\n\n");
    let _ = writeln!(
        out,
        "- **Source:** {}",
        format_provenance_source(memory.provenance.source)
    );
    // Provenance values are caller-supplied free text on single-line fields:
    // collapse newlines so they can't inject structural lines (and so a
    // multi-line Reason can't smuggle a `- **Created:** …` line that would
    // hijack the timestamps on re-parse).
    if let Some(ref agent_id) = memory.provenance.agent_id {
        let _ = writeln!(out, "- **Agent:** {}", sanitize_single_line(agent_id));
    }
    if let Some(ref model) = memory.provenance.model {
        let _ = writeln!(out, "- **Model:** {}", sanitize_single_line(model));
    }
    if let Some(ref session_id) = memory.provenance.session_id {
        let _ = writeln!(out, "- **Session:** {}", sanitize_single_line(session_id));
    }
    if let Some(ref reason) = memory.provenance.reason {
        let _ = writeln!(out, "- **Reason:** {}", sanitize_single_line(reason));
    }
    let _ = writeln!(out, "- **Created:** {}", memory.created_at.to_rfc3339());
    let _ = writeln!(out, "- **Updated:** {}", memory.updated_at.to_rfc3339());

    // -- Hidden metadata (HTML comment with YAML) --
    let hidden = HiddenMetaRef {
        visibility: Some(memory.visibility),
        accessed_at: Some(memory.accessed_at),
        verified_at: memory.verified_at,
        expires_at: memory.expires_at,
        valid_while: memory.valid_while.as_ref().filter(|v| !v.is_empty()),
        valid_from: memory.valid_from,
        invalidated_at: memory.invalidated_at,
        superseded_by: memory.superseded_by.as_deref(),
        decay: memory.decay.as_ref(),
        supersedes: &memory.supersedes,
        audience: memory.audience.as_deref().filter(|a| !a.is_empty()),
        source_sessions: &memory.source_sessions,
        challenges: &memory.challenges,
        links: &memory.links,
        handoff: memory.handoff.as_ref(),
        predecessors: &memory.predecessors,
        successors: &memory.successors,
        loaded_by_sessions: &memory.loaded_by_sessions,
        closed_at: memory.closed_at,
        closed_reason: memory.closed_reason.as_deref(),
    };
    out.push_str("\n<!-- engramdb\n");
    out.push_str(&yaml::to_string(&hidden)?);
    out.push_str("-->\n");

    Ok(out)
}

/// Extract a value from a `**Field:** value` line in the body preamble.
///
/// Only the region before the first `## ` section heading is scanned — the
/// writer emits these lines right after the H1, so a `**Field:**` line inside
/// content can never hijack the value.
/// Determine visibility from the `## Scope` section text.
///
/// Reads the value of the `- **Visibility:** <value>` field on its own line,
/// rather than a substring `contains` over the whole section. A bare substring
/// match (the pre-fix behaviour) would flip a memory to Personal if the literal
/// text "**Visibility:** personal" appeared anywhere in the scope — e.g. inside
/// another field's value — even when the actual Visibility field said Shared
/// (finding #6).
fn visibility_from_scope_text(scope_text: &str) -> Visibility {
    for line in scope_text.lines() {
        // Match a `- **Visibility:** <value>` field line (leading `- ` and
        // surrounding whitespace tolerated), then read its value exactly.
        let trimmed = line.trim().trim_start_matches('-').trim();
        if let Some(rest) = trimmed.strip_prefix("**Visibility:**") {
            return if rest.trim().eq_ignore_ascii_case("personal") {
                Visibility::Personal
            } else {
                Visibility::Shared
            };
        }
    }
    Visibility::Shared
}

fn extract_bold_field(body: &str, field: &str) -> Option<String> {
    for line in body.lines() {
        if line.starts_with("## ") {
            break;
        }
        let trimmed = line.trim();
        let rest = trimmed
            .strip_prefix("**")
            .and_then(|r| r.strip_prefix(field))
            .and_then(|r| r.strip_prefix(":** "));
        if let Some(rest) = rest {
            let val = rest.trim().to_string();
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

/// Extract the `<!-- engramdb ... -->` block and parse it as YAML.
///
/// The writer emits the block at the very end of the file with the markers on
/// their own lines, so the *last* line-anchored `<!-- engramdb` marker is the
/// authoritative one (a content-embedded block in an old unescaped file can
/// no longer hijack the metadata; new writes escape such lines anyway). For
/// legacy/hand-edited files without a line-anchored marker, fall back to the
/// historical first-substring scan.
///
/// # A present-but-broken block is an error, never a reset
///
/// This used to fall through to `HiddenMeta::default()` with a warning. The
/// block holds `challenges`, `supersedes`, `superseded_by`, `source_sessions`,
/// `links`, decay, expiry and validity, and every one of them is only ever
/// *read back from this block* — so a default here was not a degraded read,
/// it was the first half of a silent erase: the next `update` of any field
/// rewrote the file from the defaults, and a merge-conflict marker in one
/// field cost every other one. Now the parse fails, which makes the failure
/// loud on every surface instead of on none: `get`/`update` return the error
/// (so nothing can rewrite the file), `reindex` skips the file with a warning
/// naming it, and `doctor` lists it with this message.
///
/// Three shapes are refused: an opening marker with no closing `-->`, a
/// git conflict marker anywhere after the writer's last section (where no
/// writer-emitted line can start with one), and YAML that does not parse.
/// The legacy substring fallback stays lenient — it exists for files whose
/// content merely *mentions* the marker, where an error would make an
/// ordinary old file unreadable.
fn parse_hidden_meta(body: &str) -> Result<HiddenMeta> {
    let bytes = body.as_bytes();
    // Walk lines backward using SIMD `memrchr(b'\n')` to find both the last
    // `## Provenance` heading and the last `<!-- engramdb` opening marker
    // without allocating a `Vec<&str>` of every line in the file.
    let mut last_prov_start: Option<usize> = None;
    let mut last_open: Option<(usize, usize)> = None; // (line_start, next_line_start)
    let mut end = bytes.len();
    if end > 0 && bytes[end - 1] == b'\n' {
        end -= 1;
    }
    let mut pos = end;
    while pos > 0 || (end == 0 && last_prov_start.is_none() && last_open.is_none()) {
        let (line_start, next_pos) = match memchr::memrchr(b'\n', &bytes[..pos]) {
            Some(nl) => (nl + 1, nl),
            None => (0, 0),
        };
        let line_end = if pos > line_start && bytes[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        let line = &body[line_start..line_end];
        let trimmed = line.trim_end();
        if last_open.is_none() && trimmed == HIDDEN_META_START {
            let after_open = if pos < bytes.len() && bytes[pos] == b'\n' {
                pos + 1
            } else {
                bytes.len()
            };
            last_open = Some((line_start, after_open));
        }
        if last_prov_start.is_none() && trimmed == "## Provenance" {
            last_prov_start = Some(line_start);
        }
        if last_prov_start.is_some() && last_open.is_some() {
            break;
        }
        if line_start == 0 {
            break;
        }
        pos = next_pos;
    }

    // Conflict markers in the trailer. Everything after the last
    // `## Provenance` heading is writer-emitted single-line fields plus the
    // hidden block, so a line opening with a conflict marker there cannot be
    // content. Checked before the block is located: a conflict *around* two
    // whole blocks parses cleanly and would otherwise silently pick one side.
    // Without a provenance section (a hand-written file), only the block
    // itself is checked: a setext heading underline (`=======`) in content is
    // ordinary markdown.
    let trailer_start = last_prov_start
        .or(last_open.map(|(s, _)| s))
        .unwrap_or(body.len());
    for line in body[trailer_start..].lines() {
        if is_conflict_marker(line) {
            return Err(StorageError::InvalidFormat(format!(
                "unresolved merge conflict in the engramdb metadata block (line {:?}); \
                 resolve it in the file, then run `engramdb reindex`",
                line.trim_end()
            )));
        }
    }

    if let Some((_, after_open)) = last_open {
        let mut cursor = after_open;
        let mut close_start: Option<usize> = None;
        while cursor < bytes.len() {
            let next_nl = memchr::memchr(b'\n', &bytes[cursor..]).map(|o| cursor + o);
            let raw_end = next_nl.unwrap_or(bytes.len());
            let line_end = if raw_end > cursor && bytes[raw_end - 1] == b'\r' {
                raw_end - 1
            } else {
                raw_end
            };
            if body[cursor..line_end].trim_end() == HIDDEN_META_END {
                close_start = Some(cursor);
                break;
            }
            cursor = match next_nl {
                Some(nl) => nl + 1,
                None => bytes.len(),
            };
        }
        let Some(close_start) = close_start else {
            return Err(StorageError::InvalidFormat(
                "the engramdb metadata block (`<!-- engramdb`) is never closed by `-->`; \
                 fix the file by hand, then run `engramdb reindex`"
                    .to_string(),
            ));
        };
        let raw_yaml = &body[after_open..close_start];
        let yaml_owned;
        let yaml_content = if memchr::memchr(b'\r', raw_yaml.as_bytes()).is_some() {
            yaml_owned = raw_yaml.replace("\r\n", "\n");
            yaml_owned.trim()
        } else {
            raw_yaml.trim()
        };
        if yaml_content.is_empty() {
            return Ok(HiddenMeta::default());
        }
        return yaml::from_str(yaml_content).map_err(|e| {
            StorageError::InvalidFormat(format!(
                "unparseable engramdb metadata block ({e}); nothing was reset — fix the \
                 file by hand, then run `engramdb reindex`"
            ))
        });
    }

    // Legacy fallback: first substring occurrence anywhere in the body.
    if let Some(start_idx) = body.find(HIDDEN_META_START) {
        let after_marker = &body[start_idx + HIDDEN_META_START.len()..];
        if let Some(end_idx) = after_marker.find(HIDDEN_META_END) {
            let yaml_content = after_marker[..end_idx].trim();
            if let Ok(meta) = yaml::from_str(yaml_content) {
                return Ok(meta);
            }
        }
    }

    Ok(HiddenMeta::default())
}

/// A git merge-conflict marker line (`<<<<<<< `, `=======`, `>>>>>>> `, and
/// diff3's `||||||| `).
fn is_conflict_marker(line: &str) -> bool {
    let line = line.trim_end();
    line == "======="
        || ["<<<<<<<", ">>>>>>>", "|||||||"].iter().any(|m| {
            line.strip_prefix(m)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
        })
}

#[cfg(test)]
mod visibility_tests {
    use super::*;

    // Finding #6: visibility must be read from the `**Visibility:**` field's
    // value on its own line, not via a substring `contains` over the whole
    // Scope section.
    #[test]
    fn visibility_reads_the_field_value() {
        // POSITIVE: explicit field values parse correctly.
        assert_eq!(
            visibility_from_scope_text("- **Visibility:** personal"),
            Visibility::Personal
        );
        assert_eq!(
            visibility_from_scope_text("- **Visibility:** shared"),
            Visibility::Shared
        );
        // POSITIVE: absent field defaults to Shared.
        assert_eq!(
            visibility_from_scope_text("- **Files:** `/`"),
            Visibility::Shared
        );
    }

    #[test]
    fn visibility_not_flipped_by_substring_in_other_text() {
        // NEGATIVE (red before fix): the real Visibility field says shared, but
        // another line merely *mentions* the personal-visibility text. A bare
        // `contains` would wrongly flip this memory to Personal.
        let scope = "- **Logical:** `note about **Visibility:** personal mode`\n\
                     - **Visibility:** shared";
        assert_eq!(
            visibility_from_scope_text(scope),
            Visibility::Shared,
            "visibility must come from the field line, not any substring"
        );
    }

    /// The borrowed writer structs must serialize to the same bytes as the
    /// owned structs the reader uses: same fields, same order, same skip
    /// rules. The `as_ref` destructures catch a missing field at compile
    /// time; this catches a field in the wrong place or with other attributes.
    #[test]
    fn ref_structs_serialize_like_the_owned_structs() {
        let t: DateTime<Utc> = "2026-02-01T09:30:00Z".parse().unwrap();
        let fm = MinimalFrontmatter {
            version: CURRENT_FORMAT_VERSION,
            id: "guard-1".to_string(),
            type_: MemoryType::Decision,
            status: Status::Active,
            epistemic: Some(Epistemic::Fact),
            title: Some("Guard title".to_string()),
        };
        assert_eq!(
            yaml::to_string(&fm).unwrap(),
            yaml::to_string(&fm.as_ref()).unwrap()
        );

        let full = HiddenMeta {
            visibility: Some(Visibility::Personal),
            accessed_at: Some(t),
            verified_at: Some(t),
            expires_at: Some(t),
            valid_while: None,
            valid_from: Some(t),
            invalidated_at: Some(t),
            superseded_by: Some("newer".to_string()),
            decay: Some(Decay::exponential(chrono::Duration::days(14))),
            supersedes: vec!["older".to_string()],
            audience: Some(vec!["proj-a".to_string()]),
            source_sessions: vec!["sess-1".to_string()],
            challenges: vec![Challenge::new("evidence")],
            links: vec![Link::new(
                "other",
                engram_types::LinkKind::RelatedTo,
                engram_types::LinkOrigin::Human,
            )],
            handoff: Some(HandoffMeta::new("fuzzy-sleeping-peach", "agent")),
            predecessors: vec!["older-handoff".to_string()],
            successors: vec!["newer-handoff".to_string()],
            loaded_by_sessions: vec!["sess-2".to_string()],
            closed_at: Some(t),
            closed_reason: Some("finished".to_string()),
        };
        for hidden in [full, HiddenMeta::default()] {
            assert_eq!(
                yaml::to_string(&hidden).unwrap(),
                yaml::to_string(&hidden.as_ref()).unwrap()
            );
        }
    }
}
