//! Comprehensive tests for the memory file trait system, versioned parsers/writers,
//! and migration paths.

use super::helpers::{parse_list_field, parse_score_field};
use super::*;
use engram_types::{Decay, Memory, MemoryType, Provenance, ProvenanceSource, Status, Visibility};

// ===========================================================================
// Test helpers
// ===========================================================================

fn sample_memory() -> Memory {
    Memory {
        id: "test-123".to_string(),
        type_: MemoryType::Hazard,
        epistemic: MemoryType::Hazard.default_epistemic(),
        valid_while: None,
        valid_from: None,
        invalidated_at: None,
        superseded_by: None,
        summary: "Test memory".to_string(),
        title: None,
        content: "This is the content.".to_string(),
        details: Some("These are the details.".to_string()),
        physical: vec!["/".to_string()],
        logical: vec![],
        tags: vec![],
        criticality: 0.5,
        decay: Some(Decay::none_with_floor(0.5)),
        provenance: Provenance::human(),
        confidence: 0.8,
        supersedes: vec![],
        status: Status::Active,
        visibility: Visibility::Shared,
        audience: None,
        source_sessions: vec![],
        challenges: vec![],
        links: vec![],
        verified_at: None,
        created_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        updated_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        accessed_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        expires_at: None,
        handoff: None,
        predecessors: vec![],
        successors: vec![],
        loaded_by_sessions: vec![],
        closed_at: None,
        closed_reason: None,
    }
}

fn full_memory() -> Memory {
    Memory {
        id: "test-full".to_string(),
        type_: MemoryType::Decision,
        epistemic: MemoryType::Decision.default_epistemic(),
        valid_while: None,
        valid_from: None,
        invalidated_at: None,
        superseded_by: None,
        summary: "Full field test".to_string(),
        title: Some("Full Field Test Title".to_string()),
        content: "Content here.".to_string(),
        details: Some("Details here.".to_string()),
        physical: vec!["src/db/**".to_string(), "src/lib.rs".to_string()],
        logical: vec!["infrastructure.database".to_string()],
        tags: vec!["database".to_string(), "transactions".to_string()],
        criticality: 0.95,
        decay: Some(Decay::exponential(chrono::Duration::days(14))),
        provenance: Provenance::agent("claude")
            .with_model("claude-opus-4-6")
            .with_session("sess-123")
            .with_reason("Post-incident review"),
        confidence: 1.0,
        supersedes: vec!["old-id-1".to_string()],
        status: Status::Active,
        visibility: Visibility::Personal,
        audience: None,
        source_sessions: vec![],
        challenges: vec![],
        links: vec![],
        verified_at: None,
        created_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        updated_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        accessed_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        expires_at: None,
        handoff: None,
        predecessors: vec![],
        successors: vec![],
        loaded_by_sessions: vec![],
        closed_at: None,
        closed_reason: None,
    }
}

fn sample_v1_content() -> &'static str {
    r#"---
id: test-123
type: hazard
summary: Test memory
content: ""
physical:
  - "/"
logical: []
tags: []
criticality: 0.5
provenance:
  source: human
confidence: 0.8
supersedes: []
status: Active
visibility: Shared
challenges: []
created_at: "2026-01-15T10:00:00Z"
updated_at: "2026-01-15T10:00:00Z"
accessed_at: "2026-01-15T10:00:00Z"
---

## Content

This is the content.

## Details

These are the details.
"#
}

fn sample_v1_full_content() -> &'static str {
    r#"---
id: migrate-me
type: convention
summary: Use snake_case
content: ""
physical:
  - "src/**"
logical:
  - "code.style"
tags:
  - naming
criticality: 0.7
provenance:
  source: human
confidence: 0.9
supersedes: []
status: Active
visibility: Shared
challenges: []
created_at: "2026-01-15T10:00:00Z"
updated_at: "2026-01-15T10:00:00Z"
accessed_at: "2026-01-15T10:00:00Z"
---

## Content

Always use snake_case for function names.
"#
}

// ===========================================================================
// Trait API tests
// ===========================================================================

#[test]
fn test_parser_trait_version() {
    let v1 = V1Parser;
    assert_eq!(v1.version(), None);

    let v2 = V2Parser;
    assert_eq!(v2.version(), Some(2));
}

#[test]
fn test_writer_trait_version() {
    let v1 = V1Writer;
    assert_eq!(v1.version(), None);

    let v2 = V2Writer;
    assert_eq!(v2.version(), Some(2));
}

#[test]
fn test_parser_for_version_dispatch() {
    let legacy = parser_for_version(None);
    assert_eq!(legacy.version(), None);

    let v2 = parser_for_version(Some(2));
    assert_eq!(v2.version(), Some(2));

    // Unknown versions fall back to V1
    let unknown = parser_for_version(Some(999));
    assert_eq!(unknown.version(), None);
}

#[test]
fn test_writer_for_version_dispatch() {
    let legacy = writer_for_version(None);
    assert_eq!(legacy.version(), None);

    let v2 = writer_for_version(Some(2));
    assert_eq!(v2.version(), Some(2));
}

#[test]
fn test_latest_writer_is_v2() {
    let w = latest_writer();
    assert_eq!(w.version(), Some(CURRENT_FORMAT_VERSION));
}

// ===========================================================================
// Version detection
// ===========================================================================

#[test]
fn test_detect_format_version_legacy() {
    assert_eq!(detect_format_version(sample_v1_content()), None);
}

#[test]
fn test_detect_format_version_v2() {
    let v2 = r#"---
version: 2
id: test-123
type: hazard
status: Active
---

# Test memory
"#;
    assert_eq!(detect_format_version(v2), Some(2));
}

#[test]
fn test_detect_format_version_empty() {
    assert_eq!(detect_format_version(""), None);
    assert_eq!(detect_format_version("no frontmatter"), None);
}

// ===========================================================================
// V1 Parser tests
// ===========================================================================

#[test]
fn test_v1_parser_basic() {
    let parser = V1Parser;
    let memory = parser.parse(sample_v1_content()).unwrap();

    assert_eq!(memory.id, "test-123");
    assert_eq!(memory.type_, MemoryType::Hazard);
    assert_eq!(memory.summary, "Test memory");
    assert_eq!(memory.content, "This is the content.");
    assert_eq!(memory.details.as_deref(), Some("These are the details."));
    assert_eq!(memory.criticality, 0.5);
    assert_eq!(memory.confidence, 0.8);
    assert_eq!(memory.status, Status::Active);
    assert_eq!(memory.visibility, Visibility::Shared);
}

#[test]
fn test_v1_parser_full_fields() {
    let parser = V1Parser;
    let memory = parser.parse(sample_v1_full_content()).unwrap();

    assert_eq!(memory.id, "migrate-me");
    assert_eq!(memory.summary, "Use snake_case");
    assert_eq!(memory.content, "Always use snake_case for function names.");
    assert_eq!(memory.physical, vec!["src/**"]);
    assert_eq!(memory.logical, vec!["code.style"]);
    assert_eq!(memory.tags, vec!["naming"]);
    assert_eq!(memory.criticality, 0.7);
    assert_eq!(memory.confidence, 0.9);
}

#[test]
fn test_v1_parser_missing_frontmatter() {
    let parser = V1Parser;
    let result = parser.parse("no frontmatter here");
    assert!(result.is_err());
}

// ===========================================================================
// V1 Writer tests
// ===========================================================================

#[test]
fn test_v1_writer_basic() {
    let writer = V1Writer;
    let memory = sample_memory();
    let output = writer.write(&memory).unwrap();

    assert!(output.starts_with("---\n"));
    assert!(output.contains("id: test-123"));
    assert!(output.contains("type: hazard"));
    assert!(output.contains("summary: Test memory"));
    assert!(output.contains("## Content"));
    assert!(output.contains("This is the content."));
    assert!(output.contains("## Details"));
    assert!(output.contains("These are the details."));
    // V1 should NOT have a version field
    assert!(!output.contains("version:"));
}

#[test]
fn test_v1_writer_no_details() {
    let writer = V1Writer;
    let mut memory = sample_memory();
    memory.details = None;

    let output = writer.write(&memory).unwrap();
    assert!(output.contains("## Content"));
    assert!(!output.contains("## Details"));
}

// ===========================================================================
// V1 roundtrip
// ===========================================================================

#[test]
fn test_v1_roundtrip() {
    let writer = V1Writer;
    let parser = V1Parser;
    let memory = sample_memory();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.type_, reparsed.type_);
    assert_eq!(memory.summary, reparsed.summary);
    assert_eq!(memory.content, reparsed.content);
    assert_eq!(memory.details, reparsed.details);
    assert_eq!(memory.status, reparsed.status);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
    assert_eq!(memory.physical, reparsed.physical);
    assert_eq!(memory.provenance.source, reparsed.provenance.source);
}

#[test]
fn test_v1_roundtrip_full_fields() {
    let writer = V1Writer;
    let parser = V1Parser;
    let memory = full_memory();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.physical, reparsed.physical);
    assert_eq!(memory.logical, reparsed.logical);
    assert_eq!(memory.tags, reparsed.tags);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.provenance.source, reparsed.provenance.source);
    assert_eq!(memory.provenance.agent_id, reparsed.provenance.agent_id);
    assert_eq!(memory.supersedes, reparsed.supersedes);
}

// ===========================================================================
// V2 Parser tests
// ===========================================================================

#[test]
fn test_v2_parser_from_writer() {
    let writer = V2Writer;
    let parser = V2Parser;
    let memory = sample_memory();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.type_, reparsed.type_);
    assert_eq!(memory.summary, reparsed.summary);
    assert_eq!(memory.content, reparsed.content);
    assert_eq!(memory.details, reparsed.details);
    assert_eq!(memory.status, reparsed.status);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
}

#[test]
fn test_v2_parser_missing_frontmatter() {
    let parser = V2Parser;
    let result = parser.parse("\n## Content\n\nNo frontmatter here.\n");
    assert!(result.is_err());
}

// ===========================================================================
// V2 Writer tests
// ===========================================================================

#[test]
fn test_v2_writer_format_structure() {
    let writer = V2Writer;
    let memory = full_memory();
    let output = writer.write(&memory).unwrap();

    // Frontmatter
    assert!(output.contains("version: 2"));
    assert!(output.contains("id: test-full"));
    assert!(output.contains("type: decision"));
    assert!(output.contains("status: Active"));

    // H1 title (title takes precedence over summary)
    assert!(output.contains("# Full Field Test Title"));
    // Summary preserved as bold field
    assert!(output.contains("**Summary:** Full field test"));

    // Sections
    assert!(output.contains("## Content"));
    assert!(output.contains("## Details"));
    assert!(output.contains("## Scope"));
    assert!(output.contains("## Provenance"));

    // Scope fields
    assert!(output.contains("- **Files:** `src/db/**`, `src/lib.rs`"));
    assert!(output.contains("- **Logical:** `infrastructure.database`"));
    assert!(output.contains("- **Tags:** `database`, `transactions`"));
    assert!(output.contains("- **Criticality:** 0.95"));
    assert!(output.contains("- **Confidence:** 1"));
    assert!(output.contains("- **Visibility:** personal"));

    // Provenance fields
    assert!(output.contains("- **Source:** agent"));
    assert!(output.contains("- **Agent:** claude"));
    assert!(output.contains("- **Model:** claude-opus-4-6"));
    assert!(output.contains("- **Session:** sess-123"));
    assert!(output.contains("- **Reason:** Post-incident review"));

    // Hidden meta
    assert!(output.contains("<!-- engramdb"));
}

#[test]
fn test_v2_writer_no_details() {
    let writer = V2Writer;
    let mut memory = sample_memory();
    memory.details = None;

    let output = writer.write(&memory).unwrap();
    assert!(output.contains("## Content"));
    assert!(!output.contains("## Details"));
}

#[test]
fn test_v2_writer_has_version_field() {
    let writer = V2Writer;
    let memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
    let written = writer.write(&memory).unwrap();
    assert!(written.contains("version: 2"));
    assert_eq!(
        detect_format_version(&written),
        Some(CURRENT_FORMAT_VERSION)
    );
}

// ===========================================================================
// V2 roundtrip
// ===========================================================================

#[test]
fn test_v2_roundtrip() {
    let writer = V2Writer;
    let parser = V2Parser;
    let memory = sample_memory();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.type_, reparsed.type_);
    assert_eq!(memory.summary, reparsed.summary);
    assert_eq!(memory.content, reparsed.content);
    assert_eq!(memory.details, reparsed.details);
    assert_eq!(memory.status, reparsed.status);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
    assert_eq!(memory.physical, reparsed.physical);
    assert_eq!(memory.provenance.source, reparsed.provenance.source);
}

/// Files saved with Windows line endings (CRLF) — common when an editor or
/// `git core.autocrlf` rewrites the on-disk file — must parse identically to
/// the LF form. The writer emits LF; `split_frontmatter` trims the YAML block
/// and `parse_body_sections` uses `str::lines()`, both of which are line-ending
/// agnostic. This guards that property explicitly (it is the most likely
/// cross-platform parsing divergence).
#[test]
fn test_v2_parse_is_crlf_tolerant() {
    let memory = full_memory();
    let lf = write_memory_file(&memory).unwrap();
    assert!(
        lf.contains('\n') && !lf.contains('\r'),
        "writer must emit LF-only output"
    );

    let crlf = lf.replace('\n', "\r\n");
    let from_lf = parse_memory_file(&lf).unwrap();
    let from_crlf = parse_memory_file(&crlf).unwrap();

    assert_eq!(from_lf.id, from_crlf.id);
    assert_eq!(from_lf.type_, from_crlf.type_);
    assert_eq!(from_lf.summary, from_crlf.summary);
    assert_eq!(from_lf.content, from_crlf.content);
    assert_eq!(from_lf.details, from_crlf.details);
    assert_eq!(from_lf.physical, from_crlf.physical);
    assert_eq!(from_lf.logical, from_crlf.logical);
    assert_eq!(from_lf.tags, from_crlf.tags);
    assert_eq!(from_lf.criticality, from_crlf.criticality);
    assert_eq!(from_lf.visibility, from_crlf.visibility);
    assert_eq!(from_lf.provenance.source, from_crlf.provenance.source);
}

#[test]
fn test_v2_roundtrip_full_fields() {
    let writer = V2Writer;
    let parser = V2Parser;
    let memory = full_memory();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.summary, reparsed.summary);
    assert_eq!(memory.physical, reparsed.physical);
    assert_eq!(memory.logical, reparsed.logical);
    assert_eq!(memory.tags, reparsed.tags);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.provenance.source, reparsed.provenance.source);
    assert_eq!(memory.provenance.agent_id, reparsed.provenance.agent_id);
    assert_eq!(memory.provenance.model, reparsed.provenance.model);
    assert_eq!(memory.provenance.session_id, reparsed.provenance.session_id);
    assert_eq!(memory.provenance.reason, reparsed.provenance.reason);
    assert_eq!(memory.supersedes, reparsed.supersedes);
}

#[test]
fn test_v2_roundtrip_multiline_content() {
    let writer = V2Writer;
    let parser = V2Parser;
    let mut memory = sample_memory();
    memory.content =
        "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here.".to_string();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();

    assert!(reparsed.content.contains("First paragraph"));
    assert!(reparsed.content.contains("Second paragraph"));
    assert!(reparsed.content.contains("Third paragraph"));
    assert!(reparsed.content.contains("\n\n"));
}

#[test]
fn test_v2_roundtrip_empty_content() {
    let writer = V2Writer;
    let parser = V2Parser;
    let mut memory = sample_memory();
    memory.content = String::new();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();
    assert_eq!(reparsed.content, "");
}

#[test]
fn test_v2_personal_visibility_roundtrip() {
    let writer = V2Writer;
    let parser = V2Parser;
    let mut memory = sample_memory();
    memory.visibility = Visibility::Personal;

    let written = writer.write(&memory).unwrap();
    assert!(written.contains("**Visibility:** personal"));

    let reparsed = parser.parse(&written).unwrap();
    assert_eq!(reparsed.visibility, Visibility::Personal);
}

#[test]
fn test_v2_audience_roundtrip() {
    let writer = V2Writer;
    let parser = V2Parser;

    // None ⇒ no audience line in the hidden block, parses back as None.
    let mut memory = sample_memory();
    assert!(memory.audience.is_none());
    let written = writer.write(&memory).unwrap();
    assert!(!written.contains("audience"));
    assert_eq!(parser.parse(&written).unwrap().audience, None);

    // Some(list) ⇒ survives the round trip.
    memory.audience = Some(vec!["proj-a".to_string(), "group-x".to_string()]);
    let written = writer.write(&memory).unwrap();
    assert_eq!(
        parser.parse(&written).unwrap().audience,
        Some(vec!["proj-a".to_string(), "group-x".to_string()])
    );

    // An empty list normalizes away to None on write (write-path guard).
    memory.audience = Some(vec![]);
    let written = writer.write(&memory).unwrap();
    assert!(!written.contains("audience"));
    assert_eq!(parser.parse(&written).unwrap().audience, None);
}

/// The harvest evidence link survives write→parse, and an empty list writes
/// nothing — which is what makes a 0.7.0 file byte-identical to a pre-0.7.0
/// one for the memories that were never harvested, i.e. most of them.
#[test]
fn test_v2_source_sessions_roundtrip() {
    let writer = V2Writer;
    let parser = V2Parser;

    let mut memory = sample_memory();
    assert!(memory.source_sessions.is_empty());
    let written = writer.write(&memory).unwrap();
    assert!(!written.contains("source_sessions"));
    assert!(parser.parse(&written).unwrap().source_sessions.is_empty());

    memory.source_sessions = vec!["sess-a".to_string(), "sess-b".to_string()];
    let written = writer.write(&memory).unwrap();
    assert!(written.contains("source_sessions"));
    assert_eq!(
        parser.parse(&written).unwrap().source_sessions,
        vec!["sess-a".to_string(), "sess-b".to_string()]
    );
}

/// A file written before the field existed parses with no citations rather
/// than failing — the backward-compat half of the 0.7.0 migration, on the
/// authoritative source that migration rebuilds the table from.
#[test]
fn test_v2_file_without_source_sessions_parses_as_uncited() {
    let content = r#"---
version: 2
id: pre-0-7-0
type: decision
status: Active
---

# A memory from before the column existed

## Content

body

<!-- engramdb
visibility: Shared
accessed_at: "2026-01-15T10:00:00Z"
-->
"#;
    let memory = V2Parser.parse(content).unwrap();
    assert_eq!(memory.id, "pre-0-7-0");
    assert!(memory.source_sessions.is_empty());
}

/// A hand-edited (or cloned-in) file cannot smuggle a path through the
/// citation list: the value is later joined into a transcript path by the pin
/// lookup, so it is filtered on read exactly as the ledger filters its keys.
#[test]
fn test_v2_source_sessions_drops_path_shaped_ids() {
    let mut memory = sample_memory();
    memory.source_sessions = vec![
        "../../etc/passwd".to_string(),
        "/abs".to_string(),
        "good-id".to_string(),
    ];
    let written = V2Writer.write(&memory).unwrap();
    assert_eq!(
        V2Parser.parse(&written).unwrap().source_sessions,
        vec!["good-id".to_string()]
    );
}

/// A handoff's fields survive write→parse, unknown keys in its `handoff`
/// block included, and a memory that is not a handoff writes none of them.
#[test]
fn test_v2_handoff_fields_roundtrip() {
    let plain = sample_memory();
    let written = V2Writer.write(&plain).unwrap();
    for key in [
        "handoff",
        "predecessors",
        "successors",
        "loaded_by_sessions",
        "closed_at",
        "closed_reason",
    ] {
        assert!(!written.contains(key), "{key} written for a plain memory");
    }

    let mut memory = sample_memory();
    memory.type_ = MemoryType::Handoff;
    memory.epistemic = MemoryType::Handoff.default_epistemic();
    let mut meta = engram_types::HandoffMeta::new("fuzzy-sleeping-peach", "agent");
    meta.branch = Some("feature/x".into());
    meta.head = Some("abc123".into());
    meta.commits_since_base = Some(3);
    meta.session_id = Some("sess-1".into());
    meta.extra
        .insert("from_a_newer_binary".into(), serde_json::json!("kept"));
    memory.handoff = Some(meta);
    memory.predecessors = vec!["pred-1".into(), "../evil".into()];
    memory.successors = vec!["succ-1".into()];
    memory.loaded_by_sessions = vec!["sess-2".into(), "/abs".into()];
    memory.closed_at = Some(memory.created_at);
    memory.closed_reason = Some("finished".into());

    let written = V2Writer.write(&memory).unwrap();
    let back = V2Parser.parse(&written).unwrap();
    assert_eq!(back.type_, MemoryType::Handoff);
    assert_eq!(back.handoff, memory.handoff);
    // Path-hostile ids and session ids are dropped on read.
    assert_eq!(back.predecessors, vec!["pred-1".to_string()]);
    assert_eq!(back.successors, vec!["succ-1".to_string()]);
    assert_eq!(back.loaded_by_sessions, vec!["sess-2".to_string()]);
    assert_eq!(back.closed_at, memory.closed_at);
    assert_eq!(back.closed_reason.as_deref(), Some("finished"));
    // A fixed point once the hostile values are gone.
    assert_eq!(
        V2Writer.write(&back).unwrap(),
        V2Writer
            .write(&V2Parser.parse(&V2Writer.write(&back).unwrap()).unwrap())
            .unwrap()
    );
}

// ===========================================================================
// Migration path: V1 → V2
// ===========================================================================

#[test]
fn test_migration_v1_to_v2_basic() {
    let v1_content = sample_v1_content();

    // Detect as legacy
    assert_eq!(detect_format_version(v1_content), None);

    // Parse with V1
    let parser = V1Parser;
    let memory = parser.parse(v1_content).unwrap();

    // Write with V2
    let writer = V2Writer;
    let v2_content = writer.write(&memory).unwrap();

    // Detect as v2
    assert_eq!(detect_format_version(&v2_content), Some(2));

    // Parse with V2 and verify fields
    let v2_parser = V2Parser;
    let reparsed = v2_parser.parse(&v2_content).unwrap();
    assert_eq!(reparsed.id, "test-123");
    assert_eq!(reparsed.type_, MemoryType::Hazard);
    assert_eq!(reparsed.summary, "Test memory");
    assert_eq!(reparsed.content, "This is the content.");
    assert_eq!(reparsed.details.as_deref(), Some("These are the details."));
    assert_eq!(reparsed.criticality, 0.5);
    assert_eq!(reparsed.confidence, 0.8);
    assert_eq!(reparsed.status, Status::Active);
}

#[test]
fn test_migration_v1_to_v2_full_fields() {
    let v1_content = sample_v1_full_content();

    // Parse V1
    let memory = V1Parser.parse(v1_content).unwrap();
    assert_eq!(memory.id, "migrate-me");
    assert_eq!(memory.physical, vec!["src/**"]);
    assert_eq!(memory.logical, vec!["code.style"]);
    assert_eq!(memory.tags, vec!["naming"]);

    // Write V2
    let v2_content = V2Writer.write(&memory).unwrap();
    assert_eq!(detect_format_version(&v2_content), Some(2));

    // Parse V2 and verify all fields survived
    let reparsed = V2Parser.parse(&v2_content).unwrap();
    assert_eq!(reparsed.id, "migrate-me");
    assert_eq!(reparsed.summary, "Use snake_case");
    assert_eq!(
        reparsed.content,
        "Always use snake_case for function names."
    );
    assert_eq!(reparsed.criticality, 0.7);
    assert_eq!(reparsed.confidence, 0.9);
    assert_eq!(reparsed.physical, vec!["src/**"]);
    assert_eq!(reparsed.logical, vec!["code.style"]);
    assert_eq!(reparsed.tags, vec!["naming"]);
    assert_eq!(reparsed.provenance.source, ProvenanceSource::Human);
}

#[test]
fn test_migration_v1_to_v2_via_dispatch() {
    // This simulates how the migrate command works:
    // detect version → get parser → parse → write with latest writer
    let v1_content = sample_v1_content();

    let version = detect_format_version(v1_content);
    assert_eq!(version, None);

    let parser = parser_for_version(version);
    let memory = parser.parse(v1_content).unwrap();

    let writer = latest_writer();
    let v2_content = writer.write(&memory).unwrap();

    assert_eq!(
        detect_format_version(&v2_content),
        Some(CURRENT_FORMAT_VERSION)
    );

    // Verify the migrated content can be parsed by auto-detection
    let reparsed = parse_memory_file(&v2_content).unwrap();
    assert_eq!(reparsed.id, "test-123");
    assert_eq!(reparsed.content, "This is the content.");
}

// ===========================================================================
// Migration path: V2 → V2 (idempotent)
// ===========================================================================

#[test]
fn test_migration_v2_to_v2_idempotent() {
    let writer = V2Writer;
    let parser = V2Parser;
    let memory = full_memory();

    let v2_first = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&v2_first).unwrap();
    let v2_second = writer.write(&reparsed).unwrap();

    // Content should be identical (idempotent)
    assert_eq!(v2_first, v2_second);
}

// ===========================================================================
// Auto-detection dispatch (parse_memory_file)
// ===========================================================================

#[test]
fn test_parse_memory_file_auto_detects_v1() {
    let memory = parse_memory_file(sample_v1_content()).unwrap();
    assert_eq!(memory.id, "test-123");
    assert_eq!(memory.content, "This is the content.");
}

#[test]
fn test_parse_memory_file_auto_detects_v2() {
    let original = full_memory();
    let v2_content = V2Writer.write(&original).unwrap();

    let memory = parse_memory_file(&v2_content).unwrap();
    assert_eq!(memory.id, "test-full");
    assert_eq!(memory.content, "Content here.");
    assert_eq!(memory.visibility, Visibility::Personal);
}

#[test]
fn test_parse_memory_file_missing_frontmatter() {
    let result = parse_memory_file("");
    assert!(result.is_err());

    let result = parse_memory_file("no frontmatter here");
    assert!(result.is_err());
}

#[test]
fn test_parse_memory_file_empty_input() {
    let result = parse_memory_file("");
    assert!(result.is_err());
    match result {
        Err(crate::error::StorageError::InvalidFormat(msg)) => {
            assert!(msg.contains("Missing frontmatter"));
        }
        _ => panic!("Expected InvalidFormat error for empty input"),
    }
}

#[test]
fn test_parse_memory_file_malformed_yaml_does_not_panic() {
    // Regression (found by `cargo fuzz run memory_file`): this input panicked
    // inside the old serde_yml/libyml scanner ("String join would overflow
    // memory bounds"), which aborts the process under panic=abort. Whatever
    // the YAML backend (serde_yaml_ng, now serde-saphyr), it must surface as
    // an error, never a panic.
    let content = std::str::from_utf8(b"---d\t\t\t\t\t\t\t\t\t\t\t\t\t\t  @---").unwrap();
    assert!(parse_memory_file(content).is_err());
}

// ===========================================================================
// write_memory_file convenience function
// ===========================================================================

#[test]
fn test_write_memory_file_uses_latest() {
    let memory = sample_memory();
    let output = write_memory_file(&memory).unwrap();
    assert_eq!(detect_format_version(&output), Some(CURRENT_FORMAT_VERSION));
}

// ===========================================================================
// Helper function tests
// ===========================================================================

#[test]
fn test_parse_score_field() {
    assert_eq!(
        parse_score_field("**Criticality:** 0.95 | **Confidence:** 1.0", "Criticality"),
        Some(0.95)
    );
    assert_eq!(
        parse_score_field("**Criticality:** 0.95 | **Confidence:** 1.0", "Confidence"),
        Some(1.0)
    );
    assert_eq!(parse_score_field("no scores here", "Criticality"), None);
}

#[test]
fn test_parse_list_field() {
    let text = "- **Files:** `src/db/**`, `src/lib.rs`\n- **Tags:** database, transactions";
    assert_eq!(
        parse_list_field(text, "Files"),
        vec!["src/db/**", "src/lib.rs"]
    );
    assert_eq!(
        parse_list_field(text, "Tags"),
        vec!["database", "transactions"]
    );
    assert!(parse_list_field(text, "Logical").is_empty());
}

// ===========================================================================
// Human-readable output verification
// ===========================================================================

#[test]
fn test_v2_output_format_readable() {
    let memory = Memory {
        id: "0195a3b7-8c4d-7e2f-a1b3-9d4e5f6a7b8c".to_string(),
        type_: MemoryType::Hazard,
        epistemic: MemoryType::Hazard.default_epistemic(),
        valid_while: None,
        valid_from: None,
        invalidated_at: None,
        superseded_by: None,
        summary: "Never call sync() outside a transaction".to_string(),
        title: None,
        content: "The sync() method acquires a write lock.".to_string(),
        details: Some("Incident on 2026-01-14.".to_string()),
        physical: vec!["src/db/**".to_string()],
        logical: vec!["infrastructure.database".to_string()],
        tags: vec![
            "database".to_string(),
            "transactions".to_string(),
            "deadlock".to_string(),
        ],
        criticality: 0.95,
        decay: Some(Decay::none_with_floor(0.5)),
        provenance: Provenance::human().with_reason("Post-incident review of INC-2026-003"),
        confidence: 1.0,
        supersedes: vec![],
        status: Status::Active,
        visibility: Visibility::Shared,
        audience: None,
        source_sessions: vec![],
        challenges: vec![],
        links: vec![],
        verified_at: None,
        created_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        updated_at: "2026-01-15T10:00:00Z".parse().unwrap(),
        accessed_at: "2026-02-08T14:30:00Z".parse().unwrap(),
        expires_at: None,
        handoff: None,
        predecessors: vec![],
        successors: vec![],
        loaded_by_sessions: vec![],
        closed_at: None,
        closed_reason: None,
    };

    let written = V2Writer.write(&memory).unwrap();

    assert!(written.contains("# Never call sync() outside a transaction"));
    assert!(written.contains("- **Criticality:** 0.95"));
    assert!(written.contains("- **Confidence:** 1"));
    assert!(written.contains("## Content"));
    assert!(written.contains("## Details"));
    assert!(written.contains("## Scope"));
    assert!(written.contains("- **Files:** `src/db/**`"));
    assert!(written.contains("- **Tags:** `database`, `transactions`, `deadlock`"));
    assert!(written.contains("## Provenance"));
    assert!(written.contains("- **Source:** human"));
    assert!(written.contains("- **Reason:** Post-incident review of INC-2026-003"));
    assert!(written.contains("<!-- engramdb"));

    // Verify no ugly YAML dump
    assert!(!written.contains("content: \"\""));
    assert!(!written.contains("supersedes: []"));
}

// ===========================================================================
// Cross-format migration: write V1, migrate to V2, verify identical data
// ===========================================================================

#[test]
fn test_cross_format_full_migration_cycle() {
    let original = full_memory();

    // Write as V1
    let v1_content = V1Writer.write(&original).unwrap();
    assert_eq!(detect_format_version(&v1_content), None);

    // Parse V1
    let from_v1 = V1Parser.parse(&v1_content).unwrap();

    // Write as V2
    let v2_content = V2Writer.write(&from_v1).unwrap();
    assert_eq!(detect_format_version(&v2_content), Some(2));

    // Parse V2
    let from_v2 = V2Parser.parse(&v2_content).unwrap();

    // Core fields must match
    assert_eq!(original.id, from_v2.id);
    assert_eq!(original.type_, from_v2.type_);
    assert_eq!(original.summary, from_v2.summary);
    assert_eq!(original.content, from_v2.content);
    assert_eq!(original.details, from_v2.details);
    assert_eq!(original.physical, from_v2.physical);
    assert_eq!(original.logical, from_v2.logical);
    assert_eq!(original.tags, from_v2.tags);
    assert_eq!(original.criticality, from_v2.criticality);
    assert_eq!(original.confidence, from_v2.confidence);
    assert_eq!(original.status, from_v2.status);
    assert_eq!(original.visibility, from_v2.visibility);
    assert_eq!(original.provenance.source, from_v2.provenance.source);
    assert_eq!(original.provenance.agent_id, from_v2.provenance.agent_id);
    assert_eq!(original.provenance.model, from_v2.provenance.model);
    assert_eq!(
        original.provenance.session_id,
        from_v2.provenance.session_id
    );
    assert_eq!(original.provenance.reason, from_v2.provenance.reason);
    assert_eq!(original.supersedes, from_v2.supersedes);
}

// ===========================================================================
// Migration rollback: V1 → V2 → V1 roundtrip
// ===========================================================================

#[test]
fn test_migration_v1_to_v2_rollback_to_v1() {
    let original = full_memory();

    // Step 1: Write original as V1
    let v1_original = V1Writer.write(&original).unwrap();
    assert_eq!(detect_format_version(&v1_original), None);

    // Step 2: Migrate V1 → V2 (simulate `engramdb migrate`)
    let from_v1 = V1Parser.parse(&v1_original).unwrap();
    let v2_content = V2Writer.write(&from_v1).unwrap();
    assert_eq!(detect_format_version(&v2_content), Some(2));

    // Step 3: Rollback V2 → V1 (simulate `engramdb rollback --target-version 1`)
    let from_v2 = V2Parser.parse(&v2_content).unwrap();
    let v1_rolled_back = V1Writer.write(&from_v2).unwrap();
    assert_eq!(detect_format_version(&v1_rolled_back), None);

    // Step 4: Parse the rolled-back V1 and verify all fields match the original
    let final_memory = V1Parser.parse(&v1_rolled_back).unwrap();

    assert_eq!(original.id, final_memory.id);
    assert_eq!(original.type_, final_memory.type_);
    assert_eq!(original.summary, final_memory.summary);
    assert_eq!(original.content, final_memory.content);
    assert_eq!(original.details, final_memory.details);
    assert_eq!(original.physical, final_memory.physical);
    assert_eq!(original.logical, final_memory.logical);
    assert_eq!(original.tags, final_memory.tags);
    assert_eq!(original.criticality, final_memory.criticality);
    assert_eq!(original.confidence, final_memory.confidence);
    assert_eq!(original.status, final_memory.status);
    assert_eq!(original.visibility, final_memory.visibility);
    assert_eq!(original.provenance.source, final_memory.provenance.source);
    assert_eq!(
        original.provenance.agent_id,
        final_memory.provenance.agent_id
    );
    assert_eq!(original.provenance.model, final_memory.provenance.model);
    assert_eq!(
        original.provenance.session_id,
        final_memory.provenance.session_id
    );
    assert_eq!(original.provenance.reason, final_memory.provenance.reason);
    assert_eq!(original.supersedes, final_memory.supersedes);
}

#[test]
fn test_migration_v1_to_v2_rollback_to_v1_basic() {
    // Use the sample V1 content string (not generated by V1Writer)
    let v1_content = sample_v1_content();

    // Migrate to V2
    let memory = V1Parser.parse(v1_content).unwrap();
    let v2_content = V2Writer.write(&memory).unwrap();

    // Rollback to V1
    let from_v2 = V2Parser.parse(&v2_content).unwrap();
    let v1_rolled_back = V1Writer.write(&from_v2).unwrap();

    // Verify fields survived the full cycle
    let final_memory = V1Parser.parse(&v1_rolled_back).unwrap();
    assert_eq!(final_memory.id, "test-123");
    assert_eq!(final_memory.type_, MemoryType::Hazard);
    assert_eq!(final_memory.summary, "Test memory");
    assert_eq!(final_memory.content, "This is the content.");
    assert_eq!(
        final_memory.details.as_deref(),
        Some("These are the details.")
    );
    assert_eq!(final_memory.criticality, 0.5);
    assert_eq!(final_memory.confidence, 0.8);
    assert_eq!(final_memory.status, Status::Active);
    assert_eq!(final_memory.visibility, Visibility::Shared);
}

#[test]
fn test_rollback_via_writer_for_version() {
    // Simulate rollback using the dispatch API
    let original = full_memory();

    // Migrate forward
    let v2_content = latest_writer().write(&original).unwrap();
    assert_eq!(detect_format_version(&v2_content), Some(2));

    // Rollback using writer_for_version
    let memory = parse_memory_file(&v2_content).unwrap();
    let v1_writer = writer_for_version(None); // target: V1
    let v1_content = v1_writer.write(&memory).unwrap();
    assert_eq!(detect_format_version(&v1_content), None);

    // Verify data integrity
    let final_memory = parse_memory_file(&v1_content).unwrap();
    assert_eq!(original.id, final_memory.id);
    assert_eq!(original.content, final_memory.content);
    assert_eq!(original.summary, final_memory.summary);
    assert_eq!(original.physical, final_memory.physical);
}

// ===========================================================================
// Title support tests
// ===========================================================================

#[test]
fn test_v2_roundtrip_with_title() {
    let mut memory = sample_memory();
    memory.title = Some("Database Decision".to_string());

    let written = V2Writer.write(&memory).unwrap();
    assert!(written.contains("title: Database Decision"));

    let reparsed = V2Parser.parse(&written).unwrap();
    assert_eq!(reparsed.title, Some("Database Decision".to_string()));
    assert_eq!(reparsed.summary, "Test memory");
}

#[test]
fn test_v2_roundtrip_without_title() {
    let memory = sample_memory();
    assert_eq!(memory.title, None);

    let written = V2Writer.write(&memory).unwrap();
    assert!(!written.contains("title:"));

    let reparsed = V2Parser.parse(&written).unwrap();
    assert_eq!(reparsed.title, None);
}

#[test]
fn test_v2_empty_summary_does_not_acquire_title() {
    // A titled memory with an empty summary must keep it empty across a
    // round trip. The writer emits a bare `**Summary:**` line, which the
    // reader must read back as an empty summary rather than "absent" — an
    // absent summary falls back to the H1, and for a titled memory the H1
    // *is* the title, so the title would silently become the summary.
    // Found by the `memory_file_roundtrip` fuzz target (#62).
    let mut memory = sample_memory();
    memory.title = Some("Ingest Pipeline Decision".to_string());
    memory.summary = String::new();

    let written = V2Writer.write(&memory).unwrap();
    let reparsed = V2Parser.parse(&written).unwrap();

    assert_eq!(reparsed.summary, "", "empty summary must stay empty");
    assert_eq!(reparsed.title, memory.title);

    // ...and the write must therefore be a fixed point, which is what the
    // fuzzer actually asserts.
    let rewritten = V2Writer.write(&reparsed).unwrap();
    assert_eq!(written, rewritten, "write must be idempotent");
}

#[test]
fn test_v2_titled_memory_without_h1_keeps_summary_empty() {
    // The reduced form of the #62 crash input: a titled file whose body has
    // no unindented H1 (here, an indented one). The first parse finds no H1,
    // so the summary is empty; the write then emits an H1 from the title, and
    // a fallback-to-H1 reader would resolve the second parse to the title.
    let input = "---\nversion: 2\nid: no-h1-1\ntype: hazard\nstatus: Active\n\
                 title: Ingest Pipeline Decision\n---\n\n      # Indented, not a heading\n";

    let parsed = parse_memory_file(input).unwrap();
    assert_eq!(parsed.summary, "");

    let written = write_memory_file(&parsed).unwrap();
    let reparsed = parse_memory_file(&written).unwrap();
    assert_eq!(
        reparsed.summary, "",
        "summary must not acquire the title on re-parse"
    );

    let rewritten = write_memory_file(&reparsed).unwrap();
    assert_eq!(written, rewritten, "write must be idempotent");
}

#[test]
fn test_v2_untitled_memory_still_reads_summary_from_h1() {
    // The guard against the above must not break the untitled case, where the
    // H1 legitimately *is* the summary (see the format doc-comment).
    let mut memory = sample_memory();
    memory.title = None;
    memory.summary = "A summary that lives in the H1".to_string();

    let written = V2Writer.write(&memory).unwrap();
    assert!(written.contains("# A summary that lives in the H1"));

    let reparsed = V2Parser.parse(&written).unwrap();
    assert_eq!(reparsed.summary, "A summary that lives in the H1");
    assert_eq!(reparsed.title, None);
}

#[test]
fn test_v2_content_keeps_repeated_carriage_returns() {
    // `str::lines()` strips ONE trailing `\r` per line (its CRLF handling), so
    // rebuilding a section from `lines()` silently dropped one `\r` from any
    // line ending in several — losing one more on every save. Found by the
    // `memory_file_roundtrip` fuzz target after the empty-summary fix (#62)
    // stopped masking it.
    let mut memory = sample_memory();
    memory.content = "row\r\r\r\r\nnext".to_string();

    let written = V2Writer.write(&memory).unwrap();
    let reparsed = V2Parser.parse(&written).unwrap();

    assert_eq!(
        reparsed.content, "row\r\r\r\r\nnext",
        "every carriage return must survive the round trip"
    );

    // ...so the write is a fixed point, which is what the fuzzer asserts.
    let rewritten = V2Writer.write(&reparsed).unwrap();
    assert_eq!(written, rewritten, "write must be idempotent");
}

#[test]
fn test_v2_crlf_line_endings_still_normalize() {
    // The guard above must not resurrect the `\r` that CRLF files legitimately
    // carry: a plain CRLF body still parses to LF-only content.
    let input = "---\nversion: 2\nid: crlf-1\ntype: hazard\nstatus: Active\n---\n\r\n\
                 # Heading\r\n\r\n## Content\r\n\r\nfirst\r\nsecond\r\n";

    let parsed = parse_memory_file(input).unwrap();
    assert!(
        !parsed.content.contains('\r'),
        "a normal CRLF file must normalize to LF, got {:?}",
        parsed.content
    );

    let written = write_memory_file(&parsed).unwrap();
    let rewritten = write_memory_file(&parse_memory_file(&written).unwrap()).unwrap();
    assert_eq!(written, rewritten, "write must be idempotent");
}

#[test]
fn test_v1_roundtrip_with_title() {
    let mut memory = sample_memory();
    memory.title = Some("My Title".to_string());

    let written = V1Writer.write(&memory).unwrap();
    assert!(written.contains("# My Title"));

    let reparsed = V1Parser.parse(&written).unwrap();
    assert_eq!(reparsed.title, Some("My Title".to_string()));
}

#[test]
fn test_v1_roundtrip_without_title() {
    let memory = sample_memory();
    let written = V1Writer.write(&memory).unwrap();
    assert!(!written.contains("\n# "));

    let reparsed = V1Parser.parse(&written).unwrap();
    assert_eq!(reparsed.title, None);
}

#[test]
fn test_title_survives_v1_to_v2_migration() {
    let mut memory = sample_memory();
    memory.title = Some("Important Title".to_string());

    // Write as V1
    let v1_content = V1Writer.write(&memory).unwrap();
    // Parse V1 → migrate to V2
    let from_v1 = V1Parser.parse(&v1_content).unwrap();
    let v2_content = V2Writer.write(&from_v1).unwrap();
    // Parse V2
    let final_memory = V2Parser.parse(&v2_content).unwrap();

    assert_eq!(final_memory.title, Some("Important Title".to_string()));
}

#[test]
fn test_title_survives_v2_to_v1_rollback() {
    let mut memory = sample_memory();
    memory.title = Some("Important Title".to_string());

    // Write as V2
    let v2_content = V2Writer.write(&memory).unwrap();
    // Parse V2 → rollback to V1
    let from_v2 = V2Parser.parse(&v2_content).unwrap();
    let v1_content = V1Writer.write(&from_v2).unwrap();
    // Parse V1
    let final_memory = V1Parser.parse(&v1_content).unwrap();

    assert_eq!(final_memory.title, Some("Important Title".to_string()));
}

#[test]
fn test_full_memory_title_roundtrip_v1_v2_v1() {
    let original = full_memory();
    assert_eq!(original.title, Some("Full Field Test Title".to_string()));

    // V1 → V2 → V1
    let v1 = V1Writer.write(&original).unwrap();
    let from_v1 = V1Parser.parse(&v1).unwrap();
    let v2 = V2Writer.write(&from_v1).unwrap();
    let from_v2 = V2Parser.parse(&v2).unwrap();
    let v1_back = V1Writer.write(&from_v2).unwrap();
    let final_memory = V1Parser.parse(&v1_back).unwrap();

    assert_eq!(final_memory.title, original.title);
}

// ===========================================================================
// Filename helper tests
// ===========================================================================

#[test]
fn test_slugify_basic() {
    assert_eq!(slugify("Use Snake Case"), "use-snake-case");
    assert_eq!(slugify("Hello, World!"), "hello-world");
    assert_eq!(slugify("  spaces  "), "spaces");
    assert_eq!(slugify("MixedCase_And-Stuff"), "mixedcase-and-stuff");
}

#[test]
fn test_slugify_truncation() {
    let long = "a".repeat(60);
    let slug = slugify(&long);
    assert!(slug.len() <= 50);
}

#[test]
fn test_slugify_truncation_at_word_boundary() {
    let title = "this is a title that is quite long and should be truncated at a word boundary";
    let slug = slugify(title);
    assert!(slug.len() <= 50);
    assert!(!slug.ends_with('-'));
}

/// Memory files can arrive with a cloned repo, so a frontmatter `id`
/// containing path separators or dot-dot must be rejected at parse time —
/// it would otherwise flow into `memory_filename` and compose a path
/// outside `.engramdb/memories/` on the next write.
#[test]
fn test_parse_rejects_path_hostile_ids() {
    let mem = Memory::new(MemoryType::Decision, "S", "C", Provenance::human());
    let good = write_memory_file(&mem).unwrap();
    assert!(parse_memory_file(&good).is_ok());

    for bad_id in ["../../../etc/x", "a/b", "a\\b", "", "x\u{0}y"] {
        let doctored = good.replace(&mem.id, bad_id);
        // Empty-string replace is a no-op; craft that case directly.
        let content = if bad_id.is_empty() {
            good.replace(&format!("id: {}", mem.id), "id: \"\"")
        } else {
            doctored
        };
        let result = parse_memory_file(&content);
        assert!(
            result.is_err(),
            "id {bad_id:?} must be rejected at parse time"
        );
    }
}

/// Regression: multibyte titles must not panic the truncation slice.
/// `is_alphanumeric()` keeps CJK/accented chars, so a long non-ASCII title
/// used to hit `&trimmed[..50]` at a non-char boundary and panic — reachable
/// from every create/update via `memory_filename`.
#[test]
fn test_slugify_multibyte_truncation_no_panic() {
    // 20 CJK chars = 60 bytes, no hyphens: byte 50 is mid-character.
    let cjk = "\u{5B58}".repeat(20); // 存
    let slug = slugify(&cjk);
    assert!(slug.len() <= 50);
    assert!(!slug.is_empty());

    // Mixed multibyte + separators still truncates on a boundary.
    let mixed = "caf\u{E9} ".repeat(12); // "café " x12 = 72 bytes
    let slug = slugify(&mixed);
    assert!(slug.len() <= 50);
    assert!(!slug.ends_with('-'));

    // Exhaustive-ish sweep around the boundary: 2- and 3-byte chars at
    // every length near 50 bytes must never panic.
    for n in 10..30 {
        let _ = slugify(&"\u{E9}".repeat(n)); // é (2 bytes)
        let _ = slugify(&"\u{4E2D}".repeat(n)); // 中 (3 bytes)
    }
}

#[test]
fn test_slugify_empty() {
    assert_eq!(slugify(""), "");
    assert_eq!(slugify("---"), "");
    assert_eq!(slugify("!!!"), "");
}

#[test]
fn test_memory_filename_with_title() {
    let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
    memory.title = Some("Use Snake Case".to_string());
    let filename = memory_filename(&memory);
    assert!(filename.starts_with("use-snake-case_"));
    assert!(filename.ends_with(".md"));
    assert!(filename.contains(&memory.id));
}

#[test]
fn test_memory_filename_without_title() {
    let memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
    let filename = memory_filename(&memory);
    assert_eq!(filename, format!("{}.md", memory.id));
}

#[test]
fn test_memory_filename_with_empty_slug_title() {
    let mut memory = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
    memory.title = Some("---".to_string());
    let filename = memory_filename(&memory);
    assert_eq!(filename, format!("{}.md", memory.id));
}

#[test]
fn test_extract_id_from_stem_new_format() {
    let stem = "use-snake-case_019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8";
    assert_eq!(
        extract_id_from_stem(stem),
        "019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8"
    );
}

#[test]
fn test_extract_id_from_stem_old_format() {
    let stem = "019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8";
    assert_eq!(
        extract_id_from_stem(stem),
        "019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8"
    );
}

#[test]
fn test_stem_matches_id_prefix_new_format() {
    let stem = "use-snake-case_019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8";
    assert!(stem_matches_id_prefix(stem, "019f0d3e"));
    assert!(stem_matches_id_prefix(
        stem,
        "019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8"
    ));
    assert!(!stem_matches_id_prefix(stem, "aaaa"));
}

#[test]
fn test_stem_matches_id_prefix_old_format() {
    let stem = "019f0d3e-7660-788a-b1d0-c4e0f5a6b7c8";
    assert!(stem_matches_id_prefix(stem, "019f0d3e"));
    assert!(!stem_matches_id_prefix(stem, "use-snake"));
}

#[test]
fn test_parse_v1_without_title_backward_compat() {
    // Old V1 file without title field should parse with title = None
    let memory = parse_memory_file(sample_v1_content()).unwrap();
    assert_eq!(memory.title, None);
    assert_eq!(memory.content, "This is the content.");
}

// ===========================================================================
// Adversarial round-trip: content that looks like the format's own structure
// ===========================================================================

/// Assert that writing `memory` and re-parsing it preserves every field that
/// the V2 format round-trips, and that a second write is byte-identical
/// (the fuzz targets' fixed-point property).
fn assert_v2_roundtrip_exact(memory: &Memory) {
    let written = write_memory_file(memory).unwrap();
    let reparsed = parse_memory_file(&written).unwrap();

    assert_eq!(memory.id, reparsed.id);
    assert_eq!(memory.type_, reparsed.type_);
    assert_eq!(memory.title, reparsed.title);
    assert_eq!(memory.summary, reparsed.summary);
    assert_eq!(memory.content, reparsed.content, "content must round-trip");
    assert_eq!(memory.details, reparsed.details, "details must round-trip");
    assert_eq!(memory.physical, reparsed.physical);
    assert_eq!(memory.logical, reparsed.logical);
    assert_eq!(memory.tags, reparsed.tags);
    assert_eq!(memory.criticality, reparsed.criticality);
    assert_eq!(memory.confidence, reparsed.confidence);
    assert_eq!(memory.status, reparsed.status);
    assert_eq!(memory.visibility, reparsed.visibility);
    assert_eq!(memory.provenance.source, reparsed.provenance.source);
    assert_eq!(memory.provenance.reason, reparsed.provenance.reason);
    assert_eq!(memory.supersedes, reparsed.supersedes);
    assert_eq!(memory.created_at, reparsed.created_at);
    assert_eq!(memory.updated_at, reparsed.updated_at);
    assert_eq!(memory.accessed_at, reparsed.accessed_at);

    let rewritten = write_memory_file(&reparsed).unwrap();
    assert_eq!(written, rewritten, "write must be a fixed point");
}

#[test]
fn test_v2_roundtrip_content_with_structural_markdown() {
    let mut memory = sample_memory();
    memory.content = [
        "Intro line.",
        "# fake h1 that must stay in content",
        "## Scope",
        "- **Criticality:** 0.99",
        "- **Visibility:** personal",
        "## Content",
        "nested fake content section",
        "## Provenance",
        "- **Source:** agent",
        "<!-- engramdb",
        "visibility: personal",
        "-->",
        "<!--",
        "a plain html comment",
        "-->",
        "---",
        "> a blockquote line",
        ">",
        "\\## already-escaped-looking line",
        "\\\\## doubly-escaped-looking line",
        "\\not an escape",
        "tail line.",
    ]
    .join("\n");

    assert_v2_roundtrip_exact(&memory);

    // The adversarial content must not leak into structured fields.
    let reparsed = parse_memory_file(&write_memory_file(&memory).unwrap()).unwrap();
    assert_eq!(reparsed.summary, "Test memory");
    assert_eq!(reparsed.criticality, 0.5);
    assert_eq!(reparsed.visibility, Visibility::Shared);
    assert_eq!(reparsed.provenance.source, ProvenanceSource::Human);
}

#[test]
fn test_v2_roundtrip_details_with_structural_markdown() {
    let mut memory = sample_memory();
    memory.details = Some(
        [
            "## Content",
            "fake content override",
            "# another heading",
            "-->",
            "real detail text",
        ]
        .join("\n"),
    );

    assert_v2_roundtrip_exact(&memory);

    let reparsed = parse_memory_file(&write_memory_file(&memory).unwrap()).unwrap();
    assert_eq!(reparsed.content, "This is the content.");
}

#[test]
fn test_v2_roundtrip_content_with_summary_line() {
    // A `**Summary:** ...` line inside content must not override the real
    // summary (the parser only scans the preamble before the first section).
    let mut memory = sample_memory();
    memory.title = Some("Real Title".to_string());
    memory.content = "**Summary:** fake summary\nreal content".to_string();

    assert_v2_roundtrip_exact(&memory);
}

#[test]
fn test_v2_roundtrip_title_with_dashes_and_quotes() {
    for title in [
        "Weird --- \"quoted\" title",
        "--- starts with dashes",
        "---",
        "ends with dashes ---",
    ] {
        let mut memory = sample_memory();
        memory.title = Some(title.to_string());
        assert_v2_roundtrip_exact(&memory);
    }
}

#[test]
fn test_v2_roundtrip_content_with_dashes_lines() {
    let mut memory = sample_memory();
    memory.content = "before\n---\nafter".to_string();
    assert_v2_roundtrip_exact(&memory);
}

#[test]
fn test_v1_roundtrip_content_with_structural_markdown() {
    let writer = V1Writer;
    let parser = V1Parser;
    let mut memory = sample_memory();
    memory.content = "text\n## Details\nfake details\n# fake h1\nend".to_string();

    let written = writer.write(&memory).unwrap();
    let reparsed = parser.parse(&written).unwrap();
    assert_eq!(memory.content, reparsed.content);
    assert_eq!(memory.details, reparsed.details);
    assert_eq!(reparsed.title, None);
}

#[test]
fn test_split_frontmatter_ignores_inline_dashes() {
    // A line containing (but not being exactly) `---` is not a fence.
    let (frontmatter, body) = super::helpers::split_frontmatter(
        "---\nversion: 2\ntitle: a --- b\n--- not a fence\n---\nbody text\n",
    )
    .unwrap();
    assert!(frontmatter.contains("title: a --- b"));
    assert!(frontmatter.contains("--- not a fence"));
    assert_eq!(body, "body text\n");
}

// ===========================================================================
// Backward compatibility: old (unescaped) files
// ===========================================================================

#[test]
fn test_v2_old_unescaped_file_still_parses() {
    // Hand-built file in the pre-escaping format whose content contains
    // structural-looking lines. It was already mis-parsed by the old code;
    // the requirement here is that it still parses without error and the
    // writer-emitted (first) sections win over the content-embedded ones.
    let old = r#"---
version: 2
id: old-unescaped
type: decision
status: Active
---

# Old summary

## Content

Some text, then a fake section:

## Provenance

- **Source:** agent

## Scope

- **Criticality:** 0.7
- **Confidence:** 0.9

## Provenance

- **Source:** human
- **Created:** 2026-01-15T10:00:00Z
- **Updated:** 2026-01-15T10:00:00Z

<!-- engramdb
visibility: shared
accessed_at: "2026-01-15T10:00:00Z"
-->
"#;
    let memory = parse_memory_file(old).unwrap();
    assert_eq!(memory.id, "old-unescaped");
    assert_eq!(memory.summary, "Old summary");
    assert_eq!(memory.criticality, 0.7);
    assert_eq!(memory.confidence, 0.9);
    // First ## Provenance wins (the fake one embedded in content) — that is
    // the documented first-occurrence rule; new writes escape such lines.
    assert_eq!(memory.provenance.source, ProvenanceSource::Agent);

    // And the file can be rewritten + re-read losslessly from here on.
    let rewritten = write_memory_file(&memory).unwrap();
    let reparsed = parse_memory_file(&rewritten).unwrap();
    assert_eq!(memory.content, reparsed.content);
    assert_eq!(memory.criticality, reparsed.criticality);
}

#[test]
fn test_v2_duplicate_scope_section_first_wins() {
    let file = r#"---
version: 2
id: dup-scope
type: decision
status: Active
---

# Summary

## Content

content text

## Scope

- **Criticality:** 0.7
- **Confidence:** 0.9
- **Tags:** first

## Scope

- **Criticality:** 0.2
- **Confidence:** 0.1
- **Tags:** second

## Provenance

- **Source:** human
"#;
    let memory = parse_memory_file(file).unwrap();
    assert_eq!(memory.criticality, 0.7);
    assert_eq!(memory.confidence, 0.9);
    assert_eq!(memory.tags, vec!["first"]);
}

#[test]
fn test_v2_first_h1_wins_and_later_h1_stays_in_content() {
    let file = r#"---
version: 2
id: h1-test
type: decision
status: Active
---

# Real summary

## Content

before
# not the summary
after

## Scope

- **Criticality:** 0.5
"#;
    let memory = parse_memory_file(file).unwrap();
    assert_eq!(memory.summary, "Real summary");
    // In old files the embedded H1 used to overwrite the summary AND truncate
    // the content; now it stays where it was.
    assert_eq!(memory.content, "before\n# not the summary\nafter");
}

#[test]
fn test_v2_embedded_engramdb_block_last_marker_wins() {
    // Old unescaped file with an engramdb-looking block inside content; the
    // writer's real block at the end of the file must be the one parsed.
    let file = r#"---
version: 2
id: hidden-test
type: decision
status: Active
---

# Summary

## Content

content with an embedded block:
<!-- engramdb
visibility: personal
-->
more content

## Scope

- **Criticality:** 0.5

<!-- engramdb
visibility: shared
accessed_at: "2026-01-15T10:00:00Z"
-->
"#;
    let memory = parse_memory_file(file).unwrap();
    assert_eq!(memory.visibility, Visibility::Shared);
}

// ===========================================================================
// Epistemic fields (schema 0.3.0 era) — file-format behavior
// ===========================================================================

/// Byte-for-byte output of the pre-epistemic V2 writer for `sample_memory()`.
/// Captured on the last commit before the epistemic fields landed. The writer
/// only emits `epistemic` when off-diagonal and validity/window fields when
/// set, so a diagonal memory must keep producing EXACTLY these bytes — this is
/// the no-rewrite-churn guarantee for every existing store.
const GOLDEN_PRE_EPISTEMIC_SAMPLE: &str = r#"---
version: 2
id: test-123
type: hazard
status: Active
---

# Test memory

## Content

This is the content.

## Details

These are the details.

## Scope

- **Files:** `/`
- **Criticality:** 0.5
- **Confidence:** 0.8

## Provenance

- **Source:** human
- **Created:** 2026-01-15T10:00:00+00:00
- **Updated:** 2026-01-15T10:00:00+00:00

<!-- engramdb
visibility: Shared
accessed_at: 2026-01-15T10:00:00Z
decay:
  strategy: none
  floor: 0.5
-->
"#;

/// Same capture for `full_memory()` (title, personal visibility, decay with
/// half-life, supersedes — the busy path through the writer).
///
/// Baseline updated once after merging the #58 writer hardening (tags are
/// now backtick-quoted like Files/Logical, so comma-bearing tags survive
/// the roundtrip); the invariant is unchanged — a diagonal memory emits no
/// epistemic bytes on top of whatever the current pre-epistemic writer
/// produces.
const GOLDEN_PRE_EPISTEMIC_FULL: &str = r#"---
version: 2
id: test-full
type: decision
status: Active
title: Full Field Test Title
---

# Full Field Test Title

**Summary:** Full field test

## Content

Content here.

## Details

Details here.

## Scope

- **Files:** `src/db/**`, `src/lib.rs`
- **Logical:** `infrastructure.database`
- **Tags:** `database`, `transactions`
- **Criticality:** 0.95
- **Confidence:** 1
- **Visibility:** personal

## Provenance

- **Source:** agent
- **Agent:** claude
- **Model:** claude-opus-4-6
- **Session:** sess-123
- **Reason:** Post-incident review
- **Created:** 2026-01-15T10:00:00+00:00
- **Updated:** 2026-01-15T10:00:00+00:00

<!-- engramdb
visibility: Personal
accessed_at: 2026-01-15T10:00:00Z
decay:
  strategy: exponential
  half_life:
  - 1209600
  - 0
  floor: 0.0
supersedes:
- old-id-1
-->
"#;

#[test]
fn test_v2_diagonal_memory_writes_pre_epistemic_bytes() {
    assert_eq!(
        write_memory_file(&sample_memory()).unwrap(),
        GOLDEN_PRE_EPISTEMIC_SAMPLE,
        "diagonal memory must round-trip byte-identically to the pre-epistemic writer"
    );
    assert_eq!(
        write_memory_file(&full_memory()).unwrap(),
        GOLDEN_PRE_EPISTEMIC_FULL,
        "full diagonal memory must round-trip byte-identically to the pre-epistemic writer"
    );
}

#[test]
fn test_v2_off_diagonal_epistemic_roundtrip() {
    use engram_types::Epistemic;

    // Hazard defaults to Fact; declare it an Observation (off-diagonal).
    let mut memory = sample_memory();
    memory.epistemic = Epistemic::Observation;

    let written = write_memory_file(&memory).unwrap();
    assert!(
        written.contains("epistemic: observation"),
        "off-diagonal class must be emitted in frontmatter:\n{written}"
    );

    let parsed = parse_memory_file(&written).unwrap();
    assert_eq!(parsed.epistemic, Epistemic::Observation);
}

#[test]
fn test_v2_parser_defaults_epistemic_from_type() {
    // A file with no `epistemic` key (i.e. every pre-epistemic file)
    // materializes the type-derived default, not the serde default (Fact).
    let file = "---\nversion: 2\nid: epi-default\ntype: debug\nstatus: Active\n---\n\n\
                # S\n\n## Content\n\nc\n";
    let parsed = parse_memory_file(file).unwrap();
    assert_eq!(parsed.epistemic, engram_types::Epistemic::Observation);
}

#[test]
fn test_v2_validity_and_window_fields_roundtrip() {
    use engram_types::{Generality, Validity};

    let mut memory = sample_memory();
    memory.valid_while = Some(Validity {
        premise: Some("while we pin ort rc.12".into()),
        invalidated_by: vec!["Cargo.lock".into()],
        origin_task: Some("epistemic-memory".into()),
        generality: Generality::Task,
        derived_from: vec!["src-1".into()],
    });
    memory.valid_from = Some("2026-01-10T00:00:00Z".parse().unwrap());
    memory.invalidated_at = Some("2026-02-01T00:00:00Z".parse().unwrap());
    memory.superseded_by = Some("succ-1".into());

    let written = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&written).unwrap();
    assert_eq!(parsed.valid_while, memory.valid_while);
    assert_eq!(parsed.valid_from, memory.valid_from);
    assert_eq!(parsed.invalidated_at, memory.invalidated_at);
    assert_eq!(parsed.superseded_by, memory.superseded_by);
}

#[test]
fn test_v2_empty_validity_normalized_to_none() {
    use engram_types::{Generality, Validity};

    // An all-empty Validity must not be persisted (write side)…
    let mut memory = sample_memory();
    memory.valid_while = Some(Validity::default());
    let written = write_memory_file(&memory).unwrap();
    assert!(
        !written.contains("valid_while"),
        "empty Validity must not be written:\n{written}"
    );
    assert_eq!(parse_memory_file(&written).unwrap().valid_while, None);

    // …and a hand-edited file carrying one (generality-only counts as empty)
    // is normalized away on read.
    let mut memory = sample_memory();
    memory.valid_while = Some(Validity {
        generality: Generality::Task,
        ..Default::default()
    });
    let written = write_memory_file(&memory).unwrap();
    assert_eq!(parse_memory_file(&written).unwrap().valid_while, None);
}

#[test]
fn test_v1_epistemic_defaults_from_type_not_serde() {
    // V1 frontmatter without an `epistemic` key: serde's field default is
    // Fact, but the authoritative default is type-derived — Debug must
    // materialize as Observation.
    let v1 = "---\nid: v1-epi\ntype: debug\nsummary: S\ncontent: \"\"\n\
              physical: []\nlogical: []\ncriticality: 0.5\nconfidence: 0.8\n\
              provenance:\n  source: human\nstatus: Active\nvisibility: Shared\n\
              created_at: 2026-01-15T10:00:00Z\nupdated_at: 2026-01-15T10:00:00Z\n\
              accessed_at: 2026-01-15T10:00:00Z\n---\n\n## Content\n\nc\n";
    let parsed = parse_memory_file(v1).unwrap();
    assert_eq!(parsed.epistemic, engram_types::Epistemic::Observation);

    // An explicit key is honored, even when it names the serde default.
    let v1_explicit = v1.replace("type: debug", "type: debug\nepistemic: fact");
    let parsed = parse_memory_file(&v1_explicit).unwrap();
    assert_eq!(parsed.epistemic, engram_types::Epistemic::Fact);
}

// ===========================================================================
// Single-line-field injection & list-item corruption (roundtrip hardening)
// ===========================================================================

/// A physical glob with brace alternation (`{ts,tsx}`) and a tag containing a
/// comma must survive the roundtrip. The parser used to split the field value
/// on every comma, corrupting `src/**/*.{ts,tsx}` into two broken globs — and
/// the first `update` persisted the corruption permanently.
#[test]
fn list_items_with_commas_roundtrip() {
    let mut memory = sample_memory();
    memory.physical = vec!["src/**/*.{ts,tsx}".to_string(), "docs/**".to_string()];
    memory.logical = vec!["auth.oauth".to_string()];
    memory.tags = vec!["a,b".to_string(), "plain".to_string()];

    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();

    assert_eq!(parsed.physical, memory.physical);
    assert_eq!(parsed.logical, memory.logical);
    assert_eq!(parsed.tags, memory.tags);
}

/// Legacy files write tags without backticks — plain comma-split still works.
#[test]
fn legacy_unbackticked_tags_still_parse() {
    let text = "- **Tags:** alpha, beta\n";
    assert_eq!(parse_list_field(text, "Tags"), vec!["alpha", "beta"]);
}

/// A multi-line summary must not be able to inject a fake `## Content`
/// heading that shadows the real content on re-parse (first-occurrence-wins).
/// The writer collapses single-line fields, so the real content survives and
/// the summary comes back newline-free.
#[test]
fn multiline_summary_cannot_shadow_content() {
    let mut memory = sample_memory();
    memory.title = Some("real title".to_string());
    memory.summary = "line1\n## Content\nINJECTED".to_string();
    memory.content = "REAL CONTENT".to_string();

    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();

    assert_eq!(parsed.content, "REAL CONTENT");
    assert_eq!(parsed.summary, "line1 ## Content INJECTED");
}

/// Same class via the H1 path: with no title, the summary becomes the H1
/// heading and must collapse to one line instead of leaking body lines.
#[test]
fn multiline_summary_as_heading_collapses() {
    let mut memory = sample_memory();
    memory.summary = "first\n<!-- engramdb\nvisibility: personal\n-->".to_string();

    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();

    assert_eq!(parsed.content, memory.content);
    assert_eq!(
        parsed.visibility,
        Visibility::Shared,
        "hidden-meta injection"
    );
}

/// A provenance Reason containing a `**Created:** <old date>` marker must not
/// hijack the memory's timestamps on re-parse: field parsing is anchored to
/// line starts, and multi-line values are collapsed by the writer.
#[test]
fn provenance_reason_cannot_hijack_created_at() {
    let mut memory = sample_memory();
    memory.provenance = Provenance {
        source: ProvenanceSource::Agent,
        agent_id: None,
        model: None,
        session_id: None,
        reason: Some("**Created:** 1999-01-01T00:00:00+00:00".to_string()),
    };

    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();

    assert_eq!(parsed.created_at, memory.created_at);
    assert_eq!(
        parsed.provenance.reason.as_deref(),
        Some("**Created:** 1999-01-01T00:00:00+00:00"),
        "the reason text itself must survive"
    );

    // Multi-line variant: the injected line is collapsed into the Reason
    // value instead of becoming its own `- **Created:**` line.
    memory.provenance.reason = Some("why\n- **Created:** 1999-01-01T00:00:00+00:00".to_string());
    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();
    assert_eq!(parsed.created_at, memory.created_at);
}

/// Free-text validity fields live in the hidden `<!-- engramdb -->` YAML
/// block. A premise containing the closing marker (inline or on its own
/// embedded line) must not terminate the block early: the parser only
/// accepts a line that IS exactly `-->`, and YAML block scalars indent their
/// content, so the marker can never land at column 0. Pin it.
#[test]
fn premise_with_comment_terminator_roundtrips() {
    let mut memory = sample_memory();
    memory.valid_while = Some(engram_types::Validity {
        premise: Some("beware --> of arrows\nand a lone\n-->\nline".to_string()),
        invalidated_by: vec!["src/**/*.{ts,tsx}".to_string()],
        ..Default::default()
    });

    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();

    let v = parsed.valid_while.expect("validity must survive");
    assert_eq!(
        v.premise.as_deref(),
        Some("beware --> of arrows\nand a lone\n-->\nline")
    );
    assert_eq!(v.invalidated_by, vec!["src/**/*.{ts,tsx}"]);
    // The rest of the hidden block survives too (an early terminator would
    // have silently reset these to defaults).
    assert_eq!(parsed.visibility, memory.visibility);
    assert_eq!(parsed.decay.is_some(), memory.decay.is_some());
}

/// A V2 file as `serde_yaml_ng` wrote it before the move to serde-saphyr:
/// single-quoted scalars, a `|-` literal block, and unquoted timestamps.
/// Stores written by older binaries are full of these, so they must keep
/// parsing to the same values.
const LEGACY_SERDE_YAML_NG_V2: &str = r#"---
version: 2
id: legacy-quoting
type: decision
status: Active
title: |-
  first line
  second line
---

# first line second line

**Summary:** Legacy quoting

## Content

Body.

## Scope

- **Criticality:** 0.5
- **Confidence:** 0.8

## Provenance

- **Source:** human
- **Created:** 2026-01-15T10:00:00+00:00
- **Updated:** 2026-01-15T10:00:00+00:00

<!-- engramdb
visibility: Shared
accessed_at: 2026-01-15T10:00:00Z
superseded_by: 'true'
supersedes:
- 'a: b'
- ''''
audience:
- '0123'
-->
"#;

#[test]
fn test_v2_parses_legacy_serde_yaml_ng_quoting() {
    let memory = parse_memory_file(LEGACY_SERDE_YAML_NG_V2).unwrap();
    assert_eq!(memory.title.as_deref(), Some("first line\nsecond line"));
    assert_eq!(memory.summary, "Legacy quoting");
    assert_eq!(memory.superseded_by.as_deref(), Some("true"));
    assert_eq!(memory.supersedes, vec!["a: b".to_string(), "'".to_string()]);
    assert_eq!(memory.audience, Some(vec!["0123".to_string()]));
    assert_eq!(
        memory.accessed_at.to_rfc3339(),
        "2026-01-15T10:00:00+00:00",
        "an unquoted timestamp must still parse"
    );
}

/// Strings that YAML would otherwise read as another type, or that carry
/// YAML syntax, must survive write → parse unchanged, and the second write
/// must be byte-identical to the first.
#[test]
fn test_v2_yaml_scalar_edge_cases_round_trip() {
    let edge_cases = [
        "",
        "true",
        "yes",
        "no",
        "on",
        "off",
        "null",
        "~",
        "0",
        "-1",
        "1e3",
        "0x1f",
        ".nan",
        "2026-01-15",
        "12:30",
        "a: b",
        "a #b",
        "- x",
        "[x]",
        "{x}",
        "*a",
        "&a",
        "!t",
        "|",
        ">",
        "'q'",
        "\"dq\"",
        "back\\slash",
        " lead",
        "trail ",
        "multi\nline",
        "-->",
        "<!-- engramdb",
    ];
    for value in edge_cases {
        let mut memory = sample_memory();
        memory.title = Some(value.to_string());
        memory.superseded_by = Some(value.to_string());
        let written = write_memory_file(&memory).unwrap();
        let parsed = parse_memory_file(&written)
            .unwrap_or_else(|e| panic!("{value:?} did not parse back: {e}\n{written}"));
        assert_eq!(parsed.title.as_deref(), Some(value), "title {value:?}");
        assert_eq!(
            parsed.superseded_by.as_deref(),
            Some(value),
            "superseded_by {value:?}"
        );
        assert_eq!(
            write_memory_file(&parsed).unwrap(),
            written,
            "{value:?}: the write is not a fixed point"
        );
    }
}

// ===========================================================================
// Typed edges (schema 0.9.0) and the fail-loudly hidden block
// ===========================================================================

#[test]
fn test_v2_links_roundtrip_including_unknown_values() {
    use engram_types::{Link, LinkKind, LinkOrigin, LinkStatus};
    let mut memory = sample_memory();
    let mut known = Link::new(
        "018f2a1b-3c4d-7e5f-8a9b-000000000001",
        LinkKind::Contradicts,
        LinkOrigin::Nli,
    );
    known.confidence = 0.87;
    known.status = LinkStatus::Proposed;
    known.at = Some("2026-11-02T10:00:00Z".parse().unwrap());
    known.note = Some("NLI: entailment 0.02, contradiction 0.87".into());
    let mut cross = Link::new(
        "018f2a1b-3c4d-7e5f-8a9b-000000000002",
        LinkKind::Supports,
        LinkOrigin::Human,
    );
    cross.store = Some("group:infra".into());
    cross.at = Some("2026-11-02T10:00:00Z".parse().unwrap());
    // A newer binary's values: must survive this binary's rewrite verbatim.
    let mut future = Link::new(
        "018f2a1b-3c4d-7e5f-8a9b-000000000003",
        LinkKind::Other(Box::new("refines".into())),
        LinkOrigin::Other(Box::new("crowd".into())),
    );
    future.status = LinkStatus::Other(Box::new("disputed".into()));
    future.at = Some("2026-11-02T10:00:00Z".parse().unwrap());
    memory.links = vec![known, cross, future];

    let text = write_memory_file(&memory).unwrap();
    assert!(text.contains("kind: refines"), "{text}");
    let parsed = parse_memory_file(&text).unwrap();
    assert_eq!(parsed.links, memory.links);
    // Fixed point: the rewrite of a parsed file is byte-identical.
    assert_eq!(write_memory_file(&parsed).unwrap(), text);
}

#[test]
fn test_v2_hand_written_link_takes_lenient_defaults() {
    let text = write_memory_file(&sample_memory()).unwrap().replace(
        "-->\n",
        "links:\n- to: 018f2a1b-3c4d-7e5f-8a9b-000000000009\n  kind: derived_from\n-->\n",
    );
    let parsed = parse_memory_file(&text).unwrap();
    assert_eq!(parsed.links.len(), 1);
    let link = &parsed.links[0];
    assert_eq!(link.kind, engram_types::LinkKind::DerivedFrom);
    assert_eq!(link.origin, engram_types::LinkOrigin::Human);
    assert_eq!(link.status, engram_types::LinkStatus::Confirmed);
    assert!(link.at.is_none() && link.store.is_none());
}

/// The risk the plan names: a merge-conflict marker inside the hidden block
/// used to reset EVERY hidden field to its default, and the next update then
/// wrote those defaults back — erasing challenges, supersedes, source sessions
/// and links in one go. It must now be an error, which also makes the store
/// refuse to rewrite the file.
#[test]
fn test_v2_conflicted_hidden_block_is_an_error_not_a_reset() {
    let mut memory = sample_memory();
    memory.supersedes = vec!["old-1".into()];
    memory.source_sessions = vec!["sess-1".into()];
    let clean = write_memory_file(&memory).unwrap();
    let conflicted = clean.replace(
        "supersedes:\n- old-1\n",
        "<<<<<<< HEAD\nsupersedes:\n- old-1\n=======\nsupersedes:\n- old-2\n>>>>>>> topic\n",
    );
    assert_ne!(
        conflicted, clean,
        "fixture must actually inject the conflict"
    );
    let err = parse_memory_file(&conflicted).unwrap_err().to_string();
    assert!(err.contains("merge conflict"), "{err}");

    // A conflict AROUND two whole blocks parses as YAML on either side, so it
    // would silently pick one; it is refused too.
    let block_start = clean.find("<!-- engramdb").unwrap();
    let block = &clean[block_start..];
    let around = format!(
        "{}<<<<<<< HEAD\n{block}=======\n{block}>>>>>>> topic\n",
        &clean[..block_start]
    );
    assert!(parse_memory_file(&around).is_err());
}

#[test]
fn test_v2_unparseable_or_unclosed_hidden_block_is_an_error() {
    let clean = write_memory_file(&sample_memory()).unwrap();
    let garbage = clean.replace("visibility: Shared\n", "visibility: [unclosed\n");
    let err = parse_memory_file(&garbage).unwrap_err().to_string();
    assert!(err.contains("unparseable engramdb metadata block"), "{err}");

    let unclosed = clean.trim_end().trim_end_matches("-->").to_string();
    let err = parse_memory_file(&unclosed).unwrap_err().to_string();
    assert!(err.contains("never closed"), "{err}");

    // Not every oddity is an error: an empty block is just "no metadata", and
    // a setext heading underline in content (no provenance section) is markdown.
    let empty = clean[..clean.find("<!-- engramdb").unwrap()].to_string() + "<!-- engramdb\n-->\n";
    assert!(parse_memory_file(&empty).is_ok());
}

#[test]
fn test_v2_conflict_marker_in_content_is_content() {
    let mut memory = sample_memory();
    memory.content = "Title\n=======\n<<<<<<< HEAD\nwhat a conflict looks like".into();
    let text = write_memory_file(&memory).unwrap();
    assert_eq!(parse_memory_file(&text).unwrap().content, memory.content);
}

/// The committed fuzz seeds stay meaningful: the links seed parses (and is a
/// write fixed point after one normalization), the conflicted one is refused.
#[test]
fn test_fuzz_seeds_for_links_behave() {
    let seed = include_str!("../../../../fuzz/corpus/memory_file_roundtrip/v2_links.md");
    let parsed = parse_memory_file(seed).unwrap();
    assert_eq!(parsed.links.len(), 3);
    assert_eq!(parsed.links[1].kind.as_str(), "refines");
    assert_eq!(parsed.links[1].store.as_deref(), Some("group:infra"));
    let once = write_memory_file(&parsed).unwrap();
    assert_eq!(
        write_memory_file(&parse_memory_file(&once).unwrap()).unwrap(),
        once
    );

    let conflicted =
        include_str!("../../../../fuzz/corpus/memory_file/v2_conflicted_hidden_block.md");
    assert!(parse_memory_file(conflicted).is_err());
}

// ---- filenames and ids ----

#[test]
fn a_non_uuid_id_never_gets_a_slug() {
    let mut memory = sample_memory();
    memory.id = "auth-decision".to_string();
    memory.title = Some("Use short lived tokens".to_string());
    assert_eq!(memory_filename(&memory), "auth-decision.md");

    // A UUID-shaped id keeps the slug, as before.
    memory.id = "01912345-6789-7abc-8def-0123456789ab".to_string();
    assert_eq!(
        memory_filename(&memory),
        "use-short-lived-tokens_01912345-6789-7abc-8def-0123456789ab.md"
    );
}

/// For every id the format can carry, the filename's stem reads back as the
/// id — with any title. The domain is `validate_id_shape`'s, minus the one
/// shape `memory_filename` documents as ambiguous (a non-UUID id ending in
/// `_<uuid-shaped tail>`).
#[test]
fn filename_round_trips_to_the_id_for_any_valid_id() {
    // A small deterministic generator: no new dev-dependency for one test.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let alphabet: Vec<char> = "abcXYZ019-_. ~é".chars().collect();
    let titles = [
        None,
        Some("A title"),
        Some("under_score and-hyphen"),
        Some("!!!"),
        Some("ünïcödé title 42"),
    ];
    let mut ids: Vec<String> = vec![
        "auth-decision".into(),
        "a".into(),
        "with_underscore".into(),
        "dots.in.id".into(),
        "01912345-6789-7abc-8def-0123456789ab".into(),
        "ends-with_".into(),
        "x_y_z".into(),
    ];
    for _ in 0..2_000 {
        let len = 1 + (next() % 40) as usize;
        ids.push(
            (0..len)
                .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                .collect(),
        );
    }
    let mut checked = 0;
    for id in ids {
        if validate_id_shape(&id).is_err() {
            continue;
        }
        let ambiguous_tail = !is_uuid_shaped(&id)
            && id
                .rfind('_')
                .is_some_and(|pos| is_uuid_shaped(&id[pos + 1..]));
        if ambiguous_tail {
            continue;
        }
        for title in titles {
            let mut memory = sample_memory();
            memory.id = id.clone();
            memory.title = title.map(str::to_string);
            let filename = memory_filename(&memory);
            let stem = filename.strip_suffix(".md").unwrap();
            assert_eq!(
                extract_id_from_stem(stem),
                id,
                "filename {filename:?} hides id {id:?}"
            );
            assert!(stem_matches_id_prefix(stem, &id));
            checked += 1;
        }
    }
    assert!(checked > 5_000, "the generator produced too few valid ids");
}

// ---- parsing ----

#[test]
fn a_missing_created_takes_the_callers_fallback() {
    let memory = sample_memory();
    let content: String = write_memory_file(&memory)
        .unwrap()
        .lines()
        .filter(|l| !l.contains("**Created:**") && !l.contains("**Updated:**"))
        .map(|l| format!("{l}\n"))
        .collect();
    let fallback = chrono::DateTime::parse_from_rfc3339("2020-01-02T03:04:05Z")
        .unwrap()
        .with_timezone(&chrono::Utc);

    let at = parse_memory_file_at(&content, fallback).unwrap();
    assert_eq!(at.created_at, fallback);
    assert_eq!(at.updated_at, fallback);
    // A file that records its timestamps ignores the fallback.
    let full = write_memory_file(&memory).unwrap();
    assert_eq!(
        parse_memory_file_at(&full, fallback).unwrap().created_at,
        parse_memory_file(&full).unwrap().created_at
    );
}

#[test]
fn an_indented_first_line_survives_a_round_trip() {
    let mut memory = sample_memory();
    memory.content = "    let x = 1;\n    let y = 2;\n\nplain text".to_string();
    memory.details = Some("  - a continuation line\n  - another".to_string());
    let text = write_memory_file(&memory).unwrap();
    let parsed = parse_memory_file(&text).unwrap();
    assert_eq!(parsed.content, memory.content);
    assert_eq!(parsed.details, memory.details);
    // A write fixed point: nothing drifts on the next rewrite.
    assert_eq!(write_memory_file(&parsed).unwrap(), text);

    // Leading blank lines and trailing whitespace are still dropped.
    memory.content = "\n\n  indented after blanks  \n\n".to_string();
    let parsed = parse_memory_file(&write_memory_file(&memory).unwrap()).unwrap();
    assert_eq!(parsed.content, "  indented after blanks");
}

/// `NaN` and `inf` parse as `f64`; stored, they poison every score the
/// memory takes part in. They read as absent, so the defaults apply.
#[test]
fn a_non_finite_score_reads_as_absent() {
    for bad in ["NaN", "nan", "inf", "-inf", "infinity", "+Infinity"] {
        let text = format!("- **Criticality:** {bad}\n- **Confidence:** {bad}");
        assert_eq!(parse_score_field(&text, "Criticality"), None, "{bad}");
        assert_eq!(parse_score_field(&text, "Confidence"), None, "{bad}");
        let legacy = format!("**Criticality:** {bad} | **Confidence:** 0.9");
        assert_eq!(parse_score_field(&legacy, "Criticality"), None, "{bad}");
        assert_eq!(parse_score_field(&legacy, "Confidence"), Some(0.9));
    }
    assert_eq!(
        parse_score_field("- **Criticality:** 0.95", "Criticality"),
        Some(0.95)
    );

    let memory = sample_memory();
    let text = write_memory_file(&memory)
        .unwrap()
        .replace(
            &format!("**Criticality:** {}", memory.criticality),
            "**Criticality:** NaN",
        )
        .replace(
            &format!("**Confidence:** {}", memory.confidence),
            "**Confidence:** inf",
        );
    assert!(text.contains("**Criticality:** NaN") && text.contains("**Confidence:** inf"));
    let parsed = parse_memory_file(&text).unwrap();
    assert_eq!(parsed.criticality, 0.5);
    assert_eq!(parsed.confidence, 0.8);
}

/// ST-5: Windows editors that save "UTF-8 with BOM" put an invisible mark in
/// front of the frontmatter, and the file then failed with "Missing
/// frontmatter".
#[test]
fn a_byte_order_mark_before_the_frontmatter_is_ignored() {
    let memory = full_memory();
    let v2 = write_memory_file(&memory).unwrap();
    let v1 = writer_for_version(None).write(&memory).unwrap();
    for plain in [v2.clone(), v1, v2.replace('\n', "\r\n")] {
        let marked = format!("\u{feff}{plain}");
        let parsed = parse_memory_file(&marked).expect("a BOM must not make a memory unreadable");
        assert_eq!(
            write_memory_file(&parsed).unwrap(),
            write_memory_file(&parse_memory_file(&plain).unwrap()).unwrap()
        );
        assert_eq!(
            detect_format_version(&marked),
            detect_format_version(&plain)
        );
    }

    // A file that does not parse still gives its id from the frontmatter.
    let id = "0190aaaa-bbbb-7ccc-8ddd-000000000001";
    assert_eq!(
        recover_id(
            &format!("\u{feff}---\nid: {id}\n"),
            std::path::Path::new("by-hand.md")
        )
        .as_deref(),
        Some(id)
    );
}

// ===========================================================================
// The files engram-train's reader is tested on
// ===========================================================================

/// The memories behind `tools/engram-train/testdata/memories/`, by file name.
fn train_reader_memories() -> Vec<(&'static str, Memory)> {
    let titled = Memory {
        id: "train-titled".to_string(),
        type_: MemoryType::Decision,
        epistemic: MemoryType::Decision.default_epistemic(),
        title: Some("Retries: \"bounded\" #1".to_string()),
        summary: "The Kafka consumer retries a failed batch three times, then parks it."
            .to_string(),
        content: "Retries use exponential backoff with jitter, capped at thirty seconds.\n\n\
                  ## Not a section\n\n\
                  > A quoted line that belongs to the content.\n\
                  \\## An escaped heading the author typed."
            .to_string(),
        details: Some(
            "Parked batches go to the dead letter topic for a manual replay.".to_string(),
        ),
        physical: vec!["src/kafka/**".to_string()],
        logical: vec!["messaging.consumer".to_string()],
        tags: vec!["kafka".to_string(), "retry, backoff".to_string()],
        provenance: Provenance {
            source: ProvenanceSource::Agent,
            agent_id: Some("agent-secret".to_string()),
            model: None,
            session_id: Some("session-secret".to_string()),
            reason: Some("reason-secret".to_string()),
        },
        source_sessions: vec!["harvest-secret".to_string()],
        challenges: vec![engram_types::Challenge {
            timestamp: "2026-01-16T10:00:00Z".parse().unwrap(),
            ..engram_types::Challenge::new("challenge-secret")
        }],
        ..sample_memory()
    };
    let untitled = Memory {
        id: "train-untitled".to_string(),
        type_: MemoryType::Convention,
        epistemic: MemoryType::Convention.default_epistemic(),
        summary: "Every public function of the parser crate returns a typed error.".to_string(),
        content: "Use the crate's own error enum and never a boxed one in a public signature."
            .to_string(),
        details: None,
        visibility: Visibility::Personal,
        ..sample_memory()
    };
    let invalidated = Memory {
        id: "train-invalidated".to_string(),
        summary: "The consumer retries a failed batch forever, which blocks the partition."
            .to_string(),
        invalidated_at: Some("2026-02-01T09:30:00Z".parse().unwrap()),
        superseded_by: Some("train-titled".to_string()),
        ..sample_memory()
    };
    let handoff = Memory {
        id: "train-handoff".to_string(),
        type_: MemoryType::Handoff,
        epistemic: MemoryType::Handoff.default_epistemic(),
        title: Some("fuzzy-sleeping-peach".to_string()),
        summary: "Session notes on the consumer work, written for the next session.".to_string(),
        handoff: Some(engram_types::HandoffMeta {
            saved_at: "2026-01-15T10:00:00Z".parse().unwrap(),
            ..engram_types::HandoffMeta::new("fuzzy-sleeping-peach", "agent")
        }),
        ..sample_memory()
    };
    vec![
        ("titled.md", titled),
        ("untitled.md", untitled),
        ("invalidated.md", invalidated),
        ("handoff.md", handoff),
    ]
}

/// `engram-train` reads memory files with a reader of its own (it must not
/// pull this crate in), and tests it on files this writer made. When this
/// fails, the format moved: regenerate the files with
/// `ENGRAMDB_TRAIN_FIXTURES_REGEN=1` and check that engram-train's
/// `memory_file` tests still pass on them.
#[test]
fn engram_train_fixtures_match_the_writer() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/engram-train/testdata/memories");
    for (name, memory) in train_reader_memories() {
        let written = write_memory_file(&memory).unwrap();
        let path = dir.join(name);
        if std::env::var_os("ENGRAMDB_TRAIN_FIXTURES_REGEN").is_some() {
            std::fs::write(&path, &written).unwrap();
        }
        let stored = std::fs::read_to_string(&path)
            .unwrap()
            .replace("\r\n", "\n");
        assert_eq!(
            stored, written,
            "{name} is not what the writer writes now; see this test's doc comment"
        );
    }
}
