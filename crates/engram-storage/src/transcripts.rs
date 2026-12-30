//! Session transcripts: finding and parsing the logs of every supported
//! coding harness, and making their text safe to show.
//!
//! The formats are the adapters' business ([`crate::harnesses`]); here a
//! session is a [`SessionSummary`] and a stream of [`Event`]s, whichever
//! harness wrote it.
//!
//! ## Why parsing lives below `ops`
//!
//! Transcripts are read-only foreign state on disk, in the same category as
//! the registry and the session→task mapping: locating and decoding them is
//! storage's job. This module deliberately stops at a normalized [`Event`]
//! stream — budgeting, redaction, and rendering are policy and live in
//! `ops::harvest`, which may depend on this module but never the reverse.

use crate::error::{Result, StorageError};
use crate::harnesses;
use engram_harness::{sort_newest_first, Harness};
use engram_harness_claude_code::ClaudeCode;
use std::path::{Path, PathBuf};

pub use engram_harness::log::MAX_RECORD_BYTES;
pub use engram_harness::text::{is_invisible_format, is_valid_session_id};
pub use engram_harness::{
    Event, HarnessId, ParseOptions, ParsedSession, SessionSummary, ToolDetail,
};
pub use engram_harness_claude_code::encode_project_dir;

/// How far from the end of a transcript [`last_assistant_text`] reads.
pub const LAST_ASSISTANT_TAIL_BYTES: u64 = 1_048_576;

/// Root of Claude Code's own state directory (`CLAUDE_CONFIG_DIR`, else
/// `~/.claude`).
pub fn claude_home() -> Result<PathBuf> {
    engram_harness_claude_code::claude_home().ok_or_else(no_home)
}

/// Claude Code's user-scope `.claude.json`.
pub fn claude_user_json() -> Result<PathBuf> {
    engram_harness_claude_code::claude_user_json().ok_or_else(no_home)
}

fn no_home() -> StorageError {
    StorageError::Validation("Could not determine home directory".to_string())
}

/// Directory holding one subdirectory of Claude Code transcripts per project.
pub fn projects_root() -> Result<PathBuf> {
    ClaudeCode.sessions_root().ok_or_else(no_home)
}

/// Parse one transcript, live or a stored copy, into its normalized event
/// stream. The adapter is the one that recognizes the file.
pub fn parse_session(transcript_path: &Path, opts: ParseOptions) -> Result<ParsedSession> {
    Ok(harnesses::of_log(transcript_path)?.parse(transcript_path, opts)?)
}

/// The metadata of one transcript.
pub fn summarize_session(transcript_path: &Path) -> Result<SessionSummary> {
    Ok(harnesses::of_log(transcript_path)?.summarize(transcript_path)?)
}

/// The text of the newest main-session assistant message in a transcript, or
/// `None` when there is none in the last `tail_bytes` of the file.
///
/// Reads only the tail, so the cost does not grow with the session: the
/// UserPromptSubmit hook calls this on every prompt. A record that does not
/// parse and an assistant message larger than the tail are skipped, which
/// only means an older message (or `None`) is returned; the caller treats
/// the result as optional search context.
pub fn last_assistant_text(transcript_path: &Path, tail_bytes: u64) -> Option<String> {
    harnesses::of_log(transcript_path)
        .ok()?
        .last_assistant_text(transcript_path, tail_bytes)
}

/// Every harness's sessions that belong to one of `project_paths` (all of
/// them when it is empty), newest activity first.
///
/// Attribution is by the working directory the harness recorded. A harness
/// that never ran on this machine contributes nothing. One whose logs cannot
/// be listed is skipped with a warning; it is an error only when no harness
/// could be listed.
pub fn list_sessions_for(project_paths: &[PathBuf]) -> Result<Vec<SessionSummary>> {
    let mut sessions = Vec::new();
    let mut listed = false;
    let mut failure = None;
    for harness in harnesses::all() {
        let found = harness
            .sessions_root()
            .ok_or_else(no_home)
            .and_then(|root| Ok(harness.list_in(&root, project_paths)?));
        match found {
            Ok(mut found) => {
                listed = true;
                sessions.append(&mut found);
            }
            Err(e) => {
                tracing::warn!(
                    "the sessions of {} could not be listed: {e}",
                    harness.name()
                );
                failure.get_or_insert(e);
            }
        }
    }
    match failure {
        Some(e) if !listed => Err(e),
        _ => {
            sort_newest_first(&mut sessions);
            Ok(sessions)
        }
    }
}

/// Claude Code's sessions under an explicit projects root.
pub fn list_sessions_in(root: &Path, project_paths: &[PathBuf]) -> Result<Vec<SessionSummary>> {
    Ok(ClaudeCode.list_in(root, project_paths)?)
}

/// Neutralize bytes a terminal would *execute*, or a matcher would miss.
///
/// Transcript text was written by another program and fed by arbitrary third
/// parties — web pages, PR comments, dependency source. Rendering it to a
/// human's screen is the one path where those bytes reach a terminal rather
/// than a model's context, and an escape sequence there can repaint the line,
/// hide a command, emit a clickable hyperlink, or write the clipboard.
///
/// Two dispositions, for two different problems: characters that *do*
/// something become `U+FFFD` (a visible mark — silently stripping them would
/// make tampered content look clean), while characters that render as
/// *nothing* are deleted outright, so the matchers downstream see the string a
/// reader sees. Returns `Cow::Borrowed` for clean input, which is nearly all
/// of it, so calling this per row costs no allocation.
pub fn sanitize_for_terminal(text: &str) -> std::borrow::Cow<'_, str> {
    /// Characters that render as nothing at all.
    ///
    /// These are *deleted*, not replaced. Replacing would be the safer-looking
    /// choice but is exactly wrong here: the whole attack is that
    /// `<system\u{200d}-reminder>` and `\u{200d}### Human` defeat a literal
    /// matcher while looking identical to the real thing on screen. Deleting
    /// reassembles the string the matchers downstream actually need to see,
    /// and nothing visible is lost — that is what "invisible" means.
    ///
    /// The cost is that a ZWJ emoji sequence decomposes (a family emoji
    /// renders as its component people) and ZWNJ-dependent shaping in Persian
    /// and some Indic scripts is lost. For a transcript digest mined for
    /// facts, that is a fair trade against an undetectable forgery.
    fn is_invisible(c: char) -> bool {
        // Same set as the free function above; kept as a local alias so the
        // hot loop does not pay a call through a pub boundary.
        is_invisible_format(c)
    }

    /// Characters replaced with U+FFFD: they do something a reader would not
    /// sanction, and leaving a visible mark is the point — silently stripping
    /// them would make tampered content indistinguishable from clean content.
    fn is_unsafe(c: char) -> bool {
        match c {
            // Newline and tab are legitimate structure in a digest body.
            '\n' | '\t' => false,
            // C0 (incl. ESC and BEL) and DEL.
            c if (c as u32) < 0x20 || c == '\u{7f}' => true,
            // C1: U+009B is CSI and U+009D is OSC on many terminals.
            c if ('\u{80}'..='\u{9f}').contains(&c) => true,
            // Bidi overrides and isolates — Trojan Source: a preview can be
            // made to render in an order that inverts what it says. Marked
            // rather than deleted, because reordered text *is* a forgery.
            '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => true,
            '\u{200e}' | '\u{200f}' | '\u{061c}' => true,
            // Unicode line/paragraph separators. Callers split on `\n`, so a
            // segment after one of these is never probed by the structural
            // escape — it would be an unexamined line by construction.
            '\u{2028}' | '\u{2029}' => true,
            _ => false,
        }
    }

    #[inline]
    fn is_clean_ascii_byte(b: u8) -> bool {
        ((b as i8) >= 0x20 && b != 0x7f) || b == b'\n' || b == b'\t'
    }

    // Fast path: 32-byte chunked scan auto-vectorizes to AVX2/SSE2/NEON and
    // returns `Cow::Borrowed` for ordinary ASCII text without UTF-8 decoding.
    let bytes = text.as_bytes();
    let mut first_suspect = bytes.len();
    let mut offset = 0usize;
    let (chunks, rem) = bytes.as_chunks::<32>();
    for chunk in chunks {
        let mut all_clean = true;
        for &b in chunk {
            all_clean &= is_clean_ascii_byte(b);
        }
        if !all_clean {
            for (k, &b) in chunk.iter().enumerate() {
                if !is_clean_ascii_byte(b) {
                    first_suspect = offset + k;
                    break;
                }
            }
            break;
        }
        offset += 32;
    }
    if first_suspect == bytes.len() {
        for (k, &b) in rem.iter().enumerate() {
            if !is_clean_ascii_byte(b) {
                first_suspect = offset + k;
                break;
            }
        }
    }
    if first_suspect == bytes.len() {
        return std::borrow::Cow::Borrowed(text);
    }

    // `first_suspect` is always a UTF-8 char boundary because every byte before
    // it was ASCII (< 0x80).
    let tail = &text[first_suspect..];
    if !tail
        .chars()
        .any(|c| c == '\r' || is_unsafe(c) || is_invisible(c))
    {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..first_suspect]);
    let mut chars = tail.chars().peekable();
    while let Some(c) = chars.next() {
        if is_invisible(c) {
            continue;
        }
        if c == '\r' {
            // CRLF is an ordinary line ending; a lone CR rewrites the line
            // that was already printed.
            if chars.peek() == Some(&'\n') {
                continue;
            }
            out.push('\u{fffd}');
        } else if is_unsafe(c) {
            out.push('\u{fffd}');
        } else {
            out.push(c);
        }
    }
    std::borrow::Cow::Owned(out)
}

/// [`sanitize_for_terminal`], then flatten to a single line.
///
/// For values the caller renders *inside* one structural line — a branch
/// name, a one-line preview — where a raw newline would forge an entire
/// extra row of output.
pub fn sanitize_one_line(text: &str) -> std::borrow::Cow<'_, str> {
    let cleaned = sanitize_for_terminal(text);
    if memchr::memchr2(b'\n', b'\t', cleaned.as_bytes()).is_none() {
        return cleaned;
    }
    let flattened = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string();
    std::borrow::Cow::Owned(flattened)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_deletes_invisibles_but_marks_active_characters() {
        // Deleted, so downstream literal matchers see the real string...
        assert_eq!(sanitize_for_terminal("a\u{200d}b\u{00ad}c"), "abc");
        // ...but anything that *does* something stays visibly marked.
        assert!(sanitize_for_terminal("a\u{202e}b").contains('\u{fffd}'));
        assert!(sanitize_for_terminal("a\u{2028}b").contains('\u{fffd}'));
    }

    #[test]
    fn sanitize_strips_ansi_and_control_bytes() {
        let out = sanitize_for_terminal("safe\x1b[31mred\x1b[0m");
        assert!(!out.contains('\x1b'), "ESC survived: {out:?}");
        assert!(out.contains("safe") && out.contains("red"), "{out:?}");
        for hostile in ["\x07", "\x00", "\x7f", "\u{9b}", "\u{9d}"] {
            assert!(
                sanitize_for_terminal(hostile).contains('\u{fffd}'),
                "{hostile:?} was not neutralized"
            );
        }
        // Newlines and tabs are legitimate digest structure.
        assert_eq!(sanitize_for_terminal("a\nb\tc"), "a\nb\tc");
    }

    #[test]
    fn sanitize_strips_bidi_overrides() {
        // Trojan Source: an override can make a preview render in an order
        // that inverts what it actually says.
        let out = sanitize_for_terminal("rm -rf \u{202e}gnp. \u{202d}");
        assert!(
            !out.contains('\u{202e}') && !out.contains('\u{202d}'),
            "{out:?}"
        );
    }

    #[test]
    fn sanitize_one_line_collapses_newlines_and_lone_cr() {
        let out = sanitize_one_line("real question\n2026-01-01 00:00  9 turns");
        assert!(!out.contains('\n'), "a forged extra row survived: {out:?}");
        assert_eq!(sanitize_one_line("a\r\nb"), "a b");
        assert!(
            sanitize_for_terminal("a\rb").contains('\u{fffd}'),
            "a lone CR must not survive to reset the line"
        );
    }

    #[test]
    fn sanitize_is_borrowed_for_clean_input() {
        // Guards the no-allocation fast path that makes it safe to call this
        // on every row of a long listing.
        assert!(matches!(
            sanitize_for_terminal("plain ascii prompt"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn sanitize_preserves_multibyte_text() {
        for text in [
            "日本語のテキスト",
            "emoji 🎉 works",
            "café combining e\u{301}",
        ] {
            assert_eq!(sanitize_for_terminal(text), text, "mangled {text:?}");
        }
    }

    #[test]
    fn claude_home_honors_config_dir_override() {
        // `claude_home` is the only ambient-lookup entry point; the listing
        // functions take an explicit root precisely so this is the one place
        // the env var needs covering.
        let key = "CLAUDE_CONFIG_DIR";
        let prev = std::env::var(key).ok();
        std::env::set_var(key, "/custom/claude");
        assert_eq!(claude_home().unwrap(), PathBuf::from("/custom/claude"));
        assert_eq!(
            projects_root().unwrap(),
            PathBuf::from("/custom/claude/projects")
        );
        match prev {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}
