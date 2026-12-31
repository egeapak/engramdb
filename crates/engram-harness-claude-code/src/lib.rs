//! Claude Code: transcript discovery and parsing.
//!
//! Claude Code writes one append-only JSONL file per session:
//!
//! ```text
//! ~/.claude/projects/<encoded-cwd>/<session-id>.jsonl
//! ```
//!
//! where `<encoded-cwd>` is the session's working directory with every
//! non-alphanumeric byte replaced by `-` ([`encode_project_dir`]). That
//! encoding is **lossy** — `/a/b.c` and `/a/b-c` collide, and so do a repo
//! and its dotfile sibling — so it is only ever used as a *fast path* here.
//! Every record additionally carries the authoritative `cwd` it was written
//! from, and [`ClaudeCode::list_in`] verifies against that field before
//! attributing a transcript to a project. A wrong attribution would feed one
//! project's conversations into another project's memory store, so the
//! recorded `cwd` always wins over the directory name.
//!
//! ## Signal density
//!
//! A transcript is dominated by tool traffic: measured over a real session,
//! `tool_result` blocks plus attachments accounted for ~37% of the bytes and
//! tool-call arguments another ~4%, while the *prose* that actually carries
//! durable knowledge — user prompts and assistant replies — came to under
//! 1%. Feeding raw JSONL to an agent therefore spends the whole context
//! window on noise. The parse keeps prompts and replies verbatim,
//! reduces every tool call to a name plus a short target, and keeps only a
//! first-line preview of each result — with the **error** flag preserved,
//! because "this command failed and that one worked" is frequently the
//! durable lesson and it only exists in the result.

use chrono::{DateTime, Utc};
use engram_harness::project::Projects;
use engram_harness::text::{first_line_preview, first_target, is_invisible_format};
use engram_harness::{
    log, sort_newest_first, Event, Harness, HarnessId, ParseOptions, ParsedSession, SessionSummary,
    ToolDetail, RESULT_PREVIEW_CHARS,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Root of Claude Code's own state directory: `CLAUDE_CONFIG_DIR` (its
/// documented override), else `~/.claude`. `None` without a home directory.
pub fn claude_home() -> Option<PathBuf> {
    claude_config_dir().or_else(|| Some(dirs::home_dir()?.join(".claude")))
}

/// Claude Code's user-scope `.claude.json` (the MCP servers live there). It is
/// inside `CLAUDE_CONFIG_DIR` when that is set, and otherwise beside
/// `~/.claude`, not in it.
pub fn claude_user_json() -> Option<PathBuf> {
    Some(
        claude_config_dir()
            .or_else(dirs::home_dir)?
            .join(".claude.json"),
    )
}

fn claude_config_dir() -> Option<PathBuf> {
    let value = std::env::var("CLAUDE_CONFIG_DIR").ok()?;
    let dir = value.trim();
    (!dir.is_empty()).then(|| PathBuf::from(dir))
}

/// Encode a working directory the way Claude Code names its transcript
/// directory: every character outside `[A-Za-z0-9]` becomes `-`.
///
/// One dash per Unicode scalar, not per UTF-8 byte. Claude Code does this in
/// JS (`replace(/[^a-zA-Z0-9]/g, '-')`, which iterates UTF-16 code units),
/// so the two agree for every BMP character and disagree for astral ones —
/// it would emit two dashes for an emoji where this emits one. That is not
/// observable from here, so `list_in` stands the encoded-name fast
/// path down entirely for non-ASCII paths rather than trusting a guess.
///
/// Lossy by construction — see the module docs. Callers must treat a match
/// as a candidate to verify, not as proof.
pub fn encode_project_dir(path: &Path) -> String {
    path.to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// The arguments that name what a tool call is about, most specific first.
const TARGET_KEYS: [&str; 7] = [
    "file_path",
    "command",
    "pattern",
    "path",
    "url",
    "notebook_path",
    "description",
];

/// The Claude Code adapter.
pub struct ClaudeCode;

impl Harness for ClaudeCode {
    fn id(&self) -> HarnessId {
        HarnessId::CLAUDE_CODE
    }

    fn name(&self) -> &'static str {
        "Claude Code"
    }

    /// One subdirectory of transcripts per project.
    fn sessions_root(&self) -> Option<PathBuf> {
        Some(claude_home()?.join("projects"))
    }

    fn list_in(&self, root: &Path, projects: &[PathBuf]) -> std::io::Result<Vec<SessionSummary>> {
        if !root.is_dir() {
            return Ok(Vec::new());
        }

        let wanted = Projects::new(projects);
        let encoded: Vec<String> = wanted
            .paths()
            .iter()
            .map(|p| encode_project_dir(p))
            .collect();
        // The encoded name is only trustworthy while the path is ASCII (see
        // `encode_project_dir`). A disagreement is not a near miss: the prefix
        // test below `continue`s, and the directory's sessions become invisible
        // for good. So for a non-ASCII path the fast path stands down and the
        // recorded `cwd` — authoritative regardless — does all the work.
        let fast_path_ok = wanted
            .paths()
            .iter()
            .all(|p| p.to_string_lossy().is_ascii());

        // Enumerated first, parsed second: the walk is a handful of `read_dir`
        // calls and has to be sequential anyway, while the parse is the part worth
        // spreading across cores.
        let mut out: Vec<(PathBuf, bool)> = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let Ok(entry) = entry else { continue };
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            // Fast path: skip directories that cannot encode to any wanted path.
            // Only an optimization — the cwd check below is what decides.
            //
            // A **prefix** test, not equality: Claude Code names the directory
            // after the session's cwd, which for a session started in a
            // subdirectory is longer than the project root. Requiring equality
            // made every such session permanently invisible to harvest, since
            // this fast path runs before the recorded `cwd` ever gets to decide.
            // `exact_dir` records whether the directory encodes a wanted root
            // *exactly*. A transcript with no recorded `cwd` cannot be attributed
            // on its own, and is accepted only in that narrow case — under the
            // prefix rule alone, `/repo-other` starts with `encode("/repo")`, so
            // a blanket accept would feed a sibling project's conversations into
            // this project's harvest.
            let name = entry.file_name().to_string_lossy().to_string();
            let mut exact_dir = true;
            if !wanted.is_all() {
                if fast_path_ok {
                    if !encoded.iter().any(|e| name.starts_with(e.as_str())) {
                        continue;
                    }
                    exact_dir = encoded.contains(&name);
                } else {
                    // No trustworthy name evidence, so a transcript carrying no
                    // `cwd` must not be attributed on a name we cannot reproduce.
                    exact_dir = false;
                }
            }

            let Ok(files) = std::fs::read_dir(&dir) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                    continue;
                }
                // Enumeration only. The parse is the expensive half and it is
                // deferred to the parallel pass below; `exact_dir` travels with
                // the path because it is a property of the *directory*, and the
                // attribution rule needs it per file.
                out.push((path, exact_dir));
            }
        }

        // Every transcript is an independent parse of an independent file, so this
        // is embarrassingly parallel CPU work — `summarize` reads the whole JSONL
        // and deserializes every record, and `harvest list` is interactive.
        // Rayon's default pool is sized to the CPU count, which is also what
        // bounds peak memory: each in-flight parse holds at most one
        // `MAX_RECORD_BYTES` (4 MiB) line buffer plus the session's prose events,
        // so the ceiling is per-core rather than per-transcript.
        let mut out: Vec<SessionSummary> = out
            .into_par_iter()
            .filter_map(|(path, exact_dir)| {
                let summary = self.summarize(&path).ok()?;
                // No recorded cwd means the record cannot attribute it. Fall
                // back to the directory name only when it encodes a wanted root
                // *exactly*; a mere prefix match could be a sibling project.
                let belongs = match summary.cwd.as_deref() {
                    _ if wanted.is_all() => true,
                    Some(cwd) => wanted.contain(Path::new(cwd)),
                    None => exact_dir,
                };
                belongs.then_some(summary)
            })
            .collect();
        sort_newest_first(&mut out);
        Ok(out)
    }

    /// Any log: Claude Code's first record has no fixed shape (a summary, a
    /// snapshot, a mode change), so this adapter is the last one asked.
    fn recognizes(&self, _head: &[u8]) -> bool {
        true
    }

    fn parse(&self, transcript: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession> {
        let (file, bytes) = log::open(transcript)?;
        let session_id = transcript
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut parsed = ParsedSession {
            summary: SessionSummary::new(self.id(), session_id, transcript, bytes),
            events: Vec::new(),
        };
        // tool_use id -> index into `events`, so a later tool_result can patch
        // the call it belongs to in a single forward pass.
        let mut pending: HashMap<String, usize> = HashMap::new();
        let skipped = log::for_each_record(transcript, file, |record| {
            parse_record(&record, opts, &mut parsed, &mut pending)
        });
        parsed.summary.skipped_records = skipped;
        opts.tools.retain(&mut parsed.events);
        Ok(parsed)
    }

    /// Several text blocks in one record are joined with a newline. Subagent
    /// (`isSidechain`) records are skipped.
    fn last_assistant_text(&self, transcript: &Path, tail_bytes: u64) -> Option<String> {
        log::newest_in_tail(transcript, tail_bytes, b"\"assistant\"", |record| {
            if is_sidechain(record) {
                return None;
            }
            let message = record.get("message")?;
            if message.get("role")?.as_str()? != "assistant" {
                return None;
            }
            let parts: Vec<&str> = message
                .get("content")?
                .as_array()?
                .iter()
                .filter(|b| b.get("type").and_then(|v| v.as_str()) == Some("text"))
                .filter_map(|b| b.get("text").and_then(|v| v.as_str()))
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .collect();
            (!parts.is_empty()).then(|| parts.join("\n"))
        })
    }
}

fn is_sidechain(record: &serde_json::Value) -> bool {
    record
        .get("isSidechain")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn parse_record(
    record: &serde_json::Value,
    opts: ParseOptions,
    parsed: &mut ParsedSession,
    pending: &mut HashMap<String, usize>,
) {
    let at = record
        .get("timestamp")
        .and_then(|v| v.as_str())
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|d| d.with_timezone(&Utc));
    let summary = &mut parsed.summary;
    if let Some(at) = at {
        summary.saw(at);
    }
    if summary.cwd.is_none() {
        summary.cwd = record
            .get("cwd")
            .and_then(|v| v.as_str())
            .map(str::to_string);
    }
    if summary.git_branch.is_none() {
        summary.git_branch = record
            .get("gitBranch")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    if is_sidechain(record) && !opts.include_sidechains {
        return;
    }

    let Some(message) = record.get("message") else {
        return;
    };
    let role = message.get("role").and_then(|v| v.as_str()).unwrap_or("");
    match message.get("content") {
        // A bare string is always a human prompt.
        Some(serde_json::Value::String(text)) if role == "user" => {
            push_user_prompt(parsed, at, text);
        }
        Some(serde_json::Value::Array(blocks)) => {
            for block in blocks {
                parse_block(role, block, at, opts, parsed, pending);
            }
        }
        _ => {}
    }
}

fn parse_block(
    role: &str,
    block: &serde_json::Value,
    at: Option<DateTime<Utc>>,
    opts: ParseOptions,
    parsed: &mut ParsedSession,
    pending: &mut HashMap<String, usize>,
) {
    let field = |key: &str| block.get(key).and_then(|v| v.as_str());
    match (role, field("type").unwrap_or("")) {
        ("user", "text") => {
            if let Some(text) = field("text") {
                push_user_prompt(parsed, at, text);
            }
        }
        ("user", "tool_result") => {
            let Some(index) = field("tool_use_id").and_then(|id| pending.remove(id)) else {
                return;
            };
            let is_error = block
                .get("is_error")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            parsed.finish_tool_call(
                index,
                !is_error,
                tool_result_preview(block, RESULT_PREVIEW_CHARS),
            );
        }
        ("assistant", "text") => {
            if let Some(text) = field("text") {
                parsed.push_assistant_text(at, text);
            }
        }
        ("assistant", "thinking") if opts.include_thinking => {
            if let Some(text) = field("thinking") {
                parsed.push_thinking(at, text);
            }
        }
        ("assistant", "tool_use") if opts.tools != ToolDetail::None => {
            if let Some(id) = field("id") {
                pending.insert(id.to_string(), parsed.events.len());
            }
            parsed.events.push(Event::ToolCall {
                at,
                name: field("name").unwrap_or("unknown").to_string(),
                target: block
                    .get("input")
                    .and_then(|input| first_target(input, &TARGET_KEYS)),
                ok: None,
                result_preview: None,
            });
        }
        _ => {}
    }
}

/// Claude Code injects synthetic user turns (command output, hook context,
/// system reminders). They are machine-generated scaffolding, not things the
/// human said, so they must not be mined as intent.
fn push_user_prompt(parsed: &mut ParsedSession, at: Option<DateTime<Utc>>, text: &str) {
    if !is_synthetic_prompt(text.trim()) {
        parsed.push_user_prompt(at, text);
    }
}

/// The one-line preview of a `tool_result` block, whose `content` is either a
/// bare string or an array of typed blocks.
///
/// For an array this is the first non-blank line of the first block that has
/// one: the same line the blocks joined with `\n` would give, since a line
/// never spans two blocks. Nothing is joined, because only that line is kept
/// and a tool result is often the largest string in the record.
fn tool_result_preview(block: &serde_json::Value, max: usize) -> Option<String> {
    match block.get("content") {
        Some(serde_json::Value::String(s)) => first_line_preview(s, max),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|i| i.get("text").and_then(|t| t.as_str()))
            .find_map(|t| first_line_preview(t, max)),
        _ => None,
    }
}

/// Detect the machine-generated user turns Claude Code injects.
fn is_synthetic_prompt(text: &str) -> bool {
    // Tag-shaped scaffolding is matched **anywhere**, not just at the start:
    // a prompt that embeds one mid-text is either genuine harness output that
    // was re-pasted, or content forged to look like it, and neither is human
    // intent worth mining. Both the opening and closing forms count, since
    // `</system-reminder>` does not contain `<system-reminder>`.
    const TAG_PREFIXES: [&[u8]; 8] = [
        b"<system-reminder",
        b"</system-reminder",
        b"<command-name",
        b"</command-name",
        b"<local-command-stdout",
        b"</local-command-stdout",
        b"<user-prompt-submit-hook",
        b"</user-prompt-submit-hook",
    ];
    // Prose markers stay prefix-anchored: these are ordinary enough English
    // that matching them anywhere would silently delete real prompts that
    // merely quote them ("why does the log say [Request interrupted…?").
    const PROSE_MARKERS: [&str; 2] = [
        "Caveat: The messages below were generated",
        "[Request interrupted",
    ];

    // Prefix-anchored, deliberately. Matching a tag *anywhere* deletes the
    // whole turn, and a turn is legitimately allowed to mention one — "why
    // does hook.rs emit <system-reminder> twice?" is a real question, and
    // dropping it also miscounts `user_turns` and shifts `first_prompt`
    // while still reporting the digest complete. Tags embedded mid-prompt are
    // handled where they actually matter, by `ops::harvest`'s defang, which
    // neutralizes them without discarding the human's words.
    //
    // That claim is load-bearing and was for a while only half true: the
    // digest render defanged, and the `harvest_list` / `harvest_search` /
    // `harvest_ledger` listings — which quote `first_prompt`, `git_branch` and
    // `cwd` out of the very same records — applied `sanitize_one_line` alone,
    // which has never touched a tag. Every consumer of this stream now goes
    // through `ops::harvest::defang_metadata` or the digest's `defang`; a new
    // one that does not re-opens this hole rather than creating a new one.
    if PROSE_MARKERS.iter().any(|m| text.starts_with(m)) {
        return true;
    }

    // Strip invisibles and leading whitespace on the fly without allocating:
    // every tag marker is pure ASCII starting with '<' and <= 25 bytes long.
    let mut prefix = [0u8; 28];
    let mut len = 0usize;
    let mut started = false;
    for c in text.chars() {
        if is_invisible_format(c) {
            continue;
        }
        if !started {
            if c.is_whitespace() {
                continue;
            }
            if c != '<' {
                return false;
            }
            started = true;
        }
        // Lowercase with Unicode rules, as the scan this replaced did: a few
        // non-ASCII letters lowercase to ASCII (KELVIN SIGN U+212A is `k`), so
        // `<user-prompt-submit-hoo\u{212A}>` must still match. Any non-ASCII
        // output cannot match an ASCII marker, so the scan stops there.
        let mut full = false;
        for l in c.to_lowercase() {
            if !l.is_ascii() || len == prefix.len() {
                full = true;
                break;
            }
            prefix[len] = l as u8;
            len += 1;
        }
        if full || len == prefix.len() {
            break;
        }
    }
    let head = &prefix[..len];
    TAG_PREFIXES.iter().any(|p| head.starts_with(p))
}

#[cfg(test)]
mod tests;
