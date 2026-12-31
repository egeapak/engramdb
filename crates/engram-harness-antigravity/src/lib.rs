//! Antigravity CLI (`agy`): conversation logs and the hook protocol.
//!
//! ```text
//! ~/.gemini/antigravity-cli/
//!   brain/<conversation id>/.system_generated/logs/transcript_full.jsonl
//!   brain/<conversation id>/.system_generated/logs/transcript.jsonl   (long fields cut)
//!   conversation_summaries.db                                          (SQLite)
//! ```
//!
//! Checked against agy 1.6.6. Every record is one step:
//!
//! - `USER_INPUT`: what the person typed, inside `<USER_REQUEST>`, followed by
//!   metadata agy adds.
//! - `PLANNER_RESPONSE`: the model's `content`, `thinking` and `tool_calls`.
//! - `GENERIC`: one tool result. It names no call: the results of a response
//!   follow it in the order of its `tool_calls`. A command that failed is
//!   `DONE` with an `exit_code`; a tool that failed is `ERROR` or `INVALID`
//!   with an `error`; a command still running is `RUNNING`.
//! - `SYSTEM_MESSAGE`, `CHECKPOINT`: written by agy, not kept.
//!
//! The log names no working directory. Only the summary database does
//! ([`workspace`]), so a stored copy on its own has none, and agy records no
//! git branch at all.

mod hooks;
mod workspace;

use chrono::{DateTime, Utc};
use engram_harness::project::Projects;
use engram_harness::text::{first_line_preview, first_target, is_valid_session_id};
use engram_harness::{
    log, sort_newest_first, Event, Harness, HarnessId, HookProtocol, ParseOptions, ParsedSession,
    SessionSummary, ToolDetail, RESULT_PREVIEW_CHARS,
};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

pub use workspace::SUMMARY_DB;

/// Overrides agy's data directory, for one kept elsewhere (agy itself has no
/// such variable).
pub const DIR_ENV: &str = "ENGRAMDB_ANTIGRAVITY_DIR";

/// The arguments that name what a tool call is about, most specific first.
const TARGET_KEYS: [&str; 5] = ["Path", "CommandLine", "query", "Recipient", "Role"];

/// The Antigravity CLI adapter.
pub struct Antigravity;

/// Where a conversation's logs are, under agy's data directory.
fn logs_dir(root: &Path, conversation: &str) -> PathBuf {
    root.join("brain")
        .join(conversation)
        .join(".system_generated")
        .join("logs")
}

/// The complete log of the conversation `log` belongs to: agy hands hooks the
/// one with long fields cut.
fn complete_log(log: &Path) -> PathBuf {
    let full = log.with_file_name("transcript_full.jsonl");
    if full.is_file() {
        full
    } else {
        log.to_path_buf()
    }
}

/// The data directory and conversation id of a live log; `None` for a stored
/// copy.
fn live_location(log: &Path) -> Option<(&Path, &str)> {
    let logs = log.parent()?;
    let generated = logs.parent()?;
    if !logs.ends_with("logs") || !generated.ends_with(".system_generated") {
        return None;
    }
    let conversation = generated.parent()?;
    Some((
        conversation.parent()?.parent()?,
        conversation.file_name()?.to_str()?,
    ))
}

impl Harness for Antigravity {
    fn id(&self) -> HarnessId {
        HarnessId::known("antigravity")
    }

    fn name(&self) -> &'static str {
        "Antigravity CLI"
    }

    fn sessions_root(&self) -> Option<PathBuf> {
        match std::env::var_os(DIR_ENV).filter(|dir| !dir.is_empty()) {
            Some(dir) => Some(dir.into()),
            None => Some(dirs::home_dir()?.join(".gemini").join("antigravity-cli")),
        }
    }

    /// A conversation whose workspace is unknown is listed only when every
    /// project is asked for. When that is all of them because the database
    /// cannot be read, a warning says so.
    fn list_in(&self, root: &Path, projects: &[PathBuf]) -> std::io::Result<Vec<SessionSummary>> {
        let brain = root.join("brain");
        if !brain.is_dir() {
            return Ok(Vec::new());
        }
        let wanted = Projects::new(projects);
        let conversations = workspace::read_all(root);

        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(&brain)?.flatten() {
            let Ok(id) = entry.file_name().into_string() else {
                continue;
            };
            let known = conversations.get(&id);
            let belongs = match known.and_then(|c| c.cwd.as_deref()) {
                Some(cwd) => wanted.contain(cwd),
                None => wanted.is_all(),
            };
            if !belongs || !is_valid_session_id(&id) || known.is_some_and(|c| c.is_subagent) {
                continue;
            }
            candidates.push((
                complete_log(&logs_dir(root, &id).join("transcript.jsonl")),
                known,
            ));
        }

        let mut sessions: Vec<SessionSummary> = candidates
            .into_par_iter()
            .filter_map(|(log, known)| {
                let mut summary = parse_log(&log, SUMMARY_OPTIONS).ok()?.summary;
                // A subagent is started by a system message and never gets a
                // prompt; without a database row that is the only sign.
                if known.is_none() && summary.user_turns == 0 {
                    return None;
                }
                summary.cwd = known.and_then(|c| c.cwd_text());
                Some(summary)
            })
            .collect();
        sort_newest_first(&mut sessions);
        Ok(sessions)
    }

    fn recognizes(&self, head: &[u8]) -> bool {
        log::first_key(head) == Some("step_index")
    }

    fn parse(&self, log: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession> {
        let mut parsed = parse_log(log, opts)?;
        if let Some((root, id)) = live_location(log) {
            parsed.summary.cwd = workspace::read_one(root, id).and_then(|c| c.cwd_text());
        }
        Ok(parsed)
    }

    fn last_assistant_text(&self, log: &Path, tail_bytes: u64) -> Option<String> {
        log::newest_in_tail(log, tail_bytes, b"\"PLANNER_RESPONSE\"", |record| {
            if record.get("type")?.as_str()? != "PLANNER_RESPONSE" {
                return None;
            }
            let text = record.get("content")?.as_str()?.trim();
            (!text.is_empty()).then(|| text.to_string())
        })
    }

    fn hooks(&self) -> Option<&dyn HookProtocol> {
        Some(self)
    }
}

const SUMMARY_OPTIONS: ParseOptions = ParseOptions {
    include_thinking: false,
    include_sidechains: false,
    tools: ToolDetail::None,
};

/// [`Harness::parse`] without the working directory.
fn parse_log(path: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession> {
    let (file, bytes) = log::open(path)?;
    let session_id = match live_location(path) {
        Some((_, id)) => id.to_string(),
        None => path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
    };
    let mut parsed = ParsedSession {
        summary: SessionSummary::new(Antigravity.id(), session_id, path, bytes),
        events: Vec::new(),
    };
    // The calls of the last response that have no result yet, as indices into
    // `events`.
    let mut waiting: VecDeque<usize> = VecDeque::new();
    let skipped = log::for_each_record(path, file, |record| {
        parse_step(&record, opts, &mut parsed, &mut waiting)
    });
    parsed.summary.skipped_records = skipped;
    opts.tools.retain(&mut parsed.events);
    Ok(parsed)
}

fn parse_step(
    step: &Value,
    opts: ParseOptions,
    parsed: &mut ParsedSession,
    waiting: &mut VecDeque<usize>,
) {
    let field = |key: &str| step.get(key).and_then(Value::as_str);
    let at = field("created_at")
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|d| d.with_timezone(&Utc));
    if let Some(at) = at {
        parsed.summary.saw(at);
    }
    match field("type") {
        Some("USER_INPUT") => {
            waiting.clear();
            parsed.push_user_prompt(at, typed_text(field("content").unwrap_or("")));
        }
        Some("PLANNER_RESPONSE") => {
            waiting.clear();
            if opts.include_thinking {
                parsed.push_thinking(at, field("thinking").unwrap_or(""));
            }
            parsed.push_assistant_text(at, field("content").unwrap_or(""));
            let calls = step.get("tool_calls").and_then(Value::as_array);
            for call in calls.into_iter().flatten() {
                waiting.push_back(parsed.events.len());
                parsed.events.push(Event::ToolCall {
                    at,
                    name: call
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string(),
                    target: call.get("args").and_then(|a| first_target(a, &TARGET_KEYS)),
                    ok: None,
                    result_preview: None,
                });
            }
        }
        Some("GENERIC") => {
            let Some(index) = waiting.pop_front() else {
                return;
            };
            let failed_command = step
                .get("exit_code")
                .and_then(Value::as_i64)
                .is_some_and(|code| code != 0);
            let succeeded = match field("status") {
                Some("DONE") => !failed_command,
                Some("ERROR" | "INVALID") => false,
                // Still running in the background: the outcome is not known.
                _ => return,
            };
            let preview = match field("error") {
                Some(error) => first_line_preview(error, RESULT_PREVIEW_CHARS),
                None => result_preview(field("content").unwrap_or("")),
            };
            parsed.finish_tool_call(index, succeeded, preview);
        }
        _ => {}
    }
}

/// What the person typed: agy wraps it in `<USER_REQUEST>` and appends its
/// own metadata (the time, a changed setting).
fn typed_text(content: &str) -> &str {
    let Some((_, request)) = content.split_once("<USER_REQUEST>") else {
        return content;
    };
    request
        .rsplit_once("</USER_REQUEST>")
        .map_or(request, |(typed, _)| typed)
}

/// The first line of a tool's own output, below the lines agy puts above it.
fn result_preview(content: &str) -> Option<String> {
    let own = match content.split_once("\nCommand output:\n") {
        Some((_, output)) => output,
        None => {
            let mut rest = content;
            while let Some((line, below)) = rest.split_once('\n') {
                if !line.starts_with("Created At: ") && !line.starts_with("Completed At: ") {
                    break;
                }
                rest = below;
            }
            rest
        }
    };
    first_line_preview(own, RESULT_PREVIEW_CHARS)
}

#[cfg(test)]
mod tests;
