//! pi: session logs.
//!
//! ```text
//! ~/.pi/agent/sessions/--<encoded cwd>--/<timestamp>_<session id>.jsonl
//! ```
//!
//! Checked against pi 1.12.0 (session format 3). The first record is a
//! header with the session's `id` and `cwd`; `message` records follow. Every
//! other record (model changes, usage, extension state, compaction) is pi's
//! own bookkeeping and is not kept.
//!
//! Records form a tree through `id` / `parentId`: going back with `/tree`
//! starts a new branch in the same file. All branches are read, in the order
//! they were written, because an abandoned attempt is often the lesson.
//!
//! Extensions that run subagents keep the subagents' sessions in deeper
//! directories, which neither pi's own session list nor this adapter reads.
//! pi records no git branch.

use chrono::{DateTime, Utc};
use engram_harness::project::Projects;
use engram_harness::text::{first_line_preview, first_target, is_valid_session_id};
use engram_harness::{
    log, sort_newest_first, Event, Harness, HarnessId, ParseOptions, ParsedSession, SessionSummary,
    ToolDetail, RESULT_PREVIEW_CHARS,
};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// pi's own variables for its config directory and its session directory.
pub const AGENT_DIR_ENV: &str = "PI_CODING_AGENT_DIR";
pub const SESSION_DIR_ENV: &str = "PI_CODING_AGENT_SESSION_DIR";

/// The arguments that name what a tool call is about, most specific first.
const TARGET_KEYS: [&str; 6] = ["path", "command", "pattern", "url", "query", "description"];

/// The pi adapter.
pub struct Pi;

fn env_dir(name: &str) -> Option<PathBuf> {
    let value = std::env::var(name).ok()?;
    let dir = value.trim();
    match dir.strip_prefix("~/") {
        Some(below_home) => Some(dirs::home_dir()?.join(below_home)),
        None => (!dir.is_empty()).then(|| dir.into()),
    }
}

impl Harness for Pi {
    fn id(&self) -> HarnessId {
        HarnessId::known("pi")
    }

    fn name(&self) -> &'static str {
        "pi"
    }

    fn sessions_root(&self) -> Option<PathBuf> {
        env_dir(SESSION_DIR_ENV).or_else(|| {
            let agent = match env_dir(AGENT_DIR_ENV) {
                Some(dir) => dir,
                None => dirs::home_dir()?.join(".pi").join("agent"),
            };
            Some(agent.join("sessions"))
        })
    }

    /// Reads the logs in `root` itself (a custom session directory is flat)
    /// and in its direct subdirectories (the default layout). Only the header
    /// is read of a session of another project.
    fn list_in(&self, root: &Path, projects: &[PathBuf]) -> std::io::Result<Vec<SessionSummary>> {
        if !root.is_dir() {
            return Ok(Vec::new());
        }
        let wanted = Projects::new(projects);
        let mut logs = Vec::new();
        for entry in std::fs::read_dir(root)?.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let inner = std::fs::read_dir(&path).into_iter().flatten().flatten();
                logs.extend(inner.map(|e| e.path()));
            } else {
                logs.push(path);
            }
        }
        logs.retain(|p| p.extension().is_some_and(|e| e == "jsonl"));

        let mut sessions: Vec<SessionSummary> = logs
            .into_par_iter()
            .filter_map(|log| {
                let header = Header::parse(&log::head(&log).ok()?)?;
                wanted
                    .contain(Path::new(&header.cwd))
                    .then(|| self.summarize(&log).ok())?
            })
            .collect();
        sort_newest_first(&mut sessions);
        Ok(sessions)
    }

    fn recognizes(&self, head: &[u8]) -> bool {
        Header::parse(head).is_some()
    }

    fn parse(&self, path: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession> {
        let (file, bytes) = log::open(path)?;
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut parsed = ParsedSession {
            summary: SessionSummary::new(self.id(), stem, path, bytes),
            events: Vec::new(),
        };
        // toolCall id -> index into `events`.
        let mut pending: HashMap<String, usize> = HashMap::new();
        let skipped = log::for_each_record(path, file, |record| {
            parse_record(&record, opts, &mut parsed, &mut pending)
        });
        parsed.summary.skipped_records = skipped;
        opts.tools.retain(&mut parsed.events);
        Ok(parsed)
    }

    fn last_assistant_text(&self, path: &Path, tail_bytes: u64) -> Option<String> {
        log::newest_in_tail(path, tail_bytes, b"\"assistant\"", |record| {
            let message = record.get("message")?;
            if message.get("role")?.as_str()? != "assistant" {
                return None;
            }
            let text = text_of(message.get("content")?);
            (!text.trim().is_empty()).then(|| text.trim().to_string())
        })
    }
}

/// The first record of every log.
struct Header {
    cwd: String,
}

impl Header {
    /// From the start of a log, or a whole record.
    fn parse(head: &[u8]) -> Option<Self> {
        let line = head.split(|b| *b == b'\n').next()?;
        Self::of(&serde_json::from_slice(line).ok()?)
    }

    fn of(record: &Value) -> Option<Self> {
        if record.get("type")?.as_str()? != "session" {
            return None;
        }
        Some(Self {
            cwd: record.get("cwd")?.as_str()?.to_string(),
        })
    }
}

/// The text blocks of a message's content, which is a string or a list.
fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text")?.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn parse_record(
    record: &Value,
    opts: ParseOptions,
    parsed: &mut ParsedSession,
    pending: &mut HashMap<String, usize>,
) {
    let at = record
        .get("timestamp")
        .and_then(Value::as_str)
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|d| d.with_timezone(&Utc));
    if let Some(at) = at {
        parsed.summary.saw(at);
    }
    if let Some(header) = Header::of(record) {
        // Only the first one counts: it is what attributed the session.
        if parsed.summary.cwd.is_some() {
            return;
        }
        parsed.summary.cwd = Some(header.cwd);
        let id = record.get("id").and_then(Value::as_str);
        if let Some(id) = id.filter(|id| is_valid_session_id(id)) {
            parsed.summary.session_id = id.to_string();
        }
        return;
    }
    let Some(message) = record.get("message") else {
        return;
    };
    let field = |key: &str| message.get(key).and_then(Value::as_str);
    let content = message.get("content").unwrap_or(&Value::Null);
    match field("role") {
        Some("user") => parsed.push_user_prompt(at, typed_text(&text_of(content))),
        Some("assistant") => {
            for block in content.as_array().into_iter().flatten() {
                parse_block(block, at, opts, parsed, pending);
            }
        }
        Some("toolResult") => {
            let Some(index) = field("toolCallId").and_then(|id| pending.remove(id)) else {
                return;
            };
            let failed = message.get("isError").and_then(Value::as_bool) == Some(true);
            let preview = first_line_preview(&text_of(content), RESULT_PREVIEW_CHARS);
            parsed.finish_tool_call(index, !failed, preview);
        }
        _ => {}
    }
}

fn parse_block(
    block: &Value,
    at: Option<DateTime<Utc>>,
    opts: ParseOptions,
    parsed: &mut ParsedSession,
    pending: &mut HashMap<String, usize>,
) {
    let field = |key: &str| block.get(key).and_then(Value::as_str);
    match field("type") {
        Some("text") => parsed.push_assistant_text(at, field("text").unwrap_or("")),
        Some("thinking") if opts.include_thinking => {
            parsed.push_thinking(at, field("thinking").unwrap_or(""))
        }
        Some("toolCall") if opts.tools != ToolDetail::None => {
            if let Some(id) = field("id") {
                pending.insert(id.to_string(), parsed.events.len());
            }
            parsed.events.push(Event::ToolCall {
                at,
                name: field("name").unwrap_or("unknown").to_string(),
                target: block
                    .get("arguments")
                    .and_then(|a| first_target(a, &TARGET_KEYS)),
                ok: None,
                result_preview: None,
            });
        }
        _ => {}
    }
}

/// What the person typed: `/skill:name text` is recorded as the whole skill
/// file in a `<skill>` block, with their text below it.
fn typed_text(text: &str) -> &str {
    if !text.starts_with("<skill name=\"") {
        return text;
    }
    match text.split_once("\n</skill>") {
        Some((_, typed)) => typed,
        None => text,
    }
}

#[cfg(test)]
mod tests;
