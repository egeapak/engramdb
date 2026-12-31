//! The neutral shape every harness's log is parsed into.

use crate::text::truncate_chars;
use crate::{HarnessId, PROMPT_PREVIEW_CHARS};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Metadata for one session transcript, cheap enough to compute for every
/// session in a project before deciding which ones to digest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    /// The harness that wrote the log.
    #[serde(default, skip_serializing_if = "HarnessId::is_default")]
    pub harness: HarnessId,
    /// Session id, as the harness names the session.
    pub session_id: String,
    /// Absolute path of the log that was read.
    pub transcript_path: PathBuf,
    /// Working directory recorded *inside* the transcript. Authoritative for
    /// project attribution; `None` when no record carried one.
    pub cwd: Option<String>,
    /// Git branch recorded in the transcript, when present.
    pub git_branch: Option<String>,
    /// Timestamp of the first and last timestamped record.
    pub started_at: Option<DateTime<Utc>>,
    pub ended_at: Option<DateTime<Utc>>,
    /// Human turns (user messages that are real prompts, not tool results).
    pub user_turns: usize,
    /// Assistant messages carrying prose.
    pub assistant_turns: usize,
    /// Transcript size on disk, in bytes.
    pub bytes: u64,
    /// Truncated preview of the first human prompt — the single most useful
    /// field for deciding whether a session is worth digesting.
    pub first_prompt: Option<String>,
    /// Records dropped whole for exceeding [`MAX_RECORD_BYTES`](crate::log::MAX_RECORD_BYTES).
    ///
    /// Every other count here is then a *lower bound*, and `first_prompt` may
    /// belong to a later turn than the one the human actually opened with. The
    /// loss is unrecoverable at this layer — the bytes were never parsed — so
    /// it has to travel with the summary rather than being logged and
    /// forgotten. `serde(default)` because summaries serialized before this
    /// field existed are still read back.
    #[serde(default)]
    pub skipped_records: usize,
}

impl SessionSummary {
    /// The summary of a log nothing has been read from yet.
    pub fn new(harness: HarnessId, session_id: String, log: &Path, bytes: u64) -> Self {
        Self {
            harness,
            session_id,
            transcript_path: log.to_path_buf(),
            cwd: None,
            git_branch: None,
            started_at: None,
            ended_at: None,
            user_turns: 0,
            assistant_turns: 0,
            bytes,
            first_prompt: None,
            skipped_records: 0,
        }
    }

    /// Extend the session's time span to a record's timestamp.
    pub fn saw(&mut self, at: DateTime<Utc>) {
        self.started_at.get_or_insert(at);
        self.ended_at = Some(at);
    }
}

/// The order of every listing: newest activity first, session id as the
/// tie-break. The tie-break is load-bearing: `harvest list --limit` and the
/// indexing budget cut through this order, so it must be total and not
/// depend on `read_dir` or on which log was parsed first.
pub fn sort_newest_first(sessions: &mut [SessionSummary]) {
    sessions.sort_by(|a, b| {
        b.ended_at
            .cmp(&a.ended_at)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
}

/// One normalized, harvest-relevant event from a transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    /// A human prompt.
    UserPrompt {
        at: Option<DateTime<Utc>>,
        text: String,
    },
    /// Assistant prose (the `text` blocks, not tool calls).
    AssistantText {
        at: Option<DateTime<Utc>>,
        text: String,
    },
    /// Assistant reasoning. Off by default: verbose, and its conclusions
    /// almost always resurface in the prose or the actions that follow.
    Thinking {
        at: Option<DateTime<Utc>>,
        text: String,
    },
    /// A tool invocation reduced to name + target, with the outcome of its
    /// result if one was found.
    ToolCall {
        at: Option<DateTime<Utc>>,
        name: String,
        /// Short human-readable target (file path, command, pattern, …).
        target: Option<String>,
        /// `Some(false)` when the result was flagged as an error, `Some(true)`
        /// on success, `None` when no matching result was found (the session
        /// ended, or the call was rejected).
        ok: Option<bool>,
        /// First-line preview of the result.
        result_preview: Option<String>,
    },
}

impl Event {
    /// Timestamp, when the source record carried one.
    pub fn at(&self) -> Option<DateTime<Utc>> {
        match self {
            Event::UserPrompt { at, .. }
            | Event::AssistantText { at, .. }
            | Event::Thinking { at, .. }
            | Event::ToolCall { at, .. } => *at,
        }
    }
}

/// How much of the tool trace a consumer wants.
///
/// A three-state axis rather than the `bool` it replaced, because the search
/// index needs a third disposition the bool could not express: drop the tool
/// noise that dilutes an embedding, but keep every *failure* and the error
/// text behind it. "This command failed and that one worked" is frequently the
/// durable lesson, and it is more true of search than of an agent's read —
/// "why did the build break in July" is a question about a failure.
///
/// Two booleans would encode the same three states plus an illegal fourth, so
/// this is an enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolDetail {
    /// Every tool call, successful or not.
    All,
    /// Only calls whose result came back an error. A call whose result never
    /// arrived (`ok == None` — the session was cut off mid-call) is *not* a
    /// known failure and is dropped with the rest.
    FailuresOnly,
    /// No tool calls at all: prompts and prose only.
    None,
}

/// What to keep when parsing a transcript.
#[derive(Debug, Clone, Copy)]
pub struct ParseOptions {
    /// Include assistant reasoning blocks. Default `false`.
    pub include_thinking: bool,
    /// Include subagent (`isSidechain`) turns. Default `false`: subagents
    /// report their findings back into the main thread, so their raw turns
    /// are mostly duplicate volume.
    pub include_sidechains: bool,
    /// Which tool calls survive. Default [`ToolDetail::All`] — the sequence of
    /// actions is often where a convention or hazard is visible.
    pub tools: ToolDetail,
}

impl ToolDetail {
    /// Drop the calls this detail leaves out. Run it after the whole log: a
    /// call's outcome only arrives with its result, several records later.
    pub fn retain(self, events: &mut Vec<Event>) {
        match self {
            Self::All => {}
            Self::FailuresOnly => {
                events.retain(|e| !matches!(e, Event::ToolCall { ok, .. } if *ok != Some(false)))
            }
            Self::None => events.retain(|e| !matches!(e, Event::ToolCall { .. })),
        }
    }
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            include_thinking: false,
            include_sidechains: false,
            tools: ToolDetail::All,
        }
    }
}

/// A parsed transcript: metadata plus its normalized event stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedSession {
    pub summary: SessionSummary,
    pub events: Vec<Event>,
}

impl ParsedSession {
    /// Record a human prompt, keeping the first one for the preview. The
    /// caller has already dropped what the harness itself wrote.
    pub fn push_user_prompt(&mut self, at: Option<DateTime<Utc>>, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.summary.user_turns += 1;
        if self.summary.first_prompt.is_none() {
            self.summary.first_prompt = Some(truncate_chars(text, PROMPT_PREVIEW_CHARS));
        }
        self.events.push(Event::UserPrompt {
            at,
            text: text.to_string(),
        });
    }

    /// Record assistant prose.
    pub fn push_assistant_text(&mut self, at: Option<DateTime<Utc>>, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.summary.assistant_turns += 1;
        self.events.push(Event::AssistantText {
            at,
            text: text.to_string(),
        });
    }

    /// Record assistant reasoning.
    pub fn push_thinking(&mut self, at: Option<DateTime<Utc>>, text: &str) {
        let text = text.trim();
        if !text.is_empty() {
            self.events.push(Event::Thinking {
                at,
                text: text.to_string(),
            });
        }
    }

    /// Set the outcome of the tool call at `index` in `events`.
    pub fn finish_tool_call(&mut self, index: usize, succeeded: bool, preview: Option<String>) {
        if let Some(Event::ToolCall {
            ok, result_preview, ..
        }) = self.events.get_mut(index)
        {
            *ok = Some(succeeded);
            *result_preview = preview;
        }
    }
}
