//! What EngramDB needs to know about a coding harness (Claude Code and the
//! like) to read its session logs, as one trait: [`Harness`].
//!
//! Each harness has its own adapter crate (`engram-harness-<name>`) that
//! turns its log format into the neutral types here. The adapters are listed
//! in one place, `engram_storage::harnesses`; nothing else names one. How to
//! add a harness: `docs/contributors/harnesses.md`.
//!
//! A leaf: it depends on no EngramDB crate. Budgeting, redaction and
//! rendering are policy and live above it, in `ops::harvest`.

mod hooks;
mod id;
pub mod log;
pub mod project;
mod session;
pub mod text;

#[cfg(feature = "conformance")]
pub mod conformance;

pub use hooks::{HookInput, HookProtocol, TURN_END};
pub use id::HarnessId;
pub use session::{
    sort_newest_first, Event, ParseOptions, ParsedSession, SessionSummary, ToolDetail,
};

use std::path::{Path, PathBuf};

/// Preview length for the first user prompt shown in a session listing.
pub const PROMPT_PREVIEW_CHARS: usize = 160;

/// Preview length kept from a tool result. Enough for a one-line error or a
/// short success line; anything longer is noise for harvesting purposes.
pub const RESULT_PREVIEW_CHARS: usize = 200;

/// One coding harness: where its session logs are and how to read them.
pub trait Harness: Send + Sync {
    /// The id recorded with a session. Stored and replicated, so it never
    /// changes once released.
    fn id(&self) -> HarnessId;

    /// The harness's name as its users know it.
    fn name(&self) -> &'static str;

    /// The directory [`list_in`](Self::list_in) searches on this machine,
    /// whether or not it exists. `None` when there is no home directory.
    fn sessions_root(&self) -> Option<PathBuf>;

    /// The sessions under `root` that belong to one of `projects` (all of
    /// them when `projects` is empty), newest activity first
    /// ([`sort_newest_first`]).
    ///
    /// A session belongs to the project that holds the working directory the
    /// harness *recorded* ([`project::Projects`]); an encoded directory name
    /// may only skip files. Subagents' own logs are left out: what they found
    /// is in the session that started them. A `root` that does not exist is
    /// an empty list, because the harness may never have run here.
    fn list_in(&self, root: &Path, projects: &[PathBuf]) -> std::io::Result<Vec<SessionSummary>>;

    /// Whether a log that starts with `head` (up to [`log::HEAD_BYTES`]) was
    /// written by this harness. The only thing that identifies a stored copy
    /// whose reference names no harness.
    fn recognizes(&self, head: &[u8]) -> bool;

    /// Parse one log, live or a stored copy named `<session id>.jsonl`; both
    /// must give the same session id and events.
    ///
    /// Lenient: a record that is not valid JSON or has an unexpected shape is
    /// skipped, because a live log may end mid-write.
    fn parse(&self, log: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession>;

    /// The newest assistant text of the main session in the last `tail_bytes`
    /// of the log. Runs on every prompt, so it must not read more than that.
    fn last_assistant_text(&self, log: &Path, tail_bytes: u64) -> Option<String>;

    /// How this harness's hooks differ from Claude Code's, whose JSON
    /// `engramdb hook` speaks. `None` when they do not, or when the harness's
    /// plugin already sends that JSON.
    fn hooks(&self) -> Option<&dyn HookProtocol> {
        None
    }

    /// The metadata of one log.
    fn summarize(&self, log: &Path) -> std::io::Result<SessionSummary> {
        // The full parse with tools and thinking off: the event vector stays
        // small and the counts come out identical.
        let opts = ParseOptions {
            include_thinking: false,
            include_sidechains: false,
            tools: ToolDetail::None,
        };
        Ok(self.parse(log, opts)?.summary)
    }
}
