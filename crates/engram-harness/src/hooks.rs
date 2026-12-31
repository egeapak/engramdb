//! Hook events between a harness's own protocol and EngramDB's.
//!
//! `engramdb hook <event>` reads and prints the JSON Claude Code uses. A
//! harness whose hooks speak another protocol translates at the edge
//! (`engramdb hook --harness <id> <event>`), so the handlers know one shape.

use std::path::PathBuf;

/// `reason` of a `session-end` event that only ends a turn: the transcript
/// is copied and the session's state is kept. For a harness that has no event
/// for the end of a session.
pub const TURN_END: &str = "turn_end";

/// An event in EngramDB's own shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookInput {
    /// The event JSON the handlers parse.
    pub json: String,
    /// The session's working directory, for a harness that does not run its
    /// hooks there.
    pub dir: Option<PathBuf>,
}

/// A harness's hook protocol. `event` is the `engramdb hook` subcommand.
pub trait HookProtocol: Sync {
    /// Translate the event read from stdin. `None` when there is nothing to
    /// do for it.
    fn input(&self, event: &str, stdin: &str) -> Option<HookInput>;

    /// What to print, given the document the handler produced, if any.
    fn output(&self, event: &str, document: Option<&str>) -> String;
}
