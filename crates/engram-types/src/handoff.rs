//! Handoff memories: the write-once [`HandoffMeta`] a handoff carries, and
//! the names of its origins and close reasons.
//!
//! A handoff is a memory of type [`crate::MemoryType::Handoff`]. Its parts
//! are `##` sections in `content`; this module holds only the small
//! structured part that the handoff commands fill in at save and never
//! change. The links between handoffs are separate memory fields
//! (`predecessors`, `successors`), as are `loaded_by_sessions`, `closed_at`
//! and `closed_reason`, so that each one merges on its own in the op log.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// What a handoff records about where and how it was saved. Written once,
/// at save, and never changed: the op log never sends a change to it after
/// the memory's `create` (`oplog::convert::WRITE_ONCE_FIELDS`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandoffMeta {
    /// The `adjective-verbing-noun` name a person types to load it.
    pub name: String,
    /// The git branch it was saved on; `None` outside a git checkout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// The branch the work is based on, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_branch: Option<String>,
    /// The commit `HEAD` named at save.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    /// The working tree at save: `clean`, `uncommitted` or `staged`. A
    /// string, so a newer binary's value round-trips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Commits on the branch since its base, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commits_since_base: Option<u32>,
    /// When it was saved.
    pub saved_at: DateTime<Utc>,
    /// The session that saved it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// The task name `task_current` had set, if any. Kept here only, never
    /// in `valid_while.origin_task`, so task completion and promotion never
    /// touch a handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// Who wrote it: [`HandoffMeta::ORIGIN_AGENT`], `auto`, `human` or
    /// `import`. A string, so a newer binary's value round-trips.
    pub origin: String,
    /// The op-log device id of the device that saved it, when sync is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// An automatic draft (plan D10) has no predecessors, so it never hides
    /// a handoff an agent wrote; these are the ones it would have named. A
    /// save that continues the draft continues these too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draft_predecessors: Vec<String>,
    /// Keys a newer binary wrote that this one does not know, kept verbatim
    /// so a rewrite of the file never drops them.
    #[serde(flatten, default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl HandoffMeta {
    /// Written by an agent through `handoff save`.
    pub const ORIGIN_AGENT: &'static str = "agent";
    /// An automatic draft built from a session's transcript.
    pub const ORIGIN_AUTO: &'static str = "auto";
    /// Written by a person.
    pub const ORIGIN_HUMAN: &'static str = "human";
    /// Imported from a handoff file.
    pub const ORIGIN_IMPORT: &'static str = "import";

    /// A handoff saved now under `name` by `origin`, with nothing else known.
    pub fn new(name: impl Into<String>, origin: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            branch: None,
            base_branch: None,
            head: None,
            status: None,
            commits_since_base: None,
            saved_at: Utc::now(),
            session_id: None,
            task: None,
            origin: origin.into(),
            device: None,
            draft_predecessors: Vec::new(),
            extra: Map::new(),
        }
    }
}

/// The reasons `handoff close` records.
pub mod close_reason {
    /// The work is done.
    pub const FINISHED: &str = "finished";
    /// The branch was merged.
    pub const MERGED: &str = "merged";
    /// A newer handoff replaces it.
    pub const SUPERSEDED: &str = "superseded";
    /// The work was dropped.
    pub const ABANDONED: &str = "abandoned";
    /// An archived file of the handoff plugin, brought in by `handoff
    /// import`. Not one `handoff close` takes.
    pub const ARCHIVED: &str = "archived";
    /// Every reason `handoff close` takes, in this order.
    pub const ALL: [&str; 4] = [FINISHED, MERGED, SUPERSEDED, ABANDONED];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_keys_round_trip() {
        let json = serde_json::json!({
            "name": "fuzzy-sleeping-peach",
            "saved_at": "2026-12-16T10:00:00Z",
            "origin": "agent",
            "from_the_future": {"a": 1},
        });
        let meta: HandoffMeta = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(
            meta.extra.get("from_the_future"),
            Some(&json["from_the_future"])
        );
        assert_eq!(serde_json::to_value(&meta).unwrap(), json);
    }
}
