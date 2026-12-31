//! The checks every adapter passes against its own invented fixture.
//!
//! An adapter's test writes one conversation in its harness's real log format
//! under a sessions root, once for a project and once for a sibling whose
//! name the project's is a prefix of, and calls [`check`].

use crate::{log, Event, Harness, ParseOptions, SessionSummary, ToolDetail};
use std::path::{Path, PathBuf};

/// The human's first and second prompts.
pub const PROMPTS: [&str; 2] = [
    "Add a parser for the widget format",
    "Now run the widget tests",
];
/// What the assistant answers, in order.
pub const REPLIES: [&str; 2] = ["The widget parser is in place.", "One widget test fails."];
/// The target of the tool call that succeeds, between the first prompt and
/// the first reply.
pub const READ_TARGET: &str = "src/widget.rs";
/// The target of the shell command that fails, between the second prompt and
/// the second reply, and the first line of its error.
pub const FAILED_COMMAND: &str = "widget-test --all";
pub const FAILURE: &str = "error: widget 3 is upside down";

/// Fresh directories for a fixture. The project directories are canonical.
pub struct Dirs {
    _tmp: tempfile::TempDir,
    pub root: PathBuf,
    pub project: PathBuf,
    pub sibling: PathBuf,
}

impl Dirs {
    pub fn new() -> Self {
        let tmp = tempfile::TempDir::new().expect("temp dir");
        let base = tmp.path().canonicalize().expect("canonical temp dir");
        let dirs = Self {
            root: base.join("logs"),
            project: base.join("repo"),
            sibling: base.join("repo-other"),
            _tmp: tmp,
        };
        for dir in [&dirs.root, &dirs.project.join("sub"), &dirs.sibling] {
            std::fs::create_dir_all(dir).expect("fixture dir");
        }
        dirs
    }
}

impl Default for Dirs {
    fn default() -> Self {
        Self::new()
    }
}

/// Which session ids the adapter's fixture wrote.
pub struct Written<'a> {
    /// The conversation above, recorded in the project's `sub` directory,
    /// with a line that is not JSON somewhere in the middle.
    pub ours: &'a str,
    /// Any later conversation recorded in the sibling directory.
    pub theirs: &'a str,
}

/// Assert everything [`Harness`] promises, on one written fixture.
#[track_caller]
pub fn check(harness: &dyn Harness, dirs: &Dirs, written: &Written<'_>) {
    let list = |projects: &[PathBuf]| -> Vec<SessionSummary> {
        harness.list_in(&dirs.root, projects).expect("list_in")
    };
    let ids = |found: &[SessionSummary]| -> Vec<String> {
        found.iter().map(|s| s.session_id.clone()).collect()
    };

    assert_eq!(
        ids(&list(&[])),
        [written.theirs, written.ours],
        "every project, newest first"
    );
    let found = list(std::slice::from_ref(&dirs.project));
    assert_eq!(ids(&found), [written.ours], "the project's own only");
    assert!(
        list(&[dirs.root.join("elsewhere")]).is_empty(),
        "a project nothing ran in"
    );
    assert!(
        harness
            .list_in(&dirs.root.join("missing"), &[])
            .expect("a missing root is not an error")
            .is_empty(),
        "a harness that never ran here"
    );

    let summary = &found[0];
    assert_eq!(summary.harness, harness.id());
    assert!(crate::text::is_valid_session_id(&summary.session_id));
    assert_eq!(
        summary.cwd.as_deref().map(Path::new),
        Some(dirs.project.join("sub").as_path())
    );
    assert_eq!(summary.user_turns, 2);
    assert_eq!(summary.assistant_turns, 2);
    assert_eq!(summary.first_prompt.as_deref(), Some(PROMPTS[0]));
    assert!(summary.started_at.is_some() && summary.started_at < summary.ended_at);
    assert_eq!(summary.skipped_records, 0);

    let live = &summary.transcript_path;
    let head = log::head(live).expect("head");
    assert!(harness.recognizes(&head), "recognizes its own log");

    let parse = |path: &Path, tools: ToolDetail| {
        let opts = ParseOptions {
            tools,
            ..ParseOptions::default()
        };
        harness.parse(path, opts).expect("parse")
    };
    let all = parse(live, ToolDetail::All);
    assert_eq!(
        outline(&all.events),
        [
            format!("user {}", PROMPTS[0]),
            format!("tool {READ_TARGET} Some(true)"),
            format!("assistant {}", REPLIES[0]),
            format!("user {}", PROMPTS[1]),
            format!("tool {FAILED_COMMAND} Some(false)"),
            format!("assistant {}", REPLIES[1]),
        ]
    );
    let failure = all.events.iter().find_map(|e| match e {
        Event::ToolCall {
            ok: Some(false),
            result_preview,
            ..
        } => result_preview.as_deref(),
        _ => None,
    });
    assert_eq!(failure, Some(FAILURE), "the error text of a failed call");
    assert_eq!(parse(live, ToolDetail::FailuresOnly).events.len(), 5);
    assert_eq!(parse(live, ToolDetail::None).events.len(), 4);

    assert_eq!(
        harness.last_assistant_text(live, 1 << 20).as_deref(),
        Some(REPLIES[1])
    );
    assert_eq!(harness.last_assistant_text(live, 5), None, "tail bound");

    // A stored copy is the same bytes under `<session id>.jsonl`.
    let copy = dirs.root.with_file_name(format!("{}.jsonl", written.ours));
    std::fs::copy(live, &copy).expect("copy");
    let copied = parse(&copy, ToolDetail::All);
    assert_eq!(copied.summary.session_id, written.ours);
    assert_eq!(copied.summary.harness, harness.id());
    assert_eq!(outline(&copied.events), outline(&all.events));

    // Written by another program: cut mid-record, it still parses.
    std::fs::write(&copy, &head[..head.len() - 10]).expect("cut");
    parse(&copy, ToolDetail::All);
}

fn outline(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .map(|e| match e {
            Event::UserPrompt { text, .. } => format!("user {text}"),
            Event::AssistantText { text, .. } => format!("assistant {text}"),
            Event::Thinking { text, .. } => format!("thinking {text}"),
            Event::ToolCall { target, ok, .. } => {
                format!("tool {} {ok:?}", target.as_deref().unwrap_or("-"))
            }
        })
        .collect()
}
