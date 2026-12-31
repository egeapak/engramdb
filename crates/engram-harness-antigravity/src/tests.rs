use super::*;
use engram_harness::conformance::{self as c, Dirs, Written};
use engram_harness::TURN_END;
use serde_json::json;

/// agy's summary database with one row per (conversation, workspace, parent).
fn write_database(root: &Path, rows: &[(&str, &Path, &str)]) {
    let db = rusqlite::Connection::open(root.join(SUMMARY_DB)).unwrap();
    db.execute_batch(
        "CREATE TABLE conversation_summaries (
             conversation_id text PRIMARY KEY,
             workspace_uris text NOT NULL,
             parent_conversation_id text NOT NULL DEFAULT '')",
    )
    .unwrap();
    for (id, workspace, parent) in rows {
        let path = workspace.to_string_lossy().replace('\\', "/");
        let uri = format!("file://{}{path}", if cfg!(windows) { "/" } else { "" });
        db.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3)",
            [*id, &json!([uri]).to_string(), *parent],
        )
        .unwrap();
    }
}

fn write_log(root: &Path, id: &str, lines: &[String]) -> PathBuf {
    let dir = logs_dir(root, id);
    std::fs::create_dir_all(&dir).unwrap();
    let log = dir.join("transcript_full.jsonl");
    std::fs::write(&log, lines.join("\n") + "\n").unwrap();
    log
}

/// Steps in the shape agy writes, a minute apart.
struct Steps {
    day: u32,
    lines: Vec<String>,
}

impl Steps {
    fn on_day(day: u32) -> Self {
        Self {
            day,
            lines: Vec::new(),
        }
    }

    fn push(&mut self, source: &str, kind: &str, status: &str, more: Value) {
        let index = self.lines.len();
        let mut step = json!({
            "step_index": index, "source": source, "type": kind, "status": status,
            "created_at": format!("2026-07-{:02}T10:{index:02}:00Z", self.day),
        });
        for (key, value) in more.as_object().unwrap() {
            step[key] = value.clone();
        }
        self.lines.push(step.to_string());
    }

    fn prompt(&mut self, text: &str) {
        let content = format!(
            "<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n\
             The current local time is noon.\n</ADDITIONAL_METADATA>"
        );
        self.push(
            "USER_EXPLICIT",
            "USER_INPUT",
            "DONE",
            json!({ "content": content }),
        );
    }

    fn calls(&mut self, calls: Value) {
        self.push(
            "MODEL",
            "PLANNER_RESPONSE",
            "DONE",
            json!({ "tool_calls": calls }),
        );
    }

    fn reply(&mut self, text: &str) {
        self.push(
            "MODEL",
            "PLANNER_RESPONSE",
            "DONE",
            json!({ "content": text }),
        );
    }

    fn result(&mut self, status: &str, body: &str, more: Value) {
        let mut fields = more;
        fields["content"] =
            format!("Created At: 2026-07-01T10:00:00Z\nCompleted At: 2026-07-01T10:00:01Z\n{body}")
                .into();
        self.push("MODEL", "GENERIC", status, fields);
    }
}

fn conversation(day: u32) -> Vec<String> {
    let mut steps = Steps::on_day(day);
    steps.prompt(c::PROMPTS[0]);
    steps.calls(
        json!([{ "name": "read_file", "args": { "Path": c::READ_TARGET, "StartLine": 1 } }]),
    );
    steps.result("DONE", "contents", json!({}));
    steps.reply(c::REPLIES[0]);
    steps.push(
        "SYSTEM",
        "SYSTEM_MESSAGE",
        "DONE",
        json!({ "content": "The following is not a prompt" }),
    );
    steps.prompt(c::PROMPTS[1]);
    steps.calls(json!([{ "name": "run_command", "args": { "CommandLine": c::FAILED_COMMAND } }]));
    steps.result(
        "DONE",
        &format!(
            "Command failed with code 2\n\nCommand output:\n{}\nmore",
            c::FAILURE
        ),
        json!({ "exit_code": 2 }),
    );
    steps.reply(c::REPLIES[1]);
    steps.lines.insert(3, "not json".into());
    steps.lines
}

#[test]
fn conforms() {
    let dirs = Dirs::new();
    write_log(&dirs.root, "ours", &conversation(1));
    write_log(&dirs.root, "theirs", &conversation(2));
    write_database(
        &dirs.root,
        &[
            ("ours", &dirs.project.join("sub"), ""),
            ("theirs", &dirs.sibling, ""),
        ],
    );
    let written = Written {
        ours: "ours",
        theirs: "theirs",
    };
    c::check(&Antigravity, &dirs, &written);
}

#[test]
fn a_subagent_is_not_listed_with_or_without_a_database_row() {
    let dirs = Dirs::new();
    let mut subagent = Steps::on_day(3);
    subagent.push(
        "SYSTEM",
        "SYSTEM_MESSAGE",
        "DONE",
        json!({ "content": "Do a part" }),
    );
    subagent.reply("done");
    write_log(&dirs.root, "main", &conversation(1));
    write_log(&dirs.root, "listed-child", &subagent.lines);
    write_log(&dirs.root, "unlisted-child", &subagent.lines);
    write_database(
        &dirs.root,
        &[
            ("main", &dirs.project, ""),
            ("listed-child", &dirs.project, "main"),
        ],
    );
    let found = Antigravity.list_in(&dirs.root, &[]).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].session_id, "main");
}

/// Without the database no session can be matched to a project, and none is
/// guessed.
#[test]
fn an_unreadable_database_attributes_nothing() {
    let dirs = Dirs::new();
    write_log(&dirs.root, "main", &conversation(1));
    std::fs::write(dirs.root.join(SUMMARY_DB), "not a database").unwrap();
    let project = std::slice::from_ref(&dirs.project);
    assert!(Antigravity.list_in(&dirs.root, project).unwrap().is_empty());
    let all = Antigravity.list_in(&dirs.root, &[]).unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].cwd, None);
}

/// A NULL is an empty value, and a row that does not decode costs only its
/// own conversation.
#[test]
fn one_bad_row_does_not_hide_the_others() {
    let dirs = Dirs::new();
    for id in ["good", "no-parent", "no-workspace", "undecodable"] {
        write_log(&dirs.root, id, &conversation(1));
    }
    let db = rusqlite::Connection::open(dirs.root.join(SUMMARY_DB)).unwrap();
    db.execute_batch(
        "CREATE TABLE conversation_summaries (
             conversation_id text, workspace_uris text, parent_conversation_id text)",
    )
    .unwrap();
    let path = dirs.project.to_string_lossy().replace('\\', "/");
    let uri = json!([format!(
        "file://{}{path}",
        if cfg!(windows) { "/" } else { "" }
    )])
    .to_string();
    for (id, uris, parent) in [
        ("good", Some(&uri), Some("")),
        ("no-parent", Some(&uri), None),
        ("no-workspace", None, Some("")),
    ] {
        db.execute(
            "INSERT INTO conversation_summaries VALUES (?1, ?2, ?3)",
            rusqlite::params![id, uris, parent],
        )
        .unwrap();
    }
    db.execute_batch("INSERT INTO conversation_summaries VALUES ('undecodable', x'ff00', x'ff')")
        .unwrap();
    drop(db);

    let ids = |projects: &[PathBuf]| {
        let found = Antigravity.list_in(&dirs.root, projects).unwrap();
        let mut ids: Vec<_> = found.into_iter().map(|s| s.session_id).collect();
        ids.sort();
        ids
    };
    assert_eq!(
        ids(std::slice::from_ref(&dirs.project)),
        ["good", "no-parent"]
    );
    assert_eq!(
        ids(&[]),
        ["good", "no-parent", "no-workspace", "undecodable"]
    );
}

/// Reading a database agy left in WAL mode creates no file beside it, and a
/// row that is still only in the log is seen.
#[test]
fn the_database_is_read_without_writing_and_with_its_log() {
    let dirs = Dirs::new();
    write_log(&dirs.root, "main", &conversation(1));
    write_database(&dirs.root, &[("other", &dirs.sibling, "")]);
    let path = dirs.root.join(SUMMARY_DB);
    let writer = rusqlite::Connection::open(&path).unwrap();
    writer.pragma_update(None, "journal_mode", "wal").unwrap();
    drop(writer);

    let files = || {
        let mut names: Vec<_> = std::fs::read_dir(&dirs.root)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let before = files();
    assert_eq!(workspace::read_all(&dirs.root).len(), 1);
    assert_eq!(files(), before);

    let writer = rusqlite::Connection::open(&path).unwrap();
    let uri = format!("[\"file://{}\"]", dirs.project.display());
    writer
        .execute(
            "INSERT INTO conversation_summaries VALUES ('main', ?1, '')",
            [uri],
        )
        .unwrap();
    assert!(
        std::fs::metadata(dirs.root.join(format!("{SUMMARY_DB}-wal")))
            .unwrap()
            .len()
            > 0
    );
    assert!(workspace::read_one(&dirs.root, "main").is_some());
}

/// Results name no call: they are matched by order, a failed one takes its
/// `error`, and one still running has no outcome yet.
#[test]
fn results_are_matched_to_calls_by_order() {
    let dirs = Dirs::new();
    let mut steps = Steps::on_day(1);
    steps.prompt("go");
    steps.calls(json!([
        { "name": "read_file", "args": { "Path": "a" } },
        { "name": "edit_file", "args": { "Path": "b" } },
        { "name": "run_command", "args": { "CommandLine": "sleep 9" } },
        { "name": "update_steps", "args": { "steps": [] } },
    ]));
    steps.result("DONE", "text of a", json!({}));
    steps.result(
        "ERROR",
        "Encountered error",
        json!({ "error": "target not found\nhint" }),
    );
    steps.result("RUNNING", "Task started", json!({}));
    // A response with no result for its last call.
    steps.reply("done");
    let log = write_log(&dirs.root, "s", &steps.lines);
    let parsed = Antigravity.parse(&log, ParseOptions::default()).unwrap();
    let calls: Vec<_> = parsed
        .events
        .iter()
        .filter_map(|e| match e {
            Event::ToolCall {
                target,
                ok,
                result_preview,
                ..
            } => Some((target.as_deref(), *ok, result_preview.as_deref())),
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        [
            (Some("a"), Some(true), Some("text of a")),
            (Some("b"), Some(false), Some("target not found")),
            (Some("sleep 9"), None, None),
            (None, None, None),
        ]
    );
}

#[test]
fn a_prompt_is_only_what_was_typed() {
    assert_eq!(typed_text("plain").trim(), "plain");
    assert_eq!(
        typed_text("<USER_REQUEST>\nwhat is </USER_REQUEST>?\n</USER_REQUEST>\n<X>").trim(),
        "what is </USER_REQUEST>?"
    );
    assert_eq!(typed_text("<USER_REQUEST>\ncut").trim(), "cut");
}

fn hook(event: &str, more: Value) -> Option<Value> {
    let mut payload = json!({
        "conversationId": "c1", "cwd": "/work", "workspacePaths": ["/other"],
        "transcriptPath": "/logs/transcript.jsonl", "lastUserInput": "Fix it",
    });
    for (key, value) in more.as_object().unwrap() {
        payload[key] = value.clone();
    }
    let input = Antigravity.input(event, &payload.to_string())?;
    assert_eq!(input.dir.as_deref(), Some(Path::new("/work")));
    Some(serde_json::from_str(&input.json).unwrap())
}

#[test]
fn hook_events_are_translated() {
    let start = hook("session-start", json!({})).unwrap();
    assert_eq!(start["session_id"], "c1");
    assert_eq!(start["source"], "startup");

    let prompt = hook("user-prompt-submit", json!({ "invocationNum": 0 })).unwrap();
    assert_eq!(prompt["prompt"], "Fix it");
    assert!(hook("user-prompt-submit", json!({})).is_some());
    assert!(hook("user-prompt-submit", json!({ "invocationNum": 2 })).is_none());

    let stop = hook("session-end", json!({})).unwrap();
    assert_eq!(stop["reason"], TURN_END);
    assert_eq!(stop["transcript_path"], "/logs/transcript.jsonl");

    assert!(hook("session-start", json!({ "rootConversationId": "c1" })).is_some());
    assert!(hook("session-start", json!({ "rootConversationId": "c0" })).is_none());
    assert!(hook("pre-tool-use", json!({})).is_none());
    assert!(Antigravity.input("session-start", "not json").is_none());
}

/// The hook is told the log with cut fields; the copy must be the whole one.
#[test]
fn the_complete_log_is_the_one_copied() {
    let dirs = Dirs::new();
    let full = write_log(&dirs.root, "c1", &conversation(1));
    let cut = full.with_file_name("transcript.jsonl");
    let stop = hook("session-end", json!({ "transcriptPath": cut })).unwrap();
    assert_eq!(stop["transcript_path"], json!(full));
}

#[test]
fn hook_output_is_exactly_agys_schema() {
    let document = json!({ "hookSpecificOutput":
        { "hookEventName": "SessionStart", "additionalContext": "a memory" } });
    let printed = Antigravity.output("session-start", Some(&document.to_string()));
    assert_eq!(
        serde_json::from_str::<Value>(&printed).unwrap(),
        json!({ "injectSteps": [{ "systemMessage": { "systemMessage": "a memory" } }] })
    );
    assert_eq!(Antigravity.output("session-end", None), "{}");
}
