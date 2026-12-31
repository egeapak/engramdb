use super::*;
use engram_harness::conformance::{self as c, Dirs, Written};
use serde_json::json;

fn header(id: &str, cwd: &Path, day: u32) -> String {
    json!({ "type": "session", "version": 3, "id": id,
        "timestamp": format!("2026-07-{day:02}T10:00:00.000Z"), "cwd": cwd })
    .to_string()
}

fn entry(day: u32, minute: u32, message: Value) -> String {
    json!({ "type": "message", "id": format!("{minute:08x}"), "parentId": null,
        "timestamp": format!("2026-07-{day:02}T10:{minute:02}:00.000Z"), "message": message })
    .to_string()
}

fn text(text: &str) -> Value {
    json!([{ "type": "text", "text": text }])
}

fn call(id: &str, name: &str, arguments: Value) -> Value {
    json!({ "role": "assistant", "content":
        [{ "type": "toolCall", "id": id, "name": name, "arguments": arguments }] })
}

fn result(id: &str, output: &str, is_error: bool) -> Value {
    json!({ "role": "toolResult", "toolCallId": id, "toolName": "t",
        "content": text(output), "isError": is_error })
}

fn conversation(id: &str, cwd: &Path, day: u32) -> String {
    [
        header(id, cwd, day),
        json!({ "type": "model_change", "id": "a", "parentId": null, "modelId": "m" }).to_string(),
        entry(day, 0, json!({ "role": "system", "content": "You are pi" })),
        entry(
            day,
            1,
            json!({ "role": "user", "content": text(c::PROMPTS[0]) }),
        ),
        entry(
            day,
            2,
            call("t1", "read", json!({ "path": c::READ_TARGET, "limit": 9 })),
        ),
        entry(day, 3, result("t1", "contents", false)),
        "not json".into(),
        entry(
            day,
            4,
            json!({ "role": "assistant", "content": text(c::REPLIES[0]) }),
        ),
        // The older form of a prompt: a bare string.
        entry(day, 5, json!({ "role": "user", "content": c::PROMPTS[1] })),
        entry(
            day,
            6,
            call("t2", "bash", json!({ "command": c::FAILED_COMMAND })),
        ),
        entry(day, 7, result("t2", c::FAILURE, true)),
        entry(
            day,
            8,
            json!({ "role": "assistant", "content": text(c::REPLIES[1]) }),
        ),
    ]
    .join("\n")
        + "\n"
}

fn write(dir: &Path, name: &str, log: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, log).unwrap();
    path
}

#[test]
fn conforms() {
    let dirs = Dirs::new();
    // The folder names say nothing true: only the header counts.
    write(
        &dirs.root.join("--misleading--"),
        "2026-07-01T10-00-00-000Z_ours.jsonl",
        &conversation("ours", &dirs.project.join("sub"), 1),
    );
    // A custom session directory is flat.
    write(
        &dirs.root,
        "2026-07-02T10-00-00-000Z_theirs.jsonl",
        &conversation("theirs", &dirs.sibling, 2),
    );
    let written = Written {
        ours: "ours",
        theirs: "theirs",
    };
    c::check(&Pi, &dirs, &written);
}

/// Subagent extensions nest their sessions below the session that started
/// them.
#[test]
fn a_nested_subagent_session_is_not_listed() {
    let dirs = Dirs::new();
    let folder = dirs.root.join("--work--");
    write(
        &folder,
        "a_main.jsonl",
        &conversation("main", &dirs.project, 1),
    );
    write(
        &folder.join("main"),
        "b_child.jsonl",
        &conversation("child", &dirs.project, 1),
    );
    let found = Pi.list_in(&dirs.root, &[]).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].session_id, "main");
}

/// A directory that is not an absolute path, or that leaves the project
/// through `..`, attributes a session to nobody.
#[test]
fn a_malformed_directory_matches_no_project() {
    let dirs = Dirs::new();
    let here = std::env::current_dir().unwrap();
    let cwds = [
        PathBuf::from("."),
        PathBuf::from(""),
        PathBuf::from("src"),
        dirs.project.join("../repo-other"),
        dirs.project.join("gone/../../elsewhere"),
    ];
    for (i, cwd) in cwds.iter().enumerate() {
        let id = format!("s{i}");
        write(
            &dirs.root,
            &format!("{id}.jsonl"),
            &conversation(&id, cwd, 1),
        );
    }
    let projects = [dirs.project.clone(), here];
    assert!(Pi.list_in(&dirs.root, &projects).unwrap().is_empty());
    assert_eq!(Pi.list_in(&dirs.root, &[]).unwrap().len(), cwds.len());
}

/// A second header later in the file does not move the session.
#[test]
fn only_the_first_header_counts() {
    let dirs = Dirs::new();
    let log = conversation("s", &dirs.sibling, 1) + &header("other", &dirs.project, 2);
    write(&dirs.root, "s.jsonl", &log);
    let project = std::slice::from_ref(&dirs.project);
    assert!(Pi.list_in(&dirs.root, project).unwrap().is_empty());
    let found = Pi.list_in(&dirs.root, &[]).unwrap();
    assert_eq!(found[0].session_id, "s");
    assert_eq!(found[0].cwd.as_deref(), dirs.sibling.to_str());
}

/// `--session-id` takes any text, and an id is used in file names.
#[test]
fn an_unsafe_session_id_falls_back_to_the_file_name() {
    let dirs = Dirs::new();
    let log = write(
        &dirs.root,
        "stem.jsonl",
        &conversation("../../x", &dirs.project, 1),
    );
    assert_eq!(Pi.summarize(&log).unwrap().session_id, "stem");
}

#[test]
fn a_skill_command_is_only_what_was_typed() {
    let skill = "<skill name=\"tidy\" location=\"/s/SKILL.md\">\nReferences are relative to /s.\n\nDo it.\n</skill>";
    assert_eq!(
        typed_text(&format!("{skill}\n\nthe parser")).trim(),
        "the parser"
    );
    assert_eq!(typed_text(skill).trim(), "");
    assert_eq!(
        typed_text("why does <skill name=\"x\" fail?"),
        "why does <skill name=\"x\" fail?"
    );
}

#[test]
fn thinking_is_opt_in() {
    let dirs = Dirs::new();
    let thinking = json!({ "role": "assistant",
        "content": [{ "type": "thinking", "thinking": "hmm" }, { "type": "text", "text": "yes" }] });
    let log = [header("s", &dirs.project, 1), entry(1, 1, thinking)].join("\n");
    let log = write(&dirs.root, "s.jsonl", &log);
    let events = |include_thinking| {
        let opts = ParseOptions {
            include_thinking,
            ..ParseOptions::default()
        };
        Pi.parse(&log, opts).unwrap().events.len()
    };
    assert_eq!((events(false), events(true)), (1, 2));
}
