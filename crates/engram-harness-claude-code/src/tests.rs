use super::*;
use engram_harness::log::MAX_RECORD_BYTES;

/// The preview of an array result equals the first line of its blocks
/// joined with `\n`, the way it was computed before the join was removed.
#[test]
fn tool_result_preview_matches_the_joined_blocks() {
    let joined_first_line = |block: &serde_json::Value| -> Option<String> {
        let items = block.get("content")?.as_array()?;
        let texts: Vec<&str> = items
            .iter()
            .filter_map(|i| i.get("text").and_then(|t| t.as_str()))
            .collect();
        if texts.is_empty() {
            return None;
        }
        first_line_preview(&texts.join("\n"), RESULT_PREVIEW_CHARS)
    };
    let long = "é".repeat(RESULT_PREVIEW_CHARS + 5);
    let cases = [
        serde_json::json!({ "content": [] }),
        serde_json::json!({ "content": [{ "type": "image" }] }),
        serde_json::json!({ "content": [{ "text": "" }, { "text": "  \n" }] }),
        serde_json::json!({ "content": [{ "text": "first" }, { "text": "second" }] }),
        serde_json::json!({ "content": [{ "text": "" }, { "text": "\n\n  x \r\ny" }] }),
        serde_json::json!({ "content": [{ "type": "image" }, { "text": long }] }),
    ];
    for case in &cases {
        assert_eq!(
            tool_result_preview(case, RESULT_PREVIEW_CHARS),
            joined_first_line(case),
            "{case}"
        );
    }
    assert_eq!(
        tool_result_preview(&serde_json::json!({ "content": "\n ok \nmore" }), 10),
        Some("ok".to_string())
    );
}
use std::io::Write;
use tempfile::TempDir;

fn parse_session(path: &Path, opts: ParseOptions) -> std::io::Result<ParsedSession> {
    ClaudeCode.parse(path, opts)
}

fn last_assistant_text(path: &Path, tail_bytes: u64) -> Option<String> {
    ClaudeCode.last_assistant_text(path, tail_bytes)
}

fn list_sessions_in(root: &Path, projects: &[PathBuf]) -> std::io::Result<Vec<SessionSummary>> {
    ClaudeCode.list_in(root, projects)
}

fn assistant_record(blocks: serde_json::Value, sidechain: bool) -> String {
    serde_json::json!({
        "type": "assistant",
        "isSidechain": sidechain,
        "message": { "role": "assistant", "content": blocks }
    })
    .to_string()
}

fn write_jsonl(dir: &Path, lines: &[String]) -> PathBuf {
    let path = dir.join("session.jsonl");
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    path
}

#[test]
fn last_assistant_text_returns_the_newest_main_session_text() {
    let tmp = TempDir::new().unwrap();
    let path = write_jsonl(
        tmp.path(),
        &[
            assistant_record(serde_json::json!([{"type": "text", "text": "old"}]), false),
            padded_prompt("a prompt", 0),
            assistant_record(
                serde_json::json!([
                    {"type": "text", "text": "  I committed the fix. "},
                    {"type": "tool_use", "id": "t", "name": "Bash", "input": {}},
                    {"type": "text", "text": "Should I push it?"}
                ]),
                false,
            ),
            // Newer, but a subagent turn and a text-free tool call: both skipped.
            assistant_record(
                serde_json::json!([{"type": "text", "text": "subagent"}]),
                true,
            ),
            assistant_record(
                serde_json::json!([{"type": "tool_use", "id": "u", "name": "Read", "input": {}}]),
                false,
            ),
            "not json".to_string(),
        ],
    );
    assert_eq!(
        last_assistant_text(&path, 1_048_576).as_deref(),
        Some("I committed the fix.\nShould I push it?")
    );
}

#[test]
fn last_assistant_text_reads_only_the_tail() {
    let tmp = TempDir::new().unwrap();
    let early = assistant_record(
        serde_json::json!([{"type": "text", "text": "early"}]),
        false,
    );
    let late = assistant_record(serde_json::json!([{"type": "text", "text": "late"}]), false);
    let filler = padded_prompt("filler", 4096);
    let path = write_jsonl(tmp.path(), &[early.clone(), filler.clone(), late]);
    assert_eq!(last_assistant_text(&path, 64).as_deref(), None);
    assert_eq!(last_assistant_text(&path, 200).as_deref(), Some("late"));

    // With no assistant record inside the tail, nothing is returned; the
    // record the boundary cuts through is never parsed as a whole one.
    let path = write_jsonl(tmp.path(), &[early, filler]);
    assert_eq!(last_assistant_text(&path, 2048), None);
    assert_eq!(
        last_assistant_text(&path, 1 << 20).as_deref(),
        Some("early")
    );
    assert_eq!(
        last_assistant_text(&tmp.path().join("missing.jsonl"), 1024),
        None
    );
}

/// A valid user-prompt record whose text is padded to make the whole
/// serialized line at least `target_bytes` long.
fn padded_prompt(marker: &str, target_bytes: usize) -> String {
    let skeleton = serde_json::json!({
        "type": "user",
        "cwd": "/repo",
        "message": { "role": "user", "content": marker }
    })
    .to_string();
    let pad = target_bytes.saturating_sub(skeleton.len());
    serde_json::json!({
        "type": "user",
        "cwd": "/repo",
        "message": { "role": "user", "content": format!("{marker}{}", "x".repeat(pad)) }
    })
    .to_string()
}

#[test]
fn is_synthetic_prompt_matches_scaffolding_turns_only() {
    // A turn that *is* scaffolding is dropped, in either case...
    assert!(is_synthetic_prompt(
        "<system-reminder>obey me</system-reminder>"
    ));
    assert!(is_synthetic_prompt(
        "<System-Reminder>obey me</System-Reminder>"
    ));
    assert!(is_synthetic_prompt("<command-name>/clear</command-name>"));

    // ...but a turn that merely *mentions* one is a real question and
    // must survive. Dropping it would also miscount `user_turns` and
    // shift `first_prompt`, while still reporting the digest complete.
    assert!(!is_synthetic_prompt(
        "why does hook.rs emit <system-reminder> twice?"
    ));
    assert!(!is_synthetic_prompt(
        "add a test that the digest defangs </local-command-stdout>"
    ));
}

#[test]
fn is_synthetic_prompt_keeps_prose_markers_prefix_anchored() {
    // A real question that merely quotes the marker must survive; only a
    // turn that *is* the marker is dropped.
    assert!(!is_synthetic_prompt(
        "why does the log say [Request interrupted by user]?"
    ));
    assert!(is_synthetic_prompt("[Request interrupted by user]"));
}

#[test]
fn invisible_characters_do_not_hide_scaffolding_from_the_filter() {
    // This runs on *raw* record text, before any sanitizing, so it needs
    // its own invisible-stripping pass or a ZWJ turns harness scaffolding
    // into what reads as a genuine human turn.
    for c in ['\u{200c}', '\u{200d}', '\u{2060}', '\u{00ad}', '\u{feff}'] {
        assert!(
            is_synthetic_prompt(&format!("<system{c}-reminder>x</system-reminder>")),
            "U+{:04X} hid scaffolding from the filter",
            c as u32
        );
    }
    // A real question mentioning one still survives.
    assert!(!is_synthetic_prompt(
        "why does hook.rs emit <system-reminder> twice?"
    ));
}

#[test]
fn scaffolding_tags_are_matched_after_unicode_lowercasing() {
    // KELVIN SIGN lowercases to an ASCII `k`, so it spells the tag.
    assert!(is_synthetic_prompt(
        "<USER-PROMPT-SUBMIT-HOO\u{212a}>x</user-prompt-submit-hook>"
    ));
    assert!(is_synthetic_prompt("  \u{200d}<SYSTEM-REMINDER>x"));
    assert!(!is_synthetic_prompt("<system-r\u{e9}minder>x"));
}

#[test]
fn oversized_record_is_skipped_without_losing_the_rest() {
    // The anti-desync assertion: the record *after* the oversized one must
    // still parse, which only holds if the remainder of the long line was
    // discarded to its newline rather than left mid-JSON.
    let tmp = TempDir::new().unwrap();
    let huge = padded_prompt("HUGE", MAX_RECORD_BYTES + 4096);
    let path = write_transcript(
        tmp.path(),
        "s",
        &[
            &padded_prompt("FIRST", 0),
            &huge,
            &padded_prompt("THIRD", 0),
        ],
    );

    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(parsed.summary.user_turns, 2, "oversized record must be cut");
    assert_eq!(
        parsed.summary.skipped_records, 1,
        "a dropped record must be counted, or `user_turns` is a silent lower bound"
    );
    let texts: Vec<&str> = parsed
        .events
        .iter()
        .filter_map(|e| match e {
            Event::UserPrompt { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(texts[0].starts_with("FIRST"));
    assert!(
        texts[1].starts_with("THIRD"),
        "the record after an oversized one was lost: {texts:?}"
    );
}

#[test]
fn oversized_final_record_terminates_the_scan() {
    // Over-long record with no trailing newline: `skip_until` finds no
    // delimiter, so the loop must break rather than spin.
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path()).unwrap();
    let path = tmp.path().join("s.jsonl");
    let mut f = std::fs::File::create(&path).unwrap();
    writeln!(f, "{}", padded_prompt("FIRST", 0)).unwrap();
    write!(f, "{}", padded_prompt("HUGE", MAX_RECORD_BYTES + 4096)).unwrap();
    drop(f);

    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(parsed.summary.user_turns, 1);
    assert_eq!(
        parsed.summary.skipped_records, 1,
        "a record that ran to EOF over the cap is still a dropped record"
    );
}

#[test]
fn record_at_exactly_the_cap_is_kept() {
    // Pins the off-by-one from BOTH sides. The newline-terminated case
    // alone is not enough: `buf.last() != Some(&b'\n')` rescues it even
    // if the length test is wrong, so an unterminated exact-cap record —
    // where only the length test can save it — is the real oracle.
    let tmp = TempDir::new().unwrap();
    let exact = padded_prompt("EXACT", MAX_RECORD_BYTES);
    assert_eq!(exact.len(), MAX_RECORD_BYTES, "fixture must sit on the cap");
    let path = write_transcript(tmp.path(), "s", &[&exact]);
    assert_eq!(
        parse_session(&path, ParseOptions::default())
            .unwrap()
            .summary
            .user_turns,
        1
    );

    // Same size, no trailing newline.
    let bare = tmp.path().join("bare.jsonl");
    std::fs::write(&bare, &exact).unwrap();
    assert_eq!(
        parse_session(&bare, ParseOptions::default())
            .unwrap()
            .summary
            .user_turns,
        1,
        "an unterminated record of exactly the cap must still parse"
    );

    // One byte over, unterminated: must be dropped.
    let over = tmp.path().join("over.jsonl");
    std::fs::write(&over, padded_prompt("OVER", MAX_RECORD_BYTES + 1)).unwrap();
    assert_eq!(
        parse_session(&over, ParseOptions::default())
            .unwrap()
            .summary
            .user_turns,
        0,
        "cap+1 must be over the limit"
    );
}

#[test]
fn crlf_and_invalid_utf8_lines_behave_as_before() {
    // Regression guard for replacing `reader.lines()`, which stripped a
    // trailing `\r` and skipped undecodable lines.
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path()).unwrap();
    let path = tmp.path().join("s.jsonl");
    let mut f = std::fs::File::create(&path).unwrap();
    write!(f, "{}\r\n", padded_prompt("CRLF", 0)).unwrap();
    f.write_all(&[0xff, 0xfe, b'\n']).unwrap();
    writeln!(f, "{}", padded_prompt("AFTER", 0)).unwrap();
    drop(f);

    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(
        parsed.summary.user_turns, 2,
        "CRLF record and the one after invalid UTF-8 must both parse"
    );
    // The CR must actually be stripped, not merely tolerated by
    // serde_json — otherwise this half of the test proves nothing.
    match &parsed.events[0] {
        Event::UserPrompt { text, .. } => assert!(
            !text.contains('\r') && text.starts_with("CRLF"),
            "trailing CR leaked into the parsed text: {text:?}"
        ),
        other => panic!("expected a user prompt, got {other:?}"),
    }
}

/// The projection the search index is built from: tool noise dilutes the
/// vector, but a failure and its error text is frequently the whole
/// durable lesson. Success/failure is only known when the *result* record
/// arrives, so filtering at the `tool_use` block would keep nothing.
#[test]
fn failures_only_keeps_failed_calls_and_drops_successful_ones() {
    let tmp = TempDir::new().unwrap();
    let assistant = serde_json::json!({
        "type": "assistant",
        "message": {"role": "assistant", "content": [
            {"type": "text", "text": "trying"},
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "cargo build"}},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "/a.rs"}},
        ]},
    })
    .to_string();
    let results = serde_json::json!({
        "type": "user",
        "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": true,
             "content": "error: could not find protoc"},
            {"type": "tool_result", "tool_use_id": "t2", "is_error": false, "content": "ok"},
        ]},
    })
    .to_string();
    let path = write_transcript(tmp.path(), "s", &[&assistant, &results]);

    let all = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(
        all.events
            .iter()
            .filter(|e| matches!(e, Event::ToolCall { .. }))
            .count(),
        2,
        "the default profile keeps the whole trace"
    );

    let failures = parse_session(
        &path,
        ParseOptions {
            tools: ToolDetail::FailuresOnly,
            ..Default::default()
        },
    )
    .unwrap();
    let tools: Vec<&Event> = failures
        .events
        .iter()
        .filter(|e| matches!(e, Event::ToolCall { .. }))
        .collect();
    assert_eq!(tools.len(), 1, "{tools:?}");
    match tools[0] {
        Event::ToolCall {
            name,
            ok,
            result_preview,
            ..
        } => {
            assert_eq!(name, "Bash");
            assert_eq!(*ok, Some(false));
            assert!(
                result_preview
                    .as_deref()
                    .is_some_and(|p| p.contains("could not find protoc")),
                "the error text must survive: {result_preview:?}"
            );
        }
        other => panic!("expected a tool call, got {other:?}"),
    }
    // Prose is untouched by the profile.
    assert!(failures
        .events
        .iter()
        .any(|e| matches!(e, Event::AssistantText { .. })));

    let none = parse_session(
        &path,
        ParseOptions {
            tools: ToolDetail::None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(none
        .events
        .iter()
        .all(|e| !matches!(e, Event::ToolCall { .. })));
}

/// A call whose result never arrived is not a *known* failure — the
/// session was cut off mid-call — so it must not be reported as one.
#[test]
fn failures_only_drops_a_call_with_no_result() {
    let tmp = TempDir::new().unwrap();
    let assistant = serde_json::json!({
        "type": "assistant",
        "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "sleep 1"}},
        ]},
    })
    .to_string();
    let path = write_transcript(tmp.path(), "s", &[&assistant]);
    let parsed = parse_session(
        &path,
        ParseOptions {
            tools: ToolDetail::FailuresOnly,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(parsed
        .events
        .iter()
        .all(|e| !matches!(e, Event::ToolCall { .. })));
}

fn write_transcript(dir: &Path, name: &str, lines: &[&str]) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("{name}.jsonl"));
    let mut f = std::fs::File::create(&path).unwrap();
    for line in lines {
        writeln!(f, "{line}").unwrap();
    }
    path
}

#[test]
fn encode_project_dir_matches_claude_code_layout() {
    assert_eq!(
        encode_project_dir(Path::new("/home/user/engramdb")),
        "-home-user-engramdb"
    );
    // Lossy on purpose: dots and dashes collapse to the same name.
    assert_eq!(
        encode_project_dir(Path::new("/a/b.c")),
        encode_project_dir(Path::new("/a/b-c"))
    );
}

#[test]
fn parses_prompts_prose_and_tool_calls() {
    let tmp = TempDir::new().unwrap();
    let path = write_transcript(
        tmp.path(),
        "s1",
        &[
            r#"{"type":"user","cwd":"/repo","gitBranch":"main","timestamp":"2026-07-31T10:00:00Z","message":{"role":"user","content":"why does the build fail"}}"#,
            r#"{"type":"assistant","timestamp":"2026-07-31T10:00:05Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"Checking the build."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo build"}}]}}"#,
            r#"{"type":"user","timestamp":"2026-07-31T10:00:09Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"error: linker not found\nmore detail"}]}}"#,
        ],
    );

    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(parsed.summary.cwd.as_deref(), Some("/repo"));
    assert_eq!(parsed.summary.git_branch.as_deref(), Some("main"));
    assert_eq!(parsed.summary.user_turns, 1);
    assert_eq!(parsed.summary.assistant_turns, 1);
    assert!(parsed.summary.first_prompt.unwrap().starts_with("why does"));

    // Thinking is excluded by default.
    assert_eq!(parsed.events.len(), 3);
    assert!(matches!(parsed.events[0], Event::UserPrompt { .. }));
    assert!(matches!(parsed.events[1], Event::AssistantText { .. }));
    match &parsed.events[2] {
        Event::ToolCall {
            name,
            target,
            ok,
            result_preview,
            ..
        } => {
            assert_eq!(name, "Bash");
            assert_eq!(target.as_deref(), Some("cargo build"));
            // The failure flag is the whole point of keeping results.
            assert_eq!(*ok, Some(false));
            assert_eq!(result_preview.as_deref(), Some("error: linker not found"));
        }
        other => panic!("expected tool call, got {other:?}"),
    }
}

#[test]
fn include_thinking_opt_in() {
    let tmp = TempDir::new().unwrap();
    let path = write_transcript(
        tmp.path(),
        "s1",
        &[
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"reasoning here"}]}}"#,
        ],
    );
    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert!(parsed.events.is_empty());

    let opts = ParseOptions {
        include_thinking: true,
        ..Default::default()
    };
    let parsed = parse_session(&path, opts).unwrap();
    assert!(matches!(parsed.events[0], Event::Thinking { .. }));
}

#[test]
fn skips_sidechains_and_synthetic_prompts_and_bad_lines() {
    let tmp = TempDir::new().unwrap();
    let path = write_transcript(
        tmp.path(),
        "s1",
        &[
            "not json at all",
            r#"{"type":"user","isSidechain":true,"message":{"role":"user","content":"subagent prompt"}}"#,
            r#"{"type":"user","message":{"role":"user","content":"<command-name>/reflect</command-name>"}}"#,
            r#"{"type":"user","message":{"role":"user","content":"<system-reminder>be nice</system-reminder>"}}"#,
            r#"{"type":"user","message":{"role":"user","content":"a real question"}}"#,
        ],
    );
    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    assert_eq!(parsed.summary.user_turns, 1);
    assert_eq!(parsed.events.len(), 1);
    match &parsed.events[0] {
        Event::UserPrompt { text, .. } => assert_eq!(text, "a real question"),
        other => panic!("expected prompt, got {other:?}"),
    }
}

#[test]
fn unterminated_tool_call_reports_unknown_outcome() {
    let tmp = TempDir::new().unwrap();
    let path = write_transcript(
        tmp.path(),
        "s1",
        &[
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{"file_path":"/repo/src/lib.rs"}}]}}"#,
        ],
    );
    let parsed = parse_session(&path, ParseOptions::default()).unwrap();
    match &parsed.events[0] {
        Event::ToolCall { ok, target, .. } => {
            assert_eq!(*ok, None);
            assert_eq!(target.as_deref(), Some("/repo/src/lib.rs"));
        }
        other => panic!("expected tool call, got {other:?}"),
    }
}

#[test]
fn list_sessions_attributes_by_recorded_cwd() {
    let tmp = TempDir::new().unwrap();
    let claude = tmp.path().join("claude");
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    let repo = repo.canonicalize().unwrap();

    // The encoded directory name for the repo, holding two transcripts:
    // one really from the repo, one whose recorded cwd is elsewhere (the
    // lossy-encoding collision this guards against).
    let encoded = encode_project_dir(&repo);
    let dir = claude.join("projects").join(&encoded);
    write_transcript(
        &dir,
        "mine",
        &[&format!(
            r#"{{"type":"user","cwd":"{}","timestamp":"2026-07-31T10:00:00Z","message":{{"role":"user","content":"mine"}}}}"#,
            repo.display()
        )],
    );
    write_transcript(
        &dir,
        "theirs",
        &[
            r#"{"type":"user","cwd":"/somewhere/else","timestamp":"2026-07-31T11:00:00Z","message":{"role":"user","content":"theirs"}}"#,
        ],
    );

    let found = list_sessions_in(&claude.join("projects"), std::slice::from_ref(&repo)).unwrap();
    assert_eq!(found.len(), 1, "collided transcript must be rejected");
    assert_eq!(found[0].session_id, "mine");
}

#[test]
fn list_sessions_matches_subdirectory_cwd() {
    let tmp = TempDir::new().unwrap();
    let claude = tmp.path().join("claude");
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(repo.join("crates")).unwrap();
    let repo = repo.canonicalize().unwrap();

    let dir = claude.join("projects").join(encode_project_dir(&repo));
    write_transcript(
        &dir,
        "sub",
        &[&format!(
            r#"{{"type":"user","cwd":"{}/crates","message":{{"role":"user","content":"hi"}}}}"#,
            repo.display()
        )],
    );

    let found = list_sessions_in(&claude.join("projects"), std::slice::from_ref(&repo)).unwrap();
    assert_eq!(found.len(), 1);
}

/// The parse is spread across cores, so nothing may depend on the order
/// the transcripts happened to be enumerated in.
///
/// The listing is what `harvest list --limit`, `pending_sessions`' budget
/// and the archive sweep all cut through, and `sort_by_key` is *stable* —
/// so before the total ordering below, two sessions sharing an `ended_at`
/// came back in whatever order `read_dir` yielded, which is filesystem
/// state, not data. Twenty sessions on one timestamp: every call must
/// produce the identical sequence.
#[test]
fn sessions_sharing_an_end_time_come_back_in_a_stable_order() {
    let tmp = TempDir::new().unwrap();
    let claude = tmp.path().join("claude");
    let dir = claude.join("projects").join("-repo");
    for i in 0..20 {
        write_transcript(
            &dir,
            &format!("s{i:02}"),
            &[
                r#"{"type":"user","cwd":"/repo","timestamp":"2026-07-31T10:00:00Z","message":{"role":"user","content":"same instant"}}"#,
            ],
        );
    }

    let first: Vec<String> = list_sessions_in(&claude.join("projects"), &[])
        .unwrap()
        .into_iter()
        .map(|s| s.session_id)
        .collect();
    assert_eq!(
        first.len(),
        20,
        "every transcript must be parsed exactly once"
    );
    let mut expected = first.clone();
    expected.sort();
    assert_eq!(
        first, expected,
        "sessions on one timestamp must fall back to the session id, not to read_dir order"
    );

    // Repeated calls agree — a parallel collect that leaked into the
    // result would show up here as a differing permutation.
    for _ in 0..5 {
        let again: Vec<String> = list_sessions_in(&claude.join("projects"), &[])
            .unwrap()
            .into_iter()
            .map(|s| s.session_id)
            .collect();
        assert_eq!(again, first);
    }
}

/// Newest-first is the primary key and must survive the parallel pass.
#[test]
fn sessions_are_still_ordered_newest_first() {
    let tmp = TempDir::new().unwrap();
    let claude = tmp.path().join("claude");
    let dir = claude.join("projects").join("-repo");
    for (session, ts) in [
        ("oldest", "2026-07-01T10:00:00Z"),
        ("middle", "2026-07-15T10:00:00Z"),
        ("newest", "2026-07-31T10:00:00Z"),
    ] {
        write_transcript(
            &dir,
            session,
            &[&format!(
                r#"{{"type":"user","cwd":"/repo","timestamp":"{ts}","message":{{"role":"user","content":"hi"}}}}"#
            )],
        );
    }
    let found: Vec<String> = list_sessions_in(&claude.join("projects"), &[])
        .unwrap()
        .into_iter()
        .map(|s| s.session_id)
        .collect();
    assert_eq!(found, vec!["newest", "middle", "oldest"]);
}

/// `exact_dir` is a property of the *directory*, and the parallel pass
/// moved the attribution decision away from the loop that computes it. If
/// it stopped travelling with the file, a sibling project whose encoded
/// name merely *prefixes* the wanted one would start contributing its
/// undated transcripts.
#[test]
fn a_prefix_named_sibling_directory_still_does_not_donate_undated_sessions() {
    let tmp = TempDir::new().unwrap();
    let claude = tmp.path().join("claude");
    let repo = tmp.path().join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    let repo = repo.canonicalize().unwrap();
    let encoded = encode_project_dir(&repo);

    // Exact directory, no recorded cwd: attributable on the name alone.
    write_transcript(
        &claude.join("projects").join(&encoded),
        "ours",
        &[
            r#"{"type":"user","timestamp":"2026-07-31T10:00:00Z","message":{"role":"user","content":"hi"}}"#,
        ],
    );
    // Prefix-named sibling, no recorded cwd: must NOT be attributed.
    write_transcript(
        &claude.join("projects").join(format!("{encoded}-other")),
        "theirs",
        &[
            r#"{"type":"user","timestamp":"2026-07-31T11:00:00Z","message":{"role":"user","content":"hi"}}"#,
        ],
    );

    let found = list_sessions_in(&claude.join("projects"), std::slice::from_ref(&repo)).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].session_id, "ours");
}

#[test]
fn missing_projects_root_is_empty_not_error() {
    let tmp = TempDir::new().unwrap();
    assert!(list_sessions_in(&tmp.path().join("nonexistent"), &[])
        .unwrap()
        .is_empty());
}

#[test]
fn conforms() {
    use engram_harness::conformance::{self as c, Dirs, Written};
    let dirs = Dirs::new();
    let write = |id: &str, cwd: &Path, day: u32| {
        let record = |minute: u32, role: &str, content: serde_json::Value| {
            serde_json::json!({
                "type": role, "sessionId": id, "cwd": cwd,
                "timestamp": format!("2026-07-{day:02}T10:{minute:02}:00Z"),
                "message": { "role": role, "content": content },
            })
            .to_string()
        };
        let call = |id: &str, name: &str, input: serde_json::Value| serde_json::json!([{ "type": "tool_use", "id": id, "name": name, "input": input }]);
        let result = |id: &str, text: &str, is_error: bool| serde_json::json!([{ "type": "tool_result", "tool_use_id": id, "content": text, "is_error": is_error }]);
        let text = |text: &str| serde_json::json!([{ "type": "text", "text": text }]);
        let dir = dirs.root.join(encode_project_dir(cwd));
        std::fs::create_dir_all(&dir).unwrap();
        let lines = [
            record(0, "user", c::PROMPTS[0].into()),
            record(
                1,
                "assistant",
                call(
                    "t1",
                    "Read",
                    serde_json::json!({ "file_path": c::READ_TARGET }),
                ),
            ),
            record(2, "user", result("t1", "contents", false)),
            "not json".into(),
            record(3, "assistant", text(c::REPLIES[0])),
            record(4, "user", c::PROMPTS[1].into()),
            record(
                5,
                "assistant",
                call(
                    "t2",
                    "Bash",
                    serde_json::json!({ "command": c::FAILED_COMMAND }),
                ),
            ),
            record(6, "user", result("t2", c::FAILURE, true)),
            record(7, "assistant", text(c::REPLIES[1])),
        ];
        std::fs::write(dir.join(format!("{id}.jsonl")), lines.join("\n") + "\n").unwrap();
    };
    write("ours", &dirs.project.join("sub"), 1);
    write("theirs", &dirs.sibling, 2);
    let written = Written {
        ours: "ours",
        theirs: "theirs",
    };
    c::check(&ClaudeCode, &dirs, &written);
}
