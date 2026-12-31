//! Hooks and transcript copies of harnesses other than Claude Code, through
//! the real binary.

use crate::helpers::cmd;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// A project with one hazard, and an agy plugin folder, which is where agy
/// runs hooks.
struct Fixture {
    tmp: TempDir,
    project: PathBuf,
    plugin: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let tmp = TempDir::new().unwrap();
        let project = tmp.path().join("project");
        let plugin = tmp.path().join("plugin");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&plugin).unwrap();
        let fixture = Self {
            tmp,
            project,
            plugin,
        };
        fixture.run(&["init"]);
        fixture.run(&[
            "add",
            "--type",
            "hazard",
            "--criticality",
            "0.9",
            "--summary",
            "Flush the widget cache by hand",
            "The widget cache is never flushed",
        ]);
        fixture
    }

    fn run(&self, args: &[&str]) -> String {
        let out = cmd()
            .arg("--dir")
            .arg(&self.project)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    /// Run a hook as agy does: in the plugin folder, with no `--dir`.
    fn agy_hook(&self, event: &str, more: Value) -> String {
        let mut payload = json!({
            "conversationId": "conv-1", "rootConversationId": "conv-1",
            "workspacePaths": [self.project], "cwd": self.project,
        });
        for (key, value) in more.as_object().unwrap() {
            payload[key] = value.clone();
        }
        let out = cmd()
            .current_dir(&self.plugin)
            .args(["hook", "--harness", "antigravity", event])
            .write_stdin(payload.to_string())
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    }
}

fn injected(stdout: &str) -> String {
    let answer: Value = serde_json::from_str(stdout).unwrap();
    assert_eq!(answer.as_object().unwrap().len(), 1, "{answer}");
    answer["injectSteps"][0]["systemMessage"]["systemMessage"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn agy_hooks_inject_memories_of_the_session_directory() {
    let f = Fixture::new();
    let start = injected(&f.agy_hook("session-start", json!({})));
    assert!(start.contains("widget cache"), "{start}");

    let asked = json!({ "invocationNum": 0, "conversationId": "conv-2",
        "rootConversationId": "conv-2", "lastUserInput": "Is the widget cache flushed?" });
    let prompt = injected(&f.agy_hook("user-prompt-submit", asked));
    assert!(prompt.contains("widget cache"), "{prompt}");

    // Later model calls of the turn, and subagents, get nothing.
    let later = json!({ "invocationNum": 1, "lastUserInput": "Is the widget cache flushed?" });
    assert_eq!(f.agy_hook("user-prompt-submit", later).trim(), "{}");
    let subagent = json!({ "conversationId": "conv-3" });
    assert_eq!(f.agy_hook("session-start", subagent).trim(), "{}");
}

/// The end of a turn keeps the complete log, and the copy can be read after
/// agy removed its own.
#[test]
fn an_agy_session_is_copied_and_digested_from_the_copy() {
    let f = Fixture::new();
    let logs = f.tmp.path().join("agy/brain/conv-1/.system_generated/logs");
    std::fs::create_dir_all(&logs).unwrap();
    let step = |index: u32, kind: &str, content: &str| {
        json!({ "step_index": index, "source": "S", "type": kind, "status": "DONE",
            "created_at": format!("2026-07-01T10:{index:02}:00Z"), "content": content })
        .to_string()
    };
    let whole = [
        step(
            0,
            "USER_INPUT",
            "<USER_REQUEST>\nWhy is the widget upside down?\n</USER_REQUEST>",
        ),
        step(1, "PLANNER_RESPONSE", "Its base is on top."),
    ];
    std::fs::write(logs.join("transcript_full.jsonl"), whole.join("\n")).unwrap();
    let cut = logs.join("transcript.jsonl");
    std::fs::write(&cut, step(0, "USER_INPUT", "cut")).unwrap();

    assert_eq!(
        f.agy_hook("session-end", json!({ "transcriptPath": cut }))
            .trim(),
        "{}"
    );
    std::fs::remove_dir_all(f.tmp.path().join("agy")).unwrap();

    let digest = f.run(&["harvest", "show", "conv-1"]);
    assert!(digest.contains("- harness: antigravity"), "{digest}");
    assert!(
        digest.contains("Why is the widget upside down?"),
        "{digest}"
    );
    assert!(digest.contains("Its base is on top."), "{digest}");
    let ledger = ledger(&f.project);
    assert!(ledger.contains(r#""harness":"antigravity""#), "{ledger}");
}

fn ledger(project: &Path) -> String {
    std::fs::read_to_string(project.join(".engramdb/state/harvest_ledger.jsonl")).unwrap()
}

/// The plugin can be newer than the binary: a harness it does not know must
/// not fail the hook or print anything.
#[test]
fn an_unknown_harness_does_nothing() {
    let f = Fixture::new();
    let out = cmd()
        .current_dir(&f.project)
        .args(["hook", "--harness", "from-the-future", "session-start"])
        .write_stdin("{}")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
}
