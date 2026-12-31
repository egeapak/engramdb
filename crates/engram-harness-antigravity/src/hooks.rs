//! agy's hook protocol: camelCase JSON in, and a strictly parsed result out,
//! where one unknown key discards the whole answer.
//!
//! Context can only be injected at `SessionStart` and `PreInvocation`. A
//! `PreToolUse` or `PostToolUse` hook can allow, deny or rewrite a call but
//! not add context to it, so EngramDB has nothing to say there.

use crate::{complete_log, typed_text, Antigravity};
use engram_harness::{HookInput, HookProtocol, TURN_END};
use serde_json::{json, Value};
use std::path::Path;

impl HookProtocol for Antigravity {
    fn input(&self, event: &str, stdin: &str) -> Option<HookInput> {
        let payload: Value = serde_json::from_str(stdin).ok()?;
        let field = |key: &str| {
            payload
                .get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        };
        let conversation = field("conversationId")?;
        // A subagent's events name the conversation that started it.
        if field("rootConversationId").is_some_and(|root| root != conversation) {
            return None;
        }
        let dir = field("cwd").or_else(|| payload.get("workspacePaths")?.get(0)?.as_str())?;
        let mut json = json!({
            "session_id": conversation,
            "cwd": dir,
            "transcript_path":
                field("transcriptPath").map(|log| complete_log(Path::new(log))),
        });
        match event {
            "session-start" => json["source"] = "startup".into(),
            "user-prompt-submit" => {
                // Runs before every model call; only the first of a turn
                // follows a prompt. protojson may leave a zero out.
                let call = payload.get("invocationNum").and_then(Value::as_i64);
                if call.unwrap_or(0) != 0 {
                    return None;
                }
                json["prompt"] = typed_text(field("lastUserInput")?).trim().into();
            }
            // agy has no event for the end of a session, only `Stop` at the
            // end of every turn.
            "session-end" => json["reason"] = TURN_END.into(),
            _ => return None,
        }
        Some(HookInput {
            json: json.to_string(),
            dir: Some(dir.into()),
        })
    }

    fn output(&self, _event: &str, document: Option<&str>) -> String {
        let context = document
            .and_then(|d| serde_json::from_str::<Value>(d).ok())
            .and_then(|d| {
                let context = d.pointer("/hookSpecificOutput/additionalContext")?;
                context.as_str().map(str::to_string)
            });
        match context {
            Some(text) => {
                json!({ "injectSteps": [{ "systemMessage": { "systemMessage": text } }] })
            }
            None => json!({}),
        }
        .to_string()
    }
}
