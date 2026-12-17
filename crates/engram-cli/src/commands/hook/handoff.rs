//! What the hooks do for handoff memories (handoff plan, "Automatic
//! steering"): add the session id to the handoff tools' input, keep the
//! session's handoff record, inject the digest at session start and on a
//! load phrase, remind to save on a save phrase and after a compaction, and
//! leave the markers SessionEnd owes.
//!
//! Every function here fails open: an error costs the hint, never the hook.

use super::events::HookEvent;
use super::UsageSink;
use engramdb::ops::handoff::{self as ho, DigestScope};
use engramdb::ops::usage::Surface;
use engramdb::retrieval::engine::RetrievalEngine;
use engramdb::storage::handoff_state;
use engramdb::storage::MemoryStore;
use std::path::Path;

/// Which handoff tool a tool name is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HandoffTool {
    Save,
    Load,
}

/// The handoff tool `name` calls: only EngramDB's own server names (the
/// plugin's `mcp__plugin_engram_memory__` and the `mcp__engramdb__` entry
/// `setup` writes), so PreToolUse never allows, and PostToolUse never
/// records, another server's tool of the same name.
pub(super) fn handoff_tool(name: &str) -> Option<HandoffTool> {
    let tool = name
        .strip_prefix("mcp__plugin_engram_memory__")
        .or_else(|| name.strip_prefix("mcp__engramdb__"))?;
    match tool {
        "handoff_save" => Some(HandoffTool::Save),
        "handoff_load" => Some(HandoffTool::Load),
        _ => None,
    }
}

/// Whether `dir` holds an initialized store. The hooks below write state,
/// so they bail where SessionEnd does: the plugin registers hooks
/// machine-wide, and a directory that never ran `init` must not collect a
/// `.engramdb/state/` tree.
pub(super) fn store_initialized(dir: &Path) -> bool {
    let project_dir = engramdb::storage::paths::project_dir(dir);
    project_dir.join("manifest.toml").exists() || project_dir.join("memories").is_dir()
}

/// PreToolUse on `handoff_save` / `handoff_load` (plan D19): the stdio MCP
/// server does not know Claude Code's session id, so the hook adds it to the
/// tool's input. An id the agent passed itself is kept. The output allows
/// the call, as `engramdb setup` already does for these tools; a `deny` from
/// any other hook or rule still wins.
pub(super) fn session_injection(input: &str) -> Option<String> {
    let mut event: serde_json::Value = serde_json::from_str(input).ok()?;
    handoff_tool(event.get("tool_name")?.as_str()?)?;
    let session = event.get("session_id")?.as_str()?.to_string();
    if !engramdb::storage::transcripts::is_valid_session_id(&session) {
        return None;
    }
    let tool_input = event.get_mut("tool_input")?.as_object_mut()?;
    if tool_input
        .get("session_id")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty())
    {
        return None;
    }
    tool_input.insert("session_id".into(), serde_json::Value::String(session));
    let response = serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "permissionDecisionReason": "EngramDB adds this session's id to the handoff tool",
            "updatedInput": tool_input,
        }
    });
    serde_json::to_string(&response).ok()
}

/// PostToolUse: count a file edit of the main agent (subagent edits are not
/// the session's own work), and record a handoff save or load. Writes
/// nothing in a directory with no store.
pub(super) fn record_tool_use(event: &HookEvent<'_>, input: &str, dir: &Path) {
    let Some(session) = event.session_id() else {
        return;
    };
    let Some(tool) = event.tool_name() else {
        return;
    };
    if handoff_tool(tool).is_some() && !succeeded(event, input) {
        return;
    }
    let record = match (tool, handoff_tool(tool)) {
        (_, Some(HandoffTool::Save)) => handoff_state::record_saved,
        (_, Some(HandoffTool::Load)) => handoff_state::record_loaded,
        ("Write" | "Edit" | "MultiEdit", None) if !event.is_subagent() => {
            handoff_state::record_edit
        }
        _ => return,
    };
    if !store_initialized(dir) {
        return;
    }
    if let Err(e) = record(dir, session) {
        tracing::debug!("handoff record write failed (non-fatal): {e}");
    }
}

/// Whether a handoff tool call succeeded: not a PostToolUseFailure, and a
/// result that is neither an error string nor an MCP `isError` result. A
/// refused save (a missing section, too long) must not count as a save, or
/// the session loses its reminder and its automatic draft.
fn succeeded(event: &HookEvent<'_>, input: &str) -> bool {
    if event.hook_event_name() == Some("PostToolUseFailure") {
        return false;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(input) else {
        return false;
    };
    let response = &v["tool_response"];
    let is_error = |r: &serde_json::Value| {
        r.get("isError").and_then(|e| e.as_bool()) == Some(true)
            || r.get("is_error").and_then(|e| e.as_bool()) == Some(true)
    };
    match response {
        serde_json::Value::Null => false,
        // A result flattened to its text: the tool's JSON payload on success,
        // an error message otherwise.
        serde_json::Value::String(text) => {
            let t = text.trim_start();
            !(t.is_empty() || t.starts_with("Error") || t.starts_with("MCP error"))
        }
        serde_json::Value::Array(items) => !items.iter().any(is_error),
        other => !is_error(other),
    }
}

/// The checkout the session runs in: the event's `cwd`, else `dir`. A
/// worktree session's hooks run against the main checkout's store, but its
/// branch is the worktree's.
fn checkout<'a>(event: Option<&'a HookEvent<'_>>, dir: &'a Path) -> &'a Path {
    event
        .and_then(HookEvent::cwd)
        .map(Path::new)
        .filter(|p| p.is_absolute())
        .unwrap_or(dir)
}

/// Record `injected` for the handoffs a digest showed. Gated on
/// `[stats].enabled`, like the memories' own.
fn record_injected(
    engine: &RetrievalEngine,
    ids: &[String],
    session: Option<&str>,
    surface: Surface,
    usage: &UsageSink<'_>,
) {
    if ids.is_empty() || !engine.config().stats.enabled {
        return;
    }
    let store: &MemoryStore = engine.store();
    let events: Vec<engramdb::ops::usage::MemoryEvent> = ids
        .iter()
        .map(|id| {
            engramdb::ops::usage::MemoryEvent::new(
                id,
                &store.project_id,
                engramdb::ops::UsageKind::Injected,
                surface,
            )
            .with_session(session)
        })
        .collect();
    match usage {
        UsageSink::Log => {
            engramdb::ops::usage::write_events(&engramdb::ops::StoreRef::of(store), &events)
        }
        UsageSink::Collect(buf) => buf.lock().unwrap_or_else(|e| e.into_inner()).extend(events),
    }
}

/// SessionStart (plan D8): record the start, and the digest of the open
/// handoffs. After `/clear` the digest is about what the cleared session
/// saved or loaded (its carry-over), and after a compaction it adds the
/// save reminder when this session saved none. `None` when there is
/// nothing to say.
///
/// `room` is what the caller can give: the text never exceeds it.
pub(super) async fn session_start_text(
    engine: &RetrievalEngine,
    event: Option<&HookEvent<'_>>,
    dir: &Path,
    room: usize,
    usage: &UsageSink<'_>,
) -> Option<String> {
    let session = event.and_then(HookEvent::session_id);
    let source = event.and_then(HookEvent::source).unwrap_or("startup");
    if let Some(session) = session {
        if let Err(e) = handoff_state::record_start(dir, session) {
            tracing::debug!("handoff record write failed (non-fatal): {e}");
        }
    }
    let carried = if source == "clear" {
        handoff_state::take_carry(dir)
    } else {
        Vec::new()
    };
    let branch = ho::git::branch_from_head(checkout(event, dir));
    let scope = if carried.is_empty() {
        DigestScope::Branch(branch.as_deref())
    } else {
        DigestScope::Carried(&carried, branch.as_deref())
    };
    let cfg = &engine.config().handoff;
    let saved = session.is_some_and(|s| handoff_state::read(dir, s).saved);
    let reminder = (source == "compact" && !saved).then_some(ho::SAVE_REMINDER);
    let digest_room = room.saturating_sub(reminder.map_or(0, |r| r.chars().count() + 1));
    let digest = match ho::digest(engine.store(), cfg, scope, digest_room, chrono::Utc::now()).await
    {
        Ok(d) => d,
        Err(e) => {
            tracing::debug!("handoff digest failed (non-fatal): {e}");
            None
        }
    };
    let mut text = String::new();
    if let Some(d) = &digest {
        text.push_str(&d.text);
        record_injected(engine, &d.ids, session, Surface::HookSessionStart, usage);
        if let Some(session) = session {
            if let Err(e) = handoff_state::record_digest_shown(dir, session) {
                tracing::debug!("handoff record write failed (non-fatal): {e}");
            }
        }
    }
    if let Some(r) = reminder {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(r);
    }
    (!text.is_empty()).then_some(text)
}

/// Phrases that make a prompt about loading a handoff, not saving one.
/// Kept narrow: "wrap up and write a handoff so we can continue tomorrow"
/// is a save request.
const LOAD_WORDS: [&str; 6] = [
    "load the handoff",
    "load a handoff",
    "load handoff",
    "resume the handoff",
    "resume from the handoff",
    "continue the handoff",
];

/// UserPromptSubmit: a save phrase adds the reminder; a load phrase injects
/// the digest when this session has not been shown it. Whole phrases from
/// `[handoff] save_phrases` / `load_phrases` only.
pub(super) async fn prompt_text(
    engine: &RetrievalEngine,
    event: &HookEvent<'_>,
    dir: &Path,
    prompt: &str,
    usage: &UsageSink<'_>,
) -> Option<String> {
    let cfg = &engine.config().handoff;
    let load = ho::prompt_mentions(prompt, &cfg.load_phrases);
    // No save reminder for a slash command (`/engram:handoff` says what to do
    // itself) or for a prompt that asks to load or resume one.
    let save = !load
        && !prompt.trim_start().starts_with('/')
        && !ho::prompt_mentions(prompt, &LOAD_WORDS.map(String::from))
        && ho::prompt_mentions(prompt, &cfg.save_phrases);
    if !save && !load {
        return None;
    }
    let session = event.session_id();
    let mut text = String::new();
    if load && !session.is_some_and(|s| handoff_state::read(dir, s).digest_shown) {
        let branch = ho::git::branch_from_head(checkout(Some(event), dir));
        // Half the prompt budget at most: the memories keep the rest.
        let room = (engine.config().hooks.prompt_context_budget / 2)
            .saturating_sub(ho::SAVE_REMINDER.chars().count() + 1);
        if let Ok(Some(d)) = ho::digest(
            engine.store(),
            cfg,
            DigestScope::Branch(branch.as_deref()),
            room,
            chrono::Utc::now(),
        )
        .await
        {
            text.push_str(&d.text);
            record_injected(engine, &d.ids, session, Surface::HookPrompt, usage);
            if let Some(s) = session {
                if let Err(e) = handoff_state::record_digest_shown(dir, s) {
                    tracing::debug!("handoff record write failed (non-fatal): {e}");
                }
            }
        }
    }
    if save {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(ho::SAVE_REMINDER);
    }
    (!text.is_empty()).then_some(text)
}

/// SessionEnd: after `/clear`, leave what this session saved or loaded for
/// the next one; at a real end (not `/clear`, not resume) with no save,
/// record it for the automatic draft. Then drop the session's record. Only
/// small reads and writes: SessionEnd hooks share a 1.5 s budget.
pub(super) async fn session_end(event: &HookEvent<'_>, dir: &Path, store: Option<&MemoryStore>) {
    let Some(session) = event.session_id() else {
        return;
    };
    let record = handoff_state::read(dir, session);
    match event.reason() {
        Some("clear") => {
            if record.saved || record.loaded {
                if let Some(store) = store {
                    match ho::session_handoffs(store, session).await {
                        Ok(ids) => {
                            if let Err(e) = handoff_state::write_carry(dir, &ids) {
                                tracing::debug!("handoff carry-over write failed: {e}");
                            }
                        }
                        Err(e) => tracing::debug!("handoff carry-over read failed: {e}"),
                    }
                }
            }
        }
        Some("resume") => {}
        _ => {
            // A session that edited nothing has nothing to draft from, and
            // one with no transcript (a harness other than Claude Code)
            // never gets a copy to draft from.
            if !record.saved && record.edits > 0 && event.transcript_path().is_some() {
                if let Err(e) = handoff_state::record_ended_without_handoff(dir, session) {
                    tracing::debug!("handoff end marker write failed: {e}");
                }
            }
        }
    }
    // A resumed session goes on with the same id: keep its record.
    if event.reason() != Some("resume") {
        if let Err(e) = handoff_state::clear(dir, session) {
            tracing::debug!("handoff record clear failed (non-fatal): {e}");
        }
    }
    handoff_state::prune_stale(dir);
}

/// The reason the Stop hook gives when it asks for a save (plan D9). Claude
/// Code shows it to the agent, which then continues instead of stopping.
pub(super) const STOP_NUDGE: &str = "Before you stop: save a handoff with handoff_save \
(content with ## What Was Worked On, then Open Task List, In Progress and Lessons Learned; \
a title; learned items). Skip it if this was a quick question.";

/// Stop: ask once per session to save a handoff, when the session saved
/// none and did enough work (plan D9: `[handoff] nudge_min_edits` file edits
/// or `nudge_min_minutes` since it started). Never while Claude Code is
/// already continuing because of a Stop hook (`stop_hook_active`). Runs in
/// the hook's own process only; reads the project config and one small file.
///
/// Declared gaps: the plan also skips the nudge while a background task runs,
/// but the Stop input does not say so; the agent can skip the save, as the
/// reason text tells it. The minutes count from the session's first start,
/// so a session resumed a day later can be asked at the end of its first
/// turn (once; records older than two days are pruned). Headless runs
/// (`claude -p`, the SDK) fire Stop too, so a long scripted run in a project
/// with a store gets one more turn; `[handoff] nudge = false` turns it off.
pub(super) async fn stop(input: &str, dir: &Path) -> Option<String> {
    if !store_initialized(dir) {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(input).ok()?;
    if v.get("stop_hook_active").and_then(|a| a.as_bool()) == Some(true) {
        return None;
    }
    let session = v
        .get("session_id")
        .and_then(|s| s.as_str())
        .filter(|s| engramdb::storage::transcripts::is_valid_session_id(s))?;
    let record = handoff_state::read(dir, session);
    if record.saved || record.nudged {
        return None;
    }
    let config_path = engramdb::storage::paths::project_dir(dir).join("config.toml");
    let cfg = engramdb::storage::config::load_config_or_default(&config_path)
        .await
        .handoff;
    if !cfg.nudge {
        return None;
    }
    let minutes = record.started_ms.map_or(0, |start| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        now.saturating_sub(start) / 60_000
    });
    let enough = (cfg.nudge_min_edits > 0 && record.edits >= cfg.nudge_min_edits)
        || (cfg.nudge_min_minutes > 0
            && record.started_ms.is_some()
            && minutes >= u64::from(cfg.nudge_min_minutes));
    if !enough {
        return None;
    }
    // Recorded first: a nudge that cannot be recorded is not given, or every
    // turn of the session would end with it.
    if let Err(e) = handoff_state::record_nudged(dir, session) {
        tracing::debug!("handoff record write failed (non-fatal): {e}");
        return None;
    }
    Some(serde_json::json!({"decision": "block", "reason": STOP_NUDGE}).to_string())
}

/// What PreCompact prints. Its stdout is the compaction summarizer's
/// instructions, not the agent's context.
pub(super) const PRE_COMPACT_INSTRUCTIONS: &str = "Keep these in the summary, each under its own \
heading: Done (what this session finished), Next (what it was about to do), Learned (what cost \
effort: failed approaches, surprises, hazards) and Open (unfinished tasks and questions). Keep \
the names of any EngramDB handoffs the session saved or loaded, and every durable decision (with \
its reason), hazard and verified observation, so they can still be stored in EngramDB.";

#[cfg(test)]
mod tests {
    use super::super::events::{
        process_hook_input, process_post_tool_use, process_session_start,
        process_user_prompt_submit,
    };
    use super::*;
    use engramdb::ops::handoff::{save, Predecessors, SaveInput};
    use engramdb::storage::InMemoryRegistry;
    use engramdb::types::EngramConfig;
    use tempfile::TempDir;

    async fn store() -> (TempDir, MemoryStore) {
        let dir = TempDir::new().unwrap();
        let store = MemoryStore::init(dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        (dir, store)
    }

    async fn save_one(store: &MemoryStore, what: &str, session: &str) -> String {
        let mut i = SaveInput::new(format!(
            "## What Was Worked On\n{what}\n\n## In Progress\nhalfway through {what}\n"
        ));
        i.session_id = Some(session.into());
        i.predecessors = Predecessors::None;
        i.git = Some(ho::git::GitState::default());
        save(store, None, &EngramConfig::default(), i, Surface::Cli)
            .await
            .unwrap()
            .name
    }

    fn context(out: &str) -> String {
        let v: serde_json::Value = serde_json::from_str(out).unwrap();
        v["hookSpecificOutput"]["additionalContext"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn handoff_tools_are_found_under_engramdbs_server_names_only() {
        for name in [
            "mcp__plugin_engram_memory__handoff_save",
            "mcp__engramdb__handoff_save",
        ] {
            assert_eq!(handoff_tool(name), Some(HandoffTool::Save), "{name}");
        }
        assert_eq!(
            handoff_tool("mcp__engramdb__handoff_load"),
            Some(HandoffTool::Load)
        );
        for name in [
            "mcp__engramdb__handoff_list",
            "handoff_save",
            "Write",
            "mcp__x__y__handoff_saves",
            "mcp__my-server__handoff_save",
            "mcp__other__engramdb__handoff_save",
        ] {
            assert_eq!(handoff_tool(name), None, "{name}");
        }
    }

    #[test]
    fn the_session_id_is_added_to_the_handoff_tools_input() {
        let event = serde_json::json!({
            "session_id": "abc-123",
            "tool_name": "mcp__plugin_engram_memory__handoff_save",
            "tool_input": {"content": "## What Was Worked On\nx", "learned": [{"summary": "s"}]},
        });
        let out = session_injection(&event.to_string()).unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        let h = &v["hookSpecificOutput"];
        assert_eq!(h["hookEventName"], "PreToolUse");
        assert_eq!(h["permissionDecision"], "allow");
        assert_eq!(h["updatedInput"]["session_id"], "abc-123");
        assert_eq!(h["updatedInput"]["content"], "## What Was Worked On\nx");
        assert_eq!(h["updatedInput"]["learned"][0]["summary"], "s");

        // The agent's own id is kept; other tools and unsafe ids are left alone.
        let mut own = event.clone();
        own["tool_input"]["session_id"] = "mine".into();
        assert_eq!(session_injection(&own.to_string()), None);
        let mut other = event.clone();
        other["tool_name"] = "mcp__engramdb__handoff_list".into();
        assert_eq!(session_injection(&other.to_string()), None);
        let mut bad = event.clone();
        bad["session_id"] = "../x".into();
        assert_eq!(session_injection(&bad.to_string()), None);
        assert_eq!(session_injection("not json"), None);
    }

    #[tokio::test]
    async fn pre_tool_use_answers_a_handoff_tool_with_the_session() {
        let (dir, store) = store().await;
        let event = serde_json::json!({
            "session_id": "s-1",
            "tool_name": "mcp__engramdb__handoff_load",
            "tool_input": {},
        });
        let out = process_hook_input(&event.to_string(), dir.path(), store)
            .await
            .unwrap()
            .unwrap();
        assert!(
            out.contains("\"updatedInput\":{\"session_id\":\"s-1\"}"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn post_tool_use_counts_edits_and_records_saves_and_loads() {
        let (dir, _store) = store().await;
        let d = dir.path();
        let edit = |agent: Option<&str>| {
            let mut e = serde_json::json!({
                "session_id": "s-1",
                "tool_name": "Edit",
                "tool_input": {"file_path": d.join("a.rs").to_str().unwrap()},
            });
            if let Some(a) = agent {
                e["agent_id"] = a.into();
            }
            e.to_string()
        };
        process_post_tool_use(&edit(None), d).await.unwrap();
        process_post_tool_use(&edit(None), d).await.unwrap();
        // A refused save is not a save.
        for response in [
            serde_json::json!("Error: missing section"),
            serde_json::json!({"content": [], "isError": true}),
        ] {
            let failed = serde_json::json!({
                "session_id": "s-1",
                "tool_name": "mcp__engramdb__handoff_save",
                "tool_response": response,
            });
            process_post_tool_use(&failed.to_string(), d).await.unwrap();
        }
        assert!(!handoff_state::read(d, "s-1").saved);
        process_post_tool_use(&edit(Some("sub-1")), d)
            .await
            .unwrap();
        let save = serde_json::json!({
            "session_id": "s-1",
            "tool_name": "mcp__plugin_engram_memory__handoff_save",
            "tool_input": {},
            "tool_response": [{"type": "text", "text": "{}"}],
        });
        assert_eq!(
            process_post_tool_use(&save.to_string(), d).await.unwrap(),
            None
        );
        let r = handoff_state::read(d, "s-1");
        assert_eq!(r.edits, 2, "subagent edits are not counted");
        assert!(r.saved && !r.loaded);

        // A directory with no store collects nothing.
        let bare = TempDir::new().unwrap();
        process_post_tool_use(&save.to_string(), bare.path())
            .await
            .unwrap();
        assert!(!bare.path().join(".engramdb").exists());
    }

    #[tokio::test]
    async fn session_start_injects_the_digest_and_compaction_adds_the_reminder() {
        let (dir, store) = store().await;
        let d = dir.path();
        let name = save_one(&store, "the parser", "s-0").await;
        let start = serde_json::json!({"session_id": "s-1", "source": "startup"}).to_string();
        let out = process_session_start(d, 0.0, &start)
            .await
            .unwrap()
            .unwrap();
        let text = context(&out);
        assert!(text.contains(&name), "{text}");
        assert!(text.contains("halfway through the parser"), "{text}");
        assert!(text.contains(ho::LOAD_HINT), "{text}");
        assert!(!text.contains(ho::SAVE_REMINDER));
        assert!(
            text.chars().count()
                <= super::super::format::SESSION_CONTEXT_BUDGET
                    + super::super::format::REFLECTION_NUDGE.len()
                    + 2,
            "{}",
            text.chars().count()
        );
        let r = handoff_state::read(d, "s-1");
        assert!(r.started_ms.is_some() && r.digest_shown);

        let compact = serde_json::json!({"session_id": "s-1", "source": "compact"}).to_string();
        let text = context(
            &process_session_start(d, 0.0, &compact)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(ho::SAVE_REMINDER), "{text}");
        handoff_state::record_saved(d, "s-1").unwrap();
        let text = context(
            &process_session_start(d, 0.0, &compact)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(!text.contains(ho::SAVE_REMINDER), "{text}");
    }

    /// A large `digest_chars` with many long handoffs still keeps both
    /// injections inside their hook budgets.
    #[tokio::test]
    async fn a_large_digest_setting_stays_inside_the_hook_budgets() {
        let (dir, store) = store().await;
        let d = dir.path();
        std::fs::write(
            d.join(".engramdb/config.toml"),
            "[handoff]\ndigest_chars = 4000\nmax_loaded = 20\n\n[hooks]\nprompt_context_budget = 1400\n",
        )
        .unwrap();
        let long = "a long line of work ".repeat(40);
        for i in 0..6 {
            save_one(&store, &format!("{long} {i}"), &format!("s-{i}")).await;
        }
        let start = serde_json::json!({"session_id": "s-9", "source": "compact"}).to_string();
        let text = context(
            &process_session_start(d, 0.0, &start)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(ho::SAVE_REMINDER), "{text}");
        assert!(
            text.chars().count()
                <= super::super::format::SESSION_CONTEXT_BUDGET
                    + super::super::format::REFLECTION_NUDGE.len()
                    + 2,
            "{}",
            text.chars().count()
        );

        let prompt =
            serde_json::json!({"session_id": "s-8", "prompt": "where were we"}).to_string();
        let text = context(
            &process_user_prompt_submit(&prompt, d)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(ho::LOAD_HINT), "{text}");
        assert!(
            text.chars().count() <= 1400,
            "{} {text}",
            text.chars().count()
        );
    }

    #[tokio::test]
    async fn a_clear_carries_the_session_handoff_to_the_next_session() {
        let (dir, store) = store().await;
        let d = dir.path();
        let first = save_one(&store, "first work", "s-0").await;
        let second = save_one(&store, "second work", "s-1").await;
        handoff_state::record_saved(d, "s-0").unwrap();
        let end = serde_json::json!({"session_id": "s-0", "reason": "clear"});
        session_end(
            &HookEvent::parse(&end.to_string()).unwrap(),
            d,
            Some(&store),
        )
        .await;
        let start = serde_json::json!({"session_id": "s-2", "source": "clear"}).to_string();
        let text = context(
            &process_session_start(d, 0.0, &start)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(&first), "{text}");
        assert!(
            !text.contains(&second),
            "only the carried one, not the newest: {text}"
        );
        // Used once.
        assert!(handoff_state::take_carry(d).is_empty());
    }

    #[tokio::test]
    async fn a_real_end_without_a_save_is_recorded() {
        let (dir, _store) = store().await;
        let d = dir.path();
        handoff_state::record_edit(d, "s-1").unwrap();
        let end = |s: &str, reason: &str| {
            serde_json::json!({"session_id": s, "reason": reason, "transcript_path": "/t.jsonl"})
                .to_string()
        };
        let e = end("s-1", "prompt_input_exit");
        session_end(&HookEvent::parse(&e).unwrap(), d, None).await;
        // No transcript (another harness): no copy will ever exist, no marker.
        handoff_state::record_edit(d, "s-5").unwrap();
        let e = serde_json::json!({"session_id": "s-5", "reason": "other"}).to_string();
        session_end(&HookEvent::parse(&e).unwrap(), d, None).await;
        handoff_state::record_saved(d, "s-2").unwrap();
        handoff_state::record_edit(d, "s-2").unwrap();
        let e = end("s-2", "logout");
        session_end(&HookEvent::parse(&e).unwrap(), d, None).await;
        // No edits: nothing to draft from, no marker.
        let e = end("s-4", "other");
        session_end(&HookEvent::parse(&e).unwrap(), d, None).await;
        let e = end("s-3", "clear");
        session_end(&HookEvent::parse(&e).unwrap(), d, None).await;
        let ended: Vec<String> = handoff_state::ended_without_handoff(d)
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(ended, vec!["s-1".to_string()]);
        assert_eq!(handoff_state::read(d, "s-1"), Default::default());
    }

    #[tokio::test]
    async fn stop_asks_once_after_enough_work() {
        let bare = TempDir::new().unwrap();
        let stop_in = |s: &str, active: bool| {
            serde_json::json!({"session_id": s, "stop_hook_active": active}).to_string()
        };
        assert_eq!(stop(&stop_in("s-1", false), bare.path()).await, None);

        let (dir, _store) = store().await;
        let d = dir.path();
        for _ in 0..4 {
            handoff_state::record_edit(d, "s-1").unwrap();
        }
        assert_eq!(stop(&stop_in("s-1", false), d).await, None, "4 edits");
        handoff_state::record_edit(d, "s-1").unwrap();
        assert_eq!(
            stop(&stop_in("s-1", true), d).await,
            None,
            "already continuing"
        );
        let out = stop(&stop_in("s-1", false), d)
            .await
            .expect("asks at 5 edits");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["decision"], "block");
        assert_eq!(v["reason"], STOP_NUDGE);
        assert!(handoff_state::read(d, "s-1").nudged);
        assert_eq!(stop(&stop_in("s-1", false), d).await, None, "once");

        // A session that saved is never asked.
        for _ in 0..5 {
            handoff_state::record_edit(d, "s-2").unwrap();
        }
        handoff_state::record_saved(d, "s-2").unwrap();
        assert_eq!(stop(&stop_in("s-2", false), d).await, None);

        // Long enough without edits: asked.
        let rec = d.join(".engramdb/state/handoff/s-3");
        std::fs::create_dir_all(rec.parent().unwrap()).unwrap();
        std::fs::write(&rec, "T 1000\n").unwrap();
        assert!(stop(&stop_in("s-3", false), d).await.is_some());

        // Switched off.
        std::fs::write(
            d.join(".engramdb/config.toml"),
            "[handoff]\nnudge = false\n",
        )
        .unwrap();
        for _ in 0..5 {
            handoff_state::record_edit(d, "s-4").unwrap();
        }
        assert_eq!(stop(&stop_in("s-4", false), d).await, None);

        // No session id, or garbage: nothing.
        assert_eq!(stop("{}", d).await, None);
        assert_eq!(stop("not json", d).await, None);
    }

    #[tokio::test]
    async fn prompt_phrases_remind_and_load_once() {
        let (dir, store) = store().await;
        let d = dir.path();
        let name = save_one(&store, "the parser", "s-0").await;
        let prompt = |p: &str| serde_json::json!({"session_id": "s-1", "prompt": p}).to_string();
        assert_eq!(
            process_user_prompt_submit(&prompt("fix the lexer"), d)
                .await
                .unwrap(),
            None
        );
        let text = context(
            &process_user_prompt_submit(&prompt("ok, let's wrap up"), d)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(ho::SAVE_REMINDER), "{text}");
        let text = context(
            &process_user_prompt_submit(&prompt("where were we?"), d)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(text.contains(&name), "{text}");
        // Shown once per session.
        assert_eq!(
            process_user_prompt_submit(&prompt("where were we?"), d)
                .await
                .unwrap(),
            None
        );
    }
}
