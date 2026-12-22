//! Get a single memory by ID.

use super::staleness_config;
use crate::output::{outln, outraw, OutputFormatter};
use anyhow::{Context, Result};
use engramdb::ops::get_memory;
use engramdb::storage::paths;
use engramdb::types::Visibility;
use std::path::Path;
use tokio::fs;

/// Retrieve and display a single memory by ID.
///
/// Supports prefix matching for the memory ID.
///
/// # Arguments
/// * `dir` - The directory containing the EngramDB store
/// * `id` - The memory ID or prefix
/// * `full` - Show complete details without truncation
/// * `raw` - Output the raw markdown file contents
/// * `path_only` - Print the memory's file path instead of content
/// * `formatter` - Output formatter for displaying the memory
pub async fn run_get(
    dir: &Path,
    global: bool,
    id: &str,
    full: bool,
    raw: bool,
    path_only: bool,
    formatter: &OutputFormatter,
) -> Result<()> {
    let store = super::open_store(dir, global).await?;
    if let Ok(Some(warning)) = store.check_staleness(&staleness_config(&store).await).await {
        formatter.print_warning(&warning);
    }
    let memory = get_memory(&store, id).await?;
    engramdb::ops::record_fetched(
        &store,
        &memory.id,
        engramdb::ops::Surface::Cli,
        engramdb::ops::usage::session_id_from_env().as_deref(),
    )
    .await;

    // Resolve the memory's on-disk path. Shared memories live under the
    // *store's* project directory — which differs from the `dir` parameter
    // under `--global` (the global store, not the cwd project). Using `dir`
    // here resolved a nonexistent path for global Shared memories (finding #2).
    // Looked up by id, never built from the title: a hand edit changes the
    // title and leaves the file its old name until the next write.
    if path_only || raw {
        let shared = paths::memories_dir(&store.project_dir);
        let personal = paths::personal_memories_dir(&store.project_id)?;
        let dirs = match memory.visibility {
            Visibility::Shared => [shared, personal],
            Visibility::Personal => [personal, shared],
        };
        let mut file = None;
        for dir in &dirs {
            file = paths::find_memory_in_dir(dir, &memory.id).await;
            if file.is_some() {
                break;
            }
        }
        let file = file.with_context(|| format!("no file found for memory {}", memory.id))?;
        if path_only {
            outln!(formatter, "{}", file.display());
        } else {
            let content = fs::read_to_string(&file).await?;
            outraw!(formatter, "{}", content);
        }
        return Ok(());
    }

    // Edges, both directions, with the default filter (dangling, invalidated
    // and rejected hidden but counted). A read failure here is not a reason
    // to withhold the memory itself: show it without, and say so.
    let links = match engramdb::ops::links::links_of(
        &store,
        &memory.id,
        &engramdb::ops::links::LinkFilter::default(),
    )
    .await
    {
        Ok(view) => Some(view),
        Err(e) => {
            formatter.print_warning(&format!("could not read this memory's edges: {e:#}"));
            None
        }
    };

    // `--full` is currently the same rendering (nothing is truncated yet).
    let _ = full;
    formatter.print_memory_with_links(&memory, links.as_ref());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::OutputFormatter;
    use engramdb::storage::{InMemoryRegistry, MemoryStore};
    use engramdb::types::{Memory, MemoryType, Provenance, Status, Visibility};
    use tempfile::TempDir;

    fn create_test_memory(id: &str, type_: MemoryType, criticality: f64) -> Memory {
        Memory {
            id: id.to_string(),
            type_,
            epistemic: type_.default_epistemic(),
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            summary: format!("Test summary for {}", id),
            title: None,
            content: format!("Test content for {}", id),
            details: None,
            physical: vec!["src/main.rs".to_string()],
            logical: vec!["app.core".to_string()],
            tags: vec![],
            criticality,
            decay: None,
            provenance: Provenance::human(),
            confidence: 0.9,
            supersedes: vec![],
            status: Status::Active,
            visibility: Visibility::Shared,
            audience: None,
            source_sessions: vec![],
            challenges: vec![],
            links: vec![],
            verified_at: None,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            accessed_at: chrono::Utc::now(),
            expires_at: None,
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        }
    }

    async fn setup_test_store() -> (TempDir, MemoryStore) {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem1 = create_test_memory("mem-test-001-aaa", MemoryType::Decision, 0.9);
        let mem2 = create_test_memory("mem-test-002-bbb", MemoryType::Hazard, 0.7);
        let mem3 = create_test_memory("mem-test-003-ccc", MemoryType::Convention, 0.3);

        store.create(&mem1).await.unwrap();
        store.create(&mem2).await.unwrap();
        store.create(&mem3).await.unwrap();

        (temp_dir, store)
    }

    #[tokio::test]
    async fn test_get_existing_memory() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_get(
            temp_dir.path(),
            false,
            "mem-test-001-aaa",
            false,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        let out = cap.stdout();
        assert!(out.starts_with("ID: mem-test-001-aaa\n"), "{out}");
        assert!(
            out.contains("Summary: Test summary for mem-test-001-aaa\n"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn test_get_prefix_match() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        // Use a unique prefix that matches only one memory
        let result = run_get(
            temp_dir.path(),
            false,
            "mem-test-001",
            false,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        let out = cap.stdout();
        assert!(
            out.starts_with("ID: mem-test-001-aaa\n"),
            "the prefix resolves to the full id: {out}"
        );
    }

    #[tokio::test]
    async fn test_get_nonexistent() {
        let (temp_dir, _store) = setup_test_store().await;
        let formatter = OutputFormatter::new(None, false, true);

        let result = run_get(
            temp_dir.path(),
            false,
            "nonexistent-id",
            false,
            false,
            false,
            &formatter,
        )
        .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_get_global_targets_global_store() {
        // Seed a memory directly into the global store (no embeddings).
        let _lock = engramdb::storage::test_support::acquire_global_test_lock().await;
        let global = MemoryStore::open_global().await.unwrap();
        let mem = create_test_memory("global-mem-001-zzz", MemoryType::Decision, 0.9);
        global.create(&mem).await.unwrap();

        // A project dir that was never initialized as an EngramDB store.
        let temp_dir = TempDir::new().unwrap();
        let formatter = OutputFormatter::new(None, false, true);

        // With --global, the memory resolves out of the global store...
        let global_result = run_get(
            temp_dir.path(),
            true,
            "global-mem-001-zzz",
            false,
            false,
            false,
            &formatter,
        )
        .await;
        assert!(global_result.is_ok(), "global lookup should succeed");

        // ...while the same command without --global targets the (uninitialized)
        // project store and fails — proving the flag changes the target store.
        let project_result = run_get(
            temp_dir.path(),
            false,
            "global-mem-001-zzz",
            false,
            false,
            false,
            &formatter,
        )
        .await;
        assert!(
            project_result.is_err(),
            "project lookup must not see global memories"
        );
    }

    /// `get` by prefix records one `fetched` event with the full id; no
    /// session id in the environment means none on the event.
    #[tokio::test]
    async fn get_records_fetched_with_the_full_id() {
        use engramdb::ops::{Surface, UsageKind};
        std::env::remove_var("CLAUDE_SESSION_ID");
        std::env::remove_var("MCP_SESSION_ID");
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mem = create_test_memory("fetch-me-0001-aaaa", MemoryType::Decision, 0.5);
        store.create(&mem).await.unwrap();
        let formatter = OutputFormatter::new(None, false, true);
        run_get(
            temp_dir.path(),
            false,
            "fetch-me",
            false,
            false,
            false,
            &formatter,
        )
        .await
        .unwrap();
        let events = engramdb::telemetry::usage::load_memory_events(temp_dir.path())
            .unwrap()
            .events;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].memory_id, "fetch-me-0001-aaaa");
        assert_eq!(
            (
                events[0].kind,
                events[0].surface,
                events[0].session_id.as_deref()
            ),
            (UsageKind::Fetched, Surface::Cli, None)
        );
    }
}
