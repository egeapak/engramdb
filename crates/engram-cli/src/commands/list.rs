//! List all memories with optional filtering.

use super::staleness_config;
use crate::output::OutputFormatter;
use anyhow::Result;
use engramdb::ops::{self, ListParams};
use std::path::Path;

/// List all memories, optionally filtered by type, tags, status, and scope.
///
/// Returns index entries (lightweight summaries) rather than full memory data.
///
/// # Arguments
/// * `dir` - The directory containing the EngramDB store
/// * `type_filter` - Filter by memory types (empty = no filter)
/// * `tags_filter` - Filter by tags, OR logic (empty = no filter)
/// * `status_filter` - Filter by status (None = no filter)
/// * `scope_filter` - Filter by scope (matches physical or logical scopes)
/// * `sort_field` - Sort field: "criticality", "created", "updated", "type"
/// * `reverse` - Reverse sort order
/// * `limit` - Maximum number of results to display
/// * `formatter` - Output formatter for displaying the list
#[allow(clippy::too_many_arguments)]
pub async fn run_list(
    dir: &Path,
    global: bool,
    type_filter: Vec<String>,
    epistemic_filter: Vec<String>,
    tags_filter: Vec<String>,
    status_filter: Option<String>,
    scope_filter: Option<String>,
    sort_field: &str,
    reverse: bool,
    limit: Option<usize>,
    include_invalidated: bool,
    verbose: bool,
    formatter: &OutputFormatter,
) -> Result<()> {
    let store = super::open_store(dir, global).await?;
    if let Ok(Some(warning)) = store.check_staleness(&staleness_config(&store).await).await {
        formatter.print_warning(&warning);
    }

    let parsed_sort = ops::parse_sort_field(sort_field)?;

    let params = ListParams {
        types: if type_filter.is_empty() {
            None
        } else {
            Some(type_filter)
        },
        epistemic: if epistemic_filter.is_empty() {
            None
        } else {
            Some(epistemic_filter)
        },
        tags: if tags_filter.is_empty() {
            None
        } else {
            Some(tags_filter)
        },
        status: status_filter,
        scope: scope_filter,
        include_invalidated,
        sort_field: parsed_sort,
        reverse,
        limit,
    };

    let entries = ops::list_memories(&store, &params).await?;
    formatter.print_memory_list(&entries, verbose);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engramdb::ops::list::list_memories;
    use engramdb::ops::SortField;
    use engramdb::storage::{InMemoryRegistry, MemoryStore};
    use engramdb::types::{Memory, MemoryType, Provenance, Status, Visibility};
    use tempfile::TempDir;

    fn create_test_memory(
        id: &str,
        type_: MemoryType,
        criticality: f64,
        physical: Vec<String>,
        logical: Vec<String>,
    ) -> Memory {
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
            physical,
            logical,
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

        // Create memories with different properties
        let mem1 = create_test_memory(
            "mem1",
            MemoryType::Decision,
            0.9,
            vec!["src/main.rs".to_string()],
            vec!["app.core".to_string()],
        );

        let mem2 = create_test_memory(
            "mem2",
            MemoryType::Hazard,
            0.7,
            vec!["src/lib.rs".to_string()],
            vec!["app.utils".to_string()],
        );

        let mem3 = create_test_memory(
            "mem3",
            MemoryType::Convention,
            0.5,
            vec!["tests/test.rs".to_string()],
            vec!["app.core".to_string()],
        );

        // Distinct, explicit timestamps, ordered differently from criticality
        // and from each other, so each sort has its own expected order.
        let base = chrono::Utc::now() - chrono::Duration::hours(1);
        let at = |minutes: i64| base + chrono::Duration::minutes(minutes);
        let (mut mem1, mut mem2, mut mem3) = (mem1, mem2, mem3);
        (mem1.created_at, mem1.updated_at) = (at(3), at(5));
        (mem2.created_at, mem2.updated_at) = (at(1), at(6));
        (mem3.created_at, mem3.updated_at) = (at(2), at(4));

        store.create(&mem1).await.unwrap();
        store.create(&mem2).await.unwrap();
        store.create(&mem3).await.unwrap();

        (temp_dir, store)
    }

    /// The fixture ids a listing names, in the order it names them.
    fn listed(stdout: &str) -> Vec<&'static str> {
        let mut seen: Vec<(usize, &'static str)> = ["mem1", "mem2", "mem3"]
            .into_iter()
            .filter_map(|id| stdout.find(id).map(|at| (at, id)))
            .collect();
        seen.sort();
        seen.into_iter().map(|(_, id)| id).collect()
    }

    #[tokio::test]
    async fn test_scope_filter_physical() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            Some("src/main.rs".to_string()),
            "criticality",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(listed(&cap.stdout()), ["mem1"], "{}", cap.stdout());
    }

    #[tokio::test]
    async fn test_scope_filter_logical() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            Some("app.core".to_string()),
            "criticality",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(listed(&cap.stdout()), ["mem1", "mem3"], "{}", cap.stdout());
    }

    #[tokio::test]
    async fn test_scope_filter_no_match() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            Some("nonexistent".to_string()),
            "criticality",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(listed(&cap.stdout()), [] as [&str; 0], "{}", cap.stdout());
    }

    #[tokio::test]
    async fn test_sort_by_criticality() {
        let (_temp_dir, store) = setup_test_store().await;
        let entries = store.list_summary().await.unwrap();

        // Verify test data has different criticality scores
        assert_eq!(entries.len(), 3);
        let criticalities: Vec<f64> = entries.iter().map(|e| e.criticality).collect();
        assert!(criticalities.contains(&0.9));
        assert!(criticalities.contains(&0.7));
        assert!(criticalities.contains(&0.5));
    }

    #[tokio::test]
    async fn test_sort_by_created() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "created",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(
            listed(&cap.stdout()),
            ["mem2", "mem3", "mem1"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_sort_by_updated() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "updated",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(
            listed(&cap.stdout()),
            ["mem3", "mem1", "mem2"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_sort_by_type() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "type",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(
            listed(&cap.stdout()),
            ["mem3", "mem1", "mem2"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_invalid_sort_field() {
        let (temp_dir, _store) = setup_test_store().await;
        let formatter = OutputFormatter::new(None, false, true);

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "invalid",
            false,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Invalid sort field"));
    }

    #[tokio::test]
    async fn test_reverse_sort() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "criticality",
            true,
            None,
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(
            listed(&cap.stdout()),
            ["mem3", "mem2", "mem1"],
            "{}",
            cap.stdout()
        );
    }

    #[tokio::test]
    async fn test_limit() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            None,
            "criticality",
            false,
            Some(2),
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(listed(&cap.stdout()), ["mem1", "mem2"], "{}", cap.stdout());
    }

    #[tokio::test]
    async fn test_combined_filters_and_sorting() {
        let (temp_dir, _store) = setup_test_store().await;
        let (formatter, cap) = crate::testutil::capturing_plain();

        let result = run_list(
            temp_dir.path(),
            false,
            vec![],
            vec![],
            vec![],
            None,
            Some("app.core".to_string()),
            "criticality",
            false,
            Some(1),
            false,
            false,
            &formatter,
        )
        .await;

        result.unwrap();
        assert_eq!(listed(&cap.stdout()), ["mem1"], "{}", cap.stdout());
    }

    #[tokio::test]
    async fn test_ops_list_memories_directly() {
        let (_temp_dir, store) = setup_test_store().await;

        let params = ListParams {
            types: None,
            epistemic: None,
            tags: None,
            status: None,
            scope: Some("app.core".to_string()),
            sort_field: SortField::Criticality,
            reverse: false,
            limit: None,
            include_invalidated: false,
        };

        let entries = list_memories(&store, &params).await.unwrap();
        assert_eq!(entries.len(), 2); // mem1 and mem3 have app.core
    }

    #[tokio::test]
    async fn test_ops_list_memories_with_limit() {
        let (_temp_dir, store) = setup_test_store().await;

        let params = ListParams {
            types: None,
            epistemic: None,
            tags: None,
            status: None,
            scope: None,
            sort_field: SortField::Criticality,
            reverse: false,
            limit: Some(1),
            include_invalidated: false,
        };

        let entries = list_memories(&store, &params).await.unwrap();
        assert_eq!(entries.len(), 1);
    }
}
