//! Filtering logic for memory retrieval.
//!
//! This module provides efficient filtering of memory index entries before loading
//! full memory data. Filters are applied at the index level to minimize disk I/O
//! and improve retrieval performance.

use crate::scope::physical;
use crate::storage::{IndexFilterable, IndexForFiltering};
use crate::types::{Epistemic, MemoryType};
use chrono::{DateTime, Utc};
use lancedb::expr::{col, is_in, lit, DfExpr};

/// Trait for index entries that can be filtered by `apply_index_filters`.
///
/// Implemented by both [`IndexFilterable`] (12 columns) and
/// [`IndexForFiltering`] (7 columns), allowing the retrieval pipeline
/// to use a lighter projection without changing filter logic.
pub trait Filterable {
    fn id(&self) -> &str;
    fn type_(&self) -> MemoryType;
    fn tags(&self) -> &[String];
    fn physical(&self) -> &[String];
    fn criticality(&self) -> f64;
    fn expires_at(&self) -> Option<DateTime<Utc>>;
}

impl Filterable for IndexFilterable {
    fn id(&self) -> &str {
        &self.id
    }
    fn type_(&self) -> MemoryType {
        self.type_
    }
    fn tags(&self) -> &[String] {
        &self.tags
    }
    fn physical(&self) -> &[String] {
        &self.physical
    }
    fn criticality(&self) -> f64 {
        self.criticality
    }
    fn expires_at(&self) -> Option<DateTime<Utc>> {
        self.expires_at
    }
}

impl Filterable for IndexForFiltering {
    fn id(&self) -> &str {
        &self.id
    }
    fn type_(&self) -> MemoryType {
        self.type_
    }
    fn tags(&self) -> &[String] {
        &self.tags
    }
    fn physical(&self) -> &[String] {
        &self.physical
    }
    fn criticality(&self) -> f64 {
        self.criticality
    }
    fn expires_at(&self) -> Option<DateTime<Utc>> {
        self.expires_at
    }
}

/// Search filters for restricting retrieval results.
///
/// Logical scope is intentionally absent: it is a scoring signal, not a
/// filter. See [`crate::scope::logical::proximity`].
#[derive(Debug, Clone, Default)]
pub struct SearchFilters {
    /// Filter by memory type
    pub types: Option<Vec<MemoryType>>,

    /// Filter by tags (OR logic - memory must have at least one matching tag)
    pub tags: Option<Vec<String>>,

    /// Filter by physical scope (file path)
    pub physical: Option<String>,

    /// Minimum criticality threshold
    pub min_criticality: Option<f64>,
}

/// Apply filters to a list of index entries.
///
/// Generic over any type implementing [`Filterable`], so it works with both
/// the full `IndexFilterable` (12 columns) and the lightweight
/// `IndexForFiltering` (6 columns).
///
/// # Arguments
/// * `entries` - The index entries to filter
/// * `filters` - The filter criteria to apply
///
/// # Returns
/// Filtered list of index entries
#[inline]
fn memory_type_bit(t: MemoryType) -> u16 {
    match t {
        MemoryType::Decision => 1 << 0,
        MemoryType::Convention => 1 << 1,
        MemoryType::Hazard => 1 << 2,
        MemoryType::Context => 1 << 3,
        MemoryType::Intent => 1 << 4,
        MemoryType::Relationship => 1 << 5,
        MemoryType::Debug => 1 << 6,
        MemoryType::Preference => 1 << 7,
        MemoryType::Handoff => 1 << 8,
        // Not in the mask: an unknown type matches only by name
        // (see `apply_index_filters`).
        MemoryType::Other(_) => 0,
    }
}

pub fn apply_index_filters<T: Filterable>(entries: Vec<T>, filters: &SearchFilters) -> Vec<T> {
    let type_mask: Option<u16> = filters.types.as_ref().map(|types| {
        types
            .iter()
            .fold(0u16, |mask, &t| mask | memory_type_bit(t))
    });
    // Handoffs are left out unless the filter names their type: they are
    // notes for the next session, loaded by the handoff commands and the
    // SessionStart digest, and would otherwise show twice (plan D7).
    let handoffs_wanted = type_mask.is_some_and(|m| m & memory_type_bit(MemoryType::Handoff) != 0);
    entries
        .into_iter()
        .filter(|entry| {
            if !handoffs_wanted && entry.type_() == MemoryType::Handoff {
                return false;
            }
            // Filter by type
            if let Some(mask) = type_mask {
                let t = entry.type_();
                let hit = match t {
                    MemoryType::Other(_) => {
                        filters.types.as_ref().is_some_and(|ts| ts.contains(&t))
                    }
                    _ => (mask & memory_type_bit(t)) != 0,
                };
                if !hit {
                    return false;
                }
            }

            // Filter by tags (OR logic - at least one tag must match)
            if let Some(ref filter_tags) = filters.tags {
                if !filter_tags.iter().any(|tag| entry.tags().contains(tag)) {
                    return false;
                }
            }

            // Filter by physical scope
            if let Some(ref physical_path) = filters.physical {
                if !physical::matches(entry.physical(), physical_path) {
                    return false;
                }
            }

            // Filter by minimum criticality
            if let Some(min_crit) = filters.min_criticality {
                if entry.criticality() < min_crit {
                    return false;
                }
            }

            true
        })
        .collect()
}

/// Build a LanceDB `WHERE`-clause predicate for the scalar filters that push
/// down cleanly into the index scan: memory `type`, minimum `criticality`, and
/// (optionally) expiry.
///
/// Returns `None` when no clause applies (whole-table scan). The predicate is a
/// *conservative narrowing* of [`apply_index_filters`] + the engine's expiry
/// pre-filter: the caller still runs those Rust filters afterwards, so an
/// over-permissive predicate never changes the final result set — it only
/// reduces how many rows reach `get_batch`.
///
/// Only clean scalar columns are pushed down here. `tags` (a JSON-encoded Utf8
/// column with no SQL `contains`), `physical` (glob matching), and `logical`
/// (hierarchical dot-notation) stay in Rust.
///
/// # Inputs and escaping
/// * `types` — pushed as `type IN ('decision', ...)`. Values are formatted from
///   the [`MemoryType`] enum (never raw user strings) and single-quote-escaped,
///   matching the discipline in `LanceIndex::vector_search` /
///   `find_ids_by_prefix`. `type` is stored lowercased-Debug (e.g. `'decision'`).
/// * `min_criticality` — pushed as `criticality >= X` (Float64 column). Skipped
///   for a non-finite bound so we never emit `criticality >= NaN`; the Rust
///   filter (`< min_crit` is always false for NaN, i.e. keeps everything)
///   remains authoritative in that degenerate case.
/// * `epistemic` — pushed as `epistemic IN ('fact', ...)`, exactly like
///   `types`. Values come from [`Epistemic::as_str`] (the persisted lowercase
///   wire names), never raw user strings.
/// * `exclude_expired_before` — `Some(now)` when expired memories must be
///   dropped, producing `(expires_at IS NULL OR expires_at > '<now>')`.
///   `expires_at` is a nullable rfc3339 Utf8 column; chrono's canonical UTC
///   rfc3339 strings (fixed `+00:00` offset, AutoSi fractions) sort
///   lexicographically in chronological order, so the string `>` agrees with a
///   `DateTime` comparison. `None` leaves expiry entirely to the caller.
/// * `exclude_invalidated_before` — same shape over the `invalidated_at`
///   column (§2.4 default exclusion). A future-dated `invalidated_at`
///   (scheduled invalidation) still passes, exactly like a future
///   `expires_at`.
pub fn build_filter_predicate(
    types: Option<&[MemoryType]>,
    epistemic: Option<&[Epistemic]>,
    min_criticality: Option<f64>,
    exclude_expired_before: Option<DateTime<Utc>>,
    exclude_invalidated_before: Option<DateTime<Utc>>,
) -> Option<String> {
    let mut clauses: Vec<String> = Vec::new();

    if let Some(types) = types {
        if !types.is_empty() {
            let list = types
                .iter()
                .map(|t| {
                    // `type` is persisted as the lowercased Debug name (see
                    // `batch_from_entries` in lance_index.rs). Format from the
                    // enum, then quote it like every other literal.
                    crate::storage::sql::sql_str(t.as_str())
                })
                .collect::<Vec<_>>()
                .join(", ");
            clauses.push(format!("type IN ({})", list));
        }
    }

    if let Some(classes) = epistemic {
        if !classes.is_empty() {
            let list = classes
                .iter()
                .map(|e| format!("'{}'", e.as_str()))
                .collect::<Vec<_>>()
                .join(", ");
            clauses.push(format!("epistemic IN ({})", list));
        }
    }

    if let Some(min_crit) = min_criticality {
        if min_crit.is_finite() {
            clauses.push(format!("criticality >= {}", min_crit));
        }
    }

    if let Some(now) = exclude_expired_before {
        clauses.push(format!(
            "(expires_at IS NULL OR expires_at > '{}')",
            now.to_rfc3339()
        ));
    }

    if let Some(now) = exclude_invalidated_before {
        clauses.push(format!(
            "(invalidated_at IS NULL OR invalidated_at > '{}')",
            now.to_rfc3339()
        ));
    }

    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" AND "))
    }
}

/// Type-safe twin of [`build_filter_predicate`].
///
/// Builds the identical logical predicate as a Datafusion expression instead of
/// a SQL string. Literals travel as typed values, so there is no `'`-escaping
/// step to get wrong — the reason this exists. Feed it to
/// [`MemoryStore::list_for_filtering_where_expr`].
///
/// [`MemoryStore::list_for_filtering_where_expr`]: crate::storage::MemoryStore::list_for_filtering_where_expr
pub fn build_filter_expr(
    types: Option<&[MemoryType]>,
    epistemic: Option<&[Epistemic]>,
    min_criticality: Option<f64>,
    exclude_expired_before: Option<DateTime<Utc>>,
    exclude_invalidated_before: Option<DateTime<Utc>>,
) -> Option<DfExpr> {
    let mut clauses: Vec<DfExpr> = Vec::new();

    if let Some(types) = types {
        if !types.is_empty() {
            let list = types.iter().map(|t| lit(t.as_str())).collect::<Vec<_>>();
            clauses.push(is_in(col("type"), list));
        }
    }

    if let Some(classes) = epistemic {
        if !classes.is_empty() {
            let list = classes.iter().map(|e| lit(e.as_str())).collect::<Vec<_>>();
            clauses.push(is_in(col("epistemic"), list));
        }
    }

    if let Some(min_crit) = min_criticality {
        if min_crit.is_finite() {
            clauses.push(col("criticality").gt_eq(lit(min_crit)));
        }
    }

    // `NULL OR > now` mirrors the string builder exactly: a row with no expiry
    // never expires, and a future-dated stamp is still live.
    if let Some(now) = exclude_expired_before {
        clauses.push(
            col("expires_at")
                .is_null()
                .or(col("expires_at").gt(lit(now.to_rfc3339()))),
        );
    }

    if let Some(now) = exclude_invalidated_before {
        clauses.push(
            col("invalidated_at")
                .is_null()
                .or(col("invalidated_at").gt(lit(now.to_rfc3339()))),
        );
    }

    clauses.into_iter().reduce(|acc, c| acc.and(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Status, Visibility};
    use chrono::Utc;

    fn create_test_entry(
        id: &str,
        type_: MemoryType,
        tags: Vec<String>,
        physical: Vec<String>,
        logical: Vec<String>,
        criticality: f64,
    ) -> IndexFilterable {
        IndexFilterable {
            id: id.to_string(),
            type_,
            epistemic: type_.default_epistemic(),
            summary: "Test summary".to_string(),
            physical,
            logical,
            tags,
            criticality,
            status: Status::Active,
            visibility: Visibility::Shared,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            expires_at: None,
            valid_from: None,
            invalidated_at: None,
        }
    }

    #[test]
    fn test_build_filter_predicate() {
        // No inputs -> whole-table scan.
        assert_eq!(build_filter_predicate(None, None, None, None, None), None);
        assert_eq!(
            build_filter_predicate(Some(&[]), Some(&[]), None, None, None),
            None
        );

        // Types format from the enum as lowercased Debug, single-quoted.
        assert_eq!(
            build_filter_predicate(
                Some(&[MemoryType::Decision, MemoryType::Hazard]),
                None,
                None,
                None,
                None
            ),
            Some("type IN ('decision', 'hazard')".to_string())
        );

        // Epistemic classes push down exactly like types.
        assert_eq!(
            build_filter_predicate(
                None,
                Some(&[Epistemic::Fact, Epistemic::Observation]),
                None,
                None,
                None
            ),
            Some("epistemic IN ('fact', 'observation')".to_string())
        );

        // Criticality is a plain Float64 comparison.
        assert_eq!(
            build_filter_predicate(None, None, Some(0.9), None, None),
            Some("criticality >= 0.9".to_string())
        );

        // A non-finite criticality bound is skipped (never emit `>= NaN`).
        assert_eq!(
            build_filter_predicate(None, None, Some(f64::NAN), None, None),
            None
        );

        // Expiry clause guards the nullable rfc3339 column.
        let now = "2026-07-02T00:00:00+00:00"
            .parse::<DateTime<Utc>>()
            .unwrap();
        assert_eq!(
            build_filter_predicate(None, None, None, Some(now), None),
            Some("(expires_at IS NULL OR expires_at > '2026-07-02T00:00:00+00:00')".to_string())
        );

        // Invalidated-exclusion mirrors the expiry clause (§2.4).
        assert_eq!(
            build_filter_predicate(None, None, None, None, Some(now)),
            Some(
                "(invalidated_at IS NULL OR invalidated_at > '2026-07-02T00:00:00+00:00')"
                    .to_string()
            )
        );

        // All clauses AND-combined in a stable order.
        assert_eq!(
            build_filter_predicate(
                Some(&[MemoryType::Decision]),
                Some(&[Epistemic::Decision]),
                Some(0.5),
                Some(now),
                Some(now)
            ),
            Some(
                "type IN ('decision') AND epistemic IN ('decision') AND \
                 criticality >= 0.5 AND \
                 (expires_at IS NULL OR expires_at > '2026-07-02T00:00:00+00:00') AND \
                 (invalidated_at IS NULL OR invalidated_at > '2026-07-02T00:00:00+00:00')"
                    .to_string()
            )
        );
    }

    /// Handoffs are left out of every query unless the types filter names
    /// them (plan D7).
    #[test]
    fn handoffs_are_left_out_unless_named() {
        let entries = vec![
            create_test_entry("1", MemoryType::Decision, vec![], vec![], vec![], 0.5),
            create_test_entry("2", MemoryType::Handoff, vec![], vec![], vec![], 0.5),
        ];
        let ids = |filters: &SearchFilters| -> Vec<String> {
            apply_index_filters(entries.clone(), filters)
                .into_iter()
                .map(|e| e.id)
                .collect()
        };
        assert_eq!(ids(&SearchFilters::default()), vec!["1"]);
        let decisions = SearchFilters {
            types: Some(vec![MemoryType::Decision]),
            ..Default::default()
        };
        assert_eq!(ids(&decisions), vec!["1"]);
        let handoffs = SearchFilters {
            types: Some(vec![MemoryType::Handoff]),
            ..Default::default()
        };
        assert_eq!(ids(&handoffs), vec!["2"]);
        let both = SearchFilters {
            types: Some(vec![MemoryType::Decision, MemoryType::Handoff]),
            ..Default::default()
        };
        assert_eq!(ids(&both), vec!["1", "2"]);
        // The pushdown names the stored spelling.
        assert_eq!(
            build_filter_predicate(Some(&[MemoryType::Handoff]), None, None, None, None),
            Some("type IN ('handoff')".to_string())
        );
    }

    #[test]
    fn test_no_filters() {
        let entries = vec![
            create_test_entry("1", MemoryType::Decision, vec![], vec![], vec![], 0.5),
            create_test_entry("2", MemoryType::Convention, vec![], vec![], vec![], 0.7),
        ];

        let filters = SearchFilters::default();
        let filtered = apply_index_filters(entries.clone(), &filters);

        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn test_filter_by_type() {
        let entries = vec![
            create_test_entry("1", MemoryType::Decision, vec![], vec![], vec![], 0.5),
            create_test_entry("2", MemoryType::Convention, vec![], vec![], vec![], 0.7),
            create_test_entry("3", MemoryType::Hazard, vec![], vec![], vec![], 0.6),
        ];

        let filters = SearchFilters {
            types: Some(vec![MemoryType::Decision, MemoryType::Convention]),
            ..Default::default()
        };

        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 2);
        assert!(filtered
            .iter()
            .all(|e| e.type_ == MemoryType::Decision || e.type_ == MemoryType::Convention));
    }

    #[test]
    fn test_filter_by_tags_or_logic() {
        let entries = vec![
            create_test_entry(
                "1",
                MemoryType::Decision,
                vec!["auth".to_string()],
                vec![],
                vec![],
                0.5,
            ),
            create_test_entry(
                "2",
                MemoryType::Convention,
                vec!["api".to_string(), "rest".to_string()],
                vec![],
                vec![],
                0.7,
            ),
            create_test_entry(
                "3",
                MemoryType::Hazard,
                vec!["database".to_string()],
                vec![],
                vec![],
                0.6,
            ),
        ];

        let filters = SearchFilters {
            tags: Some(vec!["auth".to_string(), "rest".to_string()]),
            ..Default::default()
        };

        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 2); // Entries 1 and 2
    }

    #[test]
    fn test_filter_by_physical_scope() {
        let entries = vec![
            create_test_entry(
                "1",
                MemoryType::Decision,
                vec![],
                vec!["src/api/**".to_string()],
                vec![],
                0.5,
            ),
            create_test_entry(
                "2",
                MemoryType::Convention,
                vec![],
                vec!["src/db/**".to_string()],
                vec![],
                0.7,
            ),
            create_test_entry(
                "3",
                MemoryType::Hazard,
                vec![],
                vec!["/".to_string()],
                vec![],
                0.6,
            ),
        ];

        let filters = SearchFilters {
            physical: Some("src/api/auth/handlers.rs".to_string()),
            ..Default::default()
        };

        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 2); // Entries 1 and 3 (api/** and /)
    }

    #[test]
    fn test_logical_scope_is_not_a_filter() {
        // Logical scope must not exclude memories; it is a scoring signal
        // applied by the retrieval engine. apply_index_filters must
        // completely ignore logical values stored on index entries.
        let entries = vec![
            create_test_entry(
                "1",
                MemoryType::Decision,
                vec![],
                vec![],
                vec!["auth".to_string()],
                0.5,
            ),
            create_test_entry(
                "2",
                MemoryType::Convention,
                vec![],
                vec![],
                vec!["database".to_string()],
                0.7,
            ),
        ];

        let filters = SearchFilters::default();
        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn test_filter_by_min_criticality() {
        let entries = vec![
            create_test_entry("1", MemoryType::Decision, vec![], vec![], vec![], 0.3),
            create_test_entry("2", MemoryType::Convention, vec![], vec![], vec![], 0.7),
            create_test_entry("3", MemoryType::Hazard, vec![], vec![], vec![], 0.9),
        ];

        let filters = SearchFilters {
            min_criticality: Some(0.6),
            ..Default::default()
        };

        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 2); // Entries 2 and 3
    }

    #[test]
    fn test_multiple_filters() {
        let entries = vec![
            create_test_entry(
                "1",
                MemoryType::Decision,
                vec!["auth".to_string()],
                vec!["src/api/**".to_string()],
                vec![],
                0.8,
            ),
            create_test_entry(
                "2",
                MemoryType::Convention,
                vec!["auth".to_string()],
                vec!["src/db/**".to_string()],
                vec![],
                0.7,
            ),
            create_test_entry(
                "3",
                MemoryType::Decision,
                vec!["database".to_string()],
                vec!["src/api/**".to_string()],
                vec![],
                0.9,
            ),
        ];

        let filters = SearchFilters {
            types: Some(vec![MemoryType::Decision]),
            tags: Some(vec!["auth".to_string()]),
            physical: Some("src/api/handlers.rs".to_string()),
            min_criticality: Some(0.75),
        };

        let filtered = apply_index_filters(entries, &filters);
        assert_eq!(filtered.len(), 1); // Only entry 1 matches all criteria
        assert_eq!(filtered[0].id, "1");
    }

    // ---- build_filter_expr: the typed twin of build_filter_predicate ------

    /// Both builders must agree on *whether* there is a predicate at all —
    /// `None` means "scan everything", so a disagreement here would silently
    /// change the row set.
    #[test]
    fn test_filter_expr_and_predicate_agree_on_emptiness() {
        assert!(build_filter_predicate(None, None, None, None, None).is_none());
        assert!(build_filter_expr(None, None, None, None, None).is_none());

        // Empty slices carry no signal either.
        assert!(build_filter_predicate(Some(&[]), Some(&[]), None, None, None).is_none());
        assert!(build_filter_expr(Some(&[]), Some(&[]), None, None, None).is_none());

        // A NaN criticality is dropped by both (it can't be a useful bound).
        assert!(build_filter_predicate(None, None, Some(f64::NAN), None, None).is_none());
        assert!(build_filter_expr(None, None, Some(f64::NAN), None, None).is_none());
    }

    /// Each individual clause appears in both encodings. The expression is
    /// compared via its SQL rendering, which is what LanceDB ultimately plans.
    #[test]
    fn test_filter_expr_renders_equivalent_sql() {
        let now = Utc::now();
        let types = [MemoryType::Decision, MemoryType::Convention];

        let sql = build_filter_predicate(Some(&types), None, Some(0.5), Some(now), Some(now))
            .expect("predicate");
        let expr =
            build_filter_expr(Some(&types), None, Some(0.5), Some(now), Some(now)).expect("expr");
        let rendered = lancedb::expr::expr_to_sql_string(&expr).expect("renderable");

        // Same columns and same literals, whichever encoding built them.
        for needle in [
            "type",
            "decision",
            "convention",
            "criticality",
            "expires_at",
            "invalidated_at",
        ] {
            assert!(
                sql.contains(needle),
                "string builder lost `{needle}`: {sql}"
            );
            assert!(
                rendered.contains(needle),
                "expr builder lost `{needle}`: {rendered}"
            );
        }
        // The criticality bound survives as a bound, not as text.
        assert!(sql.contains("criticality >= 0.5"));
        assert!(rendered.contains("0.5"));
    }

    /// The expression builder emits one clause per active filter, ANDed —
    /// matching the string builder's `join(" AND ")`.
    #[test]
    fn test_filter_expr_clause_count_matches() {
        let now = Utc::now();
        let types = [MemoryType::Decision];

        let sql =
            build_filter_predicate(Some(&types), None, Some(0.5), Some(now), None).expect("sql");
        let expr = build_filter_expr(Some(&types), None, Some(0.5), Some(now), None).expect("expr");
        let rendered = lancedb::expr::expr_to_sql_string(&expr).expect("renderable");

        // 3 clauses => 2 top-level ANDs in the string form.
        assert_eq!(sql.matches(" AND ").count(), 2, "{sql}");
        assert_eq!(
            rendered.to_uppercase().matches(" AND ").count(),
            2,
            "{rendered}"
        );
    }
}
