//! Renders an [`IndexFilter`] for the LanceDB memories table.
//!
//! [`IndexFilter`] is the backend-neutral form the retrieval engine builds;
//! this module is the one place that turns it into a LanceDB predicate:
//! [`to_sql`], a `WHERE` string the engine pushes down. A second rendering,
//! `to_expr` (a DataFusion expression), is kept for the tests only. Both mean
//! exactly what [`IndexFilter::matches`] means; the tests below check that on
//! a real table.
//!
//! Only clean scalar columns are filtered here. `tags` (a JSON-encoded Utf8
//! column with no SQL `contains`), `physical` (glob matching) and `logical`
//! (hierarchical dot-notation) stay in the caller's Rust filters.

use crate::sql::sql_str;
use engram_types::IndexFilter;
#[cfg(test)]
use lancedb::expr::{col, is_in, lit, DfExpr};

/// The filter as a LanceDB `WHERE` clause, or `None` when it filters
/// nothing ([`IndexFilter::is_empty`]).
///
/// * `types` — `type IN ('decision', ...)`. Values come from
///   [`engram_types::MemoryType::as_str`] (the stored lowercase name), never
///   raw user strings, and are quoted with [`sql_str`].
/// * `epistemic` — `epistemic IN ('fact', ...)`, the same way, from
///   [`engram_types::Epistemic::as_str`].
/// * `min_criticality` — `criticality >= X` (Float64 column). A non-finite
///   bound is left out, so the clause is never `>= NaN`.
/// * `live_expiry_at` — `(expires_at IS NULL OR expires_at > '<now>')`.
///   `expires_at` is a nullable RFC 3339 Utf8 column; chrono's canonical UTC
///   RFC 3339 strings (fixed `+00:00` offset) sort in time order, so the
///   string `>` agrees with a `DateTime` comparison.
/// * `live_validity_at` — the same shape over `invalidated_at`.
///
/// Clauses are joined with ` AND ` in the order above.
pub fn to_sql(filter: &IndexFilter) -> Option<String> {
    let mut clauses: Vec<String> = Vec::new();

    if !filter.types.is_empty() {
        let list = filter
            .types
            .iter()
            .map(|t| sql_str(t.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        clauses.push(format!("type IN ({list})"));
    }

    if !filter.epistemic.is_empty() {
        let list = filter
            .epistemic
            .iter()
            .map(|e| sql_str(e.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        clauses.push(format!("epistemic IN ({list})"));
    }

    if let Some(min_crit) = filter.criticality_bound() {
        clauses.push(format!("criticality >= {min_crit}"));
    }

    if let Some(now) = filter.live_expiry_at {
        clauses.push(format!(
            "(expires_at IS NULL OR expires_at > '{}')",
            now.to_rfc3339()
        ));
    }

    if let Some(now) = filter.live_validity_at {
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

/// The SQL predicate that tests whether a memory's `tags` contain `tag`, as
/// the LanceDB backend renders it. For benches that measure tag pushdown.
pub fn tag_contains_sql(tag: &str) -> String {
    crate::backend::lance::memories::LanceIndex::tag_contains_predicate(tag)
}

/// How many columns the LanceDB backend builds a scalar index on
/// (`MemoryStore::create_scalar_indexes` on a fresh store). For benches.
pub fn scalar_index_count() -> usize {
    crate::backend::lance::memories::LanceIndex::SCALAR_INDEX_PLAN.len()
}

/// The filter as a DataFusion expression, or `None` when it filters
/// nothing. The same predicate as [`to_sql`], with typed literals. Only
/// the tests use it, to check that both renderings select the same rows.
#[cfg(test)]
pub(crate) fn to_expr(filter: &IndexFilter) -> Option<DfExpr> {
    let mut clauses: Vec<DfExpr> = Vec::new();

    if !filter.types.is_empty() {
        let list = filter.types.iter().map(|t| lit(t.as_str())).collect();
        clauses.push(is_in(col("type"), list));
    }

    if !filter.epistemic.is_empty() {
        let list = filter.epistemic.iter().map(|e| lit(e.as_str())).collect();
        clauses.push(is_in(col("epistemic"), list));
    }

    if let Some(min_crit) = filter.criticality_bound() {
        clauses.push(col("criticality").gt_eq(lit(min_crit)));
    }

    // `NULL OR > now`, as in `to_sql`: a row with no expiry never expires,
    // and a future-dated stamp is still live.
    if let Some(now) = filter.live_expiry_at {
        clauses.push(
            col("expires_at")
                .is_null()
                .or(col("expires_at").gt(lit(now.to_rfc3339()))),
        );
    }

    if let Some(now) = filter.live_validity_at {
        clauses.push(
            col("invalidated_at")
                .is_null()
                .or(col("invalidated_at").gt(lit(now.to_rfc3339()))),
        );
    }

    clauses.into_iter().reduce(|acc, c| acc.and(c))
}

#[cfg(test)]
#[cfg_attr(feature = "store-lmdb", allow(unused_imports))]
mod tests {
    use super::*;
    use crate::registry::InMemoryRegistry;
    use crate::{FilterProjection, MemoryStore};
    use chrono::{DateTime, Duration, Utc};
    use engram_types::{Epistemic, Memory, MemoryType, Provenance, Visibility};
    use std::collections::BTreeSet;

    fn at(s: &str) -> DateTime<Utc> {
        s.parse().unwrap()
    }

    #[test]
    fn sql_rendering_is_pinned() {
        assert_eq!(to_sql(&IndexFilter::default()), None);
        let nan = IndexFilter {
            min_criticality: Some(f64::NAN),
            ..Default::default()
        };
        assert_eq!(to_sql(&nan), None);

        let types = IndexFilter {
            types: vec![MemoryType::Decision, MemoryType::Hazard],
            ..Default::default()
        };
        assert_eq!(
            to_sql(&types).as_deref(),
            Some("type IN ('decision', 'hazard')")
        );
        let handoff = IndexFilter {
            types: vec![MemoryType::Handoff],
            ..Default::default()
        };
        assert_eq!(to_sql(&handoff).as_deref(), Some("type IN ('handoff')"));

        let classes = IndexFilter {
            epistemic: vec![Epistemic::Fact, Epistemic::Observation],
            ..Default::default()
        };
        assert_eq!(
            to_sql(&classes).as_deref(),
            Some("epistemic IN ('fact', 'observation')")
        );

        let crit = IndexFilter {
            min_criticality: Some(0.9),
            ..Default::default()
        };
        assert_eq!(to_sql(&crit).as_deref(), Some("criticality >= 0.9"));

        let now = at("2026-07-02T00:00:00+00:00");
        let expiry = IndexFilter {
            live_expiry_at: Some(now),
            ..Default::default()
        };
        assert_eq!(
            to_sql(&expiry).as_deref(),
            Some("(expires_at IS NULL OR expires_at > '2026-07-02T00:00:00+00:00')")
        );
        let validity = IndexFilter {
            live_validity_at: Some(now),
            ..Default::default()
        };
        assert_eq!(
            to_sql(&validity).as_deref(),
            Some("(invalidated_at IS NULL OR invalidated_at > '2026-07-02T00:00:00+00:00')")
        );

        let all = IndexFilter {
            types: vec![MemoryType::Decision],
            epistemic: vec![Epistemic::Decision],
            min_criticality: Some(0.5),
            live_expiry_at: Some(now),
            live_validity_at: Some(now),
        };
        assert_eq!(
            to_sql(&all).as_deref(),
            Some(
                "type IN ('decision') AND epistemic IN ('decision') AND \
                 criticality >= 0.5 AND \
                 (expires_at IS NULL OR expires_at > '2026-07-02T00:00:00+00:00') AND \
                 (invalidated_at IS NULL OR invalidated_at > '2026-07-02T00:00:00+00:00')"
            )
        );
    }

    #[test]
    fn both_renderings_agree_on_emptiness() {
        for f in [
            IndexFilter::default(),
            IndexFilter {
                min_criticality: Some(f64::INFINITY),
                ..Default::default()
            },
        ] {
            assert!(f.is_empty());
            assert!(to_sql(&f).is_none());
            assert!(to_expr(&f).is_none());
        }
        let f = IndexFilter {
            min_criticality: Some(0.1),
            ..Default::default()
        };
        assert!(!f.is_empty());
        assert!(to_sql(&f).is_some());
        assert!(to_expr(&f).is_some());
    }

    /// On a real table, both renderings select exactly the rows
    /// [`IndexFilter::matches`] keeps, for every filter shape.
    // SQL is LanceDB's; LMDB evaluates `IndexFilter::matches` itself.
    #[cfg(not(feature = "store-lmdb"))]
    #[tokio::test]
    async fn renderings_select_what_matches_keeps() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();

        let now = Utc::now();
        let past = Some(now - Duration::days(1));
        let future = Some(now + Duration::days(1));
        // (type, class, criticality, expires_at, invalidated_at)
        type Spec = (
            MemoryType,
            Epistemic,
            f64,
            Option<DateTime<Utc>>,
            Option<DateTime<Utc>>,
        );
        let specs: &[Spec] = &[
            (MemoryType::Decision, Epistemic::Decision, 0.95, None, None),
            (MemoryType::Decision, Epistemic::Fact, 0.30, None, None),
            // NaN passes every bound (Arrow's total order puts it above
            // every number); -0.0 passes a bound of 0.
            (
                MemoryType::Decision,
                Epistemic::Decision,
                f64::NAN,
                None,
                None,
            ),
            (MemoryType::Decision, Epistemic::Fact, -0.0, None, None),
            (MemoryType::Decision, Epistemic::Decision, 0.95, past, None),
            (
                MemoryType::Decision,
                Epistemic::Decision,
                0.95,
                future,
                None,
            ),
            (MemoryType::Hazard, Epistemic::Observation, 0.99, None, past),
            (MemoryType::Hazard, Epistemic::Fact, 0.50, None, future),
            (MemoryType::Context, Epistemic::Fact, 0.99, None, None),
            (
                MemoryType::Convention,
                Epistemic::Decision,
                0.90,
                past,
                past,
            ),
        ];
        for (i, (ty, class, crit, expires, invalidated)) in specs.iter().enumerate() {
            let mut m = Memory::new(
                *ty,
                format!("summary {i}"),
                format!("content {i}"),
                Provenance::human(),
            );
            m.visibility = Visibility::Shared;
            m.epistemic = *class;
            m.criticality = *crit;
            m.expires_at = *expires;
            m.invalidated_at = *invalidated;
            store.create(&m).await.unwrap();
        }
        let rows = store.list_filterable().await.unwrap();
        assert_eq!(rows.len(), specs.len());

        let filters = [
            IndexFilter::default(),
            IndexFilter {
                types: vec![MemoryType::Decision, MemoryType::Hazard],
                ..Default::default()
            },
            IndexFilter {
                epistemic: vec![Epistemic::Fact],
                ..Default::default()
            },
            IndexFilter {
                min_criticality: Some(0.9),
                ..Default::default()
            },
            IndexFilter {
                min_criticality: Some(0.0),
                ..Default::default()
            },
            IndexFilter {
                live_expiry_at: Some(now),
                ..Default::default()
            },
            IndexFilter {
                live_validity_at: Some(now),
                ..Default::default()
            },
            IndexFilter {
                types: vec![MemoryType::Decision, MemoryType::Hazard],
                epistemic: vec![Epistemic::Decision, Epistemic::Observation],
                min_criticality: Some(0.9),
                live_expiry_at: Some(now),
                live_validity_at: Some(now),
            },
        ];
        for filter in &filters {
            let expected: BTreeSet<String> = rows
                .iter()
                .filter(|r| {
                    filter.matches(
                        r.type_,
                        r.epistemic,
                        r.criticality,
                        r.expires_at,
                        r.invalidated_at,
                    )
                })
                .map(|r| r.id.clone())
                .collect();
            let by_sql: BTreeSet<String> = store
                .list_for_filtering_matching(filter, FilterProjection::NoStems)
                .await
                .unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            assert_eq!(by_sql, expected, "SQL rendering differs for {filter:?}");
            let by_expr: BTreeSet<String> = match to_expr(filter) {
                Some(expr) => store
                    .list_for_filtering_where_expr(expr)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect(),
                None => rows.iter().map(|r| r.id.clone()).collect(),
            };
            assert_eq!(by_expr, expected, "expression differs for {filter:?}");
        }
        // The combined filter keeps the two live, critical
        // decision/observation rows of type Decision or Hazard, and the NaN
        // one.
        let combined = filters.last().unwrap();
        let kept = rows
            .iter()
            .filter(|r| {
                combined.matches(
                    r.type_,
                    r.epistemic,
                    r.criticality,
                    r.expires_at,
                    r.invalidated_at,
                )
            })
            .count();
        assert_eq!(kept, 3);
    }
}
