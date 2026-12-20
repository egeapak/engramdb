//! Filtering logic for memory retrieval.
//!
//! This module provides efficient filtering of memory index entries before loading
//! full memory data. Filters are applied at the index level to minimize disk I/O
//! and improve retrieval performance.

use crate::scope::physical;
use crate::storage::{IndexFilterable, IndexForFiltering};
use crate::types::{Epistemic, IndexFilter, MemoryType};
use chrono::{DateTime, Utc};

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

/// The scalar filters the store applies while it reads its index: memory
/// type, epistemic class, minimum criticality, and (when asked) expiry and
/// invalidation at the current time.
///
/// The result is a *conservative narrowing* of [`apply_index_filters`] plus
/// the engine's expiry and validity gates: the caller still runs those Rust
/// filters afterwards, so the index filter never changes the final result
/// set, it only reduces how many rows are read. How a backend applies it is
/// the storage crate's business (`engram_storage::index_filter`).
///
/// `exclude_expired_before` / `exclude_invalidated_before` are `Some(now)`
/// when expired or invalidated memories must be dropped; `None` leaves them
/// to the caller. A future-dated stamp still passes.
pub fn index_filter(
    types: Option<&[MemoryType]>,
    epistemic: Option<&[Epistemic]>,
    min_criticality: Option<f64>,
    exclude_expired_before: Option<DateTime<Utc>>,
    exclude_invalidated_before: Option<DateTime<Utc>>,
) -> IndexFilter {
    IndexFilter {
        types: types.map(<[_]>::to_vec).unwrap_or_default(),
        epistemic: epistemic.map(<[_]>::to_vec).unwrap_or_default(),
        min_criticality,
        live_expiry_at: exclude_expired_before,
        live_validity_at: exclude_invalidated_before,
    }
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
    fn test_index_filter() {
        // No inputs: an empty filter, the whole index is read.
        assert!(index_filter(None, None, None, None, None).is_empty());
        assert!(index_filter(Some(&[]), Some(&[]), None, None, None).is_empty());
        // A non-finite criticality bound filters nothing.
        assert!(index_filter(None, None, Some(f64::NAN), None, None).is_empty());

        let now = "2026-07-02T00:00:00+00:00"
            .parse::<DateTime<Utc>>()
            .unwrap();
        assert_eq!(
            index_filter(
                Some(&[MemoryType::Decision, MemoryType::Hazard]),
                Some(&[Epistemic::Fact]),
                Some(0.5),
                Some(now),
                None
            ),
            IndexFilter {
                types: vec![MemoryType::Decision, MemoryType::Hazard],
                epistemic: vec![Epistemic::Fact],
                min_criticality: Some(0.5),
                live_expiry_at: Some(now),
                live_validity_at: None,
            }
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
        // The index filter names the type; its stored spelling is pinned in
        // `engram_storage::index_filter`.
        assert_eq!(
            index_filter(Some(&[MemoryType::Handoff]), None, None, None, None).types,
            vec![MemoryType::Handoff]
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
}
