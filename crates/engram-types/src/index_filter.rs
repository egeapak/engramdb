//! [`IndexFilter`]: the scalar filters a store applies while it reads its
//! index, written down without naming a storage engine.
//!
//! Retrieval builds one (`engramdb::retrieval::filters::index_filter`) and
//! hands it to the store. The storage crate renders it for its backend (a
//! LanceDB `WHERE` clause today); a backend that reads rows itself calls
//! [`IndexFilter::matches`]. Both must agree row for row; the storage crate
//! tests that they do.
//!
//! The filter only narrows. The caller still runs its own Rust filters
//! afterwards, so a backend that ignores the filter returns the same final
//! result, only slower.

use crate::{Epistemic, MemoryType};
use chrono::{DateTime, Utc};

/// The scalar filters a store can apply while reading its index.
///
/// Every field is a conjunct: a row passes when it passes each one that is
/// set. An empty list, a `None` and a non-finite `min_criticality` are not
/// filters at all ([`IndexFilter::is_empty`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexFilter {
    /// Keep rows whose type is one of these. Empty: any type.
    pub types: Vec<MemoryType>,
    /// Keep rows whose epistemic class is one of these. Empty: any class.
    pub epistemic: Vec<Epistemic>,
    /// Keep rows with `criticality >= min_criticality`. A non-finite bound is
    /// ignored, so no backend ever compares against `NaN`.
    pub min_criticality: Option<f64>,
    /// `Some(now)`: keep rows with no `expires_at`, or one after `now`.
    pub live_expiry_at: Option<DateTime<Utc>>,
    /// `Some(now)`: keep rows with no `invalidated_at`, or one after `now`
    /// (a scheduled invalidation still passes, like a future expiry).
    pub live_validity_at: Option<DateTime<Utc>>,
}

impl IndexFilter {
    /// The criticality bound, when it is a usable one.
    pub fn criticality_bound(&self) -> Option<f64> {
        self.min_criticality.filter(|c| c.is_finite())
    }

    /// True when no field filters anything: the whole index is read.
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
            && self.epistemic.is_empty()
            && self.criticality_bound().is_none()
            && self.live_expiry_at.is_none()
            && self.live_validity_at.is_none()
    }

    /// Whether a row with these column values passes the filter.
    ///
    /// This is the reference meaning of the filter. A row whose
    /// `criticality` is `NaN` passes any bound: Arrow orders floats by IEEE
    /// total order, where `NaN` is above every number, and the engine's own
    /// Rust gate (`NaN < bound` is false) keeps it too.
    pub fn matches(
        &self,
        type_: MemoryType,
        epistemic: Epistemic,
        criticality: f64,
        expires_at: Option<DateTime<Utc>>,
        invalidated_at: Option<DateTime<Utc>>,
    ) -> bool {
        if !self.types.is_empty() && !self.types.contains(&type_) {
            return false;
        }
        if !self.epistemic.is_empty() && !self.epistemic.contains(&epistemic) {
            return false;
        }
        if let Some(bound) = self.criticality_bound() {
            if !criticality.is_nan() && criticality < bound {
                return false;
            }
        }
        if let (Some(now), Some(at)) = (self.live_expiry_at, expires_at) {
            if at <= now {
                return false;
            }
        }
        if let (Some(now), Some(at)) = (self.live_validity_at, invalidated_at) {
            if at <= now {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> DateTime<Utc> {
        s.parse().unwrap()
    }

    #[test]
    fn empty_filters_nothing() {
        let f = IndexFilter::default();
        assert!(f.is_empty());
        assert!(f.matches(MemoryType::Decision, Epistemic::Fact, f64::NAN, None, None));
        let nan = IndexFilter {
            min_criticality: Some(f64::NAN),
            ..Default::default()
        };
        assert!(nan.is_empty());
        assert!(nan.matches(MemoryType::Decision, Epistemic::Fact, 0.0, None, None));
    }

    #[test]
    fn each_field_is_a_conjunct() {
        let now = at("2026-07-02T00:00:00Z");
        let f = IndexFilter {
            types: vec![MemoryType::Decision, MemoryType::Hazard],
            epistemic: vec![Epistemic::Fact],
            min_criticality: Some(0.5),
            live_expiry_at: Some(now),
            live_validity_at: Some(now),
        };
        assert!(!f.is_empty());
        let ok = |t, e, c, x, i| f.matches(t, e, c, x, i);
        assert!(ok(MemoryType::Hazard, Epistemic::Fact, 0.5, None, None));
        assert!(!ok(
            MemoryType::Convention,
            Epistemic::Fact,
            0.9,
            None,
            None
        ));
        assert!(!ok(
            MemoryType::Decision,
            Epistemic::Decision,
            0.9,
            None,
            None
        ));
        assert!(!ok(MemoryType::Decision, Epistemic::Fact, 0.49, None, None));
        assert!(ok(
            MemoryType::Decision,
            Epistemic::Fact,
            f64::NAN,
            None,
            None
        ));
        // Expiry and invalidation: at `now` is gone, after `now` is live.
        assert!(!ok(
            MemoryType::Decision,
            Epistemic::Fact,
            1.0,
            Some(now),
            None
        ));
        assert!(ok(
            MemoryType::Decision,
            Epistemic::Fact,
            1.0,
            Some(at("2026-07-02T00:00:01Z")),
            None
        ));
        assert!(!ok(
            MemoryType::Decision,
            Epistemic::Fact,
            1.0,
            None,
            Some(now)
        ));
        assert!(ok(
            MemoryType::Decision,
            Epistemic::Fact,
            1.0,
            None,
            Some(at("2027-01-01T00:00:00Z"))
        ));
    }
}
