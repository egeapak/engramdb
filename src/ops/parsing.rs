//! Shared parsing helpers for string-to-enum conversions.
//!
//! These functions are used by both CLI and MCP boundaries to convert
//! user-provided strings into typed enums.

use crate::retrieval::engine::DetailLevel;
use crate::types::{
    DecayStrategy, Epistemic, Generality, MemoryType, Situation, Status, Visibility,
};
use anyhow::{bail, Result};

/// Parse a string into a MemoryType enum.
pub fn parse_memory_type(s: &str) -> Result<MemoryType> {
    // Strict: only the types this binary knows. `MemoryType::Other` comes
    // only from storage, never from user input.
    match MemoryType::known(&s.to_lowercase()) {
        Some(t) => Ok(t),
        None => bail!(
            "Invalid memory type: {}. Valid types: {}",
            s,
            MemoryType::KNOWN.map(|t| t.as_str()).join(", ")
        ),
    }
}

/// Parse a string into a Visibility enum.
pub fn parse_visibility(s: &str) -> Result<Visibility> {
    match s.to_lowercase().as_str() {
        "shared" => Ok(Visibility::Shared),
        "personal" => Ok(Visibility::Personal),
        _ => bail!("Invalid visibility: {}. Valid values: shared, personal", s),
    }
}

/// Parse a string into a Status enum.
pub fn parse_status(s: &str) -> Result<Status> {
    match s.to_lowercase().as_str() {
        "active" => Ok(Status::Active),
        "needsreview" | "needs-review" | "needs_review" => Ok(Status::NeedsReview),
        "challenged" => Ok(Status::Challenged),
        _ => bail!(
            "Invalid status: {}. Valid values: active, needsreview, challenged",
            s
        ),
    }
}

/// Parse a string into an Epistemic class (mirrors `parse_memory_type` so
/// both boundaries reject identically; delegates to the types-crate
/// `FromStr`, which owns the canonical error text).
pub fn parse_epistemic(s: &str) -> Result<Epistemic> {
    s.parse::<Epistemic>().map_err(|e| anyhow::anyhow!(e))
}

/// Parse a string into a Generality.
pub fn parse_generality(s: &str) -> Result<Generality> {
    s.parse::<Generality>().map_err(|e| anyhow::anyhow!(e))
}

/// Parse a string into a Situation.
pub fn parse_situation(s: &str) -> Result<Situation> {
    s.parse::<Situation>().map_err(|e| anyhow::anyhow!(e))
}

/// Parse an optional list of epistemic-class strings into a class filter.
/// `None`/empty ⇒ no filter (mirrors `parse_type_filter`).
pub fn parse_epistemic_filter(classes: Option<&[String]>) -> Result<Option<Vec<Epistemic>>> {
    match classes {
        None | Some([]) => Ok(None),
        Some(list) => Ok(Some(
            list.iter()
                .map(|c| parse_epistemic(c))
                .collect::<Result<Vec<_>>>()?,
        )),
    }
}

/// Parse a string into a DecayStrategy enum.
pub fn parse_decay_strategy(s: &str) -> Result<DecayStrategy> {
    match s.to_lowercase().as_str() {
        "none" => Ok(DecayStrategy::None),
        "linear" => Ok(DecayStrategy::Linear),
        "exponential" => Ok(DecayStrategy::Exponential),
        "step" => Ok(DecayStrategy::Step),
        _ => bail!(
            "Invalid decay strategy: {}. Valid values: none, linear, exponential, step",
            s
        ),
    }
}

/// Validate that a score value is within the valid range [0.0, 1.0].
pub fn validate_score(value: f64, field_name: &str) -> Result<f64> {
    if !(0.0..=1.0).contains(&value) {
        bail!("{} must be between 0.0 and 1.0, got {}", field_name, value);
    }
    Ok(value)
}

/// Parse an optional list of memory-type strings into a type filter.
///
/// `None` or an empty list means "no type filter". Shared by the CLI
/// (`--type`, repeated) and the MCP `types` array so both boundaries parse
/// and reject identically.
pub fn parse_type_filter(types: Option<&[String]>) -> Result<Option<Vec<MemoryType>>> {
    match types {
        None | Some([]) => Ok(None),
        Some(list) => Ok(Some(
            list.iter()
                .map(|t| parse_memory_type(t))
                .collect::<Result<Vec<_>>>()?,
        )),
    }
}

/// Parse an optional detail-level string, defaulting to
/// [`DetailLevel::Content`] — the shared default for both front-ends.
pub fn parse_detail_level_or_default(s: Option<&str>) -> Result<DetailLevel> {
    match s {
        Some(s) => parse_detail_level(s),
        None => Ok(DetailLevel::Content),
    }
}

/// Parse a string into a DetailLevel enum.
pub fn parse_detail_level(s: &str) -> Result<DetailLevel> {
    match s.to_lowercase().as_str() {
        "summary" => Ok(DetailLevel::Summary),
        "content" => Ok(DetailLevel::Content),
        "full" => Ok(DetailLevel::Full),
        _ => bail!(
            "Invalid detail level: {}. Must be summary, content, or full",
            s
        ),
    }
}

/// The longest decay duration a caller may ask for: 1,000 years, in seconds.
///
/// `chrono::Duration` cannot hold more than `i64::MAX` milliseconds, and the
/// constructors panic above that (release builds abort). A cap far below that
/// bound also keeps `created_at + ttl` inside chrono's date range.
pub const MAX_DECAY_SECS: u64 = 1_000 * 365 * 86_400;

/// A user-supplied decay duration (`decay_ttl` / `decay_half_life`), checked.
///
/// Refuses anything above [`MAX_DECAY_SECS`] instead of letting
/// `Duration::seconds` panic (and `u64::MAX as i64` wrap to `-1`).
pub(crate) fn decay_seconds(field: &str, secs: u64) -> Result<chrono::Duration> {
    let too_big = || {
        anyhow::anyhow!(
            "{field} must be at most {MAX_DECAY_SECS} seconds (1000 years); omit it for no expiry"
        )
    };
    if secs > MAX_DECAY_SECS {
        return Err(too_big());
    }
    let secs = i64::try_from(secs).map_err(|_| too_big())?;
    chrono::Duration::try_seconds(secs).ok_or_else(too_big)
}

/// `created_at + ttl`, or the same validation error as [`decay_seconds`] when
/// the sum leaves chrono's date range.
pub(crate) fn expiry_from(
    created_at: chrono::DateTime<chrono::Utc>,
    ttl: chrono::Duration,
) -> Result<chrono::DateTime<chrono::Utc>> {
    created_at.checked_add_signed(ttl).ok_or_else(|| {
        anyhow::anyhow!(
            "decay_ttl must be at most {MAX_DECAY_SECS} seconds (1000 years); omit it for no expiry"
        )
    })
}

/// A config-driven day count as a duration; `None` when it does not fit.
pub(crate) fn config_days(days: u64) -> Option<chrono::Duration> {
    chrono::Duration::try_days(i64::try_from(days).ok()?)
}

/// `now - days`, or `None` ("nothing is that old") when out of range.
pub(crate) fn days_before(
    now: chrono::DateTime<chrono::Utc>,
    days: u64,
) -> Option<chrono::DateTime<chrono::Utc>> {
    now.checked_sub_signed(config_days(days)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_seconds_bounds() {
        assert_eq!(
            decay_seconds("decay_ttl", 3600).unwrap(),
            chrono::Duration::seconds(3600)
        );
        assert_eq!(
            decay_seconds("decay_ttl", MAX_DECAY_SECS).unwrap(),
            chrono::Duration::seconds(MAX_DECAY_SECS as i64)
        );
        for bad in [MAX_DECAY_SECS + 1, 99_999_999_999_999, u64::MAX] {
            let err = decay_seconds("decay_ttl", bad).unwrap_err().to_string();
            assert!(err.contains("decay_ttl must be at most"), "{err}");
        }
        assert!(config_days(u64::MAX).is_none());
        assert!(days_before(chrono::Utc::now(), u64::MAX).is_none());
        assert!(days_before(chrono::Utc::now(), 30).is_some());
    }

    #[test]
    fn test_parse_memory_type_valid() {
        assert_eq!(parse_memory_type("decision").unwrap(), MemoryType::Decision);
        assert_eq!(
            parse_memory_type("convention").unwrap(),
            MemoryType::Convention
        );
        assert_eq!(parse_memory_type("hazard").unwrap(), MemoryType::Hazard);
        assert_eq!(parse_memory_type("context").unwrap(), MemoryType::Context);
        assert_eq!(parse_memory_type("intent").unwrap(), MemoryType::Intent);
        assert_eq!(
            parse_memory_type("relationship").unwrap(),
            MemoryType::Relationship
        );
        assert_eq!(parse_memory_type("debug").unwrap(), MemoryType::Debug);
        assert_eq!(
            parse_memory_type("preference").unwrap(),
            MemoryType::Preference
        );
    }

    #[test]
    fn test_parse_memory_type_case_insensitive() {
        assert_eq!(parse_memory_type("Decision").unwrap(), MemoryType::Decision);
        assert_eq!(parse_memory_type("HAZARD").unwrap(), MemoryType::Hazard);
    }

    #[test]
    fn test_parse_memory_type_invalid() {
        assert!(parse_memory_type("invalid").is_err());
        assert!(parse_memory_type("").is_err());
        // The error lists every type the parse accepts, `handoff` included.
        let msg = parse_memory_type("invalid").unwrap_err().to_string();
        for t in MemoryType::KNOWN {
            assert!(msg.contains(t.as_str()), "{msg}");
        }
    }

    #[test]
    fn test_parse_visibility_valid() {
        assert_eq!(parse_visibility("shared").unwrap(), Visibility::Shared);
        assert_eq!(parse_visibility("personal").unwrap(), Visibility::Personal);
    }

    #[test]
    fn test_parse_visibility_case_insensitive() {
        assert_eq!(parse_visibility("Shared").unwrap(), Visibility::Shared);
        assert_eq!(parse_visibility("PERSONAL").unwrap(), Visibility::Personal);
    }

    #[test]
    fn test_parse_visibility_invalid() {
        assert!(parse_visibility("invalid").is_err());
    }

    #[test]
    fn test_parse_status_valid() {
        assert_eq!(parse_status("active").unwrap(), Status::Active);
        assert_eq!(parse_status("needsreview").unwrap(), Status::NeedsReview);
        assert_eq!(parse_status("needs-review").unwrap(), Status::NeedsReview);
        assert_eq!(parse_status("needs_review").unwrap(), Status::NeedsReview);
        assert_eq!(parse_status("challenged").unwrap(), Status::Challenged);
    }

    #[test]
    fn test_parse_status_invalid() {
        assert!(parse_status("invalid").is_err());
    }

    #[test]
    fn test_parse_decay_strategy_valid() {
        assert_eq!(parse_decay_strategy("none").unwrap(), DecayStrategy::None);
        assert_eq!(
            parse_decay_strategy("linear").unwrap(),
            DecayStrategy::Linear
        );
        assert_eq!(
            parse_decay_strategy("exponential").unwrap(),
            DecayStrategy::Exponential
        );
        assert_eq!(parse_decay_strategy("step").unwrap(), DecayStrategy::Step);
    }

    #[test]
    fn test_parse_decay_strategy_case_insensitive() {
        assert_eq!(parse_decay_strategy("None").unwrap(), DecayStrategy::None);
        assert_eq!(
            parse_decay_strategy("LINEAR").unwrap(),
            DecayStrategy::Linear
        );
        assert_eq!(
            parse_decay_strategy("Exponential").unwrap(),
            DecayStrategy::Exponential
        );
    }

    #[test]
    fn test_parse_decay_strategy_invalid() {
        assert!(parse_decay_strategy("invalid").is_err());
        assert!(parse_decay_strategy("").is_err());
    }

    #[test]
    fn test_validate_score_valid() {
        assert_eq!(validate_score(0.0, "test").unwrap(), 0.0);
        assert_eq!(validate_score(0.5, "test").unwrap(), 0.5);
        assert_eq!(validate_score(1.0, "test").unwrap(), 1.0);
    }

    #[test]
    fn test_validate_score_invalid() {
        assert!(validate_score(1.5, "criticality").is_err());
        assert!(validate_score(-0.1, "confidence").is_err());
        assert!(validate_score(f64::NAN, "x").is_err());
        assert!(validate_score(f64::INFINITY, "x").is_err());
    }

    /// Pins the boundary contract both front-ends share: an ABSENT or EMPTY
    /// type list means "no type filter" (all types), never "match nothing".
    /// The MCP tool historically mapped `types: []` to `Some(vec![])`, which
    /// the index filter treats as match-nothing — a front-end-only surprise
    /// this helper deliberately unified away (CLI semantics won).
    #[test]
    fn test_parse_type_filter_empty_means_no_filter() {
        assert_eq!(parse_type_filter(None).unwrap(), None);
        assert_eq!(parse_type_filter(Some(&[])).unwrap(), None);
        assert_eq!(
            parse_type_filter(Some(&["decision".to_string()])).unwrap(),
            Some(vec![MemoryType::Decision])
        );
        assert!(parse_type_filter(Some(&["nope".to_string()])).is_err());
    }

    #[test]
    fn test_parse_detail_level_valid() {
        assert_eq!(parse_detail_level("summary").unwrap(), DetailLevel::Summary);
        assert_eq!(parse_detail_level("content").unwrap(), DetailLevel::Content);
        assert_eq!(parse_detail_level("full").unwrap(), DetailLevel::Full);
    }

    #[test]
    fn test_parse_detail_level_case_insensitive() {
        assert_eq!(parse_detail_level("Summary").unwrap(), DetailLevel::Summary);
        assert_eq!(parse_detail_level("FULL").unwrap(), DetailLevel::Full);
    }

    #[test]
    fn test_parse_detail_level_invalid() {
        assert!(parse_detail_level("invalid").is_err());
        assert!(parse_detail_level("").is_err());
    }
}
