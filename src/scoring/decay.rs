//! Time-based decay calculations for memory relevance
//!
//! This module implements various decay strategies that reduce memory relevance over time.
//! Decay is a critical component of the scoring system, allowing recent information to be
//! naturally prioritized while still preserving older memories at a reduced relevance.
//!
//! # Strategies
//!
//! - **None**: No decay, relevance remains constant
//! - **Linear**: Relevance decreases linearly from 1.0 to floor over TTL
//! - **Exponential**: Relevance halves every half-life period
//! - **Step**: Full relevance until TTL, then drops to floor
//!
//! # Implementation Notes
//!
//! - All decay factors are clamped to [floor, 1.0] range
//! - The floor itself is clamped to [0.0, 1.0] (NaN → 0.0) at the point of
//!   use, since `Decay` is parsed from on-disk files with no validation —
//!   the returned factor is therefore always in [0.0, 1.0]
//! - Missing TTL or half_life parameters result in no decay (factor = 1.0)
//! - Future timestamps (created_at > now) are handled gracefully (factor = 1.0)

use chrono::{DateTime, Utc};

use crate::types::{Decay, DecayStrategy, Memory};

/// Calculate the decay factor for a memory based on its age and decay configuration.
///
/// # Arguments
/// * `created_at` - When the memory was created
/// * `now` - Current timestamp
/// * `decay` - Optional decay configuration
///
/// # Returns
/// Decay factor from 0.0 to 1.0
///
/// # Strategy Details
/// - None: Always returns 1.0
/// - Linear: factor = 1.0 - (age / ttl), clamped to [floor, 1.0].
///   Note: effective expiry time is `ttl * (1 - floor)`, not `ttl`, because
///   the factor reaches `floor` before the full TTL when `floor > 0`.
///   Setting `floor = 1.0` effectively disables decay.
/// - Exponential: factor = 0.5^(age / half_life), clamped to [floor, 1.0].
///   A zero or negative half-life returns floor immediately (avoids NaN).
///   Setting `floor = 1.0` effectively disables decay.
/// - Step: factor = if age < ttl { 1.0 } else { floor }
pub fn decay_factor(created_at: DateTime<Utc>, now: DateTime<Utc>, decay: &Option<Decay>) -> f64 {
    let Some(decay_config) = decay else {
        return 1.0;
    };

    if decay_config.strategy == DecayStrategy::None {
        return 1.0;
    }

    // Clamp the floor into [0, 1] at the point of use. `Decay.floor` is plain
    // serde data parsed from on-disk memory files with no validation, so a
    // corrupt or hostile file can carry e.g. `floor = 5.0` (which would pin
    // relevance at criticality * 5 forever) or `floor = NaN` (which would
    // propagate into every downstream score and breakdown). NaN maps to 0.0
    // (no floor); clamping here rather than at parse time also covers
    // programmatically constructed `Decay` values.
    let floor = if decay_config.floor.is_nan() {
        0.0
    } else {
        decay_config.floor.clamp(0.0, 1.0)
    };

    let age = now.signed_duration_since(created_at);
    let age_secs = age.num_seconds() as f64;

    match decay_config.strategy {
        DecayStrategy::None => 1.0,

        DecayStrategy::Linear => {
            if let Some(ttl) = decay_config.ttl {
                let ttl_secs = ttl.num_seconds() as f64;
                if age_secs >= ttl_secs {
                    floor
                } else {
                    let factor = 1.0 - (age_secs / ttl_secs);
                    factor.max(floor).min(1.0)
                }
            } else {
                // No TTL specified, no decay
                1.0
            }
        }

        DecayStrategy::Exponential => {
            if let Some(half_life) = decay_config.half_life {
                let half_life_secs = half_life.num_seconds() as f64;
                if half_life_secs <= 0.0 {
                    // Zero or negative half-life would cause division by zero (NaN).
                    // Treat as fully decayed → return floor.
                    return floor;
                }
                let exponent = age_secs / half_life_secs;
                let factor = (-exponent).exp2();
                factor.max(floor).min(1.0)
            } else {
                // No half-life specified, no decay
                1.0
            }
        }

        DecayStrategy::Step => {
            if let Some(ttl) = decay_config.ttl {
                let ttl_secs = ttl.num_seconds() as f64;
                if age_secs < ttl_secs {
                    1.0
                } else {
                    floor
                }
            } else {
                // No TTL specified, no decay
                1.0
            }
        }
    }
}

/// Calculate the effective relevance of a memory, accounting for both criticality and decay.
///
/// # Arguments
/// * `memory` - The memory to calculate relevance for
/// * `now` - Current timestamp
///
/// # Returns
/// Effective relevance score = criticality * decay_factor
pub fn effective_relevance(memory: &Memory, now: DateTime<Utc>) -> f64 {
    memory.criticality * decay_factor(memory.created_at, now, &memory.decay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn test_decay_factor_none() {
        let created_at = Utc::now() - Duration::days(10);
        let now = Utc::now();
        let decay = Some(Decay::none());

        let factor = decay_factor(created_at, now, &decay);
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_no_config() {
        let created_at = Utc::now() - Duration::days(10);
        let now = Utc::now();

        let factor = decay_factor(created_at, now, &None);
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_linear() {
        let now = Utc::now();
        let created_at = now - Duration::days(5);
        let decay = Some(Decay::linear(Duration::days(10)));

        let factor = decay_factor(created_at, now, &decay);
        // 5 days / 10 days = 0.5, so factor = 1.0 - 0.5 = 0.5
        assert!((factor - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_decay_factor_linear_expired() {
        let now = Utc::now();
        let created_at = now - Duration::days(15);
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(0.1));

        let factor = decay_factor(created_at, now, &decay);
        // Age >= TTL, should return floor
        assert_eq!(factor, 0.1);
    }

    #[test]
    fn test_decay_factor_exponential() {
        let now = Utc::now();
        let created_at = now - Duration::days(7);
        let decay = Some(Decay::exponential(Duration::days(7)));

        let factor = decay_factor(created_at, now, &decay);
        // 7 days / 7 days = 1 half-life, so factor = 0.5^1 = 0.5
        assert!((factor - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_decay_factor_exponential_with_floor() {
        let now = Utc::now();
        let created_at = now - Duration::days(70);
        let decay = Some(Decay::exponential(Duration::days(7)).with_floor(0.1));

        let factor = decay_factor(created_at, now, &decay);
        // 70 days / 7 days = 10 half-lives, 0.5^10 = 0.000976... clamped to floor
        assert_eq!(factor, 0.1);
    }

    #[test]
    fn test_decay_factor_step() {
        let now = Utc::now();
        let created_at = now - Duration::days(5);
        let decay = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(10)),
            floor: 0.2,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Age < TTL, should return 1.0
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_step_expired() {
        let now = Utc::now();
        let created_at = now - Duration::days(15);
        let decay = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(10)),
            floor: 0.2,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Age >= TTL, should return floor
        assert_eq!(factor, 0.2);
    }

    #[test]
    fn test_decay_factor_future_timestamp() {
        let now = Utc::now();
        let created_at = now + Duration::days(1); // Future timestamp
        let decay = Some(Decay::linear(Duration::days(10)));

        let factor = decay_factor(created_at, now, &decay);
        // now < created_at -> factor should be clamped to 1.0 (no negative decay)
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_linear_missing_ttl() {
        let now = Utc::now();
        let created_at = now - Duration::days(5);
        let decay = Some(Decay {
            strategy: DecayStrategy::Linear,
            half_life: None,
            ttl: None, // No TTL
            floor: 0.1,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Linear strategy with ttl=None -> returns 1.0
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_exponential_missing_half_life() {
        let now = Utc::now();
        let created_at = now - Duration::days(5);
        let decay = Some(Decay {
            strategy: DecayStrategy::Exponential,
            half_life: None, // No half_life
            ttl: Some(Duration::days(10)),
            floor: 0.1,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Exponential with half_life=None -> returns 1.0
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_step_missing_ttl() {
        let now = Utc::now();
        let created_at = now - Duration::days(5);
        let decay = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: None, // No TTL
            floor: 0.2,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Step with ttl=None -> returns 1.0
        assert_eq!(factor, 1.0);
    }

    #[test]
    fn test_decay_factor_exponential_zero_half_life() {
        let now = Utc::now();
        let created_at = now - Duration::days(1);
        let decay = Some(Decay {
            strategy: DecayStrategy::Exponential,
            half_life: Some(Duration::zero()),
            ttl: None,
            floor: 0.1,
        });

        let factor = decay_factor(created_at, now, &decay);
        // Zero half-life should return floor, not NaN
        assert_eq!(factor, 0.1);
        assert!(!factor.is_nan());
    }

    #[test]
    fn test_decay_factor_floor_above_one_clamped() {
        // `Decay.floor` is unvalidated serde data from on-disk memory files:
        // a floor of 5.0 must not yield a decay factor of 5.0 (which would
        // pin relevance at criticality * 5). It clamps to 1.0.
        let now = Utc::now();
        let created_at = now - Duration::days(15);

        // Linear, expired branch returns the floor directly.
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(5.0));
        assert_eq!(decay_factor(created_at, now, &decay), 1.0);

        // Exponential, fully decayed: max(floor) path.
        let decay = Some(Decay::exponential(Duration::days(1)).with_floor(5.0));
        assert_eq!(decay_factor(created_at, now, &decay), 1.0);

        // Step, expired branch returns the floor directly.
        let decay = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(10)),
            floor: 5.0,
        });
        assert_eq!(decay_factor(created_at, now, &decay), 1.0);
    }

    #[test]
    fn test_decay_factor_negative_floor_clamped() {
        let now = Utc::now();
        let created_at = now - Duration::days(15);
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(-2.0));
        assert_eq!(decay_factor(created_at, now, &decay), 0.0);
    }

    #[test]
    fn test_decay_factor_nan_floor_becomes_zero() {
        let now = Utc::now();
        let created_at = now - Duration::days(15);

        // Expired branches would otherwise return NaN verbatim and poison
        // every downstream score and breakdown diagnostic.
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(f64::NAN));
        assert_eq!(decay_factor(created_at, now, &decay), 0.0);

        let decay = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(10)),
            floor: f64::NAN,
        });
        assert_eq!(decay_factor(created_at, now, &decay), 0.0);

        // Non-expired clamp path: factor.max(NaN-floor) would be fine, but
        // make sure the result stays finite and in range too.
        let created_at = now - Duration::days(5);
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(f64::NAN));
        let factor = decay_factor(created_at, now, &decay);
        assert!(factor.is_finite());
        assert!((factor - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_decay_factor_normal_floor_unaffected_by_clamp() {
        // Sanity: valid floors keep their exact pre-clamp behavior.
        let now = Utc::now();
        let created_at = now - Duration::days(15);
        let decay = Some(Decay::linear(Duration::days(10)).with_floor(0.25));
        assert_eq!(decay_factor(created_at, now, &decay), 0.25);
    }

    #[test]
    fn test_decay_factor_age_zero() {
        let now = Utc::now();
        let created_at = now; // Just created (now == created_at)

        // Test with Linear
        let decay_linear = Some(Decay::linear(Duration::days(10)));
        let factor = decay_factor(created_at, now, &decay_linear);
        assert_eq!(factor, 1.0);

        // Test with Exponential
        let decay_exp = Some(Decay::exponential(Duration::days(7)));
        let factor = decay_factor(created_at, now, &decay_exp);
        assert_eq!(factor, 1.0);

        // Test with Step
        let decay_step = Some(Decay {
            strategy: DecayStrategy::Step,
            half_life: None,
            ttl: Some(Duration::days(10)),
            floor: 0.2,
        });
        let factor = decay_factor(created_at, now, &decay_step);
        assert_eq!(factor, 1.0);
    }
}
