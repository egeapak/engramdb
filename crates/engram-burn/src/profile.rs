//! Optional per-stage timers for the fast forward pass, for profiling.
//!
//! Off unless `ENGRAMDB_BURN_PROFILE` is set when the process starts; when
//! off, a stage costs one relaxed atomic load.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const STAGES: [&str; 7] = [
    "embed+norm",
    "quantize",
    "qgemm",
    "attention",
    "add+layernorm",
    "gelu",
    "other",
];

static NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static ON: OnceLock<bool> = OnceLock::new();
static FORCE: AtomicBool = AtomicBool::new(false);

pub fn enabled() -> bool {
    FORCE.load(Ordering::Relaxed)
        || *ON.get_or_init(|| std::env::var_os("ENGRAMDB_BURN_PROFILE").is_some())
}

/// Runs `f`, adding its wall time to stage `i` when profiling is on.
#[inline]
pub fn stage<R>(i: usize, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    let t = Instant::now();
    let r = f();
    NANOS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// Accumulated milliseconds per stage, and resets them.
pub fn take() -> Vec<(&'static str, f64)> {
    STAGES
        .iter()
        .zip(&NANOS)
        .map(|(n, a)| (*n, a.swap(0, Ordering::Relaxed) as f64 / 1e6))
        .collect()
}
