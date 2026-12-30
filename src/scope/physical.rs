//! Physical scope proximity based on file paths and glob patterns
//!
//! This module calculates proximity scores between memory scopes (file paths/globs)
//! and the current file path, using pattern matching to determine relevance.
//!
//! # Scoring
//!
//! - **1.0**: Exact file match
//! - **max(floor, base^depth)**: Depth-decayed score for directory/parent/root matches
//! - **0.0**: No match
//!
//! Default curve with base=0.82, floor=0.3: depth 1→0.82, 2→0.67, 3→0.55, 5→0.37, 7+→0.30
//!
//! # Glob Support
//!
//! Supports standard glob patterns:
//! - `*` matches any characters except `/`
//! - `**` matches any characters including `/` (recursive)
//! - `?` matches exactly one character
//!
//! # Key Functions
//!
//! - [`matches`]: Check if a path matches any pattern
//! - [`watches`]: The same without files that are only in the same directory
//! - [`proximity`]: Calculate proximity score between scopes and current path

use globset::{Glob, GlobMatcher};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Upper bound on distinct patterns retained by [`cached_matcher`].
///
/// A compiled matcher costs roughly 23 KB (measured), so this bounds the
/// cache at ~90 MB — orders of magnitude above any real store's scope
/// vocabulary, while staying finite for input that is not.
const MAX_CACHED_MATCHERS: usize = 4096;

type MatcherCache = OnceLock<Mutex<HashMap<String, Option<Arc<GlobMatcher>>>>>;
static CACHE: MatcherCache = OnceLock::new();

/// Process-wide cache of compiled glob matchers, keyed by pattern string.
///
/// `matches` runs for every index entry on every query — including the
/// PreToolUse hook path — and compiling a glob is a regex build, so without
/// caching each query pays O(entries × patterns) compilations even though
/// scope patterns repeat heavily across entries and queries. Long-lived MCP
/// processes amortize this to one compile per distinct pattern. Invalid
/// patterns cache as `None` so they are not re-parsed either.
///
/// Only real globs reach it: a literal path is compared directly (see
/// [`needs_matcher`]), so the cached vocabulary is the store's *glob*
/// scopes, not one entry per file a memory names. A hit clones an `Arc`,
/// not a compiled matcher, so the lock is held for one refcount.
///
/// Capped at [`MAX_CACHED_MATCHERS`]. Patterns come from on-disk memory
/// files, which are user-editable and arrive with cloned repos, and nothing
/// validates their number or length — so "distinct glob scopes the process
/// touches" is an assumption, not an invariant. Left uncapped this grew
/// without bound until the process died; fuzzing hit the 2 GB ceiling that
/// way (#63/#69), and a long-lived daemon would too, just slower.
///
/// Eviction is random rather than LRU: `HashMap` iteration order is
/// randomized per process, so the first key is an arbitrary victim. True LRU
/// would have to update recency on every *read*, turning the hot-path lookup
/// below into a write under the same mutex. Real pattern vocabularies are
/// small and stable, so the cap is only ever reached under adversarial input
/// — where evicting the wrong entry costs a recompile, not correctness.
#[cold]
#[inline(never)]
fn compile_glob(pattern: &str) -> Option<Arc<GlobMatcher>> {
    Glob::new(pattern)
        .ok()
        .map(|g| Arc::new(g.compile_matcher()))
}

#[cold]
#[inline(never)]
fn cached_matcher_miss(
    guard: &mut HashMap<String, Option<Arc<GlobMatcher>>>,
    pattern: &str,
) -> Option<Arc<GlobMatcher>> {
    // Miss: make room before inserting so the map never exceeds the cap.
    if guard.len() >= MAX_CACHED_MATCHERS {
        if let Some(victim) = guard.keys().next().cloned() {
            guard.remove(&victim);
        }
    }
    guard
        .entry(pattern.to_string())
        .or_insert_with(|| compile_glob(pattern))
        .clone()
}

fn cached_matcher(pattern: &str) -> Option<Arc<GlobMatcher>> {
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let Ok(mut guard) = cache.lock() else {
        // Poisoned lock: fall back to a one-off compile.
        return compile_glob(pattern);
    };
    // Fast path first: `entry()` would allocate an owned key on EVERY call
    // (hit or miss), and this runs per pattern per index entry per query.
    if let Some(cached) = guard.get(pattern) {
        return cached.clone();
    }
    cached_matcher_miss(&mut guard, pattern)
}

const GLOB_META_MASK: u128 = (1u128 << b'*') | (1u128 << b'?') | (1u128 << b'[') | (1u128 << b'{');
const NEEDS_MATCHER_MASK: u128 = GLOB_META_MASK | (1u128 << b'\\') | (1u128 << b'}');

#[inline]
fn has_ascii_mask(s: &str, mask: u128) -> bool {
    s.as_bytes()
        .iter()
        .any(|&b| b < 128 && (mask & (1u128 << b)) != 0)
}

/// Whether `pattern` has to go through globset to be matched. A pattern with
/// no glob metacharacter and no backslash compiles to an anchored literal,
/// which matches exactly the one string equal to it, so `pattern == path`
/// is the same answer without a compile or a cache entry
/// (`matches_agrees_with_globset_reference` checks that). Two characters
/// keep the matcher although they are no glob: a backslash is an escape to
/// globset (`a\b` matches `ab`), and globset refuses a stray `}` as an
/// unopened alternation, so such a pattern matches nothing — keeping it on
/// the matcher keeps that answer.
#[inline]
pub(crate) fn needs_matcher(pattern: &str) -> bool {
    has_ascii_mask(pattern, NEEDS_MATCHER_MASK)
}

/// Number of entries currently held by the matcher cache. Test-only hook for
/// asserting the cap actually binds.
#[cfg(test)]
fn cached_matcher_len() -> usize {
    CACHE
        .get()
        .and_then(|c| c.lock().ok().map(|g| g.len()))
        .unwrap_or(0)
}

/// Whether a physical scope pattern uses glob syntax that globset
/// understands: `*`, `?`, `[...]` character classes, `{a,b}` alternation.
///
/// Used to route scoring through [`calculate_glob_score`]. Checking only
/// `*` (the old behavior) made the filter and the scorer disagree: a scope
/// like `src/{api,db}/**` passed the hard `matches()` filter (globset
/// handles it) but scored as a literal path — proximity 0.0 — so the memory
/// was silently dropped by the relevance threshold despite matching.
#[inline]
fn is_glob_pattern(pattern: &str) -> bool {
    has_ascii_mask(pattern, GLOB_META_MASK)
}

/// Checks if a file path matches any of the given patterns.
///
/// # Arguments
/// * `patterns` - Physical scope patterns (exact paths, globs, or "/")
/// * `path` - File path to check
///
/// # Returns
/// True if path matches any pattern, false otherwise
///
/// # Examples
///
/// ```ignore
/// use engramdb::scope::physical::matches;
///
/// assert!(matches(&["/".to_string()], "any/path/file.rs"));
/// assert!(matches(&["src/**/*.rs".to_string()], "src/api/handlers.rs"));
/// assert!(!matches(&["src/main.rs".to_string()], "src/lib.rs"));
/// ```
pub fn matches(patterns: &[String], path: &str) -> bool {
    // "/" matches everything
    if patterns.iter().any(|p| p == "/") {
        return true;
    }

    // A pattern matches when it is a parent directory prefix
    // (e.g. "src/cli/" matches "src/cli/commands/add.rs") OR shares the file's
    // directory. The same-directory case keeps the hard Filter-mode predicate
    // consistent with the proximity scorer, which rewards same-directory
    // siblings (finding #13); excluding them here meant memories that the
    // scorer would rank never surfaced in Filter mode.
    for pattern in patterns {
        if is_parent_directory(pattern, path) || is_same_directory(pattern, path) {
            return true;
        }
    }

    patterns.iter().any(|p| pattern_is_match(p, path))
}

/// Whether a change of the file `path` is a change of something `patterns`
/// name: the file itself, a directory above it, or a glob that matches it.
///
/// Unlike [`matches`], a file beside a named file does not count: a search
/// wants what is nearby, but a memory that watches `docs/RELEASE.md` says
/// nothing about `docs/OTHER.md`.
pub fn watches(patterns: &[String], path: &str) -> bool {
    patterns.iter().any(|p| {
        // `p == path` comes before the glob: `app/[id]/page.tsx` is a real
        // file whose name globset reads as a character class.
        p == "/" || p == path || is_parent_directory(p, path) || pattern_is_match(p, path)
    })
}

/// Glob patterns go through the per-pattern matcher cache; a literal is
/// compared directly, which is what its compiled matcher computes.
#[inline]
fn pattern_is_match(pattern: &str, path: &str) -> bool {
    if needs_matcher(pattern) {
        cached_matcher(pattern).is_some_and(|m| m.is_match(path))
    } else {
        pattern == path
    }
}

/// Calculates proximity score between memory scopes and current file path.
///
/// Returns the highest matching score from all memory scopes.
/// Scores use exponential depth decay: `max(floor, base^depth)`.
///
/// # Arguments
/// * `memory_scopes` - Physical scope patterns from the memory
/// * `current_path` - Current file path
/// * `base` - Exponential decay base (e.g. 0.82)
/// * `floor` - Minimum score regardless of depth (e.g. 0.3)
///
/// # Returns
/// Proximity score from 0.0 to 1.0
pub fn proximity(memory_scopes: &[String], current_path: &str, base: f64, floor: f64) -> f64 {
    let mut max_score = 0.0;

    for pattern in memory_scopes {
        let score = calculate_pattern_score(pattern, current_path, base, floor);
        if score > max_score {
            max_score = score;
        }
    }

    max_score
}

fn calculate_pattern_score(pattern: &str, current_path: &str, base: f64, floor: f64) -> f64 {
    if current_path.is_empty() {
        return 0.0;
    }

    // Exact match
    if pattern == current_path {
        return 1.0;
    }

    // Check if pattern is a glob (any globset metachar, not just `*`)
    if is_glob_pattern(pattern) {
        return calculate_glob_score(pattern, current_path, base, floor);
    }

    // Project root matches everything with depth-decayed score
    if pattern == "/" {
        let depth = directory_depth_from_root(current_path);
        return depth_decay_score(depth, base, floor);
    }

    // Check if pattern is a directory path (exact directory match)
    if is_same_directory(pattern, current_path) {
        // Same directory = depth 1 (file is one level inside the "directory")
        return depth_decay_score(1, base, floor);
    }

    // Check if pattern is a parent directory
    if is_parent_directory(pattern, current_path) {
        let depth = directory_depth_from_parent(pattern, current_path);
        return depth_decay_score(depth, base, floor);
    }

    0.0
}

/// Calculate the depth-decayed score: `max(floor, base^depth)`.
fn depth_decay_score(depth: usize, base: f64, floor: f64) -> f64 {
    if depth == 0 {
        return 1.0;
    }
    floor.max(base.powi(depth as i32))
}

/// Count directory depth from root "/" to the file.
/// `"main.rs"` → 1, `"src/main.rs"` → 2, `"src/a/b.rs"` → 3.
fn directory_depth_from_root(path: &str) -> usize {
    if path.is_empty() {
        0
    } else {
        path.matches('/').count() + 1
    }
}

/// Count directory depth from a parent pattern to the file.
/// `("src/", "src/main.rs")` → 1, `("src/", "src/a/b.rs")` → 2, `("src/", "src/a/b/c.rs")` → 3.
fn directory_depth_from_parent(pattern: &str, current_path: &str) -> usize {
    let pattern_normalized = pattern.trim_end_matches('/');
    let remainder = current_path
        .strip_prefix(pattern_normalized)
        .unwrap_or("")
        .trim_start_matches('/');
    if remainder.is_empty() {
        0
    } else {
        // A bare filename ("handlers.rs") is 1 level; each '/' adds another
        remainder.matches('/').count() + 1
    }
}

fn calculate_glob_score(pattern: &str, current_path: &str, base: f64, floor: f64) -> f64 {
    // Try to match the glob (compiled once per distinct pattern, memoized)
    let Some(matcher) = cached_matcher(pattern) else {
        return 0.0;
    };
    if !matcher.is_match(current_path) {
        return 0.0;
    }

    // Extract the directory part before the first glob metachar
    let pattern_dir = if let Some(pos) = pattern.find(['*', '?', '[', '{']) {
        &pattern[..pos]
    } else {
        pattern
    };

    let pattern_dir = pattern_dir.trim_end_matches('/');

    // Calculate depth from the glob's base directory to the file
    let depth = if pattern_dir.is_empty() {
        // Glob like "**/*.rs" — treat as root-level
        directory_depth_from_root(current_path)
    } else if current_path.starts_with(pattern_dir) {
        directory_depth_from_parent(pattern_dir, current_path)
    } else {
        return 0.0;
    };

    depth_decay_score(depth, base, floor)
}

fn is_same_directory(pattern: &str, current_path: &str) -> bool {
    let pattern_dir = extract_directory(pattern);
    let current_dir = extract_directory(current_path);
    pattern_dir == current_dir && !pattern_dir.is_empty()
}

fn is_parent_directory(pattern: &str, current_path: &str) -> bool {
    // Pattern should be a prefix of the current path with a "/" separator
    let pattern_normalized = pattern.trim_end_matches('/');

    if pattern_normalized.is_empty() {
        return false;
    }

    if let Some(remainder) = current_path.strip_prefix(pattern_normalized) {
        // Check if there's a path separator after the pattern
        remainder.starts_with('/')
    } else {
        false
    }
}

/// Depth from the nearest pattern that *encloses* `current_path`: the file
/// itself (0), its directory (1), each ancestor above (2, 3, …). `None` when
/// nothing encloses it. Unlike [`proximity`], a pattern naming a sibling file
/// does not enclose (it is about that other file), and neither does a
/// root-wide pattern (`/`, `**/*.py`), which encloses every path.
/// Whether a physical scope covers the whole project, or every file of a
/// type: `/`, an empty pattern, or a glob whose directory segments are all
/// `*`/`**` and whose file segment starts with a wildcard (`**`, `**/*`,
/// `*.py`, `**/*.{ts,tsx}`). A glob that names a directory or a file
/// (`**/migrations/*.py`, `**/Dockerfile`) is a real scope, even when nothing
/// literal precedes its first wildcard.
pub fn is_root_wide(pattern: &str) -> bool {
    let p = pattern.trim().trim_end_matches('/');
    if p.is_empty() {
        return true;
    }
    if !is_glob_pattern(p) {
        return false;
    }
    let mut segments: Vec<&str> = p.split('/').collect();
    let file = segments.pop().unwrap_or_default();
    segments.iter().all(|seg| matches!(*seg, "" | "*" | "**")) && file.starts_with('*')
}

pub fn enclosing_depth(patterns: &[String], current_path: &str) -> Option<usize> {
    patterns
        .iter()
        .filter_map(|p| {
            let p = p.trim();
            if p.is_empty() || p == "/" {
                return None;
            }
            if p == current_path {
                return Some(0);
            }
            let dir = if is_glob_pattern(p) {
                if is_root_wide(p) || !cached_matcher(p)?.is_match(current_path) {
                    return None;
                }
                let base = p[..p.find(['*', '?', '[', '{'])?].trim_end_matches('/');
                if base.is_empty() {
                    return Some(floating_glob_depth(p, current_path));
                }
                base
            } else {
                p
            };
            is_parent_directory(dir, current_path)
                .then(|| directory_depth_from_parent(dir, current_path))
        })
        .min()
}

/// Depth of a matched glob with no literal prefix (`**/migrations/*.py`):
/// counted from the last literal directory segment of the pattern that the
/// path contains, or from the project root when the pattern names no
/// directory (`**/Dockerfile`).
fn floating_glob_depth(pattern: &str, current_path: &str) -> usize {
    let components: Vec<&str> = current_path.split('/').filter(|c| !c.is_empty()).collect();
    let pattern_segments: Vec<&str> = pattern.split('/').collect();
    let dir_segments = &pattern_segments[..pattern_segments.len().saturating_sub(1)];
    let anchor = dir_segments
        .iter()
        .rev()
        .find(|seg| !seg.is_empty() && !is_glob_pattern(seg));
    let dirs = &components[..components.len().saturating_sub(1)];
    match anchor.and_then(|a| dirs.iter().rposition(|c| c == a)) {
        Some(i) => components.len() - 1 - i,
        None => components.len(),
    }
}

fn extract_directory(path: &str) -> &str {
    if let Some(pos) = path.rfind('/') {
        &path[..pos]
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn enclosing_depth_skips_siblings_and_root_wide() {
        let d = |s: &[&str]| {
            super::enclosing_depth(
                &s.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                "src/api/orders.rs",
            )
        };
        assert_eq!(d(&["src/api/orders.rs"]), Some(0));
        assert_eq!(d(&["src/api/"]), Some(1));
        assert_eq!(d(&["src/api"]), Some(1));
        assert_eq!(d(&["src/"]), Some(2));
        assert_eq!(d(&["src/**/*.rs"]), Some(2));
        assert_eq!(d(&["src/api/other.rs"]), None);
        assert_eq!(d(&["/", "**/*"]), None);
        // A glob with a literal part is a real scope even with no literal prefix.
        assert_eq!(d(&["**/api/*.rs"]), Some(1));
        assert_eq!(d(&["**/orders.rs"]), Some(3));
        assert_eq!(d(&["**/*.rs"]), None);
        assert_eq!(d(&["src/api/other.rs", "src/"]), Some(2));
    }

    #[test]
    fn root_wide_means_wildcards_or_a_file_type() {
        for p in ["", "/", "**", "**/*", "*", " ** ", "*.py", "**/*.{ts,tsx}"] {
            assert!(super::is_root_wide(p), "{p:?}");
        }
        for p in [
            "src/",
            "**/migrations/*.py",
            "**/Dockerfile",
            "src/**/*.rs",
            "Makefile",
        ] {
            assert!(!super::is_root_wide(p), "{p:?}");
        }
    }

    use super::*;

    const BASE: f64 = 0.82;
    const FLOOR: f64 = 0.3;

    #[test]
    fn matcher_cache_stays_bounded() {
        // Feeding distinct patterns must not grow the cache without limit.
        // Uncapped, this is what exhausted the 2 GB fuzz ceiling (#63/#69) at
        // ~23 KB per retained matcher.
        for i in 0..(MAX_CACHED_MATCHERS + 1000) {
            let pattern = format!("src/**/bound{i}/*.rs");
            let _ = matches(std::slice::from_ref(&pattern), "src/a/bound0/x.rs");
        }
        let len = cached_matcher_len();
        assert!(
            len <= MAX_CACHED_MATCHERS,
            "matcher cache grew to {len}, above the {MAX_CACHED_MATCHERS} cap"
        );
    }

    #[test]
    fn matcher_cache_still_matches_after_eviction() {
        // Eviction must cost at most a recompile, never a wrong answer: a
        // pattern evicted by the churn below still matches when seen again.
        let pattern = "src/**/evicted/*.rs".to_string();
        assert!(matches(
            std::slice::from_ref(&pattern),
            "src/a/evicted/x.rs"
        ));
        for i in 0..(MAX_CACHED_MATCHERS + 100) {
            let churn = format!("src/**/churn{i}/*.rs");
            let _ = matches(std::slice::from_ref(&churn), "src/a/churn0/x.rs");
        }
        assert!(
            matches(std::slice::from_ref(&pattern), "src/a/evicted/x.rs"),
            "an evicted pattern must still match once recompiled"
        );
    }

    #[test]
    fn literal_patterns_never_enter_the_matcher_cache() {
        // A store whose memories each name one file used to hold a compiled
        // matcher per file (~23 KB each), up to the cap.
        let patterns: Vec<String> = (0..200).map(|i| format!("src/m{i}/file{i}.rs")).collect();
        assert!(matches(&patterns, "src/m7/file7.rs"));
        assert!(!matches(&patterns, "lib/other.rs"));
        assert_eq!(cached_matcher_len(), 0, "a literal path compiled a matcher");
        // A glob still goes through (and stays in) the cache.
        assert!(matches(&["src/**/*.rs".to_string()], "src/x/a.rs"));
        assert_eq!(cached_matcher_len(), 1);
    }

    /// The pre-change `matches`: every pattern that is not root, parent or
    /// same-directory goes through a freshly compiled globset matcher.
    fn reference_matches(patterns: &[String], path: &str) -> bool {
        if patterns.iter().any(|p| p == "/") {
            return true;
        }
        if patterns
            .iter()
            .any(|p| is_parent_directory(p, path) || is_same_directory(p, path))
        {
            return true;
        }
        patterns.iter().any(|p| {
            Glob::new(p)
                .ok()
                .is_some_and(|g| g.compile_matcher().is_match(path))
        })
    }

    #[test]
    fn matches_agrees_with_globset_reference() {
        // Deterministic xorshift, so a failure reproduces.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Characters a literal can carry that globset might treat specially
        // outside a glob (`]`, `}`, `,`, `!`, `^`, `-`), the backslash escape,
        // separators, dots, and multibyte text.
        let alphabet: Vec<&str> = vec![
            "a", "b", "src", "/", "/", ".", "..", "-", "_", "]", "}", ",", "!", "^", "\\", "é",
            "日本", " ", "*", "?", "[ab]", "{a,b}", "**",
        ];
        let word = |next: &mut dyn FnMut() -> u64| -> String {
            let n = (next() % 6) as usize;
            (0..n)
                .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                .collect()
        };
        let mut checked = 0usize;
        for _ in 0..20_000 {
            let pattern = word(&mut next);
            // Half the paths are the pattern itself (or it with the glob
            // characters stripped), so equality is exercised, not just misses.
            let path = match next() % 4 {
                0 => pattern.clone(),
                1 => pattern.replace(['*', '?', '[', ']', '{', '}', ','], ""),
                _ => word(&mut next),
            };
            let patterns = vec![pattern.clone()];
            assert_eq!(
                matches(&patterns, &path),
                reference_matches(&patterns, &path),
                "pattern {pattern:?} path {path:?}"
            );
            checked += 1;
        }
        // Fixed cases: escapes and unicode, matched and not.
        for (p, path) in [
            ("a\\b", "ab"),
            ("a\\b", "a\\b"),
            ("a\\*", "a*"),
            ("src/日本.rs", "src/日本.rs"),
            ("src/日本.rs", "src/日本.r"),
            ("x}", "x}"),
            ("x]", "x]"),
            ("", ""),
            ("a,b", "a,b"),
        ] {
            let patterns = vec![p.to_string()];
            assert_eq!(
                matches(&patterns, path),
                reference_matches(&patterns, path),
                "pattern {p:?} path {path:?}"
            );
            checked += 1;
        }
        assert!(checked > 20_000);
    }

    // Helper to compare floats within tolerance
    fn assert_approx(actual: f64, expected: f64, msg: &str) {
        assert!(
            (actual - expected).abs() < 0.01,
            "{}: expected {:.4}, got {:.4}",
            msg,
            expected,
            actual
        );
    }

    // --- matches() tests (unchanged, no config needed) ---

    #[test]
    fn watches_ignores_a_file_beside_a_named_one() {
        for (pattern, path, watched) in [
            ("docs/RELEASE.md", "docs/RELEASE.md", true),
            ("docs/RELEASE.md", "docs/OTHER.md", false),
            ("docs", "docs/OTHER.md", true),
            ("docs/", "docs/a/b.md", true),
            ("docs", "docs2/a.md", false),
            ("/", "any/file.rs", true),
            ("src/**/*.rs", "src/api/a.rs", true),
            ("src/*.rs", "src/a.md", false),
            ("app/[id]/page.tsx", "app/[id]/page.tsx", true),
            ("app/[id]/page.tsx", "app/[id]/other.tsx", false),
            ("", "a.rs", false),
        ] {
            let patterns = [pattern.to_string()];
            assert_eq!(watches(&patterns, path), watched, "{pattern} {path}");
            // Search keeps the wider rule.
            assert!(!watched || matches(&patterns, path), "{pattern} {path}");
        }
        assert!(matches(&["docs/RELEASE.md".to_string()], "docs/OTHER.md"));
        assert!(!watches(&[], "a.rs"));
    }

    #[test]
    fn test_matches_root() {
        assert!(matches(&["/".to_string()], "any/path/file.rs"));
    }

    #[test]
    fn test_matches_exact() {
        assert!(matches(&["src/main.rs".to_string()], "src/main.rs"));
        // #13: matches() now agrees with the proximity scorer — a sibling in
        // the SAME directory matches (it was previously excluded, contradicting
        // the scorer which rewards it). A file in a DIFFERENT directory still
        // does not match.
        assert!(matches(&["src/main.rs".to_string()], "src/lib.rs"));
        assert!(!matches(&["src/main.rs".to_string()], "tests/lib.rs"));
    }

    #[test]
    fn test_matches_glob() {
        assert!(matches(&["src/**/*.rs".to_string()], "src/api/handlers.rs"));
        assert!(matches(&["src/api/*".to_string()], "src/api/handlers.rs"));
    }

    #[test]
    fn test_matches_parent_directory() {
        assert!(matches(
            &["src/cli/".to_string()],
            "src/cli/commands/add.rs"
        ));
        assert!(matches(&["src/".to_string()], "src/cli/commands/add.rs"));
        assert!(!matches(
            &["src/vector/".to_string()],
            "src/cli/commands/add.rs"
        ));
    }

    #[test]
    fn test_matches_parent_directory_without_trailing_slash() {
        assert!(matches(&["src/cli".to_string()], "src/cli/commands/add.rs"));
        assert!(matches(&["src".to_string()], "src/cli/commands/add.rs"));
    }

    #[test]
    fn test_matches_directory_prefix_not_substring() {
        assert!(!matches(&["src/cl".to_string()], "src/cli/add.rs"));
        assert!(!matches(&["src/cl/".to_string()], "src/cli/add.rs"));
        assert!(!matches(&["src/cli_old".to_string()], "src/cli/add.rs"));
    }

    #[test]
    fn test_matches_deeply_nested_parent() {
        assert!(matches(&["src/".to_string()], "src/a/b/c/d/e/deep.rs"));
    }

    #[test]
    fn test_matches_mixed_patterns_with_directory() {
        let patterns = vec!["tests/unit/".to_string(), "src/cli/".to_string()];
        assert!(matches(&patterns, "src/cli/commands/add.rs"));
    }

    #[test]
    fn test_matches_empty_patterns() {
        assert!(!matches(&[], "src/main.rs"));
        assert!(!matches(&[], "any/path/file.rs"));
    }

    // Finding #13: the hard Filter-mode predicate `matches()` must not exclude
    // a scope that the proximity scorer rewards. The scorer treats files in the
    // same directory as related (see `test_proximity_same_directory_non_glob`),
    // so `matches()` must agree (decision: loosen the filter to the scorer).
    #[test]
    fn matches_agrees_with_scorer_for_same_directory_sibling() {
        let scope = ["src/api/a.rs".to_string()];
        let path = "src/api/b.rs";
        // The scorer rewards the sibling...
        assert!(proximity(&scope, path, BASE, FLOOR) > 0.0);
        // ...so the hard filter must let it through (red before fix).
        assert!(
            matches(&scope, path),
            "filter must not exclude a same-directory sibling the scorer ranks"
        );
        // Consistency holds the other way too: a different directory neither
        // scores nor matches.
        let other = "tests/api/b.rs";
        assert_eq!(proximity(&scope, other, BASE, FLOOR), 0.0);
        assert!(!matches(&scope, other));
    }

    // Finding #12 (verified non-bug): a mid-segment glob measures proximity
    // depth by counting path separators, so the partial leading segment before
    // the wildcard does not distort the depth. This pins that the score is
    // correct (the reviewer's worry does not manifest in the numeric result).
    #[test]
    fn glob_midsegment_depth_is_correct() {
        // `src/a*/x.rs` matches `src/api/x.rs`; the file is 2 levels below the
        // glob's real base directory `src/`.
        let score = proximity(&["src/a*/x.rs".to_string()], "src/api/x.rs", BASE, FLOOR);
        assert_approx(score, depth_decay_score(2, BASE, FLOOR), "mid-segment glob");
    }

    // --- directory_depth helper tests ---

    #[test]
    fn test_depth_from_root_shallow() {
        // Root-level file is 1 level from root
        assert_eq!(directory_depth_from_root("main.rs"), 1);
    }

    #[test]
    fn test_depth_from_root_one_dir() {
        assert_eq!(directory_depth_from_root("src/main.rs"), 2);
    }

    #[test]
    fn test_depth_from_root_deep() {
        assert_eq!(directory_depth_from_root("src/a/b/c.rs"), 4);
    }

    #[test]
    fn test_depth_from_parent_one_level() {
        // "src/" → "src/main.rs": file is 1 level inside
        assert_eq!(directory_depth_from_parent("src/", "src/main.rs"), 1);
        assert_eq!(directory_depth_from_parent("src", "src/main.rs"), 1);
    }

    #[test]
    fn test_depth_from_parent_two_levels() {
        assert_eq!(directory_depth_from_parent("src/", "src/a/b.rs"), 2);
    }

    #[test]
    fn test_depth_from_parent_deep() {
        assert_eq!(directory_depth_from_parent("src/", "src/a/b/c/d.rs"), 4);
    }

    // --- depth_decay_score tests ---

    #[test]
    fn test_decay_score_exact() {
        assert_eq!(depth_decay_score(0, BASE, FLOOR), 1.0);
    }

    #[test]
    fn test_decay_score_depth_1() {
        assert_approx(depth_decay_score(1, BASE, FLOOR), 0.82, "depth 1");
    }

    #[test]
    fn test_decay_score_depth_2() {
        assert_approx(depth_decay_score(2, BASE, FLOOR), 0.6724, "depth 2");
    }

    #[test]
    fn test_decay_score_depth_5() {
        assert_approx(depth_decay_score(5, BASE, FLOOR), 0.3707, "depth 5");
    }

    #[test]
    fn test_decay_score_hits_floor() {
        // depth 7: 0.82^7 ≈ 0.2493 < 0.3, so floor wins
        assert_approx(depth_decay_score(7, BASE, FLOOR), FLOOR, "depth 7 floor");
        assert_approx(depth_decay_score(10, BASE, FLOOR), FLOOR, "depth 10 floor");
    }

    #[test]
    fn test_decay_score_configurable() {
        // Steep decay: base=0.5
        assert_approx(depth_decay_score(1, 0.5, 0.1), 0.5, "steep depth 1");
        assert_approx(depth_decay_score(3, 0.5, 0.1), 0.125, "steep depth 3");
        assert_approx(depth_decay_score(4, 0.5, 0.1), 0.1, "steep depth 4 floor");
    }

    // --- proximity() tests with depth decay ---

    #[test]
    fn test_proximity_exact() {
        let score = proximity(
            &["src/api/auth/handlers.rs".to_string()],
            "src/api/auth/handlers.rs",
            BASE,
            FLOOR,
        );
        assert_eq!(score, 1.0);
    }

    #[test]
    fn test_proximity_same_directory_glob() {
        // "src/api/auth/*" → "src/api/auth/handlers.rs": depth 1 from glob base "src/api/auth"
        let score = proximity(
            &["src/api/auth/*".to_string()],
            "src/api/auth/handlers.rs",
            BASE,
            FLOOR,
        );
        // depth 1: 0.82^1 = 0.82
        assert_approx(score, 0.82, "same dir glob");
    }

    #[test]
    fn test_proximity_parent_module() {
        // "src/api/**" → "src/api/auth/handlers.rs": depth 2 from "src/api"
        let score = proximity(
            &["src/api/**".to_string()],
            "src/api/auth/handlers.rs",
            BASE,
            FLOOR,
        );
        // depth 2: 0.82^2 = 0.6724
        assert_approx(score, 0.6724, "parent module glob");
    }

    #[test]
    fn test_proximity_root() {
        // "/" → "src/api/auth/handlers.rs": depth 4
        let score = proximity(&["/".to_string()], "src/api/auth/handlers.rs", BASE, FLOOR);
        // depth 4: 0.82^4 = 0.4521
        assert_approx(score, 0.4521, "root to depth 4");
    }

    #[test]
    fn test_proximity_root_deep_file() {
        // "/" → deeply nested file: depth 6
        let score = proximity(
            &["/".to_string()],
            "src/components/common/shared/footer/index.jsx",
            BASE,
            FLOOR,
        );
        // depth 6: 0.82^6 = 0.3040
        assert_approx(score, 0.3040, "root to depth 6");
    }

    #[test]
    fn test_proximity_no_match() {
        let score = proximity(
            &["src/db/**".to_string()],
            "src/api/auth/handlers.rs",
            BASE,
            FLOOR,
        );
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_proximity_highest_score() {
        let scopes = vec![
            "src/db/**".to_string(),
            "/".to_string(),
            "src/api/**".to_string(),
        ];
        let score = proximity(&scopes, "src/api/auth/handlers.rs", BASE, FLOOR);
        // "src/api/**" gives depth 2 = 0.6724, which beats "/" at depth 4
        assert_approx(score, 0.6724, "highest score picked");
    }

    #[test]
    fn test_proximity_empty_patterns() {
        let score = proximity(&[], "src/api/handlers.rs", BASE, FLOOR);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_proximity_same_directory_non_glob() {
        // "src/api/a.rs" and "src/api/b.rs" are same directory → depth 1
        let score = proximity(&["src/api/a.rs".to_string()], "src/api/b.rs", BASE, FLOOR);
        assert_approx(score, 0.82, "same dir non-glob");
    }

    // Filter/scorer consistency for glob metachars other than `*`: brace
    // alternation and character classes pass the hard `matches()` filter
    // (globset supports them), so the proximity scorer must score them as
    // globs too — treating them as literal paths returned 0.0 and the
    // memory was dropped by the relevance threshold despite matching.
    #[test]
    fn non_star_glob_metachars_score_as_globs() {
        for scope in [
            "src/{api,db}/**",
            "src/[ab]pi/**",
            "src/?pi/**",
            "src/**/*.{ts,rs}",
        ] {
            let scope = [scope.to_string()];
            let path = "src/api/handlers.rs";
            assert!(matches(&scope, path), "{scope:?} must match {path}");
            assert!(
                proximity(&scope, path, BASE, FLOOR) > 0.0,
                "{scope:?} passed the filter, so the scorer must score it > 0"
            );
        }
    }

    #[test]
    fn test_proximity_parent_directory() {
        // "src/" → "src/cli/commands/add.rs": depth 3
        let score = proximity(
            &["src/".to_string()],
            "src/cli/commands/add.rs",
            BASE,
            FLOOR,
        );
        // depth 3: 0.82^3 = 0.5514
        assert_approx(score, 0.5514, "parent dir depth 3");
    }
}
