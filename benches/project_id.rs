//! A/B measurement for `compute_project_id` after the hosted-id rule.
//!
//! The hosted-id rule (`storage::project_id::hosted_project_id`) names a
//! project in `<data>/hosted/<id>/` by its directory name. It runs on the
//! path-hash fallback, after the canonicalization that fallback always did,
//! and it filters by name first: an ordinary directory pays two string checks
//! and no extra system call. This bench is the evidence for that claim.
//!
//! | group | previous | shipped |
//! |-------|----------|---------|
//! | `project_id/plain_dir` | fallback without the rule | `compute_project_id` |
//!
//! Following the convention of `discover_walk` and `harvest_paths`: the
//! `shipped` arm calls production directly, and the `previous` arm is a local
//! copy of the fallback as it was before the rule, kept only as the record of
//! what was replaced. `assert_same_id` checks both arms agree before timing.
//!
//! Two more arms show what the rule costs where it applies, shipped only:
//! `hosted_dir` (a real hosted directory, which resolves the data dir), and
//! `hosted_lookalike` (a `hosted/<id>` directory outside the data dir: passes
//! the name checks, then fails the path check).
//!
//! The git-remote path (`.git/config` with an `origin`) is unchanged code and
//! returns before the rule, so it is not measured here.
//!
//! Run with: `cargo bench --bench project_id`

use std::path::Path;

use criterion::{criterion_group, criterion_main, Criterion};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use engramdb::storage::paths;
use engramdb::storage::project_id::{compute_project_id, HOSTED_DIR_NAME};

/// The non-git branch of `compute_project_id` before the hosted-id rule.
fn previous_compute_project_id(project_dir: &Path) -> String {
    // The git probe the shipped code runs first; none of these dirs has one.
    let _ = project_dir.join(".git/config").exists();
    let abs_path = project_dir
        .canonicalize()
        .unwrap_or_else(|_| project_dir.to_path_buf());
    let digest = Sha256::digest(abs_path.to_string_lossy().as_bytes());
    engramdb::types::hex::lower_hex(&digest[..8])
}

fn assert_same_id(dir: &Path) {
    assert_eq!(
        previous_compute_project_id(dir),
        compute_project_id(dir),
        "the arms disagree on {}",
        dir.display()
    );
}

fn bench_project_id(c: &mut Criterion) {
    // Run against the per-process temp data dir, never the user's.
    engram_test_support::arm();
    let tmp = TempDir::new().expect("temp dir");
    let plain = tmp.path().join("some").join("project");
    std::fs::create_dir_all(&plain).unwrap();
    assert_same_id(&plain);

    let lookalike = tmp.path().join(HOSTED_DIR_NAME).join("0123456789abcdef");
    std::fs::create_dir_all(&lookalike).unwrap();
    assert_same_id(&lookalike);

    let hosted = paths::hosted_project_dir("fedcba9876543210").unwrap();
    std::fs::create_dir_all(&hosted).unwrap();
    assert_eq!(compute_project_id(&hosted), "fedcba9876543210");

    let mut group = c.benchmark_group("project_id/plain_dir");
    group.bench_function("previous", |b| {
        b.iter(|| previous_compute_project_id(std::hint::black_box(&plain)))
    });
    group.bench_function("shipped", |b| {
        b.iter(|| compute_project_id(std::hint::black_box(&plain)))
    });
    group.finish();

    let mut group = c.benchmark_group("project_id/hosted");
    group.bench_function("hosted_dir", |b| {
        b.iter(|| compute_project_id(std::hint::black_box(&hosted)))
    });
    group.bench_function("hosted_lookalike", |b| {
        b.iter(|| compute_project_id(std::hint::black_box(&lookalike)))
    });
    group.finish();
}

criterion_group!(benches, bench_project_id);
criterion_main!(benches);
