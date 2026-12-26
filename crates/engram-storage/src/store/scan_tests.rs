//! The external-change scan and the git rule (server plan §6.6–6.7,
//! Phase 1.3), with a real git repository.

use super::git_rule::GitProbe;
use super::sync::{Baseline, StoreSync};
use super::*;
use crate::oplog::{OpLog, OplogOptions};
use crate::registry::InMemoryRegistry;
use engram_types::sync::{DeviceId, Family, Op, OpBody, StoreKey};
use engram_types::{MemoryType, Provenance};
use std::process::Command;
use std::sync::Arc;
use tempfile::TempDir;

struct Fixture {
    tmp: TempDir,
    store: MemoryStore,
    sync: Arc<StoreSync>,
}

mod random;

async fn fixture_at(project: &Path, oplog: &Path) -> (MemoryStore, Arc<StoreSync>) {
    std::fs::create_dir_all(project).unwrap();
    let mut store = MemoryStore::init(project, &InMemoryRegistry::new())
        .await
        .unwrap();
    let log = OpLog::open(
        oplog,
        "p:shared".parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap();
    let sync = StoreSync::unshared(log);
    store.attach_sync(sync.clone());
    (store, sync)
}

async fn fixture() -> Fixture {
    let tmp = TempDir::new().unwrap();
    let (store, sync) = fixture_at(&tmp.path().join("project"), &tmp.path().join("oplog")).await;
    Fixture { tmp, store, sync }
}

fn memory(summary: &str) -> Memory {
    Memory::new(
        MemoryType::Decision,
        summary,
        "content",
        Provenance::human(),
    )
}

impl Fixture {
    fn project(&self) -> PathBuf {
        self.tmp.path().join("project")
    }

    fn ops(&self) -> Vec<Op> {
        self.sync.log().read_family(Family::Memory).unwrap().ops
    }

    async fn path_of(&self, id: &str) -> PathBuf {
        let dir = paths::memories_dir(&self.project());
        find_memory_files(&dir, id).await.unwrap().remove(0)
    }

    /// Edit a memory's file the way an editor would.
    async fn edit(&self, id: &str, f: impl FnOnce(&mut Memory)) {
        let path = self.path_of(id).await;
        let mut m =
            memory_file::parse_memory_file(&std::fs::read_to_string(&path).unwrap()).unwrap();
        f(&mut m);
        std::fs::write(&path, memory_file::write_memory_file(&m).unwrap()).unwrap();
    }

    async fn file(&self, id: &str) -> Memory {
        let path = self.path_of(id).await;
        memory_file::parse_memory_file(&std::fs::read_to_string(&path).unwrap()).unwrap()
    }

    fn folded(&self, id: &str) -> Memory {
        let state = self.sync.log().fold().unwrap();
        crate::oplog::convert::materialize(&state, id).unwrap()
    }

    fn git(&self, args: &[&str]) {
        git_in(&self.project(), args);
    }

    async fn scan(&self) -> super::scan::ScanReport {
        self.store.scan_external().await.unwrap()
    }
}

fn git_in(dir: &Path, args: &[&str]) {
    let out = git_command(dir, args).output().expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// `git stash` with `args`, made long ago: a scan does not take a stash of
/// the last minute for settled.
fn old_stash(dir: &Path, args: &[&str]) {
    let out = git_command(dir, &[&["stash", "push", "-q"], args].concat())
        .env("GIT_COMMITTER_DATE", "2026-01-01T00:00:00Z")
        .output()
        .expect("git runs");
    assert!(out.status.success(), "{out:?}");
}

fn git_command(dir: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "init.defaultBranch=main",
        ])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE");
    cmd
}

fn have_git() -> bool {
    Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// A store with one shared memory, committed on `main`, scanned once.
async fn committed() -> Option<(Fixture, String)> {
    if !have_git() {
        eprintln!("git is not installed; skipping");
        return None;
    }
    let f = fixture().await;
    let m = memory("summary A");
    f.store.create(&m).await.unwrap();
    f.git(&["init", "-q"]);
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "init"]);
    assert!(f.scan().await.is_empty());
    Some((f, m.id))
}

#[tokio::test]
async fn an_editor_edit_becomes_ops_once() {
    let f = fixture().await;
    let m = memory("before");
    f.store.create(&m).await.unwrap();
    let before = f.ops().len();
    f.edit(&m.id, |m| m.summary = "after".into()).await;

    let report = f.scan().await;
    assert_eq!(report.replicated, vec![m.id.clone()]);
    assert_eq!(f.folded(&m.id).summary, "after");
    assert!(f.ops().len() > before);
    assert_eq!(f.store.get(&m.id).await.unwrap().summary, "after");

    let after = f.ops().len();
    assert!(f.scan().await.is_empty(), "a second scan finds nothing");
    assert_eq!(f.ops().len(), after);
}

#[tokio::test]
async fn a_new_file_creates_and_a_removed_file_deletes() {
    let f = fixture().await;
    let m = memory("by hand");
    let dir = paths::memories_dir(&f.project());
    std::fs::write(
        dir.join(format!("by-hand_{}.md", m.id)),
        memory_file::write_memory_file(&m).unwrap(),
    )
    .unwrap();
    let report = f.scan().await;
    assert_eq!(report.replicated, vec![m.id.clone()]);
    assert!(f
        .ops()
        .iter()
        .any(|o| matches!(&o.body, OpBody::Create { mem, .. } if *mem == m.id)));

    std::fs::remove_file(f.path_of(&m.id).await).unwrap();
    let report = f.scan().await;
    assert_eq!(report.deleted, vec![m.id.clone()]);
    assert!(f.sync.log().fold().unwrap().deleted.contains_key(&m.id));
    assert!(f.store.list_ids().await.unwrap().is_empty());
}

#[tokio::test]
async fn memories_from_before_sync_are_created_by_the_first_scan() {
    let tmp = TempDir::new().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut store = MemoryStore::init(&project, &InMemoryRegistry::new())
        .await
        .unwrap();
    let m = memory("old");
    store.create(&m).await.unwrap();
    let log = OpLog::open(
        &tmp.path().join("oplog"),
        "p:shared".parse::<StoreKey>().unwrap(),
        DeviceId::random(),
        OplogOptions::default(),
    )
    .unwrap();
    let sync = StoreSync::unshared(log);
    store.attach_sync(sync.clone());
    let report = store.scan_external().await.unwrap();
    assert_eq!(report.replicated, vec![m.id.clone()]);
    assert!(sync.log().fold().unwrap().memories[&m.id].exists());
}

#[tokio::test]
async fn a_merge_conflict_produces_no_ops_and_no_delete() {
    let f = fixture().await;
    let m = memory("conflicted");
    f.store.create(&m).await.unwrap();
    let path = f.path_of(&m.id).await;
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(
        &path,
        format!("<<<<<<< HEAD\n{text}=======\n{text}>>>>>>> other\n"),
    )
    .unwrap();
    let before = f.ops().len();

    let report = f.scan().await;
    assert_eq!(report.unparseable.len(), 1);
    assert!(report.replicated.is_empty() && report.deleted.is_empty());
    assert_eq!(f.ops().len(), before);
    assert!(f.sync.log().fold().unwrap().memories[&m.id].exists());
}

#[tokio::test]
async fn a_checkout_produces_no_ops_and_a_later_edit_sends_only_its_fields() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    assert!(f.scan().await.is_empty());
    // An edit on the branch, uncommitted when scanned: it replicates.
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    assert_eq!(f.scan().await.replicated, vec![id.clone()]);
    f.git(&["commit", "-q", "-am", "edit on feature"]);
    assert!(f.scan().await.is_empty());

    // Back to main: git changed the file. No ops; the file is the baseline.
    f.git(&["checkout", "-q", "main"]);
    let before = f.ops().len();
    let report = f.scan().await;
    assert_eq!(report.git_skipped, vec![id.clone()]);
    assert_eq!(f.ops().len(), before, "a checkout produced ops");
    assert_eq!(f.folded(&id).summary, "summary B");
    assert_eq!(f.store.get(&id).await.unwrap().summary, "summary A");
    assert!(matches!(
        f.sync.baseline(&id).unwrap(),
        Some(Baseline::File(_))
    ));

    // An editor edit of another field on main: only that field is sent.
    f.edit(&id, |m| m.criticality = 0.9).await;
    let report = f.scan().await;
    assert_eq!(report.replicated, vec![id.clone()]);
    let folded = f.folded(&id);
    assert_eq!(folded.summary, "summary B", "the branch's summary leaked");
    assert_eq!(folded.criticality, 0.9);
    assert_eq!(
        f.file(&id).await.summary,
        "summary A",
        "the file was rewritten"
    );
}

#[tokio::test]
async fn a_store_write_on_a_baselined_memory_sends_only_its_change() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);

    f.store
        .update(
            &id,
            MemoryUpdate {
                tags: Some(vec!["t".into()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let folded = f.folded(&id);
    assert_eq!(folded.summary, "summary B");
    assert_eq!(folded.tags, vec!["t".to_string()]);
    let file = f.file(&id).await;
    assert_eq!(file.summary, "summary A");
    assert_eq!(file.tags, vec!["t".to_string()]);
}

#[tokio::test]
async fn a_quick_commit_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.edit(&id, |m| m.summary = "edited and committed".into())
        .await;
    f.git(&["commit", "-q", "-am", "quick"]);
    let report = f.scan().await;
    assert_eq!(report.replicated, vec![id.clone()]);
    assert_eq!(f.folded(&id).summary, "edited and committed");
}

#[tokio::test]
async fn a_reset_produces_no_ops() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.edit(&id, |m| m.summary = "second".into()).await;
    f.git(&["commit", "-q", "-am", "second"]);
    assert_eq!(f.scan().await.replicated, vec![id.clone()]);
    f.git(&["reset", "-q", "--hard", "HEAD~1"]);
    let before = f.ops().len();
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);
    assert_eq!(f.ops().len(), before);
    assert_eq!(f.folded(&id).summary, "second");
}

#[tokio::test]
async fn a_pull_and_a_rebase_produce_no_ops() {
    let Some((f, id)) = committed().await else {
        return;
    };
    // Another clone changes the memory and commits.
    let other = f.tmp.path().join("other");
    git_in(
        f.tmp.path(),
        &["clone", "-q", f.project().to_str().unwrap(), "other"],
    );
    let dir = other.join(".engramdb").join("memories");
    let path = find_memory_files(&dir, &id).await.unwrap().remove(0);
    let mut m = memory_file::parse_memory_file(&std::fs::read_to_string(&path).unwrap()).unwrap();
    m.summary = "from the other clone".into();
    std::fs::write(&path, memory_file::write_memory_file(&m).unwrap()).unwrap();
    git_in(&other, &["commit", "-q", "-am", "other"]);

    f.git(&["pull", "-q", "--no-rebase", other.to_str().unwrap(), "main"]);
    let before = f.ops().len();
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);
    assert_eq!(f.ops().len(), before, "a pull produced ops");
    assert_eq!(f.folded(&id).summary, "summary A");

    // A second change upstream, brought in by a rebase over a local commit.
    m.summary = "rebased in".into();
    std::fs::write(&path, memory_file::write_memory_file(&m).unwrap()).unwrap();
    git_in(&other, &["commit", "-q", "-am", "other 2"]);
    std::fs::write(f.project().join("README"), "x").unwrap();
    f.git(&["add", "README"]);
    f.git(&["commit", "-q", "-m", "local"]);
    f.git(&["pull", "-q", "--rebase", other.to_str().unwrap(), "main"]);
    let before = f.ops().len();
    let report = f.scan().await;
    assert_eq!(report.git_skipped, vec![id.clone()]);
    assert_eq!(f.ops().len(), before, "a rebase produced ops");
}

#[tokio::test]
async fn a_checkout_that_removes_a_file_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let m = memory("only on feature");
    f.store.create(&m).await.unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    assert!(f.scan().await.is_empty());
    f.git(&["checkout", "-q", "main"]);
    let report = f.scan().await;
    assert_eq!(report.git_skipped, vec![m.id.clone()]);
    assert!(!f.sync.log().fold().unwrap().deleted.contains_key(&m.id));
    assert!(matches!(
        f.sync.baseline(&m.id).unwrap(),
        Some(Baseline::Absent)
    ));
    // It stays absent on later scans, with no tombstone.
    assert!(f.scan().await.is_empty());
}

/// The first scan after an upgrade (no owner stamp yet) writes a missing
/// file back from the fold, except one a checkout removed: that one is
/// git's, recorded as absent, not written into the branch.
#[tokio::test]
async fn an_upgrade_scan_does_not_write_back_a_file_a_checkout_removed() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let m = memory("only on feature");
    f.store.create(&m).await.unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    assert!(f.scan().await.is_empty());
    f.git(&["checkout", "-q", "main"]);
    std::fs::write(f.sync.log().dir().join("materialize_pending.since"), "1\n").unwrap();
    let report = f.scan().await;
    assert_eq!(report.git_skipped, vec![m.id.clone()]);
    assert!(find_memory_files(&paths::memories_dir(&f.project()), &m.id)
        .await
        .unwrap()
        .is_empty());
    assert!(matches!(
        f.sync.baseline(&m.id).unwrap(),
        Some(Baseline::Absent)
    ));
    assert!(!f.sync.log().fold().unwrap().deleted.contains_key(&m.id));
}

/// A take-over (the stamp names another checkout) has no reflog position
/// of its own: a missing file of a memory another branch committed stays
/// absent, never written as an untracked file, while one git never saw is
/// written from the fold.
#[tokio::test]
async fn a_take_over_does_not_write_back_another_branchs_memory() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let m = memory("only on feature");
    f.store.create(&m).await.unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    assert!(f.scan().await.is_empty());
    f.git(&["checkout", "-q", "main"]);
    let n = memory("never committed");
    f.store.create(&n).await.unwrap();
    std::fs::remove_file(f.path_of(&n.id).await).unwrap();
    let other = f.tmp.path().join("previous-owner");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(
        f.sync.log().dir().join("materialize_pending.since"),
        format!("{}\n", other.canonicalize().unwrap().display()),
    )
    .unwrap();

    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert_eq!(report.git_skipped, vec![m.id.clone()], "{report:?}");
    let dir = paths::memories_dir(&f.project());
    assert!(find_memory_files(&dir, &m.id).await.unwrap().is_empty());
    assert!(matches!(
        f.sync.baseline(&m.id).unwrap(),
        Some(Baseline::Absent)
    ));
    assert_eq!(find_memory_files(&dir, &n.id).await.unwrap().len(), 1);
}

/// The checkout the log last scanned, cloned again at the same path: its
/// HEAD reflog no longer continues from the last scan's position, so the
/// scan runs as a take-over. A memory the new tree lacks (received, never
/// committed) is written from the fold, never sent as a delete, and a
/// git-clean older file is a git baseline, never a revert. A restore marks
/// its logs the same way (`mark_owner_replaced_in`).
#[tokio::test]
async fn a_checkout_cloned_again_at_the_same_path_sends_no_deletes_or_reverts() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    assert_eq!(f.scan().await.replicated, vec![id.clone()]);
    let n = memory("never committed");
    f.store.create(&n).await.unwrap();
    assert!(f.scan().await.is_empty());

    let old = f.tmp.path().join("old-clone");
    std::fs::rename(f.project(), &old).unwrap();
    git_in(
        f.tmp.path(),
        &[
            "clone",
            "-q",
            old.to_str().unwrap(),
            f.project().to_str().unwrap(),
        ],
    );

    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert!(report.replicated.is_empty(), "{report:?}");
    assert_eq!(report.git_skipped, vec![id.clone()], "{report:?}");
    assert_eq!(f.folded(&id).summary, "summary B");
    assert!(f.folded(&n.id).summary == "never committed");
    let dir = paths::memories_dir(&f.project());
    assert_eq!(find_memory_files(&dir, &n.id).await.unwrap().len(), 1);
    // The take-over stamped this checkout: the next scan is settled.
    assert_eq!(
        f.sync.owner_mode(&f.project()).unwrap(),
        super::sync::OwnerMode::Settled
    );
    assert!(f.scan().await.is_empty());
}

/// A restore marks a settled stamp so the next scan is a take-over, once.
#[tokio::test]
async fn a_marked_stamp_makes_the_next_scan_a_take_over() {
    let f = fixture().await;
    assert!(!super::sync::mark_owner_replaced_in(f.sync.log().dir()).unwrap());
    f.scan().await;
    assert_eq!(
        f.sync.owner_mode(&f.project()).unwrap(),
        super::sync::OwnerMode::Settled
    );
    assert!(super::sync::mark_owner_replaced_in(f.sync.log().dir()).unwrap());
    assert!(!super::sync::mark_owner_replaced_in(f.sync.log().dir()).unwrap());
    assert_eq!(
        f.sync.owner_mode(&f.project()).unwrap(),
        super::sync::OwnerMode::TakeOver
    );
    f.scan().await;
    assert_eq!(
        f.sync.owner_mode(&f.project()).unwrap(),
        super::sync::OwnerMode::Settled
    );
}

#[tokio::test]
async fn without_git_a_checkout_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    let missing = GitProbe {
        program: f.tmp.path().join("no-such-git"),
        ..GitProbe::default()
    };
    let report = f.store.scan_external_with(&missing).await.unwrap();
    assert_eq!(report.replicated, vec![id.clone()]);
    assert_eq!(f.folded(&id).summary, "summary A");
}

#[tokio::test]
async fn a_remote_change_patches_only_its_fields_into_a_baselined_file() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);

    // A second replica gets every op, changes the confidence, sends it back.
    let tmp = TempDir::new().unwrap();
    let (other, other_sync) =
        fixture_at(&tmp.path().join("project"), &tmp.path().join("oplog")).await;
    other.apply_remote(&f.ops()).await.unwrap();
    let seen = other_sync
        .log()
        .read_family(Family::Memory)
        .unwrap()
        .ops
        .len();
    other
        .update(
            &id,
            MemoryUpdate {
                confidence: Some(0.25),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let mut new_ops = other_sync.log().read_family(Family::Memory).unwrap().ops;
    let new_ops = new_ops.split_off(seen);
    f.store.apply_remote(&new_ops).await.unwrap();

    let file = f.file(&id).await;
    assert_eq!(
        file.summary, "summary A",
        "the branch's file lost its content"
    );
    assert_eq!(file.confidence, 0.25);
    assert_eq!(f.folded(&id).summary, "summary B");
}

#[tokio::test]
async fn a_memory_only_a_branch_has_is_not_sent_on_later_scans() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    assert!(f.scan().await.is_empty());
    // A teammate's memory, committed on the branch, never seen by the fold.
    let m = memory("a teammate's memory");
    let dir = paths::memories_dir(&f.project());
    std::fs::write(
        dir.join(format!("teammate_{}.md", m.id)),
        memory_file::write_memory_file(&m).unwrap(),
    )
    .unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "teammate"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "feature"]);
    let before = f.ops().len();
    assert_eq!(f.scan().await.git_skipped, vec![m.id.clone()]);
    assert!(
        f.scan().await.is_empty(),
        "the next scan sent the branch's memory"
    );
    assert_eq!(f.ops().len(), before);
    assert!(!f.sync.log().fold().unwrap().memories.contains_key(&m.id));
}

#[tokio::test]
async fn deleting_a_never_committed_file_after_a_checkout_replicates() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let m = memory("never committed");
    f.store.create(&m).await.unwrap();
    f.git(&["checkout", "-q", "-b", "other"]);
    std::fs::remove_file(f.path_of(&m.id).await).unwrap();
    let report = f.scan().await;
    assert_eq!(report.deleted, vec![m.id.clone()]);
    assert!(f.sync.log().fold().unwrap().deleted.contains_key(&m.id));
}

#[tokio::test]
async fn a_baselined_shared_file_never_names_a_personal_memory() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let mut personal = memory("private");
    personal.visibility = Visibility::Personal;
    f.store.create(&personal).await.unwrap();
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);

    // A hand edit names the personal memory from the baselined shared file.
    f.edit(&id, |m| {
        m.links.push(engram_types::Link::new(
            personal.id.clone(),
            engram_types::LinkKind::Supports,
            engram_types::LinkOrigin::Human,
        ))
    })
    .await;
    f.scan().await;
    let file = f.file(&id).await;
    assert!(
        file.links.iter().all(|l| l.to != personal.id),
        "the shared file still names the personal memory"
    );
}

#[tokio::test]
async fn an_edit_made_while_sync_was_off_is_found_by_the_full_scan_only() {
    let f = fixture().await;
    let m = memory("synced");
    f.store.create(&m).await.unwrap();
    // A second handle with no op log: sync was off for that process.
    let plain = MemoryStore::open(&f.project()).await.unwrap();
    assert!(plain.sync().is_none());
    plain
        .update(
            &m.id,
            engram_types::MemoryUpdate {
                summary: Some("edited while detached".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();

    // Its index row is current, so the cheap scan sees nothing.
    assert!(f.scan().await.is_empty());
    assert_eq!(f.folded(&m.id).summary, "synced");
    let report = f.store.scan_external_full().await.unwrap();
    assert_eq!(report.replicated, vec![m.id.clone()]);
    assert_eq!(f.folded(&m.id).summary, "edited while detached");
    // Unchanged files produce nothing on a second full scan.
    assert!(f.store.scan_external_full().await.unwrap().is_empty());
}

/// A live memory the fold cannot materialize (here: a type that is not a
/// type name, standing in for anything a newer binary may write) has no file
/// on this device. The scan must keep it, never send a delete for it.
#[tokio::test]
async fn a_memory_this_binary_cannot_read_is_never_deleted() {
    let f = fixture().await;
    let m = memory("from a newer binary");
    f.store.create(&m).await.unwrap();
    f.sync
        .log()
        .append_local(vec![OpBody::Set {
            mem: m.id.clone(),
            field: "type".into(),
            val: serde_json::json!("Not A Type!"),
        }])
        .unwrap();
    std::fs::remove_file(f.path_of(&m.id).await).unwrap();

    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert_eq!(report.unmaterializable, vec![m.id.clone()]);
    let fold = f.sync.log().fold().unwrap();
    assert!(!fold.deleted.contains_key(&m.id));
    assert!(fold.memories[&m.id].exists());
}

/// A newer binary's memory type materializes as `MemoryType::Other`, so the
/// memory is written, listed and read back with its type kept verbatim.
#[tokio::test]
async fn an_unknown_type_from_the_fold_round_trips() {
    let f = fixture().await;
    let m = memory("a ritual, written by a newer binary");
    f.store.create(&m).await.unwrap();
    f.sync
        .log()
        .append_local(vec![OpBody::Set {
            mem: m.id.clone(),
            field: "type".into(),
            val: serde_json::json!("ritual"),
        }])
        .unwrap();
    let folded = f.folded(&m.id);
    assert_eq!(folded.type_.as_str(), "ritual");
    assert!(!folded.type_.is_known());
    let text = memory_file::write_memory_file(&folded).unwrap();
    let back = memory_file::parse_memory_file(&text).unwrap();
    assert_eq!(back.type_, folded.type_);
}

/// A store holding one memory of a type this binary does not know still
/// lists and filters: the index row decoders read the type as `Other`.
#[tokio::test]
async fn a_store_with_an_unknown_type_still_lists() {
    let f = fixture().await;
    let other = MemoryType::from_stored("ritual").unwrap();
    let mut m = memory("newer type");
    m.type_ = other;
    f.store.create(&m).await.unwrap();
    f.store.create(&memory("known type")).await.unwrap();
    let rows = f.store.list_for_filtering().await.unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().any(|r| r.type_ == other));
    assert_eq!(f.store.list_summary().await.unwrap().len(), 2);
    assert_eq!(f.store.get(&m.id).await.unwrap().type_, other);
    let after = f.scan().await;
    assert!(after.deleted.is_empty(), "{after:?}");
}

/// The file of a memory the fold cannot materialize is this binary's older
/// copy. A full scan must not diff it against the fold, or it would send
/// ops that undo the newer binary's change on every device.
#[tokio::test]
async fn a_stale_file_of_an_unreadable_memory_sends_no_ops() {
    let f = fixture().await;
    let m = memory("changed by a newer binary");
    f.store.create(&m).await.unwrap();
    f.sync
        .log()
        .append_local(vec![OpBody::Set {
            mem: m.id.clone(),
            field: "type".into(),
            val: serde_json::json!("Not A Type!"),
        }])
        .unwrap();
    let before = f.ops().len();
    let report = f.store.scan_external_full().await.unwrap();
    assert!(report.replicated.is_empty(), "{report:?}");
    assert_eq!(report.unmaterializable, vec![m.id.clone()]);
    assert_eq!(f.ops().len(), before);
}

/// A memory of a newer binary's type is never rewritten here (its file
/// holds fields this binary cannot read), and the scan sends no ops for it.
#[tokio::test]
async fn an_unknown_type_is_never_rewritten_or_scanned() {
    let f = fixture().await;
    let other = MemoryType::from_stored("ritual").unwrap();
    let mut m = memory("newer type, not in the fold");
    m.type_ = other;
    // Written behind the op log's back, like a file git brought.
    let text = memory_file::write_memory_file(&m).unwrap();
    let dir = paths::memories_dir(&f.project());
    std::fs::write(dir.join(format!("ritual_{}.md", m.id)), text).unwrap();
    let report = f.scan().await;
    assert!(
        !f.sync.log().fold().unwrap().memories.contains_key(&m.id),
        "no ops for an unknown type: {report:?}"
    );
    f.store.reindex().await.unwrap();
    let err = f
        .store
        .update_with(&m.id, |m| {
            m.content.push_str(" edited");
            Ok(())
        })
        .await
        .unwrap_err();
    assert!(err.to_string().contains("does not know"), "{err}");
}

/// A shared handoff's file never names a personal successor, yet the fold
/// keeps the marker (a full scan does not remove it); a deleted successor's
/// marker is removed for every device.
#[tokio::test]
async fn a_shared_handoff_hides_personal_successors_only() {
    let f = fixture().await;
    let handoff = |summary: &str, vis: engram_types::Visibility| {
        let mut m = Memory::new(
            MemoryType::Handoff,
            summary,
            "## What Was Worked On\nx",
            Provenance::human(),
        );
        m.visibility = vis;
        m
    };
    let p = handoff("p", engram_types::Visibility::Shared);
    f.store.create(&p).await.unwrap();
    let mut gone = handoff("gone", engram_types::Visibility::Shared);
    gone.predecessors = vec![p.id.clone()];
    f.store.create(&gone).await.unwrap();
    let mut mine = handoff("mine", engram_types::Visibility::Personal);
    mine.predecessors = vec![p.id.clone()];
    f.store.create(&mine).await.unwrap();
    let (g, m) = (gone.id.clone(), mine.id.clone());
    f.store
        .update_with(&p.id, |p| {
            p.successors = vec![g, m];
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(f.folded(&p.id).successors, vec![gone.id.clone()]);
    f.store.delete(&gone.id).await.unwrap();
    assert!(f.folded(&p.id).successors.is_empty());
    let report = f.store.scan_external_full().await.unwrap();
    assert!(report.replicated.is_empty(), "{report:?}");
    let state = f.sync.log().fold().unwrap();
    let elems: Vec<String> = state.memories[&p.id]
        .set_elems("successors")
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(
        elems,
        vec![mine.id.clone()],
        "personal kept, deleted removed"
    );
}

/// A second shared memory, created through the store and not committed.
async fn untracked(f: &Fixture, summary: &str) -> String {
    let m = memory(summary);
    f.store.create(&m).await.unwrap();
    assert!(f.scan().await.is_empty());
    m.id
}

impl Fixture {
    async fn is_on_disk(&self, id: &str) -> bool {
        let dir = paths::memories_dir(&self.project());
        find_memory_files(&dir, id)
            .await
            .is_ok_and(|found| !found.is_empty())
    }

    fn deleted_in_log(&self, id: &str) -> bool {
        self.sync.log().fold().unwrap().deleted.contains_key(id)
    }

    /// One scan that finds `id` gone and sends no delete for it.
    async fn scan_keeps(&self, id: &str) {
        assert!(!self.is_on_disk(id).await, "the file is still there");
        let before = self.ops().len();
        let report = self.scan().await;
        assert!(report.deleted.is_empty(), "{report:?}");
        assert_eq!(self.ops().len(), before, "{report:?}");
        assert_eq!(report.git_skipped, vec![id.to_string()], "{report:?}");
        assert!(!self.deleted_in_log(id));
        // Nor on a later scan, which has no new reflog entry to go by.
        assert!(self.scan().await.is_empty());
        assert!(!self.deleted_in_log(id));
    }

    /// One scan that has nothing to say about `id`, gone since before.
    async fn scan_none(&self, id: &str) {
        let report = self.scan().await;
        assert!(report.is_empty(), "{report:?}");
        assert!(!self.deleted_in_log(id));
    }

    async fn scan_deletes(&self, id: &str) {
        assert!(!self.is_on_disk(id).await, "the file is still there");
        let report = self.scan().await;
        assert_eq!(report.deleted, vec![id.to_string()], "{report:?}");
        assert!(self.deleted_in_log(id));
    }

    /// Put a file under `.git`, as an operation git is in the middle of does.
    fn git_file(&self, name: &str) -> PathBuf {
        self.project().join(".git").join(name)
    }
}

/// SY-1: a memory committed on a branch and checked away before the next
/// scan is in neither commit HEAD was at when a scan ran.
#[tokio::test]
async fn a_commit_and_a_checkout_between_two_scans_send_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "only on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan_keeps(&id).await;
    // Back on the branch the memory is live, with no op.
    let before = f.ops().len();
    f.git(&["checkout", "-q", "feature"]);
    f.scan().await;
    assert_eq!(f.ops().len(), before);
    assert_eq!(f.store.get(&id).await.unwrap().summary, "only on feature");
}

/// The same with a detached HEAD, and with the branch deleted right after.
#[tokio::test]
async fn a_commit_checked_away_to_a_detached_head_or_with_its_branch_deleted_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "--detach"]);
    let id = untracked(&f, "on a detached head").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "detached"]);
    f.git(&["checkout", "-q", "HEAD~1"]);
    f.scan_keeps(&id).await;

    f.git(&["checkout", "-q", "main"]);
    f.git(&["checkout", "-q", "-b", "short"]);
    let id = untracked(&f, "on a short-lived branch").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "short"]);
    f.git(&["checkout", "-q", "main"]);
    f.git(&["branch", "-q", "-D", "short"]);
    f.scan_keeps(&id).await;
}

/// A commit undone in the same window: a hard reset, and an amend after it.
#[tokio::test]
async fn a_commit_reset_away_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "reset away").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    f.git(&["reset", "-q", "--hard", "HEAD~1"]);
    f.git(&["commit", "-q", "--amend", "--allow-empty", "-m", "again"]);
    f.scan_keeps(&id).await;
}

/// A staged memory a hard reset removed was never in any commit: git cannot
/// say it was the user who deleted it.
#[tokio::test]
async fn a_staged_file_lost_to_a_hard_reset_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "staged only").await;
    f.git(&["add", "-A"]);
    f.git(&["reset", "-q", "--hard"]);
    f.scan_keeps(&id).await;
}

#[tokio::test]
async fn a_stash_sends_no_delete_and_a_pop_brings_the_memory_back() {
    let Some((f, _)) = committed().await else {
        return;
    };
    // Untracked (`-u`), staged, and with a path, which writes no HEAD
    // reflog entry.
    for (name, stage, stash) in [
        ("untracked", false, &["stash", "-q", "-u"][..]),
        ("staged", true, &["stash", "-q"][..]),
        (
            "a path",
            false,
            &["stash", "push", "-q", "-u", "--", ".engramdb/memories"][..],
        ),
    ] {
        let id = untracked(&f, name).await;
        if stage {
            f.git(&["add", "-A"]);
        }
        f.git(stash);
        f.scan_keeps(&id).await;
        f.git(&["stash", "pop", "-q"]);
        let before = f.ops().len();
        let report = f.scan().await;
        assert!(report.deleted.is_empty(), "{name}: {report:?}");
        assert_eq!(f.ops().len(), before, "{name}: {report:?}");
        assert_eq!(f.store.get(&id).await.unwrap().summary, name);
        f.git(&["add", "-A"]);
        f.git(&["commit", "-q", "-m", name]);
        assert!(f.scan().await.is_empty());
    }
}

/// A stash that is there for another reason does not hide a deletion: one
/// that holds every tracked file took only what HEAD did not have, and one
/// that took the memory itself counts no more once a scan saw the file back
/// (`stash apply` keeps the stash).
#[tokio::test]
async fn a_deletion_is_sent_while_an_old_stash_exists() {
    let Some((f, id)) = committed().await else {
        return;
    };
    std::fs::write(f.project().join("README"), "x").unwrap();
    f.git(&["add", "README"]);
    f.git(&["stash", "-q"]);
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_deletes(&id).await;

    // By hand, and by a commit.
    for commit in [false, true] {
        let id = untracked(&f, "stashed once").await;
        old_stash(&f.project(), &["-u"]);
        f.git(&["stash", "apply", "-q"]);
        let path = f.path_of(&id).await;
        if commit {
            f.git(&["add", "-A"]);
            f.git(&["commit", "-q", "-m", "add"]);
        }
        assert!(f.scan().await.deleted.is_empty());
        std::fs::remove_file(&path).unwrap();
        if commit {
            f.git(&["commit", "-q", "-am", "drop"]);
        }
        f.scan_deletes(&id).await;
    }
}

/// Stashed, applied, committed, and removed in a commit of the user, all
/// between two scans: the commit is the last word. A stash after the commit
/// is not: it took the file from the working tree.
#[tokio::test]
async fn a_stash_and_a_commit_in_one_window_go_by_their_order() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "stashed, then dropped").await;
    f.git(&["stash", "-q", "-u"]);
    f.git(&["stash", "apply", "-q"]);
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    let path = f.path_of(&id).await;
    std::fs::remove_file(&path).unwrap();
    f.git(&["commit", "-q", "-am", "drop"]);
    f.scan_deletes(&id).await;

    let id = untracked(&f, "untracked again, then stashed").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    f.scan().await;
    f.git(&["rm", "-q", "--cached", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "stop tracking"]);
    f.git(&["stash", "-q", "-u"]);
    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert!(!f.deleted_in_log(&id));
}

/// A stash made while a scan runs is news to the next one.
#[tokio::test]
async fn a_stash_during_a_scan_is_seen_by_the_next_one() {
    use super::scan::test_after_listing;
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "stashed").await;
    let project = f.project();
    test_after_listing::set(move || {
        let args = ["stash", "push", "-q", "-u", "--", ".engramdb/memories"];
        git_in(&project, &args)
    });
    f.scan().await;
    f.scan_keeps(&id).await;
}

/// `git switch --orphan` empties the working tree and writes no reflog
/// entry.
#[tokio::test]
async fn an_orphan_branch_sends_no_deletes() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["switch", "-q", "--orphan", "empty"]);
    f.scan_keeps(&id).await;
    f.git(&["switch", "-q", "main"]);
    f.scan().await;
    assert!(f.is_on_disk(&id).await);
    assert!(!f.deleted_in_log(&id));
}

#[tokio::test]
async fn a_sparse_checkout_sends_no_deletes() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&[
        "sparse-checkout",
        "set",
        "--no-cone",
        "/*",
        "!/.engramdb/memories/",
    ]);
    f.scan_keeps(&id).await;
}

/// SY-5: with no answer from git nothing is decided, and the next scan sees
/// the same reflog entries again. The program that is slow (or fails) only
/// does so for one command.
#[cfg(unix)]
#[tokio::test]
async fn no_delete_is_sent_while_git_does_not_answer() {
    use std::os::unix::fs::PermissionsExt;
    let Some((f, _)) = committed().await else {
        return;
    };
    let wrapper = |name: &str, command: &str, action: &str| {
        let path = f.tmp.path().join(name);
        let script = format!(
            "#!/bin/sh\ncase \" $* \" in *\" {command} \"*) {action};; esac\nexec git \"$@\"\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        GitProbe {
            program: path,
            timeout: std::time::Duration::from_millis(800),
        }
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "only on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    assert!(f.scan().await.is_empty());
    f.git(&["checkout", "-q", "main"]);
    let before = f.ops().len();
    for probe in [
        wrapper("slow-status", "status", "exec sleep 30"),
        wrapper("no-status", "status", "exit 128"),
        wrapper("no-objects", "cat-file", "exit 128"),
        wrapper("no-stash", "stash", "exit 128"),
        GitProbe {
            program: f.tmp.path().join("no-such-git"),
            ..GitProbe::default()
        },
    ] {
        let report = f.store.scan_external_with(&probe).await.unwrap();
        assert_eq!(report.held, vec![id.clone()], "{report:?}");
        assert!(report.deleted.is_empty(), "{report:?}");
        assert_eq!(f.ops().len(), before);
    }
    f.scan_keeps(&id).await;
}

/// A file deleted by hand while git does not answer is sent once it does.
#[tokio::test]
async fn a_deletion_held_back_is_sent_when_git_answers() {
    let Some((f, id)) = committed().await else {
        return;
    };
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    let missing = GitProbe {
        program: f.tmp.path().join("no-such-git"),
        ..GitProbe::default()
    };
    let report = f.store.scan_external_with(&missing).await.unwrap();
    assert_eq!(report.held, vec![id.clone()], "{report:?}");
    assert!(!f.deleted_in_log(&id));
    f.scan_deletes(&id).await;
}

/// A merge that is not committed yet has already removed the files, with no
/// reflog entry; so has a checkout that still holds the index lock.
#[tokio::test]
async fn a_git_operation_under_way_holds_deletes_back() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    assert!(f.is_on_disk(&id).await);
    assert!(!f.deleted_in_log(&id));

    f.git(&["merge", "-q", "--no-commit", "--no-ff", "feature"]);
    let report = f.scan().await;
    assert_eq!(report.held, vec![id.clone()], "{report:?}");
    assert!(!f.is_on_disk(&id).await, "written back into the merge");
    f.git(&["commit", "-q", "-m", "merge"]);

    std::fs::write(f.git_file("index.lock"), "").unwrap();
    let report = f.scan().await;
    assert_eq!(report.held, vec![id.clone()], "{report:?}");
    std::fs::remove_file(f.git_file("index.lock")).unwrap();
    f.scan_keeps(&id).await;
}

/// No reflog (`core.logAllRefUpdates = false`, a reftable repository):
/// nothing says that HEAD moved, so only what git still lists as deleted is.
#[tokio::test]
async fn without_a_reflog_only_a_clear_deletion_is_sent() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["config", "core.logAllRefUpdates", "false"]);
    std::fs::remove_dir_all(f.git_file("logs")).unwrap();
    f.scan().await;
    f.git(&["checkout", "-q", "-b", "feature"]);
    let gone = untracked(&f, "only on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    f.git(&["checkout", "-q", "main"]);
    assert!(!f.git_file("logs/HEAD").exists());
    f.scan_keeps(&gone).await;

    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_deletes(&id).await;
}

/// The reflog expired and its commits pruned between two scans.
#[tokio::test]
async fn a_pruned_reflog_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "only on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    f.git(&["checkout", "-q", "main"]);
    f.git(&["branch", "-q", "-D", "feature"]);
    f.git(&[
        "reflog",
        "expire",
        "--expire=now",
        "--expire-unreachable=now",
        "--all",
    ]);
    f.git(&["gc", "-q", "--prune=now"]);
    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert!(!f.deleted_in_log(&id));
    assert!(f.scan().await.deleted.is_empty());
}

/// The user's own deletions, in every order with git's commands: each one
/// replicates.
#[tokio::test]
async fn a_deletion_by_the_user_replicates_whatever_git_did_around_it() {
    // By hand, after a checkout to a branch that has the file.
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    f.git(&["checkout", "-q", "main"]);
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_deletes(&id).await;

    // `git rm` and a commit.
    let (f, id) = committed().await.unwrap();
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    std::fs::create_dir_all(paths::memories_dir(&f.project())).unwrap();
    f.scan_deletes(&id).await;

    // The same, with the last file gone git removes the directory too.
    let (f, id) = committed().await.unwrap();
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    assert!(!paths::memories_dir(&f.project()).exists());
    f.scan_deletes(&id).await;

    // Committed on a branch and scanned there; then away and back, and
    // merged.
    let (f, id) = committed().await.unwrap();
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.scan_deletes(&id).await;
    f.git(&["checkout", "-q", "main"]);
    f.git(&["merge", "-q", "--no-ff", "-m", "merge", "feature"]);
    assert!(f.scan().await.deleted.is_empty());
}

/// `git rm`, a commit, and a `git pull --rebase` that replays it: step by
/// step it is the rebase that removes the file.
#[tokio::test]
async fn a_committed_deletion_replayed_by_a_rebase_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let other = f.tmp.path().join("other");
    git_in(
        f.tmp.path(),
        &["clone", "-q", f.project().to_str().unwrap(), "other"],
    );
    std::fs::write(other.join("README"), "x").unwrap();
    git_in(&other, &["add", "README"]);
    git_in(&other, &["commit", "-q", "-m", "upstream"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["pull", "-q", "--rebase", other.to_str().unwrap(), "main"]);
    f.scan_deletes(&id).await;
}

/// The user committed a removal, changed their mind (a reset brought the
/// file back) and went to a branch without it: not a deletion.
#[tokio::test]
async fn a_committed_deletion_that_was_undone_sends_no_delete() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "without"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "main"]);
    // A fresh position: from here on the file is there.
    f.scan().await;
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop on main"]);
    f.git(&["reset", "-q", "--hard", "HEAD~1"]);
    f.git(&["checkout", "-q", "without"]);
    f.scan_keeps(&id).await;
}

/// With `.engramdb/` ignored git never touches the files, so a hand
/// deletion replicates however HEAD moved; a stash of ignored files does
/// take them.
#[tokio::test]
async fn a_deletion_in_an_ignored_directory_replicates() {
    if !have_git() {
        return;
    }
    let f = fixture().await;
    std::fs::write(f.project().join(".gitignore"), ".engramdb/\n").unwrap();
    f.git(&["init", "-q"]);
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "init"]);
    let id = untracked(&f, "ignored").await;
    let stashed = untracked(&f, "ignored and stashed").await;
    let keep = untracked(&f, "a third").await;
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    f.git(&["reset", "-q", "--hard", "HEAD~1"]);
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_deletes(&id).await;

    let path = f.path_of(&stashed).await;
    let path = path.strip_prefix(f.project()).unwrap().to_owned();
    f.git(&["stash", "push", "-q", "-a", "--", path.to_str().unwrap()]);
    f.scan_keeps(&stashed).await;
    assert!(f.is_on_disk(&keep).await);
}

/// `.engramdb` as a repository of its own (a submodule, a nested clone).
#[tokio::test]
async fn a_nested_repository_is_the_one_asked() {
    if !have_git() {
        return;
    }
    let f = fixture().await;
    f.git(&["init", "-q"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "outer"]);
    let nested = f.project().join(".engramdb");
    git_in(&nested, &["init", "-q"]);
    git_in(&nested, &["commit", "-q", "--allow-empty", "-m", "init"]);
    git_in(&nested, &["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "in the nested repository").await;
    git_in(&nested, &["add", "memories"]);
    git_in(&nested, &["commit", "-q", "-m", "add"]);
    git_in(&nested, &["checkout", "-q", "main"]);
    f.scan_keeps(&id).await;
}

/// The shared directory as a whole is gone: no memory in it was deleted by
/// itself, so all are written back.
#[tokio::test]
async fn a_shared_directory_that_is_gone_is_written_back() {
    let f = fixture().await;
    let id = untracked(&f, "kept").await;
    std::fs::remove_dir_all(paths::memories_dir(&f.project())).unwrap();
    let report = f.scan().await;
    assert!(report.deleted.is_empty(), "{report:?}");
    assert!(f.is_on_disk(&id).await);
    assert!(!f.deleted_in_log(&id));
    // One file removed from a directory that is there is a deletion.
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_deletes(&id).await;
}

/// SY-3: a file that is there but cannot be read (here one Latin-1 byte, a
/// link to nothing, no permission) is no deletion, and its memory keeps its
/// row through a reindex.
#[tokio::test]
async fn a_file_that_cannot_be_read_is_neither_deleted_nor_dropped() {
    let f = fixture().await;
    let mut damaged: Vec<(String, PathBuf, Vec<u8>)> = Vec::new();
    let latin1 = untracked(&f, "cafe note").await;
    // An id that is not a UUID cannot be recovered from the file alone.
    let mut old = memory("an older store's id");
    old.id = "legacy-7".into();
    f.store.create(&old).await.unwrap();
    for id in [&latin1, &old.id] {
        let path = f.path_of(id).await;
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad.push(0xe9);
        std::fs::write(&path, bad).unwrap();
        damaged.push((id.clone(), path, good));
    }
    #[cfg(unix)]
    {
        let id = untracked_beside(&f, "a dangling link").await;
        let path = f.path_of(&id).await;
        let good = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink("nowhere", &path).unwrap();
        damaged.push((id, path, good));
    }
    let before = f.ops().len();
    for _ in 0..2 {
        let report = f.scan().await;
        assert!(report.deleted.is_empty(), "{report:?}");
        assert_eq!(report.unparseable.len(), damaged.len(), "{report:?}");
        let counts = f.store.reindex_counted().await.unwrap();
        assert_eq!(counts.unparseable.len(), damaged.len(), "{counts:?}");
        assert!(counts.unparseable.iter().all(|u| u.preserved), "{counts:?}");
    }
    let counts = f.store.reindex_incremental().await.unwrap();
    assert_eq!(counts.unparseable.len(), damaged.len(), "{counts:?}");
    assert_eq!(f.ops().len(), before);
    let ids = f.store.list_ids().await.unwrap();
    for (id, path, good) in &damaged {
        assert!(ids.contains(id), "{id} lost its row");
        assert!(!f.deleted_in_log(id));
        std::fs::remove_file(path).unwrap();
        std::fs::write(path, good).unwrap();
    }
    assert!(f.scan().await.is_empty(), "repaired files changed nothing");
}

/// [`untracked`] in a store whose other files do not scan clean.
#[cfg(unix)]
async fn untracked_beside(f: &Fixture, summary: &str) -> String {
    let m = memory(summary);
    f.store.create(&m).await.unwrap();
    m.id
}

/// A file that cannot be read and whose name does not say whose it is: any
/// missing memory may be in it.
#[cfg(unix)]
#[tokio::test]
async fn an_unreadable_file_without_an_id_holds_deletes_back() {
    let f = fixture().await;
    let id = untracked(&f, "renamed by hand").await;
    let path = f.path_of(&id).await;
    let odd = path.with_file_name("my notes.md");
    std::fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink("nowhere", &odd).unwrap();
    let report = f.scan().await;
    assert_eq!(report.held, vec![id.clone()], "{report:?}");
    assert!(!f.deleted_in_log(&id));
    std::fs::remove_file(&odd).unwrap();
    f.scan_deletes(&id).await;
}

/// A memory file replaced by a link to it (a dotfile manager, or a commit in
/// a cloned repository) does not read, and that is never a delete: not in a
/// scan, not in a reindex, and the row, the vectors and the text of the
/// memory on other devices stay.
#[cfg(unix)]
#[tokio::test]
async fn a_linked_memory_file_is_unreadable_not_missing() {
    let f = fixture().await;
    let id = untracked(&f, "linked").await;
    f.store
        .upsert_chunks(&id, vec![vec![0.25f32; 384]])
        .await
        .unwrap();
    let path = f.path_of(&id).await;
    let real = f.tmp.path().join("elsewhere.md");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::rename(&path, &real).unwrap();
    // What the link leads to must not be read, so it says something else.
    std::fs::write(&real, text.replace("linked", "someone else's")).unwrap();

    let dir = f.tmp.path().join("a directory");
    std::fs::create_dir(&dir).unwrap();
    for target in [&real, &dir, Path::new("nowhere"), Path::new("/dev/zero")] {
        let _ = std::fs::remove_file(&path);
        std::os::unix::fs::symlink(target, &path).unwrap();
        let case = target.display();
        for full in [false, true] {
            let report = if full {
                f.store.scan_external_full().await.unwrap()
            } else {
                f.scan().await
            };
            assert_eq!(report.unparseable.len(), 1, "{case}: {report:?}");
            assert_eq!(report.unparseable[0].id.as_deref(), Some(id.as_str()));
            assert!(report.unparseable[0].error.contains("a link"), "{report:?}");
            assert!(report.deleted.is_empty(), "{case}: {report:?}");
            assert!(report.replicated.is_empty(), "{case}: {report:?}");
        }
        let counts = f.store.reindex_counted().await.unwrap();
        assert!(counts.unparseable[0].preserved, "{case}: {counts:?}");
        assert!(!f.deleted_in_log(&id), "{case}");
        assert_eq!(f.folded(&id).summary, "linked", "{case}");
        assert!(f.store.list_ids().await.unwrap().contains(&id), "{case}");
        assert!(f.store.has_chunks_for(&id).await.unwrap(), "{case}");
        assert!(f.store.get(&id).await.is_err(), "{case}");
        let edit = MemoryUpdate {
            summary: Some("an edit".into()),
            ..Default::default()
        };
        assert!(f.store.update(&id, edit).await.is_err(), "{case}");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_symlink());
    }

    // The file is put back: nothing changed.
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, &text).unwrap();
    assert!(f.scan().await.is_empty());
}

/// A memories directory that cannot be listed says nothing about its files.
#[cfg(unix)]
#[tokio::test]
async fn a_directory_that_cannot_be_listed_fails_the_scan() {
    let f = fixture().await;
    let id = untracked(&f, "kept").await;
    let dir = paths::memories_dir(&f.project());
    let away = f.tmp.path().join("away");
    std::fs::rename(&dir, &away).unwrap();
    // A link to itself: neither a directory nor absent, like one without
    // permission.
    std::os::unix::fs::symlink(&dir, &dir).unwrap();
    assert!(f.store.scan_external().await.is_err());
    assert!(f.store.reindex().await.is_err());
    assert!(!f.deleted_in_log(&id));
    assert!(f.store.list_ids().await.unwrap().contains(&id));
    std::fs::remove_file(&dir).unwrap();
    std::fs::rename(&away, &dir).unwrap();
    assert!(f.scan().await.is_empty());
}

/// With `.engramdb/` ignored, a file that changed was changed by the user:
/// git holds none of them, so a checkout before the scan makes no edit git's
/// (SY-6).
#[tokio::test]
async fn an_edit_in_an_ignored_directory_replicates_after_a_checkout() {
    if !have_git() {
        return;
    }
    // Each with the repository at the project, and one level above it.
    let patterns = [".engramdb/\n", "memories/\n", "*.md\n", "project/\n"];
    for (pattern, above) in patterns.iter().flat_map(|p| [(p, false), (p, true)]) {
        let f = fixture().await;
        let root = if above {
            f.project().parent().unwrap().to_path_buf()
        } else {
            f.project()
        };
        std::fs::write(root.join(".gitignore"), pattern).unwrap();
        git_in(&root, &["init", "-q"]);
        git_in(&root, &["add", ".gitignore"]);
        git_in(&root, &["commit", "-q", "-m", "init"]);
        let id = untracked(&f, "ignored").await;
        f.edit(&id, |m| m.summary = "edited by hand".into()).await;
        git_in(&root, &["checkout", "-q", "-b", "other"]);
        let case = format!("{pattern:?}, repository above: {above}");
        let report = f.scan().await;
        assert_eq!(report.replicated, vec![id.clone()], "{case}");
        assert!(report.git_skipped.is_empty(), "{case}: {report:?}");
        assert!(f.sync.baseline(&id).unwrap().is_none(), "{case}");
        assert_eq!(f.folded(&id).summary, "edited by hand", "{case}");
    }
}

/// A received change whose file write fails must leave the git baseline as
/// the file is: the next local write then sends only its own change, not the
/// old value of the field the remote changed (SY-8).
#[tokio::test]
async fn a_failed_write_of_a_baselined_file_does_not_undo_the_remote_change() {
    use super::apply::test_fail_writes;
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    assert_eq!(f.scan().await.git_skipped, vec![id.clone()]);

    let tmp = TempDir::new().unwrap();
    let (other, other_sync) =
        fixture_at(&tmp.path().join("project"), &tmp.path().join("oplog")).await;
    other.apply_remote(&f.ops()).await.unwrap();
    let ops = || other_sync.log().read_family(Family::Memory).unwrap().ops;
    let seen = ops().len();
    let confidence = |v: f64| MemoryUpdate {
        confidence: Some(v),
        ..Default::default()
    };
    other.update(&id, confidence(0.25)).await.unwrap();

    test_fail_writes::fail(&id);
    f.store.apply_remote(&ops()[seen..]).await.unwrap();
    test_fail_writes::heal(&id);
    assert_eq!(f.folded(&id).confidence, 0.25);

    let local = MemoryUpdate {
        criticality: Some(0.9),
        ..Default::default()
    };
    f.store.update(&id, local).await.unwrap();
    let folded = f.folded(&id);
    assert_eq!(folded.criticality, 0.9);
    assert_eq!(folded.confidence, 0.25, "the remote change was undone");
    assert_eq!(folded.summary, "summary B");
}

/// A checkout between the listing of the files and the reads of git after it
/// is news to the next scan, for a file it removed and one it changed.
#[tokio::test]
async fn a_checkout_during_a_scan_is_seen_by_the_next_one() {
    use super::scan::test_after_listing;
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let only = untracked(&f, "only on feature").await;
    f.edit(&id, |m| m.summary = "summary B".into()).await;
    f.scan().await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "work"]);
    assert!(f.scan().await.is_empty());
    let before = f.ops().len();

    let project = f.project();
    test_after_listing::set(move || git_in(&project, &["checkout", "-q", "main"]));
    let during = f.scan().await;
    assert!(during.deleted.is_empty(), "{during:?}");
    assert!(!f.is_on_disk(&only).await, "the checkout ran");
    let mut skipped = f.scan().await.git_skipped;
    skipped.sort();
    let mut both = vec![id.clone(), only.clone()];
    both.sort();
    assert_eq!(skipped, both);
    assert_eq!(f.ops().len(), before, "a checkout produced ops");
    assert!(!f.deleted_in_log(&only));
    assert_eq!(f.folded(&id).summary, "summary B");
}

/// While a delete waits for git, the user's own committed edits still count
/// as theirs, though a checkout is in the entries the delete waits with.
#[tokio::test]
async fn an_edit_committed_while_a_delete_is_held_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let gone = untracked(&f, "deleted by hand").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "two"]);
    f.scan().await;
    f.git(&["checkout", "-q", "-b", "feature"]);
    std::fs::remove_file(f.path_of(&gone).await).unwrap();
    let lock = f.git_file("CHERRY_PICK_HEAD");
    std::fs::write(&lock, "").unwrap();
    assert_eq!(f.scan().await.held, vec![gone.clone()]);

    f.edit(&id, |m| m.summary = "mine".into()).await;
    std::fs::remove_file(&lock).unwrap();
    let path = f.path_of(&id).await;
    f.git(&["commit", "-q", "-m", "edit", "--", path.to_str().unwrap()]);
    std::fs::write(&lock, "").unwrap();
    let report = f.scan().await;
    assert_eq!(report.held, vec![gone.clone()], "{report:?}");
    assert_eq!(report.replicated, vec![id.clone()], "{report:?}");
    assert_eq!(f.folded(&id).summary, "mine");

    std::fs::remove_file(&lock).unwrap();
    f.scan_deletes(&gone).await;
}

/// A log whose state an older binary wrote has one position for both.
#[tokio::test]
async fn a_single_reflog_position_of_an_older_binary_still_reads() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let edits = f.sync.log().dir().join("git_reflog.edits");
    std::fs::remove_file(&edits).unwrap();
    f.edit(&id, |m| m.summary = "mine".into()).await;
    f.git(&["commit", "-q", "-am", "edit"]);
    assert_eq!(f.scan().await.replicated, vec![id.clone()]);

    // The older binary runs again after this one and moves only its own.
    let old = std::fs::read_to_string(&edits).unwrap();
    f.git(&["checkout", "-q", "-b", "feature"]);
    assert!(f.scan().await.is_empty());
    std::fs::write(&edits, old).unwrap();
    f.edit(&id, |m| m.summary = "mine again".into()).await;
    f.git(&["commit", "-q", "-am", "edit again"]);
    assert_eq!(f.scan().await.replicated, vec![id.clone()]);
}

/// `git rm` of the last memory file removes the directory too. The removal is
/// staged: the user's, not a directory that was lost.
#[tokio::test]
async fn a_staged_removal_of_the_last_memory_file_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    assert!(!paths::memories_dir(&f.project()).exists());
    f.scan_deletes(&id).await;
    assert!(!f.is_on_disk(&id).await, "written back");

    // Not staged: the directory as a whole is gone, which says nothing
    // about each file.
    let (f, id) = committed().await.unwrap();
    std::fs::remove_dir_all(paths::memories_dir(&f.project())).unwrap();
    assert!(f.scan().await.deleted.is_empty());
    assert!(f.is_on_disk(&id).await);

    // Staged only because a soft reset moved HEAD under the index.
    let (f, id) = committed().await.unwrap();
    f.git(&["checkout", "-q", "--orphan", "without"]);
    f.git(&["rm", "-q", "-r", "--cached", ".engramdb/memories"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "empty"]);
    f.git(&["checkout", "-q", "-f", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "without"]);
    f.git(&["reset", "-q", "--soft", "main"]);
    assert!(f.scan().await.deleted.is_empty());
    assert!(!f.deleted_in_log(&id));
}

/// `merge --squash` stages what it removes. A restore undoes the merge and
/// leaves its message: deletes of files HEAD lists are held until the next
/// commit removes it, and others are sent.
#[tokio::test]
async fn a_squash_merge_holds_deletes_until_the_next_commit() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let kept = untracked(&f, "kept").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "two"]);
    let path = f.path_of(&id).await;
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.git(&["rm", "-q", path.to_str().unwrap()]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["merge", "-q", "--squash", "feature"]);
    assert_eq!(f.scan().await.held, vec![id.clone()]);

    f.git(&["restore", "-q", "--staged", "--worktree", "."]);
    assert!(f.git_file("SQUASH_MSG").exists());
    let loose = untracked(&f, "never committed").await;
    std::fs::remove_file(f.path_of(&kept).await).unwrap();
    std::fs::remove_file(f.path_of(&loose).await).unwrap();
    let report = f.scan().await;
    assert_eq!(report.held, vec![kept.clone()]);
    assert_eq!(report.deleted, vec![loose]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    assert!(!f.git_file("SQUASH_MSG").exists());
    f.scan_deletes(&kept).await;
    assert!(!f.deleted_in_log(&id));
}

/// A memory that is not on this branch, deleted for good on one that has it,
/// with no scan while the file was here.
#[tokio::test]
async fn a_deletion_committed_on_another_branch_and_back_replicates() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let leave = |f: &Fixture| {
        f.git(&["checkout", "-q", "--orphan", "without"]);
        f.git(&["rm", "-q", "-r", "-f", ".engramdb/memories"]);
        f.git(&["commit", "-q", "--allow-empty", "-m", "empty"]);
    };
    // `main` holds the file, `without` never did.
    leave(&f);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "without"]);
    f.scan_keeps(&id).await;

    // There and back, and an ordinary commit here: nothing was deleted.
    f.git(&["checkout", "-q", "main"]);
    f.git(&["checkout", "-q", "without"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    f.scan_none(&id).await;
    // `reset --soft` onto the branch that has it, and a commit: the commit
    // lacks the file because this working tree did.
    f.git(&["reset", "-q", "--soft", "main"]);
    f.scan_none(&id).await;
    f.git(&["commit", "-q", "-m", "squashed"]);
    f.scan_none(&id).await;

    // In a history where no commit took the file out before.
    let (f, id) = committed().await.unwrap();
    leave(&f);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "without"]);
    f.scan_keeps(&id).await;
    f.git(&["checkout", "-q", "main"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "without"]);
    // Held while git does not answer, and sent once it does.
    let missing = GitProbe {
        program: f.tmp.path().join("no-such-git"),
        ..GitProbe::default()
    };
    let report = f.store.scan_external_with(&missing).await.unwrap();
    assert!(report.is_empty(), "{report:?}");
    f.scan_deletes(&id).await;

    // Deleted on a third branch, then merged into `main` before a scan: the
    // merge took the file, so it is kept (declared).
    let (f, id) = committed().await.unwrap();
    leave(&f);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "without"]);
    f.scan_keeps(&id).await;
    f.git(&["checkout", "-q", "-b", "feature", "main"]);
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "main"]);
    f.git(&["merge", "-q", "--no-ff", "-m", "merge", "feature"]);
    f.scan_none(&id).await;
}

/// The soft reset and the commit in one window, from a tree that had the file.
#[tokio::test]
async fn a_commit_after_a_soft_reset_goes_by_who_removed_the_file() {
    // The checkout did.
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "--orphan", "without"]);
    f.git(&["rm", "-q", "-r", "--cached", ".engramdb/memories"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "empty"]);
    f.git(&["checkout", "-q", "-f", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "without"]);
    f.git(&["reset", "-q", "--soft", "main"]);
    f.git(&["commit", "-q", "-m", "squashed"]);
    // A directory that is gone would be written back.
    std::fs::create_dir_all(paths::memories_dir(&f.project())).unwrap();
    f.scan_keeps(&id).await;

    // The user did, and wrote the commit again.
    let (f, id) = committed().await.unwrap();
    f.git(&["rm", "-q", "-r", ".engramdb/memories"]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["reset", "-q", "--soft", "HEAD~1"]);
    f.git(&["commit", "-q", "-m", "drop it"]);
    f.scan_deletes(&id).await;
}

const MEMORIES: &str = ".engramdb/memories";

/// Two committed memories, scanned once.
async fn two_committed() -> Option<(Fixture, [String; 2])> {
    let (f, a) = committed().await?;
    let b = untracked(&f, "summary B").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "two"]);
    assert!(f.scan().await.is_empty());
    Some((f, [a, b]))
}

impl Fixture {
    /// Two scans that send no delete at all, with no file of `ids` here.
    async fn scan_sends_nothing(&self, ids: &[String], why: &str) {
        for _ in 0..2 {
            let report = self.scan().await;
            assert!(report.deleted.is_empty(), "{why}: {report:?}");
        }
        for id in ids {
            assert!(!self.deleted_in_log(id), "{why}");
        }
    }
}

/// `git rm --cached` keeps the file; the checkout, the merge or the pull
/// after it is what takes it out of the working tree.
#[tokio::test]
async fn memories_that_are_no_longer_tracked_are_not_deleted() {
    let untrack = |f: &Fixture| {
        f.git(&["rm", "-q", "-r", "--cached", MEMORIES]);
        std::fs::write(f.project().join(".gitignore"), format!("{MEMORIES}/\n")).unwrap();
        f.git(&["add", ".gitignore"]);
        f.git(&["commit", "-q", "-m", "untrack"]);
    };
    // On a branch, then merged.
    for with_dir in [true, false] {
        let Some((f, ids)) = two_committed().await else {
            return;
        };
        f.git(&["checkout", "-q", "-b", "un"]);
        untrack(&f);
        f.git(&["checkout", "-q", "main"]);
        f.git(&["merge", "-q", "un"]);
        assert!(!f.is_on_disk(&ids[0]).await);
        let dir = paths::memories_dir(&f.project());
        if with_dir {
            std::fs::create_dir_all(&dir).unwrap();
        } else {
            assert!(!dir.exists());
        }
        f.scan_sends_nothing(&ids, "merged").await;
    }
    // On main, and away to an older branch and back.
    let (f, ids) = two_committed().await.unwrap();
    f.git(&["branch", "old"]);
    untrack(&f);
    f.git(&["checkout", "-q", "old"]);
    f.git(&["checkout", "-q", "main"]);
    assert!(!f.is_on_disk(&ids[0]).await);
    f.scan_sends_nothing(&ids, "away and back").await;
    // And replayed by a rebase, which writes over ignored files.
    let (f, ids) = two_committed().await.unwrap();
    f.git(&["checkout", "-q", "-b", "upstream"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    f.git(&["checkout", "-q", "main"]);
    untrack(&f);
    f.git(&["rebase", "-q", "upstream"]);
    assert!(!f.is_on_disk(&ids[0]).await);
    f.scan_sends_nothing(&ids, "rebased").await;
}

/// The same with no ignore rule: git refuses to write over the files, and a
/// forced checkout does.
#[tokio::test]
async fn memories_no_longer_tracked_and_not_ignored_are_not_deleted() {
    let untrack = |f: &Fixture| {
        f.git(&["checkout", "-q", "-b", "un"]);
        f.git(&["rm", "-q", "-r", "--cached", MEMORIES]);
        f.git(&["commit", "-q", "-m", "untrack"]);
    };
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    untrack(&f);
    let refused = git_command(&f.project(), &["checkout", "-q", "main"]).output();
    assert!(!refused.unwrap().status.success());
    f.scan_sends_nothing(&ids, "refused").await;
    assert!(f.is_on_disk(&ids[0]).await);

    let (f, ids) = two_committed().await.unwrap();
    untrack(&f);
    f.git(&["checkout", "-q", "-f", "main"]);
    f.git(&["merge", "-q", "un"]);
    std::fs::create_dir_all(paths::memories_dir(&f.project())).unwrap();
    assert!(!f.is_on_disk(&ids[0]).await);
    f.scan_sends_nothing(&ids, "forced").await;
}

/// What a `merge --squash` removed stays removed when it is unstaged, and
/// looks like the user's own work: in the index, and in a commit of it.
#[tokio::test]
async fn a_removal_squashed_from_another_branch_sends_no_delete() {
    async fn squashed() -> Option<(Fixture, [String; 2])> {
        let (f, ids) = two_committed().await?;
        let path = f.path_of(&ids[0]).await;
        f.git(&["checkout", "-q", "-b", "feature"]);
        f.git(&["rm", "-q", "--cached", path.to_str().unwrap()]);
        f.git(&["commit", "-q", "-m", "drop"]);
        f.git(&["checkout", "-q", "-f", "main"]);
        f.scan().await;
        f.git(&["merge", "-q", "--squash", "feature"]);
        assert_eq!(f.scan().await.held, vec![ids[0].clone()]);
        Some((f, ids))
    }
    let Some((f, ids)) = squashed().await else {
        return;
    };
    f.git(&["restore", "--staged", "."]);
    assert_eq!(f.scan().await.held, vec![ids[0].clone()]);
    // Any commit removes git's note that a squash was under way.
    f.git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    assert!(!f.git_file("SQUASH_MSG").exists());
    f.scan_sends_nothing(&ids, "unstaged").await;

    let (f, ids) = squashed().await.unwrap();
    f.git(&["commit", "-q", "-m", "my words"]);
    f.scan_sends_nothing(&ids, "committed").await;

    // With the branch gone its commit is still in the reflog here. Someone
    // else's branch leaves only the message git wrote.
    let (f, ids) = squashed().await.unwrap();
    f.git(&["commit", "-q", "--no-edit"]);
    f.git(&["branch", "-q", "-D", "feature"]);
    f.scan_sends_nothing(&ids, "with git's message").await;
}

/// HEAD moves without an entry in its reflog, or an entry is gone.
#[tokio::test]
async fn a_gap_in_the_head_reflog_sends_no_delete() {
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    f.git(&["switch", "-q", "--orphan", "gh"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "pages"]);
    f.scan_sends_nothing(&ids, "switch --orphan").await;

    let (f, ids) = two_committed().await.unwrap();
    f.git(&["checkout", "-q", "--orphan", "gh"]);
    f.git(&["rm", "-q", "-r", "-f", "."]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "pages"]);
    f.scan_sends_nothing(&ids, "checkout --orphan").await;

    let (f, ids) = two_committed().await.unwrap();
    f.git(&["checkout", "-q", "-b", "un"]);
    f.git(&["rm", "-q", "-r", "--cached", MEMORIES]);
    f.git(&["commit", "-q", "-m", "untrack"]);
    f.git(&["checkout", "-q", "-f", "main"]);
    f.git(&["merge", "-q", "un"]);
    // The checkout.
    f.git(&["reflog", "delete", "HEAD@{1}"]);
    std::fs::create_dir_all(paths::memories_dir(&f.project())).unwrap();
    f.scan_sends_nothing(&ids, "reflog delete").await;
}

/// Git writes `refs/stash` first and takes the files out after: a scan in
/// between sees both the stash and the files.
#[tokio::test]
async fn a_stash_that_is_still_taking_files_is_not_known_yet() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "stashed").await;
    f.git(&["stash", "-q", "-u"]);
    f.git(&["stash", "apply", "-q"]);
    f.scan().await;
    std::fs::remove_file(f.path_of(&id).await).unwrap();
    f.scan_keeps(&id).await;
}

/// The stash took the file, and the commit after a `reset --soft` onto a
/// branch that has it only lacks it because the working tree did.
#[tokio::test]
async fn a_commit_after_a_stash_and_a_soft_reset_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    let path = f.path_of(&id).await;
    let bytes = std::fs::read(&path).unwrap();
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    std::fs::write(&path, bytes).unwrap();
    f.scan().await;

    f.git(&["stash", "-q", "-u"]);
    f.git(&["reset", "-q", "--soft", "feature"]);
    f.git(&["commit", "-q", "-m", "x"]);
    f.scan_sends_nothing(&[id], "stashed").await;
}

/// Seed 9 of the random test: a push into this checkout moved its branch to
/// a commit that has the file again, and wrote no file.
#[tokio::test]
async fn a_branch_moved_under_the_checkout_is_no_sign_of_a_file() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["rm", "-q", "-r", "--cached", MEMORIES]);
    f.git(&["commit", "-q", "-m", "untrack"]);
    f.git(&["branch", "team"]);
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "track"]);
    f.scan().await;
    f.git(&["checkout", "-q", "team"]);
    f.git(&["update-ref", "refs/heads/team", "main"]);
    f.git(&["commit", "-q", "--allow-empty", "-m", "staged"]);
    f.scan_sends_nothing(&[id], "moved").await;
}

/// Seed 58: a revert that stopped on a conflict had taken the file, and the
/// commit that concludes it is logged as an ordinary one.
#[tokio::test]
async fn a_revert_concluded_by_a_commit_sends_no_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let readme = f.project().join("README");
    let id = untracked(&f, "reverted").await;
    std::fs::write(&readme, "1").unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    std::fs::write(&readme, "2").unwrap();
    f.git(&["commit", "-q", "-am", "readme"]);
    f.scan().await;
    let revert = git_command(&f.project(), &["revert", "--no-edit", "HEAD~1"]).output();
    assert!(!revert.unwrap().status.success(), "no conflict");
    f.git(&["add", "README"]);
    f.git(&["commit", "-q", "--no-edit"]);
    assert!(!f.is_on_disk(&id).await);
    f.scan_sends_nothing(&[id], "reverted").await;
}

/// Seed 1313: a stash kept a deletion that `cherry-pick -n` staged. The
/// commit it came from is in the history here, undone since, when the stash
/// is popped and committed.
#[tokio::test]
async fn an_old_deletion_that_comes_back_from_a_stash_sends_no_delete() {
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    let path = f.path_of(&ids[0]).await;
    f.git(&["checkout", "-q", "-b", "team"]);
    f.git(&["rm", "-q", "--cached", path.to_str().unwrap()]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["branch", "dropped"]);
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "back"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["cherry-pick", "-n", "dropped"]);
    f.git(&["stash", "-q"]);
    f.git(&["checkout", "-q", "team"]);
    f.scan().await;
    f.git(&["stash", "pop", "-q"]);
    f.git(&["commit", "-q", "-am", "mine"]);
    assert!(!f.is_on_disk(&ids[0]).await);
    f.scan_sends_nothing(&ids, "popped").await;
}

/// Seed 4626: git writes over a file it ignores when a commit has it, and
/// takes it out again when the cherry-pick that did is aborted.
#[tokio::test]
async fn an_ignored_file_that_an_aborted_cherry_pick_took_is_not_deleted() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let readme = f.project().join("README");
    std::fs::write(&readme, "1").unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "--amend", "-m", "init"]);
    f.git(&["branch", "other"]);
    // History without the file, which stays on disk and ignored.
    f.git(&["checkout", "-q", "--orphan", "un"]);
    f.git(&["rm", "-q", "-r", "--cached", MEMORIES]);
    std::fs::write(f.project().join(".gitignore"), format!("{MEMORIES}/\n")).unwrap();
    std::fs::write(&readme, "2").unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "un"]);
    f.scan().await;
    assert!(f.is_on_disk(&id).await);

    let pick = git_command(&f.project(), &["cherry-pick", "other"]).output();
    assert!(!pick.unwrap().status.success(), "no conflict");
    f.git(&["cherry-pick", "--abort"]);
    assert!(!f.is_on_disk(&id).await);
    std::fs::create_dir_all(paths::memories_dir(&f.project())).unwrap();
    f.scan_sends_nothing(&[id], "aborted").await;
}

/// Seed 5124: `cherry-pick -n` of someone's deletion, whose branch is gone
/// by the time of the scan. Git's message for the commit to come is what is
/// left.
#[tokio::test]
async fn a_deletion_picked_without_a_commit_is_held() {
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    // Made in another checkout, and fetched.
    let path = f.path_of(&ids[0]).await;
    let name = path.strip_prefix(f.project()).unwrap().to_str().unwrap();
    let project = f.project();
    let project = project.to_str().unwrap();
    let other = f.tmp.path().join("other");
    git_in(f.tmp.path(), &["clone", "-q", project, "other"]);
    git_in(&other, &["rm", "-q", name]);
    git_in(&other, &["commit", "-q", "-m", "drop"]);
    f.git(&["fetch", "-q", other.to_str().unwrap(), "main:team"]);
    f.git(&["cherry-pick", "-n", "team"]);
    f.git(&["branch", "-q", "-D", "team"]);
    std::fs::remove_file(f.git_file("FETCH_HEAD")).unwrap();
    for unstage in [false, true] {
        if unstage {
            f.git(&["restore", "--staged", "."]);
        }
        let report = f.scan().await;
        assert!(report.deleted.is_empty(), "{report:?}");
        assert!(!f.is_on_disk(&ids[0]).await);
    }
    assert!(!f.deleted_in_log(&ids[0]));
}

/// Seed 5475: a squash of someone's deletion, committed, and a rebase onto
/// the branch it came from: HEAD then is the very commit that deletes.
#[tokio::test]
async fn a_squashed_deletion_rebased_onto_its_source_sends_no_delete() {
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    let path = f.path_of(&ids[0]).await;
    f.git(&["checkout", "-q", "-b", "team"]);
    f.git(&["rm", "-q", "--cached", path.to_str().unwrap()]);
    f.git(&["commit", "-q", "-m", "drop"]);
    f.git(&["checkout", "-q", "-f", "main"]);
    f.scan().await;
    f.git(&["merge", "-q", "--squash", "team"]);
    f.git(&["commit", "-q", "-m", "mine"]);
    f.git(&["rebase", "-q", "team"]);
    assert!(!f.is_on_disk(&ids[0]).await);
    f.scan_sends_nothing(&ids, "rebased").await;
}

/// Seed 8323: a dropped stash took a memory git never held, and the rule
/// that ignores it was written after.
#[tokio::test]
async fn an_ignore_rule_written_after_a_stash_does_not_send_a_delete() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let id = untracked(&f, "stashed and dropped").await;
    f.git(&["stash", "-q", "-u"]);
    f.git(&["stash", "drop", "-q"]);
    std::fs::write(f.project().join(".gitignore"), format!("{MEMORIES}/\n")).unwrap();
    assert!(!f.is_on_disk(&id).await);
    f.scan_sends_nothing(&[id], "dropped").await;
}

/// Seed 9093: the directory is gone, and one of its files was a branch's
/// version. It is written back like the others; left out, the next scan took
/// it for deleted by hand.
#[tokio::test]
async fn a_branchs_version_is_written_back_with_its_directory() {
    let Some((f, ids)) = two_committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    f.edit(&ids[0], |m| m.summary = "on feature".into()).await;
    f.git(&["commit", "-q", "-am", "edit"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;
    f.git(&["checkout", "-q", "feature"]);
    f.scan().await;
    assert!(matches!(
        f.sync.baseline(&ids[0]).unwrap(),
        Some(Baseline::File(_))
    ));
    std::fs::remove_dir_all(paths::memories_dir(&f.project())).unwrap();
    f.scan_sends_nothing(&ids, "gone").await;
    assert!(f.is_on_disk(&ids[0]).await && f.is_on_disk(&ids[1]).await);
}

/// `git fetch` of a server with very many branches: their commits in
/// `FETCH_HEAD` do not fit on a command line.
#[tokio::test]
async fn a_very_long_fetch_head_does_not_stop_the_answer() {
    let Some((f, id)) = committed().await else {
        return;
    };
    let mut fetched = String::new();
    for n in 1..=60_000u32 {
        fetched.push_str(&format!("{n:040x}\tnot-for-merge\tbranch 'b{n}'\n"));
    }
    std::fs::write(f.git_file("FETCH_HEAD"), fetched).unwrap();
    f.git(&["rm", "-q", f.path_of(&id).await.to_str().unwrap()]);
    // Git looks up every one of them, which takes more than the usual limit
    // on a slow machine.
    let patient = GitProbe {
        timeout: std::time::Duration::from_secs(60),
        ..GitProbe::default()
    };
    let report = f.store.scan_external_with(&patient).await.unwrap();
    assert_eq!(report.deleted, vec![id.clone()], "{report:?}");
    assert!(f.deleted_in_log(&id));
}

/// A memory a checkout took away has no file and no index row: it is named,
/// and a delete reaches it.
#[tokio::test]
async fn a_memory_with_no_file_here_is_named_and_can_be_deleted() {
    let Some((f, base)) = committed().await else {
        return;
    };
    f.git(&["checkout", "-q", "-b", "feature"]);
    let id = untracked(&f, "only on feature").await;
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "add"]);
    assert!(f.store.absent_memories().await.unwrap().is_empty());
    f.git(&["checkout", "-q", "main"]);
    f.scan_keeps(&id).await;
    let absent = f.store.absent_memories().await.unwrap();
    assert_eq!(absent.len(), 1, "{absent:?}");
    assert_eq!(absent[0].id, id);
    assert_eq!(absent[0].summary.as_deref(), Some("only on feature"));

    // Back on the branch it is not absent, also before a scan.
    f.git(&["checkout", "-q", "feature"]);
    assert!(f.store.absent_memories().await.unwrap().is_empty());
    f.git(&["checkout", "-q", "main"]);

    f.store.delete(&id[..id.len() - 1]).await.unwrap();
    assert!(f.deleted_in_log(&id));
    assert!(f.store.absent_memories().await.unwrap().is_empty());
    assert!(f.is_on_disk(&base).await && !f.deleted_in_log(&base));
    assert!(matches!(
        f.store.delete(&id).await,
        Err(StorageError::NotFound(_))
    ));
    // The branch's file is not a new memory.
    f.git(&["checkout", "-q", "feature"]);
    let before = f.ops().len();
    f.scan().await;
    assert_eq!(f.ops().len(), before);
}

/// A removal the scan holds back still has its index row, and no file.
#[tokio::test]
async fn a_held_memory_can_be_deleted() {
    let Some((f, id)) = committed().await else {
        return;
    };
    f.git(&["rm", "-q", f.path_of(&id).await.to_str().unwrap()]);
    let no_git = GitProbe {
        program: "no-such-git".into(),
        ..GitProbe::default()
    };
    let report = f.store.scan_external_with(&no_git).await.unwrap();
    assert_eq!(report.held, vec![id.clone()]);
    f.store.delete(&id).await.unwrap();
    assert!(f.deleted_in_log(&id));
    assert!(f.store.resolve_id(&id).await.is_err());
    assert!(f.scan().await.is_empty());
}

/// One memory here and one absent share a prefix. A full id names its own
/// memory only, and a prefix of both names neither.
#[tokio::test]
async fn a_delete_never_takes_a_neighbour_of_an_absent_memory() {
    let Some((f, _)) = committed().await else {
        return;
    };
    let mut here = memory("here");
    here.id = "note-12".into();
    f.store.create(&here).await.unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "here"]);
    f.scan().await;
    f.git(&["checkout", "-q", "-b", "feature"]);
    let mut gone = memory("gone");
    gone.id = "note-1".into();
    f.store.create(&gone).await.unwrap();
    f.git(&["add", "-A"]);
    f.git(&["commit", "-q", "-m", "gone"]);
    f.git(&["checkout", "-q", "main"]);
    f.scan().await;

    assert!(matches!(
        f.store.delete("note").await,
        Err(StorageError::AmbiguousId { matches: 2, .. })
    ));
    f.store.delete("note-1").await.unwrap();
    assert!(f.deleted_in_log("note-1"));
    assert!(!f.deleted_in_log("note-12"));
    assert!(f.is_on_disk("note-12").await);
}

/// A copy made by hand, with the id still in it, is no edit of the memory:
/// it is moved aside, and no other device hears of it.
#[tokio::test]
async fn a_hand_copy_is_set_aside_and_sends_no_op() {
    let f = fixture().await;
    let id = f.store.create(&memory("the original")).await.unwrap();
    f.scan().await;
    let ops = f.ops().len();
    let mut copy = f.file(&id).await;
    copy.summary = "another memory".into();
    let dir = paths::memories_dir(&f.project());
    std::fs::write(
        dir.join("my-copy.md"),
        memory_file::write_memory_file(&copy).unwrap(),
    )
    .unwrap();
    f.scan().await;
    assert_eq!(f.ops().len(), ops);
    assert_eq!(f.file(&id).await.summary, "the original");
    assert!(dir.join("my-copy.md.duplicate").exists());
}

/// A shared file copied by hand into the personal directory still says
/// "shared" in its hidden block. Its text goes out as personal, and a change
/// from another device does not write over the shared file.
#[tokio::test]
async fn a_personal_copy_is_sent_as_personal_and_keeps_the_shared_text() {
    let f = fixture().await;
    let id = f.store.create(&memory("shared text")).await.unwrap();
    let mut copy = f.file(&id).await;
    copy.summary = "personal text".into();
    let personal = paths::personal_memories_dir(&f.store.project_id).unwrap();
    std::fs::create_dir_all(&personal).unwrap();
    std::fs::write(
        personal.join(memory_file::memory_filename(&copy)),
        memory_file::write_memory_file(&copy).unwrap(),
    )
    .unwrap();

    f.scan().await;
    let sent = f.folded(&id);
    assert_eq!(sent.summary, "personal text");
    assert_eq!(sent.visibility, Visibility::Personal);

    let far = TempDir::new().unwrap();
    let (other, sync) = fixture_at(&far.path().join("project"), &far.path().join("oplog")).await;
    other.apply_remote(&f.ops()).await.unwrap();
    other
        .update_with(&id, |m| {
            m.criticality = 0.9;
            Ok(())
        })
        .await
        .unwrap();
    let ops = sync.log().read_family(Family::Memory).unwrap().ops;
    f.store.apply_remote(&ops).await.unwrap();

    let got = f.store.get(&id).await.unwrap();
    assert_eq!(
        (got.summary.as_str(), got.criticality),
        ("personal text", 0.9)
    );
    assert_eq!(got.visibility, Visibility::Personal);
    let aside = f.store.files_set_aside().await.unwrap();
    assert_eq!(aside.len(), 1, "{aside:?}");
    assert!(std::fs::read_to_string(&aside[0])
        .unwrap()
        .contains("shared text"));
}
