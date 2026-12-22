//! Who took a memory file out of the working tree: the entries the HEAD
//! reflog got since the last scan, replayed for one file.
//!
//! The default is that git did it. [`Fate::User`] and [`Fate::Replayed`] are
//! the only answers that say the user removed the file, and each is reached
//! by one path only: the file was here, and a commit of the user's own took
//! it out of HEAD. Everything git may have done to the file after that loses
//! the answer again.

use super::git_rule::ReflogEntry;
use std::collections::HashSet;

/// What is known of the file after an entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Fate {
    /// In the working tree, as far as git's work goes: when it is missing at
    /// the end, git was not seen to take it.
    Here,
    /// A commit of the user's own took it out of HEAD, and git has not
    /// touched it since.
    User,
    /// That commit was reset. The file may be back or not.
    Undone,
    /// After that commit a rebase checked out an upstream that has the file.
    /// It refuses to write over a file it does not track (unless git ignores
    /// it), so the file was gone from the working tree by then.
    Back,
    /// And then the rebase replayed the commit.
    Replayed,
    /// Git took it, or may have.
    Git,
}

/// The replay of one file.
#[derive(Debug)]
pub(super) struct Replay {
    pub fate: Fate,
    /// The user's commits that removed it, with the ones that replaced them
    /// (an amend, a rebase): the only commits that may delete the file when
    /// `fate` says the user did.
    pub commits: HashSet<String>,
    /// Whether any commit HEAD was at holds the file.
    pub held: bool,
}

/// What an entry did to the working tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// The user committed their own work.
    Own,
    /// HEAD went to another commit, and the files may not have: `git reset`
    /// (`--soft`, `--mixed`), or a tool or a push that moved the branch.
    Reset,
    /// `git reset` to the same commit, which `git stash` runs too.
    ResetSame,
    Rebase,
    /// Git moved HEAD and wrote the files of the new commit.
    Move,
    /// The branch HEAD is on got another name: one entry to no commit, and
    /// one back.
    Rename,
}

/// The steps of `entries`. Every commit made during a rebase is the
/// rebase's: `git commit` concludes a step that stopped on a conflict.
fn steps(entries: &[ReflogEntry]) -> Vec<Step> {
    // A rebase that began before the first entry.
    let mut rebasing = entries
        .iter()
        .find(|e| e.is_rebase())
        .is_some_and(|e| !e.has_step("(start)"));
    entries
        .iter()
        .map(|e| {
            if e.is_rebase() {
                rebasing = !e.ends_rebase();
                Step::Rebase
            } else if rebasing {
                Step::Rebase
            } else if e.is_own_commit() {
                Step::Own
            } else if e.is_reset() && e.old == e.new {
                Step::ResetSame
            } else if e.message.starts_with("Branch: renamed ") {
                Step::Rename
            } else if e.writes_files() {
                Step::Move
            } else {
                Step::Reset
            }
        })
        .collect()
}

/// Replay `entries` (which continue from each other) for one file.
///
/// `here`: whether the file was in the working tree before the first one.
/// `ignored`: git ignores the file, and did through all of them, and no
/// commit holds it, so git never touches it. `holds`: whether a commit has the
/// file, `None` when that is not known. `took`: whether HEAD was at the base
/// of a stash that took the file while it was at this commit.
pub(super) fn replay(
    entries: &[ReflogEntry],
    here: bool,
    ignored: bool,
    holds: impl Fn(&str) -> Option<bool>,
    took: impl Fn(&str) -> bool,
) -> Option<Replay> {
    let mut r = Replay {
        fate: if here { Fate::Here } else { Fate::Git },
        commits: HashSet::new(),
        held: false,
    };
    // Whether a reset may have left the index and the files apart.
    let mut reset = false;
    if entries.first().is_some_and(|e| took(&e.old)) {
        r.fate = Fate::Git;
    }
    for (e, step) in entries.iter().zip(steps(entries)) {
        let (had, has) = (holds(&e.old)?, holds(&e.new)?);
        r.held |= had || has;
        reset |= step == Step::Reset;
        let next = match (step, had, has) {
            // A commit removes the file for the user only when it was here:
            // HEAD can come to hold one that is not, by a reset.
            (Step::Own, true, false) => match r.fate {
                Fate::Here => {
                    r.commits.clear();
                    Fate::User
                }
                Fate::Git => Fate::Git,
                _ => Fate::User,
            },
            (Step::Own, false, true) if r.fate != Fate::Here => {
                if reset {
                    Fate::Git
                } else {
                    Fate::Here
                }
            }
            (Step::Own, ..) | (Step::Rename, ..) => r.fate,

            (Step::Reset, false, true) if r.fate == Fate::User => Fate::Undone,
            (Step::Reset, true, false) => Fate::Git,
            // A file git does not track goes with `reset --hard` when it is
            // staged, and with `stash -u`, whose stash may be dropped since.
            (Step::Reset | Step::ResetSame, false, false) if !ignored => Fate::Git,
            (Step::Reset | Step::ResetSame, ..) => r.fate,

            (Step::Rebase, false, true) => match r.fate {
                Fate::User | Fate::Replayed => Fate::Back,
                _ => Fate::Here,
            },
            (Step::Rebase, true, false) => match r.fate {
                Fate::Back => Fate::Replayed,
                _ => Fate::Git,
            },

            // Written back: whatever the user did before is undone.
            (Step::Move, false, true) => Fate::Here,
            (Step::Move, true, false) => Fate::Git,
            // `checkout -f` drops a file that is staged only.
            (Step::Rebase | Step::Move, false, false)
                if r.fate == Fate::Here && !ignored && e.old != e.new =>
            {
                Fate::Git
            }
            (Step::Rebase | Step::Move, ..) => r.fate,
        };
        r.fate = if took(&e.new) { Fate::Git } else { next };
        match (&r.fate, step) {
            (Fate::Here | Fate::Git, _) => r.commits.clear(),
            // The commit a rebase starts from is someone else's, and a pick
            // that takes the file out is the user's commit again.
            (_, Step::Own) => {
                r.commits.insert(e.new.clone());
            }
            (_, Step::Rebase) if had && !has => {
                r.commits.insert(e.new.clone());
            }
            _ => {}
        }
    }
    Some(r)
}
