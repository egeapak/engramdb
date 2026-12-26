//! `handoff tidy`: which open handoffs look done, and why (plan "Operations",
//! the plugin's tidy skill, D18).
//!
//! A handoff is a **candidate** when at least one signal fires. Age is shown
//! but is never a signal. The signals:
//!
//! - `finished`: Open Task List, In Progress and Pending Items are all
//!   present, no task is `[ ]` or `[~]`, and In Progress and Pending Items
//!   say nothing. A missing section means unknown, never finished.
//! - `merged`: the saved branch is not the base, the saved HEAD is an
//!   ancestor of the base, and the recorded commits since base were above 0
//!   (a branch with no commits of its own is trivially "merged"; an unknown
//!   count gives no signal). Checked before `branch-gone`, so a merged and
//!   deleted branch suggests `merged`.
//! - `branch-gone`: the saved branch is in neither local nor remote refs.
//! - `superseded`: a newer handoff (open or not) was saved on the same
//!   non-base branch and does not continue this one; the agent confirms it
//!   covers the same work.
//! - `superseded-base`: the same, on the base branch or with no branch.
//!
//! `worktree-gone` from the plugin has no counterpart: a handoff is saved
//! into the main checkout's store and records no worktree path.
//!
//! Git signals need the project's checkout; a failed or timed-out git call
//! gives no signal, never a false one. Nothing here writes: [`apply`]
//! closes the handoffs the caller chose, after the D18 step (the caller
//! turns the [`TidyCandidate::learnable`] items into memories first).

use std::path::Path;

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::Serialize;

use super::close::{close, CloseResult};
use super::read::{HandoffSummary, Handoffs};
use super::{git, sections, HandoffStatus};
use crate::storage::MemoryStore;
use crate::types::handoff::close_reason;
use crate::types::{EngramConfig, Memory};

/// The sections whose items tidy offers as memories before a close (D18).
pub const LEARNABLE_SECTIONS: [&str; 3] = [
    "Key Decisions",
    sections::LESSONS_LEARNED,
    "User Preferences",
];

/// At most this many learnable items per handoff, so one long note cannot
/// flood the result.
const MAX_LEARNABLE: usize = 30;

/// One reason a handoff looks done.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Signal {
    /// `finished`, `merged`, `branch-gone`, `superseded` or `superseded-base`.
    pub name: &'static str,
    /// What fired it, in words.
    pub reason: String,
}

/// One item of a learnable section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Learnable {
    pub section: String,
    pub text: String,
}

/// An open handoff with at least one signal.
#[derive(Debug, Clone, Serialize)]
pub struct TidyCandidate {
    pub handoff: HandoffSummary,
    pub signals: Vec<Signal>,
    /// The close reason the first signal suggests.
    pub suggested_reason: &'static str,
    /// Days since it was saved; shown, never a signal.
    pub age_days: i64,
    /// Items of Key Decisions, Lessons Learned and User Preferences, for the
    /// D18 step before the close.
    pub learnable: Vec<Learnable>,
}

/// What `handoff tidy` found.
#[derive(Debug, Clone, Serialize)]
pub struct TidyReport {
    /// How many open handoffs were checked.
    pub checked: usize,
    pub candidates: Vec<TidyCandidate>,
    /// Why the git signals are missing, when they are.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_note: Option<String>,
}

/// The close reason a signal suggests.
fn reason_for(signal: &str) -> &'static str {
    match signal {
        "finished" => close_reason::FINISHED,
        "merged" => close_reason::MERGED,
        "superseded" | "superseded-base" => close_reason::SUPERSEDED,
        _ => close_reason::ABANDONED,
    }
}

/// Find the candidates among the open handoffs of `store`. `checkout` is
/// where git is read (`None` = no git signals).
pub async fn tidy(
    store: &MemoryStore,
    checkout: Option<&Path>,
    now: DateTime<Utc>,
) -> Result<TidyReport> {
    let hs = Handoffs::read(store).await?;
    candidates(&hs, checkout, now).await
}

/// [`tidy`] over handoffs already read.
pub async fn candidates(
    hs: &Handoffs,
    checkout: Option<&Path>,
    now: DateTime<Utc>,
) -> Result<TidyReport> {
    let repo = match checkout {
        Some(dir) => Repo::open(dir).await,
        None => None,
    };
    let git_note = match (checkout, &repo) {
        (None, _) => Some("no checkout here: git signals skipped".to_string()),
        (Some(_), None) => Some("not a git checkout: git signals skipped".to_string()),
        _ => None,
    };
    let open: Vec<&Memory> = hs
        .all
        .iter()
        .filter(|m| hs.status(m) == HandoffStatus::Open)
        .collect();
    let mut out = Vec::new();
    for m in &open {
        let mut signals = Vec::new();
        if let Some(s) = finished(&m.content) {
            signals.push(s);
        }
        let meta = m.handoff.as_ref();
        let branch = meta.and_then(|h| h.branch.as_deref());
        if let Some(repo) = &repo {
            // Merged first: the usual end is "merge the PR, delete the
            // branch", and that work is merged, not abandoned.
            if let Some(s) = repo.merged(m).await {
                signals.push(s);
            }
            // A handoff saved on another device may name a branch that was
            // never pushed or fetched here: absent here proves nothing.
            let here = super::save::device_id();
            let other_device = m
                .handoff
                .as_ref()
                .and_then(|h| h.device.as_deref())
                .is_some_and(|d| here.as_deref() != Some(d));
            if let Some(b) = branch.filter(|_| !other_device) {
                if repo.branch_gone(b).await {
                    signals.push(Signal {
                        name: "branch-gone",
                        reason: format!("branch {b:?} is in no local or remote ref"),
                    });
                }
            }
        }
        if let Some(s) = superseded(hs, m, repo.as_ref().and_then(|r| r.base.as_deref())) {
            signals.push(s);
        }
        if signals.is_empty() {
            continue;
        }
        let saved_at = meta.map_or(m.created_at, |h| h.saved_at);
        out.push(TidyCandidate {
            handoff: hs.summary(m),
            suggested_reason: reason_for(signals[0].name),
            signals,
            age_days: (now - saved_at).num_days().max(0),
            learnable: learnable(&m.content),
        });
    }
    Ok(TidyReport {
        checked: open.len(),
        candidates: out,
        git_note,
    })
}

/// Close each named handoff with its reason (`None` = the reason its first
/// signal suggests, else `finished`). Each close is its own write; one
/// failure does not stop the rest, and comes back as an `Err` in its place.
pub async fn apply(
    store: &MemoryStore,
    config: &EngramConfig,
    checkout: Option<&Path>,
    targets: &[String],
    reason: Option<&str>,
) -> Result<Vec<(String, Result<CloseResult>)>> {
    let report = tidy(store, checkout, Utc::now()).await?;
    let hs = Handoffs::read(store).await?;
    let mut out = Vec::new();
    for t in targets {
        let result = async {
            let m = hs.resolve(t)?;
            let status = hs.status(m);
            if status != HandoffStatus::Open {
                anyhow::bail!(
                    "handoff {:?} is {}; tidy closes only open handoffs",
                    super::read::name_of(m),
                    status.as_str()
                );
            }
            let suggested = report
                .candidates
                .iter()
                .find(|c| c.handoff.id == m.id)
                .map(|c| c.suggested_reason);
            let reason = reason.or(suggested).unwrap_or(close_reason::FINISHED);
            close(store, config, &m.id, reason, false).await
        }
        .await;
        out.push((t.clone(), result));
    }
    Ok(out)
}

/// The `finished` signal.
fn finished(content: &str) -> Option<Signal> {
    let parsed = sections::parse(content);
    let tasks = sections::find(&parsed, sections::OPEN_TASKS)?;
    let in_progress = sections::find(&parsed, "In Progress")?;
    let pending = sections::find(&parsed, sections::PENDING_ITEMS)?;
    if sections::open_task_count(content) > 0
        || !sections::is_blank(in_progress)
        || !sections::is_blank(pending)
    {
        return None;
    }
    let done = tasks
        .lines()
        .filter(|l| {
            let l = l.trim().trim_start_matches(['-', '*']).trim_start();
            l.starts_with("[x]") || l.starts_with("[X]")
        })
        .count();
    Some(Signal {
        name: "finished",
        reason: format!("{done} task(s) done, none open; In Progress and Pending Items are empty"),
    })
}

/// The `superseded` / `superseded-base` signal: a newer handoff on the same
/// branch that does not already continue `m` (a successor makes `m`
/// continued, so it would not be open here).
fn superseded(hs: &Handoffs, m: &Memory, base: Option<&str>) -> Option<Signal> {
    let branch = m.handoff.as_ref().and_then(|h| h.branch.as_deref());
    let newer: Vec<&str> = hs
        .all
        .iter()
        .filter(|o| o.id != m.id && o.created_at > m.created_at)
        .filter(|o| o.handoff.as_ref().and_then(|h| h.branch.as_deref()) == branch)
        // Only a handoff someone chose to write, that is still open and has
        // the same visibility, says the work moved on: an automatic draft
        // names no predecessors by design, and a closed one or another
        // person's shared one is about other work.
        .filter(|o| {
            o.visibility == m.visibility
                && hs.status(o) == HandoffStatus::Open
                && o.handoff
                    .as_ref()
                    .is_none_or(|h| h.origin != crate::types::HandoffMeta::ORIGIN_AUTO)
        })
        .map(super::read::name_of)
        .collect();
    if newer.is_empty() {
        return None;
    }
    let on_base = branch.is_none() || branch == base;
    let names = newer
        .iter()
        .take(3)
        .map(|n| format!("{n:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(if on_base {
        Signal {
            name: "superseded-base",
            reason: format!(
                "newer handoff(s) on the same base branch or with no branch: {names}; confirm the topic matches"
            ),
        }
    } else {
        Signal {
            name: "superseded",
            reason: format!(
                "newer handoff(s) on the same branch: {names}; confirm they continue the same work"
            ),
        }
    })
}

/// The items of the learnable sections: one per list item or paragraph.
fn learnable(content: &str) -> Vec<Learnable> {
    let parsed = sections::parse(content);
    let mut out = Vec::new();
    for name in LEARNABLE_SECTIONS {
        let Some(body) = sections::find(&parsed, name) else {
            continue;
        };
        if sections::is_blank(body) {
            continue;
        }
        for item in items(body) {
            if out.len() == MAX_LEARNABLE {
                return out;
            }
            out.push(Learnable {
                section: name.to_string(),
                text: item,
            });
        }
    }
    out
}

/// Split a section body into items: a top-level list item with its
/// continuation lines, else a paragraph.
fn items(body: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let t = cur.trim();
        if !t.is_empty() && !sections::is_blank(t) {
            out.push(t.to_string());
        }
        cur.clear();
    };
    for line in body.lines() {
        let is_item = line.starts_with("- ") || line.starts_with("* ") || numbered(line);
        if line.trim().is_empty() || is_item {
            flush(&mut cur, &mut out);
        }
        if is_item {
            cur.push_str(line[line.find(' ').map_or(0, |i| i + 1)..].trim());
        } else if !line.trim().is_empty() {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(line.trim());
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn numbered(line: &str) -> bool {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && line[digits..].starts_with(". ")
}

/// A checkout's git, for the signals.
struct Repo<'a> {
    dir: &'a Path,
    /// The base branch's ref: the remote default, else `main`, `master`,
    /// `develop` or `dev`.
    base: Option<String>,
    base_ref: Option<String>,
}

impl<'a> Repo<'a> {
    async fn open(dir: &'a Path) -> Option<Repo<'a>> {
        git::git(dir, &["rev-parse", "--git-dir"]).await?;
        let (base, base_ref) = match git::base_branch(dir, None).await {
            Some((name, r)) => (Some(name), Some(r)),
            None => {
                let mut found = (None, None);
                for b in ["develop", "dev"] {
                    if local_ref(dir, b).await {
                        found = (Some(b.to_string()), Some(format!("refs/heads/{b}")));
                        break;
                    }
                }
                found
            }
        };
        Some(Repo {
            dir,
            base,
            base_ref,
        })
    }

    /// Whether `branch` is in neither `refs/heads` nor any remote. `false`
    /// when git fails or the name is not a plain ref name.
    async fn branch_gone(&self, branch: &str) -> bool {
        if !plain_ref_name(branch) {
            return false;
        }
        let heads = format!("refs/heads/{branch}");
        let remotes = format!("refs/remotes/*/{branch}");
        match git::git(
            self.dir,
            &["for-each-ref", "--format=%(refname)", &heads, &remotes],
        )
        .await
        {
            // A branch with no commit yet has no ref; HEAD names it.
            Some(out) if out.trim().is_empty() => {
                git::current_branch(self.dir).await.as_deref() != Some(branch)
            }
            _ => false,
        }
    }

    /// The `merged` signal for `m`.
    async fn merged(&self, m: &Memory) -> Option<Signal> {
        let meta = m.handoff.as_ref()?;
        let branch = meta.branch.as_deref()?;
        let head = meta.head.as_deref().filter(|h| is_sha(h))?;
        // A saved base counts only when it is one existing local branch;
        // else the repository's.
        let (base, base_ref) = match meta.base_branch.as_deref() {
            Some(b) if plain_ref_name(b) && local_ref(self.dir, b).await => {
                (b.to_string(), format!("refs/heads/{b}"))
            }
            _ => (self.base.clone()?, self.base_ref.clone()?),
        };
        // An unknown count is not enough: a branch saved before its first
        // commit has HEAD at the base's tip, trivially "merged".
        if base == branch || !matches!(meta.commits_since_base, Some(n) if n > 0) {
            return None;
        }
        git::git(self.dir, &["merge-base", "--is-ancestor", head, &base_ref]).await?;
        Some(Signal {
            name: "merged",
            reason: format!("the saved HEAD {} is in {base}", sections::short_sha(head)),
        })
    }
}

async fn local_ref(dir: &Path, branch: &str) -> bool {
    let r = format!("refs/heads/{branch}");
    git::git(dir, &["show-ref", "--verify", "--quiet", &r])
        .await
        .is_some()
}

/// A branch name safe to put in a ref pattern: no leading `-`, no glob or
/// space, no `..`.
fn plain_ref_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && !s.contains("..")
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '_' | '.'))
}

fn is_sha(s: &str) -> bool {
    (7..=64).contains(&s.len()) && s.chars().all(|c| c.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DONE: &str = "## What Was Worked On\nx\n\n## Open Task List\n- [x] a\n- [x] b\n\n## In Progress\nNone\n\n## Pending Items\n- None\n";

    #[test]
    fn finished_needs_every_section_and_no_open_work() {
        assert!(finished(DONE).is_some());
        assert!(finished(&DONE.replace("- [x] b", "- [ ] b")).is_none());
        assert!(
            finished(&DONE.replace("## In Progress\nNone", "## In Progress\nstep 3")).is_none()
        );
        // A missing section is unknown, never finished.
        assert!(finished(&DONE.replace("## Pending Items\n- None\n", "")).is_none());
    }

    #[test]
    fn learnable_items_come_from_the_three_sections() {
        let content = "## Key Decisions\n- Use X\n  because Y\n- Keep Z\n\n## Lessons Learned\nNone\n\n## User Preferences\nShort replies.\n\n## Notes\n- not this\n";
        let items = learnable(content);
        let texts: Vec<&str> = items.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["Use X because Y", "Keep Z", "Short replies."]);
        assert_eq!(items[2].section, "User Preferences");
    }

    #[test]
    fn ref_names_are_checked() {
        assert!(plain_ref_name("feat/parser-2"));
        assert!(!plain_ref_name("-x"));
        assert!(!plain_ref_name("a..b"));
        assert!(!plain_ref_name("a*"));
        assert!(!plain_ref_name("N/A -- not a git repository"));
    }
}
