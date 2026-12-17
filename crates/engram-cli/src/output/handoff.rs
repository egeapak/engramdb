//! Rendering of `engramdb handoff` results.
//!
//! Every string here comes from a memory file, which another program or a
//! model may have written, so it is sanitized before it reaches a terminal.

use std::collections::{HashMap, HashSet};

use engramdb::ops::handoff::{
    CloseResult, HandoffSummary, ImportReport, LoadResult, ProjectHandoffs, SaveResult, TidyReport,
};
use engramdb::ops::harvest::defang_memory_text;
use engramdb::storage::transcripts::sanitize_one_line;
use owo_colors::{OwoColorize, Stream};

use super::{outln, short_id, OutputFormatter};

impl OutputFormatter {
    fn handoff_name(&self, name: &str) -> String {
        let name = sanitize_one_line(name);
        if self.styled() {
            name.if_supports_color(Stream::Stdout, |t| t.cyan())
                .to_string()
        } else {
            name.to_string()
        }
    }

    /// `name (id)`, as every handoff line starts.
    fn handoff_label(&self, h: &HandoffSummary) -> String {
        format!("{} ({})", self.handoff_name(&h.name), short_id(&h.id))
    }

    fn handoff_line(&self, h: &HandoffSummary) -> String {
        let mut line = format!(
            "{}  {}  {}",
            self.handoff_label(h),
            h.status,
            h.saved_at.format("%Y-%m-%d %H:%M")
        );
        if let Some(b) = &h.branch {
            line.push_str(&format!("  [{}]", sanitize_one_line(b)));
        }
        if h.open_tasks > 0 {
            line.push_str(&format!("  {} open task(s)", h.open_tasks));
        }
        line.push_str(&format!("  {}", sanitize_one_line(&h.title)));
        line
    }

    fn print_json<T: serde::Serialize>(&self, value: &T) {
        outln!(self, "{}", serde_json::to_string_pretty(value).unwrap());
    }

    /// `handoff save`.
    pub fn print_handoff_saved(&self, r: &SaveResult) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(r);
        } else {
            self.print_success(&format!(
                "Saved handoff {} ({}): {}",
                sanitize_one_line(&r.name),
                short_id(&r.id),
                sanitize_one_line(&r.title)
            ));
            if r.continues.is_empty() {
                outln!(self, "  Continues: nothing");
            } else {
                let names: Vec<String> =
                    r.continues.iter().map(|h| self.handoff_label(h)).collect();
                outln!(self, "  Continues: {}", names.join(", "));
            }
            if !r.other_open.is_empty() {
                outln!(self, "  Also open on this branch:");
                for h in &r.other_open {
                    outln!(self, "    {}", self.handoff_line(h));
                }
            }
            if !r.learned.is_empty() {
                let ids: Vec<&str> = r.learned.iter().map(|id| short_id(id)).collect();
                outln!(
                    self,
                    "  Learned: {} memor(ies) saved ({})",
                    r.learned.len(),
                    ids.join(", ")
                );
            }
            if let Some(sync) = &r.sync {
                outln!(self, "  Sync: {}", sanitize_one_line(sync));
            }
        }
        // A warning can quote a heading or a name from a file.
        for w in &r.warnings {
            self.print_warning(&sanitize_one_line(w));
        }
    }

    /// `handoff load`.
    pub fn print_handoff_loaded(&self, r: &LoadResult) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(r);
            return;
        }
        let branch = r
            .branch
            .as_deref()
            .map(|b| sanitize_one_line(b).into_owned())
            .unwrap_or_else(|| "(no branch)".to_string());
        if let Some(sync) = &r.sync {
            outln!(self, "Sync: {}", sanitize_one_line(sync));
        }
        if !r.candidates.is_empty() {
            outln!(
                self,
                "{} handoffs match; load one by name or id:",
                r.candidates.len()
            );
            for h in &r.candidates {
                outln!(self, "  {}", self.handoff_line(h));
            }
            return;
        }
        let Some(h) = &r.loaded else {
            outln!(self, "No open handoff in this project.");
            return;
        };
        // Agents read this too (`/engram:resume` falls back to the CLI), and
        // a shared handoff's text is whoever committed it: marked and
        // defanged like every MCP memory read.
        outln!(self, "{}", engramdb::ops::harvest::MEMORY_TRUST_HEADER);
        outln!(self, "Handoff {}", self.handoff_line(&h.summary));
        if r.fallback {
            outln!(
                self,
                "No open handoff on {branch}; this is the project's newest open one."
            );
        }
        if !h.drift.is_empty() {
            outln!(self, "Since the save:");
            for d in &h.drift {
                outln!(self, "  - {}", sanitize_one_line(d));
            }
        }
        outln!(self);
        outln!(self, "{}", defang_memory_text(&h.content));
        for a in &h.ancestry {
            outln!(self);
            outln!(
                self,
                "## From {} ({}): {}",
                sanitize_one_line(&a.name),
                short_id(&a.id),
                sanitize_one_line(&a.title)
            );
            if let Some(p) = &a.pending_items {
                outln!(self, "### Pending Items\n{}", defang_memory_text(p));
            }
            if let Some(l) = &a.lessons_learned {
                outln!(self, "### Lessons Learned\n{}", defang_memory_text(l));
            }
        }
    }

    /// `handoff list`; with `tree`, each handoff under the one it continues.
    pub fn print_handoff_list(&self, handoffs: &[HandoffSummary], tree: bool) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(&serde_json::json!({ "handoffs": handoffs }));
            return;
        }
        if handoffs.is_empty() {
            outln!(self, "No handoffs.");
            return;
        }
        if !tree {
            for h in handoffs {
                outln!(self, "{}", self.handoff_line(h));
            }
            return;
        }
        // Oldest first, so a chain reads downwards.
        let mut ordered: Vec<&HandoffSummary> = handoffs.iter().collect();
        ordered.sort_by(|a, b| a.saved_at.cmp(&b.saved_at).then(a.id.cmp(&b.id)));
        let listed: HashSet<&str> = ordered.iter().map(|h| h.id.as_str()).collect();
        let by_id: HashMap<&str, &HandoffSummary> =
            ordered.iter().map(|h| (h.id.as_str(), *h)).collect();
        let mut shown: HashSet<&str> = HashSet::new();
        let roots: Vec<&HandoffSummary> = ordered
            .iter()
            .copied()
            .filter(|h| !h.predecessors.iter().any(|p| listed.contains(p.as_str())))
            .collect();
        let mut stack: Vec<(&HandoffSummary, usize)> =
            roots.into_iter().rev().map(|h| (h, 0)).collect();
        // A hand-edited cycle has no root: once the roots are done, the
        // oldest handoff not yet shown starts a tree of its own.
        let mut rest = ordered.iter().copied();
        while let Some((h, depth)) = stack.pop().or_else(|| {
            rest.find(|h| !shown.contains(h.id.as_str()))
                .map(|h| (h, 0))
        }) {
            let indent = "  ".repeat(depth);
            if !shown.insert(h.id.as_str()) {
                outln!(self, "{indent}└ {} (shown above)", self.handoff_label(h));
                continue;
            }
            let mark = if depth == 0 { "" } else { "└ " };
            outln!(self, "{indent}{mark}{}", self.handoff_line(h));
            let mut children: Vec<&HandoffSummary> = ordered
                .iter()
                .copied()
                .filter(|c| c.predecessors.iter().any(|p| p == &h.id))
                .collect();
            children.retain(|c| by_id.contains_key(c.id.as_str()));
            for c in children.into_iter().rev() {
                stack.push((c, depth + 1));
            }
        }
    }

    /// `handoff close` and `handoff reopen`.
    pub fn print_handoff_closed(&self, r: &CloseResult, reopen: bool) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(r);
            return;
        }
        let label = format!(
            "{} ({})",
            sanitize_one_line(&r.handoff.name),
            short_id(&r.handoff.id)
        );
        match (reopen, r.changed) {
            (false, true) => self.print_success(&format!(
                "Closed handoff {label} ({}).",
                r.handoff.closed_reason.as_deref().unwrap_or("finished")
            )),
            (false, false) => self.print_message(&format!("Handoff {label} was already closed.")),
            (true, true) => self.print_success(&format!(
                "Reopened handoff {label}; it is {} now.",
                r.handoff.status
            )),
            (true, false) => self.print_message(&format!("Handoff {label} was not closed.")),
        }
        if let Some((task, demoted)) = &r.task_completed {
            outln!(
                self,
                "  Task '{}' complete: {demoted} memor(ies) demoted.",
                sanitize_one_line(task)
            );
        }
        for w in &r.warnings {
            self.print_warning(&sanitize_one_line(w));
        }
    }
    /// `handoff list --all-projects`.
    pub fn print_handoff_projects(&self, projects: &[ProjectHandoffs]) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(&serde_json::json!({ "projects": projects }));
            return;
        }
        if projects.is_empty() {
            outln!(self, "No handoffs in any registered project.");
            return;
        }
        for (i, p) in projects.iter().enumerate() {
            if i > 0 {
                outln!(self);
            }
            outln!(
                self,
                "{} ({})",
                sanitize_one_line(&p.path.display().to_string()),
                short_id(&p.project_id)
            );
            if let Some(e) = &p.error {
                outln!(self, "  cannot read: {}", sanitize_one_line(e));
                continue;
            }
            for h in &p.handoffs {
                let mut line = format!("  {}", self.handoff_line(&h.summary));
                if !h.flags.is_empty() {
                    line.push_str(&format!("  ({})", h.flags.join(", ")));
                }
                outln!(self, "{line}");
            }
        }
    }

    /// `handoff tidy` without `--apply`.
    pub fn print_handoff_tidy(&self, r: &TidyReport) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(r);
            return;
        }
        if let Some(note) = &r.git_note {
            self.print_message(&format!("Note: {note}."));
        }
        if r.candidates.is_empty() {
            outln!(self, "No open handoff looks done ({} checked).", r.checked);
            return;
        }
        outln!(
            self,
            "{} of {} open handoff(s) look done:",
            r.candidates.len(),
            r.checked
        );
        for c in &r.candidates {
            outln!(self);
            outln!(
                self,
                "{}  {} day(s) old  suggested: {}",
                self.handoff_line(&c.handoff),
                c.age_days,
                c.suggested_reason
            );
            for s in &c.signals {
                outln!(self, "  - {}: {}", s.name, sanitize_one_line(&s.reason));
            }
            if !c.learnable.is_empty() {
                outln!(self, "  Worth keeping as memories before the close?");
                for l in &c.learnable {
                    outln!(
                        self,
                        "    [{}] {}",
                        sanitize_one_line(&l.section),
                        sanitize_one_line(&l.text)
                    );
                }
            }
        }
        outln!(self);
        outln!(
            self,
            "Close the ones you choose with `engramdb handoff tidy --apply <name>...`."
        );
    }

    /// `handoff import`.
    pub fn print_handoff_import(&self, r: &ImportReport) {
        if self.silent {
            return;
        }
        if self.is_json() {
            self.print_json(r);
            return;
        }
        let verb = if r.dry_run {
            "Would import"
        } else {
            "Imported"
        };
        for f in &r.imported {
            let id = if f.id.is_empty() {
                String::new()
            } else {
                format!(" ({})", short_id(&f.id))
            };
            outln!(
                self,
                "{verb} {}{id}{}  from {}",
                self.handoff_name(&f.name),
                if f.closed { " closed" } else { "" },
                sanitize_one_line(&f.path.display().to_string())
            );
        }
        for f in &r.skipped {
            self.print_warning(&format!(
                "skipped {}: {}",
                sanitize_one_line(&f.path.display().to_string()),
                sanitize_one_line(&f.reason)
            ));
        }
        for w in &r.warnings {
            self.print_warning(&sanitize_one_line(w));
        }
        let summary = format!(
            "{} handoff(s) {}, {} already imported, {} skipped.",
            r.imported.len(),
            if r.dry_run { "to import" } else { "imported" },
            r.already,
            r.skipped.len()
        );
        if r.imported.is_empty() {
            self.print_message(&summary);
        } else {
            self.print_success(&summary);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::OutputFormat;
    use chrono::TimeZone as _;
    use engramdb::ops::handoff::{
        Ancestor, DiscoveredHandoff, ImportedFile, Learnable, LoadedHandoff, Signal, SkippedFile,
        TidyCandidate,
    };

    fn snap_formats(case: &str, body: impl Fn(&OutputFormatter)) {
        for (format, suffix) in [
            (OutputFormat::Pretty, "pretty"),
            (OutputFormat::Json, "json"),
            (OutputFormat::Plain, "plain"),
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            body(&formatter);
            insta::with_settings!({snapshot_path => "../../tests/snapshots/renderer"}, {
                insta::assert_snapshot!(format!("{case}__{suffix}"), cap.transcript());
            });
        }
    }

    fn summary(n: u8, name: &str, preds: &[&HandoffSummary]) -> HandoffSummary {
        HandoffSummary {
            id: format!("0190000{n}-0000-7000-8000-000000000000"),
            name: name.into(),
            title: format!("Work item {n}"),
            status: "open",
            branch: Some("feat/parser".into()),
            saved_at: chrono::Utc
                .with_ymd_and_hms(2026, 12, n.into(), 10, 0, 0)
                .unwrap(),
            origin: Some("agent".into()),
            session_id: Some("s1".into()),
            device: None,
            task: None,
            open_tasks: n.into(),
            predecessors: preds.iter().map(|p| p.id.clone()).collect(),
            successors: vec![],
            closed_at: None,
            closed_reason: None,
            visibility: "personal",
        }
    }

    fn chain() -> Vec<HandoffSummary> {
        let a = summary(1, "fuzzy-sleeping-peach", &[]);
        let b = summary(2, "brave-diving-otter", &[&a]);
        let c = summary(3, "calm-reading-fern", &[&a]);
        let d = summary(4, "tidy-mapping-owl", &[&b, &c]);
        let mut a = a;
        a.status = "continued";
        vec![d, c, b, a]
    }

    #[test]
    fn handoff_list_renders() {
        snap_formats("handoff_list", |f| f.print_handoff_list(&chain(), false));
    }

    /// A handoff with two predecessors is drawn once and named again under
    /// its second predecessor.
    #[test]
    fn handoff_tree_renders() {
        let (f, cap) = OutputFormatter::capturing(OutputFormat::Plain);
        f.print_handoff_list(&chain(), true);
        insta::with_settings!({snapshot_path => "../../tests/snapshots/renderer"}, {
            insta::assert_snapshot!("handoff_tree__plain", cap.transcript());
        });
    }

    /// A hand-edited cycle has no root; every handoff is still printed.
    #[test]
    fn handoff_tree_prints_a_cycle() {
        let mut list = chain();
        let first = list[0].id.clone();
        let last = list.len() - 1;
        list[last].predecessors = vec![first];
        let (f, cap) = OutputFormatter::capturing(OutputFormat::Plain);
        f.print_handoff_list(&list, true);
        let out = cap.transcript();
        for h in &list {
            assert!(out.contains(&h.name), "{} missing from\n{out}", h.name);
        }
    }

    #[test]
    fn handoff_load_renders() {
        let list = chain();
        let result = LoadResult {
            branch: Some("main".into()),
            loaded: Some(LoadedHandoff {
                summary: list[0].clone(),
                content: "## What Was Worked On\nWork item 4\n\n## Current State\n- Branch: feat/parser\n- Saved at: 2026-12-04 10:00 UTC".into(),
                drift: vec!["saved on branch feat/parser; this checkout is on main".into()],
                ancestry: vec![Ancestor {
                    id: list[1].id.clone(),
                    name: list[1].name.clone(),
                    title: list[1].title.clone(),
                    pending_items: Some("- write the docs".into()),
                    lessons_learned: None,
                }],
                recorded: true,
            }),
            candidates: vec![],
            fallback: true,
            sync: None,
        };
        snap_formats("handoff_load", |f| f.print_handoff_loaded(&result));
        let several = LoadResult {
            branch: Some("feat/parser".into()),
            loaded: None,
            candidates: list[..2].to_vec(),
            fallback: false,
            sync: None,
        };
        snap_formats("handoff_load_choose", |f| f.print_handoff_loaded(&several));
    }

    #[test]
    fn handoff_projects_render() {
        let list = chain();
        let projects = vec![
            ProjectHandoffs {
                project_id: "0123456789abcdef".into(),
                path: "/work/parser".into(),
                handoffs: vec![
                    DiscoveredHandoff {
                        summary: list[0].clone(),
                        flags: vec!["stale", "merged"],
                        age_days: 40,
                    },
                    DiscoveredHandoff {
                        summary: list[3].clone(),
                        flags: vec![],
                        age_days: 43,
                    },
                ],
                error: None,
            },
            ProjectHandoffs {
                project_id: "fedcba9876543210".into(),
                path: "/work/broken".into(),
                handoffs: vec![],
                error: Some("schema behind".into()),
            },
        ];
        snap_formats("handoff_projects", |f| f.print_handoff_projects(&projects));
    }

    #[test]
    fn handoff_tidy_renders() {
        let list = chain();
        let report = TidyReport {
            checked: 3,
            candidates: vec![TidyCandidate {
                handoff: list[1].clone(),
                signals: vec![Signal {
                    name: "merged",
                    reason: "the saved HEAD 0123456 is in main".into(),
                }],
                suggested_reason: "merged",
                age_days: 14,
                learnable: vec![Learnable {
                    section: "Key Decisions".into(),
                    text: "Keep the parser small".into(),
                }],
            }],
            git_note: None,
        };
        snap_formats("handoff_tidy", |f| f.print_handoff_tidy(&report));
    }

    #[test]
    fn handoff_import_renders() {
        let report = ImportReport {
            imported: vec![
                ImportedFile {
                    path: "/work/.claude/handoffs/fuzzy-sleeping-peach.md".into(),
                    id: "01900001-0000-7000-8000-000000000000".into(),
                    name: "fuzzy-sleeping-peach".into(),
                    closed: false,
                },
                ImportedFile {
                    path: "/work/.claude/handoffs/archive/old.md".into(),
                    id: "01900002-0000-7000-8000-000000000000".into(),
                    name: "brave-diving-otter".into(),
                    closed: true,
                },
            ],
            already: 1,
            skipped: vec![SkippedFile {
                path: "/work/.claude/handoffs/link.md".into(),
                reason: "not a plain file (a symlink is not followed)".into(),
            }],
            warnings: vec![],
            dry_run: false,
        };
        snap_formats("handoff_import", |f| f.print_handoff_import(&report));
    }
}
