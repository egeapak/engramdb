//! The `##` sections of a handoff's content (plan D2).
//!
//! The parser is lenient: text before the first heading is a preamble, a
//! heading that `[handoff] sections` does not name is kept as it is, and a
//! missing section means "unknown", never "none". A `##` line inside a
//! fenced code block is not a heading.

use anyhow::Result;

use crate::types::{HandoffConfig, HandoffMeta};

/// The section that is rendered from [`HandoffMeta`], never stored as text.
pub const CURRENT_STATE: &str = "Current State";
/// The section whose first line is the default title.
pub const WORKED_ON: &str = "What Was Worked On";
/// The section whose file paths the drift report checks.
pub const IMPORTANT_FILES: &str = "Important Files";
/// The section that lists the open tasks.
pub const OPEN_TASKS: &str = "Open Task List";
/// The parts of an ancestor that `load --ancestry` adds.
pub const PENDING_ITEMS: &str = "Pending Items";
/// See [`PENDING_ITEMS`].
pub const LESSONS_LEARNED: &str = "Lessons Learned";

/// One section: its heading (empty for the preamble) and its body, without
/// the heading line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section<'a> {
    pub heading: &'a str,
    pub body: &'a str,
}

/// Split `content` at its `##` headings. A `###` or deeper heading belongs to
/// the section above it.
pub fn parse(content: &str) -> Vec<Section<'_>> {
    let mut out = Vec::new();
    let mut heading = "";
    let mut start = 0;
    // The open fence: its character and length. As in CommonMark, it
    // closes on a run of the same character at least as long, with nothing
    // after it, so a four-backtick block can hold a three-backtick line.
    let mut fence: Option<(u8, usize)> = None;
    let mut offset = 0;
    for line in content.split_inclusive('\n') {
        let text = line.trim_end_matches(['\n', '\r']);
        let trimmed = text.trim_start();
        let run = |c: u8| trimmed.bytes().take_while(|&b| b == c).count();
        if let Some((c, len)) = fence {
            if run(c) >= len && trimmed[run(c)..].trim().is_empty() {
                fence = None;
            }
        } else if let Some(c) = b"`~".iter().copied().find(|&c| run(c) >= 3) {
            fence = Some((c, run(c)));
        } else if let Some(rest) = text.strip_prefix("## ") {
            push(&mut out, heading, &content[start..offset]);
            heading = rest.trim();
            start = offset + line.len();
        }
        offset += line.len();
    }
    push(&mut out, heading, &content[start..]);
    out
}

fn push<'a>(out: &mut Vec<Section<'a>>, heading: &'a str, body: &'a str) {
    let body = body.trim_matches(|c| c == '\n' || c == '\r');
    if heading.is_empty() && body.trim().is_empty() {
        return;
    }
    out.push(Section { heading, body });
}

/// The body of the section called `name` (case ignored), if the content has
/// it. The first one wins when a heading repeats.
pub fn find<'a>(sections: &[Section<'a>], name: &str) -> Option<&'a str> {
    sections
        .iter()
        .find(|s| s.heading.eq_ignore_ascii_case(name))
        .map(|s| s.body)
}

/// Whether a body says nothing: blank, or only "none", "n/a" or "-" lines.
pub fn is_blank(body: &str) -> bool {
    body.lines().all(|l| {
        let l = l.trim().trim_start_matches(['-', '*']).trim();
        l.is_empty() || l.eq_ignore_ascii_case("none") || l.eq_ignore_ascii_case("n/a")
    })
}

/// `content` without its Current State section: those values are the
/// structured fields, rendered on output by [`with_current_state`].
pub fn strip_current_state(content: &str) -> String {
    let sections = parse(content);
    if find(&sections, CURRENT_STATE).is_none() {
        return content.trim().to_string();
    }
    render(
        sections
            .iter()
            .filter(|s| !s.heading.eq_ignore_ascii_case(CURRENT_STATE)),
    )
}

fn render<'a>(sections: impl Iterator<Item = &'a Section<'a>>) -> String {
    let mut out = String::new();
    for s in sections {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        if !s.heading.is_empty() {
            out.push_str("## ");
            out.push_str(s.heading);
            if !s.body.is_empty() {
                out.push('\n');
            }
        }
        out.push_str(s.body);
    }
    out
}

/// The Current State section's body, from the saved fields.
pub fn current_state(meta: &HandoffMeta) -> String {
    let mut lines = Vec::new();
    let unknown = "unknown";
    lines.push(format!(
        "- Branch: {}",
        meta.branch.as_deref().unwrap_or(unknown)
    ));
    if let Some(base) = &meta.base_branch {
        lines.push(format!("- Base branch: {base}"));
    }
    if let Some(head) = &meta.head {
        lines.push(format!("- HEAD: {}", short_sha(head)));
    }
    if let Some(status) = &meta.status {
        lines.push(format!("- Status: {status}"));
    }
    if let Some(n) = meta.commits_since_base {
        lines.push(format!("- Commits since base: {n}"));
    }
    lines.push(format!(
        "- Saved at: {}",
        meta.saved_at.format("%Y-%m-%d %H:%M UTC")
    ));
    lines.join("\n")
}

/// The first 12 characters of a commit id.
pub fn short_sha(sha: &str) -> &str {
    sha.get(..12).unwrap_or(sha)
}

/// `content` with the Current State section rendered from `meta`, at the
/// place `sections` gives it (after In Progress in the default list), or
/// last when the list does not name it.
pub fn with_current_state(content: &str, meta: &HandoffMeta, sections: &[String]) -> String {
    let state = current_state(meta);
    let parsed = parse(content);
    let state_section = Section {
        heading: CURRENT_STATE,
        body: &state,
    };
    let Some(pos) = sections
        .iter()
        .position(|s| s.eq_ignore_ascii_case(CURRENT_STATE))
    else {
        return render(parsed.iter().chain(std::iter::once(&state_section)));
    };
    // Insert before the first section that the configured list puts after
    // Current State; unknown headings keep their place.
    let after: Vec<&String> = sections[pos + 1..].iter().collect();
    let at = parsed
        .iter()
        .position(|s| after.iter().any(|a| a.eq_ignore_ascii_case(s.heading)))
        .unwrap_or(parsed.len());
    let mut all: Vec<&Section> = parsed.iter().collect();
    all.insert(at, &state_section);
    render(all.into_iter())
}

/// A title from the first line of What Was Worked On (or of the content),
/// at most 100 characters, without list or heading marks.
pub fn default_title(content: &str) -> Option<String> {
    let sections = parse(content);
    let body = find(&sections, WORKED_ON).unwrap_or(content);
    body.lines()
        .map(|l| {
            l.trim()
                .trim_start_matches(['-', '*', '#', '>'])
                .trim()
                .trim_start_matches("[x]")
                .trim_start_matches("[ ]")
                .trim()
        })
        .find(|l| !l.is_empty() && !l.starts_with("```"))
        .map(|l| truncate_chars(l, 100))
}

/// `s` cut to `max` characters, with an ellipsis when cut.
pub fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out = out.trim_end().to_string();
    out.push('…');
    out
}

/// Open items of the Open Task List: `[ ]` and `[~]` lines.
pub fn open_task_count(content: &str) -> usize {
    let sections = parse(content);
    find(&sections, OPEN_TASKS).map_or(0, |body| {
        body.lines()
            .filter(|l| {
                let l = l.trim().trim_start_matches(['-', '*']).trim_start();
                l.starts_with("[ ]") || l.starts_with("[~]")
            })
            .count()
    })
}

/// Paths named in the Important Files section: a backticked span or a list
/// item's first word that looks like a relative path. URLs, absolute paths
/// and words with spaces are left out.
pub fn important_files(content: &str) -> Vec<String> {
    let sections = parse(content);
    let Some(body) = find(&sections, IMPORTANT_FILES) else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    for line in body.lines() {
        let item = line.trim().trim_start_matches(['-', '*']).trim();
        let mut candidates: Vec<&str> = Vec::new();
        let mut rest = item;
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            candidates.push(&after[..close]);
            rest = &after[close + 1..];
        }
        if candidates.is_empty() {
            if let Some(first) = item.split_whitespace().next() {
                candidates.push(first.trim_end_matches([':', ',']));
            }
        }
        for c in candidates {
            let c = c.trim();
            // `path:line` names a line in a file.
            let c = match c.rsplit_once(':') {
                Some((p, n)) if !p.is_empty() && n.chars().all(|d| d.is_ascii_digit()) => p,
                _ => c,
            };
            let pathlike = !c.is_empty()
                && !c.contains(char::is_whitespace)
                && !c.contains("://")
                && !c.starts_with('/')
                && !c.starts_with('~')
                && !c.contains("..")
                && (c.contains('/') || c.contains('.'));
            if pathlike && !out.iter().any(|o| o == c) {
                out.push(c.to_string());
            }
        }
    }
    out
}

/// What a save checks in the content: every required section is there and
/// says something (an error), and the line limits (over `max_lines` an
/// error, over `soft_max_lines` a warning, returned).
pub fn check(content: &str, cfg: &HandoffConfig) -> Result<Vec<String>> {
    let sections = parse(content);
    let missing: Vec<&str> = cfg
        .required
        .iter()
        .filter(|r| find(&sections, r).is_none_or(is_blank))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        anyhow::bail!(
            "a handoff must fill these sections: {}. Write each as a `## <name>` heading followed by its text",
            missing.join(", ")
        );
    }
    let lines = content.lines().count();
    if lines > cfg.max_lines {
        anyhow::bail!(
            "the handoff has {lines} lines; the limit is {} ([handoff] max_lines). Cut Notes and Context & Snippets first",
            cfg.max_lines
        );
    }
    let mut warnings = Vec::new();
    if lines > cfg.soft_max_lines {
        warnings.push(format!(
            "the handoff has {lines} lines; aim for at most {} ([handoff] soft_max_lines)",
            cfg.soft_max_lines
        ));
    }
    let unknown: Vec<&str> = sections
        .iter()
        .filter(|s| {
            !s.heading.is_empty()
                && !cfg
                    .sections
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(s.heading))
        })
        .map(|s| s.heading)
        .collect();
    if !unknown.is_empty() {
        warnings.push(format!(
            "sections not in [handoff] sections are kept as written: {}",
            unknown.join(", ")
        ));
    }
    Ok(warnings)
}

/// An empty handoff with every configured section, for an editor.
pub fn template(cfg: &HandoffConfig) -> String {
    cfg.sections
        .iter()
        .filter(|s| !s.eq_ignore_ascii_case(CURRENT_STATE))
        .map(|s| format!("## {s}\n"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
Intro line.

## What Was Worked On
- Built the parser
More text.

## Open Task List
- [x] done
- [~] half
- [ ] todo

```md
## Not a heading
```

## Current State
- Branch: old

## Important Files
- `src/a.rs:12` - parser
- crates/b/lib.rs: the lib
- https://example.com/x.rs
- plain words here
";

    #[test]
    fn sections_split_at_level_two_headings_outside_fences() {
        let s = parse(SAMPLE);
        let headings: Vec<&str> = s.iter().map(|s| s.heading).collect();
        assert_eq!(
            headings,
            ["", WORKED_ON, OPEN_TASKS, CURRENT_STATE, IMPORTANT_FILES]
        );
        assert!(find(&s, "open task list")
            .unwrap()
            .contains("## Not a heading"));
        assert_eq!(find(&s, ""), Some("Intro line."));
    }

    #[test]
    fn a_longer_fence_holds_a_shorter_one_and_crlf_parses() {
        let text = "## A\n````md\n```\n## inside\n```\n````\n## B\nb\n";
        let s = parse(text);
        let headings: Vec<&str> = s.iter().map(|s| s.heading).collect();
        assert_eq!(headings, ["A", "B"]);
        assert!(find(&s, "a").unwrap().contains("## inside"));

        let crlf = "## What Was Worked On\r\nthe parser\r\n\r\n## Current State\r\n- Branch: x\r\n";
        let s = parse(crlf);
        assert_eq!(find(&s, WORKED_ON), Some("the parser"));
        assert!(!strip_current_state(crlf).contains("Branch: x"));
        assert!(check(crlf, &HandoffConfig::default()).is_ok());
    }

    #[test]
    fn titles_tasks_and_files_are_read_from_their_sections() {
        assert_eq!(default_title(SAMPLE).as_deref(), Some("Built the parser"));
        assert_eq!(open_task_count(SAMPLE), 2);
        assert_eq!(important_files(SAMPLE), ["src/a.rs", "crates/b/lib.rs"]);
        assert_eq!(default_title("## Notes\nx").as_deref(), Some("Notes"));
        assert_eq!(truncate_chars("abcdef", 4), "abc…");
    }

    #[test]
    fn current_state_is_stripped_and_rendered_in_its_place() {
        let stripped = strip_current_state(SAMPLE);
        assert!(!stripped.contains("Branch: old"));
        assert!(stripped.contains("## Important Files"));
        let mut meta = HandoffMeta::new("n", HandoffMeta::ORIGIN_AGENT);
        meta.branch = Some("feat".into());
        let cfg = HandoffConfig::default();
        let full = with_current_state(&stripped, &meta, &cfg.sections);
        let state = full.find("## Current State").unwrap();
        assert!(full.find("## Open Task List").unwrap() < state);
        assert!(state < full.find("## Important Files").unwrap());
        assert!(full.contains("- Branch: feat"));
        // Content with no configured section after it: state goes last.
        let full = with_current_state("## Notes\nx", &meta, &["Current State".into()]);
        assert!(full.ends_with(&current_state(&meta)));
    }

    #[test]
    fn a_save_needs_its_required_sections_and_stays_under_the_limit() {
        let cfg = HandoffConfig::default();
        assert!(check("## Notes\nx", &cfg).is_err());
        assert!(check("## What Was Worked On\nnone\n", &cfg).is_err());
        assert!(check(SAMPLE, &cfg).unwrap().is_empty());
        let long = format!("## What Was Worked On\nx\n{}", "line\n".repeat(400));
        assert_eq!(check(&long, &cfg).unwrap().len(), 1);
        let too_long = format!("## What Was Worked On\nx\n{}", "line\n".repeat(900));
        assert!(check(&too_long, &cfg).is_err());
        let odd = "## What Was Worked On\nx\n## Extra\ny";
        assert!(check(odd, &cfg).unwrap()[0].contains("Extra"));
        assert!(template(&cfg).starts_with("## What Was Worked On\n"));
        assert!(!template(&cfg).contains(CURRENT_STATE));
    }
}
