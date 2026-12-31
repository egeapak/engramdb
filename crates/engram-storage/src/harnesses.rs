//! The coding harnesses this build reads. **The one place that lists them**:
//! everything else asks the [`Harness`] trait, so a new harness is an adapter
//! crate and one line here (`docs/contributors/harnesses.md`).

use engram_harness::{log, Harness, HarnessId};
use engram_harness_antigravity::Antigravity;
use engram_harness_claude_code::ClaudeCode;
use engram_harness_pi::Pi;
use std::path::Path;

/// In the order [`of_log`] asks them: Claude Code recognizes any log, so it
/// stays last.
static HARNESSES: &[&dyn Harness] = &[&Antigravity, &Pi, &ClaudeCode];

pub fn all() -> impl Iterator<Item = &'static dyn Harness> {
    HARNESSES.iter().copied()
}

/// The adapter with this id; `None` for a harness only a newer version knows.
pub fn by_id(id: &HarnessId) -> Option<&'static dyn Harness> {
    all().find(|h| h.id() == *id)
}

/// The adapter that recognizes the log at `path` by its first bytes.
pub fn of_log(path: &Path) -> std::io::Result<&'static dyn Harness> {
    let head = log::head(path)?;
    Ok(all()
        .find(|h| h.recognizes(&head))
        .expect("the last harness recognizes any log"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_resolve_to_their_adapter() {
        for harness in all() {
            let id = harness.id();
            assert_eq!(all().filter(|h| h.id() == id).count(), 1, "{id}");
            assert_eq!(by_id(&id).unwrap().name(), harness.name());
        }
        assert!(by_id(&HarnessId::known("from-the-future")).is_none());
    }

    /// The variables tests redirect are the ones the adapters read.
    #[test]
    fn test_processes_have_their_own_harness_directories() {
        let redirected = engram_test_support::HARNESS_DIR_VARS;
        for var in [
            engram_harness_antigravity::DIR_ENV,
            engram_harness_pi::SESSION_DIR_ENV,
        ] {
            assert!(redirected.contains(&var), "{var}");
        }
        let temp = std::env::temp_dir();
        assert!(Antigravity.sessions_root().unwrap().starts_with(&temp));
        assert!(Pi.sessions_root().unwrap().starts_with(&temp));
    }

    #[test]
    fn only_the_last_adapter_recognizes_an_unknown_log() {
        let takers: Vec<HarnessId> = all()
            .filter(|h| h.recognizes(b"{\"type\":\"unknown\"}\n"))
            .map(|h| h.id())
            .collect();
        assert_eq!(takers, [HarnessId::CLAUDE_CODE]);
        assert_eq!(all().last().unwrap().id(), HarnessId::CLAUDE_CODE);
    }
}
