//! Attributing a session to a project by its recorded working directory.

use std::path::{Path, PathBuf};

/// The projects a listing is for. Empty means every project.
pub struct Projects(Vec<PathBuf>);

impl Projects {
    /// Canonicalizes once, so a symlinked checkout (or a trailing-slash
    /// spelling) still matches the recorded directory.
    pub fn new(paths: &[PathBuf]) -> Self {
        Self(
            paths
                .iter()
                .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
                .collect(),
        )
    }

    /// Whether the listing is for every project on the machine.
    pub fn is_all(&self) -> bool {
        self.0.is_empty()
    }

    pub fn paths(&self) -> &[PathBuf] {
        &self.0
    }

    /// Whether a session recorded in `cwd` belongs to one of the projects. A
    /// session started in a subdirectory still belongs to its project, so
    /// this is a prefix test.
    pub fn contain(&self, cwd: &Path) -> bool {
        if self.is_all() {
            return true;
        }
        let canonical = cwd.canonicalize();
        let cwd = canonical.as_deref().unwrap_or(cwd);
        self.0.iter().any(|p| cwd.starts_with(p))
    }
}
