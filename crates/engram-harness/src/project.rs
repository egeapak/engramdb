//! Attributing a session to a project by its recorded working directory.

use std::path::{Component, Path, PathBuf};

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
    ///
    /// `cwd` is text from a log. A relative path would resolve against this
    /// process's own directory, and `/repo/../other` starts with `/repo` when
    /// it does not exist to be resolved, so neither belongs to any project.
    pub fn contain(&self, cwd: &Path) -> bool {
        if self.is_all() {
            return true;
        }
        if !cwd.is_absolute() || cwd.components().any(|c| c == Component::ParentDir) {
            return false;
        }
        let canonical = cwd.canonicalize();
        let cwd = canonical.as_deref().unwrap_or(cwd);
        self.0.iter().any(|p| cwd.starts_with(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_directory_inside_the_project_belongs_to_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let repo = base.join("repo");
        std::fs::create_dir_all(repo.join("sub")).unwrap();
        std::fs::create_dir_all(base.join("repo-other")).unwrap();
        let here = std::env::current_dir().unwrap();
        let projects = Projects::new(&[repo.clone(), here]);

        for inside in ["", "sub", "deleted/since"] {
            assert!(projects.contain(&repo.join(inside)), "{inside}");
        }
        for outside in [
            base.join("repo-other"),
            repo.join("../repo-other"),
            repo.join("gone/../../elsewhere"),
            PathBuf::from("."),
            PathBuf::from("src"),
            PathBuf::from(""),
        ] {
            assert!(!projects.contain(&outside), "{}", outside.display());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_the_directory_it_points_to() {
        let tmp = tempfile::TempDir::new().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        for dir in ["repo", "other"] {
            std::fs::create_dir(base.join(dir)).unwrap();
        }
        std::os::unix::fs::symlink(base.join("other"), base.join("repo/link")).unwrap();
        std::os::unix::fs::symlink(base.join("repo"), base.join("alias")).unwrap();
        let projects = Projects::new(&[base.join("alias")]);
        assert!(projects.contain(&base.join("repo")));
        assert!(!projects.contain(&base.join("repo/link")));
    }
}
