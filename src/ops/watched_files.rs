//! The files that memories' watch paths (`valid_while.invalidated_by`) can
//! match, with their mtimes, for `doctor`'s "changed since the last
//! verification" check.
//!
//! Only the places a pattern can match are read: a file by its name, a
//! directory by its tree, a glob from the directory before its first
//! wildcard. A pattern that can match anywhere (`/`, `**/*.rs`) still costs a
//! walk of the whole project.
//!
//! Patterns come from committed files, so nothing outside the project is
//! looked at: an absolute path or one with `..` finds nothing, and links are
//! followed as [`Project::enter`] allows.

use crate::scope::physical;
use chrono::{DateTime, Utc};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{FileType, Metadata};
use std::path::{Component, Path, PathBuf};

/// How many symlinks are followed on one path.
const MAX_SYMLINKS: usize = 2;

/// Every file that `patterns` can match, as a `/`-separated path relative to
/// `project_dir`, with its mtime. A superset: the caller still asks
/// [`is_watched`] which pattern matches which file.
///
/// Dotted directories, `target` and `node_modules` are not read. A file in one
/// is found only by a pattern that is its exact path.
pub(crate) fn watched_file_mtimes<'a>(
    project_dir: &Path,
    patterns: impl IntoIterator<Item = &'a str>,
) -> BTreeMap<String, DateTime<Utc>> {
    let mut files = BTreeMap::new();
    let starts: BTreeSet<&str> = patterns.into_iter().filter_map(start_of).collect();
    if starts.is_empty() {
        return files;
    }
    let Ok(real_root) = project_dir.canonicalize() else {
        return files;
    };
    let project = Project {
        dir: project_dir,
        real_root,
    };
    for start in &starts {
        // A walk from above does not reach a file in a skipped directory.
        if in_skipped_dir(start) || !is_below_another(start, &starts) {
            project.read(start, &mut files);
        }
    }
    files
}

/// Whether a change of the file `path` is a change of something `patterns`
/// name: [`physical::watches`], but in a skipped directory only the exact path
/// counts. Without that, a memory that watches `/` would be reported for
/// `.claude/CLAUDE.md` because another memory names that file.
pub(crate) fn is_watched(patterns: &[String], path: &str) -> bool {
    if in_skipped_dir(path) {
        patterns.iter().any(|pattern| pattern == path)
    } else {
        physical::watches(patterns, path)
    }
}

fn in_skipped_dir(path: &str) -> bool {
    path.rsplit('/')
        .skip(1)
        .any(|name| is_skipped_dir(OsStr::new(name)))
}

/// The file or directory that holds every file `pattern` can match, relative
/// to the project (`""` is the project itself).
fn start_of(pattern: &str) -> Option<&str> {
    if pattern == "/" {
        return Some("");
    }
    if physical::needs_matcher(pattern) {
        let base = glob_base(pattern);
        return (base.is_empty() || is_plain_relative(base)).then_some(base);
    }
    Some(pattern.trim_end_matches('/')).filter(|path| is_plain_relative(path))
}

/// The directories of `pattern` before the first one with a wildcard.
fn glob_base(pattern: &str) -> &str {
    let mut end = 0;
    for name in pattern.split('/') {
        if physical::needs_matcher(name) {
            break;
        }
        end += name.len() + 1;
    }
    match end {
        0 => "",
        // `/*.rs` starts with an empty name: keep the slash, so that it is
        // refused as absolute and not read as the project itself.
        1 => "/",
        _ => &pattern[..end - 1],
    }
}

fn is_plain_relative(path: &str) -> bool {
    path.split('/')
        .all(|name| !name.is_empty() && name != "." && name != "..")
        && Path::new(path)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn is_below_another(start: &str, starts: &BTreeSet<&str>) -> bool {
    !start.is_empty()
        && (starts.contains("")
            || start
                .match_indices('/')
                .any(|(at, _)| starts.contains(&start[..at])))
}

struct Project<'a> {
    dir: &'a Path,
    real_root: PathBuf,
}

enum Entry {
    File,
    /// A directory to read, with the number of links on the way to it.
    Dir(usize),
    Refused,
}

impl Project<'_> {
    /// Adds the file `start`, or every file below the directory `start` when it
    /// is not in a skipped one.
    fn read(&self, start: &str, files: &mut BTreeMap<String, DateTime<Utc>>) {
        let mut path = self.dir.to_path_buf();
        let mut links = 0;
        let mut names = start.split('/').filter(|n| !n.is_empty()).peekable();
        while let Some(name) = names.next() {
            path.push(name);
            let Ok(meta) = path.symlink_metadata() else {
                return;
            };
            match self.enter(&path, meta.file_type(), links) {
                Entry::Dir(below) => links = below,
                Entry::File if names.peek().is_none() => {
                    self.add(&path, &meta, files);
                    return;
                }
                Entry::File | Entry::Refused => return,
            }
        }
        if !start
            .split('/')
            .any(|name| is_skipped_dir(OsStr::new(name)))
        {
            self.walk(path, links, files);
        }
    }

    fn walk(&self, dir: PathBuf, links: usize, files: &mut BTreeMap<String, DateTime<Utc>>) {
        let mut pending = vec![(dir, links)];
        while let Some((dir, links)) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                let path = entry.path();
                match self.enter(&path, file_type, links) {
                    Entry::Dir(_) if is_skipped_dir(&entry.file_name()) => {}
                    Entry::Dir(below) => pending.push((path, below)),
                    Entry::File => {
                        if let Ok(meta) = entry.metadata() {
                            self.add(&path, &meta, files);
                        }
                    }
                    Entry::Refused => {}
                }
            }
        }
    }

    /// What `path` is and whether it may be read. A linked directory is read
    /// only when [`Self::link_stays_inside`] allows it, at most
    /// [`MAX_SYMLINKS`] deep on one path. A linked file counts as itself, with
    /// the link's own mtime.
    fn enter(&self, path: &Path, file_type: FileType, links: usize) -> Entry {
        let is_link = file_type.is_symlink();
        if !(file_type.is_dir() || (is_link && path.is_dir())) {
            Entry::File
        } else if !is_link {
            Entry::Dir(links)
        } else if links < MAX_SYMLINKS && self.link_stays_inside(path) {
            Entry::Dir(links + 1)
        } else {
            Entry::Refused
        }
    }

    /// Whether the directory `link` points at is inside the project, is not a
    /// parent of the link (a circle), and is not in a skipped directory.
    fn link_stays_inside(&self, link: &Path) -> bool {
        let (Ok(target), Some(Ok(parent))) =
            (link.canonicalize(), link.parent().map(Path::canonicalize))
        else {
            return false;
        };
        let Ok(inside) = target.strip_prefix(&self.real_root) else {
            return false;
        };
        !parent.starts_with(&target) && !inside.iter().any(is_skipped_dir)
    }

    fn add(&self, path: &Path, meta: &Metadata, files: &mut BTreeMap<String, DateTime<Utc>>) {
        if let (Ok(modified), Ok(relative)) = (meta.modified(), path.strip_prefix(self.dir)) {
            files.insert(
                relative.to_string_lossy().replace('\\', "/"),
                DateTime::<Utc>::from(modified),
            );
        }
    }
}

fn is_skipped_dir(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with('.') || name == "target" || name == "node_modules"
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn read(root: &Path, patterns: &[&str]) -> Vec<String> {
        watched_file_mtimes(root, patterns.iter().copied())
            .into_keys()
            .collect()
    }

    fn write(root: &Path, files: &[&str]) {
        for file in files {
            let path = root.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
    }

    /// The point of the module: what no pattern can match is not read.
    #[test]
    fn only_the_places_a_pattern_can_match_are_read() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        write(
            root,
            &[
                "Cargo.toml",
                "README.md",
                "crates/a/Cargo.toml",
                "crates/a/src/lib.rs",
                "docs/OTHER.md",
                "docs/RELEASE.md",
                "app/[id]/page.tsx",
                "app/[id]/other.tsx",
            ],
        );
        for (patterns, expected) in [
            (vec!["docs/RELEASE.md"], vec!["docs/RELEASE.md"]),
            (vec!["Cargo.toml"], vec!["Cargo.toml"]),
            (vec!["docs"], vec!["docs/OTHER.md", "docs/RELEASE.md"]),
            (vec!["docs/"], vec!["docs/OTHER.md", "docs/RELEASE.md"]),
            (
                vec!["crates/*/Cargo.toml"],
                vec!["crates/a/Cargo.toml", "crates/a/src/lib.rs"],
            ),
            // Also the name of a real folder, which is below `app/`.
            (
                vec!["app/[id]/page.tsx"],
                vec!["app/[id]/other.tsx", "app/[id]/page.tsx"],
            ),
            (vec!["gone.rs", "gone/**", "docs/RELEASE.md/x"], vec![]),
            (vec![], vec![]),
        ] {
            assert_eq!(read(root, &patterns), expected, "{patterns:?}");
        }
        for whole_project in ["/", "**/*.rs", "*.toml", "{docs,crates}/**"] {
            assert_eq!(read(root, &[whole_project]).len(), 8, "{whole_project}");
        }
    }

    #[test]
    fn a_start_inside_another_is_read_once() {
        let starts: BTreeSet<&str> = ["a", "a/b", "a/b/c.rs", "ab", "b/c"].into();
        let read: Vec<&str> = starts
            .iter()
            .copied()
            .filter(|start| !is_below_another(start, &starts))
            .collect();
        assert_eq!(read, ["a", "ab", "b/c"]);
    }

    #[test]
    fn a_pattern_cannot_name_a_place_outside_the_project() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("project");
        write(tmp.path(), &["secret.txt", "project/a.rs"]);
        let absolute = tmp.path().join("secret.txt");
        for pattern in [
            absolute.to_str().unwrap(),
            "../secret.txt",
            "../*.txt",
            "x/../../secret.txt",
            "/*.rs",
            "//",
            "",
            "./a.rs",
        ] {
            assert_eq!(read(&root, &[pattern]), [""; 0], "{pattern:?}");
        }
    }

    #[test]
    fn a_file_in_a_skipped_directory_is_found_only_by_its_path() {
        let tmp = TempDir::new().unwrap();
        write(
            tmp.path(),
            &[".github/ci.yml", "target/x", "node_modules/p/i.js", ".env"],
        );
        let files = [".github/ci.yml", "node_modules/p/i.js", "target/x"];
        assert_eq!(read(tmp.path(), &files), files);
        // Also when another pattern covers the place.
        assert_eq!(
            read(tmp.path(), &["/", ".github", ".github/ci.yml"]),
            [".env", ".github/ci.yml"]
        );
        for wide in ["/", ".github", ".github/**", "**/*.yml"] {
            let wide = [wide.to_string()];
            assert!(!is_watched(&wide, ".github/ci.yml"), "{wide:?}");
        }
        assert!(is_watched(&[".github/ci.yml".into()], ".github/ci.yml"));
        assert!(is_watched(&["/".into()], ".env"));

        let patterns = [
            ".github",
            ".github/**",
            ".github/*.yml",
            "target",
            "node_modules/**",
            ".env",
        ];
        assert_eq!(read(tmp.path(), &patterns), [".env"]);
    }

    /// A disk-image staging folder links to `/Applications`; doctor read all
    /// of it.
    #[cfg(unix)]
    #[test]
    fn links_never_lead_out_of_the_project() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new().unwrap();
        let (root, outside) = (tmp.path().join("project"), tmp.path().join("outside"));
        write(tmp.path(), &["project/src/a.rs", "outside/deep/x.rs"]);
        symlink(&outside, root.join("absolute")).unwrap();
        symlink("../outside", root.join("relative")).unwrap();
        symlink(root.join("absolute/deep"), root.join("through")).unwrap();
        assert_eq!(read(&root, &["/"]), ["src/a.rs"]);
        let named = ["absolute/deep/x.rs", "relative/**", "through/x.rs"];
        assert_eq!(read(&root, &named), [""; 0]);

        // The project itself may be reached through a link.
        let linked = tmp.path().join("linked");
        symlink(&root, &linked).unwrap();
        assert_eq!(read(&linked, &["/"]), ["src/a.rs"]);
        assert_eq!(read(&linked, &["src/a.rs"]), ["src/a.rs"]);
    }

    #[cfg(unix)]
    fn write_linked_tree(root: &Path) {
        use std::os::unix::fs::symlink;
        for dir in ["one", "two", "three", "four"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        write(root, &["four/f.rs", "node_modules/pkg/index.js"]);
        symlink("../four", root.join("three/to_four")).unwrap();
        symlink("../three", root.join("two/to_three")).unwrap();
        symlink("../two", root.join("one/to_two")).unwrap();
        symlink("..", root.join("four/up")).unwrap();
        symlink("node_modules/pkg", root.join("pkg")).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn at_most_two_links_are_followed_and_no_circle() {
        let tmp = TempDir::new().unwrap();
        write_linked_tree(tmp.path());
        let reachable = [
            "four/f.rs",
            "three/to_four/f.rs",
            "two/to_three/to_four/f.rs",
        ];
        assert_eq!(read(tmp.path(), &["/"]), reachable);
        for file in reachable {
            assert_eq!(read(tmp.path(), &[file]), [file]);
        }
        let refused = [
            "one/to_two/to_three/to_four/f.rs",
            "four/up/four/f.rs",
            "pkg/index.js",
        ];
        assert_eq!(read(tmp.path(), &refused), [""; 0]);
    }

    /// Reading less must not change an answer: for every pattern the files
    /// that match are the ones a walk of the whole project finds.
    #[test]
    fn the_matches_are_the_same_as_after_a_full_walk() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        write(
            root,
            &[
                "a",
                "b.rs",
                "src/a",
                "src/b.rs",
                "src/a.d/b.rs",
                "src/src/a",
                "src/[ab]/b.rs",
                "[ab]/a",
                "a b/é.rs",
                "x/target/b.rs",
                "x/.h/b.rs",
                "x/y/b.rs",
                "ab",
            ],
        );
        #[cfg(unix)]
        write_linked_tree(root);
        let hidden = ["x/target/b.rs", "x/.h/b.rs"];
        let everything = watched_file_mtimes(root, ["/"].into_iter().chain(hidden));
        assert!(hidden.iter().all(|path| everything.contains_key(*path)));
        assert!(everything.len() > 10, "{everything:?}");

        // Deterministic xorshift, so a failure reproduces.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let parts = [
            ".h",
            "target",
            "x/.h/",
            "x/target/b.rs",
            "a",
            "b",
            "b.rs",
            "src",
            "x",
            "y",
            "a.d",
            "four",
            "three",
            "to_four",
            "f.rs",
            "/",
            "/",
            "/",
            "/",
            ".",
            "..",
            "*",
            "**",
            "?",
            "[ab]",
            "[ab",
            "{a,src}",
            "{a,src/a}",
            "}",
            "\\",
            "é",
            " ",
        ];
        let mut matched = 0;
        for _ in 0..4_000 {
            let patterns: Vec<String> = (0..1 + next(3))
                .map(|_| (0..next(7)).map(|_| parts[next(parts.len())]).collect())
                .collect();
            let mut found = watched_file_mtimes(root, patterns.iter().map(String::as_str));
            found.retain(|path, _| is_watched(&patterns, path));
            let mut expected = everything.clone();
            expected.retain(|path, _| is_watched(&patterns, path));
            assert_eq!(found, expected, "{patterns:?}");
            matched += usize::from(!expected.is_empty());
        }
        assert!(matched > 400, "only {matched} pattern sets matched");
    }
}
