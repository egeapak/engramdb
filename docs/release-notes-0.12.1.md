# Release notes — 0.12.1

Changes since 0.12.0. This release fixes `engramdb doctor` in large folders
and makes its check of watch paths more exact. The storage format is the same,
so there is nothing to migrate from 0.12.0.

**Coming from 0.10 or older?** Open every project once with 0.11 first, as for
0.12.0. The steps are in the
[0.12.0 release notes](./release-notes-0.12.0.md#upgrade-checklist).

## Fixed

- **`doctor` could run without an end.** To find changed watch paths
  (`--invalidated-by`), it read every folder of the project and followed every
  linked folder, also out of the project and in circles. In a folder with a
  link to `/Applications` it did not finish within minutes. It now never leaves
  the project, follows at most two links on one path, and follows no circle.

## Changed

- **`doctor` reads only what the watch paths can match.** For a file it checks
  that file, for a folder that folder, and for a glob such as
  `crates/*/Cargo.toml` only `crates/`. A pattern that can match anywhere
  (`/`, `**/*.rs`) still needs the whole project.
- **A neighbouring file no longer counts.** A memory that watches
  `docs/RELEASE.md` was also reported when another file in `docs/` changed, by
  `doctor` and by the warning after an edit. Now only the file itself counts,
  or a folder or glob that includes it. To watch the whole folder, give the
  folder: `--invalidated-by docs`. Search is unchanged.
- **Watched files in hidden folders are checked.** `doctor` ignored a watched
  file in a dotted folder, `target` or `node_modules`. It now checks one that a
  memory gives by its exact path, such as `.claude/CLAUDE.md`, so `doctor` can
  report memories that it did not report before. Folders and globs still skip
  these places.
