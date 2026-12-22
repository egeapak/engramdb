//! `add -e` and `update -e` — the two flows that hand a file to `$EDITOR`.
//!
//! # Why these are tier-2 cases
//!
//! Nothing about an editor needs a terminal. Both flows do the same four
//! things: put a file somewhere (`add` writes a template into
//! `std::env::temp_dir()`, `update` locates the memory's own markdown),
//! `shell_words::split($EDITOR)`, spawn it with the file path appended as the
//! final argument, and fail if it exits non-zero. A `#!/bin/sh` script that
//! rewrites `$1` is therefore a complete stand-in for a person editing and
//! saving, and the whole flow — template contents, parse failures, the
//! non-zero-exit bail, the `shell_words` errors — is reachable from the
//! binary. Only the *interactive* `add -i` prompter genuinely needs a TTY.
//!
//! Two things are load-bearing about the fake editors below.
//!
//! **They are explicit scripts, never `true`/`false`.** `Fixture::base`
//! rewrites `PATH` to drop any directory holding an `engramdb`, so what is
//! left on it is not something to depend on; and `EDITOR=/nonexistent/editor`
//! is only a *launch* failure because the path is guaranteed absent.
//!
//! **They print to stderr, not stdout.** The child inherits the CLI's stdio,
//! so anything an editor writes lands in the same captured streams — which is
//! exactly how [`add_editor_flags_prefill_template`] proves the flags reached
//! the template, by `cat`-ing the file it was handed. Stdout is reserved: it
//! resolves to JSON under a pipe, and interleaved script output would stop the
//! transcript renderer from parsing it.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;

use super::Fixture;

/// An editor that overwrites the file it is given with `payload`.
///
/// The heredoc is quoted, so the payload reaches the file byte for byte with
/// no shell expansion of `$`, backticks or backslashes.
fn saving_editor(f: &Fixture, name: &str, payload: &str) -> PathBuf {
    f.fake_editor(
        name,
        &format!("cat > \"$1\" <<'ENGRAMDB_PAYLOAD'\n{payload}\nENGRAMDB_PAYLOAD\n"),
    )
}

/// An editor that reports the file it was handed, then rewrites one line of
/// it in place.
///
/// A line *substitution*, not an append: a memory file ends with an HTML
/// comment carrying `visibility`/`accessed_at`/`decay`, so text appended to
/// the file lands outside `## Content` and the body is unchanged — an "edit"
/// that proves nothing. Reporting `$1` is what pins the path being appended
/// as the editor's final argument, and it is the only thing that puts either
/// per-run path through the redactor.
fn substituting_editor(f: &Fixture, name: &str, from: &str, to: &str) -> PathBuf {
    f.fake_editor(
        name,
        &format!(
            "printf 'editing %s\\n' \"$1\" >&2\n\
             sed 's/{from}/{to}/' \"$1\" > \"$1.edited\"\n\
             mv \"$1.edited\" \"$1\"\n"
        ),
    )
}

/// The script path as `EDITOR` would carry it.
fn editor_arg(path: &Path) -> String {
    path.to_str().unwrap().to_string()
}

/// The id of the one memory in the fixture store.
///
/// Deliberately *one*: `Fixture::seed` adds three, and which one a test then
/// edits would depend on directory order — the ids are redacted in the
/// snapshot, but the memory's contents are not, so the transcript would flake.
fn only_memory_id(f: &Fixture) -> String {
    static UUID: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}").unwrap()
    });

    let dir = f.path().join(".engramdb").join("memories");
    let mut ids: Vec<String> = std::fs::read_dir(&dir)
        .expect("memories directory exists")
        .map(|entry| entry.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "md"))
        .map(|p| {
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            UUID.find(&stem)
                .unwrap_or_else(|| panic!("no id in memory filename {stem}"))
                .as_str()
                .to_string()
        })
        .collect();
    assert_eq!(ids.len(), 1, "expected exactly one memory, got {ids:?}");
    ids.pop().unwrap()
}

/// Add the single memory the `update -e` cases edit.
fn add_one(f: &Fixture) -> String {
    f.run(&[
        "add",
        "-t",
        "convention",
        "-s",
        "Prefer explicit imports",
        "-c",
        "Glob imports hide where a name came from.",
    ]);
    only_memory_id(f)
}

// =====================================================================
// add -e
// =====================================================================

/// The draft `add -e` hands the editor is readable by its owner only. It used
/// to be written with the umask's mode into the shared temp directory, where
/// another local user could read it while the editor was open.
#[test]
fn add_editor_draft_is_owner_only() {
    let f = Fixture::new();
    let marker = f.path().join("draft-perms.txt");
    let editor = f.fake_editor(
        "perms-editor.sh",
        &format!(
            "find \"$1\" \\( -perm -040 -o -perm -004 \\) -print > '{}'\nexit 1\n",
            marker.display()
        ),
    );
    f.run_with_editor(&["add", "-e"], &editor_arg(&editor));
    let found = std::fs::read_to_string(&marker).expect("the editor ran");
    assert_eq!(found, "", "the draft is group- or world-readable: {found}");
}

/// A failed editor leaves no draft behind: the guard deletes it on every
/// exit path, not only after a successful read-back.
#[test]
fn add_editor_removes_the_draft_when_the_editor_fails() {
    let f = Fixture::new();
    let marker = f.path().join("draft-path.txt");
    let editor = f.fake_editor(
        "failing-editor.sh",
        &format!("printf '%s' \"$1\" > '{}'\nexit 1\n", marker.display()),
    );
    f.run_with_editor(&["add", "-e"], &editor_arg(&editor));
    let draft = std::fs::read_to_string(&marker).expect("the editor ran");
    assert!(!draft.is_empty(), "the editor was handed a path");
    assert!(
        !Path::new(&draft).exists(),
        "the draft {draft} survived a failed editor"
    );
}

/// Run `add -e` with an editor that saves `text`; the draft's path and
/// what `add` printed.
fn add_with_draft(f: &Fixture, args: &[&str], text: &str) -> (PathBuf, String) {
    let marker = f.path().join("draft-path.txt");
    let filled = f.path().join("filled.txt");
    std::fs::write(&filled, text).unwrap();
    let editor = f.fake_editor(
        "marking-editor.sh",
        &format!(
            "printf '%s' \"$1\" > '{}'\ncat '{}' > \"$1\"\n",
            marker.display(),
            filled.display()
        ),
    );
    let out = f.run_with_editor(args, &editor_arg(&editor));
    let draft = std::fs::read_to_string(&marker).expect("the editor ran");
    (PathBuf::from(draft), out)
}

/// Text written in the editor survives a refusal that only its header could
/// cause: the draft stays, still private, and the error says where.
#[test]
fn add_editor_keeps_the_draft_when_the_memory_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    let f = Fixture::new();
    f.init();
    let shared = add_one(&f);
    let text = "# Type: hazard\n# Summary: Replaces it\n# Visibility: personal\n\nLong text.\n";
    let (draft, out) = add_with_draft(&f, &["add", "-e", "--supersedes", &shared], text);
    insta::assert_snapshot!("add_editor_refused_keeps_the_draft", out);
    assert_eq!(std::fs::read_to_string(&draft).unwrap(), text);
    let mode = std::fs::metadata(&draft).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    std::fs::remove_file(&draft).unwrap();
}

/// A flag no edit can repair is refused before the editor opens.
#[test]
fn add_refuses_bad_flags_before_the_editor_opens() {
    let f = Fixture::new();
    f.init();
    let marker = f.path().join("ran");
    let editor = f.fake_editor("marker.sh", &format!("touch '{}'\n", marker.display()));
    for flags in [
        ["--decay-ttl", "99999999999999"],
        ["--decay-half-life", "99999999999999"],
        ["--epistemic", "nonsense"],
        ["--generality", "nonsense"],
        ["--valid-from", "yesterday"],
        ["--visibility", "nonsense"],
    ] {
        let out = f.run_with_editor(&["add", "-e", flags[0], flags[1]], &editor_arg(&editor));
        assert!(!marker.exists(), "{flags:?} opened the editor: {out}");
    }
}

/// The whole happy path: template written, editor fills it in, memory created.
#[test]
fn add_editor_saves_a_filled_in_template() {
    let f = Fixture::new();
    f.init();
    let editor = saving_editor(
        &f,
        "fill-template.sh",
        "\
# Type: hazard
# Summary: Reindex rebuilds every row from the markdown files
# Title: reindex rebuilds rows
# Tags: index, reindex
# Physical: src/storage/lance_index.rs
# Logical: storage.index
# Criticality: 0.8
# Visibility: shared

Anything written straight to the table and not to a file is lost.",
    );
    insta::assert_snapshot!(
        "add_editor_success",
        f.run_with_editor(&["add", "-e"], &editor_arg(&editor))
    );
}

/// The flags reach the template.
///
/// The editor saves the file unchanged and `cat`s it to stderr, so the
/// snapshot holds the template as `add` generated it — every flag's value in
/// its field, the untouched `# Title:` hint, and the `0.7` criticality default
/// for the one field left unset. That the memory is still created from it also
/// pins the parser's own defaulting: the parenthesised hint is stripped rather
/// than becoming the title.
///
/// The reported `$1` is `add`'s template file. It is written to
/// `std::env::temp_dir()` under a per-run random name, outside every fixture
/// directory, and `[ADD_TEMPLATE]` in `normalize` is what keeps it out of the
/// snapshot.
#[test]
fn add_editor_flags_prefill_template() {
    let f = Fixture::new();
    f.init();
    let editor = f.fake_editor(
        "show-template.sh",
        "printf 'editing %s\\n' \"$1\" >&2\ncat \"$1\" >&2\n",
    );
    insta::assert_snapshot!(
        "add_editor_flags_prefill_template",
        f.run_with_editor(
            &[
                "add",
                "-e",
                "-t",
                "decision",
                "-s",
                "Keep the module graph a DAG",
                "-c",
                "Lower layers must never use a higher one.",
                "--tags",
                "architecture,layering",
                "-p",
                "src/ops/mod.rs",
                "-l",
                "architecture.layers",
                "--visibility",
                "personal",
            ],
            &editor_arg(&editor)
        )
    );
}

/// A saved template missing a required field fails the parse, after the editor
/// has already run — so this is the one error whose message comes from
/// `parse_editor_template` rather than from the spawn.
#[test]
fn add_editor_missing_required_field_fails() {
    let f = Fixture::new();
    f.init();
    let text = "\
# Type: convention
# Title: no summary at all

The summary line was deleted rather than filled in.";
    let (draft, out) = add_with_draft(&f, &["add", "-e"], text);
    insta::assert_snapshot!("add_editor_missing_required_field", out);
    std::fs::remove_file(&draft).unwrap();
}

/// Emptying the file is how an editor user aborts: nothing is kept.
#[test]
fn add_editor_keeps_no_emptied_draft() {
    let f = Fixture::new();
    f.init();
    let (draft, out) = add_with_draft(&f, &["add", "-e"], "\n");
    assert!(out.contains("Summary is required"), "{out}");
    assert!(!draft.exists(), "{out}");
}

/// Quitting the editor with a failure abandons the add.
#[test]
fn add_editor_nonzero_exit_fails() {
    let f = Fixture::new();
    f.init();
    let editor = f.fake_editor("refuse.sh", "exit 1\n");
    insta::assert_snapshot!(
        "add_editor_nonzero_exit",
        f.run_with_editor(&["add", "-e"], &editor_arg(&editor))
    );
}

/// `EDITOR=""` splits to zero words — distinct from `EDITOR` being *unset*,
/// which falls back to `vi`.
#[test]
fn add_editor_empty_env_fails() {
    let f = Fixture::new();
    f.init();
    insta::assert_snapshot!(
        "add_editor_empty_env",
        f.run_with_editor(&["add", "-e"], "")
    );
}

/// An unbalanced quote fails in `shell_words::split`, before any spawn.
#[test]
fn add_editor_unparseable_env_fails() {
    let f = Fixture::new();
    f.init();
    insta::assert_snapshot!(
        "add_editor_unparseable_env",
        f.run_with_editor(&["add", "-e"], "'")
    );
}

/// A well-formed `EDITOR` naming nothing executable fails at the spawn, and
/// the message names the command it tried.
#[test]
fn add_editor_launch_failure() {
    let f = Fixture::new();
    f.init();
    insta::assert_snapshot!(
        "add_editor_launch_failure",
        f.run_with_editor(&["add", "-e"], "/nonexistent/editor")
    );
}

// =====================================================================
// update -e
// =====================================================================

/// `update -e` with no other flag: the memory's own file is opened, the edit
/// lands, and the command returns without going near the store.
///
/// Two things beyond the success message. The reported `$1` shows *which*
/// file `memory_path` resolved — the shared-memories markdown, named for the
/// id. And the follow-up `get` shows the edited body.
///
/// **The `get` must carry no staleness warning**, and that absence is the
/// point of this snapshot. `-e` used to return before the store was ever
/// opened, so the row kept the pre-edit summary, stems and vectors while the
/// file said something else — every later query scored against text the file
/// no longer contained, and nothing reported it until a reindex happened to
/// run. Now the edit falls through to the normal update path, so the row is
/// restamped from the edited bytes and the memory is current the moment the
/// editor exits.
///
/// The second "Updated memory" line is the *proof* the fall-through happened:
/// an early return prints only the "Edited memory" one. (The re-embed fails
/// against this fixture's unreachable Ollama; that is a warning, and the
/// fixture turns logs off.)
#[test]
fn update_editor_success() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = substituting_editor(
        &f,
        "widen-content.sh",
        "^Glob imports hide where a name came from\\.$",
        "A glob import silently shadows a local name.",
    );
    insta::assert_snapshot!(
        "update_editor_success",
        f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor))
    );
    insta::assert_snapshot!("update_editor_success__get", f.run(&["get", &id]));
}

/// The other half of the fall-through contract: an editor that writes nothing
/// still returns early.
///
/// Quitting without saving must stay free — no store open, no re-embed, no
/// `updated_at` bump, no rewrite of a file the user did not change. That is
/// what the before/after byte comparison buys, and without it every `-e` that
/// opened and closed a file would cost a full re-embed. The proof is the
/// output: no "Updated memory" line, which the editing case ends with.
#[test]
fn update_editor_no_op_quit_returns_early() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    // Reads the file, writes nothing.
    let editor = f.fake_editor("look-only.sh", "cat \"$1\" > /dev/null\n");
    insta::assert_snapshot!(
        "update_editor_no_op_quit",
        f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor))
    );
}

/// An unknown id fails while *locating* the file — before `$EDITOR` is read at
/// all, which is why the editor here is one that would have failed loudly.
#[test]
fn update_editor_unknown_id_fails() {
    let f = Fixture::new();
    f.init();
    let editor = f.fake_editor("must-not-run.sh", "echo 'editor ran' >&2\nexit 3\n");
    insta::assert_snapshot!(
        "update_editor_unknown_id",
        f.run_with_editor(&["update", "no-such-memory", "-e"], &editor_arg(&editor))
    );
}

#[test]
fn update_editor_nonzero_exit_fails() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = f.fake_editor("refuse.sh", "exit 1\n");
    insta::assert_snapshot!(
        "update_editor_nonzero_exit",
        f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor))
    );
}

/// `-e` combined with another flag does **not** return early.
///
/// The early return in `run_update` is guarded on *every* other update field
/// being absent, so a single `--tags` keeps the flow going. The proof is in
/// the transcript: after the "Edited memory" success the command carries on
/// into the store and ends with "Updated memory", which the early-return
/// branch never prints. The follow-up
/// `get` then shows both halves landing: the editor's line *and* the new tag.
#[test]
fn update_editor_with_tags_continues_to_update() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = substituting_editor(
        &f,
        "widen-content.sh",
        "^Glob imports hide where a name came from\\.$",
        "Edited before the tag update.",
    );
    insta::assert_snapshot!(
        "update_editor_with_tags",
        f.run_with_editor(
            &["update", &id, "-e", "--tags", "imports"],
            &editor_arg(&editor)
        )
    );
    insta::assert_snapshot!("update_editor_with_tags__get", f.run(&["get", &id]));
}

/// The file parser keeps a type it does not know (a newer binary's memory),
/// so a typo in the type would parse. A hand edit is user input: `update -e`
/// refuses a new unknown type and puts the file back as it was.
#[test]
fn update_editor_refuses_an_unknown_type() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = substituting_editor(&f, "typo-type.sh", "^type: convention$", "type: conventoin");
    let out = f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor));
    assert!(out.contains("Invalid memory type: conventoin"), "{out}");
    let get = f.run(&["get", &id]);
    assert!(
        get.contains("convention") && !get.contains("conventoin"),
        "{get}"
    );
}

/// Only `handoff save` makes a handoff: `update -e` refuses a type change to
/// `handoff` and puts the file back.
#[test]
fn update_editor_refuses_a_change_to_handoff() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = substituting_editor(&f, "to-handoff.sh", "^type: convention$", "type: handoff");
    let out = f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor));
    assert!(
        out.contains("cannot be changed to or from handoff"),
        "{out}"
    );
    let get = f.run(&["get", &id]);
    assert!(
        get.contains("convention") && !get.contains("handoff"),
        "{get}"
    );
}

/// `$EDITOR` writes through a link, and a repository can commit a memory
/// file, or the whole folder, as one that leads anywhere.
#[test]
fn update_editor_refuses_a_linked_memory() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = f.fake_editor("clobber.sh", "echo clobbered > \"$1\"\n");
    let memories = f.path().join(".engramdb/memories");
    let file = std::fs::read_dir(&memories)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "md"))
        .unwrap();
    let elsewhere = tempfile::TempDir::new().unwrap();
    let target = elsewhere.path().join(file.file_name().unwrap());
    std::fs::rename(&file, &target).unwrap();
    let before = std::fs::read(&target).unwrap();

    std::os::unix::fs::symlink(&target, &file).unwrap();
    let out = f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor));
    assert!(out.contains("is a symlink"), "{out}");
    assert_eq!(std::fs::read(&target).unwrap(), before);

    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&memories).unwrap();
    std::os::unix::fs::symlink(elsewhere.path(), &memories).unwrap();
    let out = f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor));
    assert!(out.contains("is a link"), "{out}");
    assert_eq!(std::fs::read(&target).unwrap(), before);
}

/// Deleting a memory whose file is a link removes the link and the index
/// row, never what the link leads to.
#[test]
fn delete_of_a_linked_memory_removes_only_the_link() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let memories = f.path().join(".engramdb/memories");
    let file = std::fs::read_dir(&memories)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "md"))
        .unwrap();
    let elsewhere = tempfile::TempDir::new().unwrap();
    let target = elsewhere.path().join("kept.md");
    std::fs::rename(&file, &target).unwrap();
    let before = std::fs::read(&target).unwrap();
    std::os::unix::fs::symlink(&target, &file).unwrap();

    let out = f.run(&["delete", &id, "--force"]);
    assert!(out.contains("Deleted memory"), "{out}");
    assert!(
        std::fs::symlink_metadata(&file).is_err(),
        "the link is gone"
    );
    assert_eq!(std::fs::read(&target).unwrap(), before);
    let out = f.run(&["get", &id]);
    assert!(out.contains("not found"), "{out}");
}

/// An editor may leave a link at the path. The refused edit is undone by
/// replacing it; writing the old text would have gone into its target. A
/// valid edit is refused as well: a linked memory file is not read.
#[test]
fn update_editor_never_restores_through_a_link() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let victim = f.path().join("victim.txt");
    for new_type in ["conventoin", "hazard"] {
        let editor = f.fake_editor(
            "relink.sh",
            &format!(
                "sed 's/^type: convention$/type: {new_type}/' \"$1\" > '{0}'\n\
                 ln -sf '{0}' \"$1\"\n",
                victim.display()
            ),
        );
        let out = f.run_with_editor(&["update", &id, "-e"], &editor_arg(&editor));
        assert!(out.contains("The editor left a symlink"), "{out}");
        assert!(!out.contains("Edited memory"), "{out}");
        let left = std::fs::read_to_string(&victim).unwrap();
        assert!(
            left.contains(&format!("type: {new_type}")),
            "the target was written"
        );
        let get = f.run(&["get", &id]);
        assert!(get.contains("convention"), "{get}");
    }
}

/// Flags given beside an editor that changed nothing are still applied: a
/// flag missing from the "anything to do?" check was dropped with exit 0.
#[test]
fn update_editor_applies_every_flag_when_the_file_is_unchanged() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let editor = f.fake_editor("look-only.sh", "cat \"$1\" > /dev/null\n");
    let editor = editor_arg(&editor);
    f.run_with_editor(&["update", &id, "-e", "--premise", "imports stay"], &editor);
    let raw = f.run(&["get", &id, "--raw"]);
    assert!(raw.contains("imports stay"), "{raw}");
    let out = f.run_with_editor(&["update", &id, "-e", "--invalidate"], &editor);
    assert!(out.contains("Invalidated memory"), "{out}");
    let raw = f.run(&["get", &id, "--raw"]);
    assert!(raw.contains("invalidated_at"), "{raw}");
}

/// `--supersedes` and the decay flags have no field in the template, so
/// `add -e` applies them as given.
#[test]
fn add_editor_applies_supersedes_and_decay() {
    let f = Fixture::new();
    f.init();
    let old = add_one(&f);
    let editor = f.fake_editor("keep.sh", "cat \"$1\" > /dev/null\n");
    let editor = editor_arg(&editor);
    let add = |extra: &[&str]| {
        let mut args = vec![
            "add",
            "-e",
            "-t",
            "convention",
            "-s",
            "Newer rule",
            "-c",
            "Text.",
        ];
        args.extend_from_slice(extra);
        f.run_with_editor(&args, &editor)
    };
    add(&[
        "--supersedes",
        &old,
        "--decay-strategy",
        "linear",
        "--decay-ttl",
        "90",
    ]);
    let raw = f.run(&["get", &old, "--raw"]);
    assert!(raw.contains("superseded_by"), "{raw}");
    let dir = f.path().join(".engramdb/memories");
    let newer = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap())
        .find(|t| t.contains("Newer rule"))
        .expect("the memory was added");
    assert!(newer.contains(&old), "{newer}");
    assert!(newer.contains("linear") && newer.contains("90"), "{newer}");

    // A bad value is refused before the editor opens, not after the writing.
    let marker = f.path().join("ran.txt");
    let ran = f.fake_editor("ran.sh", &format!("touch '{}'\n", marker.display()));
    f.run_with_editor(
        &["add", "-e", "--decay-strategy", "sideways"],
        &editor_arg(&ran),
    );
    assert!(!marker.exists(), "the editor opened for a refused flag");
}

/// A hand edit of the title leaves the file its old name until the next
/// write; `--raw` and `--path` find it all the same.
#[test]
fn get_raw_and_path_find_a_file_whose_title_was_edited() {
    let f = Fixture::new();
    f.init();
    let id = add_one(&f);
    let dir = f.path().join(".engramdb/memories");
    let file = std::fs::read_dir(dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let text = std::fs::read_to_string(&file).unwrap();
    let title = text
        .lines()
        .find(|l| l.starts_with("title"))
        .expect("the file has a title line")
        .to_string();
    let edited = format!("{}Another name", &title[..title.find(':').unwrap() + 2]);
    std::fs::write(&file, text.replacen(&title, &edited, 1)).unwrap();
    let raw = f.run(&["get", &id, "--raw"]);
    assert!(
        raw.contains("Another name") && raw.contains("exit: 0"),
        "{raw}"
    );
    let path = f.run(&["get", &id, "--path"]);
    assert!(path.contains("exit: 0") && path.contains(".md"), "{path}");
}
