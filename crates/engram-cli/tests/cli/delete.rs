use super::helpers;
use predicates::prelude::*;
use tempfile::TempDir;

#[test]
fn delete_with_force() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    let id = helpers::add_memory(dir.path(), "decision", "Delete me", "Content to delete");

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "delete",
            &id,
            "--force",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Deleted memory"));

    // Verify it's gone
    helpers::cmd()
        .args(["--dir", dir.path().to_str().unwrap(), "get", &id])
        .assert()
        .failure();
}

#[test]
fn delete_nonexistent_memory_fails() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());

    helpers::cmd()
        .args([
            "--dir",
            dir.path().to_str().unwrap(),
            "delete",
            "nonexistent-id-that-does-not-exist",
            "--force",
        ])
        .assert()
        .failure();
}

/// A file that does not parse can be deleted, as over MCP: the question names
/// the file, since there is no summary to show.
#[test]
fn delete_removes_a_memory_whose_file_does_not_parse() {
    let dir = TempDir::new().unwrap();
    helpers::init_store(dir.path());
    let id = helpers::add_memory(dir.path(), "decision", "Broken one", "Content");
    let file = std::fs::read_dir(dir.path().join(".engramdb/memories"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains(&id))
        .expect("the memory's file");
    let text = std::fs::read_to_string(&file).unwrap();
    let broken = text.replace("<!-- engramdb", "<!-- engramdb\n<<<<<<< HEAD");
    assert_ne!(text, broken);
    std::fs::write(&file, broken).unwrap();

    let name = file.file_name().unwrap().to_string_lossy().into_owned();
    let delete = |answer: &'static str| {
        helpers::cmd()
            .args(["--format", "plain", "--dir", dir.path().to_str().unwrap()])
            .args(["delete", &id])
            .write_stdin(answer)
            .assert()
            .success()
            .stderr(predicate::str::contains(&id).and(predicate::str::contains(&name)))
    };
    delete("n\n");
    assert!(file.exists());
    delete("y\n").stdout(predicate::str::contains("Deleted memory"));
    assert!(!file.exists());
}
