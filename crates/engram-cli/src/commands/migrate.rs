//! Migrate memory files to the latest format version.

use crate::output::{errln, OutputFormatter};
use anyhow::Result;
use engramdb::storage::memory_file::{
    detect_format_version, latest_writer, parser_for_version, CURRENT_FORMAT_VERSION,
};
use engramdb::storage::paths;
use std::path::{Path, PathBuf};

/// Run the migrate command.
///
/// Scans all memory files (shared and personal), detects those using an older
/// format version, and rewrites them in the current format.
///
/// With `--dry-run`, only reports what would be migrated without changing files.
pub async fn run_migrate(
    dir: &Path,
    global: bool,
    dry_run: bool,
    formatter: &OutputFormatter,
) -> Result<()> {
    let engramdb_dir = dir.join(".engramdb");
    if !engramdb_dir.exists() {
        // Exit non-zero so scripts can gate on `migrate` (matches `doctor`):
        // a missing store is a failed migration, not a successful no-op.
        anyhow::bail!("No .engramdb directory found. Run `engramdb init` first.");
    }

    if !global {
        engramdb::storage::store::refuse_linked_store(dir)?;
    }
    let shared_dir = paths::memories_dir(dir);

    // Personal memories live under the store's project_id. The global store
    // uses GLOBAL_PROJECT_ID (its manifest name is "global", which is *not*
    // the id); projects keep the pre-existing manifest-name resolution.
    let personal_dir = if global {
        paths::personal_memories_dir(paths::GLOBAL_PROJECT_ID).ok()
    } else {
        let manifest_path = engramdb_dir.join("manifest.toml");
        if manifest_path.exists() {
            let manifest = engramdb::storage::manifest::load_manifest(&manifest_path).await?;
            paths::personal_memories_dir(&manifest.project).ok()
        } else {
            None
        }
    };

    // Serialize against live MemoryStore mutations for the whole rewrite
    // pass: without the per-project advisory lock, migrate's read → rewrite
    // races a concurrent `update` (which runs under the lock) and writes the
    // OLD parsed content back over it — silently losing the update. Dry runs
    // read only and skip the lock. The lock id mirrors the personal-dir
    // resolution above; with no manifest there is no shared lock to take
    // (and no personal dir either), matching the store's own behavior.
    let lock_project_id = if global {
        Some(paths::GLOBAL_PROJECT_ID.to_string())
    } else {
        let manifest_path = engramdb_dir.join("manifest.toml");
        if manifest_path.exists() {
            engramdb::storage::manifest::load_manifest(&manifest_path)
                .await
                .ok()
                .map(|m| m.project)
        } else {
            None
        }
    };
    let _write_lock = match (&lock_project_id, dry_run) {
        (Some(id), false) => Some(engramdb::storage::write_lock::acquire_write_lock(id).await?),
        _ => None,
    };

    let mut migrated = 0u32;
    let mut already_current = 0u32;
    let mut errors = Vec::new();

    // Process shared memories
    migrate_dir(
        &shared_dir,
        dry_run,
        &mut migrated,
        &mut already_current,
        &mut errors,
        formatter,
    )
    .await;

    // Process personal memories
    if let Some(ref pdir) = personal_dir {
        migrate_dir(
            pdir,
            dry_run,
            &mut migrated,
            &mut already_current,
            &mut errors,
            formatter,
        )
        .await;
    }

    // Every rewritten file has new bytes, so every index row's content digest
    // now describes a file that no longer exists in that form. Left alone,
    // `doctor` would report the whole store as drifted, `stats` would warn, and
    // the read-path staleness check would fire on every query — for a rewrite
    // that changed no memory's *meaning*.
    //
    // The metadata rebuild is exactly the right repair and is cheap: it
    // re-reads the files and restamps the rows, needs no embedding provider,
    // and leaves vectors untouched. They stay correct precisely because this
    // drift is semantically a no-op — the parsed memory is unchanged, so its
    // embed digest still matches and a later reindex will skip it.
    //
    // The write lock is dropped first: `MemoryStore::reindex` takes the same
    // per-project advisory lock, which is not reentrant.
    drop(_write_lock);
    if !dry_run && migrated > 0 {
        let opened = super::open_store(dir, global).await;
        match opened {
            Ok(store) => {
                if let Err(e) = store.reindex().await {
                    formatter.print_warning(&format!(
                        "memories were rewritten but the index could not be refreshed ({e}) — run \
                         `engramdb reindex` so queries stop matching the pre-migration \
                         text."
                    ));
                }
            }
            // No store to refresh (no manifest, no LanceDB): the files were
            // still migrated, and there is no index to have gone stale.
            Err(e) => {
                tracing::debug!("skipping post-migration index refresh: {e}");
            }
        }
    }

    // Report results
    if dry_run {
        formatter.print_message(&format!(
            "Dry run: {} memories need migration, {} already at v{}.",
            migrated, already_current, CURRENT_FORMAT_VERSION
        ));
    } else if migrated > 0 {
        formatter.print_success(&format!(
            "Migrated {} memories to v{}. {} were already current.",
            migrated, CURRENT_FORMAT_VERSION, already_current
        ));
    } else {
        formatter.print_message(&format!(
            "All {} memories are already at v{}. Nothing to migrate.",
            already_current, CURRENT_FORMAT_VERSION
        ));
    }

    if !errors.is_empty() {
        formatter.print_error(&format!("{} errors during migration:", errors.len()));
        for err in &errors {
            errln!(formatter, "  {err}");
        }
        // The per-file findings were already printed; the error sets the exit
        // code (main maps Err → exit 1) so `engramdb migrate && deploy`
        // cannot proceed past a partially failed migration. Failed files are
        // left untouched in their (still parseable) older format.
        anyhow::bail!("{} file(s) failed to migrate", errors.len());
    }

    Ok(())
}

async fn migrate_dir(
    dir: &Path,
    dry_run: bool,
    migrated: &mut u32,
    already_current: &mut u32,
    errors: &mut Vec<String>,
    formatter: &OutputFormatter,
) {
    if !dir.exists() {
        return;
    }

    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            errors.push(format!("Failed to read {}: {e}", dir.display()));
            return;
        }
    };

    // Sorted for the same reason as in `rollback`: `read_dir` order is
    // unspecified, and `--dry-run` output is meant to be read and compared.
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => paths.push(e.path()),
            Err(e) => errors.push(format!("Failed to read entry in {}: {e}", dir.display())),
        }
    }
    paths.sort();

    for path in paths {
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }

        let raw = match engramdb::storage::bounded_read::read_text(
            &path,
            engramdb::storage::bounded_read::MAX_MEMORY_FILE_BYTES,
        ) {
            Ok(c) => c,
            Err(e) => {
                errors.push(format!("{}: read error: {e}", path.display()));
                continue;
            }
        };

        let version = detect_format_version(&raw);
        if version == Some(CURRENT_FORMAT_VERSION) {
            *already_current += 1;
            continue;
        }

        // Needs migration
        if dry_run {
            let from = version.map_or("legacy".to_string(), |v| format!("v{v}"));
            errln!(
                formatter,
                "  Would migrate: {} ({from} -> v{CURRENT_FORMAT_VERSION})",
                path.display()
            );
            *migrated += 1;
            continue;
        }

        // Parse with version-specific parser, rewrite with latest writer
        let parser = parser_for_version(version);
        let writer = latest_writer();
        match parser.parse(&raw) {
            Ok(memory) => match writer.write(&memory) {
                Ok(new_content) => {
                    // Atomic temp-then-rename, same contract as the store's
                    // own writers — a crash mid-write must never leave a
                    // truncated memory file.
                    if let Err(e) =
                        engramdb::storage::store::atomic_write(&path, &new_content).await
                    {
                        errors.push(format!("{}: write error: {e}", path.display()));
                    } else {
                        *migrated += 1;
                    }
                }
                Err(e) => {
                    errors.push(format!("{}: serialize error: {e}", path.display()));
                }
            },
            Err(e) => {
                errors.push(format!("{}: parse error: {e}", path.display()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::OutputFormat;
    use engramdb::storage::memory_file::{
        parse_memory_file, parser_for_version, MemoryWriter as _, V1Writer, CURRENT_FORMAT_VERSION,
    };
    use engramdb::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    fn json_formatter() -> OutputFormatter {
        OutputFormatter::new(Some(OutputFormat::Json), false, false)
    }

    fn engramdb_layout(root: &std::path::Path) -> std::path::PathBuf {
        let engramdb = root.join(".engramdb");
        std::fs::create_dir_all(engramdb.join("memories")).unwrap();
        // Intentionally no manifest.toml: migrate's personal_dir resolution
        // returns None on missing manifest (rollback.rs:47-54 / migrate.rs:37-44)
        // and migrate_dir tolerates a missing personal dir. Tests stay focused
        // on the shared-memories rewrite path.
        engramdb.join("memories")
    }

    fn make_memory() -> Memory {
        Memory::new(
            MemoryType::Decision,
            "A migrate fixture summary",
            "Body content that survives a round trip",
            Provenance::human(),
        )
    }

    #[tokio::test]
    async fn migrate_no_engramdb_dir_exits_nonzero() {
        let tmp = TempDir::new().unwrap();
        // No .engramdb subdir — scripts must be able to gate on migrate, so a
        // missing store is an error (exit 1 via main), not a silent no-op.
        let err = run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .expect_err("missing store must fail");
        assert!(err.to_string().contains("No .engramdb directory"));
        assert!(!tmp.path().join(".engramdb").exists());
    }

    #[tokio::test]
    async fn migrate_skips_non_md_files() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());
        let stray = memories_dir.join("readme.txt");
        let original = "hello, not a memory\n";
        std::fs::write(&stray, original).unwrap();

        run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .unwrap();

        assert_eq!(std::fs::read_to_string(&stray).unwrap(), original);
    }

    #[tokio::test]
    async fn migrate_dry_run_does_not_modify_files() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());

        // Write a v1 (legacy) fixture
        let mem = make_memory();
        let v1_content = V1Writer.write(&mem).unwrap();
        let file = memories_dir.join(format!("{}.md", mem.id));
        std::fs::write(&file, &v1_content).unwrap();

        run_migrate(tmp.path(), false, true, &json_formatter())
            .await
            .unwrap();

        // Byte-identical after dry-run
        assert_eq!(std::fs::read_to_string(&file).unwrap(), v1_content);
    }

    #[tokio::test]
    async fn migrate_v1_file_is_rewritten_to_current_version() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());

        let mem = make_memory();
        let v1_content = V1Writer.write(&mem).unwrap();
        let file = memories_dir.join(format!("{}.md", mem.id));
        std::fs::write(&file, &v1_content).unwrap();

        run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .unwrap();

        let after = std::fs::read_to_string(&file).unwrap();
        let detected = detect_format_version(&after);
        assert_eq!(detected, Some(CURRENT_FORMAT_VERSION));
        assert!(after.contains(&format!("version: {}", CURRENT_FORMAT_VERSION)));
    }

    /// After a real migration the store must be **current**, not wholly
    /// drifted.
    ///
    /// `migrate` rewrites every file's bytes, which invalidates every index
    /// row's content digest even though no memory's meaning changed. Without
    /// the post-migration metadata rebuild, `doctor` reports the entire store
    /// as drifted, `stats` warns, and every query prints a staleness warning —
    /// for a no-op rewrite. This drives the whole thing against a real store,
    /// unlike the fixtures above which use a bare directory with no index at
    /// all.
    #[tokio::test]
    async fn migrate_leaves_the_index_current_not_wholly_drifted() {
        use engramdb::storage::{InMemoryRegistry, MemoryStore};

        let tmp = TempDir::new().unwrap();
        let store = MemoryStore::init(tmp.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let mem = make_memory();
        store.create(&mem).await.unwrap();

        // Rewrite the file in the legacy format so there is something to
        // migrate. The row still carries the digest of the current-format
        // bytes the store wrote, so the store is now genuinely drifted.
        let dir = engramdb::storage::paths::memories_dir(tmp.path());
        let file = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "md"))
            .expect("the created memory's file");
        std::fs::write(&file, V1Writer.write(&mem).unwrap()).unwrap();

        let before = engramdb::ops::reindex_dry_run(&store, None).await.unwrap();
        assert_eq!(
            before.drifted.len(),
            1,
            "fixture must actually produce drift: {before:?}"
        );

        run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .unwrap();

        // Reopen: the rows were rebuilt underneath this handle.
        let store = MemoryStore::open(tmp.path()).await.unwrap();
        let after = engramdb::ops::reindex_dry_run(&store, None).await.unwrap();
        assert!(
            after.drifted.is_empty(),
            "migrate must leave the index describing the files it just wrote: {after:?}"
        );
    }

    #[tokio::test]
    async fn migrate_round_trips_memory_data() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());

        let original = make_memory();
        let v1_content = V1Writer.write(&original).unwrap();
        let file = memories_dir.join(format!("{}.md", original.id));
        std::fs::write(&file, &v1_content).unwrap();

        run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .unwrap();

        let after = std::fs::read_to_string(&file).unwrap();
        let reparsed = parse_memory_file(&after).unwrap();

        assert_eq!(reparsed.id, original.id);
        assert_eq!(reparsed.type_, original.type_);
        assert_eq!(reparsed.summary, original.summary);
        assert_eq!(reparsed.content, original.content);
    }

    #[tokio::test]
    async fn migrate_already_current_is_noop() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());

        // Write a current-version (v2) file directly.
        let mem = make_memory();
        let current = latest_writer().write(&mem).unwrap();
        let file = memories_dir.join(format!("{}.md", mem.id));
        std::fs::write(&file, &current).unwrap();

        run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .unwrap();

        // Byte-identical: nothing to migrate, nothing rewritten.
        assert_eq!(std::fs::read_to_string(&file).unwrap(), current);
    }

    #[tokio::test]
    async fn migrate_unparseable_file_is_reported_not_panic() {
        let tmp = TempDir::new().unwrap();
        let memories_dir = engramdb_layout(tmp.path());

        // .md file that's not a valid memory file at all.
        let file = memories_dir.join("garbage.md");
        std::fs::write(&file, "this is not a valid memory file\n").unwrap();

        // Must not panic. The per-file error is printed via the formatter and
        // the command exits non-zero so scripted migrations can't silently
        // proceed past a partial failure.
        let err = run_migrate(tmp.path(), false, false, &json_formatter())
            .await
            .expect_err("per-file failures must set a non-zero exit");
        assert!(err.to_string().contains("failed to migrate"));

        // The file should be left as-is on parse failure.
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "this is not a valid memory file\n"
        );
    }

    #[tokio::test]
    async fn migrate_uses_correct_version_parser() {
        // Sanity: a v1 file's detected version is None, and parser_for_version(None)
        // must hand back V1Parser — otherwise migrate would try to parse a v1
        // file with V2Parser and fail. This locks down the dispatch table that
        // migrate_dir relies on.
        let mem = make_memory();
        let v1_content = V1Writer.write(&mem).unwrap();

        assert_eq!(detect_format_version(&v1_content), None);
        let parser = parser_for_version(None);
        let parsed = parser.parse(&v1_content).unwrap();
        assert_eq!(parsed.id, mem.id);
    }
}
