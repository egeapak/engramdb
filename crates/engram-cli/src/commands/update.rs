//! Update an existing memory.

use crate::engine::engine_for;
use crate::output::OutputFormatter;
use crate::validation::validate_score;
use anyhow::{Context, Result};
use engramdb::daemon::{DaemonCell, DaemonPolicy};
use engramdb::ops::{parse_memory_type, parse_status, parse_visibility};
use engramdb::ops::{update_memory, UpdateParams as OpsUpdateParams};
use engramdb::storage::paths::memory_path;
use engramdb::storage::MemoryStore;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Parameters for the update command.
pub struct UpdateParams {
    pub id: String,
    pub type_: Option<String>,
    pub content: Option<String>,
    pub summary: Option<String>,
    pub title: Option<String>,
    pub physical: Vec<String>,
    pub logical: Vec<String>,
    pub tags: Vec<String>,
    pub tags_add: Option<String>,
    pub tags_remove: Option<String>,
    pub criticality: Option<f64>,
    pub confidence: Option<f64>,
    pub details: Option<String>,
    pub details_file: Option<PathBuf>,
    pub visibility: Option<String>,
    pub status: Option<String>,
    pub supersedes: Option<String>,
    /// Set the per-memory audience (project/group ids) for a group/global share.
    /// Empty ⇒ not provided (unchanged); pair with `clear_audience` to clear.
    pub audience: Vec<String>,
    /// Clear the audience (whole-group visibility). Wins over `audience`.
    pub clear_audience: bool,
    pub epistemic: Option<String>,
    pub premise: Option<String>,
    pub invalidated_by: Vec<String>,
    pub origin_task: Option<String>,
    pub generality: Option<String>,
    pub valid_from: Option<String>,
    pub clear_validity: bool,
    pub clear_invalidated: bool,
    pub invalidate: bool,
    pub superseded_by: Option<String>,
    pub decay_strategy: Option<String>,
    pub decay_half_life: Option<u64>,
    pub decay_ttl: Option<u64>,
    pub decay_floor: Option<f64>,
    pub editor: bool,
}

impl UpdateParams {
    /// Whether any field of the memory was asked to change: everything but
    /// the id, the editor and the invalidation, which is a write of its own.
    ///
    /// Destructured without `..`, so a new flag fails to compile here until
    /// it is counted.
    fn changes_a_field(&self) -> bool {
        let Self {
            id: _,
            type_,
            content,
            summary,
            title,
            physical,
            logical,
            tags,
            tags_add,
            tags_remove,
            criticality,
            confidence,
            details,
            details_file,
            visibility,
            status,
            supersedes,
            audience,
            clear_audience,
            epistemic,
            premise,
            invalidated_by,
            origin_task,
            generality,
            valid_from,
            clear_validity,
            clear_invalidated,
            invalidate: _,
            superseded_by: _,
            decay_strategy,
            decay_half_life,
            decay_ttl,
            decay_floor,
            editor: _,
        } = self;
        type_.is_some()
            || content.is_some()
            || summary.is_some()
            || title.is_some()
            || !physical.is_empty()
            || !logical.is_empty()
            || !tags.is_empty()
            || tags_add.is_some()
            || tags_remove.is_some()
            || criticality.is_some()
            || confidence.is_some()
            || details.is_some()
            || details_file.is_some()
            || visibility.is_some()
            || status.is_some()
            || supersedes.is_some()
            || !audience.is_empty()
            || *clear_audience
            || epistemic.is_some()
            || premise.is_some()
            || !invalidated_by.is_empty()
            || origin_task.is_some()
            || generality.is_some()
            || valid_from.is_some()
            || *clear_validity
            || *clear_invalidated
            || decay_strategy.is_some()
            || decay_half_life.is_some()
            || decay_ttl.is_some()
            || decay_floor.is_some()
    }
}

/// Update an existing memory.
///
/// Only the fields provided in params will be updated; others remain unchanged.
/// Automatically updates the `updated_at` timestamp.
///
/// # Arguments
/// * `dir` - The directory containing the EngramDB store
/// * `params` - Update parameters (only non-None fields are updated)
/// * `formatter` - Output formatter for success/error messages
#[allow(clippy::too_many_arguments)]
pub async fn run_update(
    dir: &Path,
    global: bool,
    group: Option<String>,
    params: UpdateParams,
    embedding_backend: Option<engramdb::types::EmbeddingBackend>,
    formatter: &OutputFormatter,
    cell: &Arc<DaemonCell>,
    policy: DaemonPolicy,
) -> Result<()> {
    let group_id = group
        .as_deref()
        .map(engramdb::storage::paths::compute_group_id);

    // Resolve the directory backing the target store (group, global, or project).
    let store_dir: PathBuf = if let Some(gid) = &group_id {
        engramdb::storage::paths::group_store_dir(gid)?
    } else if global {
        engramdb::storage::paths::global_store_dir()?
    } else {
        dir.to_path_buf()
    };

    let changes_a_field = params.changes_a_field();
    let mut file_changed = false;

    // Handle editor flag first if present
    if params.editor {
        // The store opens only after an edit, so the editor must not get a
        // file that the open would refuse to work on.
        if group_id.is_none() && !global {
            engramdb::storage::store::refuse_linked_store(&store_dir)?;
        }
        let memory_file_path = memory_path(&store_dir, &params.id)
            .await
            .with_context(|| format!("Memory {} not found", params.id))?;
        // An editor writes through a link, and a repository can commit one
        // that leads anywhere.
        if tokio::fs::symlink_metadata(&memory_file_path)
            .await?
            .is_symlink()
        {
            anyhow::bail!(
                "{} is a symlink, so it is not opened in an editor: the edit would change the \
                 file it points to. Replace the link with a real file first.",
                memory_file_path.display()
            );
        }

        let editor_raw = std::env::var("EDITOR").unwrap_or_else(|_| "vi".to_string());
        let editor_parts = shell_words::split(&editor_raw)
            .map_err(|e| anyhow::anyhow!("Invalid EDITOR value '{}': {}", editor_raw, e))?;
        let (editor_cmd, editor_args) = editor_parts
            .split_first()
            .ok_or_else(|| anyhow::anyhow!("EDITOR environment variable is empty"))?;

        // `$EDITOR` is pointed at the memory file itself, so whatever it writes
        // becomes the memory — the bytes the index row and the vectors were
        // derived from. Snapshot them to tell a real edit from a no-op quit.
        let before = engramdb::storage::bounded_read::read_memory_file_bytes(&memory_file_path)
            .await
            .ok();

        let status = std::process::Command::new(editor_cmd)
            .args(editor_args)
            .arg(&memory_file_path)
            .status()
            .with_context(|| format!("Failed to launch editor '{}'", editor_cmd))?;

        if !status.success() {
            anyhow::bail!("Editor exited with non-zero status");
        }

        // A linked memory file is never read, so the memory would be lost to
        // every reader until someone replaced the link.
        if let (true, Some(original)) = (
            tokio::fs::symlink_metadata(&memory_file_path)
                .await
                .is_ok_and(|m| m.is_symlink()),
            &before,
        ) {
            put_back(&memory_file_path, original).await?;
            anyhow::bail!(
                "The editor left a symlink at {}, and a linked memory file is not read. The \
                 memory is as it was; the edit is in the file the link led to.",
                memory_file_path.display()
            );
        }

        formatter.print_success(&format!("Edited memory {} with {}", params.id, editor_cmd));

        let after = engramdb::storage::bounded_read::read_memory_file_bytes(&memory_file_path)
            .await
            .ok();
        file_changed = after != before;

        // The file parser keeps a type it does not know (a newer binary's),
        // so a typo such as `type = "hazrd"` would parse. A hand edit is user
        // input: refuse a new unknown type and put the file back.
        if file_changed {
            let type_of = |bytes: &Option<Vec<u8>>| {
                bytes
                    .as_deref()
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .and_then(|t| engramdb::storage::memory_file::parse_memory_file(t).ok())
                    .map(|m| m.type_)
            };
            let was = type_of(&before);
            if let Some(t) = type_of(&after) {
                // Only `handoff save` makes a handoff, and a handoff's type is
                // fixed (its links name handoffs).
                let handoff_change = was.is_some_and(|w| w != t)
                    && (t == engramdb::types::MemoryType::Handoff
                        || was == Some(engramdb::types::MemoryType::Handoff));
                if handoff_change {
                    if let Some(original) = &before {
                        put_back(&memory_file_path, original).await?;
                    }
                    anyhow::bail!(
                        "A memory's type cannot be changed to or from handoff. The edit was not kept."
                    );
                }
                if !t.is_known() && was != Some(t) {
                    if let Some(original) = &before {
                        put_back(&memory_file_path, original).await?;
                    }
                    anyhow::bail!(
                        "Invalid memory type: {}. Valid types: decision, convention, hazard, \
                         context, intent, relationship, debug, preference. The edit was not kept.",
                        t.as_str()
                    );
                }
            }
        }

        // Return early only when there is genuinely nothing left to do: no
        // other field was given AND the editor left the file byte-identical.
        //
        // **When the file did change, falling through is the fix.** `-e` used
        // to return here unconditionally, before the store was even opened, so
        // the index row kept the old summary, the old keyword stems and the
        // old vectors while the file said something else. Every subsequent
        // query scored against the pre-edit text, and nothing said so until a
        // reindex happened to run. Falling through re-reads the edited file
        // (`store.get` reads the file, not the row), restamps the row and
        // re-embeds — exactly what `-e` combined with any other flag has
        // always done.
        //
        // The all-`None` `MemoryUpdate` this produces changes no field; the
        // work is the re-read and re-derive, and `updated_at` is bumped
        // because the memory genuinely changed.
        if !file_changed && !changes_a_field && !params.invalidate {
            return Ok(());
        }
    }

    let store = if let Some(gid) = &group_id {
        MemoryStore::open_group(gid).await?
    } else {
        super::open_store(dir, global).await?
    };

    // A bare `--invalidate` changes no text: it loads no model, and must not
    // depend on one.
    if params.invalidate && !changes_a_field && !file_changed {
        return invalidate(&store, params.id, params.superseded_by, formatter).await;
    }

    // Build engine for auto-embedding on update. `MemoryStore` is `Clone` —
    // a second `open` here paid a redundant config load + index handle.
    let engine = engine_for(store.clone(), embedding_backend, cell, policy).await;

    let type_ = params.type_.map(|s| parse_memory_type(&s)).transpose()?;
    let visibility = params
        .visibility
        .map(|s| parse_visibility(&s))
        .transpose()?;
    let status = params.status.map(|s| parse_status(&s)).transpose()?;

    let physical = if params.physical.is_empty() {
        None
    } else {
        Some(params.physical)
    };

    let logical = if params.logical.is_empty() {
        None
    } else {
        Some(params.logical)
    };

    let tags = if params.tags.is_empty() {
        None
    } else {
        Some(params.tags)
    };

    // Parse comma-separated tags_add
    let tags_add = params.tags_add.map(|s| {
        s.split(',')
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty())
            .collect::<Vec<String>>()
    });

    // Parse comma-separated tags_remove
    let tags_remove = params.tags_remove.map(|s| {
        s.split(',')
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty())
            .collect::<Vec<String>>()
    });

    // Parse comma-separated supersedes
    let supersedes = params.supersedes.map(|s| {
        s.split(',')
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect::<Vec<String>>()
    });

    // Read details from file if provided
    let details = if let Some(file_path) = params.details_file {
        Some(
            std::fs::read_to_string(&file_path)
                .with_context(|| format!("Failed to read details file: {:?}", file_path))?,
        )
    } else {
        params.details
    };

    // Validate decay_floor if provided
    if let Some(floor) = params.decay_floor {
        validate_score(floor, "decay-floor")?;
    }

    update_memory(
        &store,
        &params.id,
        OpsUpdateParams {
            type_,
            content: params.content,
            summary: params.summary,
            title: params.title,
            physical,
            logical,
            tags,
            tags_add,
            tags_remove,
            criticality: params
                .criticality
                .map(|v| validate_score(v, "criticality"))
                .transpose()?,
            confidence: params
                .confidence
                .map(|v| validate_score(v, "confidence"))
                .transpose()?,
            details,
            visibility,
            status,
            supersedes,
            // `--clear-audience` clears (Some(empty) ⇒ whole-group), else a
            // non-empty `--audience` sets it, else leave unchanged (None).
            audience: if params.clear_audience {
                Some(Vec::new())
            } else if params.audience.is_empty() {
                None
            } else {
                Some(params.audience)
            },
            epistemic: params
                .epistemic
                .as_deref()
                .map(engramdb::ops::parse_epistemic)
                .transpose()?,
            premise: params.premise,
            invalidated_by: if params.invalidated_by.is_empty() {
                None
            } else {
                Some(params.invalidated_by)
            },
            origin_task: params.origin_task,
            generality: params
                .generality
                .as_deref()
                .map(engramdb::ops::parse_generality)
                .transpose()?,
            valid_from: params
                .valid_from
                .as_deref()
                .map(|s| {
                    s.parse::<chrono::DateTime<chrono::Utc>>()
                        .map_err(|e| anyhow::anyhow!("invalid --valid-from timestamp: {e}"))
                })
                .transpose()?,
            clear_validity: params.clear_validity,
            clear_invalidated: params.clear_invalidated,
            decay_strategy: params.decay_strategy,
            decay_half_life: params.decay_half_life,
            decay_ttl: params.decay_ttl,
            decay_floor: params.decay_floor,
            // CLI exits after this returns; embed inline so the work isn't
            // dropped with the runtime.
            embed_async: false,
        },
        Some(&engine),
        engramdb::ops::Surface::Cli,
    )
    .await?;

    // --invalidate closes the validity window AFTER any field updates above
    // (§2.4 writer 2, via ops::resolve): the memory WAS true but no longer
    // is. History stays on disk, queryable via --include-invalidated.
    if params.invalidate {
        return invalidate(&store, params.id, params.superseded_by, formatter).await;
    }

    formatter.print_success(&format!("Updated memory {}", params.id));
    Ok(())
}

/// Undo an edit that is refused. The file is replaced, never written
/// through: the editor ran in between and may have left a link here.
async fn put_back(path: &std::path::Path, original: &[u8]) -> Result<()> {
    use std::io::Write;
    let (path, original) = (path.to_path_buf(), original.to_vec());
    tokio::task::spawn_blocking(move || -> Result<()> {
        let dir = path.parent().context("a memory file has a folder")?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        tmp.write_all(&original)?;
        tmp.as_file().sync_all()?;
        engramdb::storage::replace_file::persist_replacing(tmp, &path)?;
        Ok(())
    })
    .await?
}

async fn invalidate(
    store: &MemoryStore,
    id: String,
    superseded_by: Option<String>,
    formatter: &OutputFormatter,
) -> Result<()> {
    let message = format!(
        "Invalidated memory {id} (window closed{})",
        superseded_by
            .as_deref()
            .map(|s| format!(", superseded by {s}"))
            .unwrap_or_default()
    );
    engramdb::ops::resolve_memory(
        store,
        engramdb::ops::ResolveParams {
            id,
            action: engramdb::ops::ResolveAction::Invalidate,
            updated_content: None,
            updated_summary: None,
            superseded_by,
            embed_async: false,
        },
        None,
        engramdb::ops::Surface::Cli,
    )
    .await?;
    formatter.print_success(&message);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_parse_tags_add_comma_separated() {
        let tags_str = "tag1,tag2,tag3".to_string();
        let tags_vec: Vec<String> = tags_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(tags_vec.len(), 3);
        assert_eq!(tags_vec[0], "tag1");
        assert_eq!(tags_vec[1], "tag2");
        assert_eq!(tags_vec[2], "tag3");
    }

    #[test]
    fn test_parse_tags_add_with_spaces() {
        let tags_str = "tag1, tag2 , tag3".to_string();
        let tags_vec: Vec<String> = tags_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(tags_vec.len(), 3);
        assert_eq!(tags_vec[0], "tag1");
        assert_eq!(tags_vec[1], "tag2");
        assert_eq!(tags_vec[2], "tag3");
    }

    #[test]
    fn test_parse_tags_add_empty_string() {
        let tags_str = "".to_string();
        let tags_vec: Vec<String> = tags_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(tags_vec.len(), 0);
    }

    #[test]
    fn test_parse_tags_remove_comma_separated() {
        let tags_str = "remove1,remove2".to_string();
        let tags_vec: Vec<String> = tags_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(tags_vec.len(), 2);
        assert_eq!(tags_vec[0], "remove1");
        assert_eq!(tags_vec[1], "remove2");
    }

    #[test]
    fn test_parse_supersedes_comma_separated() {
        let supersedes_str = "id1,id2,id3".to_string();
        let supersedes_vec: Vec<String> = supersedes_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(supersedes_vec.len(), 3);
        assert_eq!(supersedes_vec[0], "id1");
        assert_eq!(supersedes_vec[1], "id2");
        assert_eq!(supersedes_vec[2], "id3");
    }

    #[test]
    fn test_details_file_reading() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        let mut temp_file = NamedTempFile::new().unwrap();
        let content = "Test details content\nWith multiple lines";
        temp_file.write_all(content.as_bytes()).unwrap();
        temp_file.flush().unwrap();

        let file_path = temp_file.path().to_path_buf();
        let read_content = std::fs::read_to_string(&file_path).unwrap();

        assert_eq!(read_content, content);
    }

    #[test]
    fn test_parse_tags_with_empty_elements() {
        let tags_str = "tag1,,tag2,".to_string();
        let tags_vec: Vec<String> = tags_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        assert_eq!(tags_vec.len(), 2);
        assert_eq!(tags_vec[0], "tag1");
        assert_eq!(tags_vec[1], "tag2");
    }

    #[test]
    fn test_editor_splitting_with_args() {
        let parts = shell_words::split("code --wait").unwrap();
        let (cmd, args) = parts.split_first().unwrap();
        assert_eq!(*cmd, "code");
        assert_eq!(args, &["--wait"]);
    }

    #[test]
    fn test_editor_splitting_empty_returns_none() {
        let parts = shell_words::split("").unwrap();
        assert!(parts.split_first().is_none());
    }
}
