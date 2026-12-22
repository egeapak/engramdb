//! Delete a memory from the store.

use crate::output::{errraw, OutputFormatter};
use anyhow::Result;
use engramdb::ops::delete_memory;
use engramdb::storage::StorageError;
use engramdb::types::Visibility;
use std::io::{self, Write};
use std::path::Path;

/// Delete a memory by ID.
///
/// Prompts for confirmation unless `force` is true. Supports prefix matching for the ID.
///
/// # Arguments
/// * `dir` - The directory containing the EngramDB store
/// * `id` - The memory ID or prefix
/// * `force` - Skip confirmation prompt if true
/// * `formatter` - Output formatter for success/error messages
pub async fn run_delete(
    dir: &Path,
    global: bool,
    id: &str,
    force: bool,
    formatter: &OutputFormatter,
) -> Result<()> {
    let store = super::open_store(dir, global).await?;

    // Get the memory to confirm what we're deleting
    let (id, what) = match store.get(id).await {
        Ok(memory) => (memory.id, memory.summary),
        Err(
            e @ (StorageError::NotFound(_)
            | StorageError::BlankId { .. }
            | StorageError::AmbiguousId { .. }),
        ) => return Err(e.into()),
        // A file that does not parse has no summary to show; it can be
        // deleted all the same, as over MCP.
        Err(e) => {
            let id = store.resolve_id(id).await?;
            let file = super::memory_file(&store, &id, Visibility::Shared).await?;
            let name = file.as_deref().and_then(Path::file_name);
            let Some(name) = name else {
                return Err(e.into());
            };
            let what = format!("{}, which cannot be read", name.to_string_lossy());
            (id, what)
        }
    };

    // Confirm deletion unless --force
    if !force {
        // JSON is machine-consumed: never prompt (mirrors the doctor --fix
        // interactivity rule) — require an explicit --force instead.
        if formatter.is_json() {
            anyhow::bail!("deletion requires confirmation; re-run with --force in JSON mode");
        }

        // Prompt on stderr so a piped/redirected stdout stays clean.
        errraw!(
            formatter,
            "Delete memory {id} ({})? [y/N] ",
            crate::output::clean(&what)
        );
        io::stderr().flush()?;

        let mut input = String::new();
        let bytes_read = io::stdin().read_line(&mut input)?;

        // EOF (closed stdin): no answer was given, so nothing is deleted —
        // but exit non-zero rather than reporting silent success.
        if bytes_read == 0 {
            anyhow::bail!("could not obtain confirmation (stdin closed); memory not deleted");
        }

        if !input.trim().eq_ignore_ascii_case("y") {
            formatter.print_message("Deletion cancelled");
            return Ok(());
        }
    }

    delete_memory(&store, &id, engramdb::ops::Surface::Cli).await?;

    formatter.print_success(&format!("Deleted memory {id}"));
    Ok(())
}
