//! Delete a memory from the store.

use crate::output::{errraw, OutputFormatter};
use anyhow::Result;
use engramdb::ops::{delete_memory, get_memory};
use engramdb::storage::store::DeleteTarget;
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
    let target = store.resolve_for_delete(id).await?;
    let id = target.id().to_string();
    let what = match target {
        DeleteTarget::Here(_) => get_memory(&store, &id).await?.summary,
        // Git took its file (another branch), so only sync knows it.
        DeleteTarget::Absent { memory, .. } => format!(
            "{}, which has no file here; this deletes it on every device",
            memory.map_or("not readable by this version".to_string(), |m| m.summary)
        ),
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
            "Delete memory {} ({})? [y/N] ",
            id,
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
