//! Add a new memory to the store.

use crate::engine::engine_for;
use crate::output::OutputFormatter;
use crate::prompter::Prompter;
use crate::validation::validate_score;
use anyhow::{anyhow, bail, Context, Result};
use engramdb::daemon::{DaemonCell, DaemonPolicy};
use engramdb::ops::{create_memory, parse_memory_type, parse_visibility, CreateParams};
use engramdb::storage::{MemoryStore, RegistryBackend};
use engramdb::title::TitleStrategy;
use engramdb::types::{MemoryType, Provenance, Visibility};
use std::env;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// Parameters for the add command.
pub struct AddParams {
    pub type_str: Option<String>,
    pub content: Option<String>,
    pub summary: Option<String>,
    pub title: Option<String>,
    pub physical: Vec<String>,
    pub logical: Vec<String>,
    pub tags: Vec<String>,
    pub criticality: Option<f64>,
    pub confidence: f64,
    pub details: Option<String>,
    pub visibility_str: Option<String>,
    pub supersedes: Option<String>,
    /// Per-memory audience (project/group ids) for a group/global share; empty
    /// ⇒ visible to the whole target store's group.
    pub audience: Vec<String>,
    pub epistemic: Option<String>,
    pub premise: Option<String>,
    pub invalidated_by: Vec<String>,
    pub origin_task: Option<String>,
    pub generality: Option<String>,
    pub valid_from: Option<String>,
    pub decay_strategy: Option<String>,
    pub decay_half_life: Option<u64>,
    pub decay_ttl: Option<u64>,
    pub decay_floor: Option<f64>,
    pub interactive: bool,
    pub editor: bool,
    pub details_file: Option<PathBuf>,
}

/// Parsed `(epistemic, generality, valid_from)` flag triple.
type EpistemicFlags = (
    Option<engramdb::types::Epistemic>,
    Option<engramdb::types::Generality>,
    Option<chrono::DateTime<chrono::Utc>>,
);

/// Normalize a CLI `--audience` list into the `CreateParams` field: an empty
/// list ⇒ `None` (visible to the whole target store's group) rather than an
/// empty audience that would hide the memory from everyone.
fn audience_opt(audience: &[String]) -> Option<Vec<String>> {
    (!audience.is_empty()).then(|| audience.to_vec())
}

/// The ids in a comma-separated `--supersedes` value.
fn supersedes_ids(value: Option<&str>) -> Vec<String> {
    value
        .into_iter()
        .flat_map(|s| s.split(','))
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect()
}

/// Parse the epistemic/validity flags shared by all three add modes.
/// Returns (epistemic, generality, valid_from) or a validation error.
fn parse_epistemic_flags(
    epistemic: Option<&str>,
    generality: Option<&str>,
    valid_from: Option<&str>,
) -> Result<EpistemicFlags> {
    let epistemic = epistemic.map(engramdb::ops::parse_epistemic).transpose()?;
    let generality = generality
        .map(engramdb::ops::parse_generality)
        .transpose()?;
    let valid_from = valid_from
        .map(|s| {
            s.parse::<chrono::DateTime<chrono::Utc>>()
                .map_err(|e| anyhow!("invalid --valid-from timestamp: {e}"))
        })
        .transpose()?;
    Ok((epistemic, generality, valid_from))
}

/// Add a new memory to the store.
///
/// Creates a new memory with the specified parameters, automatically generating
/// a summary if not provided and defaulting the physical scope to "/" if empty.
///
/// # Arguments
/// * `dir` - The directory containing the EngramDB store
/// * `registry` - The registry backend to use for project registration
/// * `params` - Memory creation parameters
/// * `formatter` - Output formatter for success/error messages
#[allow(clippy::too_many_arguments)]
pub async fn run_add(
    dir: &Path,
    global: bool,
    group: Option<String>,
    registry: &dyn RegistryBackend,
    params: AddParams,
    embedding_backend: Option<engramdb::types::EmbeddingBackend>,
    formatter: &OutputFormatter,
    prompter: &dyn Prompter,
    cell: &Arc<DaemonCell>,
    policy: DaemonPolicy,
) -> Result<()> {
    // Open or initialize store. The global and group stores auto-initialize on
    // open. `--group <name>` routes the write to the named group store (the
    // multi-project-memories tier); `create_memory` strips repo-relative
    // physical scope on group/global writes. On the CLI the user acts directly,
    // so there is no confused-deputy gate here (unlike the MCP surface) — this
    // mirrors how `--global` writes are ungated on the CLI.
    let store = if let Some(ref name) = group {
        let gid = engramdb::storage::paths::compute_group_id(name);
        // Register the group in the registry so it is discoverable via
        // `groups list`/`members` (open_group creates the store dir but never
        // touches the roster). Idempotent upsert.
        registry.create_group(name).await?;
        MemoryStore::open_group(&gid).await?
    } else if global {
        MemoryStore::open_global().await?
    } else {
        match MemoryStore::open(dir).await {
            Ok(s) => s,
            Err(_) => MemoryStore::init(dir, registry).await?,
        }
    };

    // `audience` only scopes a memory in a shared (group/global) store — it is
    // never consulted for a project's own memories. Warn rather than silently
    // persist an inert audience the user believes restricts visibility.
    if !params.audience.is_empty() && group.is_none() && !global {
        formatter.print_warning(
            "--audience is ignored without --group or --global: a project-local memory is never \
             audience-filtered. The memory will be created without audience scoping.",
        );
    }

    // Fail fast on an invalid summary BEFORE loading the embedding model.
    // Summary validation is config-driven but model-independent, so an
    // over-limit (or empty / multi-line) `--summary` should not pay the
    // embedding-model load cost that `engine_for` incurs. `create_memory`
    // still re-validates authoritatively (covering the interactive/editor
    // paths, where the summary isn't known yet, and the MCP surface); this is
    // a pure fast-fail for the direct path where the summary is already known.
    if let Some(ref summary) = params.summary {
        let config_path = store.project_dir.join(".engramdb").join("config.toml");
        let summary_max_chars = engramdb::storage::config::load_config_or_default(&config_path)
            .await
            .content
            .summary_max_chars;
        engramdb::ops::validate_summary(summary, summary_max_chars)?;
    }

    // The same for every other flag, in every mode: refused after an editor or
    // interactive session, they would cost the user the text just written.
    if let Some(type_) = params.type_str.as_deref() {
        parse_memory_type(type_)?;
    }
    if let Some(visibility) = params.visibility_str.as_deref() {
        parse_visibility(visibility)?;
    }
    if let Some(criticality) = params.criticality {
        validate_score(criticality, "criticality")?;
    }
    validate_score(params.confidence, "confidence")?;
    parse_epistemic_flags(
        params.epistemic.as_deref(),
        params.generality.as_deref(),
        params.valid_from.as_deref(),
    )?;
    if let Some(secs) = params.decay_half_life {
        engramdb::ops::decay_seconds("decay_half_life", secs)?;
    }
    if let Some(secs) = params.decay_ttl {
        engramdb::ops::decay_seconds("decay_ttl", secs)?;
    }
    if let Some(floor) = params.decay_floor {
        validate_score(floor, "decay-floor")?;
    }
    if let Some(strategy) = params.decay_strategy.as_deref() {
        engramdb::ops::parse_decay_strategy(strategy)?;
    }

    // Build engine for auto-embedding on create
    let engine = engine_for(store.clone(), embedding_backend, cell, policy).await;

    // Handle details file
    let details_from_file = if let Some(ref details_file) = params.details_file {
        Some(fs::read_to_string(details_file).context("Failed to read details file")?)
    } else {
        None
    };

    let final_details = params.details.clone().or(details_from_file);

    // Determine mode: interactive, editor, or direct CLI
    if params.editor {
        // Editor mode
        run_editor_mode(&store, params, final_details, formatter, &engine).await
    } else if params.interactive
        || (params.type_str.is_none() || params.content.is_none() || params.summary.is_none())
    {
        // Check if we're in a terminal before trying interactive mode
        if !std::io::stdin().is_terminal() && !params.interactive {
            let mut missing = Vec::new();
            if params.type_str.is_none() {
                missing.push("--type");
            }
            if params.content.is_none() {
                missing.push("--content");
            }
            if params.summary.is_none() {
                missing.push("--summary");
            }
            bail!(
                "Missing required arguments: {}. Provide all required flags or run from an interactive terminal.",
                missing.join(", ")
            );
        }
        // Interactive mode: if --interactive is set OR if required fields are missing
        run_interactive_mode(&store, params, final_details, formatter, &engine, prompter).await
    } else {
        // Direct CLI mode: all required fields provided
        run_direct_mode(&store, params, final_details, formatter, &engine).await
    }
}

/// Run the add command in direct CLI mode.
async fn run_direct_mode(
    store: &MemoryStore,
    params: AddParams,
    final_details: Option<String>,
    formatter: &OutputFormatter,
    engine: &engramdb::retrieval::engine::RetrievalEngine,
) -> Result<()> {
    let type_ = parse_memory_type(
        params
            .type_str
            .as_deref()
            .ok_or_else(|| anyhow!("Type is required"))?,
    )?;
    let visibility = parse_visibility(params.visibility_str.as_deref().unwrap_or("shared"))?;

    let summary = params.summary.ok_or_else(|| {
        anyhow!("Summary is required. Use --summary or -s flag, or use interactive mode.")
    })?;

    let (parsed_epistemic, parsed_generality, parsed_valid_from) = parse_epistemic_flags(
        params.epistemic.as_deref(),
        params.generality.as_deref(),
        params.valid_from.as_deref(),
    )?;

    let result = create_memory(
        store,
        CreateParams {
            type_,
            content: params
                .content
                .ok_or_else(|| anyhow!("Content is required"))?,
            summary,
            title: params.title,
            physical: params.physical,
            logical: params.logical,
            tags: params.tags,
            criticality: validate_score(params.criticality.unwrap_or(0.5), "criticality")?,
            confidence: validate_score(params.confidence, "confidence")?,
            details: final_details,
            visibility,
            provenance: Provenance::human(),
            supersedes: supersedes_ids(params.supersedes.as_deref()),
            audience: audience_opt(&params.audience),
            epistemic: parsed_epistemic,
            premise: params.premise,
            invalidated_by: params.invalidated_by,
            origin_task: params.origin_task,
            generality: parsed_generality,
            valid_from: parsed_valid_from,
            decay_strategy: params.decay_strategy,
            decay_half_life: params.decay_half_life,
            decay_ttl: params.decay_ttl,
            decay_floor: params.decay_floor,
            title_strategy: TitleStrategy::default(),
            // CLI exits after this returns; embed inline so the work isn't
            // dropped with the runtime.
            embed_async: false,
        },
        Some(engine),
        engramdb::ops::Surface::Cli,
    )
    .await?;

    formatter.print_success(&format!("Created memory {}", result.id));
    Ok(())
}

/// Run the add command in interactive mode.
async fn run_interactive_mode(
    store: &MemoryStore,
    params: AddParams,
    final_details: Option<String>,
    formatter: &OutputFormatter,
    engine: &engramdb::retrieval::engine::RetrievalEngine,
    prompter: &dyn Prompter,
) -> Result<()> {
    // Prompt for memory type
    let type_ = if let Some(type_str) = params.type_str {
        parse_memory_type(&type_str)?
    } else {
        let options = vec![
            "decision",
            "convention",
            "hazard",
            "context",
            "intent",
            "relationship",
            "debug",
            "preference",
        ];
        let selected = prompter.select("Memory type:", &options)?;
        parse_memory_type(&selected)?
    };

    // Prompt for summary
    let summary = if let Some(s) = params.summary {
        s
    } else {
        prompter.text("Summary (required):", None)?
    };

    // Prompt for content
    let content = if let Some(c) = params.content {
        c
    } else {
        prompter.text("Content (required):", None)?
    };

    // Prompt for physical scope
    let physical = if !params.physical.is_empty() {
        params.physical
    } else {
        let physical_input =
            prompter.text("Physical scope (optional, e.g., src/**/*.rs):", Some(""))?;
        if physical_input.is_empty() {
            vec![]
        } else {
            vec![physical_input]
        }
    };

    // Prompt for logical scopes
    let logical = if !params.logical.is_empty() {
        params.logical
    } else {
        let logical_input =
            prompter.text("Logical scopes (optional, comma-separated):", Some(""))?;
        if logical_input.is_empty() {
            vec![]
        } else {
            logical_input
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        }
    };

    // Prompt for tags
    let tags = if !params.tags.is_empty() {
        params.tags
    } else {
        let tags_input = prompter.text("Tags (optional, comma-separated):", Some(""))?;
        if tags_input.is_empty() {
            vec![]
        } else {
            tags_input
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        }
    };

    // Prompt for criticality
    let criticality = if let Some(c) = params.criticality {
        c
    } else {
        let default_criticality = default_criticality_for_type(type_);
        prompter.float_validated("Criticality (0.0-1.0):", default_criticality)?
    };

    // Prompt for visibility
    let visibility = if let Some(vis_str) = params.visibility_str {
        parse_visibility(&vis_str)?
    } else {
        let options = vec!["shared", "personal"];
        let selected = prompter.select("Visibility:", &options)?;
        parse_visibility(&selected)?
    };

    let (parsed_epistemic, parsed_generality, parsed_valid_from) = parse_epistemic_flags(
        params.epistemic.as_deref(),
        params.generality.as_deref(),
        params.valid_from.as_deref(),
    )?;

    // What the prompts collected, for `keep_draft`.
    let typed = editor_template(
        type_.as_str(),
        &summary,
        params.title.as_deref().unwrap_or(""),
        &tags,
        &physical,
        &logical,
        criticality,
        visibility.as_str(),
        &content,
    );
    let created = create_memory(
        store,
        CreateParams {
            type_,
            content,
            summary,
            title: params.title,
            physical,
            logical,
            tags,
            criticality,
            confidence: params.confidence,
            details: final_details,
            visibility,
            provenance: Provenance::human(),
            supersedes: supersedes_ids(params.supersedes.as_deref()),
            audience: audience_opt(&params.audience),
            epistemic: parsed_epistemic,
            premise: params.premise,
            invalidated_by: params.invalidated_by,
            origin_task: params.origin_task,
            generality: parsed_generality,
            valid_from: parsed_valid_from,
            decay_strategy: params.decay_strategy,
            decay_half_life: params.decay_half_life,
            decay_ttl: params.decay_ttl,
            decay_floor: params.decay_floor,
            title_strategy: TitleStrategy::default(),
            embed_async: false,
        },
        Some(engine),
        engramdb::ops::Surface::Cli,
    )
    .await;
    let result = match created {
        Ok(result) => result,
        Err(e) => {
            return Err(match write_draft(&typed) {
                Ok(draft) => keep_draft(draft, e),
                Err(_) => e,
            })
        }
    };

    formatter.print_success(&format!("Created memory {}", result.id));
    Ok(())
}

/// Run the add command in editor mode.
async fn run_editor_mode(
    store: &MemoryStore,
    params: AddParams,
    final_details: Option<String>,
    formatter: &OutputFormatter,
    engine: &engramdb::retrieval::engine::RetrievalEngine,
) -> Result<()> {
    let template = editor_template(
        params.type_str.as_deref().unwrap_or("convention"),
        params.summary.as_deref().unwrap_or(""),
        params.title.as_deref().unwrap_or(""),
        &params.tags,
        &params.physical,
        &params.logical,
        params.criticality.unwrap_or(0.7),
        params.visibility_str.as_deref().unwrap_or("shared"),
        params.content.as_deref().unwrap_or(""),
    );

    // Private (0600, created with O_EXCL) and deleted when the guard drops.
    // Only one the user edited and that could not be saved outlives this
    // command, see `keep_draft`.
    let draft = write_draft(&template)?;
    let temp_file = draft.path().to_path_buf();

    // Get editor from environment and split into command + args
    let editor_raw = env::var("EDITOR").unwrap_or_else(|_| "vi".to_string());
    let editor_parts = shell_words::split(&editor_raw)
        .map_err(|e| anyhow!("Invalid EDITOR value '{}': {}", editor_raw, e))?;
    let (editor_cmd, editor_args) = editor_parts
        .split_first()
        .ok_or_else(|| anyhow!("EDITOR environment variable is empty"))?;

    // Open editor
    let status = Command::new(editor_cmd)
        .args(editor_args)
        .arg(&temp_file)
        .status()
        .with_context(|| format!("Failed to launch editor '{}'", editor_cmd))?;

    if !status.success() {
        bail!("Editor exited with non-zero status");
    }

    // Read back by path: an editor may have replaced the file by rename.
    let file_contents = fs::read_to_string(&temp_file).context("Failed to read edited file")?;

    match create_from_draft(store, params, final_details, &file_contents, engine).await {
        Ok(id) => {
            formatter.print_success(&format!("Created memory {id}"));
            Ok(())
        }
        // Nothing the user wrote is in it: unchanged, or emptied to abort.
        Err(e) if file_contents == template || file_contents.trim().is_empty() => Err(e),
        Err(e) => Err(keep_draft(draft, e)),
    }
}

/// Create the memory an edited template describes; returns its id.
async fn create_from_draft(
    store: &MemoryStore,
    params: AddParams,
    final_details: Option<String>,
    file_contents: &str,
    engine: &engramdb::retrieval::engine::RetrievalEngine,
) -> Result<String> {
    let parsed = parse_editor_template(file_contents)?;

    let (parsed_epistemic, parsed_generality, parsed_valid_from) = parse_epistemic_flags(
        params.epistemic.as_deref(),
        params.generality.as_deref(),
        params.valid_from.as_deref(),
    )?;

    let result = create_memory(
        store,
        CreateParams {
            type_: parsed.type_,
            content: parsed.content,
            summary: parsed.summary,
            title: parsed.title,
            physical: parsed.physical,
            logical: parsed.logical,
            tags: parsed.tags,
            criticality: parsed.criticality,
            confidence: params.confidence,
            details: final_details,
            visibility: parsed.visibility,
            provenance: Provenance::human(),
            supersedes: supersedes_ids(params.supersedes.as_deref()),
            audience: audience_opt(&params.audience),
            epistemic: parsed_epistemic,
            premise: params.premise,
            invalidated_by: params.invalidated_by,
            origin_task: params.origin_task,
            generality: parsed_generality,
            valid_from: parsed_valid_from,
            decay_strategy: params.decay_strategy,
            decay_half_life: params.decay_half_life,
            decay_ttl: params.decay_ttl,
            decay_floor: params.decay_floor,
            title_strategy: TitleStrategy::default(),
            embed_async: false,
        },
        Some(engine),
        engramdb::ops::Surface::Cli,
    )
    .await?;

    Ok(result.id)
}

/// The file `add -e` opens, and the form a kept draft has.
#[allow(clippy::too_many_arguments)]
fn editor_template(
    type_: &str,
    summary: &str,
    title: &str,
    tags: &[String],
    physical: &[String],
    logical: &[String],
    criticality: f64,
    visibility: &str,
    content: &str,
) -> String {
    format!(
        "# Type: {type_} (decision, convention, hazard, context, intent, relationship, debug, preference)
# Summary: {summary}
# Title: {title} (short title for filename, a few words)
# Tags: {}
# Physical: {}
# Logical: {}
# Criticality: {criticality}
# Visibility: {visibility} (shared, personal)

{content}",
        tags.join(", "),
        physical.join(", "),
        logical.join(", "),
    )
}

/// A private temporary file with `text`, deleted when dropped.
fn write_draft(text: &str) -> Result<tempfile::NamedTempFile> {
    use std::io::Write as _;
    let mut draft = tempfile::Builder::new()
        .prefix("engramdb-add-")
        .suffix(".txt")
        .tempfile()
        .context("Failed to create the draft file")?;
    draft
        .write_all(text.as_bytes())
        .and_then(|()| draft.flush())
        .context("Failed to write template file")?;
    Ok(draft)
}

/// Leave `draft` on disk and say where, on top of the error that kept its
/// text from being saved.
fn keep_draft(draft: tempfile::NamedTempFile, error: anyhow::Error) -> anyhow::Error {
    match draft.into_temp_path().keep() {
        Ok(path) => error.context(format!(
            "The memory was not saved; your text is kept in {}",
            path.display()
        )),
        Err(_) => error,
    }
}

/// Parsed template data from editor mode.
struct ParsedTemplate {
    type_: MemoryType,
    summary: String,
    title: Option<String>,
    tags: Vec<String>,
    physical: Vec<String>,
    logical: Vec<String>,
    criticality: f64,
    visibility: Visibility,
    content: String,
}

/// Parse the template file from editor mode.
fn parse_editor_template(contents: &str) -> Result<ParsedTemplate> {
    let mut type_str = String::from("convention");
    let mut summary = String::new();
    let mut title = String::new();
    let mut tags = Vec::new();
    let mut physical = Vec::new();
    let mut logical = Vec::new();
    let mut criticality: f64 = 0.7;
    let mut visibility_str = String::from("shared");
    let mut content_lines = Vec::new();

    let mut in_content = false;

    for line in contents.lines() {
        if in_content {
            content_lines.push(line);
        } else if line.starts_with("# Type:") {
            let value = line
                .strip_prefix("# Type:")
                .unwrap_or("")
                .split_whitespace()
                .next()
                .unwrap_or("convention");
            type_str = value.to_string();
        } else if line.starts_with("# Summary:") {
            summary = line
                .strip_prefix("# Summary:")
                .unwrap_or("")
                .trim()
                .to_string();
        } else if line.starts_with("# Title:") {
            let value = line.strip_prefix("# Title:").unwrap_or("").trim();
            // Strip the parenthesized hint if the user didn't replace it
            title = value.split('(').next().unwrap_or(value).trim().to_string();
        } else if line.starts_with("# Tags:") {
            let value = line.strip_prefix("# Tags:").unwrap_or("").trim();
            if !value.is_empty() {
                tags = value
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        } else if line.starts_with("# Physical:") {
            let value = line.strip_prefix("# Physical:").unwrap_or("").trim();
            if !value.is_empty() {
                physical = value
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        } else if line.starts_with("# Logical:") {
            let value = line.strip_prefix("# Logical:").unwrap_or("").trim();
            if !value.is_empty() {
                logical = value
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        } else if line.starts_with("# Criticality:") {
            let value = line
                .strip_prefix("# Criticality:")
                .unwrap_or("")
                .split_whitespace()
                .next()
                .unwrap_or("0.7");
            criticality = value.parse().unwrap_or(0.7);
        } else if line.starts_with("# Visibility:") {
            visibility_str = line
                .strip_prefix("# Visibility:")
                .unwrap_or("")
                .split_whitespace()
                .next()
                .unwrap_or("shared")
                .to_string();
        } else if line.starts_with('#') {
            // Skip other comment lines
            continue;
        } else if !line.trim().is_empty() || in_content {
            // Start collecting content
            in_content = true;
            content_lines.push(line);
        }
    }

    let content = content_lines.join("\n").trim().to_string();

    if summary.is_empty() {
        bail!("Summary is required");
    }
    if content.is_empty() {
        bail!("Content is required");
    }

    let title_opt = if title.is_empty() { None } else { Some(title) };

    Ok(ParsedTemplate {
        type_: parse_memory_type(&type_str)?,
        summary,
        title: title_opt,
        tags,
        physical,
        logical,
        criticality: criticality.clamp(0.0, 1.0),
        visibility: parse_visibility(&visibility_str)?,
        content,
    })
}

/// Get default criticality for a memory type.
fn default_criticality_for_type(type_: MemoryType) -> f64 {
    match type_ {
        MemoryType::Decision => 0.9,
        MemoryType::Convention => 0.7,
        MemoryType::Hazard => 0.95,
        MemoryType::Context => 0.5,
        MemoryType::Intent => 0.6,
        MemoryType::Relationship => 0.6,
        MemoryType::Debug => 0.4,
        MemoryType::Preference | MemoryType::Handoff | MemoryType::Other(_) => 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompter::MockPrompter;
    use engramdb::retrieval::engine::RetrievalEngine;
    use engramdb::storage::InMemoryRegistry;
    use engramdb::types::EngramConfig;
    use tempfile::TempDir;

    /// Helper: create a store + engine pair for testing (no embeddings).
    async fn test_store_and_engine(
        dir: &std::path::Path,
        registry: &dyn RegistryBackend,
    ) -> (MemoryStore, RetrievalEngine) {
        let store = MemoryStore::init(dir, registry).await.unwrap();
        let engine_store = MemoryStore::open(dir).await.unwrap();
        let engine = RetrievalEngine::new(engine_store, EngramConfig::default());
        (store, engine)
    }

    #[tokio::test]
    async fn test_interactive_add_all_prompted() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let formatter = crate::output::OutputFormatter::new(None, false, true);

        // Mock responses: type, summary, content, physical, logical, tags, criticality, visibility
        let prompter = MockPrompter::new(vec![
            "decision",
            "Test summary",
            "Test content",
            "", // physical (empty => default)
            "", // logical (empty => default)
            "", // tags (empty => default)
            "0.7",
            "shared",
        ]);

        let params = AddParams {
            type_str: None,
            content: None,
            summary: None,
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: None,
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        // Verify memory was created
        let ids = store.list_ids().await.unwrap();
        assert_eq!(ids.len(), 1);
        let memory = store.get(&ids[0]).await.unwrap();
        assert_eq!(memory.type_, MemoryType::Decision);
        assert_eq!(memory.summary, "Test summary");
        assert_eq!(memory.content, "Test content");
        assert_eq!(memory.visibility, Visibility::Shared);
    }

    #[tokio::test]
    async fn test_interactive_add_with_presets() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let formatter = crate::output::OutputFormatter::new(None, false, true);

        // Only prompts for fields not provided: physical, logical, tags, criticality, visibility
        let prompter = MockPrompter::new(vec![
            "",    // physical
            "",    // logical
            "",    // tags
            "0.9", // criticality
            "personal",
        ]);

        let params = AddParams {
            type_str: Some("hazard".to_string()),
            content: Some("Preset content".to_string()),
            summary: Some("Preset summary".to_string()),
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: None,
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        let ids = store.list_ids().await.unwrap();
        assert_eq!(ids.len(), 1);
        let memory = store.get(&ids[0]).await.unwrap();
        assert_eq!(memory.type_, MemoryType::Hazard);
        assert_eq!(memory.summary, "Preset summary");
        assert_eq!(memory.content, "Preset content");
        assert_eq!(memory.visibility, Visibility::Personal);
    }

    /// The flags the prompts do not ask about are applied, not dropped.
    #[tokio::test]
    async fn interactive_add_applies_supersedes_and_decay() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let mut old =
            engramdb::types::Memory::new(MemoryType::Hazard, "old", "old", Provenance::human());
        old.id = "old-1".into();
        old.visibility = Visibility::Personal;
        store.create(&old).await.unwrap();
        let formatter = crate::output::OutputFormatter::new(None, false, true);

        // Only prompts for fields not provided: physical, logical, tags, criticality, visibility
        let prompter = MockPrompter::new(vec![
            "",    // physical
            "",    // logical
            "",    // tags
            "0.9", // criticality
            "personal",
        ]);

        let params = AddParams {
            type_str: Some("hazard".to_string()),
            content: Some("Preset content".to_string()),
            summary: Some("Preset summary".to_string()),
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: Some(" old-1 ,".into()),
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: Some("linear".into()),
            decay_half_life: None,
            decay_ttl: Some(90),
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        let old = store.get("old-1").await.unwrap();
        assert!(old.is_invalidated());
        let new = store.get(&old.superseded_by.unwrap()).await.unwrap();
        assert_eq!(new.supersedes, ["old-1"]);
        let decay = new.decay.expect("the decay flags are applied");
        assert_eq!(decay.strategy, engramdb::types::DecayStrategy::Linear);
    }

    /// What was typed at the prompts survives a refusal, as a file `add -e`
    /// can read.
    #[tokio::test]
    async fn interactive_add_keeps_the_typed_text_when_the_memory_is_refused() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let mut old =
            engramdb::types::Memory::new(MemoryType::Hazard, "old", "old", Provenance::human());
        old.id = "old-1".into();
        old.visibility = Visibility::Shared;
        store.create(&old).await.unwrap();
        let formatter = crate::output::OutputFormatter::new(None, false, true);
        let prompter = MockPrompter::new(vec![
            "hazard",
            "Typed summary",
            "Typed content",
            "src/**",
            "",
            "one, two",
            "0.9",
            "personal",
        ]);
        let params = AddParams {
            type_str: None,
            content: None,
            summary: None,
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: Some("old-1".into()),
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };
        let error = run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap_err()
            .to_string();
        let (_, path) = error.split_once("your text is kept in ").expect(&error);
        let kept = parse_editor_template(&fs::read_to_string(path).unwrap()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(kept.type_, MemoryType::Hazard);
        assert_eq!(kept.summary, "Typed summary");
        assert_eq!(kept.content, "Typed content");
        assert_eq!(kept.tags, ["one", "two"]);
        assert_eq!(kept.physical, ["src/**"]);
        assert_eq!(kept.visibility, Visibility::Personal);
    }

    #[tokio::test]
    async fn test_interactive_add_with_tags_and_scopes() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let formatter = crate::output::OutputFormatter::new(None, false, true);

        let prompter = MockPrompter::new(vec![
            "convention",
            "Scoped memory",
            "Content here",
            "src/**/*.rs",       // physical
            "auth, database",    // logical (comma-separated)
            "rust, testing, ci", // tags (comma-separated)
            "0.8",
            "shared",
        ]);

        let params = AddParams {
            type_str: None,
            content: None,
            summary: None,
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: None,
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        let ids = store.list_ids().await.unwrap();
        assert_eq!(ids.len(), 1);
        let memory = store.get(&ids[0]).await.unwrap();
        assert_eq!(memory.physical, vec!["src/**/*.rs"]);
        assert_eq!(memory.logical, vec!["auth", "database"]);
        assert_eq!(memory.tags, vec!["rust", "testing", "ci"]);
    }

    #[tokio::test]
    async fn test_interactive_add_criticality_defaults() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let (store, engine) = test_store_and_engine(temp_dir.path(), &registry).await;
        let formatter = crate::output::OutputFormatter::new(None, false, true);

        // For criticality, pass empty string => use default for hazard type (0.95)
        let prompter = MockPrompter::new(vec![
            "hazard",
            "Critical hazard",
            "Don't do this",
            "", // physical
            "", // logical
            "", // tags
            "", // criticality (empty => default for hazard = 0.95)
            "shared",
        ]);

        let params = AddParams {
            type_str: None,
            content: None,
            summary: None,
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: None,
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        let ids = store.list_ids().await.unwrap();
        let memory = store.get(&ids[0]).await.unwrap();
        assert_eq!(memory.criticality, 0.95);
    }

    #[test]
    fn test_parse_editor_template_full() {
        let template = r#"# Type: hazard
# Summary: Use snake_case for variables
# Tags: rust, style
# Physical: src/**/*.rs
# Logical: coding.style
# Criticality: 0.8
# Visibility: shared

Always use snake_case for variable names in Rust code.
This is required by rustfmt and clippy."#;

        let parsed = parse_editor_template(template).unwrap();
        assert_eq!(parsed.type_, MemoryType::Hazard);
        assert_eq!(parsed.summary, "Use snake_case for variables");
        assert_eq!(parsed.tags, vec!["rust", "style"]);
        assert_eq!(parsed.physical, vec!["src/**/*.rs"]);
        assert_eq!(parsed.logical, vec!["coding.style"]);
        assert_eq!(parsed.criticality, 0.8);
        assert_eq!(parsed.visibility, Visibility::Shared);
        assert!(parsed.content.contains("Always use snake_case"));
    }

    #[test]
    fn test_parse_editor_template_minimal() {
        let template = r#"# Type: context
# Summary: Project uses Rust
# Tags:
# Physical:
# Logical:
# Criticality: 0.5
# Visibility: shared

This project is written in Rust."#;

        let parsed = parse_editor_template(template).unwrap();
        assert_eq!(parsed.type_, MemoryType::Context);
        assert_eq!(parsed.summary, "Project uses Rust");
        assert!(parsed.tags.is_empty());
        assert!(parsed.physical.is_empty());
        assert!(parsed.logical.is_empty());
        assert_eq!(parsed.criticality, 0.5);
    }

    #[test]
    fn test_parse_editor_template_missing_summary() {
        let template = r#"# Type: context
# Summary:
# Tags:
# Physical:
# Logical:
# Criticality: 0.5
# Visibility: shared

Content here."#;

        assert!(parse_editor_template(template).is_err());
    }

    #[test]
    fn test_parse_editor_template_missing_content() {
        let template = r#"# Type: context
# Summary: Test summary
# Tags:
# Physical:
# Logical:
# Criticality: 0.5
# Visibility: shared

"#;

        assert!(parse_editor_template(template).is_err());
    }

    #[test]
    fn test_parse_editor_template_multiline_content() {
        let template = r#"# Type: convention
# Summary: Use multiline strings
# Tags:
# Physical:
# Logical:
# Criticality: 0.5
# Visibility: shared

Line 1
Line 2
Line 3"#;

        let parsed = parse_editor_template(template).unwrap();
        assert_eq!(parsed.content, "Line 1\nLine 2\nLine 3");
    }

    #[test]
    fn test_default_criticality_for_type() {
        assert_eq!(default_criticality_for_type(MemoryType::Decision), 0.9);
        assert_eq!(default_criticality_for_type(MemoryType::Convention), 0.7);
        assert_eq!(default_criticality_for_type(MemoryType::Hazard), 0.95);
        assert_eq!(default_criticality_for_type(MemoryType::Context), 0.5);
        assert_eq!(default_criticality_for_type(MemoryType::Intent), 0.6);
        assert_eq!(default_criticality_for_type(MemoryType::Relationship), 0.6);
        assert_eq!(default_criticality_for_type(MemoryType::Debug), 0.4);
        assert_eq!(default_criticality_for_type(MemoryType::Preference), 0.5);
    }

    #[test]
    fn test_editor_splitting_simple_command() {
        let parts = shell_words::split("vim").unwrap();
        assert_eq!(parts, vec!["vim"]);
    }

    #[test]
    fn test_editor_splitting_with_args() {
        let parts = shell_words::split("code --wait").unwrap();
        assert_eq!(parts, vec!["code", "--wait"]);
        let (cmd, args) = parts.split_first().unwrap();
        assert_eq!(*cmd, "code");
        assert_eq!(args, &["--wait"]);
    }

    #[test]
    fn test_editor_splitting_with_quoted_args() {
        let parts = shell_words::split(r#"nano "-w""#).unwrap();
        assert_eq!(parts, vec!["nano", "-w"]);
    }

    #[test]
    fn test_editor_splitting_empty_is_err() {
        // Empty string splits to empty vec — our code checks for this
        let parts = shell_words::split("").unwrap();
        assert!(parts.is_empty());
        assert!(parts.split_first().is_none());
    }

    #[test]
    fn test_editor_splitting_unmatched_quote() {
        // Unmatched quotes should be an error
        let result = shell_words::split("vim 'unterminated");
        assert!(result.is_err());
    }

    // =================================================================
    // Command-tier snapshots
    //
    // The `test_interactive_add_*` tests above assert store *state* — that the
    // answers ended up on the memory. These assert the other half: the
    // dialogue the user was actually shown. Prompt wording, the memory-type
    // option list, and the type-derived criticality default all reach the
    // terminal through `inquire`, never through the formatter, so no renderer
    // snapshot can see them. See `crate::testutil` for why this tier exists.
    // =================================================================

    use crate::testutil::{capturing_plain, interaction, snap_command, TempProject};

    /// Every field left unset, so `AddParams` is all-empty and each prompt
    /// fires. Tests override only the fields they pre-supply.
    fn snap_params() -> AddParams {
        AddParams {
            type_str: None,
            content: None,
            summary: None,
            title: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: None,
            confidence: 0.8,
            details: None,
            visibility_str: None,
            supersedes: None,
            audience: vec![],
            epistemic: None,
            premise: None,
            invalidated_by: vec![],
            origin_task: None,
            generality: None,
            valid_from: None,
            decay_strategy: None,
            decay_half_life: None,
            decay_ttl: None,
            decay_floor: None,
            interactive: true,
            editor: false,
            details_file: None,
        }
    }

    /// Nothing pre-supplied: all eight prompts, in the order the flow asks
    /// them. The criticality answer is deliberately blank so the transcript
    /// records the default `hazard` derives (0.95) rather than a typed number.
    #[tokio::test]
    async fn snap_add_interactive_full() {
        let p = TempProject::new();
        let (store, engine) = test_store_and_engine(p.path(), &p.registry).await;

        let prompter = MockPrompter::new(vec![
            "hazard",
            "Blocking inside the daemon socket loop deadlocks every session",
            "Never call block_on from serve_connection; spawn the work onto the runtime instead.",
            "src/daemon/**/*.rs",
            "daemon.concurrency, runtime",
            "daemon, tokio",
            "", // criticality: accept the hazard default
            "shared",
        ]);
        let (formatter, cap) = capturing_plain();

        run_interactive_mode(&store, snap_params(), None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        snap_command(
            "add_interactive_full",
            p.path(),
            interaction(&prompter, &cap),
        );
    }

    /// Type, summary and criticality arrive as flags. The assertion is the
    /// *absence* of their prompts: the transcript opens at "Content".
    #[tokio::test]
    async fn snap_add_interactive_partial() {
        let p = TempProject::new();
        let (store, engine) = test_store_and_engine(p.path(), &p.registry).await;

        let prompter = MockPrompter::new(vec![
            "Regenerate with `cargo insta test --accept`; never hand-edit a .snap file.",
            "crates/engram-cli/tests/snapshots/**",
            "testing.snapshots",
            "insta, testing",
            "shared",
        ]);
        let (formatter, cap) = capturing_plain();

        let params = AddParams {
            type_str: Some("convention".to_string()),
            summary: Some("Snapshot files are generated, not edited by hand".to_string()),
            criticality: Some(0.7),
            ..snap_params()
        };

        run_interactive_mode(&store, params, None, &formatter, &engine, &prompter)
            .await
            .unwrap();

        snap_command(
            "add_interactive_partial",
            p.path(),
            interaction(&prompter, &cap),
        );
    }

    /// An answer that is not one of the offered memory types. `select` records
    /// the exchange before `parse_memory_type` rejects it, so the transcript
    /// shows both the option list the user was given and what they picked —
    /// which is what makes the error message readable.
    #[tokio::test]
    async fn snap_add_interactive_invalid_type() {
        let p = TempProject::new();
        let (store, engine) = test_store_and_engine(p.path(), &p.registry).await;

        let prompter = MockPrompter::new(vec!["blueprint"]);
        let (formatter, cap) = capturing_plain();

        let err = run_interactive_mode(&store, snap_params(), None, &formatter, &engine, &prompter)
            .await
            .unwrap_err();

        snap_command(
            "add_interactive_invalid_type",
            p.path(),
            format!("{}--- error ---\n{err}\n", interaction(&prompter, &cap)),
        );
    }

    /// A prompter that errors mid-flow must abort without half-creating.
    ///
    /// **This does not document what a real user sees for a bad criticality.**
    /// `InquirePrompter` installs a validator, so `1.5` makes the terminal
    /// re-ask; only `MockPrompter::float_validated` turns it into an `Err`.
    /// What the case really pins is the propagation path — any prompter
    /// failure (a validator giving up, EOF, an interrupt) aborts
    /// `run_interactive_mode` after the answers already given, and the store
    /// is left untouched. The out-of-range value is just the cheapest way to
    /// make a prompter fail partway through.
    #[tokio::test]
    async fn snap_add_interactive_prompter_error_aborts() {
        let p = TempProject::new();
        let (store, engine) = test_store_and_engine(p.path(), &p.registry).await;

        let prompter = MockPrompter::new(vec![
            "context",
            "The web sandbox needs an ONNX runtime staged before any build",
            "Export ORT_STRATEGY=system and ORT_LIB_LOCATION before cargo build.",
            "", // physical
            "", // logical
            "", // tags
            "1.5",
        ]);
        let (formatter, cap) = capturing_plain();

        let err = run_interactive_mode(&store, snap_params(), None, &formatter, &engine, &prompter)
            .await
            .unwrap_err();

        snap_command(
            "add_interactive_prompter_error_aborts",
            p.path(),
            format!("{}--- error ---\n{err}\n", interaction(&prompter, &cap)),
        );
        assert!(
            store.list_ids().await.unwrap().is_empty(),
            "an aborted interactive add must not leave a partial memory behind"
        );
    }

    /// A `--supersedes` id that matches no memory fails the add (nothing is
    /// written) instead of being stored verbatim.
    #[tokio::test]
    async fn snap_add_supersedes_unknown_id() {
        let p = TempProject::new();
        let (store, engine) = test_store_and_engine(p.path(), &p.registry).await;
        let (formatter, cap) = capturing_plain();

        let params = AddParams {
            type_str: Some("decision".to_string()),
            summary: Some("Replaces a memory that does not exist".to_string()),
            content: Some("Supersedes nothing".to_string()),
            criticality: Some(0.5),
            supersedes: Some("no-such-memory".to_string()),
            interactive: false,
            ..snap_params()
        };
        let err = run_direct_mode(&store, params, None, &formatter, &engine)
            .await
            .unwrap_err();

        snap_command(
            "add_supersedes_unknown_id",
            p.path(),
            format!("{}--- error ---\n{err:#}\n", cap.transcript()),
        );
        assert!(store.list_ids().await.unwrap().is_empty());
    }
}
