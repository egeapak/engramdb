//! Set up Claude Code integration for the current project.

use crate::output::OutputFormatter;
use anyhow::{anyhow, Context, Result};
use engramdb::storage::transcripts::{claude_home, claude_user_json};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

const ENGRAM_MD_CONTENT: &str = r#"# EngramDB

This project uses EngramDB for persistent agent memory.

- **Expand surfaced memories** — memories surfaced at session start, on your
  prompt or before an edit carry an `id:`. A preview cut short says so; `get`
  that id for the full text. Pass the same id to `challenge` or `update`.
- **Query before answering or modifying** — `query` with `mode: "rank"` for
  context relevance; `mode: "filter"` for specific-term lookup. Declare your
  situation (`situation: "debugging"` or `"design_choice"`) when it fits —
  it reweights what surfaces.
- **Store after discovering** — `create` after discovering patterns,
  decisions, hazards, or conventions. For decisions, state the premise
  ("because C") and what would invalidate it (`premise`, `invalidated_by`).
  For task-specific choices, set `origin_task` and `generality: "task"`.
- **Save what cost you effort** — when a command failed and finding the cause
  took more than one try, and nothing in the repo or the error message states
  that cause, `create` a hazard before you report back: the command, the
  symptom, the cause and the fix. Save it yourself rather than offering to,
  unless the user asked you not to save memories. Skip it when the docs or the
  error already said what to do, or when the fix was a change to the code.
- **Where to save** — project facts, conventions, hazards and decisions go to
  EngramDB `create`, including when the user says "remember". Claude Code's
  auto-memory is private to one machine and invisible to `query` and to
  collaborators; keep it for personal collaboration preferences.
- **Keep memories honest** — `challenge` a memory as soon as a source states
  the opposite: the user saying it is outdated (even if the code still
  matches it), or a file you read (a dated doc, a dependency pin, existing code
  doing what it forbids; pass `source_file`). Don't wait for the user to
  confirm a file-based conflict, and work from the newer source. Not a
  conflict: code the memory itself calls legacy or an exception, or a source
  that is clearly older than the memory (an undated source still counts).
  `update` it
  (or `create` with `supersedes`) when you know the replacement. `verify` a memory
  you've confirmed against the code; prefer `resolve` with `invalidate`
  over `delete` when something *was* true but no longer is (history stays).
- **Bound your work** — declare `task_current` when starting focused work;
  call `task_complete` when it ships so task-scoped memories retire.
- **Deferred tools** — if a memory tool is deferred, load it with ToolSearch
  `select:<tool name>` before calling it.
"#;

const ENGRAM_MD_REF: &str = "@ENGRAM.md";

/// MCP tool suffixes that need permission entries.
///
/// Must cover **every** tool the MCP server exposes — a missing entry means a
/// permission prompt on every invocation of that tool. Pinned against the
/// server's actual tool router by `mcp_tool_suffixes_match_server_tools`.
const MCP_TOOL_SUFFIXES: &[&str] = &[
    "query",
    "create",
    "get",
    "list",
    "update",
    "delete",
    "challenge",
    "resolve",
    "verify",
    "link",
    "unlink",
    "link_status",
    "task_current",
    "task_complete",
    "review",
    "stats",
    "config",
    "doctor",
    "gc",
    "reindex",
    "compress_candidates",
    "compress_apply",
    "projects_list",
    "projects_info",
    "harvest_list",
    "harvest_show",
    "harvest_search",
    "harvest_mark",
    "harvest_ledger",
    "handoff_save",
    "handoff_load",
    "handoff_list",
    "handoff_close",
];

/// MCP tool suffixes that were removed or renamed and must be stripped from
/// existing settings.json permission lists during setup. Without this cleanup,
/// stale allowlist entries under the old names silently stop matching the
/// current tools and the user gets a permission prompt every invocation.
const STALE_MCP_TOOL_SUFFIXES: &[&str] = &["search", "retrieve"];

/// MCP tools that still exist but are no longer approved automatically, so
/// an approval written by an earlier `setup` is removed.
///
/// `projects_link` / `projects_unlink` change which projects share past
/// conversations. That is a rare decision and the user's: with these gone
/// from the allow list, Claude Code asks before an agent links a project.
/// Kept apart from [`STALE_MCP_TOOL_SUFFIXES`], whose tools no longer exist.
const NO_LONGER_AUTO_APPROVED_SUFFIXES: &[&str] = &["projects_link", "projects_unlink"];

/// The handoff tools the PreToolUse hook adds the session id to and the
/// PostToolUse hook records, under both server names. Exact names, so the
/// matcher stays an exact list rather than a regular expression.
const HANDOFF_TOOL_MATCHER: &str = "mcp__plugin_engram_memory__handoff_save|\
mcp__plugin_engram_memory__handoff_load|mcp__engramdb__handoff_save|mcp__engramdb__handoff_load";

/// Tool prefix when engramdb is installed as a Claude Code plugin.
const PLUGIN_MCP_PREFIX: &str = "mcp__plugin_engram_memory__";

/// Tool prefix when engramdb MCP is configured in settings.json.
const SETTINGS_MCP_PREFIX: &str = "mcp__engramdb__";

/// Resolve the base directory for `.claude/` files and `ENGRAM.md`.
///
/// - Default: `<project>/.claude/` for settings, `<project>/ENGRAM.md` for directives
/// - `--global`: Claude Code's config directory (`CLAUDE_CONFIG_DIR`, else
///   `~/.claude/`) for everything
/// - `--claude-dir <path>`: custom override (useful for testing)
fn resolve_claude_dir(
    project_dir: &Path,
    global: bool,
    claude_dir_override: Option<&Path>,
) -> Result<PathBuf> {
    Ok(match claude_dir_override {
        Some(dir) => dir.to_path_buf(),
        None if global => claude_home()?,
        None => project_dir.join(".claude"),
    })
}

/// Run the setup command.
///
/// Configures Claude Code integration by:
/// 1. Installing the engramdb plugin (or falling back to hooks + MCP in settings.json)
/// 2. Writing ENGRAM.md with agent directives
/// 3. Adding @ENGRAM.md reference to CLAUDE.md
pub async fn run_setup(
    project_dir: &Path,
    no_plugin: bool,
    global: bool,
    dry_run: bool,
    claude_dir_override: Option<&Path>,
    formatter: &OutputFormatter,
) -> Result<()> {
    run_setup_inner(
        project_dir,
        no_plugin,
        global,
        dry_run,
        claude_dir_override,
        None,
        formatter,
    )
    .await
}

async fn run_setup_inner(
    project_dir: &Path,
    no_plugin: bool,
    global: bool,
    dry_run: bool,
    claude_dir_override: Option<&Path>,
    plugins_dir_override: Option<&Path>,
    formatter: &OutputFormatter,
) -> Result<()> {
    let claude_dir = resolve_claude_dir(project_dir, global, claude_dir_override)?;
    // Where Claude Code reads MCP servers from: `<project>/.mcp.json` for
    // project scope, `~/.claude.json` (or the one in `CLAUDE_CONFIG_DIR`) for
    // user scope. (NOT settings.json —
    // an entry there is silently ignored, and the repo's own doctor checks
    // `.mcp.json`.) With a --claude-dir override, keep the file inside the
    // override so tests stay hermetic.
    let mcp_json_name = if global { ".claude.json" } else { ".mcp.json" };
    let mcp_json_path = if let Some(dir) = claude_dir_override {
        dir.join(mcp_json_name)
    } else if global {
        claude_user_json()?
    } else {
        project_dir.join(mcp_json_name)
    };
    let mut any_changes = false;

    // Step 1: Plugin install (or hooks + MCP fallback)
    // If the plugin already serves this scope, skip hooks/MCP to avoid
    // duplicate hooks and MCP servers. One installed for another project does
    // not serve this one.
    let scope = (!global).then_some(project_dir);
    let plugin_active = if is_plugin_installed_in(plugins_dir_override, scope) {
        formatter.print_message("Plugin already installed — skipping hooks and MCP setup.");
        true
    } else if global && !no_plugin {
        let plugin_installed = try_install_plugin(dry_run, plugins_dir_override, formatter);
        if !plugin_installed {
            any_changes |= install_settings_fallback(&claude_dir, dry_run, formatter)?;
            any_changes |= install_mcp_json(&mcp_json_path, dry_run, formatter)?;
            false
        } else {
            any_changes = true;
            true
        }
    } else {
        any_changes |= install_settings_fallback(&claude_dir, dry_run, formatter)?;
        any_changes |= install_mcp_json(&mcp_json_path, dry_run, formatter)?;
        false
    };

    // Step 1b: Ensure MCP tool permissions
    let mcp_prefix = if plugin_active {
        PLUGIN_MCP_PREFIX
    } else {
        SETTINGS_MCP_PREFIX
    };
    any_changes |= ensure_mcp_permissions(&claude_dir, mcp_prefix, dry_run, formatter)?;

    // Step 2: Write ENGRAM.md (same dir as CLAUDE.md so @ENGRAM.md resolves)
    any_changes |= write_engram_md(&claude_dir, dry_run, formatter)?;

    // Step 3: Update CLAUDE.md with @ENGRAM.md reference
    any_changes |= update_claude_md(&claude_dir, dry_run, formatter)?;

    if !any_changes {
        formatter.print_message("Everything is already set up. Nothing to do.");
    }

    Ok(())
}

/// Whether the engramdb plugin is already installed for `project` (`None` =
/// for every project, what `--global` sets up).
///
/// When `plugins_dir` is `None`, reads Claude Code's own config directory.
fn is_plugin_installed_in(plugins_dir: Option<&Path>, project: Option<&Path>) -> bool {
    let home = match plugins_dir {
        Some(dir) => dir.parent().map(Path::to_path_buf),
        None => claude_home().ok(),
    };
    home.is_some_and(|home| engramdb::ops::claude_code::plugin_serves(&home, project))
}

/// What the fallback does: hooks go to settings.json, but the MCP server entry
/// goes to `~/.claude.json` (Claude Code reads a user-scope server nowhere
/// else). Only `setup --global` tries the plugin, so the fallback is user scope.
const FALLBACK_NO_CLI: &str = "Claude CLI not found, falling back to writing the hooks to settings.json and the MCP server entry to Claude Code's .claude.json.";

/// The plugin-install failure line, with the CLI's first stderr line (it used
/// to be swallowed, hiding why the fallback ran).
fn install_failed_message(reason: Option<&str>) -> String {
    let reason = reason
        .map(|r| {
            engramdb::storage::transcripts::sanitize_one_line(r.trim())
                .chars()
                .take(200)
                .collect::<String>()
        })
        .filter(|r| !r.is_empty());
    let reason = reason.map(|r| format!(" ({r})")).unwrap_or_default();
    format!(
        "Plugin install failed{reason}, falling back to writing the hooks to settings.json and the MCP server entry to Claude Code's .claude.json."
    )
}

/// The marketplace the plugin is published in (`.claude-plugin/marketplace.json`).
const PLUGIN_MARKETPLACE_SOURCE: &str = "egeapak/engramdb";
/// The plugin as `<plugin>@<marketplace>` (`.claude-plugin/plugin.json` is
/// named `engram`, the marketplace `engramdb`).
const PLUGIN_ID: &str = "engram@engramdb";

/// Try to install the plugin with the `claude` CLI: `claude plugin
/// marketplace add egeapak/engramdb`, then `claude plugin install
/// engram@engramdb` (the CLI form of the documented `/plugin` commands).
///
/// Returns true only when the install exited successfully **and** Claude
/// Code's `installed_plugins.json` now lists the plugin: a true answer makes
/// `setup` skip writing the hooks and the MCP entry, so it must not rest on
/// the wording of an error message. Every other outcome (no CLI, a failed
/// command, an install the registry does not show) returns false and `setup`
/// writes the fallback.
fn try_install_plugin(
    dry_run: bool,
    plugins_dir: Option<&Path>,
    formatter: &OutputFormatter,
) -> bool {
    try_install_plugin_with(
        std::ffi::OsStr::new("claude"),
        dry_run,
        plugins_dir,
        formatter,
    )
}

/// [`try_install_plugin`] with the `claude` program named (tests pass a
/// stand-in script).
fn try_install_plugin_with(
    claude: &std::ffi::OsStr,
    dry_run: bool,
    plugins_dir: Option<&Path>,
    formatter: &OutputFormatter,
) -> bool {
    let claude_available = Command::new(claude)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    if !claude_available {
        formatter.print_message(FALLBACK_NO_CLI);
        return false;
    }

    if dry_run {
        formatter.print_message(&format!(
            "Would install the plugin via `claude plugin marketplace add {PLUGIN_MARKETPLACE_SOURCE}` and `claude plugin install {PLUGIN_ID}`."
        ));
        return true;
    }

    // Adding a marketplace that is already added fails on some CLI
    // versions; the install below decides, so this outcome is only logged.
    match Command::new(claude)
        .args(["plugin", "marketplace", "add", PLUGIN_MARKETPLACE_SOURCE])
        .output()
    {
        Ok(o) if !o.status.success() => tracing::debug!(
            "claude plugin marketplace add: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ),
        Ok(_) => {}
        Err(e) => tracing::debug!("claude plugin marketplace add: {e}"),
    }

    let result = Command::new(claude)
        .args(["plugin", "install", PLUGIN_ID])
        .output();

    match result {
        Ok(output) if output.status.success() => {
            // Only `--global` installs it.
            if is_plugin_installed_in(plugins_dir, None) {
                formatter.print_success("Installed the engram plugin.");
                true
            } else {
                formatter.print_message(&install_failed_message(Some(
                    "the install reported success but Claude Code does not list the plugin as enabled for every project",
                )));
                false
            }
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            formatter.print_message(&install_failed_message(stderr.lines().next()));
            false
        }
        Err(e) => {
            formatter.print_message(&install_failed_message(Some(&e.to_string())));
            false
        }
    }
}

/// Human-readable JSON type name for error messages.
fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Error for a settings.json key that has the wrong JSON type. Names the file
/// and the offending key so the user can fix it by hand.
fn shape_error(
    settings_path: &Path,
    key_path: &str,
    expected: &str,
    found: &Value,
) -> anyhow::Error {
    anyhow!(
        "{}: expected \"{key_path}\" to be a JSON {expected}, found {} — fix or remove the key and re-run engramdb setup",
        settings_path.display(),
        json_type_name(found)
    )
}

/// True if a value is semantically empty (null, `[]`, or `{}`) and therefore
/// safe to replace with a freshly shaped container without losing user data.
fn is_semantically_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(arr) => arr.is_empty(),
        Value::Object(obj) => obj.is_empty(),
        _ => false,
    }
}

/// Read and parse settings.json, validating that the top level is a JSON
/// object we can merge into. A missing file yields an empty object. Also
/// returns the exact bytes parsed (`None`: no file), so a write can tell
/// whether another program changed the file meanwhile.
fn read_settings_snapshot(settings_path: &Path) -> Result<(Value, Option<Vec<u8>>)> {
    let raw = read_raw(settings_path)?;
    Ok((parse_settings(settings_path, raw.as_deref())?, raw))
}

/// The file's bytes, `None` when it does not exist (a dangling symlink
/// included; [`write_atomic`] refuses that one).
fn read_raw(path: &Path) -> Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("failed to read {}", path.display())),
    }
}

fn parse_settings(settings_path: &Path, raw: Option<&[u8]>) -> Result<Value> {
    let settings: Value = match raw {
        Some(bytes) => {
            let content = std::str::from_utf8(bytes)
                .with_context(|| format!("failed to read {}", settings_path.display()))?;
            serde_json::from_str(content).with_context(|| {
                format!(
                    "{}: not valid JSON — fix the file and re-run engramdb setup",
                    settings_path.display()
                )
            })?
        }
        None => json!({}),
    };

    if !settings.is_object() {
        return Err(anyhow!(
            "{}: expected the top-level value to be a JSON object, found {} — fix the file and re-run engramdb setup",
            settings_path.display(),
            json_type_name(&settings)
        ));
    }
    Ok(settings)
}

/// Borrow the top-level settings object, erroring (not panicking) if the
/// value is not a JSON object.
fn settings_object_mut<'a>(
    settings: &'a mut Value,
    settings_path: &Path,
) -> Result<&'a mut serde_json::Map<String, Value>> {
    match settings {
        Value::Object(map) => Ok(map),
        other => Err(anyhow!(
            "{}: expected the top-level value to be a JSON object, found {} — fix the file and re-run engramdb setup",
            settings_path.display(),
            json_type_name(other)
        )),
    }
}

/// Get-or-create `parent[key]` as a JSON object. A missing key is inserted as
/// `{}`; a semantically empty value (null, `[]`, `{}`) is repaired to `{}`;
/// any other non-object type is a hard error naming the key.
fn ensure_object_entry<'a>(
    parent: &'a mut serde_json::Map<String, Value>,
    key: &str,
    key_path: &str,
    settings_path: &Path,
) -> Result<&'a mut serde_json::Map<String, Value>> {
    let slot = parent.entry(key).or_insert_with(|| json!({}));
    if !slot.is_object() && is_semantically_empty(slot) {
        *slot = json!({});
    }
    match slot {
        Value::Object(map) => Ok(map),
        other => Err(shape_error(settings_path, key_path, "object", other)),
    }
}

/// Get-or-create `parent[key]` as a JSON array. A missing key is inserted as
/// `[]`; a semantically empty value (null, `[]`, `{}`) is repaired to `[]`;
/// any other non-array type is a hard error naming the key.
fn ensure_array_entry<'a>(
    parent: &'a mut serde_json::Map<String, Value>,
    key: &str,
    key_path: &str,
    settings_path: &Path,
) -> Result<&'a mut Vec<Value>> {
    let slot = parent.entry(key).or_insert_with(|| json!([]));
    if !slot.is_array() && is_semantically_empty(slot) {
        *slot = json!([]);
    }
    match slot {
        Value::Array(arr) => Ok(arr),
        other => Err(shape_error(settings_path, key_path, "array", other)),
    }
}

/// Atomically replace `path` with `contents`: write a temp file in the same
/// directory, then rename it over the target. A crash mid-write can therefore
/// never leave a truncated or corrupt settings.json behind.
///
/// - **Symlinks are followed**: a `settings.json` or `~/.claude.json` that is
///   a link (a dotfiles checkout) has its *target* replaced, and the link
///   stays a link. A dangling link is an error naming both paths; it is never
///   replaced by a regular file.
/// - **The mode is kept**: the temp file is created `0600` and given the
///   existing target's permissions before the rename, so a `0600`
///   `~/.claude.json` (it holds other tools' tokens) stays `0600`. A new file
///   is `0600` when it is `.claude.json`, else `0644`. Ownership is not
///   copied: `setup` runs as the user who owns these files, and a root-run
///   `setup` over another user's home is out of scope.
fn write_atomic(path: &Path, contents: &str) -> Result<()> {
    let target = write_target(path)?;
    let dir = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("settings.json")
        .to_string();
    // The pid alone collides across retries in one process; the suffix makes
    // `create_new` the only thing that can fail on a name clash.
    let suffix = {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default(),
        );
        h.finish()
    };
    let tmp_path = dir.join(format!(
        ".{file_name}.{}.{suffix:016x}.tmp",
        std::process::id()
    ));
    let existing = std::fs::metadata(&target).ok().map(|m| m.permissions());

    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut file = create_private(&tmp_path)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        drop(file);
        match existing {
            Some(perms) => std::fs::set_permissions(&tmp_path, perms)?,
            None => set_new_file_mode(&tmp_path, &file_name)?,
        }
        std::fs::rename(&tmp_path, &target)
    })()
    .with_context(|| format!("failed to write {}", target.display()));
    if result.is_err() {
        // Best-effort cleanup; never leave a temp file lying around.
        let _ = std::fs::remove_file(&tmp_path);
    }
    result
}

/// The file a write to `path` must replace: `path` itself, or what it links
/// to. A dangling link is an error.
fn write_target(path: &Path) -> Result<PathBuf> {
    if !path.is_symlink() {
        return Ok(path.to_path_buf());
    }
    std::fs::canonicalize(path).map_err(|_| {
        let to = std::fs::read_link(path)
            .map(|t| t.display().to_string())
            .unwrap_or_else(|_| "?".to_string());
        anyhow!(
            "{} is a symlink to {to}, which does not exist — create the target or remove the link, then re-run engramdb setup",
            path.display()
        )
    })
}

/// Create `path` new (never through an existing file or link), `0600` on Unix.
fn create_private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// The mode of a file `setup` creates: `0600` for `.claude.json`, else `0644`.
fn set_new_file_mode(path: &Path, file_name: &str) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if file_name == ".claude.json" {
            0o600
        } else {
            0o644
        };
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, file_name);
        Ok(())
    }
}

/// Write `value` (merged from the bytes `seen`) to `path`, unless another
/// program changed the file since `seen` was read: then redo the merge once
/// from the current contents (`remerge`, returning whether it changed
/// anything). A second change is an error.
///
/// This narrows the lost-update race to the moment between the last re-read
/// and the rename; it cannot remove it, because Claude Code takes no lock this
/// process could share.
fn write_merged(
    path: &Path,
    seen: Option<Vec<u8>>,
    value: Value,
    remerge: impl Fn(&mut Value) -> Result<bool>,
) -> Result<()> {
    let (mut seen, mut value) = (seen, value);
    for attempt in 0..2 {
        #[cfg(test)]
        test_hooks::before_commit(path);
        let now = read_raw(path)?;
        if now == seen {
            return write_atomic(path, &serde_json::to_string_pretty(&value)?);
        }
        if attempt == 1 {
            break;
        }
        let mut fresh = parse_settings(path, now.as_deref())?;
        if !remerge(&mut fresh)? {
            // The other program's version already has everything we add.
            return Ok(());
        }
        (seen, value) = (now, fresh);
    }
    Err(anyhow!(
        "{} is being modified by another program; re-run `engramdb setup`",
        path.display()
    ))
}

/// A hook run before each re-read in [`write_merged`], so a test can change
/// the file underneath a write.
#[cfg(test)]
mod test_hooks {
    use std::cell::RefCell;
    use std::path::Path;

    type Hook = Box<dyn FnMut(&Path)>;
    thread_local! {
        static BEFORE_COMMIT: RefCell<Option<Hook>> = RefCell::new(None);
    }

    pub(super) fn set(hook: impl FnMut(&Path) + 'static) {
        BEFORE_COMMIT.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
    }

    pub(super) fn before_commit(path: &Path) {
        BEFORE_COMMIT.with(|h| {
            if let Some(hook) = h.borrow_mut().as_mut() {
                hook(path);
            }
        });
    }
}

/// Write hook config into settings.json (merge strategy).
///
/// The MCP server entry is NOT written here: Claude Code does not read
/// `mcpServers` from settings.json — project-scope servers live in
/// `<project>/.mcp.json` and user-scope ones in `~/.claude.json` (see
/// [`install_mcp_json`]). A `mcpServers.engramdb` entry that an older
/// engramdb setup wrote into settings.json is removed (exact match only) so
/// the dead entry doesn't linger.
fn install_settings_fallback(
    claude_dir: &Path,
    dry_run: bool,
    formatter: &OutputFormatter,
) -> Result<bool> {
    let settings_path = claude_dir.join("settings.json");

    let (mut settings, seen) = read_settings_snapshot(&settings_path)?;
    let changed = merge_hooks(&mut settings, &settings_path)?;

    if !changed {
        formatter.print_message("Hooks already configured in settings.json.");
        return Ok(false);
    }

    if dry_run {
        formatter.print_message("Would add hooks to settings.json.");
        return Ok(true);
    }

    std::fs::create_dir_all(claude_dir)?;
    write_merged(&settings_path, seen, settings, |fresh| {
        merge_hooks(fresh, &settings_path)
    })?;
    formatter.print_success("Added hooks to settings.json.");
    Ok(true)
}

/// Add every hook entry `setup` writes to `settings`, and drop the stale MCP
/// entry an older setup wrote there. Returns whether anything changed.
fn merge_hooks(settings: &mut Value, settings_path: &Path) -> Result<bool> {
    let mut changed = false;

    // --- Hooks ---
    let root = settings_object_mut(settings, settings_path)?;
    let hooks = ensure_object_entry(root, "hooks", "hooks", settings_path)?;

    changed |= ensure_hook_entry(
        hooks,
        "PreToolUse",
        json!({
            "matcher": format!("Read|Write|Edit|{HANDOFF_TOOL_MATCHER}"),
            "hooks": [{
                "type": "command",
                "command": "engramdb hook pre-tool-use --dir ."
            }]
        }),
        "engramdb hook pre-tool-use",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "SessionStart",
        json!({
            "hooks": [{
                "type": "command",
                "command": "engramdb hook session-start --dir ."
            }]
        }),
        "engramdb hook session-start",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "UserPromptSubmit",
        json!({
            "hooks": [{
                "type": "command",
                "command": "engramdb hook user-prompt-submit --dir ."
            }]
        }),
        "engramdb hook user-prompt-submit",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "PostToolUse",
        json!({
            "matcher": format!("Write|Edit|MultiEdit|Bash|{HANDOFF_TOOL_MATCHER}"),
            "hooks": [{
                "type": "command",
                "command": "engramdb hook post-tool-use --dir ."
            }]
        }),
        "engramdb hook post-tool-use",
        settings_path,
    )?;
    // Installs from before the retried-command prompt matched only file edits.
    changed |= ensure_matcher_includes(hooks, "PostToolUse", "engramdb hook post-tool-use", "Bash");
    // Installs from before the handoff hooks (session id, save and load
    // record) matched no MCP tool.
    for tool in HANDOFF_TOOL_MATCHER.split('|') {
        changed |= ensure_matcher_includes(hooks, "PreToolUse", "engramdb hook pre-tool-use", tool);
        changed |=
            ensure_matcher_includes(hooks, "PostToolUse", "engramdb hook post-tool-use", tool);
    }

    changed |= ensure_hook_entry(
        hooks,
        "PostToolUseFailure",
        json!({
            "matcher": "Bash",
            "hooks": [{
                "type": "command",
                "command": "engramdb hook post-tool-use --dir ."
            }]
        }),
        "engramdb hook post-tool-use",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "SessionEnd",
        json!({
            "hooks": [{
                "type": "command",
                "command": "engramdb hook session-end --dir ."
            }]
        }),
        "engramdb hook session-end",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "PreCompact",
        json!({
            "hooks": [{
                "type": "command",
                "command": "engramdb hook pre-compact --dir ."
            }]
        }),
        "engramdb hook pre-compact",
        settings_path,
    )?;

    changed |= ensure_hook_entry(
        hooks,
        "Stop",
        json!({
            "hooks": [{
                "type": "command",
                "command": "engramdb hook stop --dir ."
            }]
        }),
        "engramdb hook stop",
        settings_path,
    )?;

    // --- Migrate away a stale MCP entry this tool used to write here ---
    changed |= remove_stale_mcp_server(settings);

    Ok(changed)
}

/// The MCP server entry `engramdb setup` registers.
fn engramdb_mcp_entry() -> Value {
    json!({
        "command": "engramdb",
        "args": ["serve", "--dir", "."]
    })
}

/// Remove a `mcpServers.engramdb` entry that an older engramdb setup wrote
/// into settings.json (where Claude Code never reads it). Only the exact
/// entry this tool writes is removed — anything user-modified is left alone.
/// Returns true if the entry was removed.
fn remove_stale_mcp_server(settings: &mut Value) -> bool {
    let Some(mcp_servers) = settings
        .get_mut("mcpServers")
        .and_then(|v| v.as_object_mut())
    else {
        return false;
    };
    if mcp_servers.get("engramdb") == Some(&engramdb_mcp_entry()) {
        mcp_servers.remove("engramdb");
        return true;
    }
    false
}

/// Register the engramdb MCP server in the file Claude Code actually reads:
/// `<project>/.mcp.json` (project scope) or `~/.claude.json` (user scope).
/// Merge strategy — everything else in the file is preserved; an existing
/// `engramdb` entry (even user-modified) is left untouched.
fn install_mcp_json(
    mcp_json_path: &Path,
    dry_run: bool,
    formatter: &OutputFormatter,
) -> Result<bool> {
    let (mut root, seen) = read_settings_snapshot(mcp_json_path)?;
    if !merge_mcp_entry(&mut root, mcp_json_path)? {
        return Ok(false);
    }

    if dry_run {
        formatter.print_message(&format!(
            "Would register the engramdb MCP server in {}.",
            mcp_json_path.display()
        ));
        return Ok(true);
    }

    if let Some(parent) = mcp_json_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    write_merged(mcp_json_path, seen, root, |fresh| {
        merge_mcp_entry(fresh, mcp_json_path)
    })?;
    formatter.print_success(&format!(
        "Registered the engramdb MCP server in {}.",
        mcp_json_path.display()
    ));
    Ok(true)
}

/// Insert the engramdb MCP server entry unless one (even user-modified) is
/// there. Returns whether it was inserted.
fn merge_mcp_entry(root: &mut Value, mcp_json_path: &Path) -> Result<bool> {
    let root_map = settings_object_mut(root, mcp_json_path)?;
    let mcp_servers = ensure_object_entry(root_map, "mcpServers", "mcpServers", mcp_json_path)?;
    if mcp_servers.get("engramdb").is_some() {
        return Ok(false);
    }
    mcp_servers.insert("engramdb".to_string(), engramdb_mcp_entry());
    Ok(true)
}

/// Ensure a hook entry exists in the given event array, matched by command substring.
/// Foreign elements of unexpected types (non-objects, objects without a
/// `hooks` array) are left untouched and skipped during matching.
/// Returns true if a new entry was added.
fn ensure_hook_entry(
    hooks: &mut serde_json::Map<String, Value>,
    event: &str,
    entry: Value,
    match_command: &str,
    settings_path: &Path,
) -> Result<bool> {
    let event_array = ensure_array_entry(hooks, event, &format!("hooks.{event}"), settings_path)?;

    let already_exists = event_array.iter().any(|e| {
        if let Some(inner_hooks) = e.get("hooks").and_then(|h| h.as_array()) {
            inner_hooks.iter().any(|h| {
                h.get("command")
                    .and_then(|c| c.as_str())
                    .map(|c| c.contains(match_command))
                    .unwrap_or(false)
            })
        } else {
            false
        }
    });

    if already_exists {
        return Ok(false);
    }

    event_array.push(entry);
    Ok(true)
}

/// Add `tool` to the matcher of this event's entry that runs `match_command`,
/// when the entry exists without it. Returns whether anything changed.
fn ensure_matcher_includes(
    hooks: &mut serde_json::Map<String, Value>,
    event: &str,
    match_command: &str,
    tool: &str,
) -> bool {
    let Some(entries) = hooks.get_mut(event).and_then(|v| v.as_array_mut()) else {
        return false;
    };
    let mut changed = false;
    for entry in entries {
        let runs_command = entry
            .get("hooks")
            .and_then(|h| h.as_array())
            .is_some_and(|inner| {
                inner.iter().any(|h| {
                    h.get("command")
                        .and_then(|c| c.as_str())
                        .is_some_and(|c| c.contains(match_command))
                })
            });
        let Some(matcher) = entry.get("matcher").and_then(|m| m.as_str()) else {
            continue;
        };
        // An empty matcher, `*` or a regular expression already matches
        // more than a plain list; appending `|tool` would turn it into an
        // exact-name list (or a broken expression) and narrow it.
        let plain_list = !matcher.is_empty()
            && matcher
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '|');
        if runs_command && plain_list && !matcher.split('|').any(|m| m == tool) {
            let widened = format!("{matcher}|{tool}");
            entry["matcher"] = Value::String(widened);
            changed = true;
        }
    }
    changed
}

/// Ensure MCP tool permissions are present in settings.json.
/// Uses the given prefix (plugin or settings MCP) to generate permission entries.
/// Returns true if any permissions were added.
fn ensure_mcp_permissions(
    claude_dir: &Path,
    prefix: &str,
    dry_run: bool,
    formatter: &OutputFormatter,
) -> Result<bool> {
    let settings_path = claude_dir.join("settings.json");

    let (mut settings, seen) = read_settings_snapshot(&settings_path)?;
    let (added, removed) = merge_permissions(&mut settings, &settings_path, prefix)?;

    if added == 0 && removed == 0 {
        formatter.print_message("MCP permissions already configured.");
        return Ok(false);
    }

    if dry_run {
        if removed > 0 {
            formatter.print_message(&format!(
                "Would remove {removed} stale MCP permission entries and add new ones."
            ));
        } else {
            formatter.print_message("Would add MCP tool permissions to settings.json.");
        }
        return Ok(true);
    }

    std::fs::create_dir_all(claude_dir)?;
    write_merged(&settings_path, seen, settings, |fresh| {
        let (added, removed) = merge_permissions(fresh, &settings_path, prefix)?;
        Ok(added + removed > 0)
    })?;
    if removed > 0 {
        formatter.print_success(&format!(
            "Updated MCP tool permissions in settings.json (removed {removed} stale, added {added})."
        ));
    } else {
        formatter.print_success("Added MCP tool permissions to settings.json.");
    }
    Ok(true)
}

/// Strip stale engramdb MCP permissions from `settings` and add the current
/// ones under `prefix`. Returns `(added, removed)`.
fn merge_permissions(
    settings: &mut Value,
    settings_path: &Path,
    prefix: &str,
) -> Result<(usize, usize)> {
    let root = settings_object_mut(settings, settings_path)?;
    let permissions = ensure_object_entry(root, "permissions", "permissions", settings_path)?;
    let allow_arr = ensure_array_entry(permissions, "allow", "permissions.allow", settings_path)?;

    // Remove stale entries for tools that have been renamed or removed. Stale
    // entries silently fail to match the new tool names and cause a permission
    // prompt on every invocation. Strip across BOTH the plugin and settings
    // prefixes so the cleanup works regardless of which layout the user has.
    let stale_names: std::collections::HashSet<String> = STALE_MCP_TOOL_SUFFIXES
        .iter()
        .chain(NO_LONGER_AUTO_APPROVED_SUFFIXES)
        .flat_map(|suffix| {
            [
                format!("{PLUGIN_MCP_PREFIX}{suffix}"),
                format!("{SETTINGS_MCP_PREFIX}{suffix}"),
            ]
        })
        .collect();
    let before_len = allow_arr.len();
    allow_arr.retain(|v| match v.as_str() {
        Some(s) => !stale_names.contains(s),
        None => true,
    });
    let removed = before_len - allow_arr.len();

    let existing: std::collections::HashSet<String> = allow_arr
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    let mut added = 0usize;
    for suffix in MCP_TOOL_SUFFIXES {
        let perm = format!("{prefix}{suffix}");
        if !existing.contains(&perm) {
            allow_arr.push(json!(perm));
            added += 1;
        }
    }

    Ok((added, removed))
}

/// Write ENGRAM.md in the target directory.
fn write_engram_md(engram_dir: &Path, dry_run: bool, formatter: &OutputFormatter) -> Result<bool> {
    let engram_path = engram_dir.join("ENGRAM.md");

    if engram_path.exists() {
        let existing = std::fs::read_to_string(&engram_path)?;
        if existing == ENGRAM_MD_CONTENT {
            formatter.print_message("ENGRAM.md is already up to date.");
            return Ok(false);
        }
    }

    if dry_run {
        if engram_path.exists() {
            formatter.print_message("Would update ENGRAM.md.");
        } else {
            formatter.print_message("Would create ENGRAM.md.");
        }
        return Ok(true);
    }

    let is_update = engram_path.exists();
    std::fs::create_dir_all(engram_dir)?;
    std::fs::write(&engram_path, ENGRAM_MD_CONTENT)?;
    if is_update {
        formatter.print_success("Updated ENGRAM.md.");
    } else {
        formatter.print_success("Created ENGRAM.md.");
    }
    Ok(true)
}

/// Add @ENGRAM.md reference to CLAUDE.md if not already present.
fn update_claude_md(claude_dir: &Path, dry_run: bool, formatter: &OutputFormatter) -> Result<bool> {
    let claude_md_path = claude_dir.join("CLAUDE.md");

    let existing = if claude_md_path.exists() {
        std::fs::read_to_string(&claude_md_path)?
    } else {
        String::new()
    };

    if existing.lines().any(|line| line.trim() == ENGRAM_MD_REF) {
        formatter.print_message("CLAUDE.md already references ENGRAM.md.");
        return Ok(false);
    }

    if dry_run {
        if existing.is_empty() {
            formatter.print_message("Would create CLAUDE.md with @ENGRAM.md reference.");
        } else {
            formatter.print_message("Would add @ENGRAM.md reference to CLAUDE.md.");
        }
        return Ok(true);
    }

    std::fs::create_dir_all(claude_dir)?;

    let new_content = if existing.is_empty() {
        format!("{ENGRAM_MD_REF}\n")
    } else {
        let separator = if existing.ends_with('\n') {
            "\n"
        } else {
            "\n\n"
        };
        format!("{existing}{separator}{ENGRAM_MD_REF}\n")
    };

    std::fs::write(&claude_md_path, new_content)?;
    if existing.is_empty() {
        formatter.print_success("Created CLAUDE.md with @ENGRAM.md reference.");
    } else {
        formatter.print_success("Added @ENGRAM.md reference to CLAUDE.md.");
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::OutputFormat;
    use tempfile::TempDir;

    fn test_formatter() -> OutputFormatter {
        OutputFormatter::new(Some(OutputFormat::Plain), false, true)
    }

    /// A stand-in `claude` CLI: `--version` succeeds, `plugin install` runs
    /// `install_body` (a shell snippet), every other call exits 0.
    #[cfg(unix)]
    fn fake_claude(tmp: &TempDir, install_body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = tmp.path().join("claude");
        std::fs::write(
            &path,
            format!(
                "#!/bin/sh\nif [ \"$1\" = plugin ] && [ \"$2\" = install ]; then\n{install_body}\nfi\nexit 0\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// DM-6: a failed install is a failure whatever its stderr says; the old
    /// code took any stderr containing "already" as success and skipped the
    /// hooks and the MCP entry.
    #[cfg(unix)]
    #[test]
    fn a_failed_plugin_install_is_never_taken_for_success() {
        let tmp = TempDir::new().unwrap();
        let plugins = fake_plugins_dir(&tmp);
        let claude = fake_claude(&tmp, "echo 'already something' >&2; exit 1");
        assert!(!try_install_plugin_with(
            claude.as_os_str(),
            false,
            Some(&plugins),
            &test_formatter()
        ));
    }

    /// An install that exits 0 counts only when Claude Code then lists the
    /// plugin.
    #[cfg(unix)]
    #[test]
    fn a_plugin_install_counts_only_when_the_plugin_is_listed() {
        let tmp = TempDir::new().unwrap();
        let plugins = fake_plugins_dir(&tmp);
        let claude = fake_claude(&tmp, "exit 0");
        assert!(
            !try_install_plugin_with(claude.as_os_str(), false, Some(&plugins), &test_formatter()),
            "success with nothing installed is not an install"
        );

        let registry = plugins.join("installed_plugins.json");
        let claude = fake_claude(
            &tmp,
            &format!(
                "printf '%s' '{{\"version\":2,\"plugins\":{{\"engram@engramdb\":[{{\"scope\":\"user\"}}]}}}}' > '{}'; exit 0",
                registry.display()
            ),
        );
        assert!(try_install_plugin_with(
            claude.as_os_str(),
            false,
            Some(&plugins),
            &test_formatter()
        ));
    }

    /// Create a fake plugins dir with no installed plugins (empty registry).
    fn fake_plugins_dir(tmp: &TempDir) -> PathBuf {
        let dir = tmp.path().join("plugins");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("installed_plugins.json"),
            r#"{"version":2,"plugins":{}}"#,
        )
        .unwrap();
        dir
    }

    /// Create a fake plugins dir with the engram plugin installed.
    fn fake_plugins_dir_with_engram(tmp: &TempDir) -> PathBuf {
        let dir = tmp.path().join("plugins");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("installed_plugins.json"),
            r#"{"version":2,"plugins":{"engramdb@engramdb":[{"scope":"user"}]}}"#,
        )
        .unwrap();
        dir
    }

    // --- Plugin detection tests ---

    #[test]
    fn test_plugin_detection_finds_engramdb() {
        let tmp = TempDir::new().unwrap();
        let dir = fake_plugins_dir_with_engram(&tmp);
        assert!(is_plugin_installed_in(Some(&dir), None));
    }

    #[test]
    fn test_plugin_detection_empty_registry() {
        let tmp = TempDir::new().unwrap();
        let dir = fake_plugins_dir(&tmp);
        assert!(!is_plugin_installed_in(Some(&dir), None));
    }

    #[test]
    fn test_plugin_detection_missing_file() {
        let tmp = TempDir::new().unwrap();
        assert!(!is_plugin_installed_in(
            Some(&tmp.path().join("plugins")),
            None
        ));
    }

    // --- ENGRAM.md tests ---

    #[test]
    fn test_write_engram_md_creates_file() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = write_engram_md(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("ENGRAM.md")).unwrap();
        assert_eq!(content, ENGRAM_MD_CONTENT);
    }

    #[test]
    fn test_write_engram_md_idempotent() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        write_engram_md(tmp.path(), false, &f).unwrap();
        let changed = write_engram_md(tmp.path(), false, &f).unwrap();
        assert!(!changed);
    }

    #[test]
    fn test_write_engram_md_updates_stale() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        std::fs::write(tmp.path().join("ENGRAM.md"), "old content").unwrap();
        let changed = write_engram_md(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("ENGRAM.md")).unwrap();
        assert_eq!(content, ENGRAM_MD_CONTENT);
    }

    #[test]
    fn test_write_engram_md_dry_run_no_write() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = write_engram_md(tmp.path(), true, &f).unwrap();
        assert!(changed);
        assert!(!tmp.path().join("ENGRAM.md").exists());
    }

    // --- CLAUDE.md tests ---

    #[test]
    fn test_update_claude_md_creates_file() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = update_claude_md(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("CLAUDE.md")).unwrap();
        assert_eq!(content, "@ENGRAM.md\n");
    }

    #[test]
    fn test_update_claude_md_appends_to_existing() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        std::fs::write(
            tmp.path().join("CLAUDE.md"),
            "# My Project\n\nSome rules.\n",
        )
        .unwrap();

        let changed = update_claude_md(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("CLAUDE.md")).unwrap();
        assert!(content.starts_with("# My Project"));
        assert!(content.ends_with("@ENGRAM.md\n"));
        assert!(content.contains("\n\n@ENGRAM.md\n"));
    }

    #[test]
    fn test_update_claude_md_no_trailing_newline() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        std::fs::write(tmp.path().join("CLAUDE.md"), "no trailing newline").unwrap();

        update_claude_md(tmp.path(), false, &f).unwrap();

        let content = std::fs::read_to_string(tmp.path().join("CLAUDE.md")).unwrap();
        assert!(content.contains("\n\n@ENGRAM.md\n"));
    }

    #[test]
    fn test_update_claude_md_idempotent() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        update_claude_md(tmp.path(), false, &f).unwrap();
        let changed = update_claude_md(tmp.path(), false, &f).unwrap();
        assert!(!changed);
    }

    #[test]
    fn test_update_claude_md_detects_existing_ref() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        std::fs::write(
            tmp.path().join("CLAUDE.md"),
            "# Project\n\n@ENGRAM.md\n\nOther stuff.\n",
        )
        .unwrap();

        let changed = update_claude_md(tmp.path(), false, &f).unwrap();
        assert!(!changed);
    }

    #[test]
    fn test_update_claude_md_dry_run_no_write() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = update_claude_md(tmp.path(), true, &f).unwrap();
        assert!(changed);
        assert!(!tmp.path().join("CLAUDE.md").exists());
    }

    // --- Settings fallback tests (hooks + MCP) ---

    #[test]
    fn test_settings_fallback_creates_settings() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = install_settings_fallback(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();

        // Hooks
        assert!(settings["hooks"]["PreToolUse"].is_array());
        assert!(settings["hooks"]["SessionStart"].is_array());
        let pre_tool_cmd = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
            .as_str()
            .unwrap();
        assert!(pre_tool_cmd.contains("engramdb hook pre-tool-use"));
        let session_cmd = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]
            .as_str()
            .unwrap();
        assert!(session_cmd.contains("engramdb hook session-start"));

        // No MCP server here — Claude Code doesn't read mcpServers from
        // settings.json; that entry goes into .mcp.json (install_mcp_json).
        assert!(settings.get("mcpServers").is_none());
    }

    /// §16.3 lockstep guard: the plugin manifest (`.claude-plugin/plugin.json`)
    /// and the settings-json fallback must register the same hook events with
    /// the same matchers and commands. A hook added to one but not the other
    /// silently degrades whichever install path was forgotten.
    #[test]
    fn test_plugin_manifest_hooks_match_settings_fallback() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        install_settings_fallback(tmp.path(), false, &f).unwrap();
        let content = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let fallback_hooks = settings["hooks"].as_object().unwrap();

        let plugin_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.claude-plugin/plugin.json");
        let plugin: Value =
            serde_json::from_str(&std::fs::read_to_string(&plugin_path).unwrap()).unwrap();
        let plugin_hooks = plugin["hooks"].as_object().unwrap();

        let mut fallback_events: Vec<&String> = fallback_hooks.keys().collect();
        let mut plugin_events: Vec<&String> = plugin_hooks.keys().collect();
        fallback_events.sort();
        plugin_events.sort();
        assert_eq!(
            fallback_events, plugin_events,
            "hook event sets differ between settings fallback and .claude-plugin/plugin.json"
        );

        for (event, plugin_entries) in plugin_hooks {
            let plugin_entry = &plugin_entries.as_array().unwrap()[0];
            let fallback_entry = &fallback_hooks[event].as_array().unwrap()[0];
            assert_eq!(
                plugin_entry["matcher"], fallback_entry["matcher"],
                "matcher differs for {event}"
            );
            assert_eq!(
                plugin_entry["hooks"][0]["command"], fallback_entry["hooks"][0]["command"],
                "hook command differs for {event}"
            );
        }
    }

    #[test]
    fn test_settings_fallback_widens_an_old_post_tool_use_matcher() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        let old = json!({"hooks": {"PostToolUse": [{
            "matcher": "Write|Edit|MultiEdit",
            "hooks": [{"type": "command", "command": "engramdb hook post-tool-use --dir ."}]
        }]}});
        std::fs::write(tmp.path().join("settings.json"), old.to_string()).unwrap();
        assert!(install_settings_fallback(tmp.path(), false, &f).unwrap());
        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join("settings.json")).unwrap(),
        )
        .unwrap();
        let post = settings["hooks"]["PostToolUse"].as_array().unwrap();
        assert_eq!(post.len(), 1, "widened in place, not duplicated");
        assert_eq!(
            post[0]["matcher"],
            format!("Write|Edit|MultiEdit|Bash|{HANDOFF_TOOL_MATCHER}")
        );
        assert_eq!(
            settings["hooks"]["PostToolUseFailure"][0]["matcher"],
            "Bash"
        );
        assert!(!install_settings_fallback(tmp.path(), false, &f).unwrap());
    }

    #[test]
    fn test_settings_fallback_never_narrows_a_match_all_matcher() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        let old = json!({"hooks": {"PreToolUse": [
            {"matcher": "", "hooks": [{"type": "command", "command": "engramdb hook pre-tool-use --dir ."}]},
            {"matcher": "*", "hooks": [{"type": "command", "command": "engramdb hook pre-tool-use --dir ."}]},
            {"matcher": "Read|Edit.*", "hooks": [{"type": "command", "command": "engramdb hook pre-tool-use --dir ."}]}
        ]}});
        std::fs::write(tmp.path().join("settings.json"), old.to_string()).unwrap();
        install_settings_fallback(tmp.path(), false, &f).unwrap();
        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join("settings.json")).unwrap(),
        )
        .unwrap();
        let pre = settings["hooks"]["PreToolUse"].as_array().unwrap();
        let matchers: Vec<&str> = pre.iter().map(|e| e["matcher"].as_str().unwrap()).collect();
        assert_eq!(matchers, ["", "*", "Read|Edit.*"]);
    }

    #[test]
    fn test_settings_fallback_idempotent() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        install_settings_fallback(tmp.path(), false, &f).unwrap();
        let changed = install_settings_fallback(tmp.path(), false, &f).unwrap();
        assert!(!changed);
    }

    #[test]
    fn test_settings_fallback_merges_with_existing() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let existing = json!({
            "permissions": { "allow": ["Read"] },
            "hooks": {
                "PreToolUse": [{
                    "matcher": "Bash",
                    "hooks": [{ "type": "command", "command": "some-other-hook" }]
                }]
            }
        });
        std::fs::write(
            tmp.path().join("settings.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();

        let changed = install_settings_fallback(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();

        // Existing permission preserved
        assert!(settings["permissions"]["allow"].is_array());

        // Existing hook preserved + new one added
        let pre_tool = settings["hooks"]["PreToolUse"].as_array().unwrap();
        assert_eq!(pre_tool.len(), 2);

        // SessionStart added
        assert!(settings["hooks"]["SessionStart"].is_array());

        // MCP server NOT added to settings.json (lives in .mcp.json)
        assert!(settings.get("mcpServers").is_none());
    }

    #[test]
    fn test_settings_fallback_dry_run_no_write() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        let changed = install_settings_fallback(tmp.path(), true, &f).unwrap();
        assert!(changed);
        assert!(!tmp.path().join("settings.json").exists());
    }

    // --- MCP server tests ---

    #[test]
    fn test_install_mcp_json_creates_file() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        let path = tmp.path().join(".mcp.json");

        let added = install_mcp_json(&path, false, &f).unwrap();
        assert!(added);

        let content = std::fs::read_to_string(&path).unwrap();
        let root: Value = serde_json::from_str(&content).unwrap();
        let mcp = &root["mcpServers"]["engramdb"];
        assert_eq!(mcp["command"].as_str().unwrap(), "engramdb");
        assert_eq!(mcp["args"][0].as_str().unwrap(), "serve");
    }

    #[test]
    fn test_install_mcp_json_skips_existing_and_preserves_others() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        let path = tmp.path().join(".mcp.json");
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "engramdb": { "command": "custom-engramdb", "args": ["serve"] },
                    "other": { "command": "other-server" }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let added = install_mcp_json(&path, false, &f).unwrap();
        assert!(!added, "user-modified entry must be left untouched");

        let root: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            root["mcpServers"]["engramdb"]["command"].as_str().unwrap(),
            "custom-engramdb"
        );
        assert!(root["mcpServers"]["other"].is_object());
    }

    #[test]
    fn test_install_mcp_json_dry_run_no_write() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        let path = tmp.path().join(".mcp.json");

        let added = install_mcp_json(&path, true, &f).unwrap();
        assert!(added);
        assert!(!path.exists());
    }

    #[test]
    fn test_install_mcp_json_malformed_shapes() {
        let f = test_formatter();

        // Wrong-typed non-empty mcpServers: hard error, file untouched.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".mcp.json");
        let content = r#"{"mcpServers": ["x"]}"#;
        std::fs::write(&path, content).unwrap();
        let err = install_mcp_json(&path, false, &f).expect_err("should error");
        let msg = format!("{err:#}");
        assert!(msg.contains("\"mcpServers\""), "got: {msg}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), content);

        // Semantically empty mcpServers: repaired in place.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".mcp.json");
        std::fs::write(&path, r#"{"mcpServers": []}"#).unwrap();
        let changed = install_mcp_json(&path, false, &f).unwrap();
        assert!(changed);
        let root: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(root["mcpServers"]["engramdb"].is_object());
    }

    #[test]
    fn test_settings_fallback_removes_stale_mcp_entry() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        // An older setup wrote our exact MCP entry into settings.json, where
        // Claude Code never reads it — a re-run migrates it away.
        std::fs::write(
            tmp.path().join("settings.json"),
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "engramdb": { "command": "engramdb", "args": ["serve", "--dir", "."] },
                    "foreign": { "command": "keep-me" }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let changed = install_settings_fallback(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join("settings.json")).unwrap(),
        )
        .unwrap();
        assert!(settings["mcpServers"].get("engramdb").is_none());
        assert!(
            settings["mcpServers"]["foreign"].is_object(),
            "foreign MCP entries must be preserved"
        );
    }

    // --- ensure_hook_entry tests ---

    #[test]
    fn test_ensure_hook_entry_adds_new() {
        let mut hooks = json!({});
        let entry = json!({ "hooks": [{ "type": "command", "command": "my-hook" }] });

        let added = ensure_hook_entry(
            hooks.as_object_mut().unwrap(),
            "PreToolUse",
            entry,
            "my-hook",
            Path::new("settings.json"),
        )
        .unwrap();
        assert!(added);
        assert_eq!(hooks["PreToolUse"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_ensure_hook_entry_skips_duplicate() {
        let mut hooks = json!({
            "PreToolUse": [{
                "hooks": [{ "type": "command", "command": "my-hook --dir ." }]
            }]
        });
        let entry = json!({ "hooks": [{ "type": "command", "command": "my-hook --dir ." }] });

        let added = ensure_hook_entry(
            hooks.as_object_mut().unwrap(),
            "PreToolUse",
            entry,
            "my-hook",
            Path::new("settings.json"),
        )
        .unwrap();
        assert!(!added);
        assert_eq!(hooks["PreToolUse"].as_array().unwrap().len(), 1);
    }

    // --- Path resolution tests ---

    #[test]
    fn test_resolve_claude_dir_default() {
        let project = Path::new("/tmp/my-project");
        let dir = resolve_claude_dir(project, false, None).unwrap();
        assert_eq!(dir, PathBuf::from("/tmp/my-project/.claude"));
    }

    #[test]
    fn test_resolve_claude_dir_global() {
        let project = Path::new("/tmp/my-project");
        let dir = resolve_claude_dir(project, true, None).unwrap();
        assert_eq!(dir, claude_home().unwrap());
    }

    #[test]
    fn test_resolve_claude_dir_override() {
        let project = Path::new("/tmp/my-project");
        let override_dir = Path::new("/tmp/custom-claude");
        let dir = resolve_claude_dir(project, false, Some(override_dir)).unwrap();
        assert_eq!(dir, PathBuf::from("/tmp/custom-claude"));
    }

    // --- Full run_setup tests ---

    #[tokio::test]
    async fn test_run_setup_no_plugin_creates_all_files() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert!(claude_dir.join("ENGRAM.md").exists());
        assert!(claude_dir.join("CLAUDE.md").exists());
        assert!(claude_dir.join("settings.json").exists());
    }

    #[tokio::test]
    async fn test_run_setup_idempotent() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let engram = std::fs::read_to_string(claude_dir.join("ENGRAM.md")).unwrap();
        let claude = std::fs::read_to_string(claude_dir.join("CLAUDE.md")).unwrap();
        let settings = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert_eq!(
            std::fs::read_to_string(claude_dir.join("ENGRAM.md")).unwrap(),
            engram
        );
        assert_eq!(
            std::fs::read_to_string(claude_dir.join("CLAUDE.md")).unwrap(),
            claude
        );
        assert_eq!(
            std::fs::read_to_string(claude_dir.join("settings.json")).unwrap(),
            settings
        );
    }

    #[tokio::test]
    async fn test_run_setup_dry_run_writes_nothing() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            true,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert!(!tmp.path().join("ENGRAM.md").exists());
        assert!(!claude_dir.join("CLAUDE.md").exists());
        assert!(!claude_dir.join("settings.json").exists());
    }

    #[tokio::test]
    async fn test_run_setup_global_uses_override_dir() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("global-claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            true,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert!(claude_dir.join("ENGRAM.md").exists());
        assert!(claude_dir.join("CLAUDE.md").exists());
        assert!(claude_dir.join("settings.json").exists());
        assert!(!tmp.path().join("ENGRAM.md").exists());
    }

    #[tokio::test]
    async fn test_run_setup_settings_contain_mcp() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        // The MCP server is registered in .mcp.json (inside the --claude-dir
        // override for hermeticity), NOT in settings.json.
        let content = std::fs::read_to_string(claude_dir.join(".mcp.json")).unwrap();
        let root: Value = serde_json::from_str(&content).unwrap();

        let mcp = &root["mcpServers"]["engramdb"];
        assert_eq!(mcp["command"].as_str().unwrap(), "engramdb");
        assert_eq!(mcp["args"][0].as_str().unwrap(), "serve");
        assert_eq!(mcp["args"][1].as_str().unwrap(), "--dir");
        assert_eq!(mcp["args"][2].as_str().unwrap(), ".");

        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(claude_dir.join("settings.json")).unwrap(),
        )
        .unwrap();
        assert!(settings.get("mcpServers").is_none());
    }

    #[tokio::test]
    async fn test_run_setup_default_project_layout() {
        let tmp = TempDir::new().unwrap();
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(tmp.path(), true, false, false, None, Some(&plugins_dir), &f)
            .await
            .unwrap();

        assert!(tmp.path().join(".claude/ENGRAM.md").exists());
        assert!(tmp.path().join(".claude/CLAUDE.md").exists());
        assert!(tmp.path().join(".claude/settings.json").exists());
    }

    #[tokio::test]
    async fn test_run_setup_global_plugin_fallback_when_claude_missing() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        // global mode, no_plugin=false, but claude CLI won't be available in test env,
        // so it should fall back to settings.json
        run_setup_inner(
            tmp.path(),
            false,
            true,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert!(claude_dir.join("settings.json").exists());
        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        assert!(settings["hooks"]["PreToolUse"].is_array());
        assert!(settings.get("mcpServers").is_none());
        // Global scope registers the MCP server in the user-scope config
        // (.claude.json — inside the override dir for hermeticity).
        let root: Value = serde_json::from_str(
            &std::fs::read_to_string(claude_dir.join(".claude.json")).unwrap(),
        )
        .unwrap();
        assert!(root["mcpServers"]["engramdb"].is_object());
    }

    #[tokio::test]
    async fn test_run_setup_skips_hooks_mcp_when_plugin_installed() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        assert!(claude_dir.join("ENGRAM.md").exists());
        assert!(claude_dir.join("CLAUDE.md").exists());

        // settings.json IS created for permissions, but should NOT have hooks or MCP
        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        assert!(settings.get("hooks").is_none());
        assert!(settings.get("mcpServers").is_none());

        // Should have plugin-style permissions
        let allow = settings["permissions"]["allow"].as_array().unwrap();
        let perms: Vec<&str> = allow.iter().filter_map(|v| v.as_str()).collect();
        assert!(perms.iter().any(|p| p.starts_with(PLUGIN_MCP_PREFIX)));
        assert!(!perms.iter().any(|p| p.starts_with(SETTINGS_MCP_PREFIX)));
    }

    /// The plugin installed for another project serves nothing here, so this
    /// project gets its hooks and its server.
    #[tokio::test]
    async fn setup_writes_hooks_when_the_plugin_serves_only_another_project() {
        let tmp = TempDir::new().unwrap();
        let (here, other) = (tmp.path().join("here"), tmp.path().join("other"));
        std::fs::create_dir_all(&here).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let plugins_dir = fake_plugins_dir(&tmp);
        std::fs::write(
            plugins_dir.join("installed_plugins.json"),
            json!({"version": 2, "plugins": {"engram@engramdb":
                [{"scope": "project", "projectPath": other}]}})
            .to_string(),
        )
        .unwrap();
        run_setup_inner(
            &here,
            false,
            false,
            false,
            None,
            Some(&plugins_dir),
            &test_formatter(),
        )
        .await
        .unwrap();
        let settings = std::fs::read_to_string(here.join(".claude/settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&settings).unwrap();
        assert!(settings.get("hooks").is_some(), "{settings}");
        assert!(here.join(".mcp.json").exists());
    }

    #[tokio::test]
    async fn test_run_setup_fallback_uses_settings_mcp_permissions() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            true,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();

        // Should have settings-style MCP permissions
        let allow = settings["permissions"]["allow"].as_array().unwrap();
        let perms: Vec<&str> = allow.iter().filter_map(|v| v.as_str()).collect();
        assert!(perms.iter().any(|p| p.starts_with(SETTINGS_MCP_PREFIX)));
        assert!(!perms.iter().any(|p| p.starts_with(PLUGIN_MCP_PREFIX)));
    }

    #[tokio::test]
    async fn test_permissions_cover_all_tools() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let allow = settings["permissions"]["allow"].as_array().unwrap();
        let perms: Vec<&str> = allow.iter().filter_map(|v| v.as_str()).collect();

        for suffix in MCP_TOOL_SUFFIXES {
            let expected = format!("{PLUGIN_MCP_PREFIX}{suffix}");
            assert!(
                perms.contains(&expected.as_str()),
                "Missing permission: {expected}"
            );
        }
    }

    /// `MCP_TOOL_SUFFIXES` plus the deliberately unapproved tools must cover
    /// exactly the tools the MCP server exposes: a missing suffix means a
    /// permission prompt on every invocation of that tool, an extra one is a
    /// stale allowlist entry.
    /// `engram-cli` depends on `engram-mcp`, so this pins directly against
    /// the server's tool router instead of a hand-maintained count.
    #[test]
    fn mcp_tool_suffixes_match_server_tools() {
        let mut server_tools = engram_mcp::EngramDbServer::tool_names();
        server_tools.sort();
        let mut suffixes: Vec<String> = MCP_TOOL_SUFFIXES
            .iter()
            .chain(NO_LONGER_AUTO_APPROVED_SUFFIXES)
            .map(|s| s.to_string())
            .collect();
        suffixes.sort();
        assert_eq!(
            suffixes, server_tools,
            "MCP_TOOL_SUFFIXES (setup.rs) drifted from the MCP server's tool surface"
        );
    }

    /// Every tool the server exposes has a heading in the agent-facing tool
    /// reference, so a new tool cannot ship undocumented.
    #[test]
    fn every_mcp_tool_is_in_the_tool_reference() {
        let doc = include_str!("../../../../docs/agents/mcp-tools.md");
        let headings: Vec<&str> = doc.lines().filter(|l| l.starts_with("### ")).collect();
        let missing: Vec<String> = engram_mcp::EngramDbServer::tool_names()
            .into_iter()
            .filter(|name| {
                let wanted = format!("### `{name}`");
                !headings
                    .iter()
                    .any(|h| *h == wanted || h.starts_with(&format!("{wanted} ")))
            })
            .collect();
        assert!(
            missing.is_empty(),
            "MCP tools without a heading in docs/agents/mcp-tools.md: {missing:?}"
        );
    }

    /// Linking projects shares past conversations between them, so the agent
    /// must ask: `setup` approves neither link tool.
    #[tokio::test]
    async fn setup_no_longer_auto_approves_projects_link() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();
        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        assert!(!content.contains("projects_link"), "{content}");
        assert!(!content.contains("projects_unlink"), "{content}");
        assert!(content.contains("projects_list"), "{content}");
        for tool in NO_LONGER_AUTO_APPROVED_SUFFIXES {
            assert!(!MCP_TOOL_SUFFIXES.contains(tool), "{tool}");
        }
    }

    /// An approval written by an earlier `setup` is removed by the next one,
    /// under both prefixes; other entries stay.
    #[tokio::test]
    async fn setup_strips_a_previous_projects_link_approval() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();
        std::fs::create_dir_all(&claude_dir).unwrap();
        let preexisting = serde_json::json!({
            "permissions": {
                "allow": [
                    format!("{PLUGIN_MCP_PREFIX}projects_link"),
                    format!("{PLUGIN_MCP_PREFIX}projects_unlink"),
                    format!("{SETTINGS_MCP_PREFIX}projects_link"),
                    format!("{PLUGIN_MCP_PREFIX}projects_list"),
                    "Bash(ls:*)",
                ]
            }
        });
        std::fs::write(
            claude_dir.join("settings.json"),
            serde_json::to_string_pretty(&preexisting).unwrap(),
        )
        .unwrap();
        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let allow = settings["permissions"]["allow"].as_array().unwrap();
        let perms: Vec<&str> = allow.iter().filter_map(|v| v.as_str()).collect();
        assert!(
            !perms
                .iter()
                .any(|p| p.ends_with("projects_link") || p.ends_with("projects_unlink")),
            "{perms:?}"
        );
        assert!(perms.contains(&"Bash(ls:*)"), "{perms:?}");
        let list = format!("{PLUGIN_MCP_PREFIX}projects_list");
        assert!(perms.contains(&list.as_str()), "{perms:?}");
    }

    #[tokio::test]
    async fn test_permissions_strip_stale_search_retrieve() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();

        // Pre-seed settings.json with old-style search/retrieve permissions that
        // would have been written by a previous engramdb release.
        std::fs::create_dir_all(&claude_dir).unwrap();
        let preexisting = serde_json::json!({
            "permissions": {
                "allow": [
                    format!("{PLUGIN_MCP_PREFIX}search"),
                    format!("{PLUGIN_MCP_PREFIX}retrieve"),
                    format!("{SETTINGS_MCP_PREFIX}search"),
                    "Bash(ls:*)",
                ]
            }
        });
        std::fs::write(
            claude_dir.join("settings.json"),
            serde_json::to_string_pretty(&preexisting).unwrap(),
        )
        .unwrap();

        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let content = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let allow = settings["permissions"]["allow"].as_array().unwrap();
        let perms: Vec<&str> = allow.iter().filter_map(|v| v.as_str()).collect();

        for stale in STALE_MCP_TOOL_SUFFIXES {
            let plugin_name = format!("{PLUGIN_MCP_PREFIX}{stale}");
            let settings_name = format!("{SETTINGS_MCP_PREFIX}{stale}");
            assert!(
                !perms.contains(&plugin_name.as_str()),
                "Stale {plugin_name} should have been removed: {perms:?}"
            );
            assert!(
                !perms.contains(&settings_name.as_str()),
                "Stale {settings_name} should have been removed: {perms:?}"
            );
        }

        // The unrelated non-engramdb permission stays in place.
        assert!(
            perms.contains(&"Bash(ls:*)"),
            "Non-engramdb permission should be preserved: {perms:?}"
        );

        // The new query permission is present.
        let new_query = format!("{PLUGIN_MCP_PREFIX}query");
        assert!(
            perms.contains(&new_query.as_str()),
            "Expected new {new_query} permission: {perms:?}"
        );
    }

    #[tokio::test]
    async fn test_permissions_idempotent() {
        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        let plugins_dir = fake_plugins_dir_with_engram(&tmp);
        let f = test_formatter();

        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let first = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();

        run_setup_inner(
            tmp.path(),
            false,
            false,
            false,
            Some(&claude_dir),
            Some(&plugins_dir),
            &f,
        )
        .await
        .unwrap();

        let second = std::fs::read_to_string(claude_dir.join("settings.json")).unwrap();
        assert_eq!(first, second);
    }

    // --- Malformed settings.json shape tests ---

    fn write_settings(dir: &Path, content: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("settings.json"), content).unwrap();
    }

    /// Which setup entry point to drive a malformed-shape case through.
    enum Via {
        Fallback,
        Permissions,
    }

    fn run_via(via: &Via, dir: &Path, f: &OutputFormatter) -> Result<bool> {
        match via {
            Via::Fallback => install_settings_fallback(dir, false, f),
            Via::Permissions => ensure_mcp_permissions(dir, SETTINGS_MCP_PREFIX, false, f),
        }
    }

    #[test]
    fn test_malformed_settings_error_not_panic() {
        // (label, file content, entry point, expected error fragment)
        let cases: &[(&str, &str, Via, &str)] = &[
            ("top-level array", r#"["x"]"#, Via::Fallback, "top-level"),
            ("top-level string", r#""hello""#, Via::Fallback, "top-level"),
            ("top-level number", "42", Via::Permissions, "top-level"),
            (
                "hooks non-empty array",
                r#"{"hooks": ["x"]}"#,
                Via::Fallback,
                "\"hooks\"",
            ),
            (
                "hooks string",
                r#"{"hooks": "x"}"#,
                Via::Fallback,
                "\"hooks\"",
            ),
            (
                "hook event not an array",
                r#"{"hooks": {"PreToolUse": "notanarray"}}"#,
                Via::Fallback,
                "\"hooks.PreToolUse\"",
            ),
            (
                "permissions string",
                r#"{"permissions": "x"}"#,
                Via::Permissions,
                "\"permissions\"",
            ),
            (
                "permissions.allow non-empty object",
                r#"{"permissions": {"allow": {"a": 1}}}"#,
                Via::Permissions,
                "\"permissions.allow\"",
            ),
        ];

        let f = test_formatter();
        for (label, content, via, fragment) in cases {
            let tmp = TempDir::new().unwrap();
            write_settings(tmp.path(), content);

            let err = run_via(via, tmp.path(), &f)
                .expect_err(&format!("case {label:?} should error, not succeed"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains(fragment),
                "case {label:?}: error should name {fragment}, got: {msg}"
            );
            assert!(
                msg.contains("settings.json"),
                "case {label:?}: error should name the file, got: {msg}"
            );

            // The user's file is left untouched on error.
            let after = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
            assert_eq!(&after, content, "case {label:?}: file must not be modified");
        }
    }

    #[test]
    fn test_malformed_settings_repairs_empty_values() {
        // Semantically empty values (null, [], {}) of the wrong type are
        // repaired to the correct empty container instead of erroring.
        let cases: &[(&str, &str, Via)] = &[
            ("hooks empty array", r#"{"hooks": []}"#, Via::Fallback),
            ("hooks null", r#"{"hooks": null}"#, Via::Fallback),
            (
                "hook event empty object",
                r#"{"hooks": {"PreToolUse": {}}}"#,
                Via::Fallback,
            ),
            (
                "permissions empty array",
                r#"{"permissions": []}"#,
                Via::Permissions,
            ),
            (
                "permissions.allow null",
                r#"{"permissions": {"allow": null}}"#,
                Via::Permissions,
            ),
        ];

        let f = test_formatter();
        for (label, content, via) in cases {
            let tmp = TempDir::new().unwrap();
            write_settings(tmp.path(), content);

            let changed =
                run_via(via, tmp.path(), &f).unwrap_or_else(|e| panic!("case {label:?}: {e:#}"));
            assert!(changed, "case {label:?}: repair should report a change");

            let after = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
            let settings: Value = serde_json::from_str(&after).unwrap();
            match via {
                Via::Fallback => {
                    assert!(
                        settings["hooks"]["PreToolUse"].is_array(),
                        "case {label:?}: hooks.PreToolUse should be an array"
                    );
                }
                Via::Permissions => {
                    let allow = settings["permissions"]["allow"].as_array().unwrap();
                    assert!(
                        allow.iter().any(|v| {
                            v.as_str()
                                .map(|s| s.starts_with(SETTINGS_MCP_PREFIX))
                                .unwrap_or(false)
                        }),
                        "case {label:?}: permissions.allow should hold the new entries"
                    );
                }
            }
        }
    }

    #[test]
    fn test_hook_event_array_foreign_elements_preserved() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        write_settings(
            tmp.path(),
            r#"{"hooks": {"PreToolUse": ["junk", 42, {"weird": true}]}}"#,
        );

        let changed = install_settings_fallback(tmp.path(), false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let pre_tool = settings["hooks"]["PreToolUse"].as_array().unwrap();

        // 3 foreign elements untouched + our new entry appended.
        assert_eq!(pre_tool.len(), 4);
        assert_eq!(pre_tool[0], json!("junk"));
        assert_eq!(pre_tool[1], json!(42));
        assert_eq!(pre_tool[2], json!({"weird": true}));
        assert!(pre_tool[3]["hooks"][0]["command"]
            .as_str()
            .unwrap()
            .contains("engramdb hook pre-tool-use"));
    }

    #[test]
    fn test_permissions_allow_foreign_elements_preserved() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        write_settings(
            tmp.path(),
            r#"{"permissions": {"allow": [42, {"x": 1}, "Bash(ls:*)"]}}"#,
        );

        let changed = ensure_mcp_permissions(tmp.path(), SETTINGS_MCP_PREFIX, false, &f).unwrap();
        assert!(changed);

        let content = std::fs::read_to_string(tmp.path().join("settings.json")).unwrap();
        let settings: Value = serde_json::from_str(&content).unwrap();
        let allow = settings["permissions"]["allow"].as_array().unwrap();

        assert_eq!(allow[0], json!(42));
        assert_eq!(allow[1], json!({"x": 1}));
        assert_eq!(allow[2], json!("Bash(ls:*)"));
        assert_eq!(allow.len(), 3 + MCP_TOOL_SUFFIXES.len());
    }

    #[test]
    fn test_invalid_json_settings_errors_cleanly() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();
        write_settings(tmp.path(), "{not json");

        let err = install_settings_fallback(tmp.path(), false, &f).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("settings.json"), "should name the file: {msg}");
        assert!(msg.contains("not valid JSON"), "got: {msg}");

        let err = ensure_mcp_permissions(tmp.path(), SETTINGS_MCP_PREFIX, false, &f).unwrap_err();
        assert!(format!("{err:#}").contains("not valid JSON"));
    }

    // --- Atomic write tests ---

    #[test]
    fn test_atomic_write_leaves_no_temp_file() {
        let tmp = TempDir::new().unwrap();
        let f = test_formatter();

        install_settings_fallback(tmp.path(), false, &f).unwrap();
        ensure_mcp_permissions(tmp.path(), SETTINGS_MCP_PREFIX, false, &f).unwrap();

        let entries: Vec<String> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries,
            vec!["settings.json".to_string()],
            "only settings.json should remain, no temp files: {entries:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_atomic_write_read_only_dir_errors_cleanly() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new().unwrap();
        let claude_dir = tmp.path().join("claude");
        std::fs::create_dir_all(&claude_dir).unwrap();
        std::fs::set_permissions(&claude_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        // Running as root ignores directory permissions — skip in that case.
        if std::fs::write(claude_dir.join(".probe"), "x").is_ok() {
            let _ = std::fs::remove_file(claude_dir.join(".probe"));
            std::fs::set_permissions(&claude_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }

        let f = test_formatter();
        let result = install_settings_fallback(&claude_dir, false, &f);

        // Restore so TempDir cleanup succeeds.
        std::fs::set_permissions(&claude_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let err = result.expect_err("read-only dir should error, not panic");
        assert!(
            format!("{err:#}").contains("settings.json"),
            "error should name the file: {err:#}"
        );
        // No temp file left behind.
        assert_eq!(std::fs::read_dir(&claude_dir).unwrap().count(), 0);
    }

    // ── write_atomic / write_merged (D6) ────────────────────────────────

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_keeps_an_existing_0600_mode() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("settings.json");
        std::fs::write(&path, "{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        write_atomic(&path, "{\"a\": 1}").unwrap();
        assert_eq!(mode_of(&path), 0o600);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\": 1}");
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_writes_through_a_symlink() {
        let tmp = TempDir::new().unwrap();
        let real = tmp.path().join("dotfiles").join("settings.json");
        std::fs::create_dir_all(real.parent().unwrap()).unwrap();
        std::fs::write(&real, "{}").unwrap();
        let link = tmp.path().join("settings.json");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        write_atomic(&link, "{\"a\": 1}").unwrap();

        assert!(link.is_symlink(), "the link must stay a link");
        assert_eq!(std::fs::read_to_string(&real).unwrap(), "{\"a\": 1}");
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_refuses_a_dangling_symlink() {
        let tmp = TempDir::new().unwrap();
        let link = tmp.path().join("settings.json");
        std::os::unix::fs::symlink(tmp.path().join("gone.json"), &link).unwrap();
        let err = write_atomic(&link, "{}").unwrap_err().to_string();
        assert!(err.contains("gone.json"), "{err}");
        assert!(link.is_symlink(), "a dangling link is never replaced");
    }

    #[cfg(unix)]
    #[test]
    fn a_new_claude_json_is_created_0600() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".claude.json");
        let changed = install_mcp_json(&path, false, &test_formatter()).unwrap();
        assert!(changed);
        assert_eq!(mode_of(&path), 0o600);
        // Any other new file keeps the ordinary 0644.
        let other = tmp.path().join(".mcp.json");
        install_mcp_json(&other, false, &test_formatter()).unwrap();
        assert_eq!(mode_of(&other), 0o644);
    }

    #[test]
    fn install_mcp_json_remerges_when_the_file_changed_underneath() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".claude.json");
        std::fs::write(&path, r#"{"theirs": 1}"#).unwrap();
        // Another program rewrites the file between our read and our write.
        let mut fired = false;
        test_hooks::set(move |p| {
            if !fired {
                fired = true;
                std::fs::write(p, r#"{"theirs": 1, "added_meanwhile": true}"#).unwrap();
            }
        });

        assert!(install_mcp_json(&path, false, &test_formatter()).unwrap());

        let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            v["added_meanwhile"],
            json!(true),
            "the other program's key survives"
        );
        assert_eq!(v["theirs"], json!(1));
        assert_eq!(v["mcpServers"]["engramdb"], engramdb_mcp_entry());
    }

    #[test]
    fn write_merged_gives_up_after_a_second_change() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join(".mcp.json");
        std::fs::write(&path, "{}").unwrap();
        let mut n = 0;
        test_hooks::set(move |p| {
            n += 1;
            std::fs::write(p, format!(r#"{{"rev": {n}}}"#)).unwrap();
        });
        let err = install_mcp_json(&path, false, &test_formatter())
            .unwrap_err()
            .to_string();
        assert!(err.contains("being modified by another program"), "{err}");
    }

    #[test]
    fn install_failure_names_the_cli_error_and_where_the_fallback_writes() {
        let msg = install_failed_message(Some("  error: unknown plugin 'engramdb'\x1b[0m  "));
        assert!(msg.contains("(error: unknown plugin 'engramdb'"), "{msg}");
        assert!(!msg.contains('\x1b'), "{msg}");
        assert!(msg.contains("Claude Code's .claude.json"), "{msg}");
        assert!(!install_failed_message(None).contains("()"));
        assert!(!install_failed_message(Some("  ")).contains("()"));
    }
}
