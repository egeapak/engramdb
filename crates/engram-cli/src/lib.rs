//! Command-line interface for EngramDB.
//!
//! This module provides the CLI application for interacting with EngramDB stores.
//! It handles argument parsing, command dispatch, and output formatting.
//!
//! # Key Components
//!
//! - [`app`]: Clap-based CLI definitions and command structures.
//! - [`commands`]: Individual command handler implementations.
//! - [`output`]: Output formatting for different display modes (JSON, pretty, plain).
//!
//! # Architecture
//!
//! The CLI follows a standard dispatch pattern:
//! 1. Parse command-line arguments using Clap (in `app`).
//! 2. Create output formatter based on user preferences.
//! 3. Dispatch to appropriate command handler (in `commands`).
//! 4. Format and display results using the output formatter.

pub mod app;
pub mod commands;
pub mod engine;
pub mod output;
/// Progress-bar construction, split out so the draw target is injectable.
pub(crate) mod progress;
pub mod project_tree;
pub mod prompter;
pub mod server_args;
pub mod sync_args;
#[cfg(test)]
pub(crate) mod testutil;
pub mod validation;

/// Determine the `DaemonPolicy` for a CLI invocation based on the flag ladder.
///
/// `daemon` is the **global** `[daemon]` section. `enabled` and `use_for_cli`
/// are routing choices, and they are per user rather than per project, so the
/// CLI behaves the same in every project. The per-invocation opt-out is the
/// `--in-process` flag (or `ENGRAMDB_IN_PROCESS`).
///
/// Precedence (highest first):
/// 1. `daemon.enabled == false` → `InProcess` (master switch).
/// 2. `in_process` flag (or `ENGRAMDB_IN_PROCESS` env var, checked before this
///    call) → `InProcess`.
/// 3. `daemon.use_for_cli == false` **and** `spawn` not set → `InProcess`.
/// 4. `spawn` flag → `ConnectOrSpawn`.
/// 5. Otherwise → `ConnectOnly` (use a live daemon, else in-process fallback).
pub fn cli_daemon_policy(
    in_process: bool,
    spawn: bool,
    daemon: &engramdb::types::DaemonConfig,
) -> engramdb::daemon::DaemonPolicy {
    use engramdb::daemon::DaemonPolicy;

    // Master switch: daemon globally disabled → always in-process.
    if !daemon.enabled {
        return DaemonPolicy::InProcess;
    }
    // --in-process flag (or ENGRAMDB_IN_PROCESS env) → in-process.
    if in_process {
        return DaemonPolicy::InProcess;
    }
    // use_for_cli=false and no explicit --spawn-daemon → in-process.
    if !daemon.use_for_cli && !spawn {
        return DaemonPolicy::InProcess;
    }
    // --spawn-daemon → promote to ConnectOrSpawn.
    if spawn {
        return DaemonPolicy::ConnectOrSpawn;
    }
    // Default CLI policy: use a live daemon if one exists, else in-process.
    DaemonPolicy::ConnectOnly
}

// Test isolation: link `engram-test-support` so its `#[ctor]` redirects
// `ENGRAMDB_DATA_DIR` / `ENGRAMDB_CONFIG_DIR` to per-process temp dirs before
// any test runs. The in-crate command unit tests (e.g. `commands::get` /
// `commands::doctor` global-store cases) build real `MemoryStore`s; without
// this they would touch the *real* global data dir under nextest. The explicit
// `arm()` reference keeps the linker from dead-stripping the constructor.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn arm_test_isolation() {
    engram_test_support::arm();
}

/// The `#[ctor]` above really ran in this test binary: the product resolves
/// its data and config dirs under the temp dir, never the user's.
#[cfg(test)]
#[test]
fn the_data_and_config_dirs_are_isolated() {
    engram_test_support::assert_isolated(
        &engramdb::storage::paths::global_data_dir().unwrap(),
        &engramdb::storage::paths::global_config_dir().unwrap(),
    );
}

use anyhow::Result;
use std::env;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Storage-engine targets pinned to `warn` in the default filter.
///
/// LanceDB logs every manifest load, scan plan and commit at `info`, and the
/// daemon writes its metrics to LanceDB *on shutdown* — so `RUST_LOG=info`
/// yielded a daemon log where 16 of 19 lines were storage bookkeeping and the
/// daemon's own three were buried. That output is now persisted and capped, so
/// crowding out a real failure is the difference between a diagnosis and a
/// haystack. These are a baseline, not an override: a later `RUST_LOG`
/// directive for the same target still wins.
const LANCE_QUIET: &[&str] = &[
    "lance=warn",
    "lance_core=warn",
    "lance_table=warn",
    "lance_datafusion=warn",
    "lance_io=warn",
    "lance_encoding=warn",
    "lancedb=warn",
];

use app::{Cli, Command, HookCommand, ProjectsCommand, TaskCommand};
use commands::{AddParams, ChallengeParams, QueryParams, UpdateParams};
use output::OutputFormatter;

use engramdb::daemon::DaemonCell;
use engramdb::storage::FileRegistry;
use prompter::InquirePrompter;

/// The `hook` subcommand names this binary understands, derived from
/// [`HookCommand`] rather than hardcoded so the list can never drift.
///
/// Used by the doctor's hook-configuration check to tell a supported hook
/// wiring from one this binary predates. The `external_subcommand` catch-all
/// carries no name of its own, so clap does not report it here.
pub fn supported_hook_subcommands() -> Vec<String> {
    use clap::Subcommand;
    HookCommand::augment_subcommands(clap::Command::new("hook"))
        .get_subcommands()
        .map(|sub| sub.get_name().to_string())
        .collect()
}

/// Parse the command line, failing open for hook invocations.
///
/// Claude Code runs `engramdb hook <event> …` from wiring that updates
/// independently of the binary, so a newer plugin can pass a flag (or a flag
/// value) this binary does not know. clap would exit 2, which Claude Code
/// treats as a *blocking* hook error. For a hook invocation, any parse error
/// other than help/version prints one warning and exits 0 **without running
/// the hook** (a flag the binary does not know may change what the hook
/// would do, so running it with the flag dropped is a guess; no context is
/// the fail-open contract). Every other command keeps clap's own exit.
pub fn parse_cli<I, T>(args: I) -> std::result::Result<Cli, std::process::ExitCode>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    use clap::error::ErrorKind;
    use clap::Parser;
    let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
    match Cli::try_parse_from(&args) {
        Ok(cli) => Ok(cli),
        Err(e) => {
            let informational = matches!(
                e.kind(),
                ErrorKind::DisplayHelp
                    | ErrorKind::DisplayVersion
                    | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
            );
            if informational || !is_hook_invocation(args.get(1..).unwrap_or_default()) {
                e.exit();
            }
            let rendered = e.to_string();
            let first = rendered.lines().next().unwrap_or("").trim();
            commands::hook::warn_unparseable_hook_args(first);
            Err(std::process::ExitCode::SUCCESS)
        }
    }
}

/// Whether a command runs the throttled compaction pass: every command that
/// works on a project store, from the main checkout or a linked worktree
/// alike, except hooks (they sit on Claude Code's per-tool-call hot path) and
/// the exempt commands that own their own store handling or none.
fn should_auto_compact(is_exempt: bool, is_hook: bool) -> bool {
    !is_exempt && !is_hook
}

/// Whether `args` (without `argv[0]`) invoke `engramdb hook …`: the first
/// argument that is neither a flag nor the value of a value-taking **global**
/// flag is `hook`.
///
/// The value-taking globals come from clap's own definition, so a new global
/// flag cannot desync this list.
pub fn is_hook_invocation(args: &[std::ffi::OsString]) -> bool {
    use clap::CommandFactory;
    let command = Cli::command();
    let mut long_with_value: Vec<String> = Vec::new();
    let mut short_with_value: Vec<char> = Vec::new();
    for arg in command.get_arguments() {
        if !(arg.is_global_set() && arg.get_action().takes_values()) {
            continue;
        }
        if let Some(long) = arg.get_long() {
            long_with_value.push(long.to_string());
        }
        long_with_value.extend(
            arg.get_all_aliases()
                .unwrap_or_default()
                .into_iter()
                .map(String::from),
        );
        if let Some(short) = arg.get_short() {
            short_with_value.push(short);
        }
    }
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let Some(text) = arg.to_str() else {
            return false;
        };
        if text == "--" {
            return iter.next().is_some_and(|next| next == "hook");
        }
        if let Some(long) = text.strip_prefix("--") {
            if !long.contains('=') && long_with_value.iter().any(|l| l == long) {
                iter.next();
            }
            continue;
        }
        if let Some(short) = text.strip_prefix('-') {
            if short.chars().count() == 1
                && short_with_value.contains(&short.chars().next().unwrap_or(' '))
            {
                iter.next();
            }
            continue;
        }
        return text == "hook";
    }
    false
}

/// The global registry, or — for a hook only — `None` with a warning when it
/// cannot be resolved (no config directory). A hook then runs unresolved
/// rather than exiting non-zero, which Claude Code would report on every
/// tool call.
fn registry_or_hook_fallback(
    registry: engramdb::storage::Result<FileRegistry>,
    is_hook: bool,
) -> Result<Option<FileRegistry>> {
    match registry {
        Ok(registry) => Ok(Some(registry)),
        Err(e) if is_hook => {
            tracing::warn!("engramdb hook: registry unavailable (continuing unresolved): {e}");
            Ok(None)
        }
        Err(e) => Err(e.into()),
    }
}

/// Run a hook in this process: the `Hook` arm of [`run`], also reached early
/// when the registry cannot be opened. Fails open: every error is logged and
/// `Ok(())` returned.
async fn dispatch_hook(
    command: Option<HookCommand>,
    dir: &std::path::Path,
    hook_input: Option<String>,
    in_process_flag: bool,
    stats_enabled: bool,
    started: std::time::Instant,
) -> Result<()> {
    // Hooks fire on every Read/Write/Edit and never create memories —
    // they deliberately skip provider resolution (no `backend`), see
    // `build_engine_without_providers`. The one model use is
    // UserPromptSubmit's situation classifier: a running daemon's
    // embedding model, else the embedding model alone in-process
    // (`--in-process` skips the daemon).
    let Some(call) = command.as_ref().and_then(commands::hook::hook_call) else {
        // Version skew: the Claude Code hook config names an event
        // this binary predates (or is a bare `engramdb hook`). Report
        // on stderr and exit 0 — see `warn_unknown_hook`.
        let name = match &command {
            Some(HookCommand::Unknown(args)) => args.first().map(String::as_str),
            _ => None,
        };
        commands::hook::warn_unknown_hook(name);
        return Ok(());
    };
    let input = hook_input.unwrap_or_else(commands::hook::read_stdin);
    let result = commands::hook::run_in_process(&call, dir, &input, in_process_flag).await;
    if stats_enabled {
        let session_id = commands::hook::event_session_id(&input);
        commands::hook::record_hook_stats(
            dir,
            call.name(),
            started.elapsed(),
            result.is_ok(),
            session_id.as_deref(),
        );
    }
    if let Err(e) = result {
        tracing::warn!("engramdb hook failed (continuing without context): {e}");
    }
    Ok(())
}

/// Install the stderr tracing subscriber: WARN by default, with the
/// [`LANCE_QUIET`] baseline under any `RUST_LOG` directives.
fn init_tracing() {
    // Initialize tracing so warnings (e.g. from reindex) are visible.
    // Defaults to WARN level; override with RUST_LOG env var.
    //
    // [`LANCE_QUIET`] is laid down first as a baseline, so a later `RUST_LOG`
    // directive for the same target still wins.
    let baseline = LANCE_QUIET.iter().fold(
        tracing_subscriber::EnvFilter::new("warn"),
        |filter, directive| filter.add_directive(directive.parse().expect("static directive")),
    );
    let filter = match std::env::var("RUST_LOG") {
        Ok(spec) if !spec.trim().is_empty() => spec
            .split(',')
            .filter_map(|d| d.trim().parse().ok())
            .fold(baseline, |filter, directive| {
                filter.add_directive(directive)
            }),
        _ => baseline,
    };
    // Colour only when a terminal is attached. `daemon run` redirects
    // stderr to a file when it is not, and escape sequences there defeat
    // `grep` and show up as literal bytes in `doctor`'s log tail.
    log_format(std::io::stderr().is_terminal(), std::io::stderr)
        .with_env_filter(filter)
        .init();
}

/// How log lines look, written through [`output::LogWriter`].
fn log_format<W: std::io::Write + 'static>(
    ansi: bool,
    make: impl Fn() -> W + Send + Sync + 'static,
) -> tracing_subscriber::fmt::SubscriberBuilder<
    tracing_subscriber::fmt::format::DefaultFields,
    tracing_subscriber::fmt::format::Format<tracing_subscriber::fmt::format::Full, ()>,
    tracing_subscriber::filter::LevelFilter,
    impl Fn() -> output::LogWriter<W> + Send + Sync + 'static,
> {
    tracing_subscriber::fmt()
        .with_ansi(ansi)
        .with_writer(move || output::LogWriter {
            inner: make(),
            ansi,
        })
        .without_time()
        .with_target(false)
}

/// Commands that own their own worktree handling or touch no memory store.
///
/// If we're inside a linked git worktree, every other command is routed
/// transparently to the main worktree's project: ensure it is initialized,
/// consolidate any memories that were written under this worktree's own
/// stray store, and register the worktree as a sub-project. `init` and
/// `serve` perform their own worktree handling (they own user-facing
/// messaging / run the MCP server); `completions` and `setup` don't touch
/// a memory store; `daemon` is a process-wide model host whose settings
/// come from the global config, not from any project.
fn is_exempt_command(command: &Command) -> bool {
    matches!(
        command,
        Command::Init { .. }
            | Command::Serve { .. }
            | Command::Completions { .. }
            | Command::Setup(app::SetupArgs { .. })
            | Command::Daemon { .. }
            | Command::Dashboard(app::DashboardArgs { .. })
            | Command::Health(app::HealthArgs { .. })
            | Command::Train(app::TrainArgs { .. })
            | Command::Remote { .. }
            | Command::Sync { .. }
    )
}

/// Route `dir` to the main worktree's project unless the command is exempt.
///
/// Hooks are dispatched with a fail-open backstop, but that can't catch
/// errors raised BEFORE dispatch — and worktree resolution hard-errors on a
/// corrupt registry.json (user-writable, untrusted) or an unwritable global
/// data dir. A failing PreToolUse hook breaks every Read/Write/Edit in the
/// Claude Code session, so for hooks a resolution failure degrades to the
/// unresolved dir (worst case: empty context) instead of exiting non-zero.
async fn resolve_command_dir(
    dir: PathBuf,
    registry: &FileRegistry,
    is_exempt: bool,
    is_hook: bool,
) -> Result<PathBuf> {
    if is_exempt {
        return Ok(dir);
    }
    match engramdb::storage::worktree::resolve_project_root(&dir, registry).await {
        Ok(resolved) => Ok(resolved),
        Err(e) if is_hook => {
            tracing::warn!(
                "engramdb hook: worktree resolution failed (continuing unresolved): {e}"
            );
            Ok(dir)
        }
        Err(e) => Err(e.into()),
    }
}

/// Best-effort, throttled housekeeping before a command runs.
async fn run_auto_maintenance(
    dir: &Path,
    registry: &FileRegistry,
    maintenance: &engramdb::types::MaintenanceConfig,
    no_maintenance: bool,
    is_exempt: bool,
    is_hook: bool,
    on_main_worktree: bool,
) {
    // When operating directly on the main worktree, run best-effort, throttled
    // housekeeping: clean up orphan/stale projects and quick-check the store's
    // health. Linked worktrees only link/consolidate (done by the resolution
    // above); the cleanup is concentrated on the main checkout. Honors the
    // `[maintenance]` config and the `--no-maintenance` flag. Failures are
    // logged and swallowed so they never block the actual command.
    // Hooks are additionally excluded: auto-maintenance is synchronous (a
    // registry prune + store doctor scan when the throttle window expires)
    // and hooks sit on Claude Code's PreToolUse hot path where that latency
    // is paid before every Read/Write/Edit. Any ordinary CLI command still
    // triggers maintenance on schedule.
    if !is_exempt && !is_hook && on_main_worktree {
        // Deliberately engine-less: a short-lived CLI process must not load
        // embedding models just for housekeeping, so §11.4 consolidation
        // gracefully skips here. The long-running MCP server passes its
        // engine (see `maintain_main_project`), which is where consolidation
        // actually runs.
        engramdb::ops::auto_maintain(dir, registry, maintenance, no_maintenance).await;
    }

    // Compaction rides a much shorter cadence than the full pass above,
    // because query latency tracks LanceDB fragment count and a write-heavy
    // session degrades every scan several-fold long before the 6-hour window
    // expires. The common case is one file stat: the throttle is checked
    // before the store is opened. Unlike the full pass it also runs from a
    // linked worktree: `dir` is already the main project there, which is the
    // store a worktree session writes to and fragments.
    if should_auto_compact(is_exempt, is_hook) {
        engramdb::ops::auto_compact(dir, maintenance, no_maintenance).await;
    }
}

/// Run the CLI application with parsed arguments.
///
/// This is the main entry point for the CLI. It determines the working directory,
/// creates an output formatter, and dispatches to the appropriate command handler.
///
/// # Arguments
/// * `cli` - Parsed command-line arguments
///
/// # Returns
/// Ok(()) on success, or an error if the command fails
pub async fn run(cli: Cli) -> Result<()> {
    // Start of the hook-latency clock (see `commands::hook::record_hook_stats`).
    let started = std::time::Instant::now();
    // A container health check runs every few seconds: it reads no config,
    // registry or store, and starts no maintenance pass.
    if let Command::Health(args) = &cli.command {
        let formatter = OutputFormatter::new(cli.format, cli.json, cli.no_color);
        return commands::run_health(args, &formatter);
    }
    init_tracing();

    // The `[remote]`/`[sync]` flags apply to every config read of this
    // process, so they are kept before anything reads one.
    match &cli.command {
        Command::Sync { flags, .. }
        | Command::Daemon {
            command: app::DaemonCommand::Run { sync: flags, .. },
        } => flags.install()?,
        _ => {}
    }
    // A harvest command that needs a transcript copy another device took
    // fetches it from the server (lazy fetching; a no-op without a remote).
    engramdb::sync::blobs::install_fetcher();

    // Determine working directory
    let dir = cli
        .dir
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    // Capture embedding backend override before moving cli fields
    let backend = cli.embedding_backend;

    // Resolve the in-process flag: --in-process CLI flag OR ENGRAMDB_IN_PROCESS
    // env var (any truthy string: "1", "true", "yes", "on").
    let in_process_flag = cli.in_process || engramdb::types::in_process_override();
    let spawn_daemon_flag = cli.spawn_daemon;

    // Hooks go to a running daemon first, before any project work here
    // (registry, worktree routing, config): the daemon does that itself
    // against warm state. Only a hook the daemon provably did not run falls
    // through to the in-process path below, with the stdin already read.
    let mut hook_input: Option<String> = None;
    // Whether an in-process hook run keeps its models out of the daemon:
    // `--in-process`, or a daemon that did not take the hook for a reason
    // that also rules out asking it for a model (`use_for_cli = false`, a
    // different session environment; `Delegated::RunHere`).
    let mut hook_in_process = in_process_flag;
    if let Command::Hook { command: Some(cmd) } = &cli.command {
        if let Some(call) = commands::hook::hook_call(cmd) {
            let input = commands::hook::read_stdin();
            // Stop fires at the end of every turn in every directory Claude
            // Code runs in: bail before any registry or config work where
            // there is no store (a linked worktree routes to its main one).
            if matches!(call, engramdb::daemon::HookCall::Stop)
                && !commands::hook::stop_may_apply(&dir)
            {
                return Ok(());
            }
            if !in_process_flag && call.delegable() {
                match commands::hook::delegate_to_daemon(&call, &dir, &input).await {
                    commands::hook::Delegated::Done => return Ok(()),
                    commands::hook::Delegated::RunHere { daemon_models } => {
                        hook_in_process = !daemon_models;
                    }
                }
            }
            hook_input = Some(input);
        }
    }

    // One process-wide DaemonCell — model-needing ops share it so the daemon
    // handle is cached and health-checked once per process, not per command.
    let daemon_cell = Arc::new(DaemonCell::new());

    // Create output formatter
    let formatter = OutputFormatter::new(cli.format, cli.json, cli.no_color);

    // Create global file-backed registry for all commands. A hook must not
    // fail on it (no resolvable config dir, an unwritable one): it runs
    // unresolved with no registry, the same degraded mode as a failed
    // worktree resolution below.
    let registry = match registry_or_hook_fallback(
        FileRegistry::global(),
        matches!(cli.command, Command::Hook { .. }),
    )? {
        Some(registry) => registry,
        None => {
            if let Command::Hook { command } = cli.command {
                let config_path = dir.join(".engramdb").join("config.toml");
                let config = engramdb::storage::config::load_config_or_default(&config_path).await;
                return dispatch_hook(
                    command,
                    &dir,
                    hook_input,
                    hook_in_process,
                    config.stats.enabled,
                    started,
                )
                .await;
            }
            unreachable!("registry_or_hook_fallback returns None only for a hook");
        }
    };

    let is_exempt = is_exempt_command(&cli.command);
    let is_hook = matches!(cli.command, Command::Hook { .. });
    // An ordinary command may compact an index file at its first open; a
    // hook (on the prompt's path), `serve`, `daemon` and `dashboard` (which
    // hold many stores) never do.
    if !is_hook && !is_exempt {
        engramdb::storage::allow_index_compaction();
    }
    // Whether this invocation is on the main worktree (or a plain, non-worktree
    // project) rather than inside a linked git worktree — decided from the
    // *original* cwd before resolution rewrites it to the main root.
    let on_main_worktree = engramdb::storage::detect_worktree_main(&dir).is_none();
    // The checkout the command ran in, before a worktree is routed to its
    // main project: `handoff` reads git from here.
    let checkout_dir = dir.clone();
    let dir = resolve_command_dir(dir, &registry, is_exempt, is_hook).await?;

    // Load the project config once (best-effort: defaults if absent/unreadable)
    // — used for the maintenance policy below. The daemon policy reads the
    // global config instead: the daemon is shared by every project.
    let config_path = dir.join(".engramdb").join("config.toml");
    let config = engramdb::storage::config::load_config_or_default(&config_path).await;

    let global = engramdb::storage::config::load_global_config_or_default().await;
    // A command that writes memories tells the daemon's sync loop which
    // stores to push, when it ends (the dashboard, which runs long, every
    // few seconds too). The daemon and the sync commands push themselves;
    // `serve` installs its own for a stdio session. Like any CLI contact
    // with the daemon, not with `--in-process` or `use_for_cli = false`.
    let collects_hints = !matches!(
        cli.command,
        Command::Daemon { .. }
            | Command::Serve { .. }
            | Command::Remote { .. }
            | Command::Sync { .. }
    ) && engramdb::sync::agent::install_hint_collector(
        &global,
        !in_process_flag && global.daemon.use_for_cli,
    );
    if collects_hints && matches!(cli.command, Command::Dashboard(_)) {
        engramdb::sync::agent::spawn_hint_flusher(std::time::Duration::from_secs(2));
    }

    run_auto_maintenance(
        &dir,
        &registry,
        &config.maintenance,
        cli.no_maintenance,
        is_exempt,
        is_hook,
        on_main_worktree,
    )
    .await;

    // Compute the daemon policy once per process from the global config.
    // Defaults (daemon.enabled=true, use_for_cli=true → ConnectOnly by default)
    // apply when the global config file is absent/unreadable.
    let daemon_policy = cli_daemon_policy(in_process_flag, spawn_daemon_flag, &global.daemon);

    // Create production prompter for interactive commands
    let prompter = InquirePrompter;

    // Dispatch to command handlers
    let result = match cli.command {
        Command::Init {
            no_embeddings,
            template,
        } => {
            commands::run_init(
                &dir,
                &registry,
                no_embeddings,
                template,
                backend,
                &formatter,
            )
            .await
        }
        Command::Add(app::AddArgs {
            type_,
            content,
            content_pos,
            summary,
            title,
            physical,
            logical,
            tags,
            criticality,
            confidence,
            details,
            visibility,
            supersedes,
            epistemic,
            premise,
            invalidated_by,
            origin_task,
            generality,
            valid_from,
            decay_strategy,
            decay_half_life,
            decay_ttl,
            decay_floor,
            interactive,
            editor,
            details_file,
            global,
            group,
            audience,
        }) => {
            commands::add::run_add(
                &dir,
                global,
                group,
                &registry,
                AddParams {
                    type_str: type_,
                    // The Quick Start's trailing positional form; --content
                    // wins (clap rejects both via conflicts_with anyway).
                    content: content.or(content_pos),
                    summary,
                    title,
                    physical,
                    logical,
                    tags,
                    criticality,
                    confidence,
                    details,
                    visibility_str: visibility,
                    supersedes,
                    audience,
                    epistemic,
                    premise,
                    invalidated_by,
                    origin_task,
                    generality,
                    valid_from,
                    decay_strategy,
                    decay_half_life,
                    decay_ttl,
                    decay_floor,
                    interactive,
                    editor,
                    details_file,
                },
                backend,
                &formatter,
                &prompter,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Get(app::GetArgs {
            id,
            full,
            raw,
            path,
            global,
        }) => commands::run_get(&dir, global, &id, full, raw, path, &formatter).await,
        Command::Query(app::QueryArgs {
            mode,
            query_pos,
            query,
            path,
            logical,
            type_,
            tags,
            min_criticality,
            max_results,
            detail_level,
            include_expired,
            epistemic,
            situation,
            include_invalidated,
            show_scores,
            expand_links,
            include_global,
            global,
            group,
        }) => {
            let retrieval_mode = match mode.as_str() {
                "rank" => engramdb::retrieval::engine::RetrievalMode::Rank,
                "filter" => engramdb::retrieval::engine::RetrievalMode::Filter,
                other => {
                    return Err(anyhow::anyhow!(
                        "Invalid --mode value {:?}; expected \"rank\" or \"filter\"",
                        other
                    ));
                }
            };

            // Explicit --query wins over positional.
            let query_text = query.or(query_pos);

            commands::query::run_query(
                &dir,
                global,
                group,
                QueryParams {
                    mode: retrieval_mode,
                    query: query_text,
                    path,
                    logical,
                    type_filter: type_,
                    tags,
                    min_criticality,
                    max_results,
                    detail_level,
                    include_expired,
                    epistemic,
                    situation,
                    include_invalidated,
                    show_scores,
                    expand_links,
                    include_global,
                },
                backend,
                &formatter,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::List(app::ListArgs {
            type_,
            epistemic,
            tags,
            status,
            scope,
            sort,
            reverse,
            limit,
            include_invalidated,
            global,
        }) => {
            commands::run_list(
                &dir,
                global,
                type_,
                epistemic,
                tags,
                status,
                scope,
                &sort,
                reverse,
                limit,
                include_invalidated,
                cli.verbose,
                &formatter,
            )
            .await
        }
        Command::Update(app::UpdateArgs {
            id,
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
            invalidate,
            superseded_by,
            decay_strategy,
            decay_half_life,
            decay_ttl,
            decay_floor,
            editor,
            global,
            group,
        }) => {
            commands::update::run_update(
                &dir,
                global,
                group,
                UpdateParams {
                    id,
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
                    invalidate,
                    superseded_by,
                    decay_strategy,
                    decay_half_life,
                    decay_ttl,
                    decay_floor,
                    editor,
                },
                backend,
                &formatter,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Delete(app::DeleteArgs { id, force, global }) => {
            commands::run_delete(&dir, global, &id, force, &formatter).await
        }
        Command::Verify { id, global } => commands::run_verify(&dir, global, &id, &formatter).await,
        Command::Link(app::LinkArgs {
            src,
            kind,
            dst,
            store,
            confidence,
            note,
            status,
            winner,
            global,
        }) => {
            commands::run_link(
                &dir,
                global,
                commands::LinkArgs {
                    src,
                    kind,
                    dst,
                    store,
                    confidence,
                    note,
                    status,
                    winner,
                },
                &formatter,
            )
            .await
        }
        Command::Unlink(app::UnlinkArgs {
            src,
            kind,
            dst,
            store,
            global,
        }) => commands::run_unlink(&dir, global, &src, &kind, &dst, store, &formatter).await,
        Command::Links(app::LinksArgs {
            id,
            all,
            kind,
            global,
        }) => commands::run_links(&dir, global, &id, all, &kind, &formatter).await,
        Command::Handoff { command } => {
            commands::run_handoff(
                &dir,
                &checkout_dir,
                command,
                backend,
                &formatter,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Task { command } => match command {
            TaskCommand::Current {
                name,
                session_id,
                global,
            } => commands::run_task_current(
                &dir,
                global,
                name.as_deref(),
                session_id.as_deref(),
                &formatter,
            ),
            TaskCommand::Complete { name, global } => {
                commands::run_task_complete(&dir, global, &name, &formatter).await
            }
        },
        Command::Config { top_tags, global } => {
            commands::run_config(&dir, global, top_tags, &formatter).await
        }
        Command::Stats(app::StatsArgs {
            all_projects,
            global,
            daemon,
            memory,
            top,
            by,
        }) => {
            let usage = commands::stats::UsageArgs {
                memory,
                top,
                by: by.into(),
            };
            commands::run_stats(
                &dir,
                global,
                daemon,
                backend,
                all_projects,
                usage,
                &formatter,
            )
            .await
        }
        Command::Doctor {
            command,
            global,
            fix,
            yes,
        } => {
            commands::run_doctor(
                &dir, global, command, fix, yes, backend, &prompter, &formatter,
            )
            .await
        }
        Command::Challenge(app::ChallengeArgs {
            id,
            evidence,
            source_file,
            against,
            global,
        }) => {
            commands::run_challenge(
                &dir,
                global,
                ChallengeParams {
                    id,
                    evidence,
                    source_file,
                    against,
                },
                &formatter,
            )
            .await
        }
        Command::Gc(app::GcArgs {
            confirm,
            threshold,
            global,
        }) => commands::run_gc(&dir, global, confirm, threshold, &formatter).await,
        Command::Compress(app::CompressArgs {
            scope,
            threshold,
            global,
        }) => commands::run_compress(&dir, global, scope, threshold, &formatter).await,
        Command::Serve {
            transport,
            port,
            listen,
            server,
        } => {
            let mode = commands::serve::ServeMode::from_args(transport.as_deref(), port, listen)?;
            commands::run_serve(&dir, mode, &server, backend, &formatter).await
        }
        Command::Daemon { command } => commands::run_daemon_cmd(command, &formatter).await,
        Command::Dashboard(app::DashboardArgs {
            port,
            bind,
            no_open,
            assets_dir,
            allow_writes,
            public_origin,
        }) => {
            commands::run_dashboard(
                &dir,
                commands::DashboardParams {
                    flags: engramdb::types::config::DashboardOverrides {
                        port,
                        bind,
                        allow_writes,
                        public_origin,
                    },
                    no_open,
                    assets_dir,
                },
                &formatter,
            )
            .await
        }
        // Handled before any project work, at the top of `run`.
        Command::Health(args) => commands::run_health(&args, &formatter),
        Command::Completions { shell } => {
            commands::run_completions(shell);
            Ok(())
        }
        Command::Migrate { dry_run, global } => {
            let target_dir = if global {
                engramdb::storage::paths::global_store_dir()?
            } else {
                dir.clone()
            };
            commands::run_migrate(&target_dir, global, dry_run, &formatter).await
        }
        Command::Rollback(app::RollbackArgs {
            target_version,
            dry_run,
            global,
        }) => {
            // Version 1 is represented as None internally (legacy format without
            // version field); unsupported versions are rejected (finding #22).
            let target = commands::rollback::resolve_rollback_target(target_version)?;
            let target_dir = if global {
                engramdb::storage::paths::global_store_dir()?
            } else {
                dir.clone()
            };
            commands::run_rollback(&target_dir, global, target, dry_run, &formatter).await
        }
        Command::Reindex(app::ReindexArgs {
            embeddings_only,
            index_only,
            archive_only,
            dry_run,
            force,
            incremental,
            global,
        }) => {
            commands::reindex::run_reindex(
                &dir,
                &registry,
                commands::reindex::ReindexParams {
                    global,
                    embeddings_only,
                    index_only,
                    archive_only,
                    dry_run,
                    force,
                    incremental,
                    embedding_backend: backend,
                },
                &formatter,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Review(app::ReviewArgs {
            scope,
            type_,
            challenged_only,
            stale_only,
            stale_after_days,
            global,
        }) => {
            commands::run_review(
                &dir,
                global,
                scope,
                type_,
                challenged_only,
                stale_only,
                stale_after_days,
                &formatter,
                &prompter,
            )
            .await
        }
        Command::Setup(app::SetupArgs {
            no_plugin,
            global,
            dry_run,
            claude_dir,
        }) => {
            commands::run_setup(
                &dir,
                no_plugin,
                global,
                dry_run,
                claude_dir.as_deref(),
                &formatter,
            )
            .await
        }
        Command::Hook { command } => {
            dispatch_hook(
                command,
                &dir,
                hook_input,
                hook_in_process,
                config.stats.enabled,
                started,
            )
            .await
        }
        // `discover` is the one `projects` subcommand that rebuilds an index
        // and therefore needs model providers, so it is dispatched here
        // alongside every other daemon-aware command rather than threading a
        // backend/cell/policy through `run_projects` for its sake alone.
        Command::Projects {
            command:
                Some(ProjectsCommand::Discover {
                    path,
                    max_depth,
                    hidden,
                    follow_symlinks,
                    yes,
                    dry_run,
                    no_index,
                }),
        } => {
            commands::run_discover(
                commands::DiscoverParams {
                    // No explicit path: scan from the project directory this
                    // invocation resolved to (cwd, or `--dir`).
                    root: path.unwrap_or(dir),
                    max_depth,
                    hidden,
                    follow_symlinks,
                    yes,
                    dry_run,
                    no_index,
                },
                &registry,
                &formatter,
                &prompter,
                backend,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Projects {
            command: Some(ProjectsCommand::Repair { force, no_index }),
        } => {
            commands::run_repair(
                &dir,
                &registry,
                force,
                no_index,
                &formatter,
                &prompter,
                backend,
                &daemon_cell,
                daemon_policy,
            )
            .await
        }
        Command::Projects { command } => {
            commands::run_projects(
                &dir,
                &registry,
                command,
                &formatter,
                &prompter,
                config.cli.project_list_grouping,
            )
            .await
        }
        Command::Groups { command } => {
            commands::run_groups(&dir, &registry, command, &prompter, &formatter).await
        }
        Command::Remote { command } => commands::sync::run_remote(command, &formatter).await,
        Command::Sync { command, .. } => commands::sync::run_sync(command, &formatter).await,
        Command::Harvest { command } => {
            commands::run_harvest(
                &dir,
                &registry,
                command,
                &config,
                &formatter,
                &prompter,
                commands::harvest::HarvestEngineContext {
                    backend,
                    cell: &daemon_cell,
                    policy: daemon_policy,
                },
            )
            .await
        }
        Command::Train(app::TrainArgs { args }) => commands::run_train(&args),
    };
    if collects_hints {
        engramdb::sync::agent::flush_hints(engramdb::sync::agent::HINT_TIMEOUT).await;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use engramdb::daemon::DaemonPolicy;
    use engramdb::types::DaemonConfig;

    /// A hook must not exit non-zero because the registry path cannot be
    /// resolved (on Linux `dirs` falls back to the passwd entry, so the real
    /// failure cannot be forced from a tier-2 test; the branch is tested here).
    #[test]
    fn a_hook_without_a_registry_falls_back() {
        let err = || {
            Err(engramdb::storage::StorageError::Validation(
                "Could not determine config directory".to_string(),
            ))
        };
        assert!(matches!(registry_or_hook_fallback(err(), true), Ok(None)));
        assert!(registry_or_hook_fallback(err(), false).is_err());
    }

    #[test]
    fn worktree_commands_compact_the_main_store() {
        // The decision no longer looks at whether the cwd is a linked
        // worktree: only exempt commands and hooks skip compaction.
        assert!(should_auto_compact(false, false));
        assert!(!should_auto_compact(true, false));
        assert!(!should_auto_compact(false, true));
    }

    #[test]
    fn is_hook_invocation_table() {
        let os = |v: &[&str]| v.iter().map(std::ffi::OsString::from).collect::<Vec<_>>();
        assert!(is_hook_invocation(&os(&["hook", "pre-tool-use"])));
        assert!(is_hook_invocation(&os(&["--format", "json", "hook", "x"])));
        assert!(is_hook_invocation(&os(&["--format=json", "hook", "x"])));
        assert!(is_hook_invocation(&os(&[
            "--dir",
            ".",
            "hook",
            "session-start"
        ])));
        assert!(!is_hook_invocation(&os(&["query", "hook"])));
        assert!(!is_hook_invocation(&os(&["--dir", "hook", "list"])));
        assert!(!is_hook_invocation(&os(&[])));
    }

    #[test]
    fn cli_policy_precedence() {
        let mut c = DaemonConfig::default();
        // Default: use_for_cli=true, enabled=true → ConnectOnly.
        assert_eq!(
            cli_daemon_policy(false, false, &c),
            DaemonPolicy::ConnectOnly
        );
        // --in-process → InProcess regardless of use_for_cli.
        assert_eq!(cli_daemon_policy(true, false, &c), DaemonPolicy::InProcess);
        // --spawn-daemon → ConnectOrSpawn.
        assert_eq!(
            cli_daemon_policy(false, true, &c),
            DaemonPolicy::ConnectOrSpawn
        );
        // use_for_cli=false + no --spawn-daemon → InProcess.
        c.use_for_cli = false;
        assert_eq!(cli_daemon_policy(false, false, &c), DaemonPolicy::InProcess);
        // daemon.enabled=false is the master switch — wins over --spawn-daemon.
        c.enabled = false;
        assert_eq!(cli_daemon_policy(false, true, &c), DaemonPolicy::InProcess);
    }
}
