//! Clap CLI application definitions.
//!
//! This module defines the command-line interface structure using Clap's derive macros.
//! It includes the main CLI struct, all subcommands, and output format options.

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

/// Subcommands for `engramdb hook`.
#[derive(Subcommand)]
pub enum HookCommand {
    /// Handle PreToolUse hook events (reads JSON from stdin, outputs additionalContext)
    PreToolUse,
    /// Handle SessionStart hook events (outputs high-criticality memories)
    SessionStart {
        /// Minimum criticality threshold for surfaced memories (0.0-1.0)
        #[arg(long, default_value = "0.6")]
        min_criticality: f64,
    },
    /// Handle UserPromptSubmit hook events (prompt-relevant memories with situation inference)
    UserPromptSubmit,
    /// Handle PostToolUse / PostToolUseFailure hook events (watch-path warnings on edits; the Bash retry prompt)
    PostToolUse,
    /// Handle SessionEnd hook events (housekeeping and the transcript copy; no context output)
    SessionEnd,
    /// Handle PreCompact hook events (store-your-memories reminder before compaction)
    PreCompact,
    /// Handle Stop hook events (asks once per session to save a handoff; runs in-process only)
    Stop,
    /// Catch-all for a hook event this binary does not know.
    ///
    /// The hook wiring in `.claude-plugin/plugin.json` and `settings.json` is
    /// installed independently of the binary (plugin marketplace update vs.
    /// `cargo install`), so a Claude Code config can name a `hook` subcommand
    /// that an older `engramdb` never shipped. Without this variant clap
    /// rejects the unknown name and exits 2 — which Claude Code treats as a
    /// *blocking* hook error, so a stale binary breaks every prompt in the
    /// session. Capturing it here routes the failure through the same
    /// fail-open contract the handlers already honor (see the backstop in
    /// `lib.rs` and `hook_all_subcommands_malformed_stdin_exit_zero`).
    ///
    /// Note that clap stops binding global args once it hands off to an
    /// external subcommand, so the trailing `--dir .` lands in this `Vec`
    /// rather than in `Cli::dir`. The handler only prints, so that is moot.
    #[command(external_subcommand)]
    Unknown(Vec<String>),
}

/// Subcommands for `engramdb task`.
#[derive(Subcommand)]
pub enum TaskCommand {
    /// Declare (or read, with no NAME) the task this session is working on
    Current {
        /// Task/feature name (short, human-readable)
        name: Option<String>,

        /// Session id (defaults to $CLAUDE_SESSION_ID / $MCP_SESSION_ID)
        #[arg(long = "session-id")]
        session_id: Option<String>,

        /// Operate on the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,
    },
    /// Mark a task finished: demote its task-scoped memories
    Complete {
        /// Task/feature name
        name: String,

        /// Operate on the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,
    },
}

/// Subcommands for `engramdb doctor`.
#[derive(Subcommand)]
pub enum DoctorCommand {
    /// Fast store health check (index consistency only)
    Store,
    /// Load each downloaded model and run a test inference to confirm it works
    Validate,
}

/// Subcommands for `engramdb daemon`.
#[derive(Subcommand)]
pub enum DaemonCommand {
    /// Run the daemon event loop (this is what MCP auto-spawns).
    Run {
        /// Unix socket to bind. Defaults to the shared per-user path
        /// (also overridable via ENGRAMDB_DAEMON_SOCKET).
        #[arg(long)]
        socket: Option<PathBuf>,

        /// Seconds to stay alive with no active connections before exiting.
        #[arg(long)]
        idle_timeout: Option<u64>,

        /// `[remote]` and `[sync]` settings for the sync loop.
        #[command(flatten)]
        sync: crate::sync_args::SyncArgs,
    },
    /// Show whether a daemon is running and its request metrics.
    Status {
        /// Socket to target. Overrides ENGRAMDB_DAEMON_SOCKET and config.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Ask a running daemon to exit gracefully.
    Stop {
        /// Socket to target. Overrides ENGRAMDB_DAEMON_SOCKET and config.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Stop a running daemon (if any) and start a fresh one.
    Restart {
        /// Socket to target. Overrides ENGRAMDB_DAEMON_SOCKET and config.
        #[arg(long)]
        socket: Option<PathBuf>,

        /// Idle timeout for the newly started daemon.
        #[arg(long)]
        idle_timeout: Option<u64>,
    },
}

/// Reject a blank `--memory` id at parse time.
///
/// `memories_created` is derived from how many ids were passed, so an empty
/// one made the ledger claim a memory that does not exist: `mark --memory ""`
/// reported "1 memory saved" and `ledger show` printed a blank line under
/// `Memories: 1`. Failing in clap names the flag and stops before anything is
/// written; `harvest_state::mark_harvested` refuses the same thing, which is
/// what covers the MCP `harvest_mark` tool.
fn parse_memory_id(value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(
            "a memory id cannot be empty — omit --memory entirely when the session yielded \
             nothing, which still records the review"
                .to_string(),
        );
    }
    Ok(trimmed.to_string())
}

/// Subcommands for `engramdb handoff`.
#[derive(Subcommand)]
pub enum HandoffCommand {
    /// Save a handoff: the note this session leaves for the next one
    ///
    /// The body is markdown with one `## <section>` heading per part (see
    /// `[handoff] sections`), read from --file, from the editor (-e), from
    /// --section flags, or from stdin. Branch, HEAD and status are read from
    /// git. Without --predecessor or --no-predecessor, the new handoff
    /// continues this session's last save, else the handoffs this session
    /// loaded; that needs a session id.
    Save {
        /// Read the body from this file (`-` for stdin)
        #[arg(long, short = 'f', conflicts_with_all = ["editor", "section"])]
        file: Option<PathBuf>,

        /// Write the body in $EDITOR, starting from the section template
        #[arg(long, short = 'e', conflicts_with = "section")]
        editor: bool,

        /// One section as NAME=TEXT (repeatable), e.g. --section "In Progress=step 3"
        #[arg(long = "section", value_name = "NAME=TEXT")]
        section: Vec<String>,

        /// Title (default: the first line of What Was Worked On)
        #[arg(long)]
        title: Option<String>,

        /// A handoff this one continues: name or id prefix (repeatable)
        #[arg(long = "predecessor", value_name = "NAME_OR_ID")]
        predecessors: Vec<String>,

        /// This handoff continues none
        #[arg(long, conflicts_with = "predecessors")]
        no_predecessor: bool,

        /// A fact learned this session, saved as its own memory and linked
        /// from the handoff (repeatable)
        #[arg(long = "learned", value_name = "TEXT")]
        learned: Vec<String>,

        /// Memory type of the --learned facts
        #[arg(long = "learned-type", default_value = "hazard")]
        learned_type: String,

        /// The task this work belongs to
        #[arg(long)]
        task: Option<String>,

        /// personal (default from [handoff] visibility) or shared
        #[arg(long)]
        visibility: Option<String>,

        /// Session id (defaults to $CLAUDE_SESSION_ID / $MCP_SESSION_ID)
        #[arg(long = "session-id")]
        session_id: Option<String>,
    },
    /// Load a handoff: by name or id, or this branch's open one
    ///
    /// With no NAME, loads the open handoff of the current branch; when the
    /// branch has several they are listed, and when it has none the
    /// project's newest open handoff is loaded. Prints what changed since
    /// the save, and records the load for the session.
    Load {
        /// A handoff name or id prefix
        target: Option<String>,

        /// Load for this branch instead of the current one
        #[arg(long, conflicts_with = "all_branches")]
        branch: Option<String>,

        /// Consider open handoffs of every branch
        #[arg(long)]
        all_branches: bool,

        /// Add the Pending Items and Lessons Learned of up to N predecessors
        #[arg(long, value_name = "N", default_value_t = 0)]
        ancestry: usize,

        /// Session id (defaults to $CLAUDE_SESSION_ID / $MCP_SESSION_ID)
        #[arg(long = "session-id")]
        session_id: Option<String>,

        /// Do not pull this project's store from the sync server first
        #[arg(long)]
        no_pull: bool,
    },
    /// List handoffs, newest first
    List {
        /// Only handoffs saved on this branch
        #[arg(long)]
        branch: Option<String>,

        /// Only open handoffs
        #[arg(long)]
        open: bool,

        /// Show how the handoffs continue each other
        #[arg(long, conflicts_with = "all_projects")]
        tree: bool,

        /// Every registered project on this machine, with each handoff's
        /// tidy signals and `stale` (older than `[handoff] max_age_days`)
        #[arg(long)]
        all_projects: bool,
    },
    /// Find open handoffs that look done, and close the chosen ones
    ///
    /// Signals: finished (no open task, In Progress and Pending Items
    /// empty), merged (the saved HEAD is in the base branch), branch-gone,
    /// superseded and superseded-base (a newer handoff on the same branch;
    /// confirm it continues the same work). Age is shown, never a signal.
    /// Each candidate lists its Key Decisions, Lessons Learned and User
    /// Preferences items: save the ones worth keeping as memories before
    /// you close it. Nothing is deleted: gc removes closed handoffs later.
    Tidy {
        /// Close these handoffs (names or id prefixes)
        #[arg(long = "apply", value_name = "NAME_OR_ID", num_args = 1..)]
        apply: Vec<String>,

        /// The close reason for --apply (default: what the first signal
        /// suggests, else finished)
        #[arg(long, requires = "apply")]
        reason: Option<String>,
    },
    /// Import the handoff plugin's files: .claude/handoffs/*.md, archived
    /// subfolders (imported closed) and the legacy .claude/handoff.md
    ///
    /// Names, sections, saved-by and loaded-by sessions and Current State
    /// are kept. A file imported before is skipped, so a second run adds
    /// nothing. The files stay in place.
    Import {
        /// The folder that holds .claude/ (default: the project)
        dir: Option<PathBuf>,

        /// Show what would be imported, write nothing
        #[arg(long)]
        dry_run: bool,
    },
    /// Close a handoff: the work is finished, with nothing next
    Close {
        /// A handoff name or id prefix
        target: String,

        /// finished, merged, superseded or abandoned
        #[arg(long, default_value = "finished")]
        reason: String,

        /// Also complete the handoff's task (as `task complete` does)
        #[arg(long)]
        complete_task: bool,
    },
    /// Undo `handoff close`
    Reopen {
        /// A handoff name or id prefix
        target: String,
    },
}

/// Subcommands for `engramdb harvest`.
#[derive(Subcommand)]
pub enum HarvestCommand {
    /// List past sessions in scope, newest activity first
    List {
        /// Only sessions active since this point: an RFC 3339 timestamp or a
        /// relative shorthand like `7d`, `12h`, `30m`, `2w`
        #[arg(long, value_name = "WHEN")]
        since: Option<String>,

        /// Maximum number of sessions to list
        #[arg(long, short = 'n')]
        limit: Option<usize>,

        /// Also list sessions already recorded as harvested
        #[arg(long)]
        include_harvested: bool,

        /// Include sessions with no human turns
        #[arg(long)]
        include_empty: bool,

        /// Ignore project scoping and list every session on this machine
        #[arg(long)]
        all_projects: bool,

        /// Session id to omit (typically the caller's own, still being written)
        #[arg(long, value_name = "ID")]
        exclude_session: Option<String>,
    },

    /// Print a budgeted digest of one session
    Show {
        /// Session id, or a unique prefix of one
        session_id: String,

        /// Character budget for the digest. Defaults to `[harvest]
        /// digest_budget` (200000); `0` means unlimited.
        #[arg(long)]
        max_chars: Option<usize>,

        /// Include the assistant's reasoning blocks (verbose)
        #[arg(long)]
        include_thinking: bool,

        /// Include subagent turns (verbose; subagents report back into the
        /// main thread, so their raw turns are largely duplicate volume)
        #[arg(long)]
        include_sidechains: bool,

        /// Omit the tool-call trace, leaving prompts and prose only
        #[arg(long)]
        no_tools: bool,

        /// Search every session on this machine, not just this project's
        #[arg(long)]
        all_projects: bool,
    },

    /// Record that a session has been reviewed, so it is not offered again
    Mark {
        /// Session id, or a unique prefix of one
        session_id: String,

        /// Id of a memory created from this session (repeatable). Omit when
        /// the session yielded nothing — recording a zero-yield review is
        /// what stops it being re-read on the next harvest.
        #[arg(long = "memory", value_name = "ID", value_parser = parse_memory_id)]
        memory_ids: Vec<String>,

        /// Search every session on this machine, not just this project's.
        /// Mirrors `show`, so a session you were able to digest is always a
        /// session you can mark as reviewed.
        #[arg(long)]
        all_projects: bool,

        /// Record the session as deliberately postponed rather than settled.
        /// Deferred sessions keep appearing in `harvest list`.
        #[arg(long, conflicts_with = "memory_ids")]
        defer: bool,

        /// Why the session was skipped or deferred
        #[arg(long)]
        note: Option<String>,

        /// Curated one-or-two-sentence summary of what this session was
        /// about, written into the search index alongside the decision
        #[arg(long)]
        summary: Option<String>,
    },

    /// Index one or more sessions for `harvest search`
    Index {
        /// Session id, or a unique prefix of one. Omit with `--all`.
        session_id: Option<String>,

        /// Index every session in scope that still has bytes behind it
        #[arg(long, conflicts_with = "session_id")]
        all: bool,

        /// Re-embed even when the digest text is unchanged
        #[arg(long)]
        force: bool,
    },

    /// Search indexed past conversations
    Search {
        /// What to look for
        query: String,

        /// Maximum number of conversations to return
        #[arg(long, short = 'n', default_value_t = 10)]
        limit: usize,

        /// Only conversations that ended since this point: an RFC 3339
        /// timestamp or a relative shorthand like `30d`, `12h`, `2w`
        #[arg(long, value_name = "WHEN")]
        since: Option<String>,

        /// Search every project's conversations on this machine
        #[arg(long)]
        all_projects: bool,
    },

    /// Set or replace a session's curated summary, re-embedding only it
    Summary {
        /// Session id, or a unique prefix of one
        session_id: String,

        /// The summary text. Pass an empty string to clear it.
        #[arg(conflicts_with_all = ["editor", "from_file"])]
        text: Option<String>,

        /// Compose the summary in $EDITOR
        #[arg(long, conflicts_with = "from_file")]
        editor: bool,

        /// Read the summary from a file (`-` for stdin)
        #[arg(long, value_name = "PATH")]
        from_file: Option<PathBuf>,
    },

    /// Forget a session's harvest record so it is offered again
    Reset {
        /// Session id, or a unique prefix of one
        session_id: String,
    },

    /// Inspect and manage the harvest ledger and its transcript archives
    Ledger {
        #[command(subcommand)]
        command: LedgerCommand,
    },
}

/// Subcommands for `engramdb harvest ledger`.
#[derive(Subcommand)]
pub enum LedgerCommand {
    /// List recorded sessions and their decisions
    List {
        /// Only entries with this decision (harvested, skipped, deferred,
        /// unreviewed)
        #[arg(long, value_name = "DECISION")]
        decision: Option<String>,

        /// Only entries at this stage (collected, indexed, compressed)
        #[arg(long, value_name = "STAGE")]
        stage: Option<String>,

        /// Only entries that still have an archived transcript
        #[arg(long)]
        with_archive: bool,
    },

    /// Show one entry in full, including archive metadata
    Show {
        /// Session id, or a unique prefix of one
        session_id: String,
    },

    /// Decompress an archived transcript back to a file
    Export {
        /// Session id, or a unique prefix of one
        session_id: String,

        /// Destination path (default: `<session-id>.jsonl` in the cwd)
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
    },

    /// Delete a ledger entry and/or its archive
    Rm {
        /// Session id, or a unique prefix of one
        session_id: String,

        /// Delete only the archived transcript, keeping the decision record
        #[arg(long)]
        archive_only: bool,

        /// Release the pin held by memories that cite this conversation, and
        /// delete the copy anyway
        #[arg(long)]
        unpin: bool,

        /// Skip confirmation prompt
        #[arg(long, short = 'f')]
        force: bool,
    },

    /// Evict archives past the retention limits (dry run by default)
    Prune {
        /// Override `[harvest] archive_retention_days` for this run (days, e.g. `90d`)
        #[arg(long, value_name = "WHEN")]
        older_than: Option<String>,

        /// Override `[harvest] archive_max_bytes` for this run
        #[arg(long, value_name = "BYTES")]
        max_bytes: Option<u64>,

        /// Actually delete (default is a dry run, like `gc` and `compress`)
        #[arg(long)]
        apply: bool,
    },
}

/// Subcommands for `engramdb projects`.
#[derive(Subcommand)]
pub enum ProjectsCommand {
    /// Show info about the current project (default)
    Info,
    /// List all registered projects
    List {
        /// Directory-header grouping for this listing, overriding the
        /// `[cli].project_list_grouping` config: `auto` (header only for
        /// folders with 2+ projects), `always` (header per folder), or
        /// `none` (flat, full-path rows). Worktrees nest in every mode.
        #[arg(long, value_name = "MODE")]
        group: Option<engramdb::types::ProjectListGrouping>,
    },
    /// Walk a directory tree for `.engramdb/` projects the registry doesn't
    /// know about, then offer to register and index each one.
    ///
    /// Useful after cloning a repo that carries its memories, restoring from a
    /// backup, or losing `registry.json`: those projects exist on disk but are
    /// invisible to `projects list` and every cross-project surface until they
    /// are registered.
    Discover {
        /// Directory to scan (defaults to the current project directory)
        path: Option<std::path::PathBuf>,
        /// Maximum directory depth to descend below the scan root
        #[arg(long, default_value_t = engramdb::ops::discover::DEFAULT_MAX_DEPTH)]
        max_depth: usize,
        /// Also descend into hidden (dot-prefixed) directories
        #[arg(long)]
        hidden: bool,
        /// Follow directory symlinks while scanning
        #[arg(long)]
        follow_symlinks: bool,
        /// Register every discovered project without prompting (in JSON mode, required unless --dry-run)
        #[arg(long, short = 'y')]
        yes: bool,
        /// Report what would be registered and exit without changing anything
        #[arg(long)]
        dry_run: bool,
        /// Register only — skip the index rebuild and re-embedding
        #[arg(long)]
        no_index: bool,
    },
    /// Re-key this project's registration to the ID it hashes to today.
    ///
    /// Adding a git remote after `engramdb init` changes the project's ID, so
    /// the registry keeps pointing at the old one: memories vanish from
    /// queries, group subscriptions detach, and personal memories become
    /// invisible. This migrates the registry entry (preserving subscriptions
    /// and worktree links), carries the personal memories across, and rebuilds
    /// the index.
    Repair {
        /// Skip confirmation prompt
        #[arg(long, short = 'f')]
        force: bool,
        /// Re-key only — skip the index rebuild and re-embedding
        #[arg(long)]
        no_index: bool,
    },
    /// Remove a project from the registry and reclaim its data directory.
    ///
    /// The data directory is kept WHOLE — index included — whenever it still
    /// holds personal memories, archived transcripts or conversation
    /// summaries, unless `--purge` is passed: a project ID
    /// derived from a git remote is shared by every clone of that remote on
    /// this machine, and the registry records only one of them, so deleting
    /// one registration can destroy another checkout's only copy.
    ///
    /// Refuses by default when the project has sub-projects (children).
    /// Re-run with `--cascade` to also delete descendants, or unlink the
    /// children first with `engramdb projects unlink <id>`.
    Delete {
        /// Project ID to delete
        project_id: String,
        /// Skip confirmation prompt (required in JSON mode)
        #[arg(long, short = 'f')]
        force: bool,
        /// Also delete all descendants (children and their children).
        #[arg(long)]
        cascade: bool,
        /// Also delete personal memories, archived transcripts and curated
        /// conversation summaries — none of which have another copy. Without
        /// this they are kept: a remote-derived project ID is shared by every
        /// clone of that remote, and the registry cannot see the others.
        #[arg(long)]
        purge: bool,
    },
    /// Show aggregate statistics across all projects
    Stats,
    /// Remove stale registry entries and orphan data directories.
    ///
    /// Stale: projects registered but whose path no longer exists on disk.
    /// Orphan: data directories under the global store not tracked by the registry.
    Prune {
        /// Skip confirmation prompt
        #[arg(long, short = 'f')]
        force: bool,
    },
    /// Link a project as a sub-project of another project.
    ///
    /// Memory operations on the child still target its own storage, but
    /// `engramdb projects list` displays the hierarchy, and a cascade delete
    /// of the parent will take the child with it.
    Link {
        /// Project ID of the child
        child: String,
        /// Project ID of the parent
        #[arg(long)]
        parent: String,
    },
    /// Remove the parent link on a project, promoting it back to a root project.
    Unlink {
        /// Project ID of the child
        project_id: String,
    },
    /// Forget another clone of this repository that is gone for good.
    ///
    /// Clones of one repository share one index, which remembers each of
    /// them. One deleted from a folder that looks like an unmounted drive
    /// (under /mnt, /media or /Volumes) is never forgotten on its own: the
    /// drive could come back. Until then `reindex` removes no memory, and
    /// `harvest ledger prune` can refuse to run. This removes the record and
    /// no file. From then on the conversation copies that only that clone's
    /// memories cite can be deleted, at once when the index does not hold
    /// all its memories (this asks first), and `reindex` drops the memories
    /// only it had from the index. Do not use it for a drive that is only
    /// unplugged.
    ForgetCheckout {
        /// Path of the clone, as the warning names it
        path: std::path::PathBuf,
        /// Do not ask when conversation copies can be deleted at once
        /// (required in JSON mode then)
        #[arg(long, short = 'y')]
        yes: bool,
    },
    /// Make one project an alias of another on the sync server.
    ///
    /// Use it when two machines gave the same project two ids (a folder
    /// with no git remote has an id derived from its path). The server
    /// merges what it holds of <FROM> into <TO> once and from then on serves
    /// <FROM> from <TO>: both machines see one memory set. No local file
    /// moves. Needs sync on for the global store (`engramdb remote attach`).
    /// An alias cannot be removed, and aliases do not chain.
    Alias {
        /// Project ID that becomes the alias
        from: String,
        /// Project ID it is an alias of
        to: String,
    },
}

/// Subcommands for `engramdb groups` (multi-project memory group stores).
///
/// A *group* is a named, machine-local memory store that a set of projects
/// subscribe to — the tier between one project and the machine-wide global
/// store. Membership lives in `registry.json` as per-project `subscriptions`.
#[derive(Subcommand)]
pub enum GroupsCommand {
    /// Create a named group store (idempotent; prints its group id).
    Create {
        /// Human-readable group name (case/whitespace-normalized into a stable id)
        name: String,
    },
    /// Subscribe the current project to a group (creating the group if needed).
    ///
    /// Subscribed groups fan into this project's queries by default, and the
    /// project may write to the group without tripping the cross-project gate.
    /// Prints the blast radius (group memory count + current subscribers) and
    /// confirms first; pair with --yes in non-interactive contexts.
    Subscribe {
        /// Group name to subscribe to
        name: String,
        /// Skip the blast-radius confirmation prompt (required in JSON mode)
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Unsubscribe the current project from a group (forgiving if not subscribed).
    ///
    /// Prints the blast radius (memories this project will stop seeing) and
    /// confirms first; pair with --yes in non-interactive contexts.
    Unsubscribe {
        /// Group name to unsubscribe from
        name: String,
        /// Skip the blast-radius confirmation prompt (required in JSON mode)
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// List all known groups and the current project's subscriptions.
    List,
    /// List the projects subscribed to a group (its blast radius) and how many
    /// memories the group holds.
    Members {
        /// Group name to inspect
        name: String,
    },
}

/// `engramdb remote`: the server this device replicates with.
#[derive(Subcommand, Debug)]
pub enum RemoteCommand {
    /// Replicate with a server: check it answers, write `[remote] url` to
    /// the global config, then run the first sync (every local memory is
    /// pushed, the server's are pulled).
    ///
    /// The transcript copies the SessionEnd hook keeps (whole conversations,
    /// verbatim) are uploaded too, and the server keeps them, unless the
    /// global config sets `[sync] transcripts = false` (default `true`).
    Attach {
        /// The server's URL (`https://memory.example.com`)
        url: String,
        /// A file of extra request headers for a proxy in front of the
        /// server (`Name: value` lines, mode 0600). Written as
        /// `[remote] headers_file`; the values never go on the command line.
        #[arg(long)]
        headers_file: Option<std::path::PathBuf>,
        /// Write the settings only; sync later with `engramdb sync`
        #[arg(long)]
        no_sync: bool,
    },
    /// Stop replicating: remove `[remote] url`. Every local memory stays.
    Detach,
}

/// `engramdb sync` subcommands.
#[derive(Subcommand, Debug)]
pub enum SyncCommand {
    /// Per store: pending local ops, the pull cursor, last push and pull
    Status,
    /// Replicate a project with no checkout here into the data dir's
    /// `hosted/<id>`
    AttachProject {
        /// The project's id on the server (16 hex characters)
        id: String,
    },
    /// Sync, then compare each store with the server's copy
    Verify,
    /// Copy every store on this machine into a new directory: memories, op
    /// logs, ledgers, transcript copies, usage and conversation tables, the
    /// registry and the config
    Backup {
        /// The directory to write (must not exist, or be empty)
        #[arg(long)]
        out: std::path::PathBuf,
    },
    /// Restore a backup into this machine's empty data and config
    /// directories, then rebuild every index
    Restore {
        /// The directory `sync backup` wrote
        #[arg(long)]
        from: std::path::PathBuf,
        /// Go back to this time (RFC 3339, e.g. 2026-12-01T09:00:00Z): the
        /// op logs drop every change after it, and devices follow
        #[arg(long, value_parser = parse_until)]
        until: Option<chrono::DateTime<chrono::Utc>>,
        /// Also reindex (and with --until rewind) a checkout that already has
        /// its own .engramdb/. Only on a machine that replaces the old one:
        /// it changes the memory files of that checkout
        #[arg(long)]
        rewrite_checkouts: bool,
    },
}

/// Output format for CLI commands.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum OutputFormat {
    /// Human-friendly colored output with formatting
    Pretty,
    /// JSON output for programmatic parsing
    Json,
    /// Plain text output without colors
    Plain,
}

/// `--top N`: a listing of zero memories is a mistake, not a request.
fn parse_top_n(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(0) => Err("must be at least 1".to_string()),
        Ok(n) => Ok(n),
        Err(e) => Err(e.to_string()),
    }
}

/// The read signal that orders `stats --top`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum UsageSortArg {
    /// Opened explicitly by id (`get`)
    Fetched,
    /// Rendered into an agent's context by a hook
    Injected,
    /// Returned by a `query`
    Returned,
}

impl From<UsageSortArg> for engramdb::ops::UsageSort {
    fn from(a: UsageSortArg) -> Self {
        match a {
            UsageSortArg::Fetched => Self::Fetched,
            UsageSortArg::Injected => Self::Injected,
            UsageSortArg::Returned => Self::Returned,
        }
    }
}

/// EngramDB command-line interface.
#[derive(Parser)]
#[command(
    name = "engramdb",
    about = "Project-scoped memory store for coding agents",
    version
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,

    /// Output format
    // `--json` is a shorthand for `--format json`; rejecting the combination
    // avoids the silently-ignored `--json --format pretty` case (finding #18).
    #[arg(long, global = true, value_enum, conflicts_with = "json")]
    pub format: Option<OutputFormat>,

    /// Output as JSON
    #[arg(long, global = true)]
    pub json: bool,

    /// Suppress non-essential output
    #[arg(long, short = 'q', global = true)]
    pub quiet: bool,

    /// Verbose output
    #[arg(long, short, global = true)]
    pub verbose: bool,

    /// No colored output
    #[arg(long, global = true)]
    pub no_color: bool,

    /// Working directory (default: current directory)
    #[arg(long, global = true)]
    pub dir: Option<PathBuf>,

    /// Embedding backend: auto, burn, or ollama ("onnx" is an alias of burn)
    #[arg(long = "embedding-backend", global = true)]
    pub embedding_backend: Option<engramdb::types::EmbeddingBackend>,

    /// Force in-process model loading — never contact the shared embedding
    /// daemon. Equivalent to setting ENGRAMDB_IN_PROCESS=1.
    #[arg(long = "in-process", global = true)]
    pub in_process: bool,

    /// Spawn the shared embedding daemon if it is not already running, then
    /// route through it. By default the CLI only uses a daemon that is already
    /// running (connect-only).
    #[arg(long = "spawn-daemon", global = true)]
    pub spawn_daemon: bool,

    /// Skip the automatic main-worktree maintenance pass (orphan-project
    /// cleanup + a quick store health check) for this invocation. Equivalent
    /// to setting ENGRAMDB_DISABLE_AUTO_MAINTENANCE=1.
    #[arg(long = "no-maintenance", global = true)]
    pub no_maintenance: bool,
}

/// Available CLI commands.
#[derive(Subcommand)]
pub enum Command {
    /// Initialize a new EngramDB store
    Init {
        /// Skip embedding model initialization
        #[arg(long)]
        no_embeddings: bool,

        /// Path to a config template file
        #[arg(long)]
        template: Option<PathBuf>,
    },

    /// Add a new memory
    Add(AddArgs),

    /// Get a memory by ID
    Get(GetArgs),

    /// Query memories (unified ranked / filtered retrieval).
    ///
    /// `--mode rank` returns every memory passing the type/tag/criticality
    /// filters, sorted by composite score (use for context-aware browsing).
    /// `--mode filter` requires a positive relevance signal — at least one of
    /// `--query`, `--logical`, `--path`, or `--tags` must be set.
    Query(QueryArgs),

    /// List all memories
    List(ListArgs),

    /// Update an existing memory
    Update(UpdateArgs),

    /// Delete a memory
    Delete(DeleteArgs),

    /// Task lifecycle: declare or complete the task this session works on
    Task {
        #[command(subcommand)]
        command: TaskCommand,
    },

    /// Handoffs: notes one session leaves for the next (save, load, list,
    /// close, reopen)
    Handoff {
        #[command(subcommand)]
        command: HandoffCommand,
    },

    /// Confirm a memory is still accurate (stamps verified_at; clears
    /// doctor-flagged needs_review)
    Verify {
        /// Memory ID (supports prefix matching)
        id: String,

        /// Operate on the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,
    },

    /// Link two memories with a typed edge (or update an existing edge)
    ///
    /// Kinds: contradicts, supersedes, supports, derived_from, related_to,
    /// duplicates. Symmetric kinds (contradicts, related_to, duplicates) are
    /// stored once and shown on both memories. Re-linking the same edge
    /// changes only what you pass (e.g. `--status rejected` keeps its note);
    /// a proposed link never changes an existing one.
    Link(LinkArgs),

    /// Remove an edge between two memories
    Unlink(UnlinkArgs),

    /// List a memory's edges, outbound and inbound
    Links(LinksArgs),

    /// Show effective config values, thresholds, and the store's top tags
    Config {
        /// Number of top tags to show (most-used first)
        #[arg(long)]
        top_tags: Option<usize>,

        /// Show config for the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,
    },

    /// Show statistics
    Stats(StatsArgs),

    /// Check environment and store health
    Doctor {
        #[command(subcommand)]
        command: Option<DoctorCommand>,

        /// Check the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,

        /// Offer to fix detected issues (reindex, download model, prune registry, repair a
        /// drifted project ID, init).
        /// Prompts on a terminal; in non-interactive contexts pair with --yes.
        #[arg(long)]
        fix: bool,

        /// Apply fixes without prompting (use with --fix; required to fix in non-TTY contexts)
        #[arg(long)]
        yes: bool,
    },

    /// Manage registered EngramDB projects
    Projects {
        #[command(subcommand)]
        command: Option<ProjectsCommand>,
    },

    /// Inspect past coding sessions for knowledge worth remembering
    ///
    /// Provides the raw material for the `/engram:harvest` slash command:
    /// `list` shows which sessions are in scope, `show` prints a budgeted
    /// digest of one, `mark` records that a session has been reviewed so it is
    /// not offered again, and `reset` undoes that record.
    ///
    /// `search` answers "did we ever discuss X" over past conversations,
    /// `index` builds the rows it reads (otherwise built by the maintenance
    /// pass), and `summary` attaches a curated description of a session to its
    /// row. `ledger` inspects and manages what has accumulated — the review
    /// decisions and the compressed transcript copies the SessionEnd hook
    /// keeps (`list`, `show`, `export`, `rm`, `prune`).
    ///
    /// Scope defaults to the root of this project's hierarchy plus every
    /// project registered under it — so from a git worktree that is the main
    /// checkout and its sibling worktrees too, since they share one memory
    /// store while filing transcripts under their own paths.
    Harvest {
        #[command(subcommand)]
        command: HarvestCommand,
    },

    /// Manage multi-project memory groups and this project's subscriptions
    Groups {
        #[command(subcommand)]
        command: GroupsCommand,
    },

    /// Replicate with a self-hosted server (`attach`, `detach`)
    Remote {
        #[command(subcommand)]
        command: RemoteCommand,
    },

    /// Push and pull once with the server in `[remote] url`; `status` shows
    /// each store's state
    Sync {
        /// `[remote]` and `[sync]` settings for this run.
        #[command(flatten)]
        flags: crate::sync_args::SyncArgs,

        #[command(subcommand)]
        command: Option<SyncCommand>,
    },

    /// Challenge a memory's validity
    Challenge(ChallengeArgs),

    /// Run garbage collection on low-relevance memories
    Gc(GcArgs),

    /// List compression candidates (actual compression requires MCP mode)
    Compress(CompressArgs),

    /// Start the MCP server (stdio, or a network server with --listen)
    ///
    /// Without `--listen`, serves one agent session over stdio. With
    /// `--listen`, runs a network MCP server at `/mcp` on every address
    /// given. A bare `--listen` reads the addresses from
    /// `ENGRAMDB_SERVER_LISTEN`, then `[server] listen` in the global config.
    Serve {
        /// Transport: `stdio` (the default). `sse` is deprecated; use `--listen`.
        #[arg(long)]
        transport: Option<String>,

        /// Port for the deprecated `--transport sse` (default 3100)
        #[arg(long)]
        port: Option<u16>,

        /// Run a network server on these addresses (comma-separated or repeated)
        ///
        /// Each address is an IP with a port (`127.0.0.1:7443`, `[::1]:7443`,
        /// `0.0.0.0:7443`), an IP alone (the port is `[server] default_port`,
        /// 7443), or a name with or without a port (`tailscale0`,
        /// `tailscale0:7443`, `localhost:7443`): a network interface binds
        /// all its addresses, any other name is looked up as a host name.
        /// Names are resolved once, at start. The server has no
        /// authentication of its own.
        #[arg(
            long,
            num_args = 0..=1,
            value_delimiter = ',',
            action = clap::ArgAction::Append,
            value_name = "ADDR[,ADDR...]",
            conflicts_with_all = ["transport", "port"],
        )]
        listen: Option<Vec<String>>,

        /// Network-server settings (they apply only to the network server)
        #[command(flatten)]
        server: crate::server_args::ServeServerArgs,
    },

    /// Check that a network server (`serve --listen`) is ready
    ///
    /// Asks `GET /readyz` on the server and exits 0 when it answers 200,
    /// 1 otherwise. Made for container health checks: it reads no config,
    /// store or registry, and needs no shell or HTTP client in the image.
    Health(HealthArgs),

    /// Open a local, read-only web dashboard of every store on this machine
    ///
    /// Serves on 127.0.0.1, opens your browser signed in, and prints the
    /// bare address (no token; `--no-open` prints the sign-in URL instead).
    /// Viewing a memory there does not count as using it. The one write
    /// path is reviewing proposed relations, and only with `--allow-writes`.
    Dashboard(DashboardArgs),

    /// Run the shared embedding daemon (normally auto-spawned by MCP)
    Daemon {
        #[command(subcommand)]
        command: DaemonCommand,
    },

    /// Generate shell completions
    Completions {
        /// Shell type
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },

    /// Migrate memory files to the latest format version
    Migrate {
        /// Only report what would be migrated, don't change files
        #[arg(long)]
        dry_run: bool,

        /// Migrate the global (cross-project) memory store instead of the current project
        #[arg(long)]
        global: bool,
    },

    /// Roll back memory files to a previous format version
    Rollback(RollbackArgs),

    /// Rebuild index and re-embed memories
    Reindex(ReindexArgs),

    /// Lifecycle hook handler for coding harnesses
    Hook {
        /// The harness whose hook protocol to read and print (default: the
        /// JSON Claude Code uses)
        #[arg(long, value_name = "ID")]
        harness: Option<String>,

        /// `None` when invoked as a bare `engramdb hook`. Optional rather than
        /// required so that case exits 0 through the same fail-open path as
        /// [`HookCommand::Unknown`], instead of clap's exit-2 usage error.
        #[command(subcommand)]
        command: Option<HookCommand>,
    },

    /// Set up Claude Code integration (hooks, MCP, ENGRAM.md, CLAUDE.md)
    Setup(SetupArgs),

    /// Interactive review of challenged/stale memories
    Review(ReviewArgs),

    /// Fine-tune local `.engw` models with LoRA (delegates to the optional `engram-train` binary)
    ///
    /// Forwards all trailing arguments to `engram-train` (`prepare`, `embed`,
    /// `rerank`, `nli`, `status`, `activate`, `rollback`). Keeps `engramdb`
    /// Burn-free while exposing local training under one CLI. Override the
    /// binary location with `ENGRAM_TRAIN_BIN`.
    Train(TrainArgs),
}

// Arguments of `engramdb train`. Trailing var-args with hyphen values enabled
// so every subcommand and flag reaches `engram-train` untouched.
#[derive(Args)]
pub struct TrainArgs {
    /// Arguments forwarded verbatim to `engram-train`
    #[arg(
        trailing_var_arg = true,
        allow_hyphen_values = true,
        value_name = "ARGS"
    )]
    pub args: Vec<String>,
}

// Arguments of `engramdb add`. A plain comment, not a doc
// comment: the `Command::Add` variant's doc is the help text.
#[derive(Args)]
pub struct AddArgs {
    /// Type of memory
    #[arg(long, short = 't', value_name = "TYPE")]
    pub type_: Option<String>,

    /// Memory content
    #[arg(long, short = 'c')]
    pub content: Option<String>,

    /// Memory content as a trailing positional (alternative to --content).
    /// This is the form the Quick Start uses: `engramdb add -t decision -s "..." "content"`.
    #[arg(value_name = "CONTENT", conflicts_with = "content")]
    pub content_pos: Option<String>,

    /// Brief summary (required; prompted for in an interactive terminal)
    #[arg(long, short = 's')]
    pub summary: Option<String>,

    /// Short title (a few words) for human-readable filenames
    #[arg(long, short = 'T')]
    pub title: Option<String>,

    /// Physical scope (file paths or globs, can be repeated)
    #[arg(long, short = 'p')]
    pub physical: Vec<String>,

    /// Logical scope (dot-notation domains, can be repeated)
    #[arg(long, short = 'l')]
    pub logical: Vec<String>,

    /// Tags (comma-separated or repeated)
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,

    /// Criticality score (0.0 to 1.0)
    #[arg(long)]
    pub criticality: Option<f64>,

    /// Confidence score (0.0 to 1.0)
    #[arg(long, default_value = "0.8")]
    pub confidence: f64,

    /// Extended details
    #[arg(long)]
    pub details: Option<String>,

    /// Visibility (shared or personal)
    #[arg(long)]
    pub visibility: Option<String>,

    /// Audience for a group/global share: project and/or group ids that may
    /// see this memory (comma-separated). Omit for whole-group visibility.
    /// Only meaningful with --group or --global.
    #[arg(long, value_delimiter = ',')]
    pub audience: Vec<String>,

    /// IDs of memories this one supersedes (comma-separated; full id or
    /// unique prefix — an id that matches nothing fails the command)
    #[arg(long)]
    pub supersedes: Option<String>,

    /// Epistemic class: fact, observation, or decision (defaults from type)
    #[arg(long)]
    pub epistemic: Option<String>,

    /// Premise this memory depends on (e.g. "while we pin ort rc.12")
    #[arg(long)]
    pub premise: Option<String>,

    /// Paths/globs whose change invalidates this memory (repeatable)
    #[arg(long = "invalidated-by")]
    pub invalidated_by: Vec<String>,

    /// Task/feature this memory was created for
    #[arg(long = "origin-task")]
    pub origin_task: Option<String>,

    /// Generality: project (default) or task
    #[arg(long)]
    pub generality: Option<String>,

    /// Valid-time start (RFC3339) — backdate when the claim became true
    #[arg(long = "valid-from")]
    pub valid_from: Option<String>,

    /// Decay strategy: none, linear, exponential, or step
    #[arg(long)]
    pub decay_strategy: Option<String>,

    /// Half-life in seconds for decay
    #[arg(long)]
    pub decay_half_life: Option<u64>,

    /// TTL in seconds for decay
    #[arg(long)]
    pub decay_ttl: Option<u64>,

    /// Minimum decay factor (0.0-1.0)
    #[arg(long)]
    pub decay_floor: Option<f64>,

    /// Launch interactive TUI prompts
    #[arg(long, short = 'i')]
    pub interactive: bool,

    /// Open $EDITOR for content entry
    #[arg(long, short = 'e')]
    pub editor: bool,

    /// Read details from file
    #[arg(long)]
    pub details_file: Option<PathBuf>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,

    /// Write the memory into the named group store instead of the current
    /// project. Repo-relative physical scope is stripped on group writes
    /// (see the multi-project-memories design). Mutually exclusive with
    /// `--global`.
    #[arg(long, conflicts_with = "global")]
    pub group: Option<String>,
}

// Arguments of `engramdb get`. A plain comment, not a doc
// comment: the `Command::Get` variant's doc is the help text.
#[derive(Args)]
pub struct GetArgs {
    /// Memory ID (supports prefix matching)
    pub id: String,

    /// Show complete details without truncation
    #[arg(long, short = 'f')]
    pub full: bool,

    /// Output the raw markdown file contents
    #[arg(long)]
    pub raw: bool,

    /// Print the memory's file path instead of content
    #[arg(long)]
    pub path: bool,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb query`. A plain comment, not a doc
// comment: the `Command::Query` variant's doc is the help text.
#[derive(Args)]
pub struct QueryArgs {
    /// Retrieval mode. Required.
    #[arg(long, value_parser = ["rank", "filter"])]
    pub mode: String,

    /// Search query text (positional). Alternatively pass `--query`.
    #[arg(value_name = "QUERY")]
    pub query_pos: Option<String>,

    /// Search query text (explicit flag; overrides positional when both set).
    #[arg(long = "query")]
    pub query: Option<String>,

    /// Physical path context (scoring signal).
    #[arg(long, short = 'p')]
    pub path: Option<String>,

    /// Logical scope context — dot-notation; scoring signal, not a filter. Repeatable.
    #[arg(long, short = 'l')]
    pub logical: Vec<String>,

    /// Filter by type (repeatable).
    #[arg(long, short = 't')]
    pub type_: Vec<String>,

    /// Filter by tags (comma-separated or repeated).
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,

    /// Minimum criticality threshold.
    #[arg(long)]
    pub min_criticality: Option<f64>,

    /// Maximum number of results.
    #[arg(long, short = 'n', default_value = "10")]
    pub max_results: usize,

    /// Detail level: summary, content, full.
    #[arg(long)]
    pub detail_level: Option<String>,

    /// Include expired memories.
    #[arg(long)]
    pub include_expired: bool,

    /// Filter by epistemic class: fact, observation, decision (repeatable).
    #[arg(long)]
    pub epistemic: Vec<String>,

    /// Your situation, to reweight classes: session_start, file_edit, debugging, design_choice.
    #[arg(long)]
    pub situation: Option<String>,

    /// Include invalidated memories (closed validity windows).
    #[arg(long = "include-invalidated")]
    pub include_invalidated: bool,

    /// Show relevance scores alongside results.
    #[arg(long)]
    pub show_scores: bool,

    /// Add up to N one-hop neighbours of the top results, over confirmed
    /// `supports`, `derived_from` and `related_to` edges (bare flag: 5;
    /// `--expand-links=N` for another N — the `=` is required, so a query
    /// after the flag stays the query; 0 = off; max 20). Defaults to
    /// `[retrieval].expand_links` (0). Added results are marked with the
    /// hit and edge they came through.
    #[arg(
        long,
        value_name = "N",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "5"
    )]
    pub expand_links: Option<usize>,

    /// Also merge global (cross-project) memories into the results.
    ///
    /// Runs the same query against the global store and folds its hits
    /// into the project results (deduplicated, re-sorted, truncated).
    /// Ignored when `--global` is set (already querying the global store).
    /// Note: groups this project is subscribed to already fan in
    /// automatically; this flag only adds the everyone/global store.
    #[arg(long)]
    pub include_global: bool,

    /// Query the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,

    /// Query a named group store directly (instead of the current project).
    /// Subscribed groups already fan into a normal project query; use this
    /// to inspect one group's memories in isolation.
    #[arg(long, conflicts_with = "global")]
    pub group: Option<String>,
}

// Arguments of `engramdb list`. A plain comment, not a doc
// comment: the `Command::List` variant's doc is the help text.
#[derive(Args)]
pub struct ListArgs {
    /// Filter by type (can be repeated)
    #[arg(long, short = 't')]
    pub type_: Vec<String>,

    /// Filter by epistemic class: fact, observation, decision (repeatable)
    #[arg(long)]
    pub epistemic: Vec<String>,

    /// Filter by tags (comma-separated or repeated)
    #[arg(long, value_delimiter = ',')]
    pub tags: Vec<String>,

    /// Filter by status
    #[arg(long, short = 's')]
    pub status: Option<String>,

    /// Filter by scope (matches physical or logical scopes)
    #[arg(long)]
    pub scope: Option<String>,

    /// Sort field: criticality (default), created, updated, type
    #[arg(long, default_value = "criticality")]
    pub sort: String,

    /// Reverse sort order
    #[arg(long, short = 'r')]
    pub reverse: bool,

    /// Maximum number of results to display
    #[arg(long, short = 'n')]
    pub limit: Option<usize>,

    /// Include invalidated memories (closed validity windows)
    #[arg(long = "include-invalidated")]
    pub include_invalidated: bool,

    /// List the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb update`. A plain comment, not a doc
// comment: the `Command::Update` variant's doc is the help text.
#[derive(Args)]
pub struct UpdateArgs {
    /// Memory ID (supports prefix matching)
    pub id: String,

    /// New type
    #[arg(long, short = 't')]
    pub type_: Option<String>,

    /// New content
    #[arg(long, short = 'c')]
    pub content: Option<String>,

    /// New summary
    #[arg(long, short = 's')]
    pub summary: Option<String>,

    /// New title (short, a few words, for human-readable filenames)
    #[arg(long, short = 'T')]
    pub title: Option<String>,

    /// New physical scope (replaces existing)
    #[arg(long, short = 'p')]
    pub physical: Vec<String>,

    /// New logical scope (replaces existing)
    #[arg(long, short = 'l')]
    pub logical: Vec<String>,

    /// New tags (comma-separated or repeated, replaces existing)
    // Replacing is mutually exclusive with incremental add/remove
    // (combining them is order-dependent and surprising) — finding #23.
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["tags_add", "tags_remove"])]
    pub tags: Vec<String>,

    /// Tags to add (comma-separated)
    #[arg(long = "tags-add")]
    pub tags_add: Option<String>,

    /// Tags to remove (comma-separated)
    #[arg(long = "tags-remove")]
    pub tags_remove: Option<String>,

    /// New criticality
    #[arg(long)]
    pub criticality: Option<f64>,

    /// New confidence
    #[arg(long)]
    pub confidence: Option<f64>,

    /// New details
    #[arg(long)]
    pub details: Option<String>,

    /// Read details from file
    #[arg(long = "details-file")]
    pub details_file: Option<PathBuf>,

    /// New visibility
    #[arg(long)]
    pub visibility: Option<String>,

    /// New status
    #[arg(long)]
    pub status: Option<String>,

    /// IDs of memories this one supersedes, replacing the whole list
    /// (`engramdb link` adds one). Comma-separated; full id or unique
    /// prefix — an id that matches nothing fails the command
    #[arg(long)]
    pub supersedes: Option<String>,

    /// Set the per-memory audience (project/group ids) for a group/global
    /// share (comma-separated). Only meaningful on a group/global memory.
    #[arg(long, value_delimiter = ',')]
    pub audience: Vec<String>,

    /// Clear the audience (whole-group visibility). Wins over --audience.
    #[arg(long)]
    pub clear_audience: bool,

    /// Epistemic class: fact, observation, or decision (defaults from type)
    #[arg(long)]
    pub epistemic: Option<String>,

    /// Premise this memory depends on (e.g. "while we pin ort rc.12")
    #[arg(long)]
    pub premise: Option<String>,

    /// Paths/globs whose change invalidates this memory (repeatable)
    #[arg(long = "invalidated-by")]
    pub invalidated_by: Vec<String>,

    /// Task/feature this memory was created for
    #[arg(long = "origin-task")]
    pub origin_task: Option<String>,

    /// Generality: project (default) or task
    #[arg(long)]
    pub generality: Option<String>,

    /// Valid-time start (RFC3339) — backdate when the claim became true
    #[arg(long = "valid-from")]
    pub valid_from: Option<String>,

    /// Clear the whole validity condition (premise/invalidated-by/origin-task/generality)
    #[arg(long = "clear-validity")]
    pub clear_validity: bool,

    /// Reopen a closed validity window (clears invalidated_at + superseded_by)
    #[arg(long = "clear-invalidated")]
    pub clear_invalidated: bool,

    /// Close the validity window now: the memory WAS true but no longer is.
    /// Preferred over delete — history stays queryable via --include-invalidated
    #[arg(long, conflicts_with = "clear_invalidated")]
    pub invalidate: bool,

    /// Id of the memory that supersedes this one (only with --invalidate)
    #[arg(long = "superseded-by", requires = "invalidate")]
    pub superseded_by: Option<String>,

    /// Decay strategy: none, linear, exponential, or step
    #[arg(long)]
    pub decay_strategy: Option<String>,

    /// Half-life in seconds for decay
    #[arg(long)]
    pub decay_half_life: Option<u64>,

    /// TTL in seconds for decay
    #[arg(long)]
    pub decay_ttl: Option<u64>,

    /// Minimum decay factor (0.0-1.0)
    #[arg(long)]
    pub decay_floor: Option<f64>,

    /// Open memory file in $EDITOR
    #[arg(long, short = 'e')]
    pub editor: bool,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,

    /// Update a memory in a named group store (instead of the current project)
    #[arg(long, conflicts_with = "global")]
    pub group: Option<String>,
}

// Arguments of `engramdb delete`. A plain comment, not a doc
// comment: the `Command::Delete` variant's doc is the help text.
#[derive(Args)]
pub struct DeleteArgs {
    /// Memory ID (supports prefix matching)
    pub id: String,

    /// Skip confirmation prompt
    #[arg(long, short = 'f')]
    pub force: bool,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb link`. A plain comment, not a doc
// comment: the `Command::Link` variant's doc is the help text.
#[derive(Args)]
pub struct LinkArgs {
    /// Source memory ID (supports prefix matching)
    pub src: String,

    /// Edge kind
    pub kind: String,

    /// Target memory ID (prefix matching within the same store; a full
    /// id for a target in another store)
    pub dst: String,

    /// The target's store, when it is not this one: `global`,
    /// `group:<name>`, or a project id
    #[arg(long)]
    pub store: Option<String>,

    /// How sure the link is, 0.0-1.0 (default 1.0)
    #[arg(long)]
    pub confidence: Option<f64>,

    /// Why the two are linked
    #[arg(long)]
    pub note: Option<String>,

    /// Review status: proposed, confirmed (default) or rejected. Not for
    /// `supersedes`, which is always confirmed (unlink it to reject it)
    #[arg(long)]
    pub status: Option<String>,

    /// Resolve a `contradicts` edge by direction: this memory (one of the
    /// two) supersedes the other, whose validity window closes. The edge
    /// is rewritten as `<winner> supersedes <loser>`
    #[arg(long, conflicts_with_all = ["status", "confidence", "store"])]
    pub winner: Option<String>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb unlink`. A plain comment, not a doc
// comment: the `Command::Unlink` variant's doc is the help text.
#[derive(Args)]
pub struct UnlinkArgs {
    /// Source memory ID (supports prefix matching)
    pub src: String,

    /// Edge kind
    pub kind: String,

    /// Target memory ID
    pub dst: String,

    /// The target's store, when it is not this one
    #[arg(long)]
    pub store: Option<String>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb links`. A plain comment, not a doc
// comment: the `Command::Links` variant's doc is the help text.
#[derive(Args)]
pub struct LinksArgs {
    /// Memory ID (supports prefix matching)
    pub id: String,

    /// Also show dangling, invalidated and rejected edges
    #[arg(long)]
    pub all: bool,

    /// Only these kinds (repeatable)
    #[arg(long)]
    pub kind: Vec<String>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb stats`. A plain comment, not a doc
// comment: the `Command::Stats` variant's doc is the help text.
#[derive(Args)]
pub struct StatsArgs {
    /// Include the cross-project telemetry breakdown.
    #[arg(long)]
    pub all_projects: bool,

    /// Show statistics for the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,

    /// Show the shared embedding daemon's metrics instead of memory-store stats
    #[arg(long)]
    pub daemon: bool,

    /// Show one memory's usage (returned / injected / fetched, writes, last 30 days)
    /// instead of store stats. Accepts a unique id prefix.
    #[arg(long, value_name = "ID", conflicts_with_all = ["daemon", "top", "all_projects"])]
    pub memory: Option<String>,

    /// Append the N most-used memories (N >= 1)
    #[arg(
        long,
        value_name = "N",
        value_parser = parse_top_n,
        conflicts_with_all = ["daemon", "all_projects"]
    )]
    pub top: Option<usize>,

    /// Which read signal orders --top; the others break ties (they are never summed)
    #[arg(long, value_enum, default_value_t = UsageSortArg::Fetched, requires = "top")]
    pub by: UsageSortArg,
}

// Arguments of `engramdb challenge`. A plain comment, not a doc
// comment: the `Command::Challenge` variant's doc is the help text.
#[derive(Args)]
pub struct ChallengeArgs {
    /// Memory ID (supports prefix matching)
    pub id: String,

    /// Evidence or reason for the challenge
    #[arg(long, short = 'e')]
    pub evidence: String,

    /// Source file that contradicts this memory
    #[arg(long)]
    pub source_file: Option<String>,

    /// The memory this one contradicts (id or prefix): also propose a
    /// `contradicts` edge between the two, for review with `engramdb link`
    #[arg(long)]
    pub against: Option<String>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb gc`. A plain comment, not a doc
// comment: the `Command::Gc` variant's doc is the help text.
#[derive(Args)]
pub struct GcArgs {
    /// Actually delete (default is dry-run)
    #[arg(long)]
    pub confirm: bool,

    /// Score threshold for GC (default from config)
    #[arg(long)]
    pub threshold: Option<f64>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb compress`. A plain comment, not a doc
// comment: the `Command::Compress` variant's doc is the help text.
#[derive(Args)]
pub struct CompressArgs {
    /// Filter by logical scope
    #[arg(long)]
    pub scope: Option<String>,

    /// Criticality threshold for candidates (default 0.4)
    #[arg(long)]
    pub threshold: Option<f64>,

    /// Operate on the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb health`. A plain comment, not a doc comment: the
// `Command::Health` variant's doc is the help text.
#[derive(Args)]
pub struct HealthArgs {
    /// Host or IP address of the server
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Port of the server [default: `ENGRAMDB_HEALTH_PORT`, else 7443]
    #[arg(long)]
    pub port: Option<u16>,

    /// Seconds to wait for the answer
    #[arg(long, default_value_t = 5)]
    pub timeout_secs: u64,
}

// Arguments of `engramdb dashboard`. A plain comment, not a doc
// comment: the `Command::Dashboard` variant's doc is the help text.
#[derive(Args)]
pub struct DashboardArgs {
    /// Port to listen on [config: dashboard.port; env: ENGRAMDB_DASHBOARD_PORT; default: 7341, or a free port when taken; 0: any free port]
    #[arg(long)]
    pub port: Option<u16>,

    /// Address to listen on. Anything but loopback is reachable from the network [config: dashboard.bind; env: ENGRAMDB_DASHBOARD_BIND; default: 127.0.0.1]
    #[arg(long)]
    pub bind: Option<std::net::IpAddr>,

    /// Print the sign-in URL (with its token) instead of opening a browser.
    /// Without it the terminal shows only the bare address, unless the
    /// browser cannot be launched
    #[arg(long)]
    pub no_open: bool,

    /// Serve the web files from this directory instead of the built-in copy (frontend development)
    #[arg(long, value_name = "DIR")]
    pub assets_dir: Option<PathBuf>,

    /// Allow the dashboard's one write: confirming or rejecting proposed relations between memories [config: dashboard.allow_writes; env: ENGRAMDB_DASHBOARD_ALLOW_WRITES]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = engramdb::types::settings::parse_bool)]
    pub allow_writes: Option<bool>,

    /// The origin a reverse proxy serves the dashboard at, such as https://dash.example.com (no path); the dashboard then also answers to that host, and the printed sign-in URL starts with it [config: dashboard.public_origin; env: ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN]
    #[arg(long, value_name = "URL")]
    pub public_origin: Option<String>,
}

// Arguments of `engramdb rollback`. A plain comment, not a doc
// comment: the `Command::Rollback` variant's doc is the help text.
#[derive(Args)]
pub struct RollbackArgs {
    /// Target format version (e.g., 1 for legacy YAML format). Defaults to 1.
    #[arg(long, default_value = "1")]
    pub target_version: u32,

    /// Only report what would be rolled back, don't change files
    #[arg(long)]
    pub dry_run: bool,

    /// Skip the confirmation prompt
    #[arg(short, long)]
    pub yes: bool,

    /// Roll back the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb reindex`. A plain comment, not a doc
// comment: the `Command::Reindex` variant's doc is the help text.
#[derive(Args)]
pub struct ReindexArgs {
    /// Only re-embed, don't rebuild index
    #[arg(long, conflicts_with = "index_only")]
    pub embeddings_only: bool,

    /// Only rebuild index, don't re-embed
    #[arg(long)]
    pub index_only: bool,

    /// Rebuild the conversation search rows from the stored transcript
    /// copies instead of touching memories. Mirrors `--embeddings-only`:
    /// a rebuild of one index, from bytes that were kept verbatim so a
    /// better reduction is always a re-derivation away.
    #[arg(long, conflicts_with_all = ["embeddings_only", "index_only", "global"])]
    pub archive_only: bool,

    /// Report what a reindex would rebuild, without changing anything
    ///
    /// The exact, unbudgeted currency check: every memory file is hashed
    /// against the digest its index row was built from, and — when an
    /// embedding provider is available — every memory's would-be
    /// embedding input is hashed against the digest stored with its
    /// vectors. This is the only surface that reports stale *vectors*;
    /// `doctor` has no engine and so can only report content drift.
    #[arg(long, conflicts_with = "archive_only")]
    pub dry_run: bool,

    /// Re-embed every memory, even ones whose vectors are provably current
    ///
    /// A plain reindex reuses vectors whose stored digest still matches
    /// what the current text, model and chunk width would produce. That
    /// makes it fast but leaves anything that damaged a chunk row without
    /// disturbing its digest in place. `--force` is the repair: it embeds
    /// everything unconditionally, which is what this command did before
    /// skipping existed.
    #[arg(long, conflicts_with_all = ["archive_only", "dry_run"])]
    pub force: bool,

    /// Rebuild only the index rows whose file changed since it was indexed
    ///
    /// Measured 56-72% faster than a full rebuild on a store where
    /// nothing changed. The saving scales down with how many files
    /// actually changed, and cannot reach 100%: deciding whether a file
    /// changed means reading and hashing it, so both paths enumerate,
    /// read and hash every file identically. What is skipped is the
    /// parse, the keyword-stem derivation and the row write.
    ///
    /// Both paths produce the same index. Ignored under `--force`, which
    /// rebuilds everything by definition.
    #[arg(long, conflicts_with_all = ["archive_only", "dry_run", "embeddings_only"])]
    pub incremental: bool,

    /// Move the index file aside without reading it, then rebuild
    ///
    /// For an index file so damaged that every command, a plain reindex
    /// too, ends with "Bus error" or "Aborted". The old file is kept beside
    /// the new one as `data.mdb.damaged`. Memory files, conversations and
    /// usage counts are not touched.
    #[arg(
        long,
        conflicts_with_all = ["archive_only", "dry_run", "embeddings_only", "incremental"]
    )]
    pub discard_index: bool,

    /// Reindex the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

// Arguments of `engramdb setup`. A plain comment, not a doc
// comment: the `Command::Setup` variant's doc is the help text.
#[derive(Args)]
pub struct SetupArgs {
    /// Skip plugin install in global mode; write hooks to settings.json and the MCP entry to ~/.claude.json
    #[arg(long)]
    pub no_plugin: bool,

    /// Install to ~/.claude/ instead of project-local .claude/
    #[arg(long)]
    pub global: bool,

    /// Show what would be changed without writing
    #[arg(long)]
    pub dry_run: bool,

    /// Override .claude directory path (for testing)
    #[arg(long, hide = true)]
    pub claude_dir: Option<PathBuf>,
}

// Arguments of `engramdb review`. A plain comment, not a doc
// comment: the `Command::Review` variant's doc is the help text.
#[derive(Args)]
pub struct ReviewArgs {
    /// Filter by logical scope
    #[arg(long)]
    pub scope: Option<String>,

    /// Filter by memory type
    #[arg(long, short = 't')]
    pub type_: Option<String>,

    /// Only show Status::Challenged memories
    #[arg(long)]
    pub challenged_only: bool,

    /// Only show Status::NeedsReview memories
    #[arg(long)]
    pub stale_only: bool,

    /// Recency trigger: also surface active memories not updated in more than
    /// N days. Bare `--stale-after-days` uses the 90-day default; omit the
    /// flag entirely to review only flagged memories.
    #[arg(long, num_args = 0..=1, default_missing_value = "90")]
    pub stale_after_days: Option<u64>,

    /// Review the global (cross-project) memory store instead of the current project
    #[arg(long)]
    pub global: bool,
}

/// An RFC 3339 time for `sync restore --until`.
fn parse_until(value: &str) -> Result<chrono::DateTime<chrono::Utc>, String> {
    chrono::DateTime::parse_from_rfc3339(value.trim())
        .map(|t| t.with_timezone(&chrono::Utc))
        .map_err(|e| format!("not an RFC 3339 time ({e}); for example 2026-12-01T09:00:00Z"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// clap's derive builds the arguments of every named-field variant of a
    /// subcommand enum inline, in one generated function, and in an
    /// unoptimized build that function's stack frame grows with each
    /// argument. `Command` used to hold all its variants' 183 arguments
    /// inline: its frame alone was about 1.5 MiB, and clap_derive 4.6.8 made
    /// the frames larger still, past the 2 MiB stack of a test thread, so
    /// every test that built the CLI aborted. The large variants now hold
    /// their arguments in `*Args` structs, so each struct's arguments are
    /// built in a frame of their own, one at a time.
    ///
    /// The whole tree builds in about 1 MiB today. This keeps a margin below
    /// the 2 MiB default: when it fails, move more arguments out of the
    /// largest frame rather than raise the budget.
    ///
    /// The derive generates a second large function per enum, the one that
    /// turns the matches into a `Cli` value (`from_arg_matches`), and shell
    /// completion walks the whole built tree, so the test runs both of those
    /// on the same stack too. CI runs it on Linux, macOS and Windows, whose
    /// debug frames differ. The binary itself parses on its main thread,
    /// which has 8 MiB on every platform (the OS default on Linux and macOS,
    /// `build.rs` on Windows); the 1.5 MiB budget is an early warning, and
    /// test threads get only the 2 MiB default.
    #[test]
    fn the_command_tree_builds_on_a_small_stack() {
        use clap::{CommandFactory, Parser, ValueEnum};
        const STACK_BUDGET: usize = 1536 * 1024;
        std::thread::Builder::new()
            .stack_size(STACK_BUDGET)
            .spawn(|| {
                let mut cmd = Cli::command();
                cmd.build();
                for args in [
                    &[
                        "engramdb", "add", "-t", "decision", "-s", "summary", "content",
                    ][..],
                    &["engramdb", "update", "abc123", "--tags", "a,b"],
                    &[
                        "engramdb",
                        "query",
                        "--mode",
                        "filter",
                        "some words",
                        "-n",
                        "3",
                    ],
                    &["engramdb", "list"],
                    &["engramdb", "harvest", "ledger", "list"],
                ] {
                    if let Err(e) = Cli::try_parse_from(args) {
                        panic!("{args:?} must parse: {e}");
                    }
                }
                for shell in clap_complete::Shell::value_variants() {
                    let mut out = Vec::new();
                    clap_complete::generate(*shell, &mut Cli::command(), "engramdb", &mut out);
                    assert!(!out.is_empty(), "{shell} completions are empty");
                }
            })
            .expect("spawn the build thread")
            .join()
            .expect("the command tree builds, parses and completes");
    }

    /// Every visible subcommand has a `## ` heading in the CLI reference.
    /// A heading may name several (`link` / `unlink` / `links`); every
    /// backticked name in a level-2 heading counts.
    #[test]
    fn every_command_is_in_the_cli_reference() {
        use clap::CommandFactory;
        let doc = include_str!("../../../docs/users/cli-reference.md");
        let documented: std::collections::HashSet<&str> = doc
            .lines()
            .filter_map(|l| l.strip_prefix("## "))
            .flat_map(|h| h.split('`').skip(1).step_by(2))
            .collect();
        let missing: Vec<String> = Cli::command()
            .get_subcommands()
            .filter(|c| !c.is_hide_set())
            .map(|c| c.get_name().to_string())
            .filter(|name| !documented.contains(name.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "commands without a heading in docs/users/cli-reference.md: {missing:?}"
        );
    }

    /// Epistemic-feature flag wiring: every new long flag must parse and land
    /// in the right field — a clap long-name typo ships silently otherwise.
    #[test]
    fn test_epistemic_flags_parse() {
        // add: all six epistemic fields.
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "content",
            "-s",
            "sum",
            "-t",
            "decision",
            "--epistemic",
            "decision",
            "--premise",
            "while rc12 is pinned",
            "--invalidated-by",
            "Cargo.lock",
            "--origin-task",
            "feat-x",
            "--generality",
            "task",
            "--valid-from",
            "2026-07-01T00:00:00Z",
        ])
        .expect("add epistemic flags must parse");
        match cli.command {
            Command::Add(AddArgs {
                epistemic,
                premise,
                invalidated_by,
                origin_task,
                generality,
                valid_from,
                ..
            }) => {
                assert_eq!(epistemic.as_deref(), Some("decision"));
                assert_eq!(premise.as_deref(), Some("while rc12 is pinned"));
                assert_eq!(invalidated_by, vec!["Cargo.lock"]);
                assert_eq!(origin_task.as_deref(), Some("feat-x"));
                assert_eq!(generality.as_deref(), Some("task"));
                assert_eq!(valid_from.as_deref(), Some("2026-07-01T00:00:00Z"));
            }
            _ => panic!("expected Add"),
        }

        // update: clear flags + invalidate + superseded-by.
        let cli = Cli::try_parse_from([
            "engramdb",
            "update",
            "some-id",
            "--clear-validity",
            "--invalidate",
            "--superseded-by",
            "other-id",
        ])
        .expect("update invalidate flags must parse");
        match cli.command {
            Command::Update(UpdateArgs {
                clear_validity,
                clear_invalidated,
                invalidate,
                superseded_by,
                ..
            }) => {
                assert!(clear_validity);
                assert!(!clear_invalidated);
                assert!(invalidate);
                assert_eq!(superseded_by.as_deref(), Some("other-id"));
            }
            _ => panic!("expected Update"),
        }
        // --superseded-by requires --invalidate; --invalidate conflicts with
        // --clear-invalidated.
        assert!(Cli::try_parse_from(["engramdb", "update", "id", "--superseded-by", "x"]).is_err());
        assert!(Cli::try_parse_from([
            "engramdb",
            "update",
            "id",
            "--invalidate",
            "--clear-invalidated"
        ])
        .is_err());

        // query: situation + epistemic filter + include-invalidated.
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "filter",
            "--query",
            "x",
            "--situation",
            "debugging",
            "--epistemic",
            "observation",
            "--include-invalidated",
        ])
        .expect("query epistemic flags must parse");
        match cli.command {
            Command::Query(QueryArgs {
                situation,
                epistemic,
                include_invalidated,
                ..
            }) => {
                assert_eq!(situation.as_deref(), Some("debugging"));
                assert_eq!(epistemic, vec!["observation"]);
                assert!(include_invalidated);
            }
            _ => panic!("expected Query"),
        }

        // query --expand-links: bare flag = 5, `=N`, absent = None.
        for (args, want) in [
            (&["--expand-links"][..], Some(5)),
            (&["--expand-links=2"][..], Some(2)),
            (&[][..], None),
        ] {
            let mut argv = vec!["engramdb", "query", "--mode", "filter", "x"];
            argv.extend_from_slice(args);
            let cli = Cli::try_parse_from(argv).expect("--expand-links must parse");
            match cli.command {
                Command::Query(QueryArgs { expand_links, .. }) => {
                    assert_eq!(expand_links, want, "{args:?}")
                }
                _ => panic!("expected Query"),
            }
        }
        // A query after the bare flag stays the query (`require_equals`):
        // without it, clap took "10" as N and "deploy freeze" as a bad N.
        for text in ["deploy freeze", "10"] {
            let cli = Cli::try_parse_from([
                "engramdb",
                "query",
                "--mode",
                "filter",
                "--expand-links",
                text,
            ])
            .expect("positional query after --expand-links must parse");
            match cli.command {
                Command::Query(QueryArgs {
                    expand_links,
                    query_pos,
                    ..
                }) => {
                    assert_eq!(expand_links, Some(5), "{text}");
                    assert_eq!(query_pos.as_deref(), Some(text));
                }
                _ => panic!("expected Query"),
            }
        }

        // list: epistemic filter + include-invalidated.
        let cli = Cli::try_parse_from([
            "engramdb",
            "list",
            "--epistemic",
            "fact",
            "--epistemic",
            "decision",
            "--include-invalidated",
        ])
        .expect("list epistemic flags must parse");
        match cli.command {
            Command::List(ListArgs {
                epistemic,
                include_invalidated,
                ..
            }) => {
                assert_eq!(epistemic, vec!["fact", "decision"]);
                assert!(include_invalidated);
            }
            _ => panic!("expected List"),
        }

        // verify + task subcommands.
        assert!(Cli::try_parse_from(["engramdb", "verify", "some-id"]).is_ok());
        assert!(Cli::try_parse_from([
            "engramdb",
            "task",
            "current",
            "feat-x",
            "--session-id",
            "s1"
        ])
        .is_ok());
        assert!(Cli::try_parse_from(["engramdb", "task", "current", "--global"]).is_ok());
        assert!(Cli::try_parse_from(["engramdb", "task", "complete", "feat-x"]).is_ok());
    }

    #[test]
    fn test_retrieve_with_query_long_flag() {
        // Test that `query --mode rank --query test` works without conflicting
        // with the global `-q` (quiet) flag.
        let result =
            Cli::try_parse_from(["engramdb", "query", "--mode", "rank", "--query", "test"]);
        assert!(
            result.is_ok(),
            "Failed to parse query --mode rank --query test: {:?}",
            result.err()
        );

        let cli = result.unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                mode,
                query,
                query_pos,
                ..
            }) => {
                assert_eq!(mode, "rank");
                let text = query.or(query_pos);
                assert_eq!(text, Some("test".to_string()));
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_completions_command_works() {
        // Test that completions bash works (this also previously panicked from -q conflict)
        let result = Cli::try_parse_from(["engramdb", "completions", "bash"]);
        assert!(
            result.is_ok(),
            "Failed to parse completions bash: {:?}",
            result.err()
        );

        let cli = result.unwrap();
        match cli.command {
            Command::Completions { shell } => {
                assert_eq!(shell, clap_complete::Shell::Bash);
            }
            _ => panic!("Expected Completions command"),
        }
    }

    #[test]
    fn test_quiet_flag_is_global() {
        let cli = Cli::try_parse_from(["engramdb", "-q", "list"]).unwrap();
        assert!(cli.quiet);
    }

    #[test]
    fn test_verbose_flag_is_global() {
        let cli = Cli::try_parse_from(["engramdb", "-v", "list"]).unwrap();
        assert!(cli.verbose);
    }

    #[test]
    fn test_format_flag_is_global() {
        let cli = Cli::try_parse_from(["engramdb", "--format", "json", "list"]).unwrap();
        match cli.format {
            Some(OutputFormat::Json) => {} // expected
            other => panic!("Expected Json, got {:?}", other),
        }
    }

    // Finding #18: `--json` and `--format` are mutually exclusive (so a
    // silently-ignored `--json --format pretty` is rejected instead).
    #[test]
    fn json_and_format_conflict() {
        // POSITIVE: each alone still parses.
        assert!(Cli::try_parse_from(["engramdb", "--json", "list"]).is_ok());
        assert!(Cli::try_parse_from(["engramdb", "--format", "pretty", "list"]).is_ok());
        // NEGATIVE (red before fix): together they must be rejected.
        assert!(
            Cli::try_parse_from(["engramdb", "--json", "--format", "pretty", "list"]).is_err(),
            "--json and --format must conflict"
        );
    }

    // Finding #23: incompatible flag combinations are rejected at parse time.
    #[test]
    fn reindex_embeddings_only_and_index_only_conflict() {
        assert!(Cli::try_parse_from(["engramdb", "reindex", "--embeddings-only"]).is_ok());
        assert!(Cli::try_parse_from(["engramdb", "reindex", "--index-only"]).is_ok());
        assert!(
            Cli::try_parse_from(["engramdb", "reindex", "--embeddings-only", "--index-only"])
                .is_err(),
            "--embeddings-only and --index-only must conflict"
        );
    }

    #[test]
    fn update_tags_replace_conflicts_with_add_remove() {
        assert!(Cli::try_parse_from(["engramdb", "update", "id", "--tags", "a,b"]).is_ok());
        assert!(Cli::try_parse_from(["engramdb", "update", "id", "--tags-add", "a"]).is_ok());
        assert!(
            Cli::try_parse_from(["engramdb", "update", "id", "--tags", "a", "--tags-add", "b"])
                .is_err(),
            "--tags (replace) must conflict with --tags-add"
        );
    }

    #[test]
    fn test_search_command_parses() {
        let cli =
            Cli::try_parse_from(["engramdb", "query", "--mode", "filter", "test query"]).unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                mode,
                query,
                query_pos,
                ..
            }) => {
                assert_eq!(mode, "filter");
                let text = query.or(query_pos);
                assert_eq!(text, Some("test query".to_string()));
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_add_command_all_flags() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--criticality",
            "0.5",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                type_,
                content,
                summary,
                criticality,
                ..
            }) => {
                assert_eq!(type_, Some("decision".to_string()));
                assert_eq!(content, Some("content".to_string()));
                assert_eq!(summary, Some("summary".to_string()));
                assert_eq!(criticality, Some(0.5));
            }
            _ => panic!("Expected Add command"),
        }
    }

    /// The Quick Start / README form: content as a trailing positional
    /// (`engramdb add -t decision -s "..." "content"`). Locks the documented
    /// examples to the parser so doc drift fails tests instead of users.
    #[test]
    fn test_add_trailing_positional_content_parses() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-s",
            "Use rustls",
            "We chose rustls over openssl for static builds",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                content,
                content_pos,
                ..
            }) => {
                assert_eq!(content, None);
                assert_eq!(
                    content_pos,
                    Some("We chose rustls over openssl for static builds".to_string())
                );
            }
            _ => panic!("Expected Add command"),
        }

        // --content and the positional are mutually exclusive.
        assert!(
            Cli::try_parse_from(["engramdb", "add", "-t", "decision", "-c", "x", "y"]).is_err()
        );
    }

    #[test]
    fn test_gc_command_flags() {
        let cli =
            Cli::try_parse_from(["engramdb", "gc", "--confirm", "--threshold", "0.1"]).unwrap();
        match cli.command {
            Command::Gc(GcArgs {
                confirm, threshold, ..
            }) => {
                assert!(confirm);
                assert_eq!(threshold, Some(0.1));
            }
            _ => panic!("Expected Gc command"),
        }
    }

    #[test]
    fn test_serve_command_defaults() {
        let cli = Cli::try_parse_from(["engramdb", "serve"]).unwrap();
        match cli.command {
            Command::Serve {
                transport,
                port,
                listen,
                ..
            } => {
                assert_eq!(transport, None);
                assert_eq!(port, None);
                assert_eq!(listen, None);
            }
            _ => panic!("Expected Serve command"),
        }
    }

    fn serve_listen(args: &[&str]) -> Option<Vec<String>> {
        let mut all = vec!["engramdb", "serve"];
        all.extend_from_slice(args);
        match Cli::try_parse_from(all).unwrap().command {
            Command::Serve { listen, .. } => listen,
            _ => panic!("Expected Serve command"),
        }
    }

    #[test]
    fn test_serve_listen_forms() {
        // Bare: network mode, addresses from env or config.
        assert_eq!(serve_listen(&["--listen"]), Some(vec![]));
        // A bare flag followed by another flag does not swallow it.
        assert_eq!(serve_listen(&["--listen", "--dir", "."]), Some(vec![]));
        assert_eq!(
            serve_listen(&["--listen", "0.0.0.0:7443"]),
            Some(vec!["0.0.0.0:7443".to_string()])
        );
        assert_eq!(
            serve_listen(&["--listen=127.0.0.1:1,tailscale0"]),
            Some(vec!["127.0.0.1:1".to_string(), "tailscale0".to_string()])
        );
        assert_eq!(
            serve_listen(&["--listen", "[::1]:1", "--listen", "eth0"]),
            Some(vec!["[::1]:1".to_string(), "eth0".to_string()])
        );
    }

    #[test]
    fn test_serve_listen_excludes_the_stdio_flags() {
        for extra in [["--transport", "stdio"], ["--port", "1"]] {
            let mut args = vec!["engramdb", "serve", "--listen"];
            args.extend_from_slice(&extra);
            assert!(Cli::try_parse_from(args).is_err(), "{extra:?}");
        }
    }

    #[test]
    fn test_daemon_run_command_parsing() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "daemon",
            "run",
            "--socket",
            "/tmp/x.sock",
            "--idle-timeout",
            "42",
        ])
        .unwrap();
        match cli.command {
            Command::Daemon {
                command:
                    DaemonCommand::Run {
                        socket,
                        idle_timeout,
                        ..
                    },
            } => {
                assert_eq!(socket, Some(PathBuf::from("/tmp/x.sock")));
                assert_eq!(idle_timeout, Some(42));
            }
            _ => panic!("Expected Daemon Run subcommand"),
        }
    }

    #[test]
    fn test_daemon_status_stop_restart_parsing() {
        // Bare status.
        match Cli::try_parse_from(["engramdb", "daemon", "status"])
            .unwrap()
            .command
        {
            Command::Daemon {
                command: DaemonCommand::Status { socket },
            } => assert_eq!(socket, None),
            _ => panic!("Expected Daemon Status"),
        }
        // Status with --socket override.
        match Cli::try_parse_from(["engramdb", "daemon", "status", "--socket", "/s.sock"])
            .unwrap()
            .command
        {
            Command::Daemon {
                command: DaemonCommand::Status { socket },
            } => assert_eq!(socket, Some(PathBuf::from("/s.sock"))),
            _ => panic!("Expected Daemon Status --socket"),
        }
        // Stop.
        match Cli::try_parse_from(["engramdb", "daemon", "stop"])
            .unwrap()
            .command
        {
            Command::Daemon {
                command: DaemonCommand::Stop { socket },
            } => assert_eq!(socket, None),
            _ => panic!("Expected Daemon Stop"),
        }
        // Restart with both options.
        match Cli::try_parse_from([
            "engramdb",
            "daemon",
            "restart",
            "--socket",
            "/r.sock",
            "--idle-timeout",
            "7",
        ])
        .unwrap()
        .command
        {
            Command::Daemon {
                command:
                    DaemonCommand::Restart {
                        socket,
                        idle_timeout,
                    },
            } => {
                assert_eq!(socket, Some(PathBuf::from("/r.sock")));
                assert_eq!(idle_timeout, Some(7));
            }
            _ => panic!("Expected Daemon Restart"),
        }
    }

    #[test]
    fn test_daemon_requires_subcommand() {
        // `daemon` with no subcommand is an error (it's a subcommand group).
        assert!(Cli::try_parse_from(["engramdb", "daemon"]).is_err());
    }

    #[test]
    fn test_stats_daemon_flag() {
        let cli = Cli::try_parse_from(["engramdb", "stats", "--daemon"]).unwrap();
        match cli.command {
            Command::Stats(StatsArgs {
                daemon,
                global,
                all_projects,
                ..
            }) => {
                assert!(daemon);
                assert!(!global);
                assert!(!all_projects);
            }
            _ => panic!("Expected Stats command"),
        }
        // Defaults: --daemon off.
        match Cli::try_parse_from(["engramdb", "stats"]).unwrap().command {
            Command::Stats(StatsArgs { daemon, .. }) => assert!(!daemon),
            _ => panic!("Expected Stats command"),
        }
    }

    #[test]
    fn stats_usage_flags_parse_and_conflict() {
        match Cli::try_parse_from(["engramdb", "stats", "--top", "5", "--by", "injected"])
            .unwrap()
            .command
        {
            Command::Stats(StatsArgs {
                top, by, memory, ..
            }) => {
                assert_eq!(top, Some(5));
                assert_eq!(by, UsageSortArg::Injected);
                assert_eq!(memory, None);
            }
            _ => panic!("Expected Stats command"),
        }
        match Cli::try_parse_from(["engramdb", "stats", "--memory", "abc"])
            .unwrap()
            .command
        {
            Command::Stats(StatsArgs { memory, by, .. }) => {
                assert_eq!(memory.as_deref(), Some("abc"));
                assert_eq!(by, UsageSortArg::Fetched, "the default order");
            }
            _ => panic!("Expected Stats command"),
        }
        assert!(Cli::try_parse_from(["engramdb", "stats", "--memory", "a", "--top", "3"]).is_err());
        assert!(Cli::try_parse_from(["engramdb", "stats", "--by", "returned"]).is_err());
        for bad in [
            &["engramdb", "stats", "--top", "0"][..],
            &["engramdb", "stats", "--top", "3", "--daemon"][..],
            &["engramdb", "stats", "--top", "3", "--all-projects"][..],
            &["engramdb", "stats", "--memory", "a", "--all-projects"][..],
        ] {
            assert!(
                Cli::try_parse_from(bad).is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    // List command parsing (6 tests)
    #[test]
    fn test_list_multiple_type_filters() {
        let cli =
            Cli::try_parse_from(["engramdb", "list", "-t", "decision", "-t", "hazard"]).unwrap();
        match cli.command {
            Command::List(ListArgs { type_, .. }) => {
                assert_eq!(type_, vec!["decision", "hazard"]);
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_list_tags_comma_delimiter() {
        let cli = Cli::try_parse_from(["engramdb", "list", "--tags", "a,b,c"]).unwrap();
        match cli.command {
            Command::List(ListArgs { tags, .. }) => {
                assert_eq!(tags, vec!["a", "b", "c"]);
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_list_tags_repeated() {
        let cli = Cli::try_parse_from(["engramdb", "list", "--tags", "a", "--tags", "b"]).unwrap();
        match cli.command {
            Command::List(ListArgs { tags, .. }) => {
                assert_eq!(tags, vec!["a", "b"]);
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_list_sort_values() {
        for sort_val in &["criticality", "created", "updated", "type"] {
            let cli = Cli::try_parse_from(["engramdb", "list", "--sort", sort_val]).unwrap();
            match cli.command {
                Command::List(ListArgs { sort, .. }) => {
                    assert_eq!(sort, *sort_val);
                }
                _ => panic!("Expected List command"),
            }
        }
    }

    #[test]
    fn test_list_limit_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "list", "--limit", "5"]).unwrap();
        match cli.command {
            Command::List(ListArgs { limit, .. }) => {
                assert_eq!(limit, Some(5));
            }
            _ => panic!("Expected List command"),
        }
    }

    #[test]
    fn test_list_combined_sort_reverse_limit() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "list",
            "--sort",
            "created",
            "--reverse",
            "--limit",
            "3",
        ])
        .unwrap();
        match cli.command {
            Command::List(ListArgs {
                sort,
                reverse,
                limit,
                ..
            }) => {
                assert_eq!(sort, "created");
                assert!(reverse);
                assert_eq!(limit, Some(3));
            }
            _ => panic!("Expected List command"),
        }
    }

    // Query (filter-mode) parsing — covers the old search surface.
    #[test]
    fn test_search_multiple_type_filters() {
        let cli = Cli::try_parse_from([
            "engramdb", "query", "--mode", "filter", "foo", "-t", "decision", "-t", "hazard",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs { type_, .. }) => {
                assert_eq!(type_, vec!["decision", "hazard"]);
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_search_physical_scope() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "filter",
            "foo",
            "-p",
            "src/main.rs",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs { path, .. }) => {
                assert_eq!(path, Some("src/main.rs".to_string()));
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_search_multiple_logical_scopes() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "filter",
            "foo",
            "-l",
            "db.schema",
            "-l",
            "app.core",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs { logical, .. }) => {
                assert_eq!(logical, vec!["db.schema", "app.core"]);
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_search_min_criticality() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "filter",
            "foo",
            "--min-criticality",
            "0.5",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                min_criticality, ..
            }) => {
                assert_eq!(min_criticality, Some(0.5));
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_search_max_results() {
        let cli = Cli::try_parse_from(["engramdb", "query", "--mode", "filter", "foo", "-n", "5"])
            .unwrap();
        match cli.command {
            Command::Query(QueryArgs { max_results, .. }) => {
                assert_eq!(max_results, 5);
            }
            _ => panic!("Expected Query command"),
        }
    }

    // Query (rank-mode) parsing — covers the old retrieve surface.
    #[test]
    fn test_retrieve_multiple_type_filters() {
        let cli = Cli::try_parse_from([
            "engramdb", "query", "--mode", "rank", "--path", "x", "-t", "decision", "-t", "hazard",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs { type_, .. }) => {
                assert_eq!(type_, vec!["decision", "hazard"]);
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_retrieve_tags_filter() {
        let cli = Cli::try_parse_from([
            "engramdb", "query", "--mode", "rank", "--path", "x", "--tags", "a,b",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs { tags, .. }) => {
                assert_eq!(tags, vec!["a", "b"]);
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_retrieve_min_criticality() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "rank",
            "--path",
            "x",
            "--min-criticality",
            "0.5",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                min_criticality, ..
            }) => {
                assert_eq!(min_criticality, Some(0.5));
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_retrieve_include_expired() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "query",
            "--mode",
            "rank",
            "--path",
            "x",
            "--include-expired",
        ])
        .unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                include_expired, ..
            }) => {
                assert!(include_expired);
            }
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_retrieve_detail_levels() {
        for level in &["summary", "content", "full"] {
            let cli = Cli::try_parse_from([
                "engramdb",
                "query",
                "--mode",
                "rank",
                "--path",
                "x",
                "--detail-level",
                level,
            ])
            .unwrap();
            match cli.command {
                Command::Query(QueryArgs { detail_level, .. }) => {
                    assert_eq!(detail_level, Some(level.to_string()));
                }
                _ => panic!("Expected Query command"),
            }
        }
    }

    #[test]
    fn test_retrieve_multiple_logical_scopes() {
        let cli =
            Cli::try_parse_from(["engramdb", "query", "--mode", "rank", "-l", "a", "-l", "b"])
                .unwrap();
        match cli.command {
            Command::Query(QueryArgs { logical, .. }) => {
                assert_eq!(logical, vec!["a", "b"]);
            }
            _ => panic!("Expected Query command"),
        }
    }

    // Add command parsing (4 tests)
    #[test]
    fn test_add_multiple_physical_scopes() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "test",
            "-s",
            "test",
            "-p",
            "src/*.rs",
            "-p",
            "tests/*.rs",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { physical, .. }) => {
                assert_eq!(physical, vec!["src/*.rs", "tests/*.rs"]);
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_multiple_logical_scopes() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "test",
            "-s",
            "test",
            "-l",
            "app.core",
            "-l",
            "db.schema",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { logical, .. }) => {
                assert_eq!(logical, vec!["app.core", "db.schema"]);
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_confidence_default() {
        let cli = Cli::try_parse_from([
            "engramdb", "add", "-t", "decision", "-c", "test", "-s", "test",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { confidence, .. }) => {
                assert!((confidence - 0.8).abs() < f64::EPSILON);
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_all_optional_flags() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--tags",
            "a,b",
            "-p",
            "src/main.rs",
            "-l",
            "app.core",
            "--criticality",
            "0.9",
            "--confidence",
            "0.7",
            "--details",
            "extra info",
            "--visibility",
            "personal",
            "--details-file",
            "/tmp/test.txt",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                type_,
                content,
                summary,
                tags,
                physical,
                logical,
                criticality,
                confidence,
                details,
                visibility,
                details_file,
                ..
            }) => {
                assert_eq!(type_, Some("decision".to_string()));
                assert_eq!(content, Some("content".to_string()));
                assert_eq!(summary, Some("summary".to_string()));
                assert_eq!(tags, vec!["a", "b"]);
                assert_eq!(physical, vec!["src/main.rs"]);
                assert_eq!(logical, vec!["app.core"]);
                assert_eq!(criticality, Some(0.9));
                assert!((confidence - 0.7).abs() < f64::EPSILON);
                assert_eq!(details, Some("extra info".to_string()));
                assert_eq!(visibility, Some("personal".to_string()));
                assert_eq!(
                    details_file,
                    Some(std::path::PathBuf::from("/tmp/test.txt"))
                );
            }
            _ => panic!("Expected Add command"),
        }
    }

    // Update command parsing (4 tests)
    #[test]
    fn test_update_all_fields() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "update",
            "abc123",
            "-t",
            "convention",
            "-c",
            "new content",
            "-s",
            "new summary",
            "-p",
            "src/lib.rs",
            "-l",
            "app.core",
            "--tags",
            "x,y",
            "--criticality",
            "0.5",
            "--confidence",
            "0.6",
            "--details",
            "detail text",
            "--visibility",
            "personal",
            "--status",
            "needsreview",
        ])
        .unwrap();
        match cli.command {
            Command::Update(UpdateArgs {
                id,
                type_,
                content,
                summary,
                physical,
                logical,
                tags,
                criticality,
                confidence,
                details,
                visibility,
                status,
                ..
            }) => {
                assert_eq!(id, "abc123");
                assert_eq!(type_, Some("convention".to_string()));
                assert_eq!(content, Some("new content".to_string()));
                assert_eq!(summary, Some("new summary".to_string()));
                assert_eq!(physical, vec!["src/lib.rs"]);
                assert_eq!(logical, vec!["app.core"]);
                assert_eq!(tags, vec!["x", "y"]);
                assert_eq!(criticality, Some(0.5));
                assert_eq!(confidence, Some(0.6));
                assert_eq!(details, Some("detail text".to_string()));
                assert_eq!(visibility, Some("personal".to_string()));
                assert_eq!(status, Some("needsreview".to_string()));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_tags_add_and_remove() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "update",
            "abc123",
            "--tags-add",
            "a",
            "--tags-remove",
            "b",
        ])
        .unwrap();
        match cli.command {
            Command::Update(UpdateArgs {
                tags_add,
                tags_remove,
                ..
            }) => {
                assert_eq!(tags_add, Some("a".to_string()));
                assert_eq!(tags_remove, Some("b".to_string()));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_details_file() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--details-file", "path.txt"])
                .unwrap();
        match cli.command {
            Command::Update(UpdateArgs { details_file, .. }) => {
                assert_eq!(details_file, Some(std::path::PathBuf::from("path.txt")));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_confidence() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--confidence", "0.9"]).unwrap();
        match cli.command {
            Command::Update(UpdateArgs { confidence, .. }) => {
                assert_eq!(confidence, Some(0.9));
            }
            _ => panic!("Expected Update command"),
        }
    }

    // Global flags / conflicts (3 tests)
    #[test]
    fn test_json_flag_and_format_json_both_set() {
        // #18: `--json` and `--format` are now mutually exclusive, so supplying
        // both (even `--format json`) is rejected rather than silently accepted.
        assert!(
            Cli::try_parse_from(["engramdb", "--json", "--format", "json", "list"]).is_err(),
            "--json and --format must conflict even when both request JSON"
        );
    }

    #[test]
    fn test_verbose_and_quiet_both_parse() {
        let cli = Cli::try_parse_from(["engramdb", "-v", "-q", "list"]).unwrap();
        assert!(cli.verbose);
        assert!(cli.quiet);
    }

    #[test]
    fn test_embedding_backend_values() {
        for backend in &["burn", "onnx", "ollama", "auto"] {
            let result = Cli::try_parse_from(["engramdb", "--embedding-backend", backend, "list"]);
            assert!(
                result.is_ok(),
                "Failed to parse --embedding-backend {}: {:?}",
                backend,
                result.err()
            );
        }
    }

    // Miscellaneous commands (3 tests)
    #[test]
    fn test_compress_with_scope() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "compress",
            "--scope",
            "app.core",
            "--threshold",
            "0.3",
        ])
        .unwrap();
        match cli.command {
            Command::Compress(CompressArgs {
                scope, threshold, ..
            }) => {
                assert_eq!(scope, Some("app.core".to_string()));
                assert_eq!(threshold, Some(0.3));
            }
            _ => panic!("Expected Compress command"),
        }
    }

    #[test]
    fn test_review_all_flags() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "review",
            "--scope",
            "x",
            "--type",
            "decision",
            "--challenged-only",
            "--stale-only",
        ])
        .unwrap();
        match cli.command {
            Command::Review(ReviewArgs {
                scope,
                type_,
                challenged_only,
                stale_only,
                ..
            }) => {
                assert_eq!(scope, Some("x".to_string()));
                assert_eq!(type_, Some("decision".to_string()));
                assert!(challenged_only);
                assert!(stale_only);
            }
            _ => panic!("Expected Review command"),
        }
    }

    #[test]
    fn test_review_stale_after_days_parsing() {
        // Flag omitted ⇒ None (review only flagged memories).
        let cli = Cli::try_parse_from(["engramdb", "review"]).unwrap();
        match cli.command {
            Command::Review(ReviewArgs {
                stale_after_days, ..
            }) => assert_eq!(stale_after_days, None),
            _ => panic!("Expected Review command"),
        }

        // Bare flag ⇒ Some(90) (the default window).
        let cli = Cli::try_parse_from(["engramdb", "review", "--stale-after-days"]).unwrap();
        match cli.command {
            Command::Review(ReviewArgs {
                stale_after_days, ..
            }) => assert_eq!(stale_after_days, Some(90)),
            _ => panic!("Expected Review command"),
        }

        // Explicit value ⇒ Some(N).
        let cli = Cli::try_parse_from(["engramdb", "review", "--stale-after-days", "30"]).unwrap();
        match cli.command {
            Command::Review(ReviewArgs {
                stale_after_days, ..
            }) => assert_eq!(stale_after_days, Some(30)),
            _ => panic!("Expected Review command"),
        }
    }

    #[test]
    fn test_projects_delete_parsing() {
        let cli =
            Cli::try_parse_from(["engramdb", "projects", "delete", "some-id", "--force"]).unwrap();
        match cli.command {
            Command::Projects {
                command:
                    Some(ProjectsCommand::Delete {
                        project_id,
                        force,
                        cascade,
                        purge,
                    }),
            } => {
                assert_eq!(project_id, "some-id");
                assert!(force);
                assert!(!cascade);
                assert!(!purge, "personal memories are kept unless asked for");
            }
            _ => panic!("Expected Projects Delete command"),
        }
    }

    #[test]
    fn test_projects_delete_cascade_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "projects", "delete", "some-id", "--cascade"])
            .unwrap();
        match cli.command {
            Command::Projects {
                command: Some(ProjectsCommand::Delete { cascade, .. }),
            } => assert!(cascade),
            _ => panic!("Expected Projects Delete command"),
        }
    }

    #[test]
    fn test_projects_link_parsing() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "projects",
            "link",
            "child-id",
            "--parent",
            "parent-id",
        ])
        .unwrap();
        match cli.command {
            Command::Projects {
                command: Some(ProjectsCommand::Link { child, parent }),
            } => {
                assert_eq!(child, "child-id");
                assert_eq!(parent, "parent-id");
            }
            _ => panic!("Expected Projects Link command"),
        }
    }

    #[test]
    fn test_global_flag_parses_for_single_store_commands() {
        let cli = Cli::try_parse_from(["engramdb", "list", "--global"]).unwrap();
        match cli.command {
            Command::List(ListArgs { global, .. }) => assert!(global),
            _ => panic!("Expected List command"),
        }

        let cli = Cli::try_parse_from([
            "engramdb", "add", "-t", "decision", "-c", "x", "-s", "y", "--global",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { global, .. }) => assert!(global),
            _ => panic!("Expected Add command"),
        }

        let cli = Cli::try_parse_from(["engramdb", "query", "--mode", "rank", "--global"]).unwrap();
        match cli.command {
            Command::Query(QueryArgs { global, .. }) => assert!(global),
            _ => panic!("Expected Query command"),
        }

        let cli = Cli::try_parse_from(["engramdb", "migrate", "--global"]).unwrap();
        match cli.command {
            Command::Migrate { global, .. } => assert!(global),
            _ => panic!("Expected Migrate command"),
        }
    }

    #[test]
    fn test_global_flag_defaults_false() {
        let cli = Cli::try_parse_from(["engramdb", "stats"]).unwrap();
        match cli.command {
            Command::Stats(StatsArgs { global, .. }) => assert!(!global),
            _ => panic!("Expected Stats command"),
        }
    }

    #[test]
    fn test_query_include_global_flag_parses() {
        let cli = Cli::try_parse_from(["engramdb", "query", "--mode", "rank", "--include-global"])
            .unwrap();
        match cli.command {
            Command::Query(QueryArgs {
                include_global,
                global,
                ..
            }) => {
                assert!(include_global);
                assert!(!global, "--include-global must not imply --global");
            }
            _ => panic!("Expected Query command"),
        }

        // Defaults to false when omitted.
        let cli = Cli::try_parse_from(["engramdb", "query", "--mode", "rank"]).unwrap();
        match cli.command {
            Command::Query(QueryArgs { include_global, .. }) => assert!(!include_global),
            _ => panic!("Expected Query command"),
        }
    }

    #[test]
    fn test_setup_global_flag_remains_independent() {
        // `setup --global` predates the store-targeting flag and means
        // "install to ~/.claude/" — it must keep parsing on its own.
        let cli = Cli::try_parse_from(["engramdb", "setup", "--global"]).unwrap();
        match cli.command {
            Command::Setup(SetupArgs { global, .. }) => assert!(global),
            _ => panic!("Expected Setup command"),
        }
    }

    #[test]
    fn test_projects_unlink_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "projects", "unlink", "child-id"]).unwrap();
        match cli.command {
            Command::Projects {
                command: Some(ProjectsCommand::Unlink { project_id }),
            } => assert_eq!(project_id, "child-id"),
            _ => panic!("Expected Projects Unlink command"),
        }
    }

    // ---- groups (multi-project memory membership) ----

    #[test]
    fn test_groups_create_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "groups", "create", "Backend Family"]).unwrap();
        match cli.command {
            Command::Groups {
                command: GroupsCommand::Create { name },
            } => assert_eq!(name, "Backend Family"),
            _ => panic!("Expected Groups Create command"),
        }
    }

    #[test]
    fn test_groups_subscribe_unsubscribe_parsing() {
        // Default: no --yes flag.
        let cli = Cli::try_parse_from(["engramdb", "groups", "subscribe", "grp"]).unwrap();
        match cli.command {
            Command::Groups {
                command: GroupsCommand::Subscribe { name, yes },
            } => {
                assert_eq!(name, "grp");
                assert!(!yes);
            }
            _ => panic!("Expected Groups Subscribe command"),
        }

        // --yes bypasses the confirmation prompt.
        let cli =
            Cli::try_parse_from(["engramdb", "groups", "unsubscribe", "grp", "--yes"]).unwrap();
        match cli.command {
            Command::Groups {
                command: GroupsCommand::Unsubscribe { name, yes },
            } => {
                assert_eq!(name, "grp");
                assert!(yes);
            }
            _ => panic!("Expected Groups Unsubscribe command"),
        }
    }

    #[test]
    fn test_groups_list_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "groups", "list"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Groups {
                command: GroupsCommand::List
            }
        ));
    }

    #[test]
    fn test_groups_members_parsing() {
        let cli = Cli::try_parse_from(["engramdb", "groups", "members", "grp"]).unwrap();
        match cli.command {
            Command::Groups {
                command: GroupsCommand::Members { name },
            } => assert_eq!(name, "grp"),
            _ => panic!("Expected Groups Members command"),
        }
    }

    #[test]
    fn test_groups_requires_subcommand() {
        // Unlike `projects` (which defaults to Info), `groups` requires an
        // explicit subcommand.
        assert!(Cli::try_parse_from(["engramdb", "groups"]).is_err());
    }

    #[test]
    fn test_add_group_flag_parses_and_conflicts_with_global() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "x",
            "-s",
            "y",
            "--group",
            "Backend Family",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { group, global, .. }) => {
                assert_eq!(group.as_deref(), Some("Backend Family"));
                assert!(!global);
            }
            _ => panic!("Expected Add command"),
        }

        // `--group` and `--global` are mutually exclusive.
        assert!(Cli::try_parse_from([
            "engramdb", "add", "-t", "decision", "-c", "x", "-s", "y", "--group", "g", "--global",
        ])
        .is_err());
    }

    // Add: supersedes and decay param parsing (7 tests)
    #[test]
    fn test_add_supersedes_flag() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--supersedes",
            "id1,id2,id3",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { supersedes, .. }) => {
                assert_eq!(supersedes, Some("id1,id2,id3".to_string()));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_audience_flag() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--group",
            "backend-family",
            "--audience",
            "projA,__g_x",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                audience, group, ..
            }) => {
                assert_eq!(audience, vec!["projA".to_string(), "__g_x".to_string()]);
                assert_eq!(group, Some("backend-family".to_string()));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_audience_defaults_empty() {
        let cli = Cli::try_parse_from([
            "engramdb", "add", "-t", "decision", "-c", "content", "-s", "summary",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { audience, .. }) => assert!(audience.is_empty()),
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_decay_strategy() {
        for strategy in &["none", "linear", "exponential", "step"] {
            let cli = Cli::try_parse_from([
                "engramdb",
                "add",
                "-t",
                "decision",
                "-c",
                "content",
                "-s",
                "summary",
                "--decay-strategy",
                strategy,
            ])
            .unwrap();
            match cli.command {
                Command::Add(AddArgs { decay_strategy, .. }) => {
                    assert_eq!(decay_strategy, Some(strategy.to_string()));
                }
                _ => panic!("Expected Add command"),
            }
        }
    }

    #[test]
    fn test_add_decay_half_life() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--decay-half-life",
            "3600",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                decay_half_life, ..
            }) => {
                assert_eq!(decay_half_life, Some(3600));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_decay_ttl() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--decay-ttl",
            "7200",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { decay_ttl, .. }) => {
                assert_eq!(decay_ttl, Some(7200));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_decay_floor() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--decay-floor",
            "0.1",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs { decay_floor, .. }) => {
                assert_eq!(decay_floor, Some(0.1));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_all_decay_params_combined() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "add",
            "-t",
            "decision",
            "-c",
            "content",
            "-s",
            "summary",
            "--supersedes",
            "old-id",
            "--decay-strategy",
            "exponential",
            "--decay-half-life",
            "3600",
            "--decay-ttl",
            "86400",
            "--decay-floor",
            "0.05",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                supersedes,
                decay_strategy,
                decay_half_life,
                decay_ttl,
                decay_floor,
                ..
            }) => {
                assert_eq!(supersedes, Some("old-id".to_string()));
                assert_eq!(decay_strategy, Some("exponential".to_string()));
                assert_eq!(decay_half_life, Some(3600));
                assert_eq!(decay_ttl, Some(86400));
                assert_eq!(decay_floor, Some(0.05));
            }
            _ => panic!("Expected Add command"),
        }
    }

    #[test]
    fn test_add_decay_defaults_to_none() {
        let cli = Cli::try_parse_from([
            "engramdb", "add", "-t", "decision", "-c", "content", "-s", "summary",
        ])
        .unwrap();
        match cli.command {
            Command::Add(AddArgs {
                supersedes,
                decay_strategy,
                decay_half_life,
                decay_ttl,
                decay_floor,
                ..
            }) => {
                assert_eq!(supersedes, None);
                assert_eq!(decay_strategy, None);
                assert_eq!(decay_half_life, None);
                assert_eq!(decay_ttl, None);
                assert_eq!(decay_floor, None);
            }
            _ => panic!("Expected Add command"),
        }
    }

    // Update: decay param parsing (5 tests)
    #[test]
    fn test_update_decay_strategy() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--decay-strategy", "linear"])
                .unwrap();
        match cli.command {
            Command::Update(UpdateArgs { decay_strategy, .. }) => {
                assert_eq!(decay_strategy, Some("linear".to_string()));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_decay_half_life() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--decay-half-life", "1800"])
                .unwrap();
        match cli.command {
            Command::Update(UpdateArgs {
                decay_half_life, ..
            }) => {
                assert_eq!(decay_half_life, Some(1800));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_decay_ttl() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--decay-ttl", "3600"]).unwrap();
        match cli.command {
            Command::Update(UpdateArgs { decay_ttl, .. }) => {
                assert_eq!(decay_ttl, Some(3600));
            }
            _ => panic!("Expected Update command"),
        }
    }

    #[test]
    fn test_update_decay_floor() {
        let cli =
            Cli::try_parse_from(["engramdb", "update", "abc123", "--decay-floor", "0.2"]).unwrap();
        match cli.command {
            Command::Update(UpdateArgs { decay_floor, .. }) => {
                assert_eq!(decay_floor, Some(0.2));
            }
            _ => panic!("Expected Update command"),
        }
    }

    // Doctor command parsing
    #[test]
    fn test_doctor_no_subcommand() {
        let cli = Cli::try_parse_from(["engramdb", "doctor"]).unwrap();
        match cli.command {
            Command::Doctor { command, .. } => {
                assert!(command.is_none());
            }
            _ => panic!("Expected Doctor command"),
        }
    }

    #[test]
    fn test_doctor_store_subcommand() {
        let cli = Cli::try_parse_from(["engramdb", "doctor", "store"]).unwrap();
        match cli.command {
            Command::Doctor {
                command: Some(DoctorCommand::Store),
                ..
            } => {} // expected
            _ => panic!("Expected Doctor Store subcommand"),
        }
    }

    #[test]
    fn test_update_all_decay_params_combined() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "update",
            "abc123",
            "--decay-strategy",
            "step",
            "--decay-half-life",
            "7200",
            "--decay-ttl",
            "14400",
            "--decay-floor",
            "0.15",
        ])
        .unwrap();
        match cli.command {
            Command::Update(UpdateArgs {
                decay_strategy,
                decay_half_life,
                decay_ttl,
                decay_floor,
                ..
            }) => {
                assert_eq!(decay_strategy, Some("step".to_string()));
                assert_eq!(decay_half_life, Some(7200));
                assert_eq!(decay_ttl, Some(14400));
                assert_eq!(decay_floor, Some(0.15));
            }
            _ => panic!("Expected Update command"),
        }
    }

    /// `harvest mark --memory ""` used to be accepted: the ledger then
    /// recorded `memory_ids: [""]` with `memories_created: 1`, so
    /// `ledger show` claimed a memory and printed a blank line where its id
    /// should have been. Rejecting at parse names the flag and writes nothing.
    #[test]
    fn harvest_mark_rejects_an_empty_memory_id() {
        for blank in ["", "   ", "\t"] {
            let parsed =
                Cli::try_parse_from(["engramdb", "harvest", "mark", "s1", "--memory", blank]);
            let Err(err) = parsed else {
                panic!("an empty --memory must not parse (blank {blank:?})");
            };
            let rendered = err.to_string();
            assert!(
                rendered.contains("cannot be empty"),
                "the error must name the problem, got: {rendered}"
            );
        }

        // The zero-yield form the message points at still works, and a real
        // id is untouched (trimmed, not rejected).
        let cli = Cli::try_parse_from(["engramdb", "harvest", "mark", "s1"]).unwrap();
        match cli.command {
            Command::Harvest {
                command: HarvestCommand::Mark { memory_ids, .. },
            } => assert!(memory_ids.is_empty()),
            _ => panic!("expected harvest mark"),
        }
        let cli =
            Cli::try_parse_from(["engramdb", "harvest", "mark", "s1", "--memory", " abc123 "])
                .unwrap();
        match cli.command {
            Command::Harvest {
                command: HarvestCommand::Mark { memory_ids, .. },
            } => assert_eq!(memory_ids, vec!["abc123".to_string()]),
            _ => panic!("expected harvest mark"),
        }
    }

    /// `--stage` enumerated its values while `--decision` did not, so the one
    /// flag whose vocabulary is not guessable was the one `--help` withheld.
    #[test]
    fn ledger_list_help_enumerates_both_filters() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let help = cmd
            .find_subcommand_mut("harvest")
            .and_then(|c| c.find_subcommand_mut("ledger"))
            .and_then(|c| c.find_subcommand_mut("list"))
            .expect("harvest ledger list exists")
            .render_long_help()
            .to_string();
        for value in ["harvested", "skipped", "deferred", "unreviewed"] {
            assert!(help.contains(value), "--decision must list {value}: {help}");
        }
        for value in ["collected", "indexed", "compressed"] {
            assert!(help.contains(value), "--stage must list {value}: {help}");
        }
    }

    /// `harvest --help` named only `list`/`show`/`mark`, omitting the whole
    /// search-and-ledger surface a reader would otherwise never learn about
    /// from the long description.
    #[test]
    fn harvest_long_help_names_every_subcommand() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let harvest = cmd
            .find_subcommand_mut("harvest")
            .expect("harvest exists")
            .clone();
        let help = harvest.clone().render_long_help().to_string();
        for name in harvest
            .get_subcommands()
            .map(|s| s.get_name().to_string())
            .filter(|n| n != "help")
        {
            assert!(
                help.contains(&format!("`{name}`")),
                "the long description must name `{name}`: {help}"
            );
        }
    }

    #[test]
    fn train_subcommand_forwards_trailing_args_and_flags() {
        let cli = Cli::try_parse_from([
            "engramdb",
            "train",
            "embed",
            "--base",
            "minilm.engw",
            "--rank",
            "8",
            "--lr",
            "1e-4",
            "--help",
        ])
        .expect("train subcommand should parse");
        match cli.command {
            Command::Train(TrainArgs { args }) => {
                assert_eq!(
                    args,
                    vec![
                        "embed",
                        "--base",
                        "minilm.engw",
                        "--rank",
                        "8",
                        "--lr",
                        "1e-4",
                        "--help"
                    ]
                );
            }
            _ => panic!("Expected Train command"),
        }
    }
}
