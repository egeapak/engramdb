//! Doctor (health check) command.

use crate::app::{DoctorCommand, ProjectsCommand};
use crate::output::{errln, outln, short_id, OutputFormatter};
use crate::prompter::Prompter;
use anyhow::Result;
use engramdb::ops::{
    doctor, doctor_environment, validate_models, CheckStatus, DoctorSection, EnvironmentCheck,
    EnvironmentDoctorResult,
};
use engramdb::storage::{MemoryStore, StorageError};
use std::io::IsTerminal;
use std::path::Path;

/// Run doctor with optional subcommand dispatch.
///
/// - `None` → full environment diagnostics (with optional `--fix`)
/// - `Some(DoctorCommand::Store)` → fast store-only health check
/// - `Some(DoctorCommand::Validate)` → load each model and test-infer
#[allow(clippy::too_many_arguments)]
pub async fn run_doctor(
    dir: &Path,
    global: bool,
    command: Option<DoctorCommand>,
    fix: bool,
    yes: bool,
    backend: Option<engramdb::types::EmbeddingBackend>,
    prompter: &dyn Prompter,
    formatter: &OutputFormatter,
) -> Result<()> {
    match command {
        Some(DoctorCommand::Store) => run_store_check(dir, global, formatter).await,
        Some(DoctorCommand::Validate) => run_validate(dir, global, formatter).await,
        None => run_environment_check(dir, global, fix, yes, backend, prompter, formatter).await,
    }
}

/// Fast store-only health check (what MCP calls on session start).
async fn run_store_check(dir: &Path, global: bool, formatter: &OutputFormatter) -> Result<()> {
    let store = super::open_store(dir, global).await?;
    let result = doctor(&store).await?;

    if result.healthy {
        formatter.print_success(&format!(
            "Store is healthy. {} memories indexed, {} on disk.",
            result.indexed, result.on_disk
        ));
        // `drifted_entries: None` means the content check could not run — a
        // shared project id, or an index whose digests could not be read. Every
        // other consumer preserves that distinction (the JSON branch emits
        // null, `doctor_environment` says "content check: not run", MCP says
        // "not_run"); without this line the healthy branch was the one place
        // that rendered "not checked" as an unqualified clean bill of health.
        if result.drifted_entries.is_none() {
            formatter.print_message(
                "Content check did not run, so drift was not verified \
                 (shared project ID, or no recorded digests yet).",
            );
        }
    } else {
        if formatter.is_json() {
            // One machine-readable object on stdout: the raw per-id lines in
            // the pretty branch would interleave with print_* JSON and
            // corrupt the stream for scripted consumers (finding #7 pattern).
            outln!(
                formatter,
                "{}",
                serde_json::json!({
                    "healthy": false,
                    "indexed": result.indexed,
                    "on_disk": result.on_disk,
                    "stale_entries": result.stale_entries,
                    "orphaned_files": result.orphaned_files,
                    // `null` when the drift check did not run, which is not the
                    // same as an empty list and must stay distinguishable to a
                    // scripted consumer.
                    "drifted_entries": result.drifted_entries,
                    "undetermined": result.undetermined,
                    "unparseable": result.unparseable,
                })
            );
        } else {
            if !result.stale_entries.is_empty() {
                formatter.print_warning(&format!(
                    "{} stale index entries (in index but missing from disk):",
                    result.stale_entries.len()
                ));
                for id in &result.stale_entries {
                    outln!(formatter, "  {}", short_id(id));
                }
            }
            if !result.orphaned_files.is_empty() {
                formatter.print_warning(&format!(
                    "{} orphaned files (on disk but not in index):",
                    result.orphaned_files.len()
                ));
                for id in &result.orphaned_files {
                    outln!(formatter, "  {}", short_id(id));
                }
            }
            if let Some(drifted) = result.drifted_entries.as_ref().filter(|d| !d.is_empty()) {
                formatter.print_warning(&format!(
                    "{} memories changed since they were indexed (edited outside \
                     EngramDB, or restored by git):",
                    drifted.len()
                ));
                for id in drifted {
                    outln!(formatter, "  {}", short_id(id));
                }
            }
            if !result.undetermined.is_empty() {
                formatter.print_warning(&format!(
                    "{} memories could not be checked (file unreadable):",
                    result.undetermined.len()
                ));
                for id in &result.undetermined {
                    outln!(formatter, "  {}", short_id(id));
                }
            }
            if !result.unparseable.is_empty() {
                formatter.print_warning(&format!(
                    "{} memory files do not parse (fix by hand; nothing in them was reset):",
                    result.unparseable.len()
                ));
                for bad in &result.unparseable {
                    outln!(formatter, "  {}  {}", short_id(&bad.id), bad.error);
                }
            }
            formatter.print_message("\nRun `engramdb reindex` to repair.");
        }
        // Unhealthy must exit non-zero so scripts/CI can gate on `doctor`.
        // The findings were already printed above; the error just sets the
        // exit code (main maps Err → exit 1). Every finding that can flip
        // `healthy` must appear in this summary, or the exit line reports
        // "0 stale, 0 orphaned" for a store that failed on something else.
        anyhow::bail!(
            "store is unhealthy ({} stale, {} orphaned, {} drifted, {} unreadable)",
            result.stale_entries.len(),
            result.orphaned_files.len(),
            result.drifted_entries.as_ref().map_or(0, |d| d.len()),
            result.undetermined.len()
        );
    }

    Ok(())
}

/// Full environment diagnostics with actionable suggestions.
#[allow(clippy::too_many_arguments)]
async fn run_environment_check(
    dir: &Path,
    global: bool,
    fix: bool,
    yes: bool,
    backend: Option<engramdb::types::EmbeddingBackend>,
    prompter: &dyn Prompter,
    formatter: &OutputFormatter,
) -> Result<()> {
    let (store, open_error) = split_open(super::open_store(dir, global).await);
    let check_dir = match &store {
        Some(s) => s.project_dir.clone(),
        None if global => engramdb::storage::paths::global_store_dir()?,
        None => dir.to_path_buf(),
    };
    let daemon_check = engramdb::daemon::check_daemon().await;
    let supported_hooks = crate::supported_hook_subcommands();
    let mut result =
        doctor_environment(&check_dir, store.as_ref(), daemon_check, &supported_hooks).await;
    report_open_error(&mut result, open_error);
    // Under `--fix` in JSON mode the POST-fix report is the one document this
    // command emits, so the pre-fix one is held back rather than printed and
    // then contradicted.
    let json_fix = fix && formatter.is_json();
    if !json_fix {
        formatter.print_environment_doctor(&result);
    }

    // Prompting is allowed only on a terminal, and never in JSON mode (which is
    // machine-consumed). `--yes` means "apply without asking".
    let interactive = !yes && std::io::stdout().is_terminal() && !formatter.is_json();

    // §10 epistemic checks (invalidated-path / stale-observation /
    // derived-from). Report-only unless --fix, which flips affected memories
    // to NeedsReview with a doctor-tagged challenge that `verify` clears.
    //
    // The first pass is ALWAYS report-only: this is the one part of `--fix`
    // that mutates memories, and it used to do so before the user was shown a
    // single finding, let alone asked. Consent gates the second pass.
    if let Some(store) = store.as_ref() {
        let config = engramdb::storage::config::load_config_or_default(
            &store.project_dir.join(".engramdb").join("config.toml"),
        )
        .await;
        match engramdb::ops::doctor_epistemic(store, &config, false).await {
            Ok(epistemic) if !epistemic.findings.is_empty() => {
                formatter.print_warning(&format!(
                    "{} epistemic finding(s) across {} checked memories:",
                    epistemic.findings.len(),
                    epistemic.checked
                ));
                for f in &epistemic.findings {
                    // Report pass: everything listed here is still unflagged
                    // (`doctor_epistemic` omits already-flagged memories).
                    let line = format!(
                        "  {} {} — {}",
                        short_id(&f.id),
                        crate::output::clean(&f.summary),
                        f.detail
                    );
                    if formatter.is_json() {
                        errln!(formatter, "{line}");
                    } else {
                        outln!(formatter, "{line}");
                    }
                }
                let flag = fix
                    && (yes
                        || (interactive
                            && prompter.confirm(
                                &format!(
                                    "Flag {} memory(ies) as needs_review?",
                                    epistemic.findings.len()
                                ),
                                true,
                            )?));
                if flag {
                    match engramdb::ops::doctor_epistemic(store, &config, true).await {
                        Ok(fixed) => note(
                            formatter,
                            &format!(
                                "Flagged {} memory(ies) for review.",
                                fixed.findings.iter().filter(|f| f.fixed).count()
                            ),
                        ),
                        Err(e) => formatter.print_warning(&format!("epistemic fixes skipped: {e}")),
                    }
                } else if !fix {
                    note(
                        formatter,
                        "Run `engramdb doctor --fix` to flag these for review, or `engramdb verify <id>` after re-confirming one.",
                    );
                } else if interactive {
                    // They ran `--fix` and declined at the prompt.
                    note(
                        formatter,
                        "Left unflagged. `engramdb verify <id>` clears one you re-confirm.",
                    );
                } else {
                    // They ran `--fix`, but this is not a terminal — the same
                    // rule the fix list follows. Telling them to run `--fix`
                    // would send them round the loop they are already in.
                    note(
                        formatter,
                        "Re-run with `--fix --yes` to flag these for review (flagging memories needs confirmation, and this isn't a terminal).",
                    );
                }
                print_enrichment_gaps(&epistemic.gaps, formatter);
            }
            Ok(epistemic) => print_enrichment_gaps(&epistemic.gaps, formatter),
            Err(e) => formatter.print_warning(&format!("epistemic checks skipped: {e}")),
        }
    }

    // `--fix` takes over from here: it offers to repair the fixable issues
    // instead of just exiting non-zero.
    if fix {
        let outcome = apply_fixes(
            &check_dir, global, &result, yes, backend, prompter, formatter,
        )
        .await?;
        if outcome.applied == 0 {
            // Nothing was applied. Emit the report that was held back, then
            // pick the exit code from *why* nothing happened.
            if json_fix {
                formatter.print_environment_doctor(&result);
            }
            if let Some(e) = outcome.error {
                return Err(e);
            }
            // The non-interactive listing path is documented to exit 0
            // (`doctor_fix_non_tty_without_yes_lists_fixes_and_exits_zero`).
            if outcome.listed_only {
                return Ok(());
            }
            // Otherwise nothing was fixable, or the user declined every fix —
            // neither of which repairs anything, so the ordinary exit rule
            // applies. Returning `Ok` here made `doctor --fix` a way to turn a
            // failing check into a zero exit status.
            if !result.all_passed {
                anyhow::bail!("environment check found failing checks");
            }
            return Ok(());
        }
        // Re-run and report the POST-fix state. Without this, `doctor --fix
        // --yes` in CI exited 0 on a store the fixes did not actually repair,
        // and never told the user whether they worked.
        let (store, open_error) = split_open(super::open_store(&check_dir, global).await);
        let daemon_check = engramdb::daemon::check_daemon().await;
        let mut after =
            doctor_environment(&check_dir, store.as_ref(), daemon_check, &supported_hooks).await;
        report_open_error(&mut after, open_error);
        if !json_fix {
            formatter.print_message("\nRe-checked after applying fixes:");
        }
        formatter.print_environment_doctor(&after);
        // The failing fix is reported only after its document is out, so a
        // scripted caller never gets a non-zero exit with nothing on stdout.
        if let Some(e) = outcome.error {
            return Err(e);
        }
        if !after.all_passed {
            anyhow::bail!("environment check still failing after applying fixes");
        }
        return Ok(());
    }

    // `all_passed` only reflects hard failures (`passed == false`): checks
    // rendered as Warn/Info carry `passed == true`, so warnings never flip
    // the exit code — only real failures exit non-zero.
    if !result.all_passed {
        anyhow::bail!("environment check found failing checks");
    }
    Ok(())
}

/// The store, or why it did not open. A project without a store, or with an
/// `.engramdb/` that holds only a config file, is no error here: there is
/// nothing to open yet.
fn split_open(
    opened: engramdb::storage::Result<MemoryStore>,
) -> (Option<MemoryStore>, Option<StorageError>) {
    match opened {
        Ok(store) => (Some(store), None),
        Err(StorageError::NotInitialized) => (None, None),
        Err(StorageError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => (None, None),
        Err(e) => (None, Some(e)),
    }
}

/// Add a failed check for a store that exists and does not open. Without it
/// the report left out every check that needs the store, said "Store
/// initialized" and passed.
fn report_open_error(result: &mut EnvironmentDoctorResult, error: Option<StorageError>) {
    let Some(error) = error else {
        return;
    };
    result.all_passed = false;
    let damaged = error.is_index_damaged();
    if let Some(project) = result.sections.first_mut() {
        project.checks.push(EnvironmentCheck {
            // `doctor --fix` runs `reindex` for a failed "Store health", which
            // repairs a damaged index and nothing else that keeps a store shut.
            name: if damaged {
                "Store health"
            } else {
                "Store open"
            }
            .to_string(),
            passed: false,
            message: format!("the store does not open: {error:#}"),
            suggestion: damaged
                .then(|| "Run `engramdb reindex` to build the index again".to_string()),
            details: vec![],
            status: None,
        });
    }
}

/// Human commentary that must not land on stdout in JSON mode.
///
/// `doctor` emits exactly one JSON document; every incidental `print_message`
/// here would be a second one. Warnings already go to stderr, so this reuses
/// that channel rather than inventing another.
fn note(formatter: &OutputFormatter, message: &str) {
    if formatter.is_json() {
        errln!(formatter, "{message}");
    } else {
        formatter.print_message(message);
    }
}

/// Report-only enrichment nudge: memories whose (often type-derived, i.e.
/// legacy pre-epistemic) class carries no actionable metadata yet. Not a
/// defect — enrichment happens gradually as memories are touched.
fn print_enrichment_gaps(gaps: &engramdb::ops::EnrichmentGaps, formatter: &OutputFormatter) {
    if !gaps.any() {
        return;
    }
    note(
        formatter,
        &format!(
        "Epistemic metadata gaps ({} live memories): {} decision(s) without a premise, \
         {} observation(s) without invalidation watch paths. Legacy memories start this way — \
         enrich as you touch them (`update --premise` / `--invalidated-by`, `verify` what you re-confirm).",
            gaps.total_live, gaps.decisions_without_premise, gaps.observations_without_watch
        ),
    );
}

/// Load each downloaded/enabled model and run a tiny inference to confirm it
/// works, rendering the results through the shared environment-doctor printer.
async fn run_validate(dir: &Path, global: bool, formatter: &OutputFormatter) -> Result<()> {
    let store = super::open_store(dir, global).await.ok();
    let config_dir = store
        .as_ref()
        .map(|s| s.project_dir.clone())
        .unwrap_or_else(|| dir.to_path_buf());
    let config = engramdb::storage::config::load_config_or_default(
        &config_dir.join(".engramdb").join("config.toml"),
    )
    .await;

    let checks = validate_models(&config).await;
    let all_passed = checks.iter().all(|c| c.passed);
    let result = EnvironmentDoctorResult {
        sections: vec![DoctorSection {
            name: "Model validation".to_string(),
            checks,
            subsections: vec![],
        }],
        all_passed,
        store_check: None,
    };
    formatter.print_environment_doctor(&result);
    if !all_passed {
        anyhow::bail!("model validation found failing models");
    }
    Ok(())
}

/// A repair `--fix` can offer for a detected issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FixAction {
    /// Initialize EngramDB in this project.
    Init,
    /// Rebuild the index (and re-embed unless `embeddings_only`).
    Reindex { embeddings_only: bool },
    /// Download the embedding model into the shared cache.
    DownloadEmbedding,
    /// Prune stale/orphaned projects from the registry.
    PruneProjects,
    /// Re-key a project whose ID drifted out from under its registry entry.
    RepairProjectId,
    /// Rewrite handoff successor markers from the successors' predecessors.
    RepairHandoffMarkers,
    /// Delete a store's `lancedb/` folder that engramdb 0.11 copied.
    DeleteLegacyLance,
}

impl FixAction {
    /// The yes/no prompt shown for this fix.
    fn prompt(&self) -> &'static str {
        match self {
            FixAction::Init => "Initialize EngramDB in this project (engramdb init)?",
            FixAction::Reindex {
                embeddings_only: false,
            } => "Rebuild the index and re-embed memories (engramdb reindex)?",
            FixAction::Reindex {
                embeddings_only: true,
            } => "Re-embed memories with the current model (engramdb reindex --embeddings-only)?",
            FixAction::DownloadEmbedding => "Download the embedding model now?",
            FixAction::PruneProjects => {
                "Prune stale/orphaned projects from the registry (engramdb projects prune)?"
            }
            FixAction::RepairProjectId => {
                "Re-key this project's registration to its current ID (engramdb projects repair)?"
            }
            FixAction::RepairHandoffMarkers => {
                "Rewrite the handoff successor markers that disagree with their successors?"
            }
            FixAction::DeleteLegacyLance => {
                "Delete the old LanceDB folder, which engramdb 0.11 copied into the index?"
            }
        }
    }

    /// The answer a prompt offers first: no for the one fix that deletes
    /// data a user might still want (an older engramdb reads it).
    fn default_answer(&self) -> bool {
        !matches!(self, FixAction::DeleteLegacyLance)
    }

    /// Whether `--yes` applies this fix without a prompt: not the one that
    /// deletes what an older engramdb still reads.
    fn applies_with_yes(&self) -> bool {
        !matches!(self, FixAction::DeleteLegacyLance)
    }

    /// Apply the fix by delegating to the existing command/op.
    async fn apply(
        &self,
        dir: &Path,
        global: bool,
        backend: Option<engramdb::types::EmbeddingBackend>,
        formatter: &OutputFormatter,
    ) -> Result<()> {
        match self {
            FixAction::Init => {
                let registry = engramdb::storage::FileRegistry::global()?;
                crate::commands::run_init(dir, &registry, false, None, None, formatter).await
            }
            FixAction::Reindex { embeddings_only } => {
                // The doctor fix flow has no daemon cell; run in-process
                // (matches the old `run_reindex` default).
                let registry = engramdb::storage::FileRegistry::global()?;
                crate::commands::run_reindex(
                    dir,
                    &registry,
                    crate::commands::reindex::ReindexParams {
                        embeddings_only: *embeddings_only,
                        // `force`: doctor --fix invokes reindex AS A REPAIR.
                        // Skipping trusts the digest stored beside the vectors,
                        // so a chunk row damaged without its digest changing —
                        // exactly the state a user runs `doctor --fix` to get
                        // out of — would be skipped by a plain reindex.
                        force: true,
                        ..crate::commands::reindex::ReindexParams::full(global, None)
                    },
                    formatter,
                    &std::sync::Arc::new(engramdb::daemon::DaemonCell::new()),
                    engramdb::daemon::DaemonPolicy::InProcess,
                )
                .await
            }
            FixAction::DownloadEmbedding => {
                let config = engramdb::storage::config::load_config(
                    &dir.join(".engramdb").join("config.toml"),
                )
                .await
                .unwrap_or_default();
                // Resolving providers loads (and downloads, if missing) the
                // embedding model into the shared cache. Pass the CLI's
                // `--embedding-backend` through: with `None` the resolver falls
                // back to Ollama under the default `Auto`, so this reported
                // "ready" without ever downloading the ONNX model the user
                // asked for.
                let providers = engramdb::ops::resolve_engine_providers(&config, backend, 1);
                if providers.embedding.is_some() {
                    formatter.print_success("Embedding model is ready.");
                    Ok(())
                } else {
                    anyhow::bail!("could not load the embedding model after download attempt")
                }
            }
            FixAction::RepairProjectId => {
                let registry = engramdb::storage::FileRegistry::global()?;
                // `force: true` — the doctor already reported the drift and the
                // user just confirmed this fix, so don't double-prompt.
                crate::commands::run_repair(
                    dir,
                    &registry,
                    true,
                    false,
                    formatter,
                    &crate::prompter::InquirePrompter,
                    backend,
                    &std::sync::Arc::new(engramdb::daemon::DaemonCell::new()),
                    engramdb::daemon::DaemonPolicy::InProcess,
                )
                .await
            }
            FixAction::RepairHandoffMarkers => {
                let store = super::open_store(dir, global).await?;
                let fixed = engramdb::ops::handoff::repair_markers(&store).await?;
                formatter.print_success(&format!(
                    "Rewrote handoff markers: {} added, {} removed.",
                    fixed.missing.len(),
                    fixed.stale.len()
                ));
                Ok(())
            }
            FixAction::DeleteLegacyLance => {
                let store = super::open_store(dir, global).await?;
                // Classified again (and once more after it is moved aside):
                // a check result is a report, and an older process may have
                // written to the folder since.
                let freed = store.delete_legacy_lance().await?;
                formatter
                    .print_success(&format!("Deleted the old LanceDB folder ({freed} bytes)."));
                Ok(())
            }
            FixAction::PruneProjects => {
                let registry = engramdb::storage::FileRegistry::global()?;
                // `force: true` — the doctor already reported the findings and
                // the user just confirmed this fix, so don't double-prompt.
                crate::commands::run_projects(
                    dir,
                    &registry,
                    Some(ProjectsCommand::Prune { force: true }),
                    formatter,
                    &crate::prompter::InquirePrompter,
                    engramdb::types::ProjectListGrouping::default(),
                )
                .await
            }
        }
    }
}

/// Map a finished environment report to the de-duplicated list of fixes to offer.
fn collect_fix_actions(result: &EnvironmentDoctorResult) -> Vec<FixAction> {
    let mut actions: Vec<FixAction> = Vec::new();
    let mut push = |a: FixAction| {
        if !actions.contains(&a) {
            actions.push(a);
        }
    };

    for check in result.all_checks() {
        let warn = check.status == Some(CheckStatus::Warn);
        match check.name.as_str() {
            "Store initialized" if !check.passed => push(FixAction::Init),
            "Store health" if !check.passed => push(FixAction::Reindex {
                embeddings_only: false,
            }),
            "Manifest stats" if warn => push(FixAction::Reindex {
                embeddings_only: false,
            }),
            "Embedding model identity" if !check.passed || warn => push(FixAction::Reindex {
                embeddings_only: true,
            }),
            // A fresh clone: its files came with git, its vectors did not.
            "Memory vectors" if warn && check.suggestion.is_some() => push(FixAction::Reindex {
                embeddings_only: true,
            }),
            "Embedding model cache" if warn => push(FixAction::DownloadEmbedding),
            "Registered projects" if warn => push(FixAction::PruneProjects),
            "Project identity" if warn => push(FixAction::RepairProjectId),
            // A check that could not run carries no suggestion: no fix.
            "Handoff links" if warn && check.suggestion.is_some() => {
                push(FixAction::RepairHandoffMarkers)
            }
            // Only the copied folder is an Info with a suggestion (the
            // Warns suggest deleting by hand, never a fix).
            engramdb::ops::doctor::LEGACY_LANCE_CHECK
                if check.status == Some(CheckStatus::Info) && check.suggestion.is_some() =>
            {
                push(FixAction::DeleteLegacyLance)
            }
            _ => {}
        }
    }

    // A full reindex re-embeds too, so it supersedes an embeddings-only one.
    if actions.contains(&FixAction::Reindex {
        embeddings_only: false,
    }) {
        actions.retain(|a| {
            *a != FixAction::Reindex {
                embeddings_only: true,
            }
        });
    }
    actions
}

/// What [`apply_fixes`] did, in enough detail for the caller to pick an exit
/// code and decide whether its held-back report still needs printing.
struct FixOutcome {
    /// Fixes actually applied.
    applied: usize,
    /// The non-interactive path that lists the available fixes and changes
    /// nothing. Distinct from "nothing was fixable": it is documented to exit
    /// zero, and conflating the two let a failing check pass silently.
    listed_only: bool,
    /// The first fix that failed. Applying stops there, but the error is
    /// carried back rather than propagated so the caller can emit its document
    /// first.
    error: Option<anyhow::Error>,
}

/// Offer (and apply) fixes for the issues found in `result`.
///
/// Interactivity follows the same rule as `add`: prompt only when stdout is a
/// terminal and output isn't JSON. In non-interactive contexts nothing is
/// changed unless `--yes` was passed, in which case the safe fixes are applied
/// without prompting.
#[allow(clippy::too_many_arguments)]
async fn apply_fixes(
    dir: &Path,
    global: bool,
    result: &EnvironmentDoctorResult,
    yes: bool,
    backend: Option<engramdb::types::EmbeddingBackend>,
    prompter: &dyn Prompter,
    formatter: &OutputFormatter,
) -> Result<FixOutcome> {
    let actions = collect_fix_actions(result);
    if actions.is_empty() {
        note(formatter, "Nothing to fix.");
        return Ok(FixOutcome {
            applied: 0,
            listed_only: false,
            error: None,
        });
    }

    let interactive = !yes && std::io::stdout().is_terminal() && !formatter.is_json();
    if !interactive && !yes {
        let with_yes = actions.iter().filter(|a| a.applies_with_yes()).count();
        let asked = actions.len() - with_yes;
        formatter.print_warning(&match (with_yes, asked) {
            (_, 0) => format!(
                "{with_yes} fixable issue(s) found. Re-run with `--fix --yes` to apply them:"
            ),
            (0, _) => format!(
                "{asked} fixable issue(s) found. Re-run `doctor --fix` in a terminal to be \
                 asked about them:"
            ),
            _ => format!(
                "{} fixable issue(s) found. Re-run with `--fix --yes` to apply {with_yes} of \
                 them; the rest are asked only in a terminal (`doctor --fix`):",
                actions.len()
            ),
        });
        for action in &actions {
            if action.applies_with_yes() {
                note(formatter, &format!("  - {}", action.prompt()));
            } else {
                note(
                    formatter,
                    &format!("  - {} (asked only in a terminal)", action.prompt()),
                );
            }
        }
        return Ok(FixOutcome {
            applied: 0,
            listed_only: true,
            error: None,
        });
    }

    // In JSON mode this command owns stdout: each delegate would otherwise
    // print its own document, breaking the one-document rule. Their `Result`
    // still comes back, so nothing is swallowed silently.
    let silent;
    let delegate = if formatter.is_json() {
        silent = OutputFormatter::silent();
        &silent
    } else {
        formatter
    };

    let mut applied = 0;
    let mut error = None;
    for action in actions {
        let apply = if yes {
            // `--yes` applies the repairs; deleting the folder an older
            // engramdb still reads is not one, so it is only ever done on an
            // answered prompt.
            if !action.applies_with_yes() {
                note(
                    formatter,
                    &format!(
                        "Skipped with --yes: {} (asked only in a terminal)",
                        action.prompt()
                    ),
                );
                continue;
            }
            true
        } else {
            prompter.confirm(action.prompt(), action.default_answer())?
        };
        if apply {
            // Stop at the first failure, but keep the error rather than
            // returning it: propagating here skipped the post-fix report, so a
            // JSON caller got a non-zero exit and an empty stdout.
            if let Err(e) = action.apply(dir, global, backend, delegate).await {
                error = Some(e);
                break;
            }
            applied += 1;
        }
    }
    Ok(FixOutcome {
        applied,
        listed_only: false,
        error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::OutputFormatter;
    use crate::prompter::MockPrompter;
    use engramdb::ops::EnvironmentCheck;
    use engramdb::storage::{InMemoryRegistry, MemoryStore};
    use engramdb::types::{Memory, MemoryType, Provenance};
    use tempfile::TempDir;

    /// `fix` is false in these tests, so the prompter is never consulted.
    fn noop_prompter() -> MockPrompter {
        MockPrompter::new(vec![])
    }

    #[tokio::test]
    async fn test_doctor_store_healthy() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        let (formatter, cap) = crate::testutil::capturing_plain();
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        result.unwrap();
        assert_eq!(
            cap.stdout(),
            "Store is healthy. 1 memories indexed, 1 on disk.\n"
        );
    }

    #[tokio::test]
    async fn test_doctor_store_global_targets_global_store() {
        let _lock = engramdb::storage::test_support::acquire_global_test_lock().await;
        let global = MemoryStore::open_global().await.unwrap();
        let mem = Memory::new(
            MemoryType::Decision,
            "Global",
            "Content",
            Provenance::human(),
        );
        global.create(&mem).await.unwrap();

        // `dir` points at an uninitialized project; --global must ignore it
        // and check the (healthy) global store instead.
        let temp_dir = TempDir::new().unwrap();
        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            true,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_ok(), "doctor --global failed: {:?}", result);

        // Without --global the project store is uninitialized → error.
        let project = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(project.is_err());
    }

    #[tokio::test]
    async fn test_doctor_store_with_orphan() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Write orphaned file
        let orphan_path = temp_dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join("orphan-001.md");
        tokio::fs::write(&orphan_path, "---\nid: orphan-001\n---\n")
            .await
            .unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        // Unhealthy store (orphaned file) → Err so the process exits non-zero.
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_doctor_environment_no_store() {
        let temp_dir = TempDir::new().unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            None,
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        // "Store initialized: not found" is a hard failure (passed=false),
        // so the environment check must exit non-zero. It still prints the
        // full report rather than erroring out early.
        assert!(result.is_err());
    }

    /// A store that exists and is refused: the report said "Store
    /// initialized", skipped every check of the store and passed.
    #[cfg(unix)]
    #[tokio::test]
    async fn doctor_fails_and_says_why_for_a_linked_store() {
        for linked in [".engramdb", ".engramdb/memories"] {
            let project = TempDir::new().unwrap();
            let other = TempDir::new().unwrap();
            let registry = InMemoryRegistry::new();
            MemoryStore::init(project.path(), &registry).await.unwrap();
            let link = project.path().join(linked);
            let target = other.path().join("moved");
            std::fs::rename(&link, &target).unwrap();
            std::os::unix::fs::symlink(&target, &link).unwrap();

            for format in [
                crate::app::OutputFormat::Pretty,
                crate::app::OutputFormat::Json,
            ] {
                let (formatter, cap) = OutputFormatter::capturing(format);
                let result = run_doctor(
                    project.path(),
                    false,
                    None,
                    false,
                    false,
                    None,
                    &noop_prompter(),
                    &formatter,
                )
                .await;
                assert!(result.is_err(), "{linked}: a refused store passed");
                let text = cap.transcript();
                assert!(text.contains("Store open"), "{text}");
                assert!(text.contains("is a link, so this store is not opened"));
            }
        }
    }

    #[tokio::test]
    async fn test_doctor_environment_with_store() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        // An initialized, healthy store must exit 0. Advisory findings (binary
        // not on PATH, untracked/legacy embedding fingerprint, .mcp.json not
        // configured) render as warnings now and never flip the exit code, so
        // the outcome is deterministic regardless of host environment.
        let result = run_doctor(
            temp_dir.path(),
            false,
            None,
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_ok(), "fresh init must pass doctor: {:?}", result);
    }

    #[tokio::test]
    async fn test_run_doctor_store_subcommand_fails_no_store() {
        let temp_dir = TempDir::new().unwrap();
        // No init — store does not exist

        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_run_doctor_environment_no_store_exits_nonzero() {
        let temp_dir = TempDir::new().unwrap();
        // No init — the report still renders gracefully (no panic, full
        // output), but the missing store is a hard failure → Err.

        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            None,
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_run_doctor_store_healthy_json() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        store.create(&mem).await.unwrap();

        // JSON formatter — exercises the json output path
        let (formatter, cap) = crate::testutil::capturing_json();
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        result.unwrap();
        let v: serde_json::Value = serde_json::from_str(cap.stdout().trim()).unwrap();
        assert_eq!(v["success"], true, "{v}");
        assert_eq!(
            v["message"],
            "Store is healthy. 1 memories indexed, 1 on disk."
        );
    }

    #[tokio::test]
    async fn test_run_doctor_store_unhealthy_json() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // Orphaned file → unhealthy store.
        let orphan_path = temp_dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join("orphan-json.md");
        tokio::fs::write(&orphan_path, "---\nid: orphan-json\n---\n")
            .await
            .unwrap();

        // JSON formatter — the unhealthy branch must emit a single JSON
        // object (finding #1) and still exit non-zero.
        let formatter = OutputFormatter::new(None, true, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_run_doctor_store_with_stale_entries() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        let store = MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        let mem = Memory::new(MemoryType::Decision, "Test", "Content", Provenance::human());
        let id = store.create(&mem).await.unwrap();

        // Delete the file behind the store's back to create a stale entry
        let file_path = temp_dir
            .path()
            .join(".engramdb")
            .join("memories")
            .join(format!("{}.md", id));
        tokio::fs::remove_file(&file_path).await.unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            Some(DoctorCommand::Store),
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        // Unhealthy store (stale index entry) → Err so the process exits
        // non-zero.
        assert!(result.is_err());
    }

    fn check(name: &str, passed: bool, status: Option<CheckStatus>) -> EnvironmentCheck {
        EnvironmentCheck {
            name: name.to_string(),
            passed,
            message: String::new(),
            suggestion: None,
            details: vec![],
            status,
        }
    }

    fn result_with(checks: Vec<EnvironmentCheck>) -> EnvironmentDoctorResult {
        let all_passed = checks.iter().all(|c| c.passed);
        EnvironmentDoctorResult {
            sections: vec![DoctorSection {
                name: "test".to_string(),
                checks,
                subsections: vec![],
            }],
            all_passed,
            store_check: None,
        }
    }

    #[test]
    fn collect_fix_actions_maps_issues_and_dedups_reindex() {
        let result = result_with(vec![
            check("Store health", false, None),
            check("Manifest stats", true, Some(CheckStatus::Warn)),
            check("Embedding model identity", true, Some(CheckStatus::Warn)),
            check("Embedding model cache", true, Some(CheckStatus::Warn)),
            check("Registered projects", true, Some(CheckStatus::Warn)),
        ]);
        let actions = collect_fix_actions(&result);
        // A full reindex re-embeds too, so the embeddings-only variant is dropped.
        assert!(actions.contains(&FixAction::Reindex {
            embeddings_only: false
        }));
        assert!(!actions.contains(&FixAction::Reindex {
            embeddings_only: true
        }));
        assert!(actions.contains(&FixAction::DownloadEmbedding));
        assert!(actions.contains(&FixAction::PruneProjects));
        // Each action appears once.
        assert_eq!(
            actions.len(),
            actions
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
        );
    }

    #[test]
    fn collect_fix_actions_embeddings_only_without_full_reindex() {
        let result = result_with(vec![check(
            "Embedding model identity",
            true,
            Some(CheckStatus::Warn),
        )]);
        let actions = collect_fix_actions(&result);
        assert_eq!(
            actions,
            vec![FixAction::Reindex {
                embeddings_only: true
            }]
        );
    }

    /// The check name is a load-bearing, compiler-unchecked contract between
    /// `src/ops/doctor.rs` and this mapping — renaming it there silently drops
    /// the fix.
    #[test]
    fn collect_fix_actions_maps_project_identity_drift() {
        let result = result_with(vec![check(
            "Project identity",
            true,
            Some(CheckStatus::Warn),
        )]);
        assert_eq!(
            collect_fix_actions(&result),
            vec![FixAction::RepairProjectId]
        );
    }

    #[test]
    fn collect_fix_actions_maps_handoff_links() {
        let mut warn = check("Handoff links", true, Some(CheckStatus::Warn));
        // A check that could not run has no suggestion and offers no fix.
        assert!(collect_fix_actions(&result_with(vec![warn.clone()])).is_empty());
        warn.suggestion = Some("run doctor --fix".into());
        assert_eq!(
            collect_fix_actions(&result_with(vec![warn])),
            vec![FixAction::RepairHandoffMarkers]
        );
    }

    #[test]
    fn collect_fix_actions_init_when_not_set_up() {
        let result = result_with(vec![check("Store initialized", false, None)]);
        assert_eq!(collect_fix_actions(&result), vec![FixAction::Init]);
    }

    #[test]
    fn collect_fix_actions_empty_when_healthy() {
        let result = result_with(vec![
            check("Store health", true, None),
            check("Registered projects", true, None),
        ]);
        assert!(collect_fix_actions(&result).is_empty());
    }

    /// The delete fix, end to end: it classifies the folder again and
    /// deletes one that lost nothing, refuses one holding data 0.11 did not
    /// copy, and is never applied by `--yes` alone.
    #[tokio::test]
    async fn the_legacy_lance_fix_deletes_only_a_folder_that_lost_nothing() {
        let temp_dir = TempDir::new().unwrap();
        let store = MemoryStore::init(temp_dir.path(), &InMemoryRegistry::new())
            .await
            .unwrap();
        let lance = engramdb::storage::paths::lancedb_dir(&store.project_id).unwrap();
        // Only derived tables: nothing is lost.
        std::fs::create_dir_all(lance.join("memories.lance/_versions")).unwrap();
        std::fs::write(lance.join("memories.lance/_versions/1.manifest"), b"m").unwrap();
        assert!(!FixAction::DeleteLegacyLance.applies_with_yes());
        assert!(!FixAction::DeleteLegacyLance.default_answer());

        // A table 0.11 imports appears before the fix runs: refused, kept.
        std::fs::create_dir_all(lance.join("chunks.lance/_versions")).unwrap();
        std::fs::write(lance.join("chunks.lance/_versions/1.manifest"), b"m").unwrap();
        let formatter = OutputFormatter::silent();
        assert!(FixAction::DeleteLegacyLance
            .apply(temp_dir.path(), false, None, &formatter)
            .await
            .is_err());
        assert!(lance.join("chunks.lance").exists());

        std::fs::remove_dir_all(lance.join("chunks.lance")).unwrap();
        FixAction::DeleteLegacyLance
            .apply(temp_dir.path(), false, None, &formatter)
            .await
            .unwrap();
        assert!(!lance.exists());
    }

    #[tokio::test]
    async fn test_run_doctor_environment_with_store_json() {
        let temp_dir = TempDir::new().unwrap();
        let registry = InMemoryRegistry::new();
        MemoryStore::init(temp_dir.path(), &registry).await.unwrap();

        // JSON formatter + environment (None subcommand). Like the pretty
        // variant above, an initialized healthy store must exit 0 — advisory
        // checks render as warnings and do not gate the exit code.
        let formatter = OutputFormatter::new(None, true, true);
        let result = run_doctor(
            temp_dir.path(),
            false,
            None,
            false,
            false,
            None,
            &noop_prompter(),
            &formatter,
        )
        .await;
        assert!(result.is_ok(), "fresh init must pass doctor: {:?}", result);
    }
}
