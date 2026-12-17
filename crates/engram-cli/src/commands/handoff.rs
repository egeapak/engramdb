//! `engramdb handoff`: save, load, list, close and reopen handoffs (the
//! logic is `engramdb::ops::handoff`).

use std::io::{IsTerminal, Read as _};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use engramdb::daemon::{DaemonCell, DaemonPolicy};
use engramdb::ops::handoff::{self, LearnedInput, ListFilter, LoadQuery, Predecessors, SaveInput};
use engramdb::ops::usage::Surface;
use engramdb::storage::MemoryStore;
use engramdb::types::{EmbeddingBackend, EngramConfig, HandoffConfig};

use crate::app::HandoffCommand;
use crate::output::OutputFormatter;

/// Where `handoff save` reads its body from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BodySource {
    File(std::path::PathBuf),
    Editor,
    Sections(Vec<String>),
    Stdin,
}

/// How long `load` waits for the embeds its pull started.
const EMBED_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// The session id: the flag, else `$CLAUDE_SESSION_ID` / `$MCP_SESSION_ID`.
fn session_id(flag: Option<String>) -> Option<String> {
    flag.map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        // An id from the environment that is not a valid session id counts
        // as none, as on MCP; one passed as a flag is checked by the command.
        .or_else(|| {
            engramdb::ops::usage::session_id_from_env()
                .filter(|s| engramdb::storage::transcripts::is_valid_session_id(s))
        })
}

async fn config_of(store: &MemoryStore) -> EngramConfig {
    engramdb::storage::config::load_config_or_default(
        &store.project_dir.join(".engramdb").join("config.toml"),
    )
    .await
}

/// Run one `handoff` subcommand.
///
/// `dir` is the project (a worktree's main checkout); `checkout` is where
/// the command ran, which is where git is read, so a save in a worktree
/// records that worktree's branch.
#[allow(clippy::too_many_arguments)]
pub async fn run_handoff(
    dir: &Path,
    checkout: &Path,
    command: HandoffCommand,
    backend: Option<EmbeddingBackend>,
    formatter: &OutputFormatter,
    cell: &Arc<DaemonCell>,
    policy: DaemonPolicy,
) -> Result<()> {
    let store = super::open_store(dir, false).await?;
    let config = config_of(&store).await;
    match command {
        HandoffCommand::Save {
            file,
            editor,
            section,
            title,
            predecessors,
            no_predecessor,
            learned,
            learned_type,
            task,
            visibility,
            session_id: sid,
        } => {
            let source = if let Some(f) = file {
                BodySource::File(f)
            } else if editor {
                BodySource::Editor
            } else if !section.is_empty() {
                BodySource::Sections(section)
            } else {
                BodySource::Stdin
            };
            // Every check that needs no store comes before the body is read,
            // so a refusal never throws away an editor draft.
            let learned_type = engramdb::ops::parse_memory_type(&learned_type)?;
            if learned_type == engramdb::types::MemoryType::Handoff {
                bail!("--learned-type cannot be handoff");
            }
            let visibility = visibility
                .as_deref()
                .map(engramdb::ops::parse_visibility)
                .transpose()?;
            let predecessors = if no_predecessor {
                Predecessors::None
            } else if !predecessors.is_empty() {
                Predecessors::Named(predecessors)
            } else {
                Predecessors::Default
            };
            let session = session_id(sid);
            if predecessors == Predecessors::Default && session.is_none() {
                bail!(
                    "no session is known, so the handoff this one continues cannot be chosen: \
                     pass --predecessor <name>, or --no-predecessor"
                );
            }
            let content = read_body(&source, &config.handoff)?;
            // A save refused after the editor closed (a missing section, a
            // wrong --predecessor) must not cost the user what they typed.
            let draft = matches!(source, BodySource::Editor).then(|| content.clone());
            let mut input = SaveInput::new(content);
            input.title = title;
            input.predecessors = predecessors;
            input.session_id = session;
            input.task = task;
            input.visibility = visibility;
            input.git = Some(handoff::git::probe(checkout).await);
            input.learned = learned
                .into_iter()
                .filter(|l| !l.trim().is_empty())
                .map(|content| LearnedInput {
                    content,
                    summary: None,
                    type_: Some(learned_type),
                })
                .collect();
            // Learned memories run the usual create checks (NLI, titles);
            // the handoff alone needs only its embedding.
            let model_config = if input.learned.is_empty() {
                engramdb::ops::embed_model_config(&config)
            } else {
                config.clone()
            };
            let providers =
                engramdb::daemon::resolve_providers(cell, &model_config, backend, policy).await;
            let engine = engramdb::ops::assemble_engine(store.clone(), config.clone(), providers);
            let mut result = handoff::save(&store, Some(&engine), &config, input, Surface::Cli)
                .await
                .map_err(|e| keep_draft(draft.as_deref(), e))?;
            // Plan D11: push this store now, so another device sees the
            // handoff; a busy or slow sync is left to the daemon.
            result.sync =
                engramdb::sync::device::push_store_now(&store, engramdb::sync::device::PUSH_LIMIT)
                    .await
                    .describe();
            formatter.print_handoff_saved(&result);
        }
        HandoffCommand::Load {
            target,
            branch,
            all_branches,
            ancestry,
            session_id: sid,
            no_pull,
        } => {
            // Plan D11: pull this store first, so a handoff saved on another
            // device is here. Only with sync on: the pull's apply embeds
            // what it writes, which needs the embedding model.
            let pulled = if no_pull {
                None
            } else {
                let make_engine = || async {
                    let model_config = engramdb::ops::embed_model_config(&config);
                    let providers =
                        engramdb::daemon::resolve_providers(cell, &model_config, backend, policy)
                            .await;
                    Ok(engramdb::ops::assemble_engine(
                        store.clone(),
                        config.clone(),
                        providers,
                    ))
                };
                engramdb::sync::device::pull_store_now(
                    &store,
                    make_engine,
                    engramdb::sync::device::PULL_LIMIT,
                )
                .await
                .describe()
            };
            // Plan D10: a session that ended without a handoff gets its
            // automatic draft before the load, so the load can offer it.
            if handoff::drafts_pending(&store, &config) {
                match engramdb::storage::FileRegistry::global() {
                    Ok(registry) => {
                        let model_config = engramdb::ops::embed_model_config(&config);
                        let providers = engramdb::daemon::resolve_providers(
                            cell,
                            &model_config,
                            backend,
                            policy,
                        )
                        .await;
                        let engine = engramdb::ops::assemble_engine(
                            store.clone(),
                            config.clone(),
                            providers,
                        );
                        if let Err(e) = handoff::build_drafts(
                            &store,
                            Some(&engine),
                            &config,
                            &registry,
                            chrono::Utc::now(),
                        )
                        .await
                        {
                            tracing::warn!("handoff drafts not built: {e:#}");
                        }
                    }
                    Err(e) => tracing::warn!("handoff drafts not built: {e}"),
                }
            }
            let query = LoadQuery {
                target,
                branch,
                all_branches,
                ancestry,
                session_id: session_id(sid),
                git_dir: Some(checkout.to_path_buf()),
                no_git: false,
            };
            let mut result = handoff::load(&store, &config, &query, Surface::Cli).await?;
            result.sync = pulled;
            formatter.print_handoff_loaded(&result);
            if result.sync.is_some() {
                // The pull's applies embed in the background: let them
                // finish before the process exits, or the pulled memories
                // keep no vectors.
                engramdb::retrieval::drain_ingests(EMBED_WAIT).await;
            }
        }
        HandoffCommand::List {
            branch,
            open,
            tree,
            all_projects,
        } => {
            let filter = ListFilter {
                branch,
                open_only: open,
            };
            if all_projects {
                let registry = engramdb::storage::FileRegistry::global()?;
                let list =
                    handoff::list_all_projects(&registry, &filter, chrono::Utc::now()).await?;
                formatter.print_handoff_projects(&list);
            } else {
                let list = handoff::list(&store, &filter).await?;
                formatter.print_handoff_list(&list, tree);
            }
        }
        HandoffCommand::Tidy { apply, reason } => {
            if apply.is_empty() {
                let report = handoff::tidy(&store, Some(checkout), chrono::Utc::now()).await?;
                formatter.print_handoff_tidy(&report);
            } else {
                let results =
                    handoff::tidy_apply(&store, &config, Some(checkout), &apply, reason.as_deref())
                        .await?;
                let mut failed = 0;
                for (target, result) in results {
                    match result {
                        Ok(r) => formatter.print_handoff_closed(&r, false),
                        Err(e) => {
                            failed += 1;
                            formatter.print_error(&format!("{target}: {e:#}"));
                        }
                    }
                }
                if failed > 0 {
                    bail!("{failed} handoff(s) not closed");
                }
            }
        }
        HandoffCommand::Import { dir: from, dry_run } => {
            let from = from.unwrap_or_else(|| checkout.to_path_buf());
            let engine = if dry_run {
                None
            } else {
                let model_config = engramdb::ops::embed_model_config(&config);
                let providers =
                    engramdb::daemon::resolve_providers(cell, &model_config, backend, policy).await;
                Some(engramdb::ops::assemble_engine(
                    store.clone(),
                    config.clone(),
                    providers,
                ))
            };
            let report = handoff::import(&store, engine.as_ref(), &config, &from, dry_run).await?;
            formatter.print_handoff_import(&report);
        }
        HandoffCommand::Close {
            target,
            reason,
            complete_task,
        } => {
            let result = handoff::close(&store, &config, &target, &reason, complete_task).await?;
            formatter.print_handoff_closed(&result, false);
        }
        HandoffCommand::Reopen { target } => {
            let result = handoff::reopen(&store, &target).await?;
            formatter.print_handoff_closed(&result, true);
        }
    }
    Ok(())
}

/// The body of a save.
fn read_body(source: &BodySource, cfg: &HandoffConfig) -> Result<String> {
    let body = match source {
        BodySource::File(p) if p.as_os_str() == "-" => read_stdin()?,
        BodySource::File(p) => {
            std::fs::read_to_string(p).with_context(|| format!("could not read {}", p.display()))?
        }
        BodySource::Editor => edit(&handoff::sections::template(cfg))?,
        BodySource::Sections(items) => sections_body(items, cfg)?,
        BodySource::Stdin => {
            if std::io::stdin().is_terminal() {
                bail!(
                    "no handoff body: pass --file, -e, --section NAME=TEXT, or pipe the markdown on stdin"
                );
            }
            read_stdin()?
        }
    };
    if body.trim().is_empty() {
        bail!("the handoff body is empty");
    }
    Ok(body)
}

fn read_stdin() -> Result<String> {
    let mut s = String::new();
    std::io::stdin()
        .read_to_string(&mut s)
        .context("could not read the handoff from stdin")?;
    Ok(s)
}

/// `--section NAME=TEXT` flags as markdown, in the configured order; a name
/// the config does not list comes after, in flag order.
pub fn sections_body(items: &[String], cfg: &HandoffConfig) -> Result<String> {
    let mut parts: Vec<(String, String)> = Vec::new();
    for item in items {
        let (name, text) = item
            .split_once('=')
            .ok_or_else(|| anyhow!("--section {item:?}: write it as NAME=TEXT"))?;
        let name = name.trim();
        if name.is_empty() {
            bail!("--section {item:?}: the section name is empty");
        }
        // The configured spelling, so `in progress` and `In Progress` match.
        let name = cfg
            .sections
            .iter()
            .find(|s| s.eq_ignore_ascii_case(name))
            .cloned()
            .unwrap_or_else(|| name.to_string());
        match parts.iter_mut().find(|(n, _)| *n == name) {
            Some((_, t)) => {
                t.push('\n');
                t.push_str(text.trim());
            }
            None => parts.push((name, text.trim().to_string())),
        }
    }
    let rank = |n: &str| {
        cfg.sections
            .iter()
            .position(|s| s == n)
            .unwrap_or(usize::MAX)
    };
    parts.sort_by_key(|(n, _)| rank(n));
    Ok(parts
        .into_iter()
        .map(|(n, t)| format!("## {n}\n{t}\n"))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Write `template` in `$EDITOR` and return what was saved.
/// Keep an editor draft whose save failed in a private file, and name it
/// in the error. With no draft, or when it cannot be kept, the error as is.
fn keep_draft(draft: Option<&str>, err: anyhow::Error) -> anyhow::Error {
    use std::io::Write as _;
    let Some(text) = draft else { return err };
    let kept = tempfile::Builder::new()
        .prefix("engramdb-handoff-draft-")
        .suffix(".md")
        .tempfile()
        .and_then(|mut f| {
            f.write_all(text.as_bytes())?;
            f.flush()?;
            f.keep().map_err(|e| e.error)
        });
    match kept {
        Ok((_, path)) => err.context(format!(
            "nothing was saved; your text is kept in {} (save it again with --file)",
            path.display()
        )),
        Err(_) => err,
    }
}

fn edit(template: &str) -> Result<String> {
    use std::io::Write as _;
    // Private (0600, O_EXCL) and deleted on every exit path, as `add -e`.
    let mut draft = tempfile::Builder::new()
        .prefix("engramdb-handoff-")
        .suffix(".md")
        .tempfile()
        .context("could not create the draft file")?;
    draft
        .write_all(template.as_bytes())
        .and_then(|()| draft.flush())
        .context("could not write the draft file")?;
    let path = draft.path().to_path_buf();
    let raw = std::env::var("EDITOR").unwrap_or_else(|_| "vi".to_string());
    let parts =
        shell_words::split(&raw).map_err(|e| anyhow!("invalid EDITOR value '{raw}': {e}"))?;
    let (cmd, args) = parts
        .split_first()
        .ok_or_else(|| anyhow!("EDITOR is empty"))?;
    let status = std::process::Command::new(cmd)
        .args(args)
        .arg(&path)
        .status()
        .with_context(|| format!("could not start the editor '{cmd}'"))?;
    if !status.success() {
        bail!("the editor exited with an error; nothing was saved");
    }
    // Read back by path: an editor may replace the file by rename.
    let text = std::fs::read_to_string(&path).context("could not read the draft back")?;
    // Unfilled headings are dropped, so an untouched template reads empty.
    let parsed = handoff::sections::parse(&text);
    Ok(parsed
        .iter()
        .filter(|s| !s.body.trim().is_empty())
        .map(|s| {
            if s.heading.is_empty() {
                s.body.to_string()
            } else {
                format!("## {}\n{}", s.heading, s.body)
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{capturing_json, capturing_plain, snap_command, TempProject};

    /// Names are random and times are now: both are redacted.
    fn redact(raw: &str) -> String {
        let name = regex::Regex::new(r"[a-z]+-[a-z]+ing-[a-z]+(-\d+)?").unwrap();
        let time = regex::Regex::new(
            r"\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2}| UTC)?)?",
        )
        .unwrap();
        let out = name.replace_all(raw, "[NAME]");
        time.replace_all(&out, "[TIME]").into_owned()
    }

    /// A project whose config loads no model.
    async fn project() -> TempProject {
        // Nextest runs each test in its own process: no other test sees this.
        std::env::remove_var("CLAUDE_SESSION_ID");
        std::env::remove_var("MCP_SESSION_ID");
        let p = TempProject::new();
        p.init_store().await;
        let mut config = EngramConfig::default();
        config.embeddings.provider = "no-model-in-tests".into();
        config.nli.enabled = false;
        config.rerank.enabled = false;
        std::fs::write(
            p.path().join(".engramdb").join("config.toml"),
            toml::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        p
    }

    fn save_cmd(sections: &[&str], preds: &[&str], no_predecessor: bool) -> HandoffCommand {
        HandoffCommand::Save {
            file: None,
            editor: false,
            section: sections.iter().map(|s| s.to_string()).collect(),
            title: None,
            predecessors: preds.iter().map(|s| s.to_string()).collect(),
            no_predecessor,
            learned: vec![],
            learned_type: "hazard".into(),
            task: None,
            visibility: None,
            session_id: None,
        }
    }

    async fn run(p: &TempProject, f: &OutputFormatter, cmd: HandoffCommand) -> Result<()> {
        run_handoff(
            p.path(),
            p.path(),
            cmd,
            None,
            f,
            &Arc::new(DaemonCell::new()),
            DaemonPolicy::InProcess,
        )
        .await
    }

    #[test]
    fn section_flags_become_markdown_in_the_configured_order() {
        let cfg = HandoffConfig::default();
        let body = sections_body(
            &[
                "in progress=step 3".into(),
                "What Was Worked On=the parser".into(),
                "Odd=x".into(),
                "In Progress=file a.rs".into(),
            ],
            &cfg,
        )
        .unwrap();
        assert_eq!(
            body,
            "## What Was Worked On\nthe parser\n\n## In Progress\nstep 3\nfile a.rs\n\n## Odd\nx\n"
        );
        assert!(sections_body(&["no equals".into()], &cfg).is_err());
    }

    /// Save, a second save that continues the first, list, tree, load,
    /// close and reopen, in one plain transcript.
    #[tokio::test]
    async fn handoff_lifecycle_plain() {
        let p = project().await;
        let (f, cap) = capturing_plain();
        run(
            &p,
            &f,
            save_cmd(
                &[
                    "What Was Worked On=Split the parser",
                    "Open Task List=- [x] lexer\n- [ ] tests",
                ],
                &[],
                true,
            ),
        )
        .await
        .unwrap();
        // No session and no choice: refused.
        let err = run(&p, &f, save_cmd(&["What Was Worked On=again"], &[], false))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no session"), "{err}");
        let store = super::super::open_store(p.path(), false).await.unwrap();
        let first = handoff::list(&store, &ListFilter::default()).await.unwrap()[0]
            .name
            .clone();
        run(
            &p,
            &f,
            save_cmd(&["What Was Worked On=Wrote the tests"], &[&first], false),
        )
        .await
        .unwrap();
        for cmd in [
            HandoffCommand::List {
                branch: None,
                open: false,
                tree: false,
                all_projects: false,
            },
            HandoffCommand::List {
                branch: None,
                open: false,
                tree: true,
                all_projects: false,
            },
            HandoffCommand::Load {
                target: None,
                branch: None,
                all_branches: false,
                ancestry: 1,
                session_id: None,
                no_pull: false,
            },
            HandoffCommand::Close {
                target: first.clone(),
                reason: "superseded".into(),
                complete_task: false,
            },
            HandoffCommand::Reopen {
                target: first.clone(),
            },
        ] {
            run(&p, &f, cmd).await.unwrap();
        }
        snap_command(
            "handoff_lifecycle_plain",
            p.path(),
            redact(&cap.transcript()),
        );
    }

    #[tokio::test]
    async fn handoff_list_json() {
        let p = project().await;
        let (f, _) = capturing_plain();
        run(
            &p,
            &f,
            save_cmd(&["What Was Worked On=Split the parser"], &[], true),
        )
        .await
        .unwrap();
        let (f, cap) = capturing_json();
        run(
            &p,
            &f,
            HandoffCommand::List {
                branch: None,
                open: true,
                tree: false,
                all_projects: false,
            },
        )
        .await
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&cap.stdout()).unwrap();
        let h = &v["handoffs"][0];
        assert_eq!(h["status"], "open");
        assert_eq!(h["title"], "Split the parser");
        assert_eq!(h["visibility"], "personal");
    }
}
