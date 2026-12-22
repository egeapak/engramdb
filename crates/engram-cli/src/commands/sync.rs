//! `engramdb remote attach|detach` and `engramdb sync [status]`: a device's
//! side of replication with a self-hosted server (`engramdb::sync`).

use std::sync::Arc;

use crate::app::{RemoteCommand, SyncCommand};
use crate::output::{clean, outln, OutputFormatter};
use anyhow::{Context, Result};
use engramdb::storage::config::{load_global_config_or_default, set_global_key, set_global_keys};
use engramdb::storage::{FileRegistry, RegistryBackend};
use engramdb::sync::client::RemoteClient;
use engramdb::sync::device::{CycleReport, DeviceSync};

fn registry() -> Result<Arc<dyn RegistryBackend>> {
    Ok(Arc::new(
        FileRegistry::global().context("cannot open the project registry")?,
    ))
}

/// A TOML string literal.
fn toml_string(s: &str) -> String {
    toml::Value::String(s.to_string()).to_string()
}

/// Run `engramdb remote …`.
pub async fn run_remote(command: RemoteCommand, formatter: &OutputFormatter) -> Result<()> {
    match command {
        RemoteCommand::Attach {
            url,
            headers_file,
            no_sync,
        } => {
            let mut remote = load_global_config_or_default().await.remote;
            remote.url = Some(url.clone());
            if let Some(h) = &headers_file {
                remote.headers_file = Some(h.clone());
            }
            // Check the server answers (and the headers file reads) before
            // anything is written.
            let client = RemoteClient::from_config(&remote)?;
            let heads = client.heads().await.with_context(|| {
                format!("{} did not answer as an engramdb server", client.url())
            })?;
            // One write, so a failure leaves the file as it was.
            let url_value = toml_string(client.url());
            let headers_value = match &headers_file {
                Some(h) => Some(toml_string(&std::path::absolute(h)?.to_string_lossy())),
                None => None,
            };
            let mut keys: Vec<(&str, Option<&str>)> = vec![("url", Some(url_value.as_str()))];
            if let Some(v) = &headers_value {
                keys.push(("headers_file", Some(v.as_str())));
            }
            set_global_keys("remote", &keys)?;
            warn_env_url(formatter);
            if !formatter.is_json() {
                formatter.print_success(&format!(
                    "Attached to {} ({} store(s) there)",
                    client.url(),
                    heads.heads.len()
                ));
            }
            if no_sync {
                if formatter.is_json() {
                    outln!(
                        formatter,
                        "{}",
                        serde_json::json!({ "attached": client.url(), "synced": false })
                    );
                } else {
                    formatter.print_message("Run `engramdb sync` to replicate.");
                }
                return Ok(());
            }
            run_cycle(formatter, Some(client.url().to_string())).await
        }
        RemoteCommand::Detach => {
            let had = load_global_config_or_default().await.remote.url;
            set_global_key("remote", "url", None)?;
            warn_env_url(formatter);
            if formatter.is_json() {
                outln!(formatter, "{}", serde_json::json!({ "detached": had }));
            } else {
                match had {
                    Some(url) => formatter.print_success(&format!(
                        "Detached from {url}. Every memory stays on this device."
                    )),
                    None => formatter.print_message("No server was attached."),
                }
            }
            Ok(())
        }
    }
}

/// Run `engramdb sync` (one cycle) or `engramdb sync status`.
pub async fn run_sync(command: Option<SyncCommand>, formatter: &OutputFormatter) -> Result<()> {
    match command {
        None => run_cycle(formatter, None).await,
        Some(SyncCommand::AttachProject { id }) => {
            let sync = device().await?;
            let report = sync.attach_project(&id).await?;
            let left = engramdb::retrieval::drain_ingests(EMBED_WAIT).await;
            print_report(&report, left, None, formatter);
            if report.failed() {
                anyhow::bail!("the project did not sync");
            }
            if !formatter.is_json() {
                formatter.print_success(&format!(
                    "{id} is replicated here; `engramdb sync` keeps it current"
                ));
            }
            Ok(())
        }
        Some(SyncCommand::Backup { out }) => {
            let report = engramdb::sync::backup::backup(registry()?.as_ref(), &out).await?;
            if formatter.is_json() {
                outln!(formatter, "{}", serde_json::to_string(&report)?);
            } else {
                for s in &report.skipped {
                    formatter.print_warning(&format!("not copied: {s}"));
                }
                formatter.print_success(&format!(
                    "Backed up {} store(s), {} table(s) and {} checkout(s): {} file(s), {} bytes, to {}",
                    report.stores,
                    report.tables,
                    report.checkouts,
                    report.files,
                    report.bytes,
                    report.out.display()
                ));
            }
            Ok(())
        }
        Some(SyncCommand::Restore {
            from,
            until,
            rewrite_checkouts,
        }) => {
            let cache = engramdb::ops::ProviderCache::new();
            let report = engramdb::sync::backup::restore(
                registry()?.as_ref(),
                &from,
                Some(&cache),
                until,
                rewrite_checkouts,
            )
            .await?;
            engramdb::retrieval::drain_ingests(EMBED_WAIT).await;
            if formatter.is_json() {
                outln!(formatter, "{}", serde_json::to_string(&report)?);
            } else {
                for w in &report.warnings {
                    formatter.print_warning(w);
                }
                for c in &report.checkouts_skipped {
                    formatter.print_warning(&format!("checkout not restored: {c}"));
                }
                if let Some(until) = until {
                    let changed: usize = report.rewound.iter().map(|(_, n)| n).sum();
                    formatter.print_success(&format!(
                        "Went back to {}: {} store(s), {changed} memory file(s) changed; \
                         devices follow this state on their next sync",
                        until.to_rfc3339(),
                        report.rewound.len()
                    ));
                }
                let memories: usize = report.reindexed.iter().map(|(_, n)| n).sum();
                formatter.print_success(&format!(
                    "Restored {} file(s) and {} table(s); reindexed {} store(s) with {memories} memories",
                    report.files,
                    report.tables,
                    report.reindexed.len()
                ));
            }
            Ok(())
        }
        Some(SyncCommand::Verify) => {
            let sync = device().await?;
            let (cycle, stores) = sync.verify(None).await?;
            let left = engramdb::retrieval::drain_ingests(EMBED_WAIT).await;
            let differ = stores
                .iter()
                .filter(|s| !s.same && s.error.is_none())
                .count();
            let unchecked = stores.iter().filter(|s| s.error.is_some()).count();
            if formatter.is_json() {
                outln!(
                    formatter,
                    "{}",
                    serde_json::json!({
                        "server": cycle.server,
                        "stores": stores,
                        "embeds_left": left,
                    })
                );
            } else {
                outln!(formatter, "Compared with {}", cycle.server);
                for s in &stores {
                    if let Some(e) = &s.error {
                        outln!(formatter, "  {}: not compared: {e}", s.store);
                    } else if s.same {
                        outln!(formatter, "  {}: same", s.store);
                    } else {
                        outln!(
                            formatter,
                            "  {}: differs ({} only here, {} only on the server, {} different)",
                            s.store,
                            s.only_here.len(),
                            s.only_server.len(),
                            s.differ.len()
                        );
                        for (label, ids) in [
                            ("only here", &s.only_here),
                            ("only on the server", &s.only_server),
                            ("different", &s.differ),
                        ] {
                            for id in ids.iter().take(20) {
                                outln!(formatter, "    {label}: {id}");
                            }
                        }
                    }
                }
            }
            if differ > 0 {
                anyhow::bail!("{differ} store(s) are not the same as on the server");
            }
            if unchecked > 0 {
                anyhow::bail!(
                    "{unchecked} store(s) could not be compared; run `sync verify` again"
                );
            }
            Ok(())
        }
        Some(SyncCommand::Status) => {
            let global = load_global_config_or_default().await;
            let registry = registry()?;
            let stores = engramdb::sync::device::status(registry.as_ref(), &global).await?;
            let unregistered = match std::env::current_dir() {
                Ok(here) => {
                    engramdb::sync::device::unregistered_store(registry.as_ref(), &here, &global)
                        .await
                }
                Err(_) => None,
            };
            if formatter.is_json() {
                let mut out = serde_json::json!({
                    "remote": global.remote.url,
                    "stores": stores,
                });
                if let Some(id) = &unregistered {
                    out["unregistered_here"] = serde_json::json!(id);
                }
                outln!(formatter, "{}", out);
                return Ok(());
            }
            if let Some(id) = &unregistered {
                formatter.print_warning(&format!(
                    "project {id} in this directory is not registered, so sync is off for it \
                     until it is: run `engramdb init` here"
                ));
            }
            match &global.remote.url {
                Some(url) => outln!(formatter, "Server: {url}"),
                None => outln!(formatter, "Server: none (`engramdb remote attach <url>`)"),
            }
            for s in stores {
                if !s.enabled {
                    outln!(formatter, "  {}: sync off", s.store);
                    continue;
                }
                let ago = |ms: Option<u64>| match ms {
                    None => "never".to_string(),
                    Some(ms) => {
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);
                        format!("{}s ago", now.saturating_sub(ms) / 1000)
                    }
                };
                outln!(
                    formatter,
                    "  {}: {} pending, pulled to {}, last push {}, last pull {}{}",
                    s.store,
                    s.pending,
                    s.pulled_seq.unwrap_or(0),
                    ago(s.last_push_ms),
                    ago(s.last_pull_ms),
                    s.error
                        .map(|e| format!(" (error: {e})"))
                        .unwrap_or_default()
                );
                if s.absent == 0 {
                    continue;
                }
                outln!(
                    formatter,
                    "    {} live in sync, but not in this checkout (git took the file away, \
                     for example with another branch):",
                    s.absent
                );
                for a in &s.absent_memories {
                    match &a.summary {
                        Some(summary) => outln!(formatter, "      {} ({})", a.id, clean(summary)),
                        None => outln!(formatter, "      {}", a.id),
                    }
                }
                if s.absent > s.absent_memories.len() {
                    let more = s.absent - s.absent_memories.len();
                    outln!(formatter, "      and {more} more");
                }
                outln!(
                    formatter,
                    "    If you meant to delete one: run `engramdb delete <id>` in that \
                     project; it is deleted on every device."
                );
            }
            Ok(())
        }
    }
}

/// `ENGRAMDB_REMOTE_URL` wins over the file, so an edit of the file does
/// not change which server is used while it is set.
fn warn_env_url(formatter: &OutputFormatter) {
    if std::env::var_os("ENGRAMDB_REMOTE_URL").is_some_and(|v| !v.is_empty()) {
        formatter.print_warning(
            "ENGRAMDB_REMOTE_URL is set: it still decides the server until you unset it",
        );
    }
}

/// How long a sync command waits for the embeds its applies started, so
/// the process does not exit with memories that have no vectors.
const EMBED_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

async fn device() -> Result<DeviceSync> {
    let global = load_global_config_or_default().await;
    if global.remote.url.is_none() {
        anyhow::bail!("no server is attached: run `engramdb remote attach <url>` first");
    }
    let client = RemoteClient::from_config(&global.remote)?;
    Ok(DeviceSync::new(
        client,
        global,
        registry()?,
        engramdb::ops::ProviderCache::new(),
    ))
}

async fn run_cycle(formatter: &OutputFormatter, attached: Option<String>) -> Result<()> {
    let sync = device().await?;
    let report = sync.cycle(None).await?;
    let left = engramdb::retrieval::drain_ingests(EMBED_WAIT).await;
    print_report(&report, left, attached.as_deref(), formatter);
    if report.failed() {
        anyhow::bail!("some stores did not sync");
    }
    Ok(())
}

fn print_report(
    report: &CycleReport,
    embeds_left: usize,
    attached: Option<&str>,
    formatter: &OutputFormatter,
) {
    if formatter.is_json() {
        outln!(
            formatter,
            "{}",
            serde_json::json!({
                "server": report.server,
                "server_version": report.server_version,
                "stores": report.stores,
                "embeds_left": embeds_left,
                "attached": attached,
            })
        );
        return;
    }
    outln!(
        formatter,
        "Synced with {} (version {})",
        report.server,
        report.server_version
    );
    for s in &report.stores {
        match &s.error {
            Some(e) => outln!(formatter, "  {}: failed: {e}", s.store),
            None => outln!(
                formatter,
                "  {}: {} pushed, {} pulled, {} changed{}{}",
                s.store,
                s.pushed,
                s.pulled,
                s.changed,
                if s.scanned > 0 {
                    format!(", {} edited outside engramdb", s.scanned)
                } else {
                    String::new()
                },
                if s.rebootstrapped {
                    ", re-bootstrapped from the server"
                } else {
                    ""
                }
            ),
        }
    }
    if embeds_left > 0 {
        formatter.print_warning(&format!(
            "{embeds_left} memory embedding(s) still running; those memories have no vectors \
             yet — run `engramdb reindex --embeddings-only`"
        ));
    }
}
