//! `engramdb dashboard`: serve the read-only web dashboard (see the
//! `engram-dashboard` crate for the security model).

use std::path::{Path, PathBuf};

use anyhow::Result;
use engram_dashboard::{Dashboard, DashboardOptions, PublicOrigin};
use engramdb::types::config::{DashboardConfig, DashboardOverrides, SecurityProfile};

use crate::output::{outln, OutputFormatter};

/// Flags of `engramdb dashboard`.
pub struct DashboardParams {
    /// The `[dashboard]` settings given as flags; they win over
    /// `ENGRAMDB_DASHBOARD_*` and the global config file.
    pub flags: DashboardOverrides,
    pub no_open: bool,
    pub assets_dir: Option<PathBuf>,
}

/// The dashboard's settings: flags over `ENGRAMDB_DASHBOARD_*` over the
/// global config file's `[dashboard]` over the defaults. A bad environment
/// value is an error.
pub async fn resolve_dashboard_config(flags: &DashboardOverrides) -> Result<DashboardConfig> {
    let mut config =
        engramdb::storage::config::load_global_settings(SecurityProfile::Local).await?;
    let mut sources = std::mem::take(&mut config.sources);
    config.dashboard.apply_overrides(flags, &mut sources);
    Ok(config.dashboard)
}

pub async fn run_dashboard(
    dir: &Path,
    params: DashboardParams,
    formatter: &OutputFormatter,
) -> Result<()> {
    engramdb::storage::raise_open_file_limit();
    let settings = resolve_dashboard_config(&params.flags).await?;
    if !engram_dashboard::is_loopback(settings.bind) {
        formatter.print_warning(&format!(
            "binding {} makes the dashboard reachable from other machines; the URL's \
             token is then the only thing guarding your memories, and the connection \
             is not encrypted",
            settings.bind
        ));
    }
    if let Some(assets) = &params.assets_dir {
        if !assets.join("index.html").is_file() {
            anyhow::bail!(
                "--assets-dir {} has no index.html (point it at crates/engram-dashboard/web)",
                assets.display()
            );
        }
    }
    // From the flag, `ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN` or the config file;
    // the settings layer keeps it as written, so it is validated here.
    let public_origin = settings
        .public_origin
        .as_deref()
        .map(PublicOrigin::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let dashboard = Dashboard::bind(DashboardOptions {
        dir: dir.to_path_buf(),
        bind: settings.bind,
        port: settings.port,
        assets_dir: params.assets_dir.clone(),
        allow_writes: settings.allow_writes,
        public_origin: public_origin.clone(),
    })
    .await?;
    // On the public origin when one is set: the URL that is printed.
    let url = dashboard.url().to_string();
    // A local browser opens this machine's own address, so the launch works
    // even while the reverse proxy is down. The same as `url` without a
    // public origin.
    let local_url = dashboard.local_url().to_string();
    // The address that was opened, without the token: everything before the
    // `#` fragment.
    let address_url = local_url
        .split('#')
        .next()
        .unwrap_or(&local_url)
        .to_string();

    // Launch first, so what is printed can depend on whether it worked.
    // Held until the server stops: dropping it deletes the launch file.
    let launch = if params.no_open {
        None
    } else {
        engram_dashboard::open_browser(&local_url)
    };
    // The sign-in URL (with the token) reaches the terminal only when the
    // user needs it to get in: with `--no-open`, or — the one declared
    // exception — when the browser could not be launched, since the token is
    // otherwise unrecoverable and the server would serve nobody. When the
    // browser was launched, the token travelled through the private launch
    // file alone and the terminal shows the bare address.
    let show_token = launch.is_none();
    let launch_failed = !params.no_open && launch.is_none();

    if formatter.is_json() {
        let mut obj = serde_json::json!({
            "address": dashboard.local_addr().to_string(),
            "address_url": address_url,
            "opened_browser": launch.is_some(),
            "current_project": dashboard.current().map(|c| c.id.clone()),
            "allow_writes": settings.allow_writes,
            "public_origin": public_origin.as_ref().map(ToString::to_string),
        });
        if show_token {
            obj["url"] = serde_json::Value::String(url.clone());
        }
        outln!(formatter, "{}", obj);
    } else {
        if show_token {
            if launch_failed {
                outln!(
                    formatter,
                    "Could not open a browser; open this sign-in URL yourself:"
                );
            }
            outln!(formatter, "EngramDB dashboard: {url}");
        } else {
            outln!(
                formatter,
                "EngramDB dashboard at {address_url} — opened in your browser"
            );
        }
        if let Some(origin) = &public_origin {
            outln!(
                formatter,
                "Public origin: {origin} (the reverse proxy forwards to {})",
                dashboard.local_addr()
            );
        }
        match dashboard.current() {
            Some(c) => outln!(
                formatter,
                "Current project: {} ({})",
                c.root.display(),
                c.id
            ),
            None => outln!(
                formatter,
                "Started outside any project; showing every store on this machine."
            ),
        }
        if params.assets_dir.is_some() {
            outln!(formatter, "Serving web files from disk (no caching).");
        }
        if settings.allow_writes {
            outln!(
                formatter,
                "Writes enabled (--allow-writes): proposed relations can be confirmed or \
                 rejected from the page. Press Ctrl-C to stop."
            );
        } else {
            outln!(formatter, "Read-only view. Press Ctrl-C to stop.");
        }
    }
    let _launch = launch;
    dashboard.serve().await
}
