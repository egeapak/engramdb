//! Command handler implementations.
//!
//! Each submodule implements a specific CLI command handler. Handlers receive
//! parsed arguments, interact with the storage layer, and format output using
//! the provided OutputFormatter.

pub mod add;
pub mod challenge;
pub mod completions;
pub mod compress;
pub mod config;
pub mod daemon;
pub mod dashboard;
pub mod delete;
pub mod discover;
pub mod doctor;
pub mod gc;
pub mod get;
pub mod groups;
pub mod handoff;
pub mod harvest;
pub mod health;
pub mod hook;
pub mod init;
pub mod link;
pub mod list;
pub mod migrate;
pub mod projects;
pub mod query;
pub mod reindex;
pub mod repair;
pub mod review;
pub mod rollback;
pub mod serve;
pub mod setup;
pub mod stats;
pub mod sync;
pub mod task;
pub mod train;
pub mod update;
pub mod verify;

pub use add::{run_add, AddParams};
pub use challenge::{run_challenge, ChallengeParams};
pub use completions::run_completions;
pub use compress::run_compress;
pub use config::run_config;
pub use daemon::run_daemon_cmd;
pub use dashboard::{run_dashboard, DashboardParams};
pub use delete::run_delete;
pub use discover::{run_discover, DiscoverParams};
pub use doctor::run_doctor;
pub use gc::run_gc;
pub use get::run_get;
pub use groups::run_groups;
pub use handoff::run_handoff;
pub use harvest::run_harvest;
pub use health::run_health;
pub use init::run_init;
pub use link::{run_link, run_links, run_unlink, LinkArgs};
pub use list::run_list;
pub use migrate::run_migrate;
pub use projects::{run_projects, run_prune};
pub use query::{run_query, QueryParams};
pub use reindex::run_reindex;
pub use repair::run_repair;
pub use review::run_review;
pub use rollback::run_rollback;
pub use serve::run_serve;
pub use setup::run_setup;
pub use stats::run_stats;
pub use task::{run_task_complete, run_task_current};
pub use train::run_train;
pub use update::{run_update, UpdateParams};
pub use verify::run_verify;

/// Load the `[index]` settings that govern the read path's staleness check.
///
/// `MemoryStore` holds no config — it is `{ project_dir, project_id,
/// lance_index }` — so the three read commands that warn about a stale index
/// (`query`, `list`, `get`) each have to load it. This keeps that one line
/// honest in one place rather than three.
///
/// Falls back to defaults on an unreadable or malformed config: a staleness
/// *warning* must never be the thing that fails a read. The `size` tier that
/// results is the same one a user with no `[index]` section gets.
pub(crate) async fn staleness_config(
    store: &engramdb::storage::MemoryStore,
) -> engramdb::types::config::IndexConfig {
    let config_path = store.project_dir.join(".engramdb").join("config.toml");
    engramdb::storage::config::load_config_or_default(&config_path)
        .await
        .index
}

/// Open the store a command's `--global` flag selects: the global store
/// (created when absent) or the project store in `dir` (which must exist).
///
/// One helper rather than the same `if global { open_global } else { open }`
/// in every handler, so a rule about which store a flag names lives in one
/// place. Writable on both tiers, exactly as the inline opens were.
pub(crate) async fn open_store(
    dir: &std::path::Path,
    global: bool,
) -> engramdb::storage::Result<engramdb::storage::MemoryStore> {
    use engramdb::storage::{MemoryStore, OpenMode, StoreTarget};
    let target = if global {
        StoreTarget::Global
    } else {
        StoreTarget::project(dir)
    };
    MemoryStore::open_target(&target, OpenMode::ReadWrite).await
}

/// The file of memory `id` (a full id), looked for in `first`'s directory
/// and then in the other one.
pub(crate) async fn memory_file(
    store: &engramdb::storage::MemoryStore,
    id: &str,
    first: engramdb::types::Visibility,
) -> anyhow::Result<Option<std::path::PathBuf>> {
    use engramdb::storage::paths;
    let shared = paths::memories_dir(&store.project_dir);
    let personal = paths::personal_memories_dir(&store.project_id)?;
    let dirs = match first {
        engramdb::types::Visibility::Shared => [shared, personal],
        engramdb::types::Visibility::Personal => [personal, shared],
    };
    for dir in &dirs {
        if let Some(file) = paths::find_memory_in_dir(dir, id).await {
            return Ok(Some(file));
        }
    }
    Ok(None)
}
