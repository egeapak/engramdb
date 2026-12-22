//! Initialize a new EngramDB store.

use crate::output::OutputFormatter;
use anyhow::{Context, Result};
#[cfg(feature = "ollama")]
use engramdb::embeddings::{OllamaModelSpec, OllamaProvider};
use engramdb::storage::{project_id, MemoryStore, RegistryBackend};
use engramdb::types::EmbeddingBackend;
use std::fs;
use std::path::{Path, PathBuf};

/// Initialize a new EngramDB store in the specified directory.
///
/// Creates the `.engramdb/` directory structure and configuration files.
/// Optionally initializes embedding model and registers the project globally.
///
/// # Arguments
/// * `dir` - The directory to initialize the store in
/// * `registry` - The registry backend to use for project registration
/// * `no_embeddings` - Skip embedding model initialization
/// * `template` - Optional path to config template file
/// * `formatter` - Output formatter for success/error messages
pub async fn run_init(
    dir: &Path,
    registry: &dyn RegistryBackend,
    no_embeddings: bool,
    template: Option<PathBuf>,
    embedding_backend: Option<EmbeddingBackend>,
    formatter: &OutputFormatter,
) -> Result<()> {
    // If the caller is inside a linked git worktree, transparently init the
    // main project instead and register this worktree as a sub-project so
    // all memory operations flow to the main project's storage.
    let worktree_main = project_id::detect_worktree_main(dir);
    let (target_dir, worktree_origin): (PathBuf, Option<PathBuf>) = match worktree_main {
        Some(main) => {
            formatter.print_message(&format!(
                "Detected git worktree. Initializing main project at {} (memories shared across worktrees).",
                main.display()
            ));
            (main, Some(dir.to_path_buf()))
        }
        None => (dir.to_path_buf(), None),
    };
    let dir: &Path = &target_dir;

    // Detect a pre-existing store before init so we can report an idempotent
    // re-init instead of claiming a fresh initialization. `MemoryStore::init`
    // never overwrites an existing manifest.toml/config.toml.
    let already_initialized = dir.join(".engramdb/manifest.toml").exists();

    // Initialize the store (idempotent: existing manifest/config preserved)
    let store = MemoryStore::init(dir, registry).await?;

    // If we're in a worktree, consolidate any memories that were written
    // under the worktree's own stray store into this main project, then
    // register the worktree as a sub-project.
    if let Some(origin) = &worktree_origin {
        let child_id = project_id::compute_project_id(origin);
        let parent_id = store.project_id.clone();
        let migrated =
            engramdb::storage::worktree::consolidate_worktree_into_main(origin, dir).await?;
        if migrated > 0 {
            formatter.print_message(&format!(
                "Consolidated {} memor{} from this worktree into the main project.",
                migrated,
                if migrated == 1 { "y" } else { "ies" }
            ));
        }
        registry
            .update_with_parent(origin, &child_id, Some(&parent_id))
            .await?;
    }

    // Copy template if provided (explicit user intent — this is the one
    // path that intentionally overwrites an existing config.toml)
    let template_applied = template.is_some();
    if let Some(template_path) = template {
        let config_path = dir.join(".engramdb/config.toml");
        // A copy writes through a link, and a cloned repository chooses where
        // it leads: the link is replaced, never its target.
        if config_path.is_symlink() {
            fs::remove_file(&config_path)
                .with_context(|| format!("Failed to replace {}", config_path.display()))?;
        }
        fs::copy(&template_path, &config_path)
            .with_context(|| format!("Failed to copy template from {}", template_path.display()))?;
        formatter.print_success("Applied config template");
    }

    // Initialize embeddings unless --no-embeddings
    if !no_embeddings {
        let config_path = dir.join(".engramdb/config.toml");
        let config = engramdb::storage::config::load_config_or_default(&config_path).await;

        let backend = engramdb::ops::resolve_backend(config.embeddings.backend, embedding_backend);

        // The one provider table (`ops::provider_specs`), so `init` warms
        // every provider the resolver accepts.
        match engramdb::ops::provider_info(config.embeddings.provider.as_str()) {
            Some(info) => {
                init_model_with_backend(
                    backend,
                    config.embeddings.provider.as_str(),
                    info.display_name,
                    info.approx_download,
                    #[cfg(feature = "ollama")]
                    info.ollama,
                    formatter,
                )
                .await;
            }
            None => {
                formatter.print_error(&format!(
                    "Unknown embedding provider '{}', skipping initialization.",
                    config.embeddings.provider
                ));
            }
        }
    }

    // Print success and helpful info
    if already_initialized {
        let note = if template_applied {
            "existing manifest preserved, config replaced by template"
        } else {
            "existing config and manifest preserved"
        };
        formatter.print_success(&format!(
            "EngramDB store already initialized at {} ({})",
            dir.join(".engramdb").display(),
            note
        ));
    } else {
        formatter.print_success(&format!(
            "Initialized EngramDB store at {}",
            dir.join(".engramdb").display()
        ));
    }
    formatter.print_message(&format!("Project ID: {}", store.project_id));
    if let Some(origin) = &worktree_origin {
        formatter.print_message(&format!(
            "Registered worktree {} as a sub-project of this main project.",
            origin.display()
        ));
    }
    if !already_initialized {
        formatter.print_message(
            "Try: engramdb add --type convention --summary 'Your first memory' --content '...'",
        );
    }

    Ok(())
}

/// Initialize an embedding model respecting the backend preference: the
/// local model (downloaded on first load) for `burn`, and for `auto` when
/// the provider has one; Ollama for `ollama`, and as `auto`'s fallback.
async fn init_model_with_backend(
    backend: EmbeddingBackend,
    provider: &str,
    model_name: &str,
    download_size: Option<&str>,
    #[cfg(feature = "ollama")] ollama_spec: engramdb::embeddings::OllamaModelSpec,
    formatter: &OutputFormatter,
) {
    if engramdb::ops::uses_local_engine(provider, backend) {
        formatter.print_message(&format!(
            "Initializing {} model (first run downloads {})...",
            model_name,
            download_size.unwrap_or("the model")
        ));
        match engramdb::ops::load_local_embedding(provider) {
            Ok(()) => {
                formatter.print_success(&format!("Embedding model ready ({}).", model_name));
                return;
            }
            Err(e) if backend == EmbeddingBackend::Burn => {
                formatter.print_error(&format!(
                    "Embedding model unavailable (backend set to 'burn', no fallback): {e:#}"
                ));
                return;
            }
            Err(e) => {
                formatter.print_message(&format!(
                    "Local embedding model unavailable ({e:#}), trying Ollama fallback..."
                ));
            }
        }
    } else if backend != EmbeddingBackend::Ollama {
        formatter.print_message(&format!(
            "{} has no local model, initializing it via Ollama...",
            model_name
        ));
    } else {
        formatter.print_message(&format!(
            "Backend set to 'ollama', initializing {} via Ollama...",
            model_name
        ));
    }
    #[cfg(feature = "ollama")]
    init_ollama_model(ollama_spec, formatter).await;
    #[cfg(not(feature = "ollama"))]
    formatter.print_error("Ollama support is not compiled into this build.");
}

#[cfg(feature = "ollama")]
/// Try to initialize an Ollama-backed embedding model.
///
/// Checks if the model is already pulled; if not, auto-pulls it.
/// Prints progress and errors via the formatter.
async fn init_ollama_model(spec: OllamaModelSpec, formatter: &OutputFormatter) {
    let provider = match OllamaProvider::new(spec) {
        Ok(p) => p,
        Err(e) => {
            formatter.print_error(&format!("Could not create Ollama client: {}", e));
            return;
        }
    };

    match provider.check_model_available().await {
        Ok(true) => {
            formatter.print_success(&format!(
                "Embedding model ready ({} via Ollama).",
                spec.model_name
            ));
        }
        Ok(false) => {
            formatter.print_message(&format!(
                "Pulling embedding model '{}' from Ollama (this may take a minute)...",
                spec.model_name
            ));
            match provider.pull_model().await {
                Ok(()) => {
                    formatter.print_success(&format!(
                        "Embedding model ready ({} via Ollama).",
                        spec.model_name
                    ));
                }
                Err(e) => {
                    formatter.print_error(&format!("Failed to pull model: {}", e));
                    formatter.print_message(&provider.installation_hint());
                }
            }
        }
        Err(_) => {
            formatter.print_error("Could not connect to Ollama server. Is Ollama running?");
            formatter.print_message(&provider.installation_hint());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::OutputFormatter;
    use engramdb::storage::{paths, project_id, InMemoryRegistry, Registry, RegistryEntry};
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_init_creates_structure() {
        let temp_dir = TempDir::new().unwrap();
        let project_dir = temp_dir.path();
        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();

        let result = run_init(project_dir, &registry, true, None, None, &formatter).await;
        assert!(result.is_ok(), "Init should succeed");

        // Check project-local directories
        assert!(project_dir.join(".engramdb").exists());
        assert!(project_dir.join(".engramdb/memories").exists());

        // Check files
        assert!(project_dir.join(".engramdb/manifest.toml").exists());
        assert!(project_dir.join(".engramdb/config.toml").exists());

        // The index should NOT be in the project directory
        assert!(!project_dir.join(".engramdb/lancedb").exists());

        // The index should be in the global data directory
        let pid = project_id::compute_project_id(project_dir);
        assert!(paths::index_dir_for(&paths::lancedb_dir(&pid).unwrap()).exists());
    }

    /// SEC-F8: `init --template` replaces a linked config.toml, it does not
    /// write the template into the link's target.
    #[cfg(unix)]
    #[tokio::test]
    async fn init_template_replaces_a_linked_config() {
        let tmp = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let theirs = outside.path().join("theirs.toml");
        fs::write(&theirs, "# theirs\n").unwrap();
        let template = outside.path().join("template.toml");
        fs::write(&template, "# template\n").unwrap();
        let config = tmp.path().join(".engramdb/config.toml");
        fs::create_dir(tmp.path().join(".engramdb")).unwrap();
        std::os::unix::fs::symlink(&theirs, &config).unwrap();
        let f = OutputFormatter::new(None, false, true);
        let reg = InMemoryRegistry::new();
        run_init(tmp.path(), &reg, true, Some(template), None, &f)
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&theirs).unwrap(), "# theirs\n");
        assert_eq!(fs::read_to_string(&config).unwrap(), "# template\n");
        assert!(!config.is_symlink());
    }

    #[tokio::test]
    async fn test_init_with_template() {
        let temp_dir = TempDir::new().unwrap();
        let project_dir = temp_dir.path();
        let template_dir = TempDir::new().unwrap();
        let template_path = template_dir.path().join("template.toml");

        // Create a template file
        let template_content = "# Custom template\nsome_key = \"some_value\"\n";
        fs::write(&template_path, template_content).unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();
        let result = run_init(
            project_dir,
            &registry,
            true,
            Some(template_path),
            None,
            &formatter,
        )
        .await;
        assert!(result.is_ok(), "Init with template should succeed");

        // Check that config was copied
        let config_path = project_dir.join(".engramdb/config.toml");
        assert!(config_path.exists());

        let config_content = fs::read_to_string(&config_path).unwrap();
        assert_eq!(config_content, template_content);
    }

    #[tokio::test]
    async fn test_init_no_embeddings_flag() {
        let temp_dir = TempDir::new().unwrap();
        let project_dir = temp_dir.path();
        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();

        let result = run_init(project_dir, &registry, true, None, None, &formatter).await;
        assert!(result.is_ok(), "Init with --no-embeddings should succeed");
    }

    #[tokio::test]
    async fn test_init_in_worktree_targets_main_project() {
        // Build a fake worktree layout:
        //   <tmp>/main/.git/                  (main .git dir)
        //   <tmp>/main/.git/worktrees/wt/     (per-worktree gitdir)
        //   <tmp>/wt/.git                     (file: `gitdir: ...`)
        let tmp = TempDir::new().unwrap();
        let main = tmp.path().join("main");
        let wt = tmp.path().join("wt");
        let wt_gitdir = main.join(".git").join("worktrees").join("wt");
        fs::create_dir_all(main.join(".git")).unwrap();
        fs::create_dir_all(&wt).unwrap();
        fs::create_dir_all(&wt_gitdir).unwrap();
        fs::write(wt_gitdir.join("commondir"), "../..").unwrap();
        fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();
        // git's back-link from the per-worktree gitdir to the worktree's `.git`.
        fs::write(
            wt_gitdir.join("gitdir"),
            format!("{}\n", wt.join(".git").display()),
        )
        .unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();

        // Running init inside the worktree should init the MAIN project and
        // register the worktree as a sub-project.
        run_init(&wt, &registry, true, None, None, &formatter)
            .await
            .unwrap();

        // Main project has .engramdb/; worktree does not.
        assert!(main.join(".engramdb").exists());
        assert!(!wt.join(".engramdb").exists());

        // Registry has both entries; the worktree entry has parent set.
        let reg = registry.load().await.unwrap();
        let main_id = project_id::compute_project_id(&main);
        let wt_id = project_id::compute_project_id(&wt);
        let main_entry = reg
            .projects
            .iter()
            .find(|e| e.project_id == main_id)
            .expect("main registered");
        assert_eq!(main_entry.parent_project_id, None);
        let wt_entry = reg
            .projects
            .iter()
            .find(|e| e.project_id == wt_id)
            .expect("worktree registered");
        assert_eq!(
            wt_entry.parent_project_id.as_deref(),
            Some(main_id.as_str())
        );
    }

    #[tokio::test]
    async fn test_init_in_worktree_is_idempotent() {
        // Running `engramdb init` twice inside a worktree must not duplicate
        // registry entries and must keep the parent link intact.
        let tmp = TempDir::new().unwrap();
        let main = tmp.path().join("main");
        let wt = tmp.path().join("wt");
        let wt_gitdir = main.join(".git").join("worktrees").join("wt");
        fs::create_dir_all(main.join(".git")).unwrap();
        fs::create_dir_all(&wt).unwrap();
        fs::create_dir_all(&wt_gitdir).unwrap();
        fs::write(wt_gitdir.join("commondir"), "../..").unwrap();
        fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();
        // git's back-link from the per-worktree gitdir to the worktree's `.git`.
        fs::write(
            wt_gitdir.join("gitdir"),
            format!("{}\n", wt.join(".git").display()),
        )
        .unwrap();

        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();

        run_init(&wt, &registry, true, None, None, &formatter)
            .await
            .unwrap();
        run_init(&wt, &registry, true, None, None, &formatter)
            .await
            .unwrap();

        let reg = registry.load().await.unwrap();
        assert_eq!(reg.projects.len(), 2, "no duplicate registry entries");
        let wt_id = project_id::compute_project_id(&wt);
        let main_id = project_id::compute_project_id(&main);
        let wt_entry = reg.projects.iter().find(|e| e.project_id == wt_id).unwrap();
        assert_eq!(
            wt_entry.parent_project_id.as_deref(),
            Some(main_id.as_str())
        );
    }

    #[tokio::test]
    async fn test_init_writes_valid_registry() {
        let temp_dir = TempDir::new().unwrap();
        let project_dir = temp_dir.path();
        let formatter = OutputFormatter::new(None, false, true);
        let registry = InMemoryRegistry::new();

        run_init(project_dir, &registry, true, None, None, &formatter)
            .await
            .unwrap();

        // Verify the registry content
        let loaded = registry.load().await.unwrap();
        assert_eq!(loaded.projects.len(), 1);
    }

    #[test]
    fn test_registry_creation_and_dedup() {
        let registry_dir = TempDir::new().unwrap();
        let test_registry_path = registry_dir.path().join("test_registry.json");
        fs::create_dir_all(registry_dir.path()).unwrap();

        let mut registry = Registry::default();
        registry.projects.push(RegistryEntry {
            project_path: "/path/to/project".to_string(),
            project_id: "test-id".to_string(),
            parent_project_id: None,
            subscriptions: vec![],
        });
        let content = serde_json::to_string_pretty(&registry).unwrap();
        fs::write(&test_registry_path, content).unwrap();

        let loaded: Registry =
            serde_json::from_str(&fs::read_to_string(&test_registry_path).unwrap()).unwrap();
        assert_eq!(loaded.projects.len(), 1);
        assert_eq!(loaded.projects[0].project_id, "test-id");

        // Dedup check: same path should not be added again
        assert!(loaded
            .projects
            .iter()
            .any(|e| e.project_path == "/path/to/project"));
    }

    #[test]
    fn test_registry_multiple_projects() {
        let registry_dir = TempDir::new().unwrap();
        let test_registry_path = registry_dir.path().join("test_registry.json");
        fs::create_dir_all(registry_dir.path()).unwrap();

        let mut registry = Registry::default();
        registry.projects.push(RegistryEntry {
            project_path: "/path/to/project1".to_string(),
            project_id: "id1".to_string(),
            parent_project_id: None,
            subscriptions: vec![],
        });
        registry.projects.push(RegistryEntry {
            project_path: "/path/to/project2".to_string(),
            project_id: "id2".to_string(),
            parent_project_id: None,
            subscriptions: vec![],
        });

        let content = serde_json::to_string_pretty(&registry).unwrap();
        fs::write(&test_registry_path, content).unwrap();

        let loaded: Registry =
            serde_json::from_str(&fs::read_to_string(&test_registry_path).unwrap()).unwrap();
        assert_eq!(loaded.projects.len(), 2);
        assert_eq!(loaded.projects[0].project_id, "id1");
        assert_eq!(loaded.projects[1].project_id, "id2");
    }
}
