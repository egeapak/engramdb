//! Delegate `engramdb train <args...>` to the standalone `engram-train` binary.
//!
//! `engram-train` ships as an optional release binary (excluded from the root
//! workspace's `default-members`) so `engramdb` stays Burn-free while exposing
//! local LoRA fine-tuning under a single ergonomic CLI entry point.

use anyhow::{anyhow, Context, Result};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Environment variable overriding the `engram-train` binary path.
pub const ENGRAM_TRAIN_BIN_ENV: &str = "ENGRAM_TRAIN_BIN";

#[cfg(windows)]
const TRAIN_BIN_NAME: &str = "engram-train.exe";
#[cfg(not(windows))]
const TRAIN_BIN_NAME: &str = "engram-train";

/// Locate the `engram-train` executable.
///
/// Resolution order:
/// 1. `ENGRAM_TRAIN_BIN` environment variable (if set and non-empty).
/// 2. Sibling binary next to the running `engramdb` executable.
/// 3. `engram-train` on `PATH`.
pub fn resolve_train_binary() -> Option<PathBuf> {
    let env_override = std::env::var_os(ENGRAM_TRAIN_BIN_ENV);
    let current_exe = std::env::current_exe().ok();
    let path_env = std::env::var_os("PATH");
    resolve_train_binary_with(
        env_override.as_deref(),
        current_exe.as_deref(),
        path_env.as_deref(),
    )
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve_train_binary_with(
    env_override: Option<&std::ffi::OsStr>,
    current_exe: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(raw) = env_override {
        let non_empty = raw
            .to_str()
            .map_or(!raw.is_empty(), |s| !s.trim().is_empty());
        if non_empty {
            return Some(PathBuf::from(raw));
        }
    }

    if let Some(exe) = current_exe {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(TRAIN_BIN_NAME);
            if is_executable_file(&sibling) {
                return Some(sibling);
            }
        }
    }

    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(TRAIN_BIN_NAME);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }

    None
}

/// Run `engram-train` with the forwarded arguments, inheriting stdio.
pub fn run_train(args: &[String]) -> Result<()> {
    let bin = resolve_train_binary().ok_or_else(|| {
        anyhow!(
            "optional `{TRAIN_BIN_NAME}` binary not found beside `engramdb` or on PATH.\n\
             \n\
             `engramdb train` delegates to the standalone `engram-train` binary so `engramdb` stays lightweight.\n\
             Install it with one of:\n\
               1. Download `engram-train-*` from https://github.com/egeapak/engramdb/releases and place it on PATH (or beside `engramdb`).\n\
               2. Build from source: `cargo install --locked --path tools/engram-train` (or `cargo build --release -p engram-train`).\n\
               3. Point to an existing binary with `{ENGRAM_TRAIN_BIN_ENV}=/path/to/{TRAIN_BIN_NAME}`."
        )
    })?;

    run_train_with_bin(&bin, args)
}

fn run_train_with_bin(bin: &Path, args: &[String]) -> Result<()> {
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let status = Command::new(bin)
        .args(&os_args)
        .status()
        .with_context(|| format!("failed to execute `{}`", bin.display()))?;

    if status.success() {
        return Ok(());
    }

    match status.code() {
        Some(code) => Err(anyhow!("`{TRAIN_BIN_NAME}` exited with status {code}")),
        None => Err(anyhow!("`{TRAIN_BIN_NAME}` terminated by signal")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn resolve_prefers_env_override_then_sibling_then_path() {
        let tmp = tempfile::tempdir().unwrap();
        let sibling_dir = tmp.path().join("bin-sibling");
        let path_dir = tmp.path().join("bin-path");
        std::fs::create_dir_all(&sibling_dir).unwrap();
        std::fs::create_dir_all(&path_dir).unwrap();

        let fake_exe = sibling_dir.join("engramdb");
        let sibling_bin = sibling_dir.join(TRAIN_BIN_NAME);
        let path_bin = path_dir.join(TRAIN_BIN_NAME);
        std::fs::write(&sibling_bin, b"stub").unwrap();
        std::fs::write(&path_bin, b"stub").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in [&sibling_bin, &path_bin] {
                let mut perms = std::fs::metadata(p).unwrap().permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(p, perms).unwrap();
            }
        }

        let path_env = std::env::join_paths([&path_dir]).unwrap();

        // 1. Env override wins over sibling and PATH.
        let env_bin = tmp.path().join("custom-train");
        let got =
            resolve_train_binary_with(Some(env_bin.as_os_str()), Some(&fake_exe), Some(&path_env));
        assert_eq!(got.as_deref(), Some(env_bin.as_path()));

        // Empty or whitespace-only env override is ignored.
        let got =
            resolve_train_binary_with(Some(OsStr::new("   ")), Some(&fake_exe), Some(&path_env));
        assert_eq!(got.as_deref(), Some(sibling_bin.as_path()));

        // 2. Sibling wins over PATH.
        let got = resolve_train_binary_with(None, Some(&fake_exe), Some(&path_env));
        assert_eq!(got.as_deref(), Some(sibling_bin.as_path()));

        // 3. PATH fallback when sibling is absent.
        std::fs::remove_file(&sibling_bin).unwrap();
        let got = resolve_train_binary_with(None, Some(&fake_exe), Some(&path_env));
        assert_eq!(got.as_deref(), Some(path_bin.as_path()));

        // 4. None when absent everywhere.
        std::fs::remove_file(&path_bin).unwrap();
        let got = resolve_train_binary_with(None, Some(&fake_exe), Some(&path_env));
        assert!(got.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn run_train_forwards_arguments_and_propagates_exit_status() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let script = tmp.path().join("fake-engram-train");
        let out_file = tmp.path().join("args.txt");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nexit ${{FAKE_EXIT:-0}}\n",
                out_file.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();

        let args = vec![
            "embed".to_string(),
            "--rank".to_string(),
            "8".to_string(),
            "--lr".to_string(),
            "1e-4".to_string(),
        ];
        run_train_with_bin(&script, &args).unwrap();
        let recorded = std::fs::read_to_string(&out_file).unwrap();
        assert_eq!(recorded, "embed\n--rank\n8\n--lr\n1e-4\n");

        // Non-zero exit returns Err with status code.
        let fail_script = tmp.path().join("fail-engram-train");
        std::fs::write(&fail_script, "#!/bin/sh\nexit 7\n").unwrap();
        let mut perms = std::fs::metadata(&fail_script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fail_script, perms).unwrap();

        let err = run_train_with_bin(&fail_script, &[]).unwrap_err();
        assert!(err.to_string().contains("status 7"), "got: {err}");
    }
}
