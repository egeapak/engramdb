//! Generate shell completions.

use crate::app::Cli;
use clap::CommandFactory;
use clap_complete::{generate, Shell};

/// Generate shell completions for the given shell.
///
/// Rendered into a buffer first: `generate` writes straight to its writer and
/// panics on a failed write, which a closed pipe (`engramdb completions bash
/// | head`) turned into an abort. The buffer goes out through the output
/// module's stdout writer, which exits quietly instead.
pub fn run_completions(shell: Shell) {
    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    generate(shell, &mut cmd, "engramdb", &mut buf);
    crate::output::write_stdout_bytes(&buf);
}
