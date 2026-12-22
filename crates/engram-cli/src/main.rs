use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    // A hook invocation clap cannot parse exits 0 here (see `parse_cli`).
    let cli = match engram_cli::parse_cli(std::env::args_os()) {
        Ok(cli) => cli,
        Err(code) => return code,
    };
    match engram_cli::run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        // Not returned from `main`, which would print it unfiltered.
        Err(e) => {
            engram_cli::output::print_command_error(&e);
            ExitCode::FAILURE
        }
    }
}
