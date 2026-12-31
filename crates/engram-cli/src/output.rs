//! Output formatting for CLI commands.
//!
//! This module provides a unified output formatter that supports multiple output modes:
//! - **Pretty**: Human-friendly output with colors and formatting (for terminals).
//! - **JSON**: Structured JSON output for programmatic parsing.
//! - **Plain**: Simple text output without colors (for non-TTY environments).
//!
//! The formatter automatically detects terminal capabilities and adjusts formatting
//! accordingly.

use crate::project_tree::{build_render_model, RenderLine};
use engramdb::ops::links::{Direction, EdgeState, EdgeView, LinksView};
use engramdb::retrieval::engine::{RetrievalResult, ScoredMemory};
use engramdb::storage::transcripts::sanitize_one_line;
use engramdb::storage::IndexFilterable;
use engramdb::types::{Memory, MemoryType, ProjectListGrouping, Status};
use owo_colors::{OwoColorize, Stream};
use serde_json;
use std::fmt::Write as _;
use std::io::{self, IsTerminal};
use std::sync::{Arc, Mutex};

use super::app::OutputFormat;

mod handoff;

/// Where a rendered line goes.
///
/// Production always uses [`Sink::Stdout`] / [`Sink::Stderr`], which write to
/// the same locked handles `println!` / `eprintln!` use, so buffering, locking
/// and interleaving with the rest of the CLI are unchanged; only a failed
/// write is handled instead of panicking ([`write_stdout`]).
///
/// [`Sink::Capture`] exists so tests can read back what a renderer produced.
/// Without it the only observable effect of a `print_*` method is on the
/// process's real stdout, which a unit test cannot inspect — which is why the
/// renderer tests in this file could historically assert nothing stronger than
/// "it did not panic".
///
/// `Arc<Mutex<_>>` rather than `RefCell`: `&OutputFormatter` is held across
/// `.await` points by every async command handler, so the formatter has to
/// stay `Send + Sync`.
enum Sink {
    Stdout,
    Stderr,
    /// Only ever constructed by [`OutputFormatter::capturing`], which is
    /// test-only. The variant stays compiled in either way so that `line` and
    /// `raw` are the same code in a test build and a release build.
    #[cfg_attr(not(test), allow(dead_code))]
    Capture(Arc<Mutex<String>>),
}

impl Sink {
    /// Write `args` followed by a newline.
    fn line(&self, args: std::fmt::Arguments<'_>) {
        match self {
            Sink::Stdout => write_stdout(format_args!("{}\n", args)),
            Sink::Stderr => write_stderr(format_args!("{}\n", args)),
            Sink::Capture(buf) => {
                let mut buf = buf.lock().unwrap_or_else(|e| e.into_inner());
                let _ = writeln!(buf, "{}", args);
            }
        }
    }

    /// Write `args` with no trailing newline.
    fn raw(&self, args: std::fmt::Arguments<'_>) {
        match self {
            Sink::Stdout => write_stdout(args),
            Sink::Stderr => write_stderr(args),
            Sink::Capture(buf) => {
                let mut buf = buf.lock().unwrap_or_else(|e| e.into_inner());
                let _ = write!(buf, "{}", args);
            }
        }
    }
}

/// Write to stdout the way `print!` does (same buffered, locked handle), but
/// without its panic on a failed write ([`stdout_failed`]).
///
/// Stdout is line-buffered, so a failed line write surfaces here. A trailing
/// `outraw!` with no newline is flushed by std at exit, where an error is not
/// reported (declared; every renderer ends its output with a newline).
fn write_stdout(args: std::fmt::Arguments<'_>) {
    use std::io::Write as _;
    if let Err(e) = io::stdout().lock().write_fmt(args) {
        stdout_failed(&e);
    }
}

/// Raw bytes to stdout, with [`write_stdout`]'s error handling (shell
/// completions, which clap renders into a buffer first).
pub(crate) fn write_stdout_bytes(bytes: &[u8]) {
    use std::io::Write as _;
    let mut out = io::stdout().lock();
    if let Err(e) = out.write_all(bytes).and_then(|()| out.flush()) {
        stdout_failed(&e);
    }
}

/// A write to stdout failed: end the process, never carry on as if the
/// output had been written.
///
/// - **`EPIPE`** (`engramdb list | head -1`): Rust ignores `SIGPIPE`, so the
///   write returns an error, and `print!` panicked on it; with the release
///   profile's `panic = "abort"` that was a `SIGABRT` and a core dump. The
///   reader is gone and nothing more can be shown: exit quietly with the
///   shell's code for a `SIGPIPE` death (128 + 13), the way a C program dies
///   on the signal.
/// - **Anything else** (`ENOSPC`, `EIO`: `list --format json > out.json` on
///   a full disk): the output is truncated, so say so on stderr and exit 1.
///   Exiting 0 would let a script keep a truncated file.
fn stdout_failed(e: &io::Error) -> ! {
    if e.kind() == io::ErrorKind::BrokenPipe {
        std::process::exit(EXIT_BROKEN_PIPE);
    }
    write_stderr(format_args!("engramdb: error writing to stdout: {e}\n"));
    std::process::exit(EXIT_STDOUT_ERROR);
}

/// The exit code when stdout could not be written for any reason but a
/// closed pipe.
pub(crate) const EXIT_STDOUT_ERROR: i32 = 1;

/// [`write_stdout`] for stderr: every error is ignored (a closed stderr has
/// nowhere to be reported, and must not end the command's work).
fn write_stderr(args: std::fmt::Arguments<'_>) {
    use std::io::Write as _;
    let _ = io::stderr().lock().write_fmt(args);
}

/// The exit code when stdout's reader went away: what a shell reports for a
/// process killed by `SIGPIPE`.
pub(crate) const EXIT_BROKEN_PIPE: i32 = 141;

// The four macros below are the crate's replacements for `println!` and
// friends. Command modules import them by name — `use crate::output::outln;` —
// via the `pub(crate) use` re-exports underneath. They are *not* exported with
// `#[macro_use]`: that is textually ordered, and `mod commands` is declared
// before `mod output` in `lib.rs`, so it would silently export nothing.
//
// They expand to `OutputFormatter::write_*`, not to the private `out`/`err`
// fields, so a caller outside this module compiles.

/// `println!` routed through a formatter's stdout sink.
///
/// `outln!(f)` writes a blank line, matching bare `println!()`.
macro_rules! outln {
    ($f:expr) => { $f.write_line(format_args!("")) };
    ($f:expr, $($arg:tt)*) => { $f.write_line(format_args!($($arg)*)) };
}

/// `eprintln!` routed through a formatter's stderr sink.
macro_rules! errln {
    ($f:expr) => { $f.write_err_line(format_args!("")) };
    ($f:expr, $($arg:tt)*) => { $f.write_err_line(format_args!($($arg)*)) };
}

/// `print!` (no trailing newline) routed through a formatter's stdout sink.
macro_rules! outraw {
    ($f:expr, $($arg:tt)*) => { $f.write_raw(format_args!($($arg)*)) };
}

/// `eprint!` (no trailing newline) routed through a formatter's stderr sink.
///
/// The one caller is an inline confirmation prompt, which has to leave the
/// cursor on the same line as the question.
macro_rules! errraw {
    ($f:expr, $($arg:tt)*) => { $f.write_err_raw(format_args!($($arg)*)) };
}

pub(crate) use {errln, errraw, outln, outraw};

/// Whether a links view has anything to show (edges, or hidden ones).
fn links_view_nonempty(view: &LinksView) -> bool {
    !view.outbound.is_empty() || !view.inbound.is_empty() || view.hidden > 0
}

/// The arrow for an edge as seen from the viewed memory.
fn edge_arrow(e: &EdgeView) -> &'static str {
    match (e.symmetric, e.direction) {
        (true, _) => "<->",
        (false, Direction::Out) => "->",
        (false, Direction::In) => "<-",
    }
}

/// What a far end's state adds to its row, if anything.
fn edge_state_suffix(e: &EdgeView) -> String {
    match e.state {
        EdgeState::Live => String::new(),
        EdgeState::Invalidated => match &e.successor {
            Some(s) => format!(" [invalidated, superseded by {}]", clean(short_id(s))),
            None => " [invalidated]".to_string(),
        },
        EdgeState::Dangling => " [dangling]".to_string(),
        EdgeState::Unknown => " [store not reachable]".to_string(),
    }
}

/// A stored string on one line. Every string of a memory comes from its
/// file, which is committed and hand-editable: a summary, a tag, an edge's
/// `Other` kind or a target id can carry terminal escapes or a newline that
/// forges a row.
pub(crate) fn clean(s: &str) -> std::borrow::Cow<'_, str> {
    let text = clean_text(s);
    if !text.contains(['\n', '\t']) {
        return text;
    }
    text.split_whitespace().collect::<Vec<_>>().join(" ").into()
}

/// [`clean`] for a list field.
fn clean_list(items: &[String]) -> String {
    items
        .iter()
        .map(|s| clean(s))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Stored text of several lines: what a terminal acts on becomes U+FFFD,
/// newlines and tabs stay. A CRLF file's `\r` goes, or each of its lines
/// would end in a replacement character.
///
/// Not `sanitize_for_terminal`, which also drops every invisible character
/// so that a forged harness tag matches a filter. Here a person reads the
/// text, and those characters are part of it: Persian is misspelled without
/// its zero-width non-joiners, and an emoji sequence falls apart without its
/// joiners, selectors and tags.
fn clean_text(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains(is_terminal_active) {
        return s.into();
    }
    s.replace("\r\n", "\n")
        .replace(is_terminal_active, "\u{fffd}")
        .into()
}

/// Whether a terminal does something with `c` other than show it: a control
/// character, a bidi embedding, override or isolate (they reorder the text
/// around them; the plain marks LRM, RLM and ALM do not), or a line or
/// paragraph separator.
fn is_terminal_active(c: char) -> bool {
    (c.is_control() && c != '\n' && c != '\t')
        || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{2028}' | '\u{2029}')
}

/// A JSON document for a terminal: what [`is_terminal_active`] names is
/// written as `\uXXXX`. serde_json escapes only the controls below U+0020,
/// and the others occur only inside strings, so it is the same JSON.
fn json_for_terminal(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains(is_terminal_active) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        if is_terminal_active(c) {
            let _ = write!(out, "\\u{:04x}", c as u32);
        } else {
            out.push(c);
        }
    }
    out.into()
}

/// The writer behind the log lines on stderr: a warning quotes paths and
/// parse errors. `tracing-subscriber` escapes the control characters of the
/// message, but not the bidi ones, and nothing in a `%` field.
pub(crate) struct LogWriter<W> {
    pub(crate) inner: W,
    pub(crate) ansi: bool,
}

impl<W: io::Write> io::Write for LogWriter<W> {
    /// One call holds one whole event.
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        let text = keep_styles(&text, if self.ansi { &LOG_STYLES } else { &[] });
        self.inner.write_all(text.as_bytes())?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The colour sequences this crate writes (owo-colors' and their resets).
const OWN_STYLES: [&str; 11] = [
    "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[22m", "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[34m",
    "\x1b[36m", "\x1b[39m", "\x1b[m",
];

/// The colour sequences `tracing-subscriber` writes.
const LOG_STYLES: [&str; 9] = [
    "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[3m", "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[34m",
    "\x1b[35m",
];

/// The backstop behind every write of a human-readable line: whatever a
/// renderer forgot to pass through [`clean`], no control sequence but the
/// crate's own colours (and those only when `styled`) reaches the terminal.
fn terminal_safe(text: String, styled: bool) -> String {
    keep_styles(&text, if styled { &OWN_STYLES } else { &[] })
}

/// [`clean_text`] that leaves the sequences in `styles`.
fn keep_styles(text: &str, styles: &[&str]) -> String {
    if styles.is_empty() || !text.contains('\x1b') {
        return clean_text(text).into_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\x1b') {
        out.push_str(&clean_text(&rest[..at]));
        rest = &rest[at..];
        let len = match styles.iter().find(|s| rest.starts_with(**s)) {
            Some(style) => {
                out.push_str(style);
                style.len()
            }
            None => {
                out.push('\u{fffd}');
                1
            }
        };
        rest = &rest[len..];
    }
    out.push_str(&clean_text(rest));
    out
}

/// Print the error a command ended with, as `main` returning it would
/// (`Error: ` and the cause chain): a cause can quote a config file or a
/// memory, so it goes through the same filter as all other output.
pub fn print_command_error(e: &anyhow::Error) {
    write_stderr(format_args!("{}\n", command_error_text(e)));
}

fn command_error_text(e: &anyhow::Error) -> String {
    terminal_safe(format!("Error: {e:?}"), false)
}

fn edge_pretty_line(e: &EdgeView) -> String {
    let store = e
        .other_store
        .as_deref()
        .map(|s| format!(" @{}", clean(s)))
        .unwrap_or_default();
    let summary = e
        .other_summary
        .as_deref()
        .map(|s| format!("  {}", clean(s)))
        .unwrap_or_default();
    format!(
        "{} {} {}{}{}  ({}, {}, {:.2}){}",
        clean(e.kind.as_str()),
        edge_arrow(e),
        clean(short_id(&e.other_id)),
        store,
        summary,
        clean(e.status.as_str()),
        clean(e.origin.as_str()),
        e.confidence,
        edge_state_suffix(e)
    )
}

fn edge_plain_line(e: &EdgeView) -> String {
    let dir = match e.direction {
        Direction::Out => "out",
        Direction::In => "in",
    };
    let state = match e.state {
        EdgeState::Live => "live",
        EdgeState::Invalidated => "invalidated",
        EdgeState::Dangling => "dangling",
        EdgeState::Unknown => "unknown",
    };
    let mut line = format!(
        "edge direction={dir} kind={} other={} store={} status={} origin={} confidence={:.2} state={state} at={}",
        clean(e.kind.as_str()),
        clean(&e.other_id),
        clean(e.other_store.as_deref().unwrap_or("-")),
        clean(e.status.as_str()),
        clean(e.origin.as_str()),
        e.confidence,
        e.created_at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
    );
    if let Some(s) = &e.successor {
        line.push_str(&format!(" successor={}", clean(s)));
    }
    if let Some(n) = &e.note {
        line.push_str(&format!(" note={n:?}"));
    }
    line
}

/// The indented lines under a retrieval result: how a link-expanded result
/// was reached (always), and the graph/usage score components that changed
/// its score (with `--show-scores`). Empty for every result of a default
/// config, so the output is unchanged unless a phase-5 knob is on.
fn retrieval_annotations(b: &engramdb::scoring::ScoreBreakdown, show_scores: bool) -> Vec<String> {
    let ids = |v: &[String]| v.iter().map(|i| short_id(i)).collect::<Vec<_>>().join(", ");
    let mut lines = Vec::new();
    if let Some(via) = &b.via {
        lines.push(format!(
            "via {} ({})",
            short_id(&via.from),
            via.kind.as_str()
        ));
    }
    if show_scores {
        if let Some(p) = b.contradicts_penalty {
            lines.push(format!(
                "contradicts -{p:.2} from {}",
                ids(&b.contradicted_by)
            ));
        }
        if let Some(m) = b.supports_multiplier {
            lines.push(format!("supports x{m:.2} from {}", ids(&b.supported_by)));
        }
        if let Some(m) = b.usage_multiplier {
            lines.push(format!("usage x{m:.2}"));
        }
    }
    lines
}

/// Helper function to truncate IDs to 13 characters.
///
/// Counts `char`s and slices on a char boundary: a byte slice (`&id[..13]`)
/// would panic on IDs containing multibyte characters (IDs normally are
/// UUIDs, but this also renders arbitrary on-disk file stems).
pub fn short_id(id: &str) -> &str {
    match id.char_indices().nth(13) {
        Some((byte_idx, _)) => &id[..byte_idx],
        None => id,
    }
}

/// §5.4 tags: `[fact]`-style class tag only when the class differs from the
/// type default (off-diagonal), and `[invalidated <date>]` when the validity
/// window is closed (visible only when the caller included such memories).
/// A future-dated window end is still valid (mirrors `expires_at`), so it
/// renders as `[invalidates <date>]` — a schedule, not a tombstone.
fn epistemic_tags(
    type_: MemoryType,
    epistemic: engramdb::types::Epistemic,
    invalidated_at: Option<chrono::DateTime<chrono::Utc>>,
    now: chrono::DateTime<chrono::Utc>,
) -> String {
    let mut tags = String::new();
    if epistemic != type_.default_epistemic() {
        tags.push_str(&format!(" [{}]", epistemic.as_str()));
    }
    if let Some(t) = invalidated_at {
        let label = if t <= now {
            "invalidated"
        } else {
            "invalidates"
        };
        tags.push_str(&format!(" [{label} {}]", t.format("%Y-%m-%d")));
    }
    tags
}

/// §5.4: the validity metadata the feature teaches users to record must be
/// visible outside `--format json` — premise ("holds because"), watch globs,
/// task binding, window bounds, supersessor, and verification stamp.
fn print_validity_lines(f: &OutputFormatter, memory: &Memory) {
    if let Some(v) = &memory.valid_while {
        if let Some(premise) = &v.premise {
            outln!(f, "Premise: {}", clean(premise));
        }
        if !v.invalidated_by.is_empty() {
            outln!(f, "Invalidated by: {}", clean_list(&v.invalidated_by));
        }
        if let Some(task) = &v.origin_task {
            outln!(
                f,
                "Origin task: {} (generality: {})",
                clean(task),
                v.generality.as_str()
            );
        }
        if !v.derived_from.is_empty() {
            outln!(
                f,
                "Derived from: {}",
                v.derived_from
                    .iter()
                    .map(|id| short_id(id))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    if let Some(t) = memory.valid_from {
        outln!(f, "Valid from: {}", t.format("%Y-%m-%d %H:%M:%S"));
    }
    if let Some(t) = memory.invalidated_at {
        outln!(f, "Invalidated at: {}", t.format("%Y-%m-%d %H:%M:%S"));
    }
    if let Some(sup) = &memory.superseded_by {
        outln!(f, "Superseded by: {}", sup);
    }
    if let Some(t) = memory.verified_at {
        outln!(f, "Verified: {}", t.format("%Y-%m-%d %H:%M:%S"));
    }
}

/// Output formatter for CLI results.
///
/// Handles formatting and display of command results in different output modes.
/// Automatically detects terminal capabilities and adjusts formatting.
pub struct OutputFormatter {
    format: OutputFormat,
    use_color: bool,
    /// Whether stdout is a terminal ([`json_for_terminal`]).
    on_terminal: bool,
    out: Sink,
    err: Sink,
    /// Suppress everything. Used when one command delegates to another and
    /// must own the whole of stdout — `doctor --fix` in JSON mode, where the
    /// delegates' own documents would break the one-document rule.
    silent: bool,
}

impl OutputFormatter {
    /// Create a new output formatter.
    ///
    /// Automatically detects terminal capabilities and selects appropriate formatting.
    ///
    /// # Arguments
    /// * `format` - Explicit format selection (overrides defaults)
    /// * `json` - Force JSON output
    /// * `no_color` - Disable colored output
    pub fn new(format: Option<OutputFormat>, json: bool, no_color: bool) -> Self {
        let is_tty = io::stdout().is_terminal();

        let format = if json {
            OutputFormat::Json
        } else if let Some(fmt) = format {
            fmt
        } else if is_tty {
            OutputFormat::Pretty
        } else {
            OutputFormat::Json
        };

        let use_color = is_tty && !no_color && !matches!(format, OutputFormat::Json);

        Self {
            format,
            use_color,
            on_terminal: is_tty,
            out: Sink::Stdout,
            err: Sink::Stderr,
            silent: false,
        }
    }

    /// A formatter that suppresses stdout, for a command invoked *by* another
    /// command that owns the output — not a user-facing mode.
    ///
    /// The format is deliberately **not** `Json`: delegates branch on
    /// `is_json()` to emit their own documents, and presenting as a human
    /// format routes them through the (suppressed) `print_*` methods instead.
    ///
    /// Errors and warnings are still printed — they go to stderr, so they
    /// never threatened the caller's one-document rule, and several delegates
    /// report failure *only* by printing (`run_init` reports an unavailable
    /// model and then returns `Ok`).
    pub fn silent() -> Self {
        Self {
            format: OutputFormat::Plain,
            use_color: false,
            on_terminal: false,
            out: Sink::Stdout,
            err: Sink::Stderr,
            silent: true,
        }
    }

    /// Whether this formatter belongs to a delegate whose caller owns stdout.
    pub fn is_silent(&self) -> bool {
        self.silent
    }

    /// Whether to emit free-form human text on stdout at all.
    ///
    /// False in JSON mode (it would corrupt the document) and false for a
    /// delegate (the text would land on the caller's document).
    pub fn wants_human_stdout(&self) -> bool {
        !self.is_json() && !self.silent
    }

    /// A formatter that buffers instead of printing, plus the handle to read
    /// the buffers back.
    ///
    /// `use_color` is false: colour requires a TTY (see [`OutputFormatter::new`]),
    /// so every redirected invocation — and every test — renders uncoloured.
    #[cfg(test)]
    pub(crate) fn capturing(format: OutputFormat) -> (Self, Capture) {
        Self::capturing_inner(format, false)
    }

    /// [`OutputFormatter::capturing`] with colour forced on.
    ///
    /// Kept separate rather than parameterising `capturing` so the existing
    /// uncoloured snapshots keep their exact call site.
    ///
    /// This only clears the formatter's *own* gate. `if_supports_color` then
    /// asks `supports-color` about the real stdout, which under a test runner
    /// is a pipe — so a caller must also wrap the render in
    /// `owo_colors::with_override(true, …)` to get any escapes out.
    #[cfg(test)]
    pub(crate) fn capturing_colored(format: OutputFormat) -> (Self, Capture) {
        Self::capturing_inner(format, true)
    }

    /// This formatter with both sinks swapped for buffers, keeping the format
    /// and colour [`OutputFormatter::new`] resolved — so a test can check that
    /// resolution by the bytes it produces.
    #[cfg(test)]
    pub(crate) fn into_capturing(self) -> (Self, Capture) {
        let (mut captured, capture) = Self::capturing_inner(self.format, self.use_color);
        captured.silent = self.silent;
        (captured, capture)
    }

    #[cfg(test)]
    fn capturing_inner(format: OutputFormat, use_color: bool) -> (Self, Capture) {
        let out = Arc::new(Mutex::new(String::new()));
        let err = Arc::new(Mutex::new(String::new()));
        let formatter = Self {
            format,
            use_color,
            on_terminal: false,
            out: Sink::Capture(Arc::clone(&out)),
            err: Sink::Capture(Arc::clone(&err)),
            silent: false,
        };
        (formatter, Capture { out, err })
    }

    /// Whether this render should be styled.
    ///
    /// `use_color` alone is not the answer: it is computed once in
    /// [`OutputFormatter::new`] and excludes only Json, so a renderer that
    /// consults it from a shared Pretty/Plain code path would style Plain
    /// output on a terminal — which `print_project_list` did.
    fn styled(&self) -> bool {
        self.use_color && matches!(self.format, OutputFormat::Pretty)
    }

    /// Write a line to the stdout sink. Use the [`outln!`] macro, not this.
    ///
    /// Exists so the macros can expand outside this module without `out` and
    /// `err` becoming crate-visible fields.
    /// A [`silent`](Self::silent) formatter drops the write. Enforcing it here
    /// rather than only at each `print_*` entry point is what makes the
    /// guarantee total: every byte of stdout in this crate goes through this
    /// method (the `formatter-output` CI job exists to keep that true), so a
    /// renderer added later is covered without remembering to guard it. The
    /// per-method early returns upstream remain valid and simply short-circuit
    /// sooner.
    pub(crate) fn write_line(&self, args: std::fmt::Arguments<'_>) {
        if self.silent {
            return;
        }
        if self.is_json() && self.on_terminal {
            self.out
                .line(format_args!("{}", json_for_terminal(&args.to_string())));
        } else if self.is_json() {
            // A machine reads this; its strings are JSON-escaped.
            self.out.line(args);
        } else {
            self.out.line(format_args!("{}", self.safe(args)));
        }
    }

    /// Write to the stdout sink with no trailing newline. See [`outraw!`].
    ///
    /// Suppressed for a silent formatter, as [`Self::write_line`] is.
    pub(crate) fn write_raw(&self, args: std::fmt::Arguments<'_>) {
        if self.silent {
            return;
        }
        if self.is_json() && self.on_terminal {
            self.out
                .raw(format_args!("{}", json_for_terminal(&args.to_string())));
        } else if self.is_json() {
            self.out.raw(args);
        } else {
            self.out.raw(format_args!("{}", self.safe(args)));
        }
    }

    fn safe(&self, args: std::fmt::Arguments<'_>) -> String {
        terminal_safe(args.to_string(), self.styled())
    }

    /// Print a stored file byte for byte (`get --raw`), so that a redirected
    /// copy is the file. On a terminal its escapes are neutralized.
    pub(crate) fn print_file_verbatim(&self, content: &str) {
        if self.silent {
            return;
        }
        if io::stdout().is_terminal() {
            self.out.raw(format_args!("{}", clean_text(content)));
        } else {
            self.out.raw(format_args!("{content}"));
        }
    }

    /// Write a line to the stderr sink. See [`errln!`].
    pub(crate) fn write_err_line(&self, args: std::fmt::Arguments<'_>) {
        self.err.line(format_args!("{}", self.safe(args)));
    }

    /// Write to the stderr sink with no trailing newline. See [`errraw!`].
    pub(crate) fn write_err_raw(&self, args: std::fmt::Arguments<'_>) {
        self.err.raw(format_args!("{}", self.safe(args)));
    }

    /// Whether output is JSON (machine-consumed; never prompt interactively).
    ///
    /// Command handlers use this to suppress or redirect human-oriented
    /// `println!` chatter that would otherwise corrupt the JSON document on
    /// stdout (finding #7): when this is true, a handler must emit exactly one
    /// JSON value on stdout (sending any human text to stderr).
    pub fn is_json(&self) -> bool {
        matches!(self.format, OutputFormat::Json)
    }

    /// Print a generic message.
    pub fn print_message(&self, message: &str) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::json!({ "message": message }));
            }
            OutputFormat::Pretty | OutputFormat::Plain => {
                outln!(self, "{}", message);
            }
        }
    }

    /// Print a success message (with green color in pretty mode).
    pub fn print_success(&self, message: &str) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(
                    self,
                    "{}",
                    serde_json::json!({ "success": true, "message": message })
                );
            }
            OutputFormat::Pretty => {
                if self.styled() {
                    outln!(
                        self,
                        "{} {}",
                        "✓".if_supports_color(Stream::Stdout, |text| text.green()),
                        message.if_supports_color(Stream::Stdout, |text| text.green())
                    );
                } else {
                    outln!(self, "✓ {}", message);
                }
            }
            OutputFormat::Plain => {
                outln!(self, "{}", message);
            }
        }
    }

    /// Print an error message (with red color in pretty mode).
    pub fn print_error(&self, message: &str) {
        match self.format {
            OutputFormat::Json => {
                errln!(self, "{}", serde_json::json!({ "error": message }));
            }
            OutputFormat::Pretty => {
                if self.styled() {
                    errln!(
                        self,
                        "{} {}",
                        "✗".if_supports_color(Stream::Stderr, |text| text.red()),
                        message.if_supports_color(Stream::Stderr, |text| text.red())
                    );
                } else {
                    errln!(self, "✗ {}", message);
                }
            }
            OutputFormat::Plain => {
                errln!(self, "Error: {}", message);
            }
        }
    }

    /// Print a hint/suggestion message (with blue color in pretty mode).
    pub fn print_hint(&self, message: &str) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Pretty => {
                if self.styled() {
                    outln!(
                        self,
                        "  {} {}",
                        "ℹ".if_supports_color(Stream::Stdout, |text| text.blue()),
                        message.if_supports_color(Stream::Stdout, |text| text.blue())
                    );
                } else {
                    outln!(self, "  ℹ {}", message);
                }
            }
            OutputFormat::Plain => {
                outln!(self, "  Hint: {}", message);
            }
            OutputFormat::Json => {} // hints are embedded in structured output
        }
    }

    /// Print full environment doctor results organized by section.
    pub fn print_environment_doctor(&self, result: &engramdb::ops::EnvironmentDoctorResult) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(result).unwrap());
            }
            OutputFormat::Pretty | OutputFormat::Plain => {
                let header = "EngramDB Environment Check";
                if self.styled() {
                    outln!(
                        self,
                        "\n{}",
                        header.if_supports_color(Stream::Stdout, |text| text.bold())
                    );
                } else {
                    outln!(self, "\n{}", header);
                }

                for section in &result.sections {
                    outln!(self);
                    if self.styled() {
                        outln!(
                            self,
                            "{}",
                            section
                                .name
                                .if_supports_color(Stream::Stdout, |text| text.bold())
                        );
                    } else {
                        outln!(self, "{}", section.name);
                    }

                    for check in &section.checks {
                        use engramdb::ops::CheckStatus;

                        let (icon, style) = match check.status {
                            Some(CheckStatus::Info) => ("○", "info"),
                            Some(CheckStatus::Warn) => ("⚠", "warn"),
                            Some(CheckStatus::Pass) => ("✓", "pass"),
                            Some(CheckStatus::Fail) => ("✗", "fail"),
                            None if check.passed => ("✓", "pass"),
                            None => ("✗", "fail"),
                        };

                        if self.styled() {
                            let colored_icon = match style {
                                "info" => icon
                                    .if_supports_color(Stream::Stdout, |t| t.dimmed())
                                    .to_string(),
                                "warn" => icon
                                    .if_supports_color(Stream::Stdout, |t| t.yellow())
                                    .to_string(),
                                "pass" => icon
                                    .if_supports_color(Stream::Stdout, |t| t.green())
                                    .to_string(),
                                _ => icon
                                    .if_supports_color(Stream::Stdout, |t| t.red())
                                    .to_string(),
                            };
                            if style == "info" {
                                outln!(
                                    self,
                                    "  {} {}: {}",
                                    colored_icon,
                                    check.name.if_supports_color(Stream::Stdout, |t| t.dimmed()),
                                    check
                                        .message
                                        .if_supports_color(Stream::Stdout, |t| t.dimmed()),
                                );
                            } else if style == "warn" {
                                outln!(
                                    self,
                                    "  {} {}: {}",
                                    colored_icon,
                                    check.name.if_supports_color(Stream::Stdout, |t| t.yellow()),
                                    check.message,
                                );
                            } else {
                                outln!(
                                    self,
                                    "  {} {}: {}",
                                    colored_icon,
                                    check.name,
                                    check.message
                                );
                            }
                        } else {
                            outln!(self, "  {} {}: {}", icon, check.name, check.message);
                        }
                        for detail in &check.details {
                            if self.styled() {
                                outln!(
                                    self,
                                    "      {}",
                                    detail.if_supports_color(Stream::Stdout, |text| text.dimmed())
                                );
                            } else {
                                outln!(self, "      {}", detail);
                            }
                        }
                        if let Some(ref suggestion) = check.suggestion {
                            self.print_hint(suggestion);
                        }
                    }

                    for subsection in &section.subsections {
                        if self.styled() {
                            outln!(
                                self,
                                "  {}",
                                subsection
                                    .name
                                    .if_supports_color(Stream::Stdout, |text| text.dimmed())
                            );
                        } else {
                            outln!(self, "  {}", subsection.name);
                        }
                        for check in &subsection.checks {
                            use engramdb::ops::CheckStatus;

                            let (icon, style) = match check.status {
                                Some(CheckStatus::Info) => ("○", "info"),
                                Some(CheckStatus::Warn) => ("⚠", "warn"),
                                Some(CheckStatus::Pass) => ("✓", "pass"),
                                Some(CheckStatus::Fail) => ("✗", "fail"),
                                None if check.passed => ("✓", "pass"),
                                None => ("✗", "fail"),
                            };

                            if self.styled() {
                                let colored_icon = match style {
                                    "info" => icon
                                        .if_supports_color(Stream::Stdout, |t| t.dimmed())
                                        .to_string(),
                                    "warn" => icon
                                        .if_supports_color(Stream::Stdout, |t| t.yellow())
                                        .to_string(),
                                    "pass" => icon
                                        .if_supports_color(Stream::Stdout, |t| t.green())
                                        .to_string(),
                                    _ => icon
                                        .if_supports_color(Stream::Stdout, |t| t.red())
                                        .to_string(),
                                };
                                if style == "info" {
                                    outln!(
                                        self,
                                        "    {} {}: {}",
                                        colored_icon,
                                        check
                                            .name
                                            .if_supports_color(Stream::Stdout, |t| t.dimmed()),
                                        check
                                            .message
                                            .if_supports_color(Stream::Stdout, |t| t.dimmed()),
                                    );
                                } else if style == "warn" {
                                    outln!(
                                        self,
                                        "    {} {}: {}",
                                        colored_icon,
                                        check
                                            .name
                                            .if_supports_color(Stream::Stdout, |t| t.yellow()),
                                        check.message,
                                    );
                                } else {
                                    outln!(
                                        self,
                                        "    {} {}: {}",
                                        colored_icon,
                                        check.name,
                                        check.message
                                    );
                                }
                            } else {
                                outln!(self, "    {} {}: {}", icon, check.name, check.message);
                            }
                            for detail in &check.details {
                                if self.styled() {
                                    outln!(
                                        self,
                                        "        {}",
                                        detail.if_supports_color(Stream::Stdout, |text| {
                                            text.dimmed()
                                        })
                                    );
                                } else {
                                    outln!(self, "        {}", detail);
                                }
                            }
                            if let Some(ref suggestion) = check.suggestion {
                                self.print_hint(suggestion);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Print a warning message (with yellow color in pretty mode).
    pub fn print_warning(&self, message: &str) {
        match self.format {
            OutputFormat::Json => {
                errln!(self, "{}", serde_json::json!({ "warning": message }));
            }
            OutputFormat::Pretty => {
                if self.styled() {
                    errln!(
                        self,
                        "{} {}",
                        "⚠".if_supports_color(Stream::Stderr, |text| text.yellow()),
                        message.if_supports_color(Stream::Stderr, |text| text.yellow())
                    );
                } else {
                    errln!(self, "Warning: {}", message);
                }
            }
            OutputFormat::Plain => {
                errln!(self, "Warning: {}", message);
            }
        }
    }

    /// Print a single memory in the configured format.
    pub fn print_memory(&self, memory: &Memory) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(memory).unwrap());
            }
            OutputFormat::Pretty => {
                self.print_memory_pretty(memory);
            }
            OutputFormat::Plain => {
                self.print_memory_plain(memory);
            }
        }
    }

    /// Print a memory with full details without truncation.
    pub fn print_memory_full(&self, memory: &Memory) {
        if self.silent {
            return;
        }
        // For now, this is identical to print_memory
        // In the future, print_memory might add truncation logic
        self.print_memory(memory);
    }

    fn print_memory_pretty(&self, memory: &Memory) {
        let id_display = if self.styled() {
            memory
                .id
                .if_supports_color(Stream::Stdout, |text| text.cyan())
                .to_string()
        } else {
            memory.id.clone()
        };

        let type_display = if self.styled() {
            format!("{:?}", memory.type_)
                .if_supports_color(Stream::Stdout, |text| text.yellow())
                .to_string()
        } else {
            format!("{:?}", memory.type_)
        };

        outln!(self, "ID: {}", id_display);
        outln!(
            self,
            "Type: {}{}",
            type_display,
            epistemic_tags(
                memory.type_,
                memory.epistemic,
                memory.invalidated_at,
                chrono::Utc::now()
            )
        );
        outln!(self, "Summary: {}", clean(&memory.summary));
        outln!(self, "Content: {}", clean_text(&memory.content));

        if let Some(ref details) = memory.details {
            outln!(self, "Details: {}", clean_text(details));
        }

        if !memory.physical.is_empty() {
            outln!(self, "Physical: {}", clean_list(&memory.physical));
        }

        if !memory.logical.is_empty() {
            outln!(self, "Logical: {}", clean_list(&memory.logical));
        }

        if !memory.tags.is_empty() {
            outln!(self, "Tags: {}", clean_list(&memory.tags));
        }

        outln!(self, "Criticality: {:.2}", memory.criticality);
        outln!(self, "Confidence: {:.2}", memory.confidence);
        outln!(self, "Status: {:?}", memory.status);
        outln!(self, "Visibility: {:?}", memory.visibility);
        print_validity_lines(self, memory);
        outln!(
            self,
            "Created: {}",
            memory.created_at.format("%Y-%m-%d %H:%M:%S")
        );
        outln!(
            self,
            "Updated: {}",
            memory.updated_at.format("%Y-%m-%d %H:%M:%S")
        );
    }

    fn print_memory_plain(&self, memory: &Memory) {
        outln!(self, "ID: {}", memory.id);
        outln!(
            self,
            "Type: {:?}{}",
            memory.type_,
            epistemic_tags(
                memory.type_,
                memory.epistemic,
                memory.invalidated_at,
                chrono::Utc::now()
            )
        );
        outln!(self, "Summary: {}", clean(&memory.summary));
        outln!(self, "Content: {}", clean_text(&memory.content));

        if let Some(ref details) = memory.details {
            outln!(self, "Details: {}", clean_text(details));
        }

        if !memory.physical.is_empty() {
            outln!(self, "Physical: {}", clean_list(&memory.physical));
        }

        if !memory.logical.is_empty() {
            outln!(self, "Logical: {}", clean_list(&memory.logical));
        }

        if !memory.tags.is_empty() {
            outln!(self, "Tags: {}", clean_list(&memory.tags));
        }

        outln!(self, "Criticality: {:.2}", memory.criticality);
        outln!(self, "Confidence: {:.2}", memory.confidence);
        outln!(self, "Status: {:?}", memory.status);
        outln!(self, "Visibility: {:?}", memory.visibility);
        print_validity_lines(self, memory);
    }

    /// Print search results in the configured format.
    pub fn print_search_results(&self, results: &[ScoredMemory]) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                let json_output = results
                    .iter()
                    .map(|sm| {
                        serde_json::json!({
                            "memory": sm.memory,
                            "score": sm.score,
                        })
                    })
                    .collect::<Vec<_>>();
                outln!(
                    self,
                    "{}",
                    serde_json::to_string_pretty(&json_output).unwrap()
                );
            }
            OutputFormat::Pretty => {
                self.print_search_results_pretty(results);
            }
            OutputFormat::Plain => {
                self.print_search_results_plain(results);
            }
        }
    }

    fn print_search_results_pretty(&self, results: &[ScoredMemory]) {
        if results.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        outln!(self, "Found {} memories:\n", results.len());

        for sm in results {
            let id_short = short_id(&sm.memory.id);
            let score_str = format!("[{:.2}]", sm.score);
            let type_str = format!("{:?}", sm.memory.type_);

            if self.styled() {
                outln!(
                    self,
                    "  {} {} {}  {}",
                    score_str.if_supports_color(Stream::Stdout, |text| text.green()),
                    id_short.if_supports_color(Stream::Stdout, |text| text.cyan()),
                    type_str.if_supports_color(Stream::Stdout, |text| text.yellow()),
                    clean(&sm.memory.summary)
                );
            } else {
                outln!(
                    self,
                    "  {} {} {}  {}",
                    score_str,
                    id_short,
                    type_str,
                    clean(&sm.memory.summary)
                );
            }
        }
    }

    fn print_search_results_plain(&self, results: &[ScoredMemory]) {
        if results.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        outln!(self, "Found {} memories:\n", results.len());

        for sm in results {
            let id_short = short_id(&sm.memory.id);
            let score_str = format!("[{:.2}]", sm.score);
            let type_str = format!("{:?}", sm.memory.type_);
            outln!(
                self,
                "  {} {} {}  {}",
                score_str,
                id_short,
                type_str,
                clean(&sm.memory.summary)
            );
        }
    }

    /// Print retrieval results in the configured format.
    pub fn print_retrieval_result(&self, result: &RetrievalResult, show_scores: bool) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                let json_output = serde_json::json!({
                    "memories": result.memories.iter().map(|sm| {
                        let mut obj = serde_json::json!({
                            "memory": sm.memory,
                            "score": sm.score,
                        });
                        // Parity with MCP query output: expose the component
                        // breakdown (incl. situation_multiplier) when scores
                        // were requested, so profile tuning is observable
                        // from the CLI too.
                        if show_scores {
                            obj["breakdown"] = serde_json::json!(sm.score_breakdown);
                        }
                        // Rank mode's fallback: a weak match returned because
                        // nothing cleared the relevance threshold.
                        if sm.score_breakdown.below_threshold {
                            obj["below_threshold"] = serde_json::Value::Bool(true);
                        }
                        // Link expansion: shown with or without scores, since
                        // it says why the result is there at all.
                        if let Some(via) = &sm.score_breakdown.via {
                            obj["via"] = serde_json::json!(via);
                        }
                        obj
                    }).collect::<Vec<_>>(),
                    "total": result.total,
                });
                let mut json_output = json_output;
                if result.dropped_below_threshold > 0 {
                    json_output["dropped_below_threshold"] =
                        serde_json::json!(result.dropped_below_threshold);
                }
                outln!(
                    self,
                    "{}",
                    serde_json::to_string_pretty(&json_output).unwrap()
                );
            }
            OutputFormat::Pretty => {
                self.print_retrieval_result_pretty(result, show_scores);
            }
            OutputFormat::Plain => {
                self.print_retrieval_result_plain(result, show_scores);
            }
        }
    }

    fn print_retrieval_result_pretty(&self, result: &RetrievalResult, show_scores: bool) {
        if result.memories.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        outln!(
            self,
            "Found {} memories (out of {} total):\n",
            result.memories.len(),
            result.total
        );

        let now = chrono::Utc::now();
        for sm in &result.memories {
            let id_short = short_id(&sm.memory.id);
            let type_str = format!("{:?}", sm.memory.type_);
            let tags = epistemic_tags(
                sm.memory.type_,
                sm.memory.epistemic,
                sm.memory.invalidated_at,
                now,
            );

            if show_scores {
                let score_str = format!("[{:.2}]", sm.score);
                if self.styled() {
                    outln!(
                        self,
                        "  {} {} {}{}  {}",
                        score_str.if_supports_color(Stream::Stdout, |text| text.green()),
                        id_short.if_supports_color(Stream::Stdout, |text| text.cyan()),
                        type_str.if_supports_color(Stream::Stdout, |text| text.yellow()),
                        tags,
                        clean(&sm.memory.summary)
                    );
                } else {
                    outln!(
                        self,
                        "  {} {} {}{}  {}",
                        score_str,
                        id_short,
                        type_str,
                        tags,
                        clean(&sm.memory.summary)
                    );
                }
            } else if self.styled() {
                outln!(
                    self,
                    "  {} {}{}  {}",
                    id_short.if_supports_color(Stream::Stdout, |text| text.cyan()),
                    type_str.if_supports_color(Stream::Stdout, |text| text.yellow()),
                    tags,
                    clean(&sm.memory.summary)
                );
            } else {
                outln!(
                    self,
                    "  {} {}{}  {}",
                    id_short,
                    type_str,
                    tags,
                    clean(&sm.memory.summary)
                );
            }
            for line in retrieval_annotations(&sm.score_breakdown, show_scores) {
                outln!(self, "      {}", line);
            }
        }
    }

    fn print_retrieval_result_plain(&self, result: &RetrievalResult, show_scores: bool) {
        if result.memories.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        outln!(
            self,
            "Found {} memories (out of {} total):\n",
            result.memories.len(),
            result.total
        );

        let now = chrono::Utc::now();
        for sm in &result.memories {
            let id_short = short_id(&sm.memory.id);
            let type_str = format!("{:?}", sm.memory.type_);
            let tags = epistemic_tags(
                sm.memory.type_,
                sm.memory.epistemic,
                sm.memory.invalidated_at,
                now,
            );

            if show_scores {
                let score_str = format!("[{:.2}]", sm.score);
                outln!(
                    self,
                    "  {} {} {}{}  {}",
                    score_str,
                    id_short,
                    type_str,
                    tags,
                    clean(&sm.memory.summary)
                );
            } else {
                outln!(
                    self,
                    "  {} {}{}  {}",
                    id_short,
                    type_str,
                    tags,
                    clean(&sm.memory.summary)
                );
            }
            for line in retrieval_annotations(&sm.score_breakdown, show_scores) {
                outln!(self, "      {}", line);
            }
        }
    }

    /// Print a list of memory index entries in the configured format.
    pub fn print_memory_list(&self, entries: &[IndexFilterable], verbose: bool) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(entries).unwrap());
            }
            OutputFormat::Pretty => {
                self.print_list_pretty(entries, verbose);
            }
            OutputFormat::Plain => {
                self.print_list_plain(entries, verbose);
            }
        }
    }

    fn print_list_pretty(&self, entries: &[IndexFilterable], verbose: bool) {
        if entries.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        for entry in entries {
            let id_short = short_id(&entry.id);
            let id_display = if self.styled() {
                id_short
                    .if_supports_color(Stream::Stdout, |text| text.cyan())
                    .to_string()
            } else {
                id_short.to_string()
            };

            let type_display = if self.styled() {
                format!("{:?}", entry.type_)
                    .if_supports_color(Stream::Stdout, |text| text.yellow())
                    .to_string()
            } else {
                format!("{:?}", entry.type_)
            };

            outln!(
                self,
                "{} {}{} {}",
                id_display,
                type_display,
                epistemic_tags(
                    entry.type_,
                    entry.epistemic,
                    entry.invalidated_at,
                    chrono::Utc::now()
                ),
                clean(&entry.summary)
            );

            if verbose {
                outln!(
                    self,
                    "    Criticality: {:.2}  Status: {:?}  Visibility: {:?}",
                    entry.criticality,
                    entry.status,
                    entry.visibility
                );
                if !entry.tags.is_empty() {
                    outln!(self, "    Tags: {}", clean_list(&entry.tags));
                }
            }
        }
    }

    fn print_list_plain(&self, entries: &[IndexFilterable], verbose: bool) {
        if entries.is_empty() {
            outln!(self, "No memories found.");
            return;
        }

        for entry in entries {
            let id_short = short_id(&entry.id);
            outln!(
                self,
                "{} {:?}{} {}",
                id_short,
                entry.type_,
                epistemic_tags(
                    entry.type_,
                    entry.epistemic,
                    entry.invalidated_at,
                    chrono::Utc::now()
                ),
                clean(&entry.summary)
            );

            if verbose {
                outln!(
                    self,
                    "    Criticality: {:.2}  Status: {:?}  Visibility: {:?}",
                    entry.criticality,
                    entry.status,
                    entry.visibility
                );
                if !entry.tags.is_empty() {
                    outln!(self, "    Tags: {}", clean_list(&entry.tags));
                }
            }
        }
    }

    /// Print statistics in the configured format.
    pub fn print_stats(&self, stats: &Stats) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(stats).unwrap());
            }
            OutputFormat::Pretty => {
                self.print_stats_pretty(stats);
            }
            OutputFormat::Plain => {
                self.print_stats_plain(stats);
            }
        }
    }

    fn print_stats_pretty(&self, stats: &Stats) {
        outln!(self, "Total Memories: {}", stats.total);
        outln!(self, "\nBy Type:");
        for (type_, count) in &stats.by_type {
            outln!(self, "  {:?}: {}", type_, count);
        }
        outln!(self, "\nBy Status:");
        for (status, count) in &stats.by_status {
            outln!(self, "  {:?}: {}", status, count);
        }
        if !stats.by_scope.is_empty() {
            outln!(self, "\nBy Scope:");
            for (scope, count) in &stats.by_scope {
                outln!(self, "  {}: {}", scope, count);
            }
        }
        outln!(self, "\nExpired: {}", stats.expired);
        if let Some(oldest) = stats.oldest {
            outln!(self, "Oldest: {}", oldest.format("%Y-%m-%d"));
        }
        if let Some(newest) = stats.newest {
            outln!(self, "Newest: {}", newest.format("%Y-%m-%d"));
        }
        outln!(self, "\nAverage Criticality: {:.2}", stats.avg_criticality);

        if let Some(rt) = &stats.runtime {
            print_runtime_pretty(self, rt);
        }
        if let Some(hooks) = &stats.hooks {
            print_hooks_pretty(self, hooks);
        }
        if let Some(top) = &stats.top_used {
            print_top_used_pretty(self, top);
        }
    }

    fn print_stats_plain(&self, stats: &Stats) {
        outln!(self, "Total: {}", stats.total);
        for (type_, count) in &stats.by_type {
            outln!(self, "{:?}: {}", type_, count);
        }
        if let Some(rt) = &stats.runtime {
            outln!(self, "Calls: {}", rt.view.usage.total_calls);
            if rt.view.queries.total > 0 {
                outln!(self, "Hit rate: {:.3}", rt.view.queries.hit_rate);
            }
        }
        if let Some(hooks) = &stats.hooks {
            for (hook, t) in &hooks.by_hook {
                outln!(
                    self,
                    "Hook {}: calls={} errors={} p50={:.1} p99={:.1}",
                    hook,
                    t.calls,
                    t.errors,
                    t.p50,
                    t.p99
                );
                for (path, p) in &t.by_path {
                    outln!(
                        self,
                        "Hook {} {}: calls={} errors={} p50={:.1} p99={:.1}",
                        hook,
                        path,
                        p.calls,
                        p.errors,
                        p.p50,
                        p.p99
                    );
                }
            }
        }
        if let Some(top) = &stats.top_used {
            for (i, m) in top.memories.iter().enumerate() {
                let c = &m.counts;
                outln!(
                    self,
                    "Top {} {}: fetched={} injected={} injected_sessions={} returned={} returned_sessions={}",
                    i + 1,
                    m.memory_id,
                    c.fetched,
                    c.injected,
                    c.injected_sessions,
                    c.returned,
                    c.returned_sessions
                );
            }
        }
    }

    /// Print one memory's usage (`stats --memory`) in the configured format.
    pub fn print_memory_usage(&self, report: &engramdb::ops::MemoryUsageReport) {
        if self.silent {
            return;
        }
        let c = &report.counts;
        let active: Vec<&engramdb::ops::usage::DailyUsage> = report
            .daily
            .iter()
            .filter(|d| d.returned + d.injected + d.fetched + d.writes > 0)
            .collect();
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(report).unwrap());
            }
            OutputFormat::Plain => {
                outln!(
                    self,
                    "memory={} store={} returned={} returned_sessions={} injected={} injected_sessions={} fetched={} updated={} challenged={}",
                    report.memory_id,
                    report.store_id,
                    c.returned,
                    c.returned_sessions,
                    c.injected,
                    c.injected_sessions,
                    c.fetched,
                    c.updated,
                    c.challenged
                );
                for d in active {
                    outln!(
                        self,
                        "day={} returned={} injected={} fetched={} writes={}",
                        d.day,
                        d.returned,
                        d.injected,
                        d.fetched,
                        d.writes
                    );
                }
            }
            OutputFormat::Pretty => {
                outln!(self, "Usage of {}", report.memory_id);
                outln!(self, "  {}", report.summary);
                outln!(self, "  Store: {}", report.store_id);
                outln!(
                    self,
                    "\nRead signals (each counted on its own, never summed):"
                );
                outln!(
                    self,
                    "  returned by a query:  {}{}",
                    with_sessions(c.returned, c.returned_sessions),
                    last_at(c.last_returned_at)
                );
                outln!(
                    self,
                    "  injected by a hook:   {}{}",
                    with_sessions(c.injected, c.injected_sessions),
                    last_at(c.last_injected_at)
                );
                outln!(
                    self,
                    "  fetched by id:        {}{}",
                    c.fetched,
                    last_at(c.last_fetched_at)
                );
                outln!(
                    self,
                    "\nWrites: {} {}, {} {}{}",
                    c.updated,
                    if c.updated == 1 { "update" } else { "updates" },
                    c.challenged,
                    if c.challenged == 1 {
                        "challenge"
                    } else {
                        "challenges"
                    },
                    last_at(c.last_written_at)
                );
                outln!(self, "\nLast {} days:", report.daily.len());
                if active.is_empty() {
                    outln!(self, "  (no activity)");
                }
                for d in active {
                    outln!(
                        self,
                        "  {}  returned {}, injected {}, fetched {}, writes {}",
                        d.day,
                        d.returned,
                        d.injected,
                        d.fetched,
                        d.writes
                    );
                }
            }
        }
    }

    /// Print a memory and, when it has any, its edges (`get`).
    ///
    /// In the text formats, with no edges (shown or hidden) this is
    /// byte-identical to [`print_memory`](Self::print_memory). Json always
    /// adds an `edges` key beside the memory's own `links` (the outbound list
    /// as stored), carrying both directions with their far ends checked.
    pub fn print_memory_with_links(&self, memory: &Memory, view: Option<&LinksView>) {
        if self.silent {
            return;
        }
        // Json always carries `edges` when the edges were read (empty lists
        // when there are none), like the MCP `get`; the text formats add a
        // section only when there is something to show.
        if let (OutputFormat::Json, Some(view)) = (self.format, view) {
            let mut value = serde_json::to_value(memory).unwrap();
            value["edges"] = serde_json::to_value(view).unwrap();
            outln!(self, "{}", serde_json::to_string_pretty(&value).unwrap());
            return;
        }
        let Some(view) = view.filter(|v| links_view_nonempty(v)) else {
            return self.print_memory(memory);
        };
        match self.format {
            OutputFormat::Json => unreachable!("handled above"),
            OutputFormat::Pretty => {
                self.print_memory_pretty(memory);
                outln!(self, "Links:");
                self.print_edge_lines(view);
            }
            OutputFormat::Plain => {
                self.print_memory_plain(memory);
                self.print_edge_lines(view);
            }
        }
    }

    /// Print one memory's edges, both directions (`links <id>`).
    ///
    /// Colourless in every format, like the usage view: the edges are a
    /// table to read, and the kind is already spelled out.
    pub fn print_links(&self, view: &LinksView) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(view).unwrap());
            }
            OutputFormat::Plain => {
                outln!(
                    self,
                    "memory={} outbound={} inbound={} hidden={}",
                    view.id,
                    view.outbound.len(),
                    view.inbound.len(),
                    view.hidden
                );
                self.print_edge_lines(view);
            }
            OutputFormat::Pretty => {
                outln!(self, "Links of {}", view.id);
                if view.outbound.is_empty() && view.inbound.is_empty() {
                    outln!(self, "  (no edges)");
                }
                self.print_edge_lines(view);
            }
        }
    }

    /// The edge rows shared by [`print_links`](Self::print_links) and
    /// [`print_memory_with_links`](Self::print_memory_with_links).
    fn print_edge_lines(&self, view: &LinksView) {
        let plain = matches!(self.format, OutputFormat::Plain);
        for (label, edges) in [("Outbound", &view.outbound), ("Inbound", &view.inbound)] {
            if edges.is_empty() {
                continue;
            }
            if !plain {
                outln!(self, "  {} ({}):", label, edges.len());
            }
            for e in edges.iter() {
                if plain {
                    outln!(self, "{}", edge_plain_line(e));
                } else {
                    outln!(self, "    {}", edge_pretty_line(e));
                    if let Some(note) = &e.note {
                        outln!(self, "      note: {}", sanitize_one_line(note));
                    }
                }
            }
        }
        if view.hidden > 0 {
            if plain {
                outln!(self, "hidden={}", view.hidden);
            } else {
                outln!(
                    self,
                    "  ({} more hidden: dangling, invalidated or rejected; `engramdb links <id> --all` shows them)",
                    view.hidden
                );
            }
        }
    }

    /// Report a `link` (or a status change made through it).
    pub fn print_link_result(&self, result: &engramdb::ops::links::LinkResult) {
        if self.silent {
            return;
        }
        if self.is_json() {
            outln!(self, "{}", serde_json::to_string_pretty(result).unwrap());
            return;
        }
        let verb = if result.created {
            "Linked"
        } else {
            "Updated edge"
        };
        let store = result
            .dst_store
            .as_deref()
            .map(|s| format!(" @{}", clean(s)))
            .unwrap_or_default();
        self.print_success(&format!(
            "{verb} {} {} {}{store} ({})",
            short_id(&result.src_id),
            clean(result.kind.as_str()),
            clean(short_id(&result.dst_id)),
            clean(result.status.as_str())
        ));
        if let Some(note) = &result.stored_note {
            self.print_hint(note);
        }
        match result.target_state {
            EdgeState::Live => {}
            EdgeState::Invalidated => {
                self.print_hint("the target is invalidated; the edge is hidden by default")
            }
            EdgeState::Dangling => self.print_hint("the target does not exist (dangling edge)"),
            EdgeState::Unknown => self.print_hint(
                "the target's store could not be opened here; the edge is recorded unchecked",
            ),
        }
    }

    /// Report a reviewer's verdict on a `contradicts` edge.
    pub fn print_contradiction_outcome(
        &self,
        outcome: &engramdb::ops::links::ContradictionOutcome,
    ) {
        if self.silent {
            return;
        }
        if self.is_json() {
            outln!(self, "{}", serde_json::to_string_pretty(outcome).unwrap());
            return;
        }
        match (&outcome.winner, &outcome.loser) {
            (Some(w), Some(l)) => self.print_success(&format!(
                "Resolved contradiction: {} supersedes {} ({} is now invalidated)",
                short_id(w),
                short_id(l),
                short_id(l)
            )),
            _ => self.print_success(&format!(
                "Contradiction between {} and {}: {}",
                short_id(&outcome.a),
                short_id(&outcome.b),
                outcome.outcome
            )),
        }
    }

    /// Report an `unlink`.
    pub fn print_unlink_result(&self, result: &engramdb::ops::links::UnlinkResult) {
        if self.silent {
            return;
        }
        if self.is_json() {
            outln!(self, "{}", serde_json::to_string_pretty(result).unwrap());
            return;
        }
        self.print_success(&format!(
            "Unlinked {} {} {}{}",
            short_id(&result.src_id),
            result.kind,
            short_id(&result.dst_id),
            if result.reopened {
                " (target's validity window reopened)"
            } else {
                ""
            }
        ));
    }

    /// Print project info in the configured format.
    pub fn print_project_info(&self, info: &ProjectInfoOutput) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(info).unwrap());
            }
            OutputFormat::Pretty => {
                let id_display = if self.styled() {
                    info.project_id
                        .as_str()
                        .if_supports_color(Stream::Stdout, |text| text.cyan())
                        .to_string()
                } else {
                    info.project_id.clone()
                };
                outln!(self, "Project: {}", clean(&info.project_name));
                outln!(self, "ID: {}", id_display);
                if let Some(parent) = info.parent_project_id.as_deref() {
                    let parent_display = if self.styled() {
                        parent
                            .if_supports_color(Stream::Stdout, |text| text.cyan())
                            .to_string()
                    } else {
                        parent.to_string()
                    };
                    outln!(self, "Parent: {}", parent_display);
                }
                outln!(self, "Path: {}", info.project_path);
                outln!(self, "Memories: {}", info.memory_count);
                if !info.logical_scopes.is_empty() {
                    outln!(self, "Scopes: {}", clean_list(&info.logical_scopes));
                }
                outln!(
                    self,
                    "Created: {}",
                    info.created_at.format("%Y-%m-%d %H:%M:%S")
                );
            }
            OutputFormat::Plain => {
                outln!(self, "Project: {}", clean(&info.project_name));
                outln!(self, "ID: {}", info.project_id);
                if let Some(parent) = info.parent_project_id.as_deref() {
                    outln!(self, "Parent: {}", parent);
                }
                outln!(self, "Path: {}", info.project_path);
                outln!(self, "Memories: {}", info.memory_count);
                if !info.logical_scopes.is_empty() {
                    outln!(self, "Scopes: {}", clean_list(&info.logical_scopes));
                }
                outln!(
                    self,
                    "Created: {}",
                    info.created_at.format("%Y-%m-%d %H:%M:%S")
                );
            }
        }
    }

    /// Print a list of projects in the configured format.
    ///
    /// Pretty/Plain render a real tree: worktree sub-projects nest under their
    /// actual parent, grouped under filesystem-directory headers per
    /// `grouping`. JSON stays a flat array (with `parent_project_id`) so
    /// scripts and the MCP surface keep a stable shape regardless of grouping.
    ///
    /// Pretty and Plain deliberately share one layout — the tree is the point
    /// of both — so the only difference is styling, which
    /// [`OutputFormatter::styled`] withholds from Plain.
    pub fn print_project_list(&self, entries: &[ProjectListOutput], grouping: ProjectListGrouping) {
        if self.silent {
            return;
        }
        if let OutputFormat::Json = self.format {
            outln!(self, "{}", serde_json::to_string_pretty(entries).unwrap());
            return;
        }

        if entries.is_empty() {
            outln!(self, "No registered projects.");
            return;
        }

        for line in build_render_model(entries, grouping) {
            outln!(self, "{}", self.render_project_line(&line));
        }
    }

    /// Render one [`RenderLine`] to a styled (Pretty) or plain string.
    fn render_project_line(&self, line: &RenderLine) -> String {
        match line {
            RenderLine::Blank => String::new(),
            RenderLine::Header(dir) => {
                if self.styled() {
                    dir.if_supports_color(Stream::Stdout, |t| t.dimmed())
                        .to_string()
                } else {
                    dir.clone()
                }
            }
            RenderLine::Project {
                project_id,
                depth,
                under_header,
                label,
                exists,
            } => {
                // Header rows indent 2; worktree children add 2 per level and a
                // `↳` marker. Inline/none rows start at column 0.
                let base = if *under_header { 2 } else { 0 };
                let spaces = " ".repeat(base + depth * 2);
                let marker = if *depth > 0 { "↳ " } else { "" };

                let id_short = short_id(project_id);
                let id_display = if self.styled() {
                    id_short
                        .if_supports_color(Stream::Stdout, |t| t.cyan())
                        .to_string()
                } else {
                    id_short.to_string()
                };
                let status = if *exists {
                    "ok".to_string()
                } else if self.styled() {
                    "missing"
                        .if_supports_color(Stream::Stdout, |t| t.red())
                        .to_string()
                } else {
                    "missing".to_string()
                };
                format!("{spaces}{marker}{id_display} {label} ({status})")
            }
        }
    }

    /// Print the list of harvestable sessions.
    ///
    /// `scope_paths` are the project directories that were searched; they are
    /// echoed in the empty case because "no sessions" is ambiguous otherwise —
    /// it could mean the project genuinely has no history, or that the scope
    /// resolved somewhere unexpected.
    pub fn print_harvest_sessions(
        &self,
        sessions: &[HarvestSessionOutput],
        scope_paths: &[std::path::PathBuf],
    ) {
        if let OutputFormat::Json = self.format {
            outln!(
                self,
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "scope": scope_paths,
                    "sessions": sessions,
                }))
                .unwrap()
            );
            return;
        }

        if sessions.is_empty() {
            outln!(self, "No unharvested sessions found. Searched:");
            for path in scope_paths {
                outln!(self, "  {}", path.display());
            }
            // Only live transcripts are listed, so "nothing found" is also
            // what a scope full of sessions Claude Code has already pruned
            // looks like — and those are exactly the ones the archive exists
            // for. Naming the ledger route here is what makes them findable.
            outln!(self, "\nUse --include-harvested to re-review sessions, or --all-projects to widen the search.");
            outln!(self, "This lists live transcripts only. Claude Code prunes its own, so for older sessions try `engramdb harvest ledger list` — an archived one is still readable with `engramdb harvest show`.");
            return;
        }

        for s in sessions {
            let when = s
                .ended_at
                .map(|d| d.format("%Y-%m-%d %H:%M").to_string())
                .unwrap_or_else(|| "unknown".to_string());
            // Every one of these is transcript-derived: bytes another
            // program wrote and third parties fed. This is the only path
            // where they reach a terminal rather than a model.
            let safe_id = sanitize_one_line(&s.session_id);
            let id = short_id(&safe_id);
            // `styled()`, not `use_color`: this body is shared by Pretty and
            // Plain (Json returned above), and `use_color` excludes only Json
            // — so reading it directly puts escapes in `--format plain` on a
            // terminal. `print_project_list` had exactly this bug.
            let id_display = if self.styled() {
                id.if_supports_color(Stream::Stdout, |t| t.cyan())
                    .to_string()
            } else {
                id.to_string()
            };
            let mut line = format!(
                "{id_display}  {when}  {} turn{}",
                s.user_turns,
                if s.user_turns == 1 { "" } else { "s" }
            );
            if let Some(branch) = &s.git_branch {
                let branch = sanitize_one_line(branch);
                line.push_str(&format!("  [{branch}]"));
            }
            if let Some(harness) = &s.harness {
                line.push_str(&format!("  {harness}"));
            }
            if s.already_harvested {
                line.push_str("  (harvested)");
            }
            outln!(self, "{line}");
            if let Some(prompt) = &s.first_prompt {
                // Sanitize *before* the dim wrapper, so our own escapes are
                // the last thing added and an embedded reset cannot escape
                // the styling and run unconstrained.
                let prompt = sanitize_one_line(prompt);
                let preview = if self.styled() {
                    prompt
                        .if_supports_color(Stream::Stdout, |t| t.dimmed())
                        .to_string()
                } else {
                    prompt.to_string()
                };
                outln!(self, "    {preview}");
            }
        }
    }

    /// Print aggregate statistics across all projects.
    pub fn print_aggregate_stats(&self, stats: &AggregateStatsOutput) {
        if self.silent {
            return;
        }
        match self.format {
            OutputFormat::Json => {
                outln!(self, "{}", serde_json::to_string_pretty(stats).unwrap());
            }
            OutputFormat::Pretty => {
                outln!(self, "Total Projects: {}", stats.total_projects);
                outln!(self, "Reachable: {}", stats.reachable_projects);
                outln!(self, "Total Memories: {}", stats.total_memories);
                if !stats.by_type.is_empty() {
                    outln!(self, "\nBy Type:");
                    for (type_, count) in &stats.by_type {
                        outln!(self, "  {:?}: {}", type_, count);
                    }
                }
            }
            OutputFormat::Plain => {
                outln!(self, "Projects: {}", stats.total_projects);
                outln!(self, "Reachable: {}", stats.reachable_projects);
                outln!(self, "Memories: {}", stats.total_memories);
                for (type_, count) in &stats.by_type {
                    outln!(self, "{:?}: {}", type_, count);
                }
            }
        }
    }
}

/// Pretty-print the runtime telemetry overlay below the static stats block.
fn print_runtime_pretty(f: &OutputFormatter, rt: &engramdb::telemetry::RuntimeSnapshot) {
    outln!(
        f,
        "\nRuntime telemetry (since {}, project {}):",
        rt.since.format("%Y-%m-%d %H:%M:%S UTC"),
        rt.project_id
    );
    outln!(f, "  Total calls: {}", rt.view.usage.total_calls);
    if !rt.view.usage.by_tool.is_empty() {
        outln!(f, "  By tool:");
        for (tool, count) in &rt.view.usage.by_tool {
            let errors = rt.view.usage.errors_by_tool.get(tool).copied().unwrap_or(0);
            if errors > 0 {
                outln!(f, "    {}: {} ({} errors)", tool, count, errors);
            } else {
                outln!(f, "    {}: {}", tool, count);
            }
        }
    }
    if rt.view.queries.total > 0 {
        outln!(
            f,
            "  Queries: {} (hits: {}, zero-result: {}, hit rate: {:.3})",
            rt.view.queries.total,
            rt.view.queries.hits,
            rt.view.queries.zero_results,
            rt.view.queries.hit_rate
        );
        if !rt.view.queries.by_quality.is_empty() {
            outraw!(f, "    Quality:");
            for (label, count) in &rt.view.queries.by_quality {
                outraw!(f, " {}={}", label, count);
            }
            outln!(f);
        }
    }
    if !rt.view.timings_ms.tool.is_empty() {
        outln!(f, "  Tool timings (ms):");
        for (tool, t) in &rt.view.timings_ms.tool {
            outln!(
                f,
                "    {}: avg {:.1}, p50 {:.1}, p95 {:.1} (n={})",
                tool,
                t.avg,
                t.p50,
                t.p95,
                t.count
            );
        }
    }
    if !rt.view.timings_ms.stages.is_empty() {
        outln!(f, "  Stage timings (ms):");
        for (stage, t) in &rt.view.timings_ms.stages {
            outln!(
                f,
                "    {}: avg {:.1}, p50 {:.1}, p95 {:.1} (n={})",
                stage,
                t.avg,
                t.p50,
                t.p95,
                t.count
            );
        }
    }
    if let Some(by_project) = &rt.by_project {
        outln!(f, "  By project ({} project(s)):", by_project.len());
        for (pid, view) in by_project {
            outln!(
                f,
                "    {}: {} calls, {} queries (hit rate {:.3})",
                pid,
                view.usage.total_calls,
                view.queries.total,
                view.queries.hit_rate
            );
        }
    }
}

/// `N` or `N in M session(s)`.
fn with_sessions(n: u64, sessions: u64) -> String {
    if sessions == 0 {
        return n.to_string();
    }
    format!(
        "{n} in {sessions} {}",
        if sessions == 1 { "session" } else { "sessions" }
    )
}

/// ` (last <instant>)`, or nothing.
fn last_at(ts: Option<chrono::DateTime<chrono::Utc>>) -> String {
    ts.map(|t| format!(" (last {})", t.format("%Y-%m-%d %H:%M:%S UTC")))
        .unwrap_or_default()
}

/// Pretty-print the most-used memories.
fn print_top_used_pretty(f: &OutputFormatter, top: &TopUsedView) {
    outln!(
        f,
        "\nMost used memories (by {}; read signals are never summed):",
        top.by.as_str()
    );
    if top.memories.is_empty() {
        outln!(f, "  (no usage recorded yet)");
    }
    for (i, m) in top.memories.iter().enumerate() {
        let c = &m.counts;
        let id: String = m.memory_id.chars().take(8).collect();
        outln!(
            f,
            "  {}. {} {}",
            i + 1,
            id,
            clean(m.summary.as_deref().unwrap_or("(deleted)"))
        );
        outln!(
            f,
            "     fetched {}, injected {}, returned {}",
            c.fetched,
            with_sessions(c.injected, c.injected_sessions),
            with_sessions(c.returned, c.returned_sessions)
        );
    }
}

fn calls_word(n: u64) -> &'static str {
    if n == 1 {
        "call"
    } else {
        "calls"
    }
}

/// Human label for a hook path key.
fn path_label(path: &str) -> &str {
    match path {
        "in_process" => "in-process",
        other => other,
    }
}

/// Pretty-print per-hook call counts and latency percentiles.
fn print_hooks_pretty(f: &OutputFormatter, hooks: &engramdb::telemetry::hooks::HookStatsView) {
    match hooks.since {
        Some(since) => outln!(
            f,
            "\nHook calls (since {}):",
            since.format("%Y-%m-%d %H:%M:%S UTC")
        ),
        None => outln!(f, "\nHook calls:"),
    }
    for (hook, t) in &hooks.by_hook {
        let errors = if t.errors > 0 {
            format!(
                ", {} {}",
                t.errors,
                if t.errors == 1 { "error" } else { "errors" }
            )
        } else {
            String::new()
        };
        // One path: name it on the hook's line. Several: break them down.
        let only_path = match t.by_path.keys().collect::<Vec<_>>().as_slice() {
            [one] => format!(" ({})", path_label(one)),
            _ => String::new(),
        };
        outln!(
            f,
            "  {}{}: {} {}{}, p50 {:.1} ms, p99 {:.1} ms (avg {:.1}, p95 {:.1})",
            hook,
            only_path,
            t.calls,
            calls_word(t.calls),
            errors,
            t.p50,
            t.p99,
            t.avg,
            t.p95
        );
        if t.by_path.len() > 1 {
            for (path, p) in &t.by_path {
                let errors = if p.errors > 0 {
                    format!(
                        ", {} {}",
                        p.errors,
                        if p.errors == 1 { "error" } else { "errors" }
                    )
                } else {
                    String::new()
                };
                outln!(
                    f,
                    "    {}: {} {}{}, p50 {:.1} ms, p99 {:.1} ms",
                    path_label(path),
                    p.calls,
                    calls_word(p.calls),
                    errors,
                    p.p50,
                    p.p99
                );
            }
        }
    }
    if hooks.skipped_lines > 0 {
        outln!(
            f,
            "  ({} unreadable log line(s) skipped)",
            hooks.skipped_lines
        );
    }
}

/// Read access to what a [`OutputFormatter::capturing`] formatter buffered.
#[cfg(test)]
pub(crate) struct Capture {
    out: Arc<Mutex<String>>,
    err: Arc<Mutex<String>>,
}

#[cfg(test)]
impl Capture {
    /// Everything written to the stdout sink so far.
    pub(crate) fn stdout(&self) -> String {
        self.out.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Everything written to the stderr sink so far.
    pub(crate) fn stderr(&self) -> String {
        self.err.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Both streams in the shape the snapshot files store.
    ///
    /// Stderr is included rather than dropped because *which* stream a message
    /// lands on is itself part of the contract: `print_error` writes to stderr
    /// in all three formats so that JSON mode leaves exactly one document on
    /// stdout.
    pub(crate) fn transcript(&self) -> String {
        let out = self.out.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let err = self.err.lock().unwrap_or_else(|e| e.into_inner()).clone();
        format!("--- stdout ---\n{out}--- stderr ---\n{err}")
    }
}

/// Output data for project info display.
#[derive(Debug, serde::Serialize)]
pub struct ProjectInfoOutput {
    pub project_id: String,
    pub project_name: String,
    pub project_path: String,
    pub memory_count: usize,
    pub logical_scopes: Vec<String>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_project_id: Option<String>,
}

/// Output data for a single project list entry.
#[derive(Debug, serde::Serialize)]
pub struct ProjectListOutput {
    pub project_id: String,
    pub project_path: String,
    pub exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_project_id: Option<String>,
}

/// Output data for one harvestable session.
#[derive(Debug, serde::Serialize)]
pub struct HarvestSessionOutput {
    pub session_id: String,
    /// The harness's id, when it is not Claude Code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub harness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub git_branch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<chrono::DateTime<chrono::Utc>>,
    pub user_turns: usize,
    pub assistant_turns: usize,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_prompt: Option<String>,
    pub already_harvested: bool,
}

/// Output data for aggregate stats across projects.
#[derive(Debug, serde::Serialize)]
pub struct AggregateStatsOutput {
    pub total_projects: usize,
    pub reachable_projects: usize,
    pub total_memories: usize,
    pub by_type: Vec<(MemoryType, usize)>,
}

/// Statistics about the memory store.
#[derive(Debug, serde::Serialize)]
pub struct Stats {
    /// Total number of memories
    pub total: usize,
    /// Count of memories by type
    pub by_type: Vec<(MemoryType, usize)>,
    /// Count of memories by status
    pub by_status: Vec<(Status, usize)>,
    /// Count of memories per logical scope
    pub by_scope: Vec<(String, usize)>,
    /// Count of expired memories
    pub expired: usize,
    /// Oldest created_at timestamp
    pub oldest: Option<chrono::DateTime<chrono::Utc>>,
    /// Newest created_at timestamp
    pub newest: Option<chrono::DateTime<chrono::Utc>>,
    /// Average criticality across all memories
    pub avg_criticality: f64,
    /// Optional runtime telemetry (per-project usage counters, hit-rate,
    /// response timings). Populated from the persisted `stats.json`
    /// snapshot for the current project, or `None` if no telemetry has
    /// been recorded yet.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<engramdb::telemetry::RuntimeSnapshot>,
    /// Per-hook call counts and latency percentiles, read from the
    /// project's `.engramdb/state/hook_stats.jsonl`. `None` when no hook has
    /// recorded a call (or `[stats].enabled` is false).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hooks: Option<engramdb::telemetry::hooks::HookStatsView>,
    /// The most-used memories (`stats --top N`), from the usage events.
    /// `None` unless asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_used: Option<TopUsedView>,
}

/// A top-N most-used listing: which signal ordered it, and the rows.
#[derive(Debug, serde::Serialize)]
pub struct TopUsedView {
    pub by: engramdb::ops::UsageSort,
    pub memories: Vec<engramdb::ops::TopMemory>,
}

/// The JSON body for a running daemon, shared by `daemon status` and
/// `stats --daemon`.
///
/// Both commands report the same daemon, but each used to hand-build its own
/// `json!` object — and they drifted: `stats --daemon` silently lacked the
/// heartbeat fields for as long as those existed.
///
/// `DaemonStatus` is flattened in rather than re-listed field by field, so a
/// field added to the wire struct reaches CLI output automatically. That works
/// because the wire struct is laid out in the shape the CLI wants: counters
/// grouped under `requests`, and `version` serialized as `protocol`. `running`
/// and `socket` are the only client-side facts left to add.
#[derive(Debug, serde::Serialize)]
pub struct DaemonStatusJson<'a> {
    /// Always true — this shape is only built for a daemon that answered.
    pub running: bool,
    pub socket: String,
    #[serde(flatten)]
    pub status: &'a engramdb::daemon::DaemonStatus,
}

impl<'a> DaemonStatusJson<'a> {
    pub fn new(status: &'a engramdb::daemon::DaemonStatus, socket: &std::path::Path) -> Self {
        Self {
            running: true,
            socket: socket.display().to_string(),
            status,
        }
    }
}

/// The JSON body for a running daemon, shared by both commands.
/// # Panics
///
/// Never in practice: [`DaemonStatusJson`] is a plain struct of strings,
/// integers, and `Option`/`Vec` of those, with a derived `Serialize` — none of
/// `to_value`'s failure modes (custom serializers, non-string map keys,
/// non-finite floats) can arise. Degrading to a partial `{"running": true}`
/// would be worse than failing loudly: scripted consumers would read `null`
/// for every field and could not distinguish that from a daemon reporting no
/// activity.
pub fn daemon_status_json(
    status: &engramdb::daemon::DaemonStatus,
    socket: &std::path::Path,
) -> serde_json::Value {
    serde_json::to_value(DaemonStatusJson::new(status, socket))
        .expect("DaemonStatusJson is plain data and cannot fail to serialize")
}

/// Format the ping statistics line for `daemon status` output.
///
/// When `last_ping_secs_ago` is `Some(n)`, produces `"pings: {count} (last {n}s ago)"`.
/// When `None` (no ping received yet in this daemon's lifetime), produces `"pings: {count}"`.
pub fn format_ping_line(ping_count: u64, last_ping_secs_ago: Option<u64>) -> String {
    match last_ping_secs_ago {
        Some(n) => format!("pings: {} (last {}s ago)", ping_count, n),
        None => format!("pings: {}", ping_count),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a terminal the JSON is the same document with nothing a terminal
    /// acts on; anywhere else its bytes are untouched.
    #[test]
    fn json_on_a_terminal_escapes_what_a_terminal_acts_on() {
        let text = "a\u{7f}\u{9b}2J\u{202e}\u{2066}\u{2028}\\ é 👩\u{200d}💻";
        for on_terminal in [true, false] {
            let (mut f, capture) = OutputFormatter::capturing(OutputFormat::Json);
            f.on_terminal = on_terminal;
            f.print_message(text);
            let got = capture.stdout();
            assert_eq!(got.contains(is_terminal_active), !on_terminal, "{got:?}");
            assert!(got.contains("👩\u{200d}💻"));
            let value: serde_json::Value = serde_json::from_str(&got).unwrap();
            assert_eq!(value["message"], text);
            if !on_terminal {
                assert_eq!(got, format!("{}\n", serde_json::json!({ "message": text })));
            }
        }
    }

    #[test]
    fn a_log_line_never_carries_an_escape_to_the_terminal() {
        for ansi in [true, false] {
            let log = Arc::new(Mutex::new(Vec::new()));
            struct Shared(Arc<Mutex<Vec<u8>>>);
            impl io::Write for Shared {
                fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                    self.0.lock().unwrap().extend_from_slice(buf);
                    Ok(buf.len())
                }
                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            let sink = Arc::clone(&log);
            let subscriber = crate::log_format(ansi, move || Shared(Arc::clone(&sink))).finish();
            tracing::subscriber::with_default(subscriber, || {
                let text = "x\u{1b}[2J\u{9b}2J\u{202e}é\u{2028}y";
                tracing::warn!(field = %text, "{text}");
            });
            let got = String::from_utf8(log.lock().unwrap().clone()).unwrap();
            assert!(got.contains('é') && got.ends_with('\n'), "{got:?}");
            // The colours tracing writes itself: SGR only.
            assert!(!got.contains("\u{1b}[2J"), "{got:?}");
            assert_eq!(got.contains('\u{1b}'), ansi, "{got:?}");
            assert!(
                !got.contains(|c| is_terminal_active(c) && c != '\u{1b}'),
                "{got:?}"
            );
        }
    }
    use chrono::TimeZone as _;
    use engramdb::retrieval::engine::{RetrievalResult, ScoredMemory};
    use engramdb::scoring::ScoreBreakdown;
    use engramdb::types::{Memory, MemoryType, Provenance, Status, Visibility};

    /// A fixed instant for every fixture, so rendered timestamps are a
    /// constant rather than "whenever the suite ran".
    fn fixed(y: i32, m: u32, d: u32, hh: u32, mm: u32, ss: u32) -> chrono::DateTime<chrono::Utc> {
        chrono::Utc.with_ymd_and_hms(y, m, d, hh, mm, ss).unwrap()
    }

    /// Snapshot `rendered` under `name`.
    ///
    /// `snapshot_path` points out of `src/`: these assertions live next to the
    /// code they cover, but `.snap` files are test data and belong under
    /// `tests/`.
    ///
    /// No redaction is set up, and none is needed — every fixture here carries
    /// a pinned id and a pinned clock, which is the whole reason the format
    /// matrix is tested at this layer rather than through the binary.
    fn snap(name: &str, rendered: String) {
        insta::with_settings!({snapshot_path => "../tests/snapshots/renderer"}, {
            insta::assert_snapshot!(name, rendered);
        });
    }

    /// Render `body` in all three formats and snapshot each.
    fn snap_formats(case: &str, body: impl Fn(&OutputFormatter)) {
        for (format, suffix) in [
            (OutputFormat::Pretty, "pretty"),
            (OutputFormat::Json, "json"),
            (OutputFormat::Plain, "plain"),
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            body(&formatter);
            snap(&format!("{case}__{suffix}"), cap.transcript());
        }
    }

    /// Name the SGR parameter a colour escape carries.
    ///
    /// Only the codes this crate can emit are named; anything else keeps its
    /// number so an unexpected escape shows up in the snapshot instead of
    /// being flattened into a generic marker.
    fn sgr_name(param: &str) -> String {
        match param {
            "1" => "bold",
            "2" => "dim",
            "3" => "italic",
            "4" => "underline",
            "30" => "black",
            "31" => "red",
            "32" => "green",
            "33" => "yellow",
            "34" => "blue",
            "35" => "magenta",
            "36" => "cyan",
            "37" => "white",
            other => return format!("sgr{other}"),
        }
        .to_string()
    }

    /// Rewrite ANSI escapes into readable tags: `\x1b[32m✓\x1b[39m` becomes
    /// `<green>✓</green>`.
    ///
    /// Snapshots holding raw escape bytes are unreviewable — a diff on the web
    /// shows mojibake, and `cargo insta review` renders them as actual colour
    /// tangled up with insta's own diff colouring. Tags diff as text.
    ///
    /// This tracks the open styles rather than substituting literals, because
    /// the reset codes are shared: `\x1b[39m` closes whichever foreground
    /// colour is open, and `\x1b[0m` closes bold or dim. Carrying the stack is
    /// what lets a close tag name the style it closes.
    fn ansi_to_tags(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut open: Vec<String> = Vec::new();
        let mut rest = s;

        while let Some(start) = rest.find('\u{1b}') {
            out.push_str(&rest[..start]);
            let tail = &rest[start..];

            // Everything owo-colors writes is `ESC [ <params> m`.
            let parsed = tail
                .strip_prefix("\u{1b}[")
                .and_then(|b| b.find('m').map(|end| (&b[..end], &b[end + 1..])));
            let Some((params, after)) = parsed else {
                // Nothing here emits a non-SGR escape. Surface it rather than
                // letting a raw control byte through into a snapshot.
                out.push_str("<esc?>");
                rest = &tail['\u{1b}'.len_utf8()..];
                continue;
            };

            for param in params.split(';') {
                match param {
                    "0" | "22" | "39" | "49" => match open.pop() {
                        Some(name) => out.push_str(&format!("</{name}>")),
                        None => out.push_str("</?>"),
                    },
                    other => {
                        let name = sgr_name(other);
                        out.push_str(&format!("<{name}>"));
                        open.push(name);
                    }
                }
            }
            rest = after;
        }
        out.push_str(rest);

        assert!(
            open.is_empty(),
            "unclosed ANSI style(s) {open:?} — a renderer opened a style it never reset"
        );
        out
    }

    /// Render `body` with colour forced on and return the transcript.
    ///
    /// Two gates stand between a test runner and a styled render, and both
    /// have to be lifted: [`OutputFormatter::capturing_colored`] clears the
    /// formatter's own flag, and `owo_colors::with_override` short-circuits
    /// `if_supports_color`, which would otherwise ask `supports-color` about
    /// the real stdout and find a pipe.
    ///
    /// The override is a process-global `AtomicU8`, not thread-local. That is
    /// safe here only because nextest runs each test in its own process — the
    /// same property the `#[ctor]` env isolation depends on. `with_override`
    /// is scoped and RAII-restored regardless, including on panic.
    fn render_forcing_color(format: OutputFormat, body: impl Fn(&OutputFormatter)) -> String {
        let (formatter, cap) = OutputFormatter::capturing_colored(format);
        owo_colors::with_override(true, || body(&formatter));
        cap.transcript()
    }

    /// Snapshot a Pretty render with colour forced on, escapes rewritten as
    /// tags. Pretty is the only format [`OutputFormatter::styled`] admits, so
    /// there is no matrix here.
    ///
    /// The escapes-present assertion is load-bearing: without it, a broken
    /// override would leave every colour test passing on bare text, asserting
    /// nothing about colour at all.
    fn snap_colored(case: &str, body: impl Fn(&OutputFormatter)) {
        let raw = render_forcing_color(OutputFormat::Pretty, &body);
        assert!(
            raw.contains('\u{1b}'),
            "{case}: rendered no ANSI escapes with colour forced on"
        );
        snap(&format!("{case}__pretty_color"), ansi_to_tags(&raw));
    }

    /// The inverse claim, for the renderers that stay colourless on purpose:
    /// forcing colour on changes nothing.
    ///
    /// Asserting equality with the ordinary uncoloured render is stronger than
    /// a second snapshot would be — it pins the bytes to the ones
    /// [`snap_formats`] already reviewed, rather than to a near-duplicate copy
    /// of them — and it is a claim those snapshots structurally cannot make,
    /// since they render with the colour flag off and so look identical
    /// whether the renderer styles or not.
    fn assert_never_styled(case: &str, format: OutputFormat, body: impl Fn(&OutputFormatter)) {
        let forced = render_forcing_color(format, &body);
        assert!(
            !forced.contains('\u{1b}'),
            "{case}: expected no styling in {format:?}, got {forced:?}"
        );

        let (formatter, cap) = OutputFormatter::capturing(format);
        body(&formatter);
        assert_eq!(
            forced,
            cap.transcript(),
            "{case}: {format:?} output differs with colour forced on"
        );
    }

    fn test_memory() -> Memory {
        Memory {
            id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            type_: MemoryType::Decision,
            epistemic: MemoryType::Decision.default_epistemic(),
            valid_while: None,
            valid_from: None,
            invalidated_at: None,
            superseded_by: None,
            summary: "Test summary".to_string(),
            title: None,
            content: "Test content".to_string(),
            details: None,
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: 0.8,
            decay: None,
            provenance: Provenance::human(),
            confidence: 0.9,
            supersedes: vec![],
            status: Status::Active,
            visibility: Visibility::Shared,
            audience: None,
            source_sessions: vec![],
            challenges: vec![],
            links: vec![],
            verified_at: None,
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            updated_at: fixed(2026, 1, 2, 3, 4, 5),
            accessed_at: fixed(2026, 1, 2, 3, 4, 5),
            expires_at: None,
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        }
    }

    fn test_score_breakdown() -> ScoreBreakdown {
        ScoreBreakdown {
            below_threshold: false,
            gate_score: None,
            final_score: 0.75,
            semantic: Some(0.8),
            keyword: None,
            rerank: None,
            relevance: 0.7,
            scope: 0.6,
            scope_multiplier: 0.8,
            trust: 1.0,
            trust_multiplier: 1.0,
            situation_multiplier: 1.0,
            decay: 1.0,
            criticality: 0.8,
            ..Default::default()
        }
    }

    /// Sets the title, colours, clears the screen, C1 CSI.
    const HOSTILE: &str = "a\x1b]0;PWN\x07b\x1b[31mc\x1b[2Jd\u{9b}2Je";

    /// SEC-F6: no stored string reaches the terminal with a control
    /// sequence in it, not even one of the colours the CLI uses itself.
    #[test]
    fn stored_text_never_carries_an_escape_to_the_terminal() {
        let h = || HOSTILE.to_string();
        let mut memory = rich_memory();
        memory.summary = h();
        memory.content = format!("line one\r\n\tline {HOSTILE}\nend");
        memory.details = Some(h());
        memory.physical = vec![h()];
        memory.logical = vec![h()];
        memory.tags = vec![h()];
        if let Some(v) = &mut memory.valid_while {
            v.premise = Some(h());
            v.invalidated_by = vec![h()];
            v.origin_task = Some(h());
        }
        let mut entry = test_index_entry();
        entry.summary = h();
        entry.tags = vec![h()];

        for format in [OutputFormat::Pretty, OutputFormat::Plain] {
            for colored in [false, true] {
                let render = |body: &dyn Fn(&OutputFormatter)| {
                    let (f, cap) = OutputFormatter::capturing_inner(format, colored);
                    owo_colors::with_override(colored, || body(&f));
                    let mut text = cap.transcript();
                    if colored {
                        // The renderer's own cyan id and yellow type.
                        for own in ["\x1b[36m", "\x1b[33m", "\x1b[39m"] {
                            text = text.replace(own, "");
                        }
                    }
                    let bad = |c: char| c.is_control() && c != '\n' && c != '\t';
                    assert!(!text.contains(bad), "{format:?} {colored}: {text:?}");
                    text
                };
                let text = render(&|f| f.print_memory(&memory));
                assert!(
                    text.contains("Content: line one\n\tline a\u{fffd}]0;PWN"),
                    "newlines and tabs stay, a CRLF leaves no mark: {text:?}"
                );
                render(&|f| f.print_memory_list(std::slice::from_ref(&entry), true));
                // The backstop, for a renderer that forgot to clean.
                let text = render(&|f| {
                    let bare = HOSTILE.replace("\x1b[31m", "");
                    outln!(f, "{}", bare);
                    errln!(f, "{}", bare);
                    outraw!(f, "{}", bare);
                });
                assert_eq!(text.matches("PWN").count(), 3);
            }
        }
        // JSON is for machines and keeps the exact string.
        let (f, cap) = OutputFormatter::capturing(OutputFormat::Json);
        f.print_memory(&memory);
        let text = cap.out.lock().unwrap().clone();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["summary"], HOSTILE);
    }

    /// Text in other scripts and emoji are not escapes: the filter for
    /// harness text dropped the characters that join them.
    #[test]
    fn stored_text_in_any_script_is_printed_as_written() {
        for text in [
            // Zero-width non-joiners: "I want", "the books".
            "\u{645}\u{6cc}\u{200c}\u{62e}\u{648}\u{627}\u{647}\u{645} \u{6a9}\u{62a}\u{627}\u{628}\u{200c}\u{647}\u{627}",
            // Hebrew with a right-to-left and a left-to-right mark.
            "\u{5e9}\u{5dc}\u{5d5}\u{5dd}\u{200f} (C++\u{200e})",
            // Arabic letter mark.
            "\u{61c}1-2 \u{639}",
            // A family, joined.
            "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}",
            // Emoji and text presentation of a heart.
            "\u{2764}\u{fe0f} \u{2764}\u{fe0e}",
            // The flag of Scotland: a tag sequence.
            "\u{1f3f4}\u{e0067}\u{e0062}\u{e0073}\u{e0063}\u{e0074}\u{e007f}",
        ] {
            assert_eq!(clean(text), text);
            let lines = format!("{text}\n\t{text}");
            assert_eq!(clean_text(&lines), lines);
            assert_eq!(terminal_safe(lines.clone(), true), lines);
            let mut memory = rich_memory();
            memory.summary = text.to_string();
            let (f, cap) = OutputFormatter::capturing(OutputFormat::Plain);
            f.print_memory(&memory);
            assert!(cap.transcript().contains(text), "{text}");
        }
        // What reorders or breaks lines is still marked, as is a lone CR.
        for c in "\u{202a}\u{202e}\u{2066}\u{2069}\u{2028}\u{2029}\u{85}\u{7f}\r\0".chars() {
            assert_eq!(clean(&format!("a{c}b")), "a\u{fffd}b", "{c:?}");
        }
        assert_eq!(clean("one\r\n\ttwo"), "one two");
    }

    /// `main` printed the error itself, past every filter.
    #[test]
    fn a_command_error_never_carries_an_escape_to_the_terminal() {
        let e = anyhow::anyhow!("bad value {HOSTILE}\n  |").context("reading the config");
        let text = command_error_text(&e);
        assert!(
            !text.contains(|c: char| c.is_control() && c != '\n'),
            "{text:?}"
        );
        let plain = anyhow::anyhow!("bad value\n  |").context("reading the config");
        assert_eq!(command_error_text(&plain), format!("Error: {plain:?}"));
    }

    #[test]
    fn every_style_the_formatter_uses_passes_the_backstop() {
        let styled = format!(
            "{}{}{}{}{}{}{}",
            "r".red(),
            "g".green(),
            "y".yellow(),
            "b".blue(),
            "c".cyan(),
            "B".bold(),
            "d".dimmed()
        );
        assert_eq!(terminal_safe(styled.clone(), true), styled);
        assert!(!terminal_safe(styled, false).contains('\x1b'));
    }

    fn test_index_entry() -> IndexFilterable {
        IndexFilterable {
            id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            type_: MemoryType::Decision,
            epistemic: MemoryType::Decision.default_epistemic(),
            summary: "Test index entry".to_string(),
            physical: vec![],
            logical: vec![],
            tags: vec![],
            criticality: 0.8,
            status: Status::Active,
            visibility: Visibility::Shared,
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            updated_at: fixed(2026, 1, 2, 3, 4, 5),
            expires_at: None,
            valid_from: None,
            invalidated_at: None,
        }
    }

    // ========================================
    // 0. epistemic_tags helper tests (§5.4)
    // ========================================

    #[test]
    fn test_epistemic_tags_diagonal_is_empty() {
        let tags = epistemic_tags(
            MemoryType::Decision,
            MemoryType::Decision.default_epistemic(),
            None,
            chrono::Utc::now(),
        );
        assert_eq!(tags, "");
    }

    #[test]
    fn test_epistemic_tags_off_diagonal_and_invalidated() {
        use chrono::TimeZone;
        let when = chrono::Utc.with_ymd_and_hms(2026, 7, 1, 0, 0, 0).unwrap();
        let now = chrono::Utc.with_ymd_and_hms(2026, 7, 19, 0, 0, 0).unwrap();
        let tags = epistemic_tags(
            MemoryType::Context,
            engramdb::types::Epistemic::Observation,
            Some(when),
            now,
        );
        assert_eq!(tags, " [observation] [invalidated 2026-07-01]");
    }

    /// A future-dated window end is still valid (mirrors `expires_at`), so
    /// it must not read as a tombstone.
    #[test]
    fn test_epistemic_tags_future_invalidation_is_schedule_not_tombstone() {
        use chrono::TimeZone;
        let when = chrono::Utc.with_ymd_and_hms(2026, 8, 18, 0, 0, 0).unwrap();
        let now = chrono::Utc.with_ymd_and_hms(2026, 7, 19, 0, 0, 0).unwrap();
        let tags = epistemic_tags(
            MemoryType::Decision,
            MemoryType::Decision.default_epistemic(),
            Some(when),
            now,
        );
        assert_eq!(tags, " [invalidates 2026-08-18]");
    }

    // ========================================
    // 1. short_id helper tests
    // ========================================

    #[test]
    fn test_short_id_normal() {
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        assert_eq!(short_id(uuid), "550e8400-e29b");
    }

    #[test]
    fn test_short_id_short_input() {
        let short_str = "12345";
        assert_eq!(short_id(short_str), "12345");
    }

    #[test]
    fn test_short_id_exact_13() {
        let exact = "1234567890123";
        assert_eq!(short_id(exact), "1234567890123");
    }

    #[test]
    fn test_short_id_multibyte_does_not_panic() {
        // Non-UUID ids can come from arbitrary on-disk file stems. A byte
        // slice at index 13 would land mid-codepoint here and panic.
        let multibyte = "ééééééééééééééé"; // 15 chars, 2 bytes each
        assert_eq!(short_id(multibyte), "ééééééééééééé"); // first 13 chars

        let emoji = "🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀"; // 14 chars, 4 bytes each
        assert_eq!(short_id(emoji).chars().count(), 13);

        // Shorter-than-13 multibyte input is returned whole.
        assert_eq!(short_id("héllo"), "héllo");
    }

    // ========================================
    // 2. Constructor tests
    // ========================================

    /// Errors go to stderr in *every* format, so that JSON mode leaves exactly
    /// one document on stdout for a script to parse. Only a capturing sink can
    /// tell the two streams apart, which is why this was untestable before.
    #[test]
    fn errors_go_to_stderr_in_every_format() {
        for (format, expected) in [
            (OutputFormat::Json, "{\"error\":\"boom\"}\n"),
            (OutputFormat::Pretty, "✗ boom\n"),
            (OutputFormat::Plain, "Error: boom\n"),
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            formatter.print_error("boom");

            assert_eq!(cap.stderr(), expected, "stderr text for {format:?}");
            assert!(
                cap.stdout().is_empty(),
                "{format:?} put error text on stdout"
            );
            assert_eq!(
                cap.transcript(),
                format!("--- stdout ---\n--- stderr ---\n{expected}")
            );
        }
    }

    #[test]
    fn test_formatter_json_flag_overrides() {
        // `--json` wins over an explicit `--format pretty`.
        let (formatter, cap) =
            OutputFormatter::new(Some(OutputFormat::Pretty), true, false).into_capturing();
        formatter.print_message("test");
        let out = cap.stdout();
        let parsed: serde_json::Value = serde_json::from_str(out.trim())
            .unwrap_or_else(|e| panic!("--json must render JSON ({e}): {out:?}"));
        assert_eq!(parsed, serde_json::json!({ "message": "test" }));
        assert_eq!(cap.stderr(), "");
    }

    #[test]
    fn test_formatter_explicit_format() {
        let (formatter, cap) =
            OutputFormatter::new(Some(OutputFormat::Plain), false, false).into_capturing();
        formatter.print_message("test");
        assert_eq!(cap.stdout(), "test\n");
        assert_eq!(cap.stderr(), "");
    }

    // ========================================
    // 3. print_search_results format routing
    // ========================================

    #[test]
    fn test_search_results_json_format() {
        let (formatter, cap) = OutputFormatter::capturing(OutputFormat::Json);
        let results = vec![ScoredMemory {
            memory: test_memory(),
            score: 0.85,
            score_breakdown: test_score_breakdown(),
        }];

        formatter.print_search_results(&results);

        let parsed: serde_json::Value =
            serde_json::from_str(&cap.stdout()).expect("stdout must be one JSON document");
        assert_eq!(parsed[0]["score"], 0.85);
        assert_eq!(parsed[0]["memory"]["summary"], "Test summary");
        assert!(
            cap.stderr().is_empty(),
            "JSON mode must not write to stderr"
        );
    }

    #[test]
    fn test_search_results_empty() {
        for format in [
            OutputFormat::Json,
            OutputFormat::Pretty,
            OutputFormat::Plain,
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            formatter.print_search_results(&[]);

            let stdout = cap.stdout();
            match format {
                // An empty result set is still a valid document, not silence:
                // a script parsing stdout must get `[]`, not a parse error.
                OutputFormat::Json => assert_eq!(stdout.trim(), "[]"),
                _ => assert_eq!(stdout, "No memories found.\n"),
            }
        }
    }

    // ========================================
    // 4. print_retrieval_result format routing
    // ========================================

    /// `show_scores` is the only thing that gates the `breakdown` key, and it
    /// is the CLI's parity with the MCP `query` surface — so assert it both
    /// ways rather than just calling the method twice.
    #[test]
    fn test_retrieval_result_json_format() {
        let result = RetrievalResult {
            memories: vec![ScoredMemory {
                memory: test_memory(),
                score: 0.85,
                score_breakdown: test_score_breakdown(),
            }],
            total: 1,
            retrieval_quality: "full".to_string(),

            dropped_below_threshold: 0,
        };

        let (formatter, cap) = OutputFormatter::capturing(OutputFormat::Json);
        formatter.print_retrieval_result(&result, true);
        let with: serde_json::Value = serde_json::from_str(&cap.stdout()).unwrap();
        assert_eq!(with["total"], 1);
        assert_eq!(with["memories"][0]["breakdown"]["final_score"], 0.75);

        let (formatter, cap) = OutputFormatter::capturing(OutputFormat::Json);
        formatter.print_retrieval_result(&result, false);
        let without: serde_json::Value = serde_json::from_str(&cap.stdout()).unwrap();
        assert!(
            without["memories"][0].get("breakdown").is_none(),
            "breakdown must be absent without --show-scores"
        );
    }

    #[test]
    fn test_retrieval_result_empty() {
        let empty_result = RetrievalResult {
            memories: vec![],
            total: 0,
            retrieval_quality: "scope_only".to_string(),

            dropped_below_threshold: 0,
        };

        for format in [
            OutputFormat::Json,
            OutputFormat::Pretty,
            OutputFormat::Plain,
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            formatter.print_retrieval_result(&empty_result, true);

            let stdout = cap.stdout();
            match format {
                OutputFormat::Json => {
                    let parsed: serde_json::Value = serde_json::from_str(&stdout).unwrap();
                    assert_eq!(parsed["total"], 0);
                    assert_eq!(parsed["memories"].as_array().unwrap().len(), 0);
                }
                _ => assert_eq!(stdout, "No memories found.\n"),
            }
        }
    }

    // ========================================
    // 5. print_memory_list verbose flag
    // ========================================

    #[test]
    fn test_print_memory_list_json_ignores_verbose() {
        let entries = vec![test_index_entry()];

        let (formatter, verbose) = OutputFormatter::capturing(OutputFormat::Json);
        formatter.print_memory_list(&entries, true);
        let (formatter, terse) = OutputFormatter::capturing(OutputFormat::Json);
        formatter.print_memory_list(&entries, false);

        // The claim this test has always made, now actually checked: `verbose`
        // is a pretty/plain layout knob and must not reshape the JSON.
        assert_eq!(verbose.stdout(), terse.stdout());
    }

    #[test]
    fn test_print_memory_list_verbose_adds_detail_lines() {
        let entries = vec![test_index_entry()];

        let (formatter, terse) = OutputFormatter::capturing(OutputFormat::Pretty);
        formatter.print_memory_list(&entries, false);
        let (formatter, verbose) = OutputFormatter::capturing(OutputFormat::Pretty);
        formatter.print_memory_list(&entries, true);

        assert!(!terse.stdout().contains("Criticality"));
        assert!(verbose.stdout().contains("Criticality: 0.80"));
        assert!(verbose.stdout().starts_with(&terse.stdout()));
    }

    #[test]
    fn test_print_memory_list_empty() {
        for format in [
            OutputFormat::Json,
            OutputFormat::Pretty,
            OutputFormat::Plain,
        ] {
            let (formatter, cap) = OutputFormatter::capturing(format);
            formatter.print_memory_list(&[], true);

            let stdout = cap.stdout();
            match format {
                OutputFormat::Json => assert_eq!(stdout.trim(), "[]"),
                _ => assert_eq!(stdout, "No memories found.\n"),
            }
        }
    }

    // ========================================
    // 6. JSON serialization assertions
    //
    // The existing print_* tests above only assert "doesn't panic"; the JSON
    // format branch is `serde_json::to_string_pretty(...)` so we can assert
    // the actual shape via serde without needing stdout capture. These tests
    // lock down the public JSON contract — clients (LLM agents, scripts)
    // parsing this output should not silently break on field rename / removal.
    // ========================================

    fn test_environment_doctor_result() -> engramdb::ops::EnvironmentDoctorResult {
        use engramdb::ops::{DoctorSection, EnvironmentCheck};
        engramdb::ops::EnvironmentDoctorResult {
            sections: vec![DoctorSection {
                name: "System".to_string(),
                checks: vec![EnvironmentCheck {
                    name: "binary".to_string(),
                    passed: true,
                    message: "ok".to_string(),
                    suggestion: None,
                    details: vec![],
                    status: None,
                }],
                subsections: vec![],
            }],
            all_passed: true,
            store_check: None,
        }
    }

    #[test]
    fn environment_doctor_json_round_trips() {
        // The JSON branch of print_environment_doctor uses
        // serde_json::to_string_pretty(result). Lock the field names down so
        // any client parsing `doctor --json` keeps working across renames.
        let result = test_environment_doctor_result();
        let v = serde_json::to_value(&result).unwrap();
        assert!(v.get("sections").is_some(), "must serialize 'sections'");
        assert_eq!(v["all_passed"], serde_json::Value::Bool(true));
        let sections = v["sections"].as_array().unwrap();
        assert_eq!(sections.len(), 1);
        assert_eq!(sections[0]["name"], "System");
        let checks = sections[0]["checks"].as_array().unwrap();
        assert_eq!(checks[0]["name"], "binary");
        assert_eq!(checks[0]["passed"], serde_json::Value::Bool(true));
        assert_eq!(checks[0]["message"], "ok");
        // skip_serializing_if attributes hold: optional fields are absent.
        assert!(checks[0].get("suggestion").is_none());
        assert!(checks[0].get("details").is_none());
        assert!(checks[0].get("status").is_none());
    }

    #[test]
    fn environment_check_status_serializes_snake_case() {
        // The status enum carries #[serde(rename_all = "snake_case")].
        // If that ever changes, every JSON consumer dispatching on this
        // field breaks silently. Pin the on-wire form.
        use engramdb::ops::{CheckStatus, EnvironmentCheck};
        let check = EnvironmentCheck {
            name: "n".to_string(),
            passed: false,
            message: "m".to_string(),
            suggestion: Some("try X".to_string()),
            details: vec!["d1".to_string()],
            status: Some(CheckStatus::Warn),
        };
        let v = serde_json::to_value(&check).unwrap();
        assert_eq!(v["status"], "warn");
        assert_eq!(v["suggestion"], "try X");
        assert_eq!(v["details"], serde_json::json!(["d1"]));
    }

    #[test]
    fn project_info_output_json_includes_required_fields() {
        let info = ProjectInfoOutput {
            project_id: "pid-123".to_string(),
            project_name: "demo".to_string(),
            project_path: "/tmp/demo".to_string(),
            memory_count: 7,
            logical_scopes: vec!["db".to_string(), "ui".to_string()],
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            parent_project_id: None,
        };
        let v = serde_json::to_value(&info).unwrap();
        assert_eq!(v["project_id"], "pid-123");
        assert_eq!(v["project_name"], "demo");
        assert_eq!(v["memory_count"], 7);
        assert_eq!(v["logical_scopes"], serde_json::json!(["db", "ui"]));
        // parent_project_id is skipped when None.
        assert!(v.get("parent_project_id").is_none());
    }

    #[test]
    fn project_info_output_includes_parent_when_set() {
        let info = ProjectInfoOutput {
            project_id: "child".to_string(),
            project_name: "demo".to_string(),
            project_path: "/tmp/demo".to_string(),
            memory_count: 0,
            logical_scopes: vec![],
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            parent_project_id: Some("parent-pid".to_string()),
        };
        let v = serde_json::to_value(&info).unwrap();
        assert_eq!(v["parent_project_id"], "parent-pid");
    }

    #[test]
    fn project_list_output_json_round_trip() {
        let entries = vec![
            ProjectListOutput {
                project_id: "a".to_string(),
                project_path: "/p/a".to_string(),
                exists: true,
                parent_project_id: None,
            },
            ProjectListOutput {
                project_id: "b".to_string(),
                project_path: "/p/b".to_string(),
                exists: false,
                parent_project_id: Some("a".to_string()),
            },
        ];
        let v = serde_json::to_value(&entries).unwrap();
        let arr = v.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["exists"], serde_json::Value::Bool(true));
        assert!(arr[0].get("parent_project_id").is_none());
        assert_eq!(arr[1]["exists"], serde_json::Value::Bool(false));
        assert_eq!(arr[1]["parent_project_id"], "a");
    }

    #[test]
    fn aggregate_stats_output_json_round_trip() {
        let stats = AggregateStatsOutput {
            total_projects: 3,
            reachable_projects: 2,
            total_memories: 42,
            by_type: vec![(MemoryType::Decision, 30), (MemoryType::Hazard, 12)],
        };
        let v = serde_json::to_value(&stats).unwrap();
        assert_eq!(v["total_projects"], 3);
        assert_eq!(v["reachable_projects"], 2);
        assert_eq!(v["total_memories"], 42);
        let by_type = v["by_type"].as_array().unwrap();
        assert_eq!(by_type.len(), 2);
        // by_type is `Vec<(MemoryType, usize)>` — serializes as `[[..., 30], [..., 12]]`.
        assert_eq!(by_type[0][1], 30);
    }

    #[test]
    fn stats_json_includes_core_fields() {
        let stats = Stats {
            total: 10,
            by_type: vec![(MemoryType::Decision, 4)],
            by_status: vec![(Status::Active, 8), (Status::Challenged, 2)],
            by_scope: vec![("api".to_string(), 3)],
            expired: 1,
            oldest: None,
            newest: None,
            avg_criticality: 0.62,
            runtime: None,
            hooks: None,
            top_used: None,
        };
        let v = serde_json::to_value(&stats).unwrap();
        assert_eq!(v["total"], 10);
        assert_eq!(v["expired"], 1);
        // f64 equality via serde — within float epsilon.
        let avg = v["avg_criticality"].as_f64().unwrap();
        assert!((avg - 0.62).abs() < 1e-9);
        assert_eq!(v["by_status"].as_array().unwrap().len(), 2);
    }

    /// `no_color=true` must produce a formatter that doesn't emit ANSI
    /// escapes — relevant for piped output and CI logs. We can't observe
    /// stdout here without a refactor, but we can lock the internal flag.
    #[test]
    fn formatter_no_color_disables_color() {
        let f = OutputFormatter::new(Some(OutputFormat::Pretty), false, true);
        assert!(!f.use_color, "no_color must zero out use_color");
    }

    /// JSON format mode forces use_color off (colors don't apply to JSON).
    #[test]
    fn formatter_json_mode_has_no_color() {
        let f = OutputFormatter::new(None, true, false);
        assert!(matches!(f.format, OutputFormat::Json));
        assert!(!f.use_color, "JSON mode must never use color");
    }

    // ========================================
    // 7. print_environment_doctor pretty/plain rendering
    //
    // Builds a maximally exhaustive EnvironmentDoctorResult — pass, fail,
    // warn, info checks, with/without suggestions, with details, with a
    // subsection — and drives the formatter through Pretty, Plain, and
    // colorless variants. These tests don't capture stdout (the formatter
    // writes via println!) so they're asserting "covers every branch
    // without panicking". The pre-existing JSON test still locks the wire
    // contract on top of this.
    // ========================================

    fn doctor_result_with_all_statuses() -> engramdb::ops::EnvironmentDoctorResult {
        use engramdb::ops::doctor::DoctorSubSection;
        use engramdb::ops::{
            CheckStatus, DoctorSection, EnvironmentCheck, EnvironmentDoctorResult,
        };
        EnvironmentDoctorResult {
            sections: vec![
                DoctorSection {
                    name: "System".to_string(),
                    checks: vec![
                        EnvironmentCheck {
                            name: "pass-check".to_string(),
                            passed: true,
                            message: "ok".to_string(),
                            suggestion: None,
                            details: vec![],
                            status: Some(CheckStatus::Pass),
                        },
                        EnvironmentCheck {
                            name: "fail-check".to_string(),
                            passed: false,
                            message: "broken".to_string(),
                            suggestion: Some("try the fix".to_string()),
                            details: vec!["line 1".to_string(), "line 2".to_string()],
                            status: Some(CheckStatus::Fail),
                        },
                        EnvironmentCheck {
                            name: "warn-check".to_string(),
                            passed: false,
                            message: "soft warning".to_string(),
                            suggestion: None,
                            details: vec![],
                            status: Some(CheckStatus::Warn),
                        },
                        EnvironmentCheck {
                            name: "info-check".to_string(),
                            passed: true,
                            message: "informational".to_string(),
                            suggestion: None,
                            details: vec![],
                            status: Some(CheckStatus::Info),
                        },
                        // status: None + passed: true → icon resolved from `passed`
                        EnvironmentCheck {
                            name: "implicit-pass".to_string(),
                            passed: true,
                            message: "implicit".to_string(),
                            suggestion: None,
                            details: vec![],
                            status: None,
                        },
                        EnvironmentCheck {
                            name: "implicit-fail".to_string(),
                            passed: false,
                            message: "implicit fail".to_string(),
                            suggestion: None,
                            details: vec![],
                            status: None,
                        },
                    ],
                    subsections: vec![DoctorSubSection {
                        name: "Sub group".to_string(),
                        checks: vec![
                            EnvironmentCheck {
                                name: "sub-pass".to_string(),
                                passed: true,
                                message: "fine".to_string(),
                                suggestion: None,
                                details: vec![],
                                status: Some(CheckStatus::Pass),
                            },
                            EnvironmentCheck {
                                name: "sub-warn".to_string(),
                                passed: false,
                                message: "watch out".to_string(),
                                suggestion: Some("look here".to_string()),
                                details: vec!["dim line".to_string()],
                                status: Some(CheckStatus::Warn),
                            },
                            EnvironmentCheck {
                                name: "sub-info".to_string(),
                                passed: true,
                                message: "fyi".to_string(),
                                suggestion: None,
                                details: vec![],
                                status: Some(CheckStatus::Info),
                            },
                            EnvironmentCheck {
                                name: "sub-fail".to_string(),
                                passed: false,
                                message: "down".to_string(),
                                suggestion: None,
                                details: vec![],
                                status: Some(CheckStatus::Fail),
                            },
                        ],
                    }],
                },
                // Second section with only a passed check — exercises the
                // section-loop with multiple sections.
                DoctorSection {
                    name: "Other".to_string(),
                    checks: vec![EnvironmentCheck {
                        name: "trivial".to_string(),
                        passed: true,
                        message: "trivial ok".to_string(),
                        suggestion: None,
                        details: vec![],
                        status: None,
                    }],
                    subsections: vec![],
                },
            ],
            all_passed: false,
            store_check: None,
        }
    }

    #[test]
    fn print_environment_doctor_pretty_with_color_covers_all_statuses() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Pretty), false, false);
        let result = doctor_result_with_all_statuses();
        formatter.print_environment_doctor(&result);
    }

    #[test]
    fn print_environment_doctor_pretty_without_color_covers_all_statuses() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Pretty), false, true);
        let result = doctor_result_with_all_statuses();
        formatter.print_environment_doctor(&result);
    }

    #[test]
    fn print_environment_doctor_plain_covers_all_statuses() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Plain), false, false);
        let result = doctor_result_with_all_statuses();
        formatter.print_environment_doctor(&result);
    }

    #[test]
    fn print_environment_doctor_json_serializes_full_tree() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Json), false, false);
        let result = doctor_result_with_all_statuses();
        // Drives the JSON branch (cli/output.rs:147).
        formatter.print_environment_doctor(&result);
        // Also assert the underlying serialization shape so the JSON
        // branch's wire contract stays locked.
        let v = serde_json::to_value(&result).unwrap();
        let sections = v["sections"].as_array().unwrap();
        assert_eq!(sections.len(), 2);
        assert_eq!(sections[0]["subsections"].as_array().unwrap().len(), 1);
        // Multiple status values present.
        let statuses: std::collections::HashSet<_> = sections[0]["checks"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c.get("status").and_then(|s| s.as_str()))
            .collect();
        assert!(statuses.contains("pass"));
        assert!(statuses.contains("fail"));
        assert!(statuses.contains("warn"));
        assert!(statuses.contains("info"));
    }

    #[test]
    fn print_environment_doctor_empty_sections_does_not_panic() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Pretty), false, false);
        let result = engramdb::ops::EnvironmentDoctorResult {
            sections: vec![],
            all_passed: true,
            store_check: None,
        };
        formatter.print_environment_doctor(&result);
    }

    // ========================================
    // 8. print_runtime_pretty via print_stats with a hand-built snapshot
    //
    // print_runtime_pretty (cli/output.rs:902) has CRAP 182 and was at 0%
    // coverage — its 5 inner-loop branches (by_tool with/without errors,
    // queries with/without quality bucket, tool/stage timings, by_project
    // overlay) never executed in tests. Construct a Stats that drives every
    // branch and call print_stats. We deliberately route through the public
    // `print_stats` to also nudge `print_stats_pretty`'s "if let Some(rt)"
    // branch (cli/output.rs:731).
    // ========================================

    fn fully_populated_runtime_snapshot() -> engramdb::telemetry::RuntimeSnapshot {
        use engramdb::telemetry::{
            ProjectView, QueriesView, RuntimeSnapshot, TimingStats, TimingsView, UsageView,
        };
        use std::collections::BTreeMap;

        let mut by_tool = BTreeMap::new();
        by_tool.insert("query".to_string(), 12);
        by_tool.insert("create".to_string(), 4);
        let mut errors_by_tool = BTreeMap::new();
        // One tool with errors → "{n} errors" branch, the other without.
        errors_by_tool.insert("query".to_string(), 2);

        let mut by_quality: BTreeMap<&'static str, u64> = BTreeMap::new();
        by_quality.insert("full", 5);
        by_quality.insert("keyword_only", 1);

        let mut tool_timings = BTreeMap::new();
        tool_timings.insert(
            "query".to_string(),
            TimingStats {
                count: 12,
                avg: 42.5,
                p50: 38.0,
                p95: 80.0,
            },
        );
        let mut stage_timings = BTreeMap::new();
        stage_timings.insert(
            "embed".to_string(),
            TimingStats {
                count: 16,
                avg: 8.1,
                p50: 7.0,
                p95: 14.0,
            },
        );

        let view = ProjectView {
            usage: UsageView {
                total_calls: 16,
                unique_sessions: 3,
                by_tool,
                errors_by_tool,
            },
            queries: QueriesView {
                total: 6,
                hits: 5,
                zero_results: 1,
                hit_rate: 0.833,
                followups: 2,
                followup_rate: 0.333,
                by_quality,
            },
            timings_ms: TimingsView {
                tool: tool_timings,
                stages: stage_timings,
            },
        };

        let mut by_project = std::collections::BTreeMap::new();
        by_project.insert("project-a".to_string(), view.clone());
        by_project.insert("project-b".to_string(), ProjectView::default());

        RuntimeSnapshot {
            since: fixed(2026, 1, 1, 0, 0, 0),
            project_id: "project-a".to_string(),
            persistence_failures: 0,
            view,
            by_project: Some(by_project),
        }
    }

    fn empty_runtime_snapshot() -> engramdb::telemetry::RuntimeSnapshot {
        engramdb::telemetry::RuntimeSnapshot {
            since: fixed(2026, 1, 1, 0, 0, 0),
            project_id: "project-empty".to_string(),
            persistence_failures: 0,
            view: engramdb::telemetry::ProjectView::default(),
            by_project: None,
        }
    }

    fn stats_with_runtime(rt: engramdb::telemetry::RuntimeSnapshot) -> Stats {
        Stats {
            total: 3,
            by_type: vec![(MemoryType::Decision, 2), (MemoryType::Convention, 1)],
            by_status: vec![(Status::Active, 3)],
            by_scope: vec![("services/api".to_string(), 2)],
            expired: 0,
            oldest: None,
            newest: None,
            avg_criticality: 0.75,
            runtime: Some(rt),
            hooks: None,
            top_used: None,
        }
    }

    #[test]
    fn print_runtime_pretty_drives_all_branches_via_stats_pretty() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Pretty), false, false);
        let stats = stats_with_runtime(fully_populated_runtime_snapshot());
        formatter.print_stats(&stats);
    }

    #[test]
    fn print_runtime_pretty_empty_snapshot_skips_optional_blocks() {
        // No by_tool, no queries, no timings, no by_project → every `if !x.is_empty()`
        // branch in print_runtime_pretty takes the False path.
        let formatter = OutputFormatter::new(Some(OutputFormat::Pretty), false, false);
        let stats = stats_with_runtime(empty_runtime_snapshot());
        formatter.print_stats(&stats);
    }

    #[test]
    fn print_runtime_plain_with_runtime_does_not_panic() {
        // print_stats_plain has its own runtime branch (cli/output.rs:741).
        let formatter = OutputFormatter::new(Some(OutputFormat::Plain), false, false);
        let stats = stats_with_runtime(fully_populated_runtime_snapshot());
        formatter.print_stats(&stats);
    }

    #[test]
    fn print_stats_json_serializes_runtime_payload() {
        let formatter = OutputFormatter::new(Some(OutputFormat::Json), false, false);
        let stats = stats_with_runtime(fully_populated_runtime_snapshot());
        // Lock the JSON output shape — the Stats `runtime` field carries
        // `#[serde(flatten)]`, so RuntimeSnapshot fields appear at the top
        // level of the Stats JSON. Dashboards reading `stats --json` see
        // since/project_id/usage/queries/timings_ms next to the static
        // memory counters.
        let json = serde_json::to_value(&stats).unwrap();
        assert!(json["since"].is_string(), "since must be at top level");
        assert!(
            json["project_id"].is_string(),
            "project_id must be at top level"
        );
        // ProjectView fields are doubly flattened via RuntimeSnapshot.
        assert!(json["usage"].is_object(), "usage must be top-level");
        assert!(json["queries"].is_object(), "queries must be top-level");
        assert!(
            json["timings_ms"].is_object(),
            "timings_ms must be top-level"
        );
        // Static stats fields still present.
        assert_eq!(json["total"], 3);
        // Drive the print path as well so the JSON branch of print_stats
        // executes.
        formatter.print_stats(&stats);
    }

    // ========================================
    // 9. format_ping_line formatter
    // ========================================

    /// `daemon status` and `stats --daemon` must emit the same schema. They
    /// used to build separate `json!` objects and drifted — `stats --daemon`
    /// was missing `ping_count` / `last_ping_secs_ago`. Both now go through
    /// [`daemon_status_json`], and this pins the keys so a future field is
    /// added in one place or not at all.
    #[test]
    fn daemon_status_json_has_stable_schema() {
        let status = engramdb::daemon::DaemonStatus {
            version: "4".to_string(),
            build: Some("0.9.0".to_string()),
            model_ids: vec!["embed=onnx/all-MiniLM-L12-v2-u8".to_string()],
            pid: 123,
            uptime_secs: 10,
            idle_secs: 1,
            bundles_loaded: 1,
            requests: engramdb::daemon::RequestCounts {
                embed: 1,
                classify: 2,
                rerank: 3,
                meta: 4,
                status: 5,
                title: 6,
                total: 21,
            },
            ping_count: 7,
            last_ping_secs_ago: Some(8),
        };
        let value = daemon_status_json(&status, std::path::Path::new("/tmp/d.sock"));
        let obj = value.as_object().expect("object");

        let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "build",
                "bundles_loaded",
                "idle_secs",
                "last_ping_secs_ago",
                "model_ids",
                "pid",
                "ping_count",
                "protocol",
                "requests",
                "running",
                "socket",
                "uptime_secs",
            ]
        );

        // `version` is presented as `protocol`; the raw wire spelling and the
        // flat counters must not leak through.
        assert_eq!(obj["protocol"], "4");
        assert!(!obj.contains_key("version"));
        assert!(!obj.contains_key("requests_embed"));
        assert_eq!(obj["requests"]["total"], 21);
        assert_eq!(obj["model_ids"][0], "embed=onnx/all-MiniLM-L12-v2-u8");
    }

    #[test]
    fn format_ping_line_with_last_ping_some() {
        let line = format_ping_line(2, Some(0));
        assert_eq!(line, "pings: 2 (last 0s ago)");
    }

    #[test]
    fn format_ping_line_with_last_ping_nonzero() {
        let line = format_ping_line(42, Some(12));
        assert_eq!(line, "pings: 42 (last 12s ago)");
    }

    #[test]
    fn format_ping_line_with_no_ping_yet() {
        let line = format_ping_line(0, None);
        assert_eq!(line, "pings: 0");
    }

    #[test]
    fn format_ping_line_count_nonzero_no_last() {
        // Should not happen in practice (last_ping is always set when count >
        // 0), but the formatter must not panic.
        let line = format_ping_line(5, None);
        assert_eq!(line, "pings: 5");
    }

    // =====================================================================
    // 10. The format matrix — every public renderer × pretty/json/plain
    //
    // These are the snapshots that make a layout change visible. They are
    // taken here rather than through the binary because every input is a
    // literal: pinned ids, pinned clocks, no store, no models, no temp paths.
    // That means the snapshots hold the real rendered bytes with nothing
    // redacted, so a reviewer reads the actual output instead of a field of
    // placeholders.
    //
    // The binary-level counterparts live in `tests/cli/snapshot/`, which
    // covers what this layer structurally cannot: exit codes, stream routing
    // through a real pipe, and clap's own errors.
    // =====================================================================

    /// A memory with every optional field populated.
    ///
    /// The plain/pretty renderers skip absent fields, so [`test_memory`]
    /// alone exercises only the "everything is None" layout — this is the
    /// other end of that.
    fn rich_memory() -> Memory {
        use engramdb::types::{Decay, DecayStrategy, Epistemic, Generality, Validity};

        Memory {
            id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            type_: MemoryType::Hazard,
            // Off-diagonal from the type default, so `epistemic_tags` renders
            // a class tag.
            epistemic: Epistemic::Observation,
            valid_while: Some(Validity {
                premise: Some("while ort is pinned to rc.12".to_string()),
                invalidated_by: vec!["Cargo.lock".to_string(), "build.rs".to_string()],
                origin_task: Some("daemon-perf".to_string()),
                generality: Generality::Task,
                derived_from: vec!["550e8400-e29b-41d4-a716-446655440000".to_string()],
            }),
            valid_from: Some(fixed(2025, 12, 1, 0, 0, 0)),
            // Well in the past, so the tag is a tombstone (`invalidated`)
            // rather than a schedule, no matter when the suite runs.
            invalidated_at: Some(fixed(2020, 6, 15, 12, 0, 0)),
            superseded_by: Some("018f2a1b-3c4d-7e5f-8a9b-000000000099".to_string()),
            summary: "Blocking calls deadlock the daemon".to_string(),
            title: Some("daemon-deadlock".to_string()),
            content: "A blocking call on the async runtime stalls every session.".to_string(),
            details: Some("Reproduced twice under load.".to_string()),
            physical: vec![
                "src/daemon/server.rs".to_string(),
                "src/daemon/*.rs".to_string(),
            ],
            logical: vec!["daemon.runtime".to_string(), "perf".to_string()],
            tags: vec!["async".to_string(), "deadlock".to_string()],
            criticality: 0.95,
            decay: Some(Decay {
                strategy: DecayStrategy::Exponential,
                half_life: Some(chrono::TimeDelta::seconds(86_400)),
                ttl: Some(chrono::TimeDelta::seconds(604_800)),
                floor: 0.1,
            }),
            provenance: Provenance::agent("claude"),
            // Deliberately not the provenance session: this fixture is the
            // "every optional field populated" end of the matrix, and the two
            // differing is the case `source_sessions` exists for — a memory
            // mined out of an older transcript.
            source_sessions: vec!["b2c3d4e5-6789-4abc-8def-0123456789ab".to_string()],
            confidence: 0.65,
            supersedes: vec!["018f2a1b-3c4d-7e5f-8a9b-000000000011".to_string()],
            status: Status::Active,
            visibility: Visibility::Personal,
            audience: Some(vec!["__g_abcdef012345".to_string()]),
            challenges: vec![],
            links: vec![],
            verified_at: Some(fixed(2026, 2, 3, 4, 5, 6)),
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            updated_at: fixed(2026, 1, 3, 4, 5, 6),
            accessed_at: fixed(2026, 1, 4, 5, 6, 7),
            expires_at: Some(fixed(2027, 1, 1, 0, 0, 0)),
            handoff: None,
            predecessors: vec![],
            successors: vec![],
            loaded_by_sessions: vec![],
            closed_at: None,
            closed_reason: None,
        }
    }

    fn project_info() -> ProjectInfoOutput {
        ProjectInfoOutput {
            project_id: "0123456789abcdef".to_string(),
            project_name: "engramdb".to_string(),
            project_path: "/w/engramdb".to_string(),
            memory_count: 42,
            logical_scopes: vec!["daemon".to_string(), "retrieval".to_string()],
            created_at: fixed(2026, 1, 2, 3, 4, 5),
            parent_project_id: None,
        }
    }

    // ---- messages -------------------------------------------------------

    #[test]
    fn snap_print_message() {
        snap_formats("message", |f| f.print_message("a plain message"));
    }

    #[test]
    fn snap_print_success() {
        snap_formats("success", |f| f.print_success("it worked"));
    }

    #[test]
    fn snap_print_error() {
        snap_formats("error", |f| f.print_error("it did not work"));
    }

    #[test]
    fn snap_print_warning() {
        snap_formats("warning", |f| f.print_warning("proceed with care"));
    }

    /// Hints are suppressed in JSON (they would corrupt the single document),
    /// which is exactly the kind of per-format divergence worth pinning.
    #[test]
    fn snap_print_hint() {
        snap_formats("hint", |f| f.print_hint("try --force"));
    }

    // ---- a single memory ------------------------------------------------

    #[test]
    fn snap_memory_minimal() {
        snap_formats("memory_minimal", |f| f.print_memory(&test_memory()));
    }

    #[test]
    fn snap_memory_rich() {
        snap_formats("memory_rich", |f| f.print_memory(&rich_memory()));
    }

    #[test]
    fn snap_memory_full() {
        snap_formats("memory_full", |f| f.print_memory_full(&rich_memory()));
    }

    // ---- search / retrieval ---------------------------------------------

    #[test]
    fn snap_search_results() {
        let results = vec![
            ScoredMemory {
                memory: test_memory(),
                score: 0.85,
                score_breakdown: test_score_breakdown(),
            },
            ScoredMemory {
                memory: rich_memory(),
                score: 0.42,
                score_breakdown: test_score_breakdown(),
            },
        ];
        snap_formats("search_results", |f| f.print_search_results(&results));
    }

    #[test]
    fn snap_search_results_empty() {
        snap_formats("search_results_empty", |f| f.print_search_results(&[]));
    }

    fn retrieval_result() -> RetrievalResult {
        RetrievalResult {
            memories: vec![
                ScoredMemory {
                    memory: test_memory(),
                    score: 0.85,
                    score_breakdown: test_score_breakdown(),
                },
                ScoredMemory {
                    memory: rich_memory(),
                    score: 0.42,
                    score_breakdown: test_score_breakdown(),
                },
            ],
            total: 7,
            retrieval_quality: "full".to_string(),

            dropped_below_threshold: 0,
        }
    }

    #[test]
    fn snap_retrieval_result_with_scores() {
        snap_formats("retrieval_with_scores", |f| {
            f.print_retrieval_result(&retrieval_result(), true)
        });
    }

    #[test]
    fn snap_retrieval_result_without_scores() {
        snap_formats("retrieval_without_scores", |f| {
            f.print_retrieval_result(&retrieval_result(), false)
        });
    }

    /// Phase-5 graph/usage components and a link-expanded result: the `via`
    /// line shows with or without scores, the components only with them.
    fn graph_retrieval_result() -> RetrievalResult {
        let mut hit = test_score_breakdown();
        hit.contradicts_penalty = Some(0.1);
        hit.contradicted_by = vec!["018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string()];
        hit.supports_multiplier = Some(1.05);
        hit.supported_by = vec!["0190aaaa-bbbb-7ccc-8ddd-eeeeffff0000".to_string()];
        hit.usage_multiplier = Some(1.18);
        let mut nb = test_score_breakdown();
        nb.final_score = 0.375;
        nb.via = Some(engramdb::scoring::LinkVia {
            from: test_memory().id,
            kind: engramdb::types::LinkKind::Supports,
        });
        RetrievalResult {
            memories: vec![
                ScoredMemory {
                    memory: test_memory(),
                    score: 0.75,
                    score_breakdown: hit,
                },
                ScoredMemory {
                    memory: rich_memory(),
                    score: 0.375,
                    score_breakdown: nb,
                },
            ],
            total: 2,
            retrieval_quality: "keyword_only".to_string(),
            dropped_below_threshold: 0,
        }
    }

    #[test]
    fn snap_retrieval_result_graph_with_scores() {
        snap_formats("retrieval_graph_with_scores", |f| {
            f.print_retrieval_result(&graph_retrieval_result(), true)
        });
    }

    #[test]
    fn snap_retrieval_result_graph_without_scores() {
        snap_formats("retrieval_graph_without_scores", |f| {
            f.print_retrieval_result(&graph_retrieval_result(), false)
        });
    }

    #[test]
    fn snap_retrieval_result_empty() {
        let empty = RetrievalResult {
            memories: vec![],
            total: 0,
            retrieval_quality: "scope_only".to_string(),

            dropped_below_threshold: 0,
        };
        snap_formats("retrieval_empty", |f| {
            f.print_retrieval_result(&empty, true)
        });
    }

    // ---- list -----------------------------------------------------------

    fn index_entries() -> Vec<IndexFilterable> {
        let mut second = test_index_entry();
        second.id = "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string();
        second.type_ = MemoryType::Hazard;
        second.epistemic = engramdb::types::Epistemic::Observation;
        second.summary = "Blocking calls deadlock the daemon".to_string();
        second.tags = vec!["async".to_string()];
        second.criticality = 0.95;
        second.invalidated_at = Some(fixed(2020, 6, 15, 12, 0, 0));
        vec![test_index_entry(), second]
    }

    #[test]
    fn snap_memory_list() {
        snap_formats("memory_list", |f| {
            f.print_memory_list(&index_entries(), false)
        });
    }

    #[test]
    fn snap_memory_list_verbose() {
        snap_formats("memory_list_verbose", |f| {
            f.print_memory_list(&index_entries(), true)
        });
    }

    #[test]
    fn snap_memory_list_empty() {
        snap_formats("memory_list_empty", |f| f.print_memory_list(&[], true));
    }

    // ---- stats ----------------------------------------------------------

    fn hook_stats_fixture(skipped_lines: u64) -> engramdb::telemetry::hooks::HookStatsView {
        use engramdb::telemetry::hooks::{HookStatsView, HookTimingStats};
        let mut by_hook = std::collections::BTreeMap::new();
        by_hook.insert(
            "pre-tool-use".to_string(),
            HookTimingStats {
                calls: 120,
                errors: 0,
                avg: 14.2,
                p50: 11.0,
                p95: 30.5,
                p99: 61.3,
                by_path: [
                    (
                        "daemon".to_string(),
                        engramdb::telemetry::hooks::PathTimingStats {
                            calls: 100,
                            errors: 0,
                            avg: 12.1,
                            p50: 10.2,
                            p95: 22.0,
                            p99: 30.4,
                        },
                    ),
                    (
                        "in_process".to_string(),
                        engramdb::telemetry::hooks::PathTimingStats {
                            calls: 20,
                            errors: 0,
                            avg: 24.7,
                            p50: 21.5,
                            p95: 55.0,
                            p99: 61.3,
                        },
                    ),
                ]
                .into_iter()
                .collect(),
            },
        );
        by_hook.insert(
            "user-prompt-submit".to_string(),
            HookTimingStats {
                calls: 8,
                errors: 2,
                avg: 301.4,
                p50: 290.0,
                p95: 410.2,
                p99: 410.2,
                by_path: [(
                    "daemon".to_string(),
                    engramdb::telemetry::hooks::PathTimingStats {
                        calls: 8,
                        errors: 2,
                        avg: 301.4,
                        p50: 290.0,
                        p95: 410.2,
                        p99: 410.2,
                    },
                )]
                .into_iter()
                .collect(),
            },
        );
        HookStatsView {
            since: Some(fixed(2026, 10, 1, 9, 30, 0)),
            by_hook,
            skipped_lines,
        }
    }

    fn usage_counts(
        fetched: u64,
        injected: u64,
        returned: u64,
    ) -> engramdb::ops::usage::UsageCounts {
        engramdb::ops::usage::UsageCounts {
            returned,
            injected,
            fetched,
            returned_sessions: returned.min(2),
            injected_sessions: injected.min(1),
            last_returned_at: (returned > 0).then(|| fixed(2026, 10, 30, 9, 15, 0)),
            last_injected_at: (injected > 0).then(|| fixed(2026, 11, 1, 14, 0, 0)),
            last_fetched_at: (fetched > 0).then(|| fixed(2026, 11, 2, 8, 30, 0)),
            updated: 2,
            challenged: 1,
            last_written_at: Some(fixed(2026, 10, 20, 12, 0, 0)),
        }
    }

    #[test]
    fn snap_stats_with_top_used() {
        let stats = Stats {
            total: 3,
            by_type: vec![(MemoryType::Decision, 3)],
            by_status: vec![(Status::Active, 3)],
            by_scope: vec![],
            expired: 0,
            oldest: None,
            newest: None,
            avg_criticality: 0.5,
            runtime: None,
            hooks: None,
            top_used: Some(TopUsedView {
                by: engramdb::ops::UsageSort::Fetched,
                memories: vec![
                    engramdb::ops::TopMemory {
                        memory_id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
                        summary: Some("Blocking calls deadlock the daemon".to_string()),
                        counts: usage_counts(4, 12, 3),
                    },
                    engramdb::ops::TopMemory {
                        memory_id: "018f2a1b-0000-7e5f-8a9b-0c1d2e3f4a5c".to_string(),
                        summary: None,
                        counts: usage_counts(0, 1, 0),
                    },
                ],
            }),
        };
        snap_formats("stats_with_top_used", |f| f.print_stats(&stats));
    }

    #[test]
    fn snap_stats_with_top_used_empty() {
        let stats = Stats {
            total: 0,
            by_type: vec![],
            by_status: vec![],
            by_scope: vec![],
            expired: 0,
            oldest: None,
            newest: None,
            avg_criticality: 0.0,
            runtime: None,
            hooks: None,
            top_used: Some(TopUsedView {
                by: engramdb::ops::UsageSort::Injected,
                memories: vec![],
            }),
        };
        snap_formats("stats_with_top_used_empty", |f| f.print_stats(&stats));
    }

    fn memory_usage_report(active: bool) -> engramdb::ops::MemoryUsageReport {
        let today = fixed(2026, 11, 3, 0, 0, 0).date_naive();
        let mut daily: Vec<engramdb::ops::usage::DailyUsage> = (0..30)
            .rev()
            .map(|back| engramdb::ops::usage::DailyUsage {
                day: today - chrono::Duration::days(back),
                ..Default::default()
            })
            .collect();
        let counts = if active {
            daily[27].returned = 3;
            daily[28].injected = 12;
            daily[29].fetched = 4;
            daily[29].writes = 1;
            usage_counts(4, 12, 3)
        } else {
            engramdb::ops::usage::UsageCounts::default()
        };
        engramdb::ops::MemoryUsageReport {
            memory_id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            summary: "Blocking calls deadlock the daemon".to_string(),
            store_id: "a1b2c3d4e5f60718".to_string(),
            counts,
            daily,
        }
    }

    #[test]
    fn snap_memory_usage() {
        let report = memory_usage_report(true);
        snap_formats("memory_usage", |f| f.print_memory_usage(&report));
    }

    // ---- edges -----------------------------------------------------------

    fn edge_view(
        direction: Direction,
        other: &str,
        kind: engramdb::ops::links::LinkKind,
        state: EdgeState,
    ) -> EdgeView {
        use engramdb::ops::links::{LinkOrigin, LinkStatus};
        EdgeView {
            direction,
            other_id: other.to_string(),
            other_store: None,
            other_summary: Some("Custom CA breaks webpki downloads".to_string()),
            symmetric: kind.is_symmetric(),
            kind,
            confidence: 1.0,
            origin: LinkOrigin::Human,
            status: LinkStatus::Confirmed,
            created_at: fixed(2026, 10, 30, 9, 15, 0),
            note: None,
            state,
            successor: None,
        }
    }

    /// One edge of every shape the renderer distinguishes: directed out and
    /// in, symmetric, cross-store unchecked, an invalidated end with its
    /// successor, a proposed agent edge with a note, and a hidden count.
    fn links_view() -> LinksView {
        use engramdb::ops::links::{LinkKind, LinkOrigin, LinkStatus};
        let other = "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b";
        let mut supports = edge_view(Direction::Out, other, LinkKind::Supports, EdgeState::Live);
        supports.note = Some("measured on the sandbox\nsecond line".to_string());
        let mut contradicts = edge_view(
            Direction::In,
            "018f2a1b-0000-7e5f-8a9b-0c1d2e3f4a5c",
            LinkKind::Contradicts,
            EdgeState::Live,
        );
        contradicts.origin = LinkOrigin::Agent;
        contradicts.status = LinkStatus::Proposed;
        contradicts.confidence = 0.6;
        contradicts.note = Some("webpki rejects the gateway CA".to_string());
        let mut foreign = edge_view(
            Direction::Out,
            "018f2a1b-1111-7e5f-8a9b-0c1d2e3f4a5d",
            LinkKind::RelatedTo,
            EdgeState::Unknown,
        );
        foreign.other_store = Some("__g_0123456789ab".to_string());
        foreign.other_summary = None;
        let mut derived = edge_view(
            Direction::In,
            "018f2a1b-2222-7e5f-8a9b-0c1d2e3f4a5e",
            LinkKind::DerivedFrom,
            EdgeState::Invalidated,
        );
        derived.successor = Some("018f2a1b-3333-7e5f-8a9b-0c1d2e3f4a5f".to_string());
        LinksView {
            id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            outbound: vec![foreign, supports],
            inbound: vec![contradicts, derived],
            hidden: 2,
        }
    }

    fn empty_links_view() -> LinksView {
        LinksView {
            id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            outbound: vec![],
            inbound: vec![],
            hidden: 0,
        }
    }

    #[test]
    fn snap_links() {
        let view = links_view();
        snap_formats("links", |f| f.print_links(&view));
    }

    #[test]
    fn snap_links_empty() {
        let view = empty_links_view();
        snap_formats("links_empty", |f| f.print_links(&view));
    }

    #[test]
    fn snap_memory_with_links() {
        let view = links_view();
        snap_formats("memory_with_links", |f| {
            f.print_memory_with_links(&test_memory(), Some(&view))
        });
    }

    /// No edges at all: `get`'s text formats render exactly what they did
    /// before edges existed (Json always carries `edges`; see
    /// `snap_memory_with_no_links_json`).
    #[test]
    fn memory_without_links_renders_as_before() {
        let view = empty_links_view();
        for format in [OutputFormat::Pretty, OutputFormat::Plain] {
            let (with, cap_with) = OutputFormatter::capturing(format);
            with.print_memory_with_links(&rich_memory(), Some(&view));
            let (without, cap_without) = OutputFormatter::capturing(format);
            without.print_memory(&rich_memory());
            assert_eq!(
                cap_with.transcript(),
                cap_without.transcript(),
                "{format:?}"
            );
        }
    }

    #[test]
    fn snap_memory_with_no_links_json() {
        let view = empty_links_view();
        let (f, cap) = OutputFormatter::capturing(OutputFormat::Json);
        f.print_memory_with_links(&test_memory(), Some(&view));
        snap("memory_with_no_links__json", cap.transcript());
    }

    #[test]
    fn snap_link_results() {
        use engramdb::ops::links::{LinkKind, LinkResult, LinkStatus, UnlinkResult};
        let linked = LinkResult {
            owner_id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            src_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            dst_id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            dst_store: None,
            kind: LinkKind::Duplicates,
            status: LinkStatus::Confirmed,
            created: true,
            target_state: EdgeState::Live,
            stored_note: Some(
                "stored on 018f2a1b-3c4d (personal): a committed file must not name a personal memory"
                    .to_string(),
            ),
        };
        let updated = LinkResult {
            created: false,
            status: LinkStatus::Rejected,
            kind: LinkKind::Supports,
            dst_store: Some("__global_store__".to_string()),
            target_state: EdgeState::Unknown,
            stored_note: None,
            ..linked.clone()
        };
        let unlinked = UnlinkResult {
            owner_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            src_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            dst_id: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            kind: LinkKind::Supersedes,
            reopened: true,
        };
        let resolved = engramdb::ops::links::ContradictionOutcome {
            a: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            b: "018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string(),
            outcome: "superseded",
            winner: Some("018f2a1b-3c4d-7e5f-8a9b-0c1d2e3f4a5b".to_string()),
            loser: Some("550e8400-e29b-41d4-a716-446655440000".to_string()),
        };
        let both = engramdb::ops::links::ContradictionOutcome {
            outcome: "confirmed",
            winner: None,
            loser: None,
            ..resolved.clone()
        };
        snap_formats("link_results", |f| {
            f.print_link_result(&linked);
            f.print_link_result(&updated);
            f.print_unlink_result(&unlinked);
            f.print_contradiction_outcome(&resolved);
            f.print_contradiction_outcome(&both);
        });
    }

    /// The edge views are colourless, like the usage view.
    #[test]
    fn snap_color_links_stay_plain() {
        let view = links_view();
        assert_never_styled("links", OutputFormat::Pretty, |f| f.print_links(&view));
    }

    /// `get` keeps the memory's own styling; the edge rows below it add none.
    #[test]
    fn snap_color_memory_with_links() {
        let view = links_view();
        snap_colored("memory_with_links", |f| {
            f.print_memory_with_links(&test_memory(), Some(&view))
        });
    }

    #[test]
    fn snap_memory_usage_unused() {
        let report = memory_usage_report(false);
        snap_formats("memory_usage_unused", |f| f.print_memory_usage(&report));
    }

    #[test]
    fn snap_stats_with_hooks() {
        let stats = Stats {
            total: 1,
            by_type: vec![(MemoryType::Decision, 1)],
            by_status: vec![(Status::Active, 1)],
            by_scope: vec![],
            expired: 0,
            oldest: None,
            newest: None,
            avg_criticality: 0.5,
            runtime: None,
            hooks: Some(hook_stats_fixture(0)),
            top_used: None,
        };
        snap_formats("stats_with_hooks", |f| f.print_stats(&stats));
    }

    #[test]
    fn snap_stats_with_hooks_and_skipped_lines() {
        let stats = Stats {
            total: 0,
            by_type: vec![],
            by_status: vec![],
            by_scope: vec![],
            expired: 0,
            oldest: None,
            newest: None,
            avg_criticality: 0.0,
            runtime: None,
            hooks: Some(hook_stats_fixture(3)),
            top_used: None,
        };
        snap_formats("stats_with_hooks_skipped", |f| f.print_stats(&stats));
    }

    #[test]
    fn snap_stats_without_runtime() {
        let stats = Stats {
            total: 3,
            by_type: vec![(MemoryType::Decision, 2), (MemoryType::Convention, 1)],
            by_status: vec![(Status::Active, 3)],
            by_scope: vec![("services/api".to_string(), 2)],
            expired: 1,
            oldest: Some(fixed(2025, 1, 1, 0, 0, 0)),
            newest: Some(fixed(2026, 1, 1, 0, 0, 0)),
            avg_criticality: 0.75,
            runtime: None,
            hooks: None,
            top_used: None,
        };
        snap_formats("stats_plain_counts", |f| f.print_stats(&stats));
    }

    #[test]
    fn snap_stats_with_full_runtime() {
        snap_formats("stats_with_runtime", |f| {
            f.print_stats(&stats_with_runtime(fully_populated_runtime_snapshot()))
        });
    }

    #[test]
    fn snap_stats_with_empty_runtime() {
        snap_formats("stats_with_empty_runtime", |f| {
            f.print_stats(&stats_with_runtime(empty_runtime_snapshot()))
        });
    }

    // ---- projects -------------------------------------------------------

    #[test]
    fn snap_project_info() {
        snap_formats("project_info", |f| f.print_project_info(&project_info()));
    }

    #[test]
    fn snap_project_info_with_parent() {
        let mut info = project_info();
        info.parent_project_id = Some("fedcba9876543210".to_string());
        snap_formats("project_info_with_parent", |f| f.print_project_info(&info));
    }

    fn project_entries() -> Vec<ProjectListOutput> {
        vec![
            ProjectListOutput {
                project_id: "0123456789abcdef".to_string(),
                project_path: "/w/engramdb".to_string(),
                exists: true,
                parent_project_id: None,
            },
            // A worktree child: nests under its parent with a `↳` marker.
            ProjectListOutput {
                project_id: "fedcba9876543210".to_string(),
                project_path: "/w/engramdb-wt".to_string(),
                exists: true,
                parent_project_id: Some("0123456789abcdef".to_string()),
            },
            // A registered path that is gone: renders the `missing` status.
            ProjectListOutput {
                project_id: "aaaabbbbccccdddd".to_string(),
                project_path: "/w/deleted".to_string(),
                exists: false,
                parent_project_id: None,
            },
        ]
    }

    /// Grouping is a layout decision with three distinct shapes — a header
    /// above every directory, headers only where a directory holds more than
    /// one project, and no headers at all — so each gets its own snapshot.
    #[test]
    fn snap_project_list_grouping_always() {
        snap_formats("project_list_always", |f| {
            f.print_project_list(&project_entries(), ProjectListGrouping::Always)
        });
    }

    #[test]
    fn snap_project_list_grouping_auto() {
        snap_formats("project_list_auto", |f| {
            f.print_project_list(&project_entries(), ProjectListGrouping::Auto)
        });
    }

    #[test]
    fn snap_project_list_grouping_none() {
        snap_formats("project_list_none", |f| {
            f.print_project_list(&project_entries(), ProjectListGrouping::None)
        });
    }

    #[test]
    fn snap_project_list_empty() {
        snap_formats("project_list_empty", |f| {
            f.print_project_list(&[], ProjectListGrouping::Auto)
        });
    }

    #[test]
    fn snap_aggregate_stats() {
        let stats = AggregateStatsOutput {
            total_projects: 3,
            reachable_projects: 2,
            total_memories: 128,
            by_type: vec![(MemoryType::Decision, 80), (MemoryType::Hazard, 48)],
        };
        snap_formats("aggregate_stats", |f| f.print_aggregate_stats(&stats));
    }

    // ---- harvest --------------------------------------------------------

    /// Two sessions covering the renderer's optional branches between them.
    ///
    /// The first has everything — branch, prompt preview, plural turn count —
    /// and is already harvested; the second has no branch, no prompt and
    /// exactly one turn, which is the only way to reach the singular "1 turn"
    /// and the skipped preview line.
    fn harvest_sessions() -> Vec<HarvestSessionOutput> {
        vec![
            HarvestSessionOutput {
                session_id: "019fd0b6-ae1c-72c2-9f4e-2b7c8d1e0a35".to_string(),
                harness: None,
                cwd: Some("/w/engramdb".to_string()),
                git_branch: Some("feat/harvest".to_string()),
                started_at: Some(fixed(2026, 3, 4, 9, 0, 0)),
                ended_at: Some(fixed(2026, 3, 4, 10, 30, 0)),
                user_turns: 12,
                assistant_turns: 31,
                bytes: 184_320,
                first_prompt: Some("Why does the daemon reap while a session is open?".to_string()),
                already_harvested: true,
            },
            HarvestSessionOutput {
                session_id: "019fd0c1-4d2a-7b31-8e60-5a9f3c2d1b47".to_string(),
                harness: None,
                cwd: Some("/w/engramdb".to_string()),
                git_branch: None,
                started_at: Some(fixed(2026, 3, 5, 14, 15, 0)),
                ended_at: Some(fixed(2026, 3, 5, 14, 20, 0)),
                user_turns: 1,
                assistant_turns: 2,
                bytes: 4_096,
                first_prompt: None,
                already_harvested: false,
            },
        ]
    }

    /// Another harness's session names it; Claude Code's rows do not.
    #[test]
    fn a_session_of_another_harness_is_labelled() {
        let mut sessions = harvest_sessions();
        sessions[1].harness = Some("antigravity".to_string());
        let (f, buf) = OutputFormatter::capturing(OutputFormat::Plain);
        f.print_harvest_sessions(&sessions, &harvest_scope());
        let text = buf.stdout();
        assert_eq!(text.matches("antigravity").count(), 1, "{text}");
        assert!(text.contains("1 turn  antigravity"), "{text}");
    }

    fn harvest_scope() -> Vec<std::path::PathBuf> {
        vec![
            std::path::PathBuf::from("/w/engramdb"),
            std::path::PathBuf::from("/w/engramdb-worktree"),
        ]
    }

    #[test]
    fn snap_harvest_sessions() {
        snap_formats("harvest_sessions", |f| {
            f.print_harvest_sessions(&harvest_sessions(), &harvest_scope())
        });
    }

    /// The empty case is a different renderer path, not a shorter one: it
    /// echoes the searched scope and points at `--include-harvested` /
    /// `--all-projects` / the ledger, because "no sessions" is otherwise
    /// indistinguishable from a scope that resolved somewhere unexpected.
    #[test]
    fn snap_harvest_sessions_empty() {
        snap_formats("harvest_sessions_empty", |f| {
            f.print_harvest_sessions(&[], &harvest_scope())
        });
    }

    /// A session whose id and prompt carry an ANSI reset and a newline.
    ///
    /// Transcript text is the one thing this renderer prints that a third
    /// party wrote — a prompt is whatever was typed or pasted into Claude
    /// Code — so the sanitizer standing between it and the terminal is load
    /// bearing, and this is the case that pins it.
    #[test]
    fn snap_harvest_sessions_hostile_text() {
        let sessions = vec![HarvestSessionOutput {
            session_id: "019fd0b6-ae1c\u{1b}[0m-72c2-9f4e-2b7c8d1e0a35".to_string(),
            harness: None,
            cwd: None,
            git_branch: Some("main\u{1b}[31m".to_string()),
            started_at: None,
            ended_at: None,
            user_turns: 3,
            assistant_turns: 4,
            bytes: 2_048,
            first_prompt: Some(
                "first line\nSECOND LINE\u{1b}[0m pretending to be output".to_string(),
            ),
            already_harvested: false,
        }];
        snap_formats("harvest_sessions_hostile_text", |f| {
            f.print_harvest_sessions(&sessions, &[])
        });
    }

    // ---- doctor ---------------------------------------------------------

    #[test]
    fn snap_environment_doctor() {
        snap_formats("environment_doctor", |f| {
            f.print_environment_doctor(&doctor_result_with_all_statuses())
        });
    }

    #[test]
    fn snap_environment_doctor_minimal() {
        snap_formats("environment_doctor_minimal", |f| {
            f.print_environment_doctor(&test_environment_doctor_result())
        });
    }

    // =====================================================================
    // 11. The colour matrix
    //
    // Pretty is the only format that styles, so these are single-format
    // rather than a three-way sweep — the json/plain bytes are already
    // pinned above and re-taking them under a colour override would assert
    // the same thing twice. Each case reuses the fixture its uncoloured twin
    // uses, so `<case>__pretty.snap` and `<case>__pretty_color.snap` sit side
    // by side and diff as "same layout, plus styling".
    //
    // This is a tier-1-only concern. `OutputFormatter::new` checks `is_tty`
    // itself, before owo-colors is consulted, so no environment variable can
    // make the real binary emit colour into a pipe — a tier-2 colour case
    // would need a PTY harness to re-test rendering that is entirely in this
    // file. The tier-2 direction that *is* worth having is the negative one,
    // and its snapshots already carry it: any escape leaking to a pipe would
    // show up there.
    // =====================================================================

    #[test]
    fn ansi_to_tags_names_the_style_it_closes() {
        // The two reset codes in play: `39` ends a foreground colour, `0`
        // ends bold/dim. Both have to resolve to the style they close.
        assert_eq!(ansi_to_tags("\u{1b}[32mx\u{1b}[39m"), "<green>x</green>");
        assert_eq!(ansi_to_tags("\u{1b}[1mh\u{1b}[0m"), "<bold>h</bold>");
        assert_eq!(ansi_to_tags("\u{1b}[2md\u{1b}[0m"), "<dim>d</dim>");
        // Two independently styled spans on one line — the shape almost every
        // renderer here produces.
        assert_eq!(
            ansi_to_tags("\u{1b}[36mid\u{1b}[39m \u{1b}[33mDecision\u{1b}[39m"),
            "<cyan>id</cyan> <yellow>Decision</yellow>"
        );
        assert_eq!(ansi_to_tags("no escapes here"), "no escapes here");
        // An unrecognized code keeps its number rather than vanishing.
        assert_eq!(ansi_to_tags("\u{1b}[7mv\u{1b}[0m"), "<sgr7>v</sgr7>");
    }

    // ---- messages -------------------------------------------------------

    #[test]
    fn snap_color_success() {
        snap_colored("success", |f| f.print_success("it worked"));
    }

    /// Errors and warnings style *stderr*, so the escapes have to show up on
    /// the second half of the transcript.
    #[test]
    fn snap_color_error() {
        snap_colored("error", |f| f.print_error("it did not work"));
    }

    #[test]
    fn snap_color_warning() {
        snap_colored("warning", |f| f.print_warning("proceed with care"));
    }

    #[test]
    fn snap_color_hint() {
        snap_colored("hint", |f| f.print_hint("try --force"));
    }

    /// `print_message` is the one message renderer with no styled branch.
    #[test]
    fn snap_color_message_stays_plain() {
        assert_never_styled("message", OutputFormat::Pretty, |f| {
            f.print_message("a plain message")
        });
    }

    // ---- a single memory ------------------------------------------------

    #[test]
    fn snap_color_memory_rich() {
        snap_colored("memory_rich", |f| f.print_memory(&rich_memory()));
    }

    // ---- search / retrieval ---------------------------------------------

    #[test]
    fn snap_color_search_results() {
        let results = vec![
            ScoredMemory {
                memory: test_memory(),
                score: 0.85,
                score_breakdown: test_score_breakdown(),
            },
            ScoredMemory {
                memory: rich_memory(),
                score: 0.42,
                score_breakdown: test_score_breakdown(),
            },
        ];
        snap_colored("search_results", |f| f.print_search_results(&results));
    }

    /// `--show-scores` picks a different styled branch, not just an extra
    /// column, so both are taken.
    #[test]
    fn snap_color_retrieval_with_scores() {
        snap_colored("retrieval_with_scores", |f| {
            f.print_retrieval_result(&retrieval_result(), true)
        });
    }

    #[test]
    fn snap_color_retrieval_without_scores() {
        snap_colored("retrieval_without_scores", |f| {
            f.print_retrieval_result(&retrieval_result(), false)
        });
    }

    // ---- list -----------------------------------------------------------

    #[test]
    fn snap_color_memory_list() {
        snap_colored("memory_list", |f| {
            f.print_memory_list(&index_entries(), false)
        });
    }

    /// The verbose detail lines are colourless even in Pretty; the entry
    /// lines above them are not. Pinning the verbose case keeps that split
    /// visible.
    #[test]
    fn snap_color_memory_list_verbose() {
        snap_colored("memory_list_verbose", |f| {
            f.print_memory_list(&index_entries(), true)
        });
    }

    // ---- stats ----------------------------------------------------------

    /// Stats renders no colour at all, in either the counters or the runtime
    /// block — the densest colourless renderer, and the easiest one to start
    /// styling by accident.
    #[test]
    fn snap_color_stats_stays_plain() {
        assert_never_styled("stats_with_runtime", OutputFormat::Pretty, |f| {
            f.print_stats(&stats_with_runtime(fully_populated_runtime_snapshot()))
        });
    }

    /// The usage views are colourless like the rest of stats.
    #[test]
    fn snap_color_memory_usage_stays_plain() {
        let report = memory_usage_report(true);
        assert_never_styled("memory_usage", OutputFormat::Pretty, |f| {
            f.print_memory_usage(&report)
        });
    }

    // ---- projects -------------------------------------------------------

    #[test]
    fn snap_color_project_info() {
        snap_colored("project_info", |f| f.print_project_info(&project_info()));
    }

    #[test]
    fn snap_color_project_info_with_parent() {
        let mut info = project_info();
        info.parent_project_id = Some("fedcba9876543210".to_string());
        snap_colored("project_info_with_parent", |f| f.print_project_info(&info));
    }

    /// `Always` grouping is the case that renders every styled element the
    /// project tree has: a dimmed directory header, cyan ids, and the red
    /// `missing` status on the entry whose path is gone.
    #[test]
    fn snap_color_project_list() {
        snap_colored("project_list_always", |f| {
            f.print_project_list(&project_entries(), ProjectListGrouping::Always)
        });
    }

    /// The regression this pair exists for: `print_project_list` runs Pretty
    /// and Plain through one `render_project_line`, which used to consult
    /// `use_color` alone — so `--format plain` on a terminal came out
    /// coloured, against the contract at the top of this module. Plain must
    /// produce the same tree with no styling.
    #[test]
    fn snap_color_project_list_plain_is_never_styled() {
        assert_never_styled("project_list_always", OutputFormat::Plain, |f| {
            f.print_project_list(&project_entries(), ProjectListGrouping::Always)
        });
    }

    // ---- harvest --------------------------------------------------------

    /// Cyan session id, dimmed prompt preview.
    #[test]
    fn snap_color_harvest_sessions() {
        snap_colored("harvest_sessions", |f| {
            f.print_harvest_sessions(&harvest_sessions(), &harvest_scope())
        });
    }

    /// The same pairing as `print_project_list`, and it caught the same bug.
    /// `print_harvest_sessions` shares one body between Pretty and Plain —
    /// Json returns early — and it reached the id and the preview through
    /// `use_color`, which excludes only Json. `--format plain` on a terminal
    /// therefore came out coloured. It reads `styled()` now, and this is what
    /// holds it there.
    #[test]
    fn snap_color_harvest_sessions_plain_is_never_styled() {
        assert_never_styled("harvest_sessions", OutputFormat::Plain, |f| {
            f.print_harvest_sessions(&harvest_sessions(), &harvest_scope())
        });
    }

    // ---- doctor ---------------------------------------------------------

    /// The richest styled renderer: bold section headers, a per-status icon
    /// colour, dimmed info rows and detail lines, and blue hints — in both
    /// the section and subsection loops, which style independently.
    #[test]
    fn snap_color_environment_doctor() {
        snap_colored("environment_doctor", |f| {
            f.print_environment_doctor(&doctor_result_with_all_statuses())
        });
    }
}
