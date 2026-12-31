//! Which directory a conversation ran in, from agy's summary database.
//!
//! The database belongs to a program that may be running, so it is opened
//! read-only, and never in a way that creates a file next to it.

use rusqlite::{Connection, OpenFlags, Row};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The database, in agy's data directory.
pub const SUMMARY_DB: &str = "conversation_summaries.db";

const COLUMNS: &str = "SELECT conversation_id, workspace_uris, parent_conversation_id \
                       FROM conversation_summaries";

/// What the database says about one conversation.
pub(crate) struct Conversation {
    /// The first workspace folder: where agy was started. Folders added with
    /// `--add-dir` come after it.
    pub cwd: Option<PathBuf>,
    /// Started by another conversation.
    pub is_subagent: bool,
}

impl Conversation {
    pub fn cwd_text(&self) -> Option<String> {
        self.cwd.as_ref().map(|c| c.to_string_lossy().into_owned())
    }
}

/// Every conversation by id. Without a readable database the map is empty and
/// a warning says that agy's sessions cannot be attributed.
pub(crate) fn read_all(root: &Path) -> HashMap<String, Conversation> {
    let read = || -> rusqlite::Result<HashMap<String, Conversation>> {
        let connection = open(root)?;
        let mut statement = connection.prepare(COLUMNS)?;
        let rows = statement.query_map([], conversation)?;
        // One row that does not decode costs its own conversation only.
        Ok(rows
            .filter_map(|row| {
                row.map_err(|e| tracing::warn!("{SUMMARY_DB}: a conversation was skipped: {e}"))
                    .ok()
            })
            .collect())
    };
    read().unwrap_or_else(|e| {
        tracing::warn!(
            "{}: {e}; Antigravity CLI sessions cannot be matched to a project",
            root.join(SUMMARY_DB).display()
        );
        HashMap::new()
    })
}

/// One conversation.
pub(crate) fn read_one(root: &Path, id: &str) -> Option<Conversation> {
    let read = || -> rusqlite::Result<(String, Conversation)> {
        open(root)?.query_row(
            &format!("{COLUMNS} WHERE conversation_id = ?1"),
            [id],
            conversation,
        )
    };
    read()
        .map_err(|e| tracing::debug!("{SUMMARY_DB}: no workspace for {id}: {e}"))
        .ok()
        .map(|(_, c)| c)
}

fn open(root: &Path) -> rusqlite::Result<Connection> {
    let db = root.join(SUMMARY_DB);
    // SQLite creates a `-shm` file beside a WAL database even for a read-only
    // connection. With no log to read there is nothing to share, and
    // `immutable` reads the file alone.
    let wal = root.join(format!("{SUMMARY_DB}-wal"));
    let unchanging = std::fs::metadata(wal).map_or(true, |m| m.len() == 0);
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let connection = if unchanging {
        let uri = format!("file:{}?immutable=1", percent_encode(&db));
        Connection::open_with_flags(uri, flags | OpenFlags::SQLITE_OPEN_URI)?
    } else {
        Connection::open_with_flags(&db, flags)?
    };
    connection.busy_timeout(std::time::Duration::from_millis(500))?;
    Ok(connection)
}

fn conversation(row: &Row<'_>) -> rusqlite::Result<(String, Conversation)> {
    let uris: Option<String> = row.get(1)?;
    let parent: Option<String> = row.get(2)?;
    let cwd = uris
        .and_then(|uris| serde_json::from_str::<Vec<String>>(&uris).ok())
        .and_then(|uris| file_uri_path(uris.first()?));
    Ok((
        row.get(0)?,
        Conversation {
            cwd,
            is_subagent: parent.is_some_and(|p| !p.is_empty()),
        },
    ))
}

/// The path of a `file://` URI; `None` for any other scheme (a remote
/// workspace).
fn file_uri_path(uri: &str) -> Option<PathBuf> {
    let encoded = uri.strip_prefix("file://")?;
    let mut bytes = Vec::with_capacity(encoded.len());
    let mut rest = encoded.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        let hex = (byte == b'%')
            .then(|| tail.get(..2))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(decoded) => {
                bytes.push(decoded);
                rest = &tail[2..];
            }
            None => {
                bytes.push(byte);
                rest = tail;
            }
        }
    }
    let path = String::from_utf8(bytes).ok()?;
    // `file:///C:/repo` is `C:/repo` on Windows.
    let drive = path.as_bytes().get(2) == Some(&b':');
    Some(PathBuf::from(if cfg!(windows) && drive {
        &path[1..]
    } else {
        &path
    }))
}

fn percent_encode(path: &Path) -> String {
    let path = path.to_string_lossy();
    let mut out = String::with_capacity(path.len() + 1);
    if cfg!(windows) {
        out.push('/');
    }
    for c in path.chars() {
        match c {
            '%' => out.push_str("%25"),
            '?' => out.push_str("%3f"),
            '#' => out.push_str("%23"),
            '\\' if cfg!(windows) => out.push('/'),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_uri_is_decoded_and_another_scheme_is_no_path() {
        if !cfg!(windows) {
            assert_eq!(
                file_uri_path("file:///work/caf%C3%A9%20one/100%"),
                Some(PathBuf::from("/work/café one/100%"))
            );
        }
        assert_eq!(file_uri_path("vscode-remote://host/work"), None);
        assert_eq!(file_uri_path("file:///bad%FFname"), None);
    }
}
