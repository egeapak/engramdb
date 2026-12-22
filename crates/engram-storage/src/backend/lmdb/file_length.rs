//! Refuses a `data.mdb` that is shorter than the pages it uses, before any
//! transaction reads the map.
//!
//! LMDB reads through a memory map and never compares the file's length with
//! the last page its meta page records. A file cut short (an interrupted
//! copy or restore of the data directory) is therefore read past its end,
//! and the kernel ends the process with `SIGBUS`: a command dies without a
//! message, and one such store takes the whole server down (LM-3).
//!
//! **A shorter file is not always damaged.** A page that a transaction takes
//! at the end of the file and gives back before its commit is counted in the
//! last page and never written; LMDB's own comment on `mm_last_pg` says the
//! file "may be shorter if the freeDB lists the final pages". So a short
//! file is checked against the free list, which is read here with ordinary
//! file reads: LMDB itself could only read it through the map.
//!
//! The common case costs one `stat` per open.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// The error of a file that lacks pages it uses.
#[derive(Debug, thiserror::Error)]
#[error("the file is cut short: it is {len} bytes long and its data needs {needed}")]
pub(super) struct CutShort {
    len: u64,
    needed: u64,
}

/// How often a short file is read again when a writer in another process
/// commits meanwhile.
const TRIES: usize = 5;

/// Refuses the environment file at `data` when a page it uses is past its
/// end. `last_page` and `page_size` are what LMDB read from the meta page.
/// Runs before the first transaction of this process on the environment.
pub(super) fn check(data: &Path, last_page: u64, page_size: u64) -> heed::Result<()> {
    // The meta page was read first: a writer extends the file before it
    // commits the meta page that counts the new pages.
    let len = std::fs::metadata(data)?.len();
    let needed = last_page.saturating_add(1).saturating_mul(page_size);
    if len >= needed || missing_pages_are_free(data)? {
        return Ok(());
    }
    Err(heed::Error::Decoding(Box::new(CutShort { len, needed })))
}

/// Not checked where the on-disk structures below differ (no release is
/// built for such a target).
#[cfg(not(all(target_pointer_width = "64", target_endian = "little")))]
fn missing_pages_are_free(_data: &Path) -> std::io::Result<bool> {
    Ok(true)
}

/// Whether every page between the end of the file and its last page is on
/// the free list. A page the walk needs that is itself missing or malformed
/// answers no.
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn missing_pages_are_free(data: &Path) -> std::io::Result<bool> {
    let mut file = File::open(data)?;
    let mut before = None;
    for _ in 0..TRIES {
        let Some(meta) = Meta::newest(&mut file)? else {
            return Ok(false);
        };
        // The same commit as the last try: nothing moved under the walk, so
        // its answer stands.
        if before == Some(meta.txn) {
            return Ok(false);
        }
        before = Some(meta.txn);
        let first_missing = file.metadata()?.len() / meta.page_size;
        if first_missing > meta.last_page {
            return Ok(true);
        }
        let mut free = HashSet::new();
        let whole = collect_free(&mut file, &meta, first_missing, &mut free)?;
        if whole && (first_missing..=meta.last_page).all(|page| free.contains(&page)) {
            return Ok(true);
        }
    }
    // Another process commits faster than this one reads: its writes go
    // through, so the file is whole.
    Ok(true)
}

/// The size of a page header (`PAGEHDRSZ`) and of a node header.
const PAGE_HEADER: usize = 16;
const NODE_HEADER: usize = 8;
const P_BRANCH: u16 = 0x01;
const P_LEAF: u16 = 0x02;
const P_OVERFLOW: u16 = 0x04;
const F_BIGDATA: u16 = 0x01;
/// `P_INVALID`: the root of an empty tree.
const NO_PAGE: u64 = u64::MAX;
/// Deeper than any LMDB tree (`CURSOR_STACK` is 32).
const MAX_DEPTH: usize = 32;

/// What the newer of the two meta pages says.
struct Meta {
    page_size: u64,
    /// The root page of the free list's tree.
    free_root: u64,
    last_page: u64,
    txn: u64,
}

impl Meta {
    fn newest(file: &mut File) -> std::io::Result<Option<Meta>> {
        // `MDB_meta` after the page header: magic, version (u32 each),
        // address, map size (u64 each), then two 48-byte `MDB_db` (the free
        // list first: its `md_pad` is the page size, its last field the
        // root), the last page and the transaction id (u64 each).
        let read = |file: &mut File, at: u64| -> std::io::Result<Option<Meta>> {
            let Some(b) = read_at(file, at + PAGE_HEADER as u64, 136)? else {
                return Ok(None);
            };
            let page_size = u64::from(u32_at(&b, 24).unwrap_or(0));
            if !page_size.is_power_of_two() || !(256..=65_536).contains(&page_size) {
                return Ok(None);
            }
            Ok(Some(Meta {
                page_size,
                free_root: u64_at(&b, 24 + 40).unwrap_or(NO_PAGE),
                last_page: u64_at(&b, 120).unwrap_or(0),
                txn: u64_at(&b, 128).unwrap_or(0),
            }))
        };
        let Some(first) = read(file, 0)? else {
            return Ok(None);
        };
        let second = read(file, first.page_size)?;
        Ok(match second {
            Some(second) if second.txn > first.txn => Some(second),
            _ => Some(first),
        })
    }
}

/// Adds every page of the free list that is at or past `from` to `free`.
/// `false` when a page of the free list is missing or malformed.
fn collect_free(
    file: &mut File,
    meta: &Meta,
    from: u64,
    free: &mut HashSet<u64>,
) -> std::io::Result<bool> {
    if meta.free_root == NO_PAGE {
        return Ok(true);
    }
    let page_size = meta.page_size as usize;
    let mut todo = vec![(meta.free_root, 1usize)];
    let mut visited = 0u64;
    while let Some((page_no, depth)) = todo.pop() {
        visited += 1;
        if page_no > meta.last_page || depth > MAX_DEPTH || visited > meta.last_page {
            return Ok(false);
        }
        let Some(page) = read_at(file, page_no * meta.page_size, page_size)? else {
            return Ok(false);
        };
        let Some(nodes) = nodes_of(&page) else {
            return Ok(false);
        };
        let flags = u16_at(&page, 10).unwrap_or(0);
        for node in nodes {
            let head = |i: usize| u16_at(&page, node + i).map(u64::from);
            let (Some(lo), Some(hi), Some(node_flags), Some(key)) =
                (head(0), head(2), head(4), head(6))
            else {
                return Ok(false);
            };
            if flags & P_BRANCH != 0 {
                todo.push((lo | hi << 16 | node_flags << 32, depth + 1));
                continue;
            }
            // A leaf's value is a list of page numbers behind their count.
            let size = (lo | hi << 16) as usize;
            let at = node + NODE_HEADER + key as usize;
            let list = if node_flags as u16 & F_BIGDATA != 0 {
                let Some(over) = u64_at(&page, at).filter(|p| *p <= meta.last_page) else {
                    return Ok(false);
                };
                let Some(head) = read_at(file, over * meta.page_size, PAGE_HEADER)? else {
                    return Ok(false);
                };
                if u16_at(&head, 10).unwrap_or(0) & P_OVERFLOW == 0 {
                    return Ok(false);
                }
                match read_at(file, over * meta.page_size + PAGE_HEADER as u64, size)? {
                    Some(list) => list,
                    None => return Ok(false),
                }
            } else {
                match page.get(at..at + size) {
                    Some(list) => list.to_vec(),
                    None => return Ok(false),
                }
            };
            let count = u64_at(&list, 0).unwrap_or(0) as usize;
            let ids = list.as_chunks::<8>().0.iter().skip(1);
            if ids.len() < count {
                return Ok(false);
            }
            free.extend(
                ids.take(count)
                    .map(|b| u64::from_le_bytes(*b))
                    .filter(|page| *page >= from),
            );
        }
    }
    Ok(true)
}

/// The offsets of a branch or leaf page's nodes; `None` for any other page.
fn nodes_of(page: &[u8]) -> Option<Vec<usize>> {
    let flags = u16_at(page, 10)?;
    if flags & (P_BRANCH | P_LEAF) == 0 {
        return None;
    }
    let lower = u16_at(page, 12)? as usize;
    let table = page.get(PAGE_HEADER..lower)?;
    Some(
        table
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b) as usize)
            .collect(),
    )
}

/// `len` bytes at `at`; `None` when the file ends before them.
fn read_at(file: &mut File, at: u64, len: usize) -> std::io::Result<Option<Vec<u8>>> {
    // Checked first: `len` can come from a damaged page.
    if at.saturating_add(len as u64) > file.metadata()?.len() {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(at))?;
    let mut out = vec![0; len];
    file.read_exact(&mut out)?;
    Ok(Some(out))
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}
