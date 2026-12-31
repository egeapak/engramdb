# The sync op log

This page describes the per-store op log that replication is built on. It is
Phase 0.6 of the self-hosted server plan (§6.2–§6.4, §6.8 and §6.11 of that
plan). Phase 1.1 produces ops at the store write chokepoints (below),
Phase 1.2 adds the apply path, Phase 3.1 the server's `/sync/v1`
routes, and Phase 3.2 the device's sync cycle and its commands (below).
The daemon's background sync loop comes next.

Code:

- `crates/engram-types/src/sync.rs`: `Hlc`, `HlcClock`, `DeviceId`,
  `StoreKey`, `LinkKey`, `Op`, `OpBody`, `Family`.
- `crates/engram-storage/src/oplog/mod.rs`: `OpLog` (files, rotation,
  compaction, re-bootstrap, cursors, device id).
- `crates/engram-storage/src/oplog/state.rs`: `StoreState`, the fold.
- `crates/engram-storage/src/oplog/tests.rs`: unit, property and
  convergence tests.
- `fuzz/fuzz_targets/sync_op.rs`: the `sync_op` fuzz target.

## Op production (Phase 1.1)

Code: `crates/engram-storage/src/store/sync.rs` (`StoreSync`),
`crates/engram-storage/src/oplog/convert.rs` (`diff_ops`,
`memory_from_state`), `crates/engram-storage/src/oplog/cache.rs`
(`FoldCache`).

- **When.** A writable open (`init`, `open`, `open_global`, `open_group`
  and their lazy-create paths) attaches the store's log when sync is on for
  it (`store::sync::sync_options`): `[sync] enabled`, else `[remote] url`
  set, and always in a `serve --listen` process; then `[sync] shared` or
  `personal` for a project, `global` for the global store, `groups` for a
  group, and `[sync.projects."<id>"] enabled`. Sync is off by default, so
  nothing changes for a store that does not turn it on. Read-only opens never
  attach a log.
- **Where.** Every memory write in `store/write.rs` (`create`,
  `create_with_chunks`, `create_batch`, `update`, `update_with`,
  `update_batch_with`, `invalidate_with`, `delete`, `delete_if`,
  `delete_batch_if`) appends its ops under the store's write lock, **before**
  the file changes. A failed append fails the write and changes nothing.
- **What.** `diff_ops` compares the memory as it will be written with the
  fold's view of it, value by value. A memory the fold does not know gets a
  `create` (so a memory written before sync was turned on gets one on its
  first write). An unchanged memory gets nothing, so `migrate`, `rollback`
  and a consolidation of unchanged memories produce no op. Only the fields
  this binary knows (`convert::KNOWN_FIELDS`) are diffed: a field a newer
  binary wrote is never cleared. A write to an id the fold holds as deleted
  appends nothing and warns (deletes are final).
- **Links.** A `proposed` link on a key the fold has not decided becomes
  `link_propose`; the diff reads that from the link's status, so no caller
  passes a "this is a proposal" flag. A proposed link on a key the fold has
  removed produces no op. Any other new link, and the first put on a key that
  only had a proposal, is a `link_put` with every attribute; a later change
  carries only the changed attributes (a removed one as `null`).
- **The fold per write.** `StoreSync` keeps a `FoldCache` per log directory
  and per process. A refresh reads only the bytes appended to open segments
  since the last read and closed segments it has not read; it folds from
  scratch when the snapshot generation changed or a closed segment it read
  is gone (a compaction or re-bootstrap). Reading an op twice never changes
  the fold, so every unclear case reads again. A one-shot CLI process folds
  the log once; the MCP server and the daemon read only the tail.
- **Declared.** A crash after the append and before the file write leaves the
  fold ahead of the file. The next write of that memory diffs against the
  fold, so nothing is appended twice. A batch write whose ops are appended
  before one of its file writes fails does the same. The external-change
  scan (Phase 1.3) reconciles files with the fold. `[sync] shared`/`personal` cannot select part of a project store: a push
  does not filter by visibility. On a device a project store with only one
  of them on, or with `[sync.projects."<id>"] shared = "git-only"`, opens
  with no log (`store::sync::sync_options`, warned once), so nothing it was
  told to keep is sent; the log holds every memory of the store.

## Materializing and applying (Phase 1.2)

A file is written from the fold, not from the caller's value: every write
path writes `convert::materialize(fold, id)` after its ops are appended
(`StoreSync::record_writes` returns those memories). So two replicas that
hold the same ops write byte-equal files, whatever order the ops came in.

- **Privacy on materialize** (§6.8). A shared (committed) file never names
  a personal memory of the same store. A same-store link to a personal
  memory, a `supersedes` element naming one and a `superseded_by` naming one
  are left out of the shared file and stay in the fold ("suppressed",
  listed by `convert::suppressed`). A **deleted** memory is treated the same
  way: its visibility is gone with it, so it may have been personal. So with
  sync on, a shared file drops a dangling same-store reference when its
  target is deleted (reads hid it already). A suppressed **symmetric** link is
  written on the personal side instead, pointing back (a "mirror"). When the
  target turns shared again, the link is back in the shared file.
- **The inverse on a local write** (`convert::write_ops`). What a file left
  out is not a removal: a write of a memory the fold holds as shared adds
  its suppressed items back before the diff, and a write of one it holds as
  personal takes its mirrors out. A change to a mirror (a review on the
  personal side) becomes a `link_put` on the shared memory that owns the
  link, and a mirror the file no longer lists (an unlink from the personal
  side) a `link_del` on it. The fold's visibility decides, not the write's, so a write that
  turns a memory shared drops its mirrors rather than copying them.
- **Neighbours.** A change to one memory can change the files of the
  memories linked with it (a new mirror, a visibility change, a delete).
  `apply_received` (always), `record_writes` (only when a post changes
  visibility) and `record_deletes` compare the materialized file of every
  memory linked with a changed one, before and after, and the store writes
  the ones that changed. Each of those scans every link in the store; an
  ordinary local write pays nothing (a write of a memory the fold holds as
  personal scans the links for its mirrors).
- **Apply** (`MemoryStore::apply_remote`, `store/apply.rs`). Under the write
  lock: append the received ops, fold them, write each changed file, remove
  each deleted one (a deletion of a memory with no file here, such as one
  created and deleted before this store saw it, still clears its index
  rows), then one batched index upsert, the edges and the
  index stats. It produces no ops. `ops::sync_apply::apply_remote` then
  spawns the embeds of the written memories (`RetrievalEngine::
  spawn_embed_applied`): a memory whose stored embed digest still matches
  costs no model call, and nothing runs after the embed (no proposals, no
  NLI challenges, no usage events: those ran once, on the replica of the
  original write). The embeds are tracked like ingests, so MCP's shutdown
  drain waits for them.
- **Declared.** A received op already in the log is appended again (it folds
  to nothing; reads drop it). Phase 3's cursors keep this rare. A suppressed
  item is not in the shared file, so it cannot be removed from the shared
  side: a symmetric link is removed from the personal side (its mirror), a
  directed one or a `supersedes` once the target is shared again. With the
  fold ahead of a personal file (a crash between the append and the file
  write), a mirror the file does not list yet reads as unlinked on the next
  write of that file; the external-change scan (Phase 1.3) closes that.
- **Tests.** `store::apply_tests` runs two real stores with one store key and
  two devices through every §6.8 case (concurrent field writes, a delete
  against an update, a confirm against a proposal, an observed-remove set,
  a challenge clear against a new challenge, privacy suppression and
  mirrors, duplicates in any order) and asserts equal folds, byte-equal
  files, an index that matches, and that applying produced no ops.

## External changes and the git rule (Phase 1.3)

A memory file changed outside EngramDB (an editor, `git checkout`, a
restore) has no op. `MemoryStore::scan_external` (`store/scan.rs`) finds
those changes and turns them into ops, under the write lock. `reindex`
runs it first when sync is on, and `ops::sync_apply::scan_external` is the
entry point the Phase 3 sync loop will call (it also embeds what changed).

- **Detection.** Every file is read, hashed and parsed (the `reindex`
  walk). A file is a candidate when its SHA-256 differs from its index
  row's `content_sha256` (every EngramDB write stamps the row from the
  bytes it wrote), or when the fold does not know its id (memories from
  before sync was turned on: the first scan creates them). A live memory
  of the fold with no file is a candidate delete.
- **Unparseable and unreadable files** (a merge conflict, a byte that is not
  UTF-8, no permission, an I/O error) are reported, produce no ops and are
  never deletes. When a file cannot be read and its name holds no known id
  either, any missing memory may be in it, so the scan sends no delete at
  all. A memories directory that cannot be listed fails the scan.
- **Memories this binary cannot read are never deletes.** A live memory
  of the fold that does not materialize (a field or value a newer binary
  wrote) has no file because this binary could not write one. The scan
  keeps it, warns and lists it in `ScanReport::unmaterializable`. A memory
  type this binary does not know is not such a case: it reads as
  `MemoryType::Other` and round-trips verbatim.
- **Deleted memories stay deleted.** A file for an id the fold holds as
  deleted is ignored.
- **Replicated changes** are diffed against the fold with a fresh HLC. The
  index row follows the file. A file the fold would write differently (a
  hand edit that names a personal memory from a shared file) is rewritten
  as the fold materializes it.

**The git rule** (`store/git_rule.rs`, plan §6.7) applies only to the
committed shared directory of a project store in a git checkout. A
candidate is **skipped** when both hold:

1. git lists the file as clean: `git status --porcelain=v2 -z
   --untracked-files=all --ignored=matching -- .engramdb/memories` does
   not name it (2 s timeout, no stdin, `GIT_*` location variables
   removed). A directory ignored as a whole is one line (`! .engramdb/`)
   that names no file: then none of the files is git's
   (`Status::outside`);
2. HEAD moved since the last scan: the HEAD reflog (`<gitdir>/logs/HEAD`)
   has a new entry that starts with `checkout:`, `pull`, `merge`,
   `rebase`, `reset:`, `cherry-pick`, `revert:`, `am`, or `commit (merge)`.
   Entries that are only `commit`, `commit (amend)` or `commit (initial)`
   are the user's own edits. Where the reflog ended (its length and last
   line) is kept in `oplog/git_reflog.edits`; a reflog that no longer ends
   there with that line (expired or rewritten) counts as unknown. Removed
   files have a position of their own, `oplog/git_reflog`, which stays while
   a delete is held back; for changed files the later of the two counts (an
   older binary writes only `git_reflog`).

The recorded position is the one read **before** the files are listed: a
checkout after the listing is a new entry to the next scan, the first to see
its files. What the scan decides uses the reflog read again after the listing.

A **removed** file has a stricter rule, because a delete is final on every
replica: **the default is that git took the file, and a delete needs evidence
that the user did** (`git_rule::judge_removals`). The scan asks git about every
missing shared file, whether HEAD moved or not, and gets one of six answers:

| Answer | When | The scan |
|---|---|---|
| Committed | The file was in the working tree, the user's own `commit` took it out of HEAD, and git did nothing after that which may touch it. A reset of that commit and a new one keeps the answer; so does a rebase that replays it, unless git ignores the path or a `.gitignore` differs between the commits of the window or is changed and not committed (a rebase refuses to write over a file, but not over an ignored one). | sends the delete |
| Staged | The file was in the working tree, git did nothing that takes it out, HEAD lists it and the index does not (`git rm`, not committed yet). | sends the delete, also when the directory went with its last file |
| By hand | The same, and HEAD or the index still lists it; or git never held it. | sends the delete |
| Git | A commit HEAD was at held it, and a checkout, reset, rebase, merge, cherry-pick, `git revert` (a revert is git's work, also when the user commits it with git's message), … left it behind; a stash made since the last scan took it (`stash`, `stash -u`, `stash -a`, with or without a path); HEAD holds it and `git status` calls it clean (a sparse checkout). | records it absent, no op |
| Unclear | Everything else: see below. | records it absent, no op, warns with the ids |
| Wait | HEAD lists the file and a `SQUASH_MSG` or `MERGE_MSG` is there: a `merge --squash`, `cherry-pick -n` or `revert -n` may have removed it, also when it was unstaged since. The next commit removes the message. | holds the file, see below |

The reflog entries since the last scan are replayed for each file
(`store/git_replay.rs`), from "in the working tree" (or "gone", for one git
took before). Two checks can still turn a "the user did" into Unclear:

- **The reflog must be whole** (`is_whole`): the first new entry starts at the
  commit the last scan recorded, each entry starts where the one before ends,
  and the last ends at HEAD. `git switch --orphan`, `git checkout --orphan`
  and `git reflog delete` leave a gap. With no reflog at all a file is "by
  hand" only when every branch, tag, HEAD and `ORIG_HEAD` hold it.
- **No other commit deletes the file** (`deleting_commits`, one `git log --all
  --reflog` with `FETCH_HEAD`; when the whole history takes git over 2 s, only
  what is new since the last scan's commit): what a `merge
  --squash` or a `cherry-pick -n` of someone's deletion stages, or leaves in
  the working tree, looks like the user's own.

The known stashes are in `oplog/git_stashes`. One younger than a minute is not
recorded: git writes the stash before it takes the files, and a scan in between
sees both. While there is no such file (the first scan after an upgrade from a
binary that did not write it), every stash counts as new: a file you deleted
that some old stash holds too is taken for git's at that one scan, and stays
live on the other devices (declared).

When git gives **no answer** (missing, over the 2 s timeout, an error), a
memory file has a conflict, or **an operation is under way** (`index.lock`,
`MERGE_HEAD`, `rebase-merge`, `rebase-apply`, `CHERRY_PICK_HEAD`,
`REVERT_HEAD`, `sequencer`, or `SQUASH_MSG` / `MERGE_MSG` while the index differs from HEAD
for a memory file: files are gone that no reflog
entry accounts for yet), nothing is decided (once that is unstaged it is so
for the "Wait" files only): the files are in
`ScanReport::held`, the scan warns, and `git_reflog` is **not**
recorded, so the next scan sees the same entries. The position is recorded
only after every removal of git's is, for the same reason. Just before a
delete is appended the directories are listed once more: a file that is
back (an editor that saves through a rename) is not deleted.

`.engramdb/` that is a repository of its own (a submodule, a nested clone) is
the one asked (`git_rule::Checkout::find`).

**The whole shared directory gone** (`git clean`, a wiped checkout) is not a
deletion of each memory in it: what git does not account for is written back
from the fold. An `init` that makes `.engramdb/` again in the checkout the log
last scanned marks the log like a restore does (`sync::checkout_made_again`),
so its first scan is a take-over.

**Real removals that are not sent** (declared). The memory is gone here and
live everywhere else; a change to it on another device writes it back. The scan
warns for "unclear" ones and says nothing for git's, which are normal on
another branch: `sync status` and `doctor` count and name them
(`MemoryStore::absent_memories`: `Baseline::Absent` and live in the fold), and
`engramdb delete <id>` deletes one for good here too, with no file and no index
row (`MemoryStore::resolve_for_delete`; a prefix that also names a memory with
a file is ambiguous). All of these are about one window between two scans,
so a scan right after the removal sends it:

- a removal committed on a branch, then a checkout of a branch that has the
  file and a merge back: git was the last to take it, and `git rm --cached`
  followed by the same looks alike (it keeps the file, git takes it);
- a removal, by hand or committed, of a file that another commit deletes too:
  a teammate's branch, one's own earlier commit on another branch, a squash;
- a removal that is not committed (`rm`, `git rm`) before a checkout, merge or
  rebase onto a commit without the file, or after a `reset --hard` that
  brought back a file git had taken;
- a committed removal before a `git stash` or a `reset`;
- a file git does not track, deleted by hand, when a `reset`, a `stash` or a
  move to another commit happened too, unless git ignores it (by a
  committed rule) and no commit has it;
- a file stashed, brought back with `stash apply` and then deleted by hand;
- any removal in a window with a gap in the reflog, or with a commit that was
  pruned.

**Deletes that are sent although git did it** (declared): a new file that was
staged and never committed, lost to `checkout -f` without a branch or
`git restore --staged --worktree` (git keeps no trace); a file taken by
`stash -u -- <path>` when that stash was dropped again; `git clean`; a file
that an older commit's version of the directory lacks, taken by
`git restore --source=<old>`, `checkout --no-overlay <old> -- <dir>` or
`read-tree -m -u <old>`: no commit and no reflog entry says so, and it looks
like `rm` or `git rm`, so **the next scan sends the delete, also when nothing
was committed**; a
`revert -n`, and a conflicted `revert`, that the user
commits in their own words; a `merge --squash` or `cherry-pick -n` of a branch that is gone from
every ref, reflog and `FETCH_HEAD` when the message is not git's; an entry
deleted from the reflog whose neighbours fit together (`--rewrite` makes them);
someone's old deletion that comes back from a stash and is committed, where
the history is too long to search in 2 s.

The test `random_git_work_sends_no_delete_the_user_did_not_ask_for`
(`store/scan_tests/random.rs`) runs random sequences of git commands and scans
against a model of who removed each file. The suite runs four fixed seeds. After
any change here run some thousands of others (about one a second each; several
ranges can run at once), and turn a sequence that fails into a named test. The
empty config file is there because the repository's own ends a test after five
minutes:

```bash
ENGRAMDB_GIT_SEEDS=0..5000 cargo nextest run -p engram-storage --all-features \
    --no-capture --config-file /dev/null \
    -E 'test(random_git_work)'
```

A memory the fold has never seen (a teammate's memory on a branch) that
git brought is skipped like any other; on later scans it is not a
candidate while its file is still its baseline, and once the user edits
it, it is sent whole.

When git cannot answer (no binary, a timeout, no reflog), a changed file
replicates (a removed one never does, see above). On the first scan there is no recorded reflog position, so
nothing counts as moved.

**Git baselines** (`oplog/git_baseline/<id>.json`, or `<id>.absent` when
git removed the file). A skipped change records the file as the memory's
baseline, and the index follows the file. From then on:

- a local write (a store write or a scanned edit) is rebased from the
  baseline onto the fold's view (`convert::rebase_edit`) before it is
  diffed, so only the fields the user changed become ops; the file keeps
  the branch's content plus the edit, which becomes the new baseline;
- an applied remote change is rebased from the fold's old view onto the
  current file, so only the fields the change touched are patched in;
- a file git removed sends no tombstone and stays absent on later scans;
  a remote change writes it back and clears the baseline. When the reflog
  has new entries it is judged again, and only "committed" counts: the user
  went to a branch that has the file, committed its removal and came back;
- a remote delete deletes the file (deletes are final).

Declared limits:

- Every file is read and parsed on every scan; there is no stat cache yet
  (about 20 ms per 1,000 memories for the parse).
- A local write can leave the fold ahead of its file (a crash between the
  append and the file write); the scan does not repair that. Received ops
  are different, see "An apply cut short" below.
- "HEAD moved" covers the whole window since the last scan, so a user edit
  committed in the same window as a checkout, and clean afterwards, is
  skipped with it.
- A memory id that is not a plain identifier cannot name a baseline file;
  its change replicates, with a warning.
- The scan reads files through the `reindex` walk, which renames a file
  whose name hides its id and removes the losing copy of a duplicate id;
  inside a git checkout those show as changes in `git status`.
- A received change for a baselined memory whose file does not parse (a
  merge conflict) is not written to that file; the rest of the batch is.
  The fold is ahead of that file until its next change.
- A baselined shared file is stripped of names of personal or deleted
  memories (`convert::strip_hidden`) when EngramDB writes it, like a file
  written from the fold.

Tests: `store/scan_tests.rs` (a real git repository: checkout, pull,
rebase, reset, stash, an orphan branch, a sparse checkout and a pruned
reflog produce no ops; editor edits, quick commits and the user's own
deletions do; git missing replicates an edit and holds a deletion back; a
merge conflict produces nothing; baselines in both
directions) and `store/git_rule.rs` (reflog messages, status parsing).

### An apply cut short

An apply (`MemoryStore::apply_remote`), a re-bootstrap and a rewind make
their ops (or the replaced log) durable first and write the files after. A
process that stops in between (killed, its request future dropped, an I/O
error halfway through a page) used to leave the fold ahead of the files for
good: applying the same ops again changes nothing, and the next scan read
the gap as local edits, a missing file as a `delete` and an old file as a
revert, and sent both to every replica.

So each of them first writes `materialize_pending.json` beside the log
(durably, merged with one an earlier run left): the memories it is about to
write. For an apply that is the touched memories and those linked with them
before the ops, each with its version before the change (`bases`;
`changed_files` passes the before-views to its `mutate`); for a
re-bootstrap or rewind, every memory of the fold before the change (no
versions: they would be the whole store). The record is removed once every
file is written, or narrowed to the memories whose file could not be
written: one file that fails (a permission, a full disk, a name the system
refuses) is warned and skipped, never fails the whole page, and is tried
again next time. While a record is there,
`MemoryStore::materialize_pending_locked` runs first in every apply,
re-bootstrap, rewind (`lock_for_apply`), external-change scan and **local
write** (`lock_for_local_write`), under the store's lock: each named memory,
and each memory linked with one now, is written as the fold materializes
it, removed when the fold holds it deleted (or, for a replace, when the new
state never heard of it). One stat when nothing is pending. A memory still
pending after that (its write failed again) is left alone by the scan, and
a local write of it is refused with an error naming it
(`StoreSync::record_writes`) instead of diffing its stale file. A record
that does not parse is not an error for unrelated writes: it is warned and
read as one naming every memory of the fold (a full repair, which leaves
every file changed outside EngramDB alone).

A named file whose bytes are not what its index row records changed
outside EngramDB since its last write here (or was written by the
interrupted apply itself before its row): it is never overwritten. Its
version from before the apply is kept as its **edit base**
(`<log>/edit_base/<id>.json`, `StoreSync::edit_base`), and the next write
of the memory (the scan's, or a local one) is rebased on it like a
git-baselined edit (`convert::rebase_edit`): only the fields the hand edit
changed are sent, and the file is rewritten as the fold then materializes
it, so the received change and the hand edit both stand. An edit base
goes with the memory's delete (local or received), and a pending record
narrowed to the files that failed keeps their versions. That covers the
window between writing the record and appending the ops too: a record whose
ops never reached the log names files the fold does not change, and a hand
edit in them survives.

Declared: a memory with a git baseline is not rewritten by this repair (its
file is the branch's version). When a received change to it could not be
written, its baseline stays the file's old content (the new one is saved
after the file), so the fold is ahead of the file until the memory's next
change and no later write reverts it. A file edited by hand before the repair of
an interrupted **re-bootstrap or rewind** has no edit base, so its edit is
diffed against the new state, and fields it left as they were revert what
the re-bootstrap brought for that memory.

Tests: `store/apply_tests.rs`
(`an_apply_cut_short_is_finished_not_turned_into_deletes_or_reverts`,
`the_next_apply_finishes_one_cut_short`,
`a_local_write_after_an_apply_cut_short_keeps_the_received_change`,
`a_hand_edit_made_before_the_repair_survives_it`,
`a_local_write_after_a_skipped_repair_keeps_the_received_change`,
`a_still_pending_memory_refuses_a_local_write`,
`a_new_owners_first_scan_writes_missing_files_instead_of_deleting`,
`a_memory_deleted_while_the_log_was_detached_stays_deleted`).

### One checkout per project store

Every clone of one git remote has the same project id, so with sync on two
clones would share one op log and one fold while each has its own
`.engramdb/memories/`. Received ops are written into the checkout the
registry says owns the id (`sync::stores::target_for`), so a scan or a
write in the other clone read every memory it lacked as a `delete` and
every older file as a revert. Only the owning checkout attaches the log
(`MemoryStore::open_sync`, `registry::claim_sync_owner`, by the same rule
`target_for` reads):

- the registered checkout (or a git worktree of it) owns the store;
- with no entry, **no checkout syncs it** (`SyncOwner::Unregistered`: sync
  off, warned once per process) until `init` or `ensure_registered`
  registers one, because two unregistered clones of one remote would both
  attach the log; an open never registers a project. `doctor`'s
  "Registry" check and `sync status` (for the current directory) say that
  sync is off there until it is registered. The project's hosted
  copy (`<data>/hosted/<id>`) needs no entry, and the global store and
  groups have no checkout and are not asked;
- a registered path that is gone or holds no store (a moved checkout) is
  taken over, under the registry lock, by the first checkout to open,
  unless the path is on a drive that is not mounted now
  (`volume::on_unmounted_volume`), which keeps it;
- a real checkout takes an entry that points at the project's hosted copy
  (`sync attach-project`, `<data>/hosted/<id>`) over; the hosted copy is no
  longer synced and can be removed;
- any other existing checkout owns it, and this clone opens the store with
  sync off, warned once per process; `doctor`'s "Checkout identity" check
  says so;
- a registry that cannot be read leaves sync off (fail closed).

A take-over writes nothing at open. Every change of owner is handled by
one rule, the **new owner's first scan**. The log records which checkout
its last completed external-change scan ran for
(`materialize_pending.since` holds its canonical path), and every scan
reads that file (`StoreSync::owner_mode`); only the local-write fast path
caches it, re-checked with one stat against the file's size and mtime, and
on Unix its inode and ctime. A
checkout's first scan under another stamp runs in one of two modes:

- **Upgrade** (no stamp, or the older `1`: a binary from before the stamp,
  or sync just turned on, in the same checkout): a live memory of the fold
  with no file is written from the fold, never sent as a delete (it may be
  an apply cut short before the pending record existed). Nothing else
  changes: a file that differs from the fold is a local edit, as always,
  in git or not.
- **Take-over** (the stamp names another checkout: a hosted copy taken
  over, a moved checkout replaced, an entry `ensure_registered`
  repointed): missing files are written the same way; the previous
  owner's git baselines, edit bases and reflog position are dropped; and,
  only in a git checkout, a committed shared file of a live memory that
  differs from the fold and that git lists as clean (an older version from
  git) becomes the memory's git baseline: not sent, not overwritten (a
  remote change is patched into it by field, as after a checkout). A
  modified or untracked file is a local edit, and so is every differing
  file outside git or when git cannot answer.

A missing shared file that git removed is not written back into the
branch: it is recorded as absent (a git baseline of `Absent`). After an
upgrade that is the usual removal rule (the HEAD reflog moved since the
last scan and git tracked the file before). A take-over has no reflog
position of its own (it was the previous checkout's), so there a missing
file of a memory that any commit on any branch touched
(`git_rule::memory_ids_in_history`, one `git log --all`) is absent, and
only one git never saw (made on another machine, or in the hosted copy) is
written; when git cannot answer, it is written, with a warning. A file
whose write back fails is recorded pending (every path that writes files
from the fold records its failures, and an apply, re-bootstrap or rewind
keeps the ones its own repair still could not write, so the repair retries
them and no scan reads their absence as a delete); the scan still stamps,
so one file that keeps failing does not keep the store in new-owner mode.
A take-over drops the previous checkout's state once, keyed on the stamp
it replaces (`materialize_pending.forgot`). A memory the fold does not
know is still sent as new, and
personal files (one directory for every checkout of the id) follow the
usual rules. The stamp is written only when the scan completes, so a
process that stops between the claim and the scan runs it again on its
next open, and a local write in a checkout that has not run it runs it
first (`lock_for_local_write`; declared: what that scan changes is not
embedded there, `reindex` does it). Declared: such a first scan restores,
rather than deletes, a memory whose file was removed by hand before it
(the safe direction: a delete is final on every replica, a restored file
can be deleted again).

A clone with sync off does not replicate its writes (its shared files travel
by git; a personal memory it writes is in the shared personal directory,
where the owner's next full scan picks it up). Tests: `store/apply_tests.rs`
(`only_the_checkout_that_owns_the_id_attaches_the_op_log`,
`a_moved_owner_is_replaced_by_the_first_clone_to_open`, which also stops
between the claim and the first scan,
`a_checkout_takes_a_project_over_from_its_hosted_copy`,
`the_sync_owner_claim`, `an_unregistered_checkout_does_not_sync`,
`a_scan_rereads_the_owner_stamp`,
`an_upgraded_store_outside_git_sends_its_edits`,
`a_failed_write_back_keeps_the_memory_pending_not_deleted`,
`a_failing_file_stays_pending_across_later_applies`,
`the_local_write_cache_rechecks_a_rewritten_stamp`) and
`store/scan_tests.rs`
(`an_upgrade_scan_does_not_write_back_a_file_a_checkout_removed`,
`a_take_over_does_not_write_back_another_branchs_memory`).

## The server's routes (Phase 3.1)

Code: `crates/engram-server/src/sync.rs` (`SyncHub`, the routes),
`crates/engram-storage/src/oplog/feed.rs` (`Feed`), wire types in
`crates/engram-types/src/sync_wire.rs`, store resolution in
`src/sync/stores.rs`. Tests: `crates/engram-server/src/tests/sync_routes.rs`
and `oplog::feed::tests`.

| Route | Does |
|---|---|
| `POST /sync/v1/hello` | Records the device in `<data>/sync/devices.json`; answers the server's version, op format, device id, features and every store's head and epoch. A device whose `features` lack one of `sync_wire::FEATURES` is refused with 409 `upgrade_required`, and a device refuses a server whose reply lacks one, so a binary that cannot read every memory type never syncs. |
| `GET /sync/v1/heads` | Every store's head and epoch. |
| `POST /sync/v1/stores/{store}/ops` | A push (at most 1,000 ops, body at most `server.max_sync_body_bytes`). |
| `GET /sync/v1/stores/{store}/ops?after=&limit=` | The ops after a sequence (default 1,000, at most 5,000), or 410 `snapshot_required`. |
| `GET /sync/v1/stores/{store}/snapshot` | The fold, the sequence it covers and the epoch. |
| `PUT /sync/v1/blobs/{sha256}` | Store a transcript copy's compressed bytes. 422 when they do not hash to the name; storing a held blob is a no-op (`stored: false`). |
| `GET /sync/v1/blobs/{sha256}` | The bytes, or 404 `unknown_blob`. |

A store key that is not `global`, `p:<canonical project id>` or
`g:<canonical group id>` is a 400 and creates nothing
(`sync::stores::is_valid_key`).

- **The feed.** Each store's op log on the server has a `feed/` directory:
  every op the server holds, in the order it took them, with a sequence
  number (`{"seq","at","op"}` lines, rotated at `segment_bytes`, closed
  segments zstd level 3). The op log cannot answer "after sequence N"
  (segments are named by HLC range, compaction folds ops), so the server
  keeps this second copy of the last `keep_ops_days` of ops. Each op is
  numbered once: the feed dedupes by op id (an in-memory set rebuilt from
  the kept segments when the feed opens). The feed's `lock` is held for the
  process's life, so a second server on one data dir fails to open it.
  A `floor` file that does not parse is an error, never 0. A failed append
  re-reads the directory, so the next append numbers after any lines that
  reached the disk; when that read fails too, the feed keeps its head and
  numbers nothing until a read succeeds. A plain segment that a closed segment already starts at
  (a crash inside a rotation) is removed when the feed opens.
- **The epoch.** `feed/epoch` holds a random id made when the feed is
  created. Heads, pulls and snapshots carry it. A device keeps it with its
  cursor; another epoch (the server's data was deleted or restored from a
  backup) means the cursor is meaningless, and the device re-bootstraps.
- **Feed I/O** runs on the blocking pool. A pull takes the list of
  segments it needs under the feed's lock (`Feed::pull_plan`) and reads
  them without it; a compaction that deletes a listed segment meanwhile
  makes the read fail (the device retries), never return a gap.
- **A push** is applied first (`ops::sync_apply::apply_remote`: log, files,
  index, then background embeds with no follow-ups) and numbered after.
  A crash between the two leaves the ops unacknowledged; the device pushes
  them again and the server numbers them then. The reply acknowledges every
  op of the batch, new or not. A push to a store the server does not have
  is applied before the store's feed exists, so a push that fails leaves no
  feed behind; the apply creates it: a project with no registered checkout becomes a hosted store
  in `<data>/hosted/<id>` (`hosted/` made 0700), a group or the global
  store is created by its writable open.
- **The server's own writes** (`/mcp`, maintenance) are local ops in its
  log. The hub feeds the ones not fed yet (`OpLog::unacked_local`, then
  `mark_acked`, so on the server `acked_local` means "fed") before it
  answers a heads, pull or snapshot request for that store. This process
  learns of its own appends through `oplog::subscribe_local_appends`; a
  store loaded after a restart starts as "may have unfed ops". A
  background task moves those notices into a set, so the channel stays
  empty between requests.
- **Reconciliation.** The maintenance full pass numbers every op in the
  log that the feed does not hold (both families, in HLC order): a write by
  another process on the server machine (a CLI), or an op that an earlier
  failure left applied but unnumbered. Declared: such a write reaches
  devices only at the store's next maintenance pass. Declared: an op the
  feed dropped by its retention while the log still keeps it (an op that
  arrived long after it was made) is numbered again; a device that holds
  it already ignores it, because the fold is idempotent.
- **Retention.** The maintenance full pass feeds the store, then compacts
  the log and the feed (`SyncHub::compact`). A store whose maintenance is
  off (`[maintenance] enabled = false`, `ENGRAMDB_DISABLE_AUTO_MAINTENANCE`)
  still gets this sync step (scan, numbering, compaction) alone, on the same
  interval (`maintenance::sync_pass`). The feed deletes its oldest
  closed segments whose newest op *arrived* more than `keep_ops_days` ago
  (arrival, not HLC, so ops a long-offline device pushes are kept for the
  window), raising `floor` first. A pull after a sequence below `floor`
  answers 410 `snapshot_required` with the floor.
- **External changes on the server.** After `/readyz` reports ready, the
  start-up pass runs `ops::sync_apply::scan_external` on each store with
  sync on, one at a time (not part of readiness: a scan embeds each change,
  and a large store must not hold the server at "starting"). The
  maintenance full pass runs it too. So memories written before sync was
  on, or edited while the server was down, become ops and get vectors.
- **A snapshot** is read after the head under the store's serial lock:
  every op the feed numbered is already in the log, so the fold covers
  every sequence up to the head. It is written straight to the response
  bytes (it can be tens of MB).
- **A cursor past the head** (the server was restored from an older
  backup), or any cursor above 0 for a store the server does not have,
  answers 410 `snapshot_required`, like a cursor below the floor. The device
  re-bootstraps from the snapshot and pushes its unacknowledged ops again.

## The device's cycle (Phase 3.2)

Code: `src/sync/device.rs` (`DeviceSync`, `status`), `src/sync/client.rs`
(`RemoteClient`), `src/sync/stores.rs` (`local_keys`), the commands in
`crates/engram-cli/src/commands/sync.rs`. Test:
`crates/engram-cli/tests/cli/sync.rs` (a `serve --listen` server and two
devices, each with its own data dir, through `remote attach`, `sync`, a
lost cursor and `remote detach`).

- **Which stores.** The global store, every group in the registry, every
  registered root project whose `.engramdb/` is on this machine, and every
  project under `<data>/hosted/`. A store whose `[sync]` settings are off is
  skipped.
- **One cycle** (`engramdb sync`, and `remote attach` after writing the
  settings): `hello` (records the device, answers every head and epoch),
  then per store, under the store's `sync.lock` (`OpLog::try_sync_lock`;
  held by another cycle → the store fails this time, so two cycles never
  race a cursor):
  - the external-change scan. The first scan of a store in a process is
    `scan_external_full`, which also diffs every file whose index row is
    current against the fold: an edit made while sync was off (detached, or
    by a process that opened the store before `attach`) refreshed its row
    but wrote no op, and the cheap scan would miss it.
  - push every unacknowledged local op in HLC order, in batches of at most
    1,000 ops and about 4 MiB (a batch the server refuses with 413 is
    halved). After each answered batch, `OpLog::ack_pushed` moves
    `acked_local` through the unacknowledged ops **by id**: it stops below
    the first HLC that has an op the batch did not hold (another process's
    write, or one stamped in the past, appended meanwhile), so such an op is
    sent next time, never skipped. The server's feeding of its own writes
    uses the same call.
  - pull when the head differs from the cursor (or the server names no feed
    for a store the device pulled from: a passing failure; a real loss
    answers 410), page by page, each page applied (`apply_remote`) before
    `pulled_seq` moves, so a crash re-applies a page (harmless) and never
    skips one. The device's own ops are applied too (the fold dedupes them),
    because a restored data dir or a copied device id can leave ops with
    this device's id on the server that its log lacks. A page that says
    `more` with no ops is an error, not a loop.
  A store that fails is reported, and the next store goes on.
- **Cursors** (`cursors.json` in the store's log): `acked_local`,
  `pulled_seq`, and now `pulled_epoch`, `last_push_ms`, `last_pull_ms`
  (`OpLog::update_cursors`). `sync status` reads them and counts
  `unacked_local`, without opening a store or the network.
- **Re-bootstrap** on 410 `snapshot_required` or a different epoch:
  `MemoryStore::rebootstrap_remote` (under the write lock) replaces the log by
  the snapshot plus this device's unacknowledged ops and writes the files the
  new fold changes; the written memories are embedded; the cursor becomes the
  snapshot's sequence and epoch; the unacknowledged ops are pushed again. A
  second 410 in one cycle is an error, not a loop.
- **First sync of an existing store.** Before the device was ever
  acknowledged (`acked_local` unset, checked under the log's lock), a memory
  the fold does not know is recorded with HLCs stamped at its `updated_at`
  (`append_local_stamped`), so an old copy does not win over a newer edit on
  another device. A server does the same for the checkouts on its machine
  until its feed took the first op of its own. When a push names a memory
  that has a file there which no scan has read yet, the apply runs that first
  scan before it folds the push, so the file's edit time counts too.
- **Every device keeps its unsent ops** through compaction
  (`keep_unacked_local` is on for every non-server log, remote or not), so a
  remote attached later still finds them.
- **A server restored from an older backup** has a new feed epoch, so every
  device re-bootstraps. The device then pushes back what the server lost:
  every part of its previous fold the snapshot lacks (see "Re-bootstrap"
  below), at the HLCs it already had, so a write the server took after the
  restore still wins. A store deleted on purpose on the server comes back
  the same way (declared). A server that sets `follow: true` in its snapshot
  gets nothing back: its devices take its state as it is and send only their
  own unsent edits (ops merged back for an earlier restore are dropped).
  `sync restore --until` sets it: the restore writes `feed/follow` = `next`
  (`oplog::feed::request_follow`), the server's next new feed epoch claims
  it (the file then names that epoch), and `Feed::follows` is true only while
  the file names the current epoch, so a later new epoch (a lost feed) stops
  following. The restore first rewinds each log (`OpLog::rewind_to`: a new
  snapshot generation folding the old snapshot and every memory op at or
  before the cut, memory segments removed, pull cursors cleared) and writes
  the files and index from it. `Record` ops are kept whatever their time
  (the ledger file, summaries and transcript copies they describe are not
  rewound either), and the new snapshot's cut covers every op it folds.
  A restore opens only what it wrote (`backup::Place`): the copied registry
  names the backed-up machine's places, which can be live stores of this
  machine, so hosted entries are pointed at this data directory's copy and
  a checkout with its own `.engramdb/` is neither rewound nor reindexed
  (its log is not rewound and not followed either) without
  `--rewrite-checkouts`.
  The restore refuses before writing when `--until` is after the backup
  (`Manifest::created_at`: later device pushes are in no log here) or when
  a backed-up snapshot passed the cut (`oplog::snapshot_cut_in`). A store
  with no log or no checkout here is not rewound (warned). Telemetry and
  foreign families are not rewound. Declared: `rewind_to` writes the new
  snapshot before it removes the old segments, so a crash between folds
  the dropped ops back (the restore is then done again); the cut is HLC
  time, not wall time; and `follow` lasts as long as the epoch, so a device
  that re-bootstraps later follows too (and deletes files of memories the
  server's fold lacks, `replace_log`).
- **Settings writes.** `remote attach` / `detach` edit keys of the global
  config (`storage::config::set_global_keys`), keeping every other line and
  comment, and refuse an edit whose result would not load.
- **Headers.** `[remote] headers_file` holds a proxy's headers; it must be
  the user's and mode 0600. Values are marked sensitive, so they are not
  printed in debug output. The client follows no redirect (it would carry
  the headers to the redirect's host), refuses a URL with a user name or
  password, and warns when headers go over plain `http` to a host that is
  not loopback.
- **Settings writes** (`set_global_keys`): one write per command, through a
  symlink, keeping the file's mode, temp + fsync + rename. A multi-line
  value is refused rather than cut. Declared: two concurrent edits can lose
  one.
- Declared: the embeds a pull starts run in the background; `engramdb sync`
  waits up to 120 s for them, then warns how many are still running.

## The daemon's sync loop (Phase 3.3)

Code: `src/sync/agent.rs` (`spawn_sync_loop`, `install_hint_collector`,
`flush_hints`), the `SyncHint` arm in `src/daemon/server.rs`,
`DeviceSync::{attach_project, verify}` in `src/sync/device.rs`, the flags in
`crates/engram-cli/src/sync_args.rs`. Tests:
`the_daemon_pushes_on_a_hint_and_pulls_at_session_start` and the
`attach-project` / `verify` steps of the two-device test, both in
`crates/engram-cli/tests/cli/sync.rs`.

- **Where it runs.** Only in `engramdb daemon run` (`DaemonOptions::sync_loop`;
  the test daemons leave it off). It re-reads the global config at every
  wake (at least every 30 s), so `remote attach` / `detach` take effect
  without a restart; it does nothing while sync is off or no URL is set.
- **When it syncs.** A full cycle at start, every `[remote]
  pull_interval_secs`, and at once when a session starts (the daemon's
  SessionStart hook pokes it). A push cycle for the hinted stores only,
  `push_debounce_ms` after the first hint; a push cycle pulls those stores
  too. A failed cycle is retried with backoff (from the debounce, at least
  1 s, doubling up to the pull interval).
- **Shutdown.** A running cycle counts as a connection in flight, so the
  idle watchdog does not reap the daemon mid-cycle and the shutdown drain
  waits for it (30 s); then the embeds its applies started get 30 s
  (`drain_ingests`). Declared: what is still embedding after that has no
  vectors until `reindex` (doctor's "Memory vectors" check names it).
- **Full scans.** A store is marked "scanned in full" only after its full
  scan succeeded, and the marks are cleared whenever the loop sees sync turn
  on, so an edit made while sync was off is found.
- **Hints (protocol 7).** A process that writes memories (the CLI, a stdio
  MCP session) records the stores it appended ops to
  (`oplog::set_local_append_hook`) and sends them as one
  `DaemonOp::SyncHint { stores }`: the CLI when its command ends, a stdio
  session every 2 s and at the end. The hint connects only (never spawns a
  daemon), waits at most 500 ms for the `Pong`, and never waits for the
  push. Like any CLI contact with the daemon, no hint is collected under
  `--in-process` / `ENGRAMDB_IN_PROCESS` or (for the CLI) `[daemon]
  use_for_cli = false`. The dashboard flushes every 2 s as well. A hint
  whose store keys all fail to parse is dropped (an empty list means every
  store). Declared: a hint that finds no daemon, or an older one, is dropped;
  the next full cycle pushes the ops. The daemon's own appends are hints
  too. `SyncHint` reads no project directory: the stores are keys.
- **Starting the daemon.** When sync is on in the global file (a URL or
  `[sync] enabled` from the environment or a flag does not count: a spawned
  daemon drops `ENGRAMDB_REMOTE_*` / `ENGRAMDB_SYNC_*`, so it would not
  sync) and no daemon listens, the SessionStart hook starts a detached one (`daemon::spawn_detached`) and
  runs itself in-process; it does not wait. A daemon that answers but is
  older is left to the MCP client's eviction. With `[remote]
  keep_daemon_for_sync`, the loop counts as activity, so the daemon does not
  exit on idle while a server is attached.
- **One cycle per store at a time.** The loop, a foreground `engramdb sync`
  and another device process all take the store's `sync.lock`; a store
  whose lock is held fails for that cycle and is retried. The first-full-scan
  set is process-wide, so the daemon scans each store in full once per life.
- **`sync attach-project <id>`** checks that the server holds `p:<id>`,
  creates `<data>/hosted/<id>` (`hosted/` 0700) and syncs that store. The
  hosted-id rule makes `--dir <data>/hosted/<id>` open it. Afterwards
  `local_keys` lists it, so every cycle keeps it current.
- **`sync verify`** runs a cycle, then per store downloads the server's
  snapshot and compares its fold with the local fold, memory by memory
  (`only_here`, `only_server`, `differ`). A store whose cursor is not the
  snapshot's sequence and epoch (the server moved during the check), or
  that got a local write meanwhile, is "not compared" rather than different;
  the command fails with its own message for each case. A store whose sync
  is off here is left out. A cycle that pushed always pulls afterwards (the
  head it read in `hello` predates its own push), so the cursor ends at the
  server's head.
- **Flags.** `sync` (with its subcommands) and `daemon run` take every
  `[remote]` and `[sync]` key as a flag. They are kept for the process
  (`storage::config::set_sync_flags`) before anything reads the config, so
  the stores the command opens and the sync it runs read the same values.

## Records: the harvest ledger (Phase 3.4)

Code: `OpBody::Record` (`engram-types/src/sync.rs`), `RecordState`
(`oplog/state.rs`), `harvest_state::{replicate, append_replicated}`, the
ledger step of `MemoryStore::{apply_remote, rebootstrap_remote}`
(`store/apply.rs`). Test: the ledger step of the two-device e2e test.

- **The op.** Non-memory data replicates as `Record` ops (`op` = the record
  kind: `ledger`, and later `summary`, `transcript`, `registry`), with a
  `key` (a session id), `at` (the record's own clock reading: a ledger line's
  `hlc`), `fields` (a patch: absent = unchanged, `null` = cleared) and
  `remove`. They are in the memory family and fold into
  `StoreState::records`: per field, last writer wins by `at` (equal `at`:
  `cmp_values`), and a removal clears every field at or before it. That is
  the ledger's own fold rule, and it is order-free, so compaction keeps
  records in the snapshot: a device that re-bootstraps or joins after
  `keep_ops_days` still gets every entry. Declared: an older binary's
  compaction drops `records` from its snapshot. A snapshot an older binary
  wrote that still carries `ledger` ops as an unknown kind is folded into
  `records` when it is read (`StoreState::absorb_carried_records`), so it
  reads as if this binary had seen the ops.
- **What replicates of a ledger line:** `decision`, `memory_ids`,
  `memories_created`, `note`, and a removal. `stage`, `archive` and
  `index_failed_at` describe this machine's transcript copy and index and
  stay local; a line with only those makes no op.
- **Production.** Every local ledger append (`append`, and an adoption)
  records its lines in the root project's op log when sync is on for the
  project and `[sync] ledger` is set. Best-effort, like the append itself
  (the SessionEnd hook must not fail): a refused op is warned and the line
  stays on this device. Sync off is decided before the project id is
  computed.
- **Apply.** Received ledger patches from other devices are appended to the
  project's ledger as lines with their HLC (`append_replicated`, no ops, no
  echo); a re-bootstrap writes every ledger record of the new fold again,
  one line per clock reading, so fields one line wrote together (such as
  `memory_ids` and `memories_created`) stay together. The ledger's fold
  makes both idempotent. Only project stores have a ledger, and
  `[sync] ledger` off on the receiving device skips this step too.
- **A received removal keeps a local copy.** When this device has a
  transcript copy for the session, the removal is written as the reset
  `clear_harvested` writes (decision `unreviewed`, no memories, no note), so
  the copy's entry stays and the copy is still reachable. The two ledgers
  then differ on that session: removed on one device, unreviewed here.
- **Declared gaps.**
  - Ledger lines written before sync was turned on are not sent: only a
    line written after that replicates, and it sends only the fields it
    writes.
  - A re-bootstrap sends back only ledger fields that were in the device's
    fold (fields that replicate); a local line written before sync was on
    is not sent.
  - A re-bootstrap appends every record of the fold again, so the ledger
    grows by one line per received field group until compaction.
  - Adopting a sub-project's ledger records its lines again, including lines
    that arrived from another device. The fold makes this harmless; it costs
    ops.

## Transcript copies (Phase 3.4)

Code: `engram-storage/src/transcript_sync.rs` (the record, the fetcher
hook, `install`), `transcript_archive::{install_blob, ArchiveRef::blob_sha256}`,
`src/sync/blobs.rs` (upload, the server's blob directory, eager and lazy
fetch), the blob routes in `engram-server/src/sync.rs`. Tests:
`transcript_sync::tests`, `sync_routes::blobs_are_stored_under_their_digest_and_served_back`,
the transcript step of the two-device e2e test.

- **Two halves.** A `transcript` record op (key: the session id; fields
  `blob`, the SHA-256 of the compressed file, `bytes`, `original_bytes`,
  `sha256` of the transcript, `archived_at`) in the root project's log, and
  the compressed file as a content-addressed blob. The record folds into
  `StoreState::records`, so it survives compaction.
- **Production.** The SessionEnd hook records the copy it just took, when
  sync is on for the root project and `[sync] transcripts` is set
  (best-effort). A copy taken before this version has no blob digest and is
  not recorded. A full `harvest ledger rm` records a removal;
  `--archive-only` and retention eviction are local and record nothing.
  A harness with no session-end event (the Antigravity CLI) has its copy taken
  after every turn. That copy is not recorded at once, or every turn would
  upload the whole conversation: a device's sync cycle records it before its
  push, once the session has been quiet for an hour
  (`transcript_sync::announce_quiet`). Until then the copy is on this device
  only, and an older announced copy that comes back in a pull does not replace
  it.
- **Upload.** Before a device pushes a batch, it uploads the blob of each of
  its own transcript records in the batch from its copy (blob requests have
  their own 10-minute timeout). A copy evicted or rewritten here before the
  push is not uploaded, and a failed upload (an older server without the
  route, a copy over the server's body limit, a broken link) is warned; in
  both cases the record goes without its blob, so the store's other ops
  are never held back (declared: other replicas cannot fetch that copy).
  A retried or halved batch uploads its blobs again; the server ignores a
  blob it holds.
- **The server** keeps every blob in `<data dir>/sync_blobs/` (0700, files
  0600, never pruned: the server is the archive of record), and as it
  applies a push it installs each announced copy it lacks into its own
  transcript directory and ledger, so its conversation search can index it.
  What to install is read from the fold, not the raw ops, so a record a
  later op removed installs nothing. A received removal retracts the
  server's copy, its ledger reference and every blob the session's records
  named: a session that ended more than once has one per copy. Their names
  are listed in `sync_blobs/sessions/<project>/<session>` as records arrive
  (`blobs::note_blobs`, before the apply), since the fold holds only the
  last one and compaction drops the ops; for a session removed on a server
  from before that list, the names the fold and the kept ops hold are used
  (declared: an older copy whose op was compacted away before the upgrade
  stays). A removal is carried out also with `[sync] transcripts` off or
  the copy evicted. File reads and hashes run on the blocking pool. Declared: the server holds each copy twice; an
  install that fails is not retried (the push is numbered, and a retry of
  it applies nothing); an uploaded blob no record names (a push that then
  failed) is never deleted; a removal leaves the server's `conversations`
  row of the session (a summary removal takes it: see below).
- **A device** fetches a copy it lacks either as the record arrives
  (`[sync] transcripts_fetch = "eager"`) or when a harvest command needs it
  (`lazy`, the default on a device): `harvest::restore_archived_session`
  calls `transcript_sync::fetch_missing`, whose fetcher (`blobs::install_fetcher`,
  registered by every CLI run) looks the session up in the fold, downloads
  the blob on its own thread and runtime, and installs it. On a
  multi-thread runtime the waiting caller is moved off its worker
  (`block_in_place`). A copy here is replaced the same way when the fold
  names a newer one (the session was resumed and archived again
  elsewhere). Nothing is fetched when `[sync] transcripts` is off.
- **Install** checks the blob's digest, then decompresses within the
  recorded size (the bounded decoder) and checks the transcript's digest,
  before it writes the copy (temp file and rename, 0600) and records it in
  the ledger (`set_archive`, which makes no op, so nothing echoes).
- **Declared gaps.**
  - A removal stops later fetches; a copy another device already holds
    stays there until its own eviction or `ledger rm`.
  - A copy a device lacks is fetched only by `harvest show` and the commands
    that index (the `restore_archived_session` path); a re-bootstrap fetches
    nothing eagerly.
  - Retention (`archive_max_bytes`, `archive_retention_days`) stays local
    cache policy; a fetched copy counts toward it like any other.

## Curated summaries (Phase 3.4)

Code: `engram-storage/src/summary_sync.rs` (the record, `lookup`, `snapshot`),
`ops::harvest_index::{set_summary, reattach_summary, forget_session,
apply_replicated_summaries}` and `write_row`'s `reconcile_with_fold`,
`ops::sync_apply`. Tests: `summary_sync::tests`,
`harvest_index::tests::setting_clearing_and_forgetting_a_summary_record_ops_when_sync_is_on`,
`a_replica_follows_the_fold_and_a_later_edit_wins_over_a_clock_ahead`,
`a_replicated_summary_is_embedded_cleared_and_forgotten_on_the_row`.

- **The record.** A `summary` record op per session in the root project's
  log, fields `summary` and `summary_updated_at` (`null` when cleared; an
  empty text reads as a clear). Per field last writer wins by the record's
  HLC.
- **Stamps.** Every record (summary, transcript, registry) is stamped in
  `transcript_sync::append_record`, after the process clock observed every
  stamp the fold already holds for that key. So an edit made after another
  device's edit was received wins, even when that device's clock runs
  ahead (up to the clock's 24-hour observe limit).
- **Production.** `set_summary` (CLI `harvest summary`, `harvest mark
  --summary`, MCP `harvest_mark`), a clear included, records the row's new
  text after the row is written, when it changed, sync is on for the root
  project and `[sync] summaries` is set. `forget_session` (a full `harvest
  ledger rm`) records a removal, before it touches the row. `reindex
  --archive-only` puts carried summaries back through `reattach_summary`,
  which records nothing and leaves a row that already has a summary alone.
  Recording runs on the blocking pool.
- **Apply.** After `ops::sync_apply::apply_remote` (on a device and on the
  server) and after a device's re-bootstrap, each session named by a
  received record is brought to what the **fold** says (not the raw op, so
  an older edit that arrives late changes nothing): a summary is defanged
  and bounded again, embedded into `summary_vec` and stamped with the
  writer's `summary_updated_at` (now, when the record has none); a clear or
  a removal drops text and vector. On a server a removal deletes the row.
  The digest vector is never touched, and applying writes no op. After the
  embed, the fold is read again and the row fetched again: when the fold
  moved on (a local edit, a newer record), the apply gives way, and only the
  summary fields are written onto the fresh row. The apply runs inline (on
  a server, inside the push): one embed per received summary with a row.
- **Rows written later.** Every row an indexing pass writes is reconciled
  with the fold (read once per pass): it takes the fold's summary when that
  differs from the one it carried, and on a server a forgotten conversation
  gets no row (its row is deleted instead).
- **Plan difference, declared.** §7.3 lists `first_prompt`, `cwd`, the
  branch and the timestamps in the record too. They are derived from the
  transcript copy, which replicates on its own, and a replica without the
  copy has no row to put them in, so they stay out of the record.
- **Declared gaps.**
  - An apply that fails (the model did not answer, a width mismatch) is
    warned; it is tried again by the next record for the session, a
    re-bootstrap, or the next time the row is written. An unchanged row is
    not rewritten, so until then the row differs from the fold.
  - A writer that lands between an apply's second read and its upsert can
    be overwritten, with the same healing.
  - Summaries written before this version, or while sync or `[sync]
    summaries` was off, are not recorded until they are written again; a
    fold record for the same session wins over such a local summary when
    the row is next written. Records received while `[sync] summaries` was
    off are applied by the next record, re-bootstrap or row write.
  - On a device, a removal clears the summary but keeps the row while the
    device keeps its copy (a removal does not delete other devices' copies,
    see "Transcript copies").

## Registry facts (Phase 3.4)

Code: `engram-storage/src/registry_sync.rs`, its calls in
`sync::device::DeviceSync::cycle`, the server's `SyncHub::apply` and
`groups subscribe` / `unsubscribe`; name resolution in
`engram-mcp/src/server/network.rs`. Tests: `registry_sync::tests`, the
registry step of the two-device e2e test.

- **The records.** `registry` records in the **global** store's log (so
  they replicate whenever `[sync] global` does): `group:<id>` (`name`),
  `sub:<project id>:<group id>` (`on: true`; a removal unsubscribes) and
  `label:<project id>` (`name`: the directory name of a checkout). Paths
  and parent links stay local (machine topology). An origin URL needs no
  record: a project id is the hash of the normalized origin, so a URL names
  its project anywhere. A `group:` record whose name does not hash to its
  id, and a label that is not one bounded directory name, are ignored.
- **Production.** `groups subscribe` / `unsubscribe` record their change
  (on the blocking pool). After a cycle **pulled the global store without
  error**, `export_missing` records every local group, subscription and
  project label the fold has **no record for at all** (facts from before
  sync was on), never a removal; the next push carries them. Exporting
  after the pull is what keeps a device that joins late from undoing a
  newer record with a stale fact. Only projects that replicate
  (`sync_options` is `Some`) send anything; a hosted project gets no label,
  and a label equal to the project id is never recorded. The first label
  recorded for a project stays (a later rename elsewhere is not recorded),
  so two checkouts with different names do not flip it.
- **Import.** After that export, and on the server after each push to the
  global store and after the first push of a project new to the server,
  the registry follows the fold under the registry lock: groups are added,
  the subscriptions of projects registered here are added or removed, and
  labels are copied into `Registry::labels`. Only canonical project and
  group ids are read from a record (a group store is opened from its id).
  The network server resolves a project name against those labels as well
  as directory names, so a hosted project is found by the name its
  checkouts have.
- **Declared gaps.**
  - A subscription of a project not registered here waits in the fold
    until the next import after it is registered.
  - A local change made while sync was off loses to a fold record for the
    same key at the next import.
  - An older binary drops `labels` from `registry.json` on its next save;
    the next import writes them again.
  - Group deletion does not exist, so nothing removes a `group:` record,
    and `Registry::labels` is never pruned.
  - A subscribe or unsubscribe whose record the op log refused (warned)
    is undone by the next import when the fold holds an older record.
  - An import reads the fold before it takes the registry lock: a
    subscription recorded in between can be undone locally until the next
    import.

## Project aliases (Phase 3.4, plan §5.3)

Code: `registry_sync::{record_alias, alias_refusal, first_aliases}`,
`projects alias` (`engram-cli/src/commands/projects.rs`),
`StoreState::recreate_ops_at`, the alias part of `SyncHub` (`route`,
`merge_pending_aliases`, `merge_alias`, `Pushed::Moved`) and
`network::alias_target`. Tests: `registry_sync::tests` (`alias*`,
`the_first_alias_holds*`),
`oplog::tests::recreated_ops_at_their_own_hlcs_rebuild_the_memory_and_lose_to_newer_writes`,
`sync_routes::an_alias_is_merged_once_and_served_from_its_target`, the alias
step of `project_resolution_refuses_paths_and_suggests_names`, and the e2e
test `an_alias_joins_one_folder_with_two_ids`.

- **The record.** `alias:<from id>:<to id>` (`on: true`) in the global
  store's registry records, written by `projects alias <from> <to>`. The
  command refuses when the global store does not replicate, when the rules
  below refuse, or when the op log did not take the record. One record per
  pair, so two devices that alias one project to two targets keep both
  records. Imported into `Registry::aliases` like every registry fact.
- **Rules, first wins.** Both ids canonical project ids (never `global` or
  a group), `from != to`. `first_aliases` takes the records in the order of
  their `at` and keeps each one unless its source is already an alias or a
  target, or its target is already an alias. So no chain, no cycle and no
  move can form, a kept alias stays kept when later records arrive, and
  every device folds the same set. An alias cannot be removed.
- **Merge first, then serve.** `SyncHub::route` serves `p:<from>` from
  `p:<to>` only once the server merged `from` into `to` (the `merged_into`
  marker in `from`'s log, kept in memory on `HubStore`), or when the server
  holds no log of `from` (nothing to merge). Until then `from` is served
  from itself, so no device re-bootstraps into a `to` that lacks `from`'s
  memories. Routed: a push's ops are rewritten to `to` (ids and HLCs
  kept); a pull and a snapshot read `to`'s feed and fold and name the ops
  and the snapshot `p:<from>`; the heads give `p:<from>` the head and epoch
  of `p:<to>`. A device of `from` then sees a new epoch, re-bootstraps from
  that snapshot and pushes again what the server lacks, so its store
  becomes the union. A marker pins the route: a later registry change does
  not move or undo a merged alias.
- **The merge.** After every push whose import changed the registry, or
  that created the log of a project the alias map names (a flag only the
  merge clears, set again if a run was dropped mid-way), and at each
  maintenance pass of the global store, `merge_pending_aliases` merges
  every alias whose `from` has a log here with no marker. A pair whose
  merge failed is retried only by the maintenance pass, not after every
  push. Under `from.serial`, so no push lands in `from` after its state was
  read:
  - every deletion of `from` that `to` lacks is pushed as a `delete` at its
    HLC (deletes are final; without it a device of `from` that still holds
    the memory would push it back as new);
  - every live memory of `from` that `to` did not delete and does not hold
    under another `create` is pushed at the HLCs its parts carry
    (`recreate_ops_at`: the `create` at `created` with the fields of that
    instant, every other field, each distinct attribute HLC of a link and
    each challenge at its own HLC, each element add with its original tag
    as op id), so a newer write in `to`, or a device's offline edit
    replayed later, still wins, and an element removal of that tag still
    removes it;
  - every record field at its own `at`, and the telemetry rows the log
    still keeps, with their op ids.

  Every other op id is derived from the op's content and `from`
  (`oplog::derived_op_id`), so a repeated run sends the same ops and the
  feed numbers nothing twice. A memory's ops never straddle two pushes (a
  memory with more than `MAX_PUSH_OPS` parts goes in one push of its own).
  Then the marker is written. A push that was waiting for `from.serial`
  finds the marker (`Pushed::Moved`) and goes to `to`. An alias whose
  target was itself merged away (a record stamped earlier, arriving late)
  is warned and skipped.
- **Resolution.** The network server resolves `from` (by id, on
  `/mcp/p/<from>`, or by a name that matches it) to `to`, and leaves `from`
  out of the all-stores fan-in, only once `to` is registered and the merge
  is done, or `from` has neither a log nor a store here; before that `from`
  is served as itself.
- **Declared gaps.**
  - `from`'s files and log on the server stay in place, unserved; the
    hosted directory is not moved or deleted, and its loaded log keeps its
    feed lock for the process's life.
  - A cross-store edge stored with `store: <from>` is not rewritten: on
    the server it reads as `unknown`.
  - A memory both stores hold under different `create`s keeps `to`'s
    copy (warned); one `to` deleted stays deleted.
  - Telemetry rows that `from`'s server log already dropped by retention
    are not copied.
  - A server that has `from` as a checkout of its own keeps writing local
    ops into `from`'s log after the merge; they are not merged. A checkout
    of `from` with sync off has no log: it is never merged, and the network
    server keeps serving it as itself.
  - A field of `from` whose HLC is below the memory's `created` (an edit
    that arrived before its create) is sent at its own HLC too; when `to`
    already holds the same memory, the usual LWW decides.
  - An alias record stamped earlier that arrives after another alias of
    the same project was merged: the fold keeps the earlier one, but the
    server's marker keeps serving the merged target (warned); the
    registry and the network server's resolution follow the fold.

## Telemetry: usage events and hook stats (Phase 3.4)

Code: `OpBody::Events` (`engram-types/src/sync.rs`),
`engram-storage/src/telemetry/replicate.rs`, the telemetry step of
`MemoryStore::apply_remote`. Tests: `replicate::tests`,
`hook_events::tests::a_received_row_adds_the_device_column_once_and_old_rows_stay`,
the usage and hook step of the two-device e2e test.

- **The op.** `{"op": "usage" | "hook_stats", "events": [row, …]}`, each row
  a JSON object with a unique `id`: a usage row is a `memory_events` row
  (`EventRow`); a hook row is `id`, `ts`, `hook`, `ms`, `ok`, `path`,
  `session_id`. At most `ROWS_PER_OP` (100) rows per op, because a pull page
  is bounded by op count, not bytes. A row whose id would not validate as an
  op field is not sent (counted in a warning), so one bad line cannot refuse
  the whole append. The kinds go to the
  telemetry family by name, so the fold never sees them, and compaction
  deletes their segments after `keep_ops_days` without folding.
- **Production.** After a local insert into `memory_events` or
  `hook_events` succeeds (the JSONL drains, the daemon's buffered flush),
  the inserted rows are appended as ops when sync is on for the store and
  `[sync] usage` / `hook_stats` is set. Best-effort: a refused append is
  warned and the rows stay local. A drain that re-inserts rows after a crash
  sends them again; that is harmless (below). Events reach the log at drain
  time, not when they happen, so the hook path is unchanged; a device without
  a daemon sends them after its next maintenance pass or `gc`.
- **Apply.** `apply_remote` takes the rows of ops other devices made and,
  after it released the store's write lock (the usage rollup has its own
  lock), inserts them keyed by time and `id` (a row that is already there stays one
  row), then refreshes the rollup
  rows they touch. A usage row's `store_id` is set to the receiving store. A
  hook row gets the sending device (the op's) in `device`. A row that does
  not parse is skipped and counted in a warning. `[sync] usage` /
  `hook_stats` off on the receiver, or the receiving store's `[stats]
  enabled` off, skips the step.
- **The `device` field** of a `hook_events` row is optional; absent is this
  device. `stats` counts every device's calls together.
- **Declared gaps.**
  - A device that joins after `keep_ops_days` gets only that window of
    events; the snapshot does not carry per-memory usage base counts (§6.11
    of the plan) yet.
  - A received usage event older than the receiving store's rollup
    watermark is stored but not counted, like any late event.
  - Rows a receiver skips (stats or the kind off) or fails to insert (an
    index error) are not inserted later: the pull has moved past their
    ops, and nothing reads the telemetry family back into the tables.
  - A crash between the daemon's insert and its send loses those rows from
    replication (the JSONL drain re-drains its claimed files instead).
  - Rows that arrived from another device are never sent again; a row
    inserted locally and then lost from the log before a push (telemetry
    segments past the window) stays on this device.

## Clock

An `Hlc` is `(physical_ms, counter, device)`, ordered as a tuple. Its text
form is `<ms>:<counter as 4 hex digits>:<device as 16 hex digits>`.
`Hlc::file_key` is a form that sorts as bytes and has no `:`, for file names.

- `HlcClock::tick(wall_ms)` issues a reading after every reading the clock
  has issued or observed. A wall clock that goes backwards does not make a
  reading go backwards. A full counter carries into the next millisecond.
- `HlcClock::observe(hlc)` takes in a reading from another device, so the
  next local reading is after it.
- The log saves the last reading in `oplog/hlc` **before** it writes the ops
  that use it. A crash between the two leaves the clock ahead, never behind.
  A missing or unreadable `hlc` file falls back to the largest HLC in the log.

## Op format

One op is one JSON line:

```json
{"v":1,"id":"0193b2…","hlc":"1765370000123:0004:5f2a9c1e0b7d4a33","dev":"5f2a9c1e0b7d4a33",
 "store":"p:0123456789abcdef","mem":"0193a1…","op":"set","field":"summary","val":"…"}
```

| `op` | Payload |
|---|---|
| `create` | `fields`: every field as written |
| `set` | `field`, `val` |
| `link_put`, `link_propose` | `key` (`to`, `kind`, optional `store`), `attrs` |
| `link_del` | `key` |
| `elem_add` | `set` (`supersedes`, `source_sessions`, or a handoff's `successors` or `loaded_by_sessions`), `elem` |
| `elem_del` | `set`, `elem`, `tags`: the add op ids the writer had seen |
| `challenge_add` | `cid`, `challenge` |
| `challenge_clear` | `cids`: the challenge ids the writer had seen |
| `delete` | none |

Forward compatibility:

- A kind this binary does not know, or an op with a `v` other than 1, parses
  as `OpBody::Unknown` and is written back with the same keys and values.
- A known kind whose payload has an unexpected shape is also kept as
  `Unknown`, because a newer binary may have changed it.
- A key this binary does not know on a known kind is kept in `Op::extra`.
- Only a broken header (`v`, `id`, `hlc`, `store`, or a `dev` that differs
  from the HLC's device) is a parse error. So is a value nested deeper than
  `MAX_VALUE_DEPTH` (64): a snapshot wraps each value in a few more levels,
  and serde_json refuses input deeper than 128, so a deeper op would fold
  into a snapshot that can never be read back.
- An HLC after the year 9999 (`MAX_PHYSICAL_MS`) does not parse, and
  `append_received` refuses an op within a year of that limit
  (`MAX_RECEIVED_PHYSICAL_MS`), so a clock that observed a far-future
  reading can still tick. `HlcClock::try_tick` answers `None` rather than
  issue an unparseable reading. Skew below that is not held back (§6.4: no
  hold).
- `append_received` keeps this device's own ops: after a restore from
  backup, the server can hold own ops the local log lost. An echo of an op
  already in the log is a duplicate that reads drop.
- In the fold, an op with keys this binary does not know is folded **and**
  kept whole in `carried`, so the keys survive a snapshot. A segment line
  that is a JSON object but not a readable op is kept verbatim in `raw`.

`OpBody::validate` checks an op made on this device before it is written:
ids are 1 to 256 bytes with no control characters, a memory id can name a
file (`is_path_safe_id`: no `/`, `\`, `..`, control character, or on
Windows `:`), and `create`/`set` never name a field that has its own ops
(`links`, `supersedes`, `source_sessions`, `successors`,
`loaded_by_sessions`, `challenges`, `id`).

Ops received from another replica are checked by `Op::validate_received`,
which is more lenient than `validate` about kinds, sets and structured
fields but stricter about the memory id: it must be portable
(`is_portable_memory_id`: also no `:`, no Windows device name such as
`con` or `com1`, no trailing dot or space, on every platform), because it
becomes a file name on every replica; and every id, field name, link
key, set name, record key and the keys a newer binary added are 1 to 256
bytes with no control characters. Unknown kinds, sets and record kinds stay
accepted (they are kept verbatim), unless a `mem` they carry is hostile.
Every entry point checks: the server's push answers 400 `invalid_op` naming
the op before anything is applied; a device's apply (`apply_remote`, every
pull) skips such an op with a warning and never folds it; a server
snapshot's memories and carried ops are filtered the same way before a
re-bootstrap (`oplog::drop_unsafe_received`), and so are the device's own
log and fold (an op pulled before this check existed is neither recreated,
merged back nor pushed again; it leaves the log), except a memory whose id
names a file here but not on every system (`con` on Linux): that one is
this device's own, so a re-bootstrap keeps it in the new log, as it was,
and its file stays (it is neither merged back nor pushed);
`append_received` refuses one as the last line. A device never pushes an
op that fails the check (it is dropped with a warning and acknowledged, so
the push does not stop on it), and when a server still answers 400
`invalid_op` (a newer, stricter server) the device drops the op that
message names together with every other unsent op of the same memory
(sent alone, they would build a different memory on the server), warns
that its copy of that memory now differs from the server's, and pushes the
rest; other memories' ops are kept. So a local memory whose id is not
portable stays on that device. Behind them, `write_memory_file` refuses an
id the parsers would refuse, the apply path writes nothing for an id that
cannot name a file, and it looks files up by **exact** id
(`Listings::exact`): the prefix lookup meant for user input let a received
op whose id was a prefix of a live memory's id remove that memory's file.
The server also caps a device's `hello` label and version at 256 bytes,
and its devices file at `oplog::MAX_DEVICES` (1,024) entries, dropping the
one seen longest ago.

A handoff's `handoff` and `predecessors` fields are **write-once**
(`convert::WRITE_ONCE_FIELDS`): they ride the memory's `create`, and once the
fold holds the memory no `set` is ever sent for either. A save writes the new
handoff and a `successors` marker on each predecessor in one locked write
(`MemoryStore::create_with_updates`), the `create` first, so a partial push or
a `restore --until` cut never shows a predecessor continued while its
successor is missing. Deleting a handoff sends an `elem_del` of its id on each
predecessor's `successors`.

## The fold

`StoreState` is the replicated state of one store. `StoreState::apply` is
commutative, associative and idempotent, so the state is a function of the
**set** of ops. Delivery order and duplicates do not matter, and a snapshot
can stand in for the ops it folded. `StoreState::merge` joins two states.

| Data | Rule |
|---|---|
| Fields, including whole lists | Last writer wins by HLC. An equal HLC is broken by `cmp_values`, an order on JSON values that does not depend on map key order. |
| Existence | `create` makes a memory exist. The earliest create is kept. |
| `delete` | Permanent. The memory folds to a marker (id and earliest delete HLC). Every other op for that id, before or after, is ignored. |
| Link presence | The latest of `link_put` and `link_del`. |
| Link attributes | Last writer wins per attribute. Only attributes written after the latest delete count. |
| `link_propose` | Counts only while the key has no put and no delete at all. The latest proposal wins. A rejected edge is never proposed again. |
| `supersedes`, `source_sessions`, `successors`, `loaded_by_sessions` | Observed-remove sets. A remove takes only the add tags it saw, so a concurrent add survives. Removed tags are kept, so a re-sent add stays removed. |
| Challenges | Observed-remove by content id. A cleared id stays cleared; a new challenge has a new id. |
| Unknown kinds, and ops with unknown keys | Kept verbatim by op id in `carried` (a known op is folded as well). Two different ops with one id keep the larger by `cmp_values`. |
| JSON lines that are not ops | Kept verbatim in `raw`. |

**The producer's side of the link rule.** Because a proposal stops counting
once a key has a put or a delete, the first `link_put` on a key that only had
a proposal must carry every attribute it should keep, not only the changed
one. Phase 1 writes it that way.

`StoreState::recreate_ops` turns one memory's present state into ops
(`create`, `link_put` or `link_propose`, `elem_add`, `challenge_add`).
Re-bootstrap uses it.

## Files

```text
<data>/projects/<id>/oplog/       0700 (global/oplog, groups/<gid>/oplog alike)
  lock                            flock held by every call that changes the log
  hlc                             the last HLC issued or observed
  cursors.json                    acked_local (HLC), pulled_seq
  memory/<first>.jsonl            the open segment
  memory/<min>_<max>_<tag>.jsonl.zst   closed segments
  telemetry/…                     the same, for usage and hook-stat ops
  snapshot/<generation>.json.zst  the folded state at the last compaction
```

- `oplog_dir(&StoreKey)` gives the directory. `<data>/sync/device_id` holds
  the device id (`load_or_create_device_id`). An unreadable or malformed id
  file is an error, never replaced. It is created only when absent (a
  synced temp hard-linked into place), so two processes creating it at once
  both use the first id: a replaced id left the loser writing ops no later
  process pushed.
- `materialize_pending.json` beside the log: the memories an interrupted
  apply, re-bootstrap or rewind was writing (see "An apply cut short");
  `edit_base/<id>.json`: a hand-edited file's version from before such an
  apply; `materialize_pending.since`: the checkout whose first scan as the
  log's owner completed (see "One checkout per project store");
  `materialize_pending.forgot`: the stamp whose checkout state a take-over
  already dropped.
- Writers (append, rotation, compaction, re-bootstrap) hold `lock`
  exclusively. Readers (`fold`, `read_family`, `cursors`, `unacked_local`,
  `snapshot`) hold it shared: without it a reader could list a segment that
  a rotation then removes, or read snapshot N while a compaction writes N+1
  and removes the folded segments, and miss ops without an error.
- A batch is durable per family: memory and telemetry ops of one batch go to
  two files. A rotation that fails after the append is logged and retried
  on the next append; the append itself has succeeded.
- Every open goes through `state_file` (`O_NOFOLLOW`, `O_NONBLOCK`,
  regular-file check, unique temps). A refused read is an error, never
  "empty".
- Appends are one `write` on an `O_APPEND` handle, then `fsync`
  (`state_file::append_state_bytes_durable`).
- A segment's ops are in append order. Received ops keep their own HLCs, so
  a closed segment is named by the HLC range it holds, plus a random tag so
  no closed segment replaces another.
- Usage and hook-stat ops (`Family::Telemetry`) go to their own segments, so
  the memory fold reads less. Those kinds are routed by name now, although
  this version does not define them.

## Rotation

When the open segment reaches `OplogOptions::segment_bytes` (4 MiB), its
bytes are compressed with zstd level 3 into a temp, renamed into place, and
only then is the plain file removed. The raw bytes are compressed, so a line
that does not parse is kept as it was. A crash before the removal leaves both
files; the next append rotates the plain file again. Readers dedupe by op id
and the fold is idempotent, so the extra copy never changes the state.

## Compaction (`OpLog::compact_at`)

- **Memory segments** whose newest op is older than `keep_ops_days` (30) are
  folded into a new snapshot and deleted. This happens whether or not every
  device has synced them. An open segment that old is folded too: a store
  with few writes may never fill one.
- **Telemetry segments** that old are deleted without folding. Each replica
  already holds those events in its own tables.
- The new snapshot (next generation) is renamed into place before any
  segment or older snapshot is deleted.
- **On a device** (`keep_unacked_local`, every log but the server's), its own
  memory ops after `cursors.json`'s `acked_local` are first copied into
  carry segments (tag `carry-…`, split at `segment_bytes` so none outgrows the
  read cap). Without this, compaction would fold away the unsent ops that a
  re-bootstrap must push. A pass whose only old segments are carry segments
  whose ops are all still unsent does nothing, instead of writing the same
  snapshot again. The server, and a device with no remote, leave it off.
- A snapshot that does not parse back, or is over `MAX_SNAPSHOT_BYTES`, is
  never written. A snapshot with a newer `v` is refused when read.
- **Who compacts.** The server: its maintenance full pass
  (`SyncHub::compact`, the log and the feed together). A device: the
  device cycle, after a store's cycle succeeded, at most once an hour per
  store per process (`sync::device::compact_when_due`, under the store's
  sync lock). A device that never runs a cycle (sync on, no remote) does
  not compact; its log grows until it does.

## Re-bootstrap (`OpLog::rebootstrap_at`)

A device whose pull cursor is older than the server's oldest kept op gets
the server's snapshot (`OpLog::snapshot` on the server) and calls
`rebootstrap_at(now, snapshot, seq)`. It refuses a log opened without
`keep_unacked_local`, and a snapshot with a newer `v`:

1. The previous fold is computed, and the device's memory ops after
   `acked_local` are set aside.
2. The new state is the server snapshot plus those ops.
3. A memory that exists here, is absent from the new state and is not
   deleted there cannot come from a correct history. If one is found anyway,
   it is merged back (step 5), never dropped; what merge-back cannot
   restate is recreated with fresh ops (`recreate_ops`). Neither happens
   with `follow: true` (below): such a server lacks memories on purpose.
4. The clock observes the snapshot's largest HLC and its `cut`. Local
   `raw` lines are added to the written snapshot.
5. **Merge back** (`StoreState::merge_back_ops`), unless the snapshot has
   `follow: true` (`oplog::follows`): for every deleted marker, live memory
   and record of the previous fold, the ops that restate it at the HLCs the
   fold holds (`state_ops_at`: `recreate_ops_at` plus link deletes, set
   removals with their tags and cleared challenges; set adds keep their tag
   as op id). Each op is applied to a copy of the new state that holds only
   that memory or record, and kept only if it changes it, so a part the
   server has, or has newer, gives nothing. It runs before the recreation
   check of step 3. The kept ops are applied to the new state and join `unacked`.
   Their HLCs are at or below `acked_local`, so their ids go into the
   cursor's `pending_push` **before** the carry is written (a crash between
   the two leaves an id with no op, never an op nothing would push).
   `unacked_local` and compaction's carry count an op as unsent when it is
   this device's after `acked_local` **or** its id is in `pending_push`;
   `ack_pushed` removes acknowledged ids, and moves `acked_local` over this
   device's own ops only. A pending id whose op is no longer kept is dropped
   at the next re-bootstrap. Ops kept whole in `carried` (an unknown memory
   field the fold cannot restate) are not merged back (warned). A merged-back
   transcript record of another device takes its copy along when this device
   has it (`blobs::upload_for`).
6. Files: the kept ops as a new segment, then the server snapshot as the
   next generation (in that order: until the snapshot is in place the old
   one still holds `previous`, so a crash re-reads it and the carry folds
   in idempotently), then the old memory segments and snapshots are deleted
   and `pulled_seq` is set. Telemetry segments are not touched.

The outcome holds `previous`, `state` and `unacked`. The caller (Phase 3)
runs the external-change scan before, and after it materializes the
difference, pushes `unacked` and pulls the tail.

## Declared losses

- A crash in the middle of an append can leave a torn last line. Reads skip
  it and count it (`ReadOutcome::malformed`). The call that wrote it had not
  returned, so the op was never reported as written.
- Lines that are not JSON at all (torn writes) in a segment that compaction
  folds are dropped, with a warning.
- Telemetry older than the window is deleted, sent or not.
- Lines kept in `raw` (JSON this binary cannot read as an op) stay on this
  replica: they are never pushed, so two replicas can differ in `raw`.
- A superseded memory can end up open. One device deletes the memory that
  superseded it, which clears its `invalidated_at`, while another device adds
  a new memory that supersedes it too. The delete's write can be the later
  one, and an apply only folds fields: it does not look for another
  superseder. Every replica agrees, and `doctor` ("Memory edges") names the
  pair on each; `engramdb link <new> supersedes <old>` closes it again.

## Tests

- `any_order_with_duplicates_folds_equal`: 400 random op sets, each folded in
  several random orders with duplicates. HLCs come from a small range, so
  equal HLCs and the tie-break are common.
- `compaction_at_any_cut_preserves_the_fold`: a prefix folded into a
  snapshot (through JSON) plus the tail, and a join of two halves, equal the
  whole fold.
- `every_device_converges_to_the_server_state`: three devices with skewed
  clocks and a server, on disk, with small segments. Random writes, pushes,
  pulls, compactions on every replica and gaps of up to 40 days, so devices
  fall behind and re-bootstrap. After a settle phase every device's fold
  equals the server's. The test fails if no case re-bootstraps or compacts.
- The random op sets include unknown kinds and unknown keys.
- Review regressions: unknown keys and foreign lines survive compaction, ops
  sharing an id fold the same in any file order, own echoes change nothing,
  a far-future op is refused while local writes keep working, carry segments are split and not re-folded, re-bootstrap
  refuses a newer snapshot and a log without `keep_unacked_local`, a reader
  thread never sees a partial state during rotation and compaction, and the
  deepest accepted value folds into a readable snapshot.
- Single-rule tests: deletes are final, a proposal never changes a decided
  link, observed-remove sets keep concurrent adds, a list is replaced whole,
  unknown ops survive a snapshot, a symlinked segment is refused, a torn line
  is skipped, compaction keeps unacknowledged ops on a device.

## Performance

Measured in Phase 5; the numbers, the harnesses and the declared limits
are in [sync-performance.md](./sync-performance.md). A local write with
sync on costs the diff, one append with `fsync` and one in-place clock
write with `sync_data`, under the write lock it already holds.
