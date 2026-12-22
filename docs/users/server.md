# Running a server

`engramdb serve --listen` runs EngramDB as a long-lived network server. It is
for one person: you, with several machines and several agents.

- **Devices sync with it.** Each machine keeps a full local copy of its
  memories and replicates every change through the server (`engramdb remote
  attach`). Everything local keeps working while the server is unreachable.
- **Agents can talk to it directly.** An agent that has no local EngramDB (a
  cloud agent, a second machine without a checkout) connects to the server's
  `/mcp` endpoint and reads and writes every store, as a local session does.

The command reference is in [cli-reference.md](./cli-reference.md#serve--start-the-mcp-server)
(`serve`) and [cli-reference.md](./cli-reference.md#remote--sync--replicate-with-a-self-hosted-server)
(`remote`, `sync`). Every setting is in the
[Global settings reference](./configuration.md#global-settings-reference).

## Security: the server has no sign-in

Anyone who can reach a listen address can read, change and delete every
memory. What they write replicates to every device, and every agent reads it.

So:

- Listen on loopback (`127.0.0.1:7443`) or on a tailnet address only.
- Put something in front of the server that decides who gets through:
  Tailscale, or Cloudflare Tunnel with Cloudflare Access, or any reverse proxy
  that authenticates. Examples are in [`packaging/proxy/`](../../packaging/proxy/README.md).
- The proxy also gives you HTTPS. The server itself speaks plain HTTP.

The server still checks two things itself: the `Host` header (so a web page
cannot reach it through DNS rebinding) and the `Origin` header of browser
requests. A proxy that forwards the public host name in `Host` needs that name
listed: `--allowed-host memory.example.com`, `ENGRAMDB_SERVER_ALLOWED_HOSTS`, or
`[server] allowed_hosts` in the global config file.

## Install

You need one of:

- the `engramdb` binary (Linux x86-64 or ARM64; see
  [installation.md](./installation.md#from-a-release-archive)), run by systemd;
- Docker (amd64 or arm64).

Plan for about 1 GiB of memory with every model loaded, and disk space for
your stores, their op logs and the transcript copies.

**Use a local disk.** The data directory must be on a local filesystem: the
write lock is `flock`, and the op log and every file write rely on fsync and
rename. NFS, SMB and FUSE network mounts do not guarantee these, and the
index's locks (LMDB) do not work across machines. The server warns at start
when its data directory is on a network filesystem, and since 0.11 a store
there does not open (Linux and macOS).

### With systemd

The unit file is [`packaging/systemd/engramdb-server.service`](../../packaging/systemd/engramdb-server.service).
It runs the server as the system user `engramdb`, listens on
`127.0.0.1:7443`, and keeps its data in `/var/lib/engramdb/data`, the model
cache in `/var/cache/engramdb/models` and its config directory in
`/var/lib/engramdb/config`. The config directory holds the global
`config.toml` and the registry (`registry.json`), which the server writes, so
it is under `/var/lib` and not under `/etc`.

```bash
sudo install -m 0755 engramdb /usr/bin/engramdb
sudo install -m 0644 packaging/systemd/engramdb-server.service /etc/systemd/system/
sudo install -m 0644 packaging/systemd/engramdb-server.sysusers /usr/lib/sysusers.d/engramdb.conf
sudo systemd-sysusers
sudo systemctl daemon-reload
sudo systemctl enable --now engramdb-server
journalctl -u engramdb-server -f      # the log
```

To change a setting, run `sudo systemctl edit engramdb-server` and add
`Environment=` lines, or edit `/var/lib/engramdb/config/config.toml`. Then
`sudo systemctl restart engramdb-server`.

### With Docker

```bash
docker run -d --name engramdb --restart unless-stopped \
  -p 127.0.0.1:7443:7443 \
  -e ENGRAMDB_SERVER_ALLOWED_HOSTS=memory.example.com \
  -v engramdb-data:/data -v engramdb-config:/config -v engramdb-models:/models \
  ghcr.io/egeapak/engramdb:latest
```

`latest` is the newest release. When you upgrade a 0.10 server, do not pull it
yet: see [Health, logs and upgrades](#health-logs-and-upgrades).

Or with Compose: [`packaging/docker/compose.yaml`](../../packaging/docker/compose.yaml).

- The image runs as uid 10001, not root. It is distroless
  (`gcr.io/distroless/cc-debian13`): it holds the `engramdb` binary, glibc
  and CA certificates, and no shell or package manager. Run any command
  without a shell: `docker exec engramdb engramdb doctor`. Do not run it in a
  second container on the same volumes (`docker run --rm -v …`): every
  container's first process has the same process id, which the index's locks
  tell processes apart by, so the second container's reads are refused.
- Three volumes: `/data` (every store, op log and transcript copy), `/config`
  (the registry `registry.json`, which the server writes, and the optional
  global `config.toml`) and `/models` (the model cache, so a new container
  does not download the models again). Keep `/data` and `/config` on
  persistent volumes: without the registry, the server does not know its
  projects.
- Inside the container the server listens on `0.0.0.0:7443`
  (`ENGRAMDB_SERVER_LISTEN`). Publish the port on loopback only, as above,
  unless a proxy container on the same Docker network reaches it.
- The health check runs `engramdb health`, which asks `/readyz`. When you
  move the listen port with `ENGRAMDB_SERVER_LISTEN`, set
  `ENGRAMDB_HEALTH_PORT` to the same port.
- Every setting comes from an `ENGRAMDB_*` variable or from `/config/config.toml`.
  Flags go after the command: `docker run … ghcr.io/egeapak/engramdb serve --listen --fan-in-max-stores 200`.

The image is published to the GitHub Container Registry for each release
tag. A new package there is private. To pull it without signing in, make the
package public once in its GitHub package settings.

To build the image from a checkout instead:
`docker build -f packaging/docker/Dockerfile -t engramdb .`

### By hand

```bash
engramdb serve --listen 127.0.0.1:7443
```

The data, config and model directories are your user's own (see
[installation.md](./installation.md)), or the ones `ENGRAMDB_DATA_DIR`,
`ENGRAMDB_CONFIG_DIR` and `ENGRAMDB_MODEL_CACHE_DIR` name.

## Configure

Settings come from, in this order: a flag, an `ENGRAMDB_*` environment
variable, the global config file, the default. Under `serve --listen` the
settings load strictly: an invalid value stops the server at start and names
the setting.

The settings you are most likely to change:

| Setting | Why |
|---|---|
| `server.listen` | Where to listen. A bare `--listen` reads it. |
| `server.allowed_hosts` | The host names your proxy forwards. |
| `server.fan_in_max_stores` | How many stores a `query` on `/mcp` with no `project` searches (default 1000). |
| `server.max_concurrent_ingests` | How many memories are embedded at once (default 2). Raise it on a machine with many cores. |
| `server.keep_all_transcripts` | Keep every transcript copy (default `true`). With `false`, each project's maintenance pass applies the `[harvest]` retention limits to the transcript copies. The uploaded blobs under `sync_blobs/` are not pruned. |
| `server.local_daemon` | Serve the model daemon socket from the server process, so the `engramdb` commands and hooks on the server machine use the server's models. The socket admits only the server's own user, so this helps only when you run the server as your own user, not as the `engramdb` system user. |
| `daemon.idle_timeout_secs` | How long an unused model stays loaded (the server hosts its own models). |

How often a store gets its maintenance pass is that store's own
`[maintenance] interval_secs`, in its project config. A store with
`[maintenance] enabled = false` (or a server started with
`ENGRAMDB_DISABLE_AUTO_MAINTENANCE`) still gets the sync part of the pass on
that interval: changes made on the server machine outside the server reach
devices, and old ops are removed from the feed.

`[security]` switches default to *allow* on the server, because you reach every
project through it. Set one to `false` to close it.

## Connect devices

On each machine that has EngramDB:

```bash
engramdb remote attach https://memory.example.com
```

With Cloudflare Access (or another proxy that wants headers), put the headers
in a file with mode 0600, one `Name: value` per line, and add
`--headers-file <file>`.

`remote attach` pushes every memory the machine has, pulls the server's, and
from then on the shared daemon syncs in the background.

By default it also uploads the machine's transcript copies: the verbatim
Claude Code conversations the SessionEnd hook keeps for harvest, with every
prompt, tool output and anything pasted into the chat. The server keeps every
copy (`[server] keep_all_transcripts = true`). To keep them on the machine, set
this in its global config before `remote attach`:

```toml
[sync]
transcripts = false
```

`engramdb sync status` shows what is not sent yet; `engramdb sync verify` compares every store with
the server's copy. In a git checkout, a memory file you deleted is sent as a
delete only after git has answered: while git is missing, too slow or in the
middle of a merge or a rebase, the delete waits, the command warns, and the next
sync looks again. When git also removed or moved memory files since the last
sync, a delete may not be sent at all: use `engramdb delete` to delete a memory
for good. That also works for a memory that has no file in this checkout, by
its id; `engramdb sync status` and `engramdb doctor` name those. The other way
round, two kinds of git command look like a delete of your own, and the next
sync **deletes the memories on every device**, also when you committed nothing:
`git clean` of memory files that were never committed, and a command that puts
an older version of the whole directory back (`git restore --source=<old>`,
`git checkout --no-overlay <old> -- <dir>`, `git read-tree -m -u <old>`), for
the memories that version lacks. Put the files back before the next sync, or
leave `.engramdb/` out of the command. A project that has no checkout on this machine can be
replicated with `engramdb sync attach-project <id>`.

Two clones of one repository on the same machine share one project id.
Only the clone registered first (the one `engramdb doctor` does not warn
about under "Checkout identity") syncs; memories written in the other clone
are not sent to the server, and changes from other machines are written
into the first clone only.

## Connect agents directly

An MCP client connects to:

- `https://memory.example.com/mcp`: every store. A call with no `project`
  writes to the global store; a `query` with no `project` searches every store.
- `https://memory.example.com/mcp/p/<project>`: one project. `<project>` is
  its id, its git remote URL, its directory name, `global` or `group:<name>`.

For Claude Code, in `.mcp.json` or `~/.claude.json`:

```json
{
  "mcpServers": {
    "engramdb": {
      "type": "http",
      "url": "https://memory.example.com/mcp",
      "headers": {
        "CF-Access-Client-Id": "<id>.access",
        "CF-Access-Client-Secret": "<secret>"
      }
    }
  }
}
```

The `headers` are only for a proxy that wants them. Keep a file that holds a
secret out of any repository.

## Health, logs and upgrades

- `GET /healthz` answers 200 while the process runs. `GET /readyz` answers 503
  until every store was opened (and migrated, after an upgrade) at start, then
  200.
- The log goes to stderr. `RUST_LOG=info` adds the startup and maintenance
  lines. Memory text is never logged.
- To upgrade, replace the binary (or pull the new image) and restart. The
  first start after an upgrade can migrate each store; `/readyz` waits for
  that.
- **From 0.10 to 0.12, start 0.11 once in between.** 0.11 copies each store's
  usage counts, statistics and vectors into the new index; 0.12 does not read
  the old one, so a store that skipped 0.11 loses the counts and statistics
  and is embedded again. Take a backup, start 0.11 on the same volumes
  (`ghcr.io/egeapak/engramdb:0.11`), wait until `/readyz` answers 200, then
  start 0.12.
- Upgrade the server before or together with the devices. A device that
  receives a change in a newer format keeps it and passes it on unchanged.
- Stopping takes a second or two. Every step is bounded: requests get 15 s,
  each background task 15 s, embeddings that are still running 10 s.

**Open files.** An open store takes 4 file descriptors (8 with its usage
statistics), and a query over every store opens them all for 30 seconds. The
server raises its own soft limit to the hard limit when it starts. The
systemd unit sets both to 65536. By hand or in a container, a hard limit
(`ulimit -Hn`) of 8 times the number of stores and some spare is enough; over
it, a query names the stores it could not open in `stores_unreadable`.

## Back up

Every device holds a full copy of what it replicates, and the server holds
everything. To back up the server, run:

```bash
engramdb sync backup --out /backups/engramdb-$(date +%F)
```

Run it as the server's user, with the server's `ENGRAMDB_DATA_DIR` and
`ENGRAMDB_CONFIG_DIR` (with systemd: `sudo -u engramdb env
ENGRAMDB_DATA_DIR=/var/lib/engramdb/data
ENGRAMDB_CONFIG_DIR=/var/lib/engramdb/config engramdb sync backup --out …`;
with Docker: `docker exec engramdb engramdb sync backup --out /data-backup/…`
on a mounted volume). The server can keep running: each store is copied
under its write lock, so no memory write falls inside its copy. Some writes
take no store lock: a line that a hook or the harvest ledger appends, a
transcript copy or an uploaded blob that is being installed. Such a line can
be cut and such a file can be caught half-written or missed; stop the server
first for an exact copy. The backup directory is mode 0700 and holds
every memory and conversation: keep it as private as the data directory.

The backup leaves out what can be made again: the index rows and relations
(the `memories` and `edges` tables, rebuilt from the memory files) and the
model cache. Since 0.11 it keeps the memory vectors, so a restore embeds
nothing again, and each store's tables are JSON Lines files compressed with
zstd (`tables/<store>/<table>.jsonl.zst`, backup format 2). 0.12 refuses a
backup that 0.10 or earlier made (format 1, LanceDB tables): restore it with
0.11, open every store there once, take a new backup there and restore that
one. 0.10 refuses a format 2 backup.

To restore, on a machine with an empty data and config directory and the
server stopped:

```bash
engramdb sync restore --from /backups/engramdb-2026-12-14
```

The restore checks every file it will write before it writes one, and
refuses when one is already there. Then it copies everything back and
rebuilds each store's index. A restore that stops partway (a crash, a full disk)
leaves a partial copy, which the next restore refuses: delete the contents of
the data directory and the registry file, then run the restore again.

A checkout's `.engramdb/` is written back only into a checkout that is on the
machine. For a checkout that is not (not cloned yet, or another home
directory), the report names the copy under `checkouts/` to put back after
you clone it.

A checkout that already has its own `.engramdb/` is left as it is: the restore
does not rewind it, does not reindex it and says so. So you can try a backup on
the machine that made it: set `ENGRAMDB_DATA_DIR` and `ENGRAMDB_CONFIG_DIR` to
new directories, and the live checkouts and the live server's stores do not
change. A hosted project is restored into the new data directory, and the
restored registry names it there. On a machine that replaces the old one, where
you cloned a repository with committed memories before the restore, either run
`engramdb reindex` in that checkout after the restore, or restore with
`--rewrite-checkouts`, which also reindexes such checkouts and, with `--until`,
rewinds their memory files.

The backup holds the machine's sync device id. Restore it onto the machine
it came from, or onto a new server that replaces the old one. Do not restore
a device's backup onto a second device while the first one still syncs: two
devices with one id can make clashing op ids. The restored
server starts a new numbered feed. On their next sync, every device sees the
new feed and takes a full copy from the server. A change a device had not
sent yet is pushed again. A change the server received after the backup is
not lost while a device still holds it: each device pushes back what the
restored server lacks (memories, edits, deletes, links, ledger and summary
records), at the time it was first made. When the server and a device both
changed the same field, the newer change wins. A change only the server had
is lost.

To go back to an earlier time, add `--until` with an RFC 3339 time:

```bash
engramdb sync restore --from /backups/engramdb-2026-12-14 \
  --until 2026-12-14T09:30:00Z
```

The restore then replays each store's op log only up to that time. Memory
files and the index show each memory as it was at that time; a memory made
later is gone. The time must be before the backup was taken and after the
last compaction in the backup's logs (`[sync] keep_ops_days` back at most);
otherwise the restore refuses and writes nothing. Only memories go back:
the harvest ledger, summaries, usage and hook statistics, and transcript
copies stay as they were in the backup. A store with no op log (sync was
off) or with no checkout on this machine is restored as it was in the
backup, with a warning. The time is the time the server's clock gave each
change, so a change from a device whose clock ran ahead can fall on the
wrong side of it.

After such a restore the server tells every device to follow it: devices
take the server's state and push back nothing they had from after that
time, only their own unsent changes. This lasts until the server's feed
starts again (a later restore), so a device that joins later also takes the
server's state as it is.

## The dashboard behind the proxy

The dashboard is its own process, on its own host name:

```bash
engramdb dashboard --bind 127.0.0.1 --port 7341 --no-open \
  --public-origin https://dash.example.com
```

It prints a sign-in URL that holds a token for this run. Put the dashboard
behind the same proxy as the server. See [dashboard.md](./dashboard.md).
