# User Documentation

## Start here

1. [installation.md](./installation.md) — install and verify.
2. [quickstart.md](./quickstart.md) — first store in five minutes.
3. [claude-code.md](./claude-code.md) — plugin and hooks.

## Reference

- [cli-reference.md](./cli-reference.md) — every subcommand and flag.
- [configuration.md](./configuration.md) — `config.toml` schema.

## Concepts

- [projects-and-worktrees.md](./projects-and-worktrees.md) — project IDs, global store, worktree routing.
- [embeddings.md](./embeddings.md) — models, backends, fingerprinting, reindex.
- [daemon.md](./daemon.md) — shared embedding daemon.
- [dashboard.md](./dashboard.md) — the local web dashboard (`engramdb dashboard`).
- [server.md](./server.md) — run a server (`serve --listen`) that your devices sync with and agents connect to: systemd, Docker, proxies.
- [links.md](./links.md) — typed links between memories (`link`, `unlink`, `links`, `challenge --against`).
- Epistemic classes, validity windows, and task-scoped memories: [cli-reference.md](./cli-reference.md) (`verify`, `task`, invalidation flags), [configuration.md](./configuration.md) (`[epistemic]`, situation weighting), and [claude-code.md](./claude-code.md) (the six hooks).

## [troubleshooting.md](./troubleshooting.md)

Symptom → fix.
