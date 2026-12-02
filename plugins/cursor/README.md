# EngramDB Plugin for Cursor

Connects Cursor to EngramDB via MCP, Cursor lifecycle hooks, and an always-apply `.mdc` rule.

## Prerequisites

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version
```

## Installation

### Project-scoped (recommended)

Copy the config files into your project's `.cursor/` directory:

```bash
mkdir -p .cursor/rules
cp plugins/cursor/mcp.json .cursor/mcp.json
cp plugins/cursor/hooks.json .cursor/hooks.json
cp plugins/cursor/rules/engramdb.mdc .cursor/rules/engramdb.mdc
```

Initialize a store in the project if you haven't already:

```bash
engramdb init
```

### Global (all projects)

Merge `mcp.json` into `~/.cursor/mcp.json` and `hooks.json` into `~/.cursor/hooks.json`. EngramDB hooks are no-ops in directories without an `.engramdb/` store.

### Local LoRA training (optional)

If you installed the optional `engram-train` binary, run `engramdb train prepare`, `engramdb train rerank`, or `engramdb train embed` from Cursor's integrated terminal.
