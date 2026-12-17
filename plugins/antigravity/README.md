# EngramDB Plugin for Google Antigravity (CLI `agy` & App/IDE)

Native Antigravity plugin bundling the `engramdb` MCP server (`mcp_config.json`), lifecycle hooks (`hooks.json`), an always-on rule (`rules/engramdb.md`), and Agent Skills (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`, `engram-train`).

## Prerequisites

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version
```

## Installation

### Option A — Global plugin (shared across Antigravity CLI `agy` and App/IDE)

Copy or symlink this directory into `~/.gemini/config/plugins/engram`:

```bash
mkdir -p ~/.gemini/config/plugins
cp -r plugins/antigravity ~/.gemini/config/plugins/engram
```

### Option B — Workspace-scoped (`.agents/`)

Copy the individual pieces into your repository's `.agents/` directory:

```bash
mkdir -p .agents/rules .agents/skills
cp plugins/antigravity/mcp_config.json .agents/mcp_config.json
cp plugins/antigravity/rules/engramdb.md .agents/rules/engramdb.md
cp -r plugins/antigravity/skills/* .agents/skills/
```

Start `agy` and verify the MCP server is connected with `/mcp list`. Initialize a store in your project with `engramdb init`.
