# EngramDB Agent & Harness Plugins

EngramDB exposes a single binary (`engramdb`) that speaks MCP (`engramdb serve --dir .`), lifecycle hooks (`engramdb hook <event> --dir .`), and optional local LoRA fine-tuning (`engramdb train <args...>`).

Every integration below wires the same MCP server and memory workflow directives into your coding agent or IDE harness.

## Supported Harnesses

| Harness | Location | MCP Server | Lifecycle Hooks | Commands / Skills / Workflows |
|---|---|---|---|---|
| **Claude Code** | [`.claude-plugin/`](../.claude-plugin/) + [`commands/`](../commands/) | Yes (`engramdb serve`) | Yes (7 events via `engramdb hook`) | `/engram:reflect`, `/engram:harvest`, `/engram:train` |
| **Antigravity (CLI `agy` & IDE)** | [`antigravity/`](./antigravity/) | Yes (`mcp_config.json`) | Yes (`hooks.json`, 5 events) | Rules + Skills (`/engram-reflect`, `/engram-harvest`, `/engram-train`) |
| **Cursor** | [`cursor/`](./cursor/) | Yes (`mcp.json`) | Yes (`hooks.json`) | Always-on rule (`rules/engramdb.mdc`) |
| **OpenAI Codex CLI** | [`codex/`](./codex/) | Yes (`config.toml`) | — (MCP + `AGENTS.md`) | Agent Skills (`engram-reflect`, `engram-harvest`, `engram-train`) |
| **Gemini CLI** | [`gemini-cli/`](./gemini-cli/) | Yes (`gemini-extension.json`) | — (MCP + `GEMINI.md`) | `/engram:reflect`, `/engram:harvest`, `/engram:train` |
| **OpenCode** | [`opencode/`](./opencode/) | Yes (`opencode.json`) | Yes (`plugins/engramdb.ts`) | `/reflect`, `/harvest`, `/train` |
| **VS Code / GitHub Copilot** | [`vscode-copilot/`](./vscode-copilot/) | Yes (`mcp.json`) | — (MCP + instructions) | Prompt files (`engram-reflect`, `engram-harvest`) |
| **Windsurf** | [`windsurf/`](./windsurf/) | Yes (`mcp_config.json`) | — (MCP + rules) | Workflows (`engram-reflect`, `engram-harvest`) |

## Prerequisites

Install `engramdb` and make sure it is on your `PATH`:

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version
```

Optional: to enable `engramdb train` (local, offline LoRA fine-tuning), also install the optional `engram-train` binary from [GitHub Releases](https://github.com/egeapak/engramdb/releases) or build it with `cargo install --locked --path tools/engram-train`.
