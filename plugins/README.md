# EngramDB Agent & Harness Plugins

EngramDB exposes a single binary (`engramdb`) that speaks MCP (`engramdb serve --dir .`), lifecycle hooks (`engramdb hook <event> --dir .`), and optional local LoRA fine-tuning (`engramdb train <args...>`).

`harvest` and conversation search read the sessions of Claude Code, the Antigravity CLI and pi. For the others, EngramDB is memory only.

Every integration below wires the same MCP server and memory workflow directives into your coding agent or IDE harness.

## Supported Harnesses

| Harness | Location | MCP Server | Lifecycle Hooks | Commands / Skills / Workflows |
|---|---|---|---|---|
| **Claude Code** | [`.claude-plugin/`](../.claude-plugin/) + [`commands/`](../commands/) | Yes (`engramdb serve`) | Yes (8 events via `engramdb hook`) | `/engram:reflect`, `/engram:harvest`, `/engram:handoff`, `/engram:resume`, `/engram:train` |
| **Antigravity (CLI `agy` & IDE)** | [`antigravity/`](./antigravity/) | Yes (`mcp_config.json`) | Session start, prompt, and a transcript copy after each turn (`hooks.json`) | Rules + Skills (`/engram-reflect`, `/engram-harvest`, `/engram-handoff`, `/engram-resume`, `/engram-train`) |
| **pi** | [`pi/`](./pi/) | Yes (registered by the extension) | Yes (`extensions/engramdb.ts`: session start and end, prompt, file and `bash` tools, compaction, handoff reminder) | Skills (`/skill:engram-reflect`, `/skill:engram-harvest`, `/skill:engram-handoff`, `/skill:engram-resume`, `/skill:engram-train`) |
| **Cursor** | [`cursor/`](./cursor/) | Yes (`mcp.json`) | — (MCP + rules) | Always-on rule (`rules/engramdb.mdc`) |
| **OpenAI Codex CLI** | [`codex/`](./codex/) | Yes (`config.toml`) | — (MCP + `AGENTS.md`) | Agent Skills (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`, `engram-train`) |
| **Gemini CLI** | [`gemini-cli/`](./gemini-cli/) | Yes (`gemini-extension.json`) | — (MCP + `GEMINI.md`) | `/engram:reflect`, `/engram:harvest`, `/engram:handoff`, `/engram:resume`, `/engram:train` |
| **OpenCode** | [`opencode/`](./opencode/) | Yes (`opencode.json`) | Yes (`plugins/engramdb.ts`) | `/reflect`, `/harvest`, `/handoff`, `/resume`, `/train` |
| **VS Code / GitHub Copilot** | [`vscode-copilot/`](./vscode-copilot/) | Yes (`mcp.json`) | — (MCP + instructions) | Prompt files (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`) |
| **Windsurf** | [`windsurf/`](./windsurf/) | Yes (`mcp_config.json`) | — (MCP + rules) | Workflows (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`) |

## Handoffs in other harnesses

Every harness gets the handoff commands (save a note for the next session, then load it there) and a rule that names the `handoff_save` / `handoff_load` tools. Only Claude Code and pi pass EngramDB a session id, so elsewhere a save must name its predecessor (`predecessors`) or say it has none (`no_predecessor: true`); the commands say so. The handoff hooks (session-start digest, save reminders, the Stop nudge, automatic drafts) work in Claude Code and pi. Antigravity's session start shows the open handoffs too. Its other handoff hooks are not wired, because its tool hooks cannot add context and how it names MCP tools to a hook is not documented.

## Prerequisites

Install `engramdb` and make sure it is on your `PATH`:

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version
```

Optional: to enable `engramdb train` (local, offline LoRA fine-tuning), also install the optional `engram-train` binary from [GitHub Releases](https://github.com/egeapak/engramdb/releases) or build it with `cargo install --locked --path tools/engram-train`.
