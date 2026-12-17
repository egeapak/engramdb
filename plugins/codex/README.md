# EngramDB Integration for OpenAI Codex CLI

Wires EngramDB's MCP server, `AGENTS.md` memory directives, and Agent Skills (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`, `engram-train`) into Codex CLI.

## Installation

1. Add the MCP server to `~/.codex/config.toml` (or `.codex/config.toml` in a project):
   ```bash
   cat plugins/codex/config.toml >> ~/.codex/config.toml
   ```
   Or register via CLI:
   ```bash
   codex mcp add engramdb -- engramdb serve --dir .
   ```

2. Install the Agent Skills globally (or into `.agents/skills/` per project):
   ```bash
   mkdir -p ~/.codex/skills
   cp -r plugins/codex/skills/* ~/.codex/skills/
   ```

3. Append `plugins/codex/AGENTS.md` to your project's `AGENTS.md` (or `~/.codex/AGENTS.md`).
