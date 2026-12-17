# EngramDB Plugin for OpenCode

Connects OpenCode to EngramDB via `opencode.json` (MCP server), a TypeScript lifecycle hook plugin (`plugins/engramdb.ts`), and custom commands.

## Installation

1. Merge `plugins/opencode/opencode.json` into your project's `opencode.json` (or `~/.config/opencode/opencode.json`).
2. Copy the hook plugin into `.opencode/plugins/` (or `~/.config/opencode/plugins/`):
   ```bash
   mkdir -p .opencode/plugins .opencode/commands
   cp plugins/opencode/plugins/engramdb.ts .opencode/plugins/engramdb.ts
   cp commands/reflect.md commands/harvest.md commands/handoff.md commands/resume.md commands/train.md .opencode/commands/
   ```
3. Initialize the store in your project with `engramdb init`.
