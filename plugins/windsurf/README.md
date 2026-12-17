# EngramDB Integration for Windsurf

Connects Windsurf Cascade to EngramDB via MCP, an always-on Cascade rule, and workflows (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`).

## Installation

1. Merge `plugins/windsurf/mcp_config.json` into `~/.codeium/windsurf/mcp_config.json`.
2. Copy the rule and workflow into your project's `.windsurf/` directory:
   ```bash
   mkdir -p .windsurf/rules .windsurf/workflows
   cp plugins/windsurf/rules/engramdb.md .windsurf/rules/engramdb.md
   cp plugins/windsurf/workflows/*.md .windsurf/workflows/
   ```
3. Initialize the store in your project with `engramdb init`.
