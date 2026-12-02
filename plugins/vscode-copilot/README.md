# EngramDB Integration for VS Code / GitHub Copilot

Connects VS Code and GitHub Copilot Agent Mode to EngramDB via MCP, repository instructions, and reusable prompt files.

## Installation

```bash
mkdir -p .vscode .github/prompts
cp plugins/vscode-copilot/mcp.json .vscode/mcp.json
cp plugins/vscode-copilot/copilot-instructions.md .github/copilot-instructions.md
cp plugins/vscode-copilot/prompts/engram-reflect.prompt.md .github/prompts/
```

Reload VS Code, approve the `engramdb` MCP server when prompted, and initialize the store with `engramdb init`.
