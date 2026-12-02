# EngramDB Extension for Gemini CLI

Native Gemini CLI extension shipping the `engramdb` MCP server, `GEMINI.md` memory workflow directives, and `/engram:reflect`, `/engram:harvest`, and `/engram:train` custom commands.

## Installation

Install directly from a local checkout:

```bash
gemini extensions install ./plugins/gemini-cli
```

Or link for development:

```bash
gemini extensions link ./plugins/gemini-cli
```

Verify that `engramdb` is on your `PATH` (`engramdb --version`) and initialize your project with `engramdb init`.
