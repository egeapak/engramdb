# EngramDB package for pi

A [pi](https://pi.dev) package with an extension (`extensions/engramdb.ts`) that registers the `engramdb` MCP server and runs EngramDB's hooks, a rule that tells the agent how to use its memory (`rules/engramdb.md`), and skills. Checked with pi 1.12.0.

## Installation

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version

pi install /path/to/engramdb/plugins/pi      # for you, in every project
pi install -l /path/to/engramdb/plugins/pi   # for one project
```

pi loads a local package from where it is, so keep the checkout. Then run `engramdb init` in your project, start `pi`, and check `/mcp`: it should say `engramdb: connected`.

You do not need an `mcp.json` entry. If you have one named `engramdb`, pi uses that one.

## What it does

| When | What happens |
|---|---|
| A session starts | The project's most critical memories and its open handoffs go in with your first prompt. |
| You send a prompt | Memories that match it are added. |
| The agent reads, writes or edits a file | Memories about the file are added to the tool's result, and a warning when the edit may make a memory out of date. |
| A `bash` command works after it failed | The agent is asked once to save the cause. |
| The context is compacted | Memories can be shown again, and the agent is reminded to save a handoff. |
| The agent finishes, after enough work with no handoff | It is asked once to save one (`[handoff] nudge`). Not in print or JSON mode. |
| A session ends | A compressed copy of it is kept for `harvest`. |

`query`, `get`, `create`, `update` and `challenge` are declared to the model as tools. The rest are called from pi's `codemode`. Change that for a server in `/mcp`.

Skills: `/skill:engram-reflect`, `/skill:engram-harvest`, `/skill:engram-handoff`, `/skill:engram-resume` and `/skill:engram-train`.

## Limits

- pi cannot add context before a tool runs, so memories about a file arrive with the result, not before the edit.
- Another MCP extension that replaces pi's own MCP support must connect servers that extensions register. If `/mcp` does not list `engramdb`, add it to that extension's configuration: command `engramdb`, arguments `serve --dir .`.
- pi records no git branch, so `harvest` shows none.
- `harvest` finds sessions in pi's default directory, or where `PI_CODING_AGENT_DIR` or `PI_CODING_AGENT_SESSION_DIR` points. It does not read pi's `sessionDir` setting.
- Sessions of subagents are not listed.
