# EngramDB Plugin for the Antigravity CLI (`agy`)

An Antigravity plugin with the `engramdb` MCP server (`mcp_config.json`), hooks (`hooks.json`), an always-on rule (`rules/engramdb.md`) and skills (`engram-reflect`, `engram-harvest`, `engram-handoff`, `engram-resume`, `engram-train`). Checked with `agy plugin validate --strict` on agy 1.6.6.

## Prerequisites

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
engramdb --version
```

The hooks need an `engramdb` that knows `hook --harness`. With an older one they do nothing.

## Installation

### In one project (recommended)

From the project's root:

```bash
mkdir -p .agents/plugins
cp -r /path/to/engramdb/plugins/antigravity .agents/plugins/engram
engramdb init
```

agy runs a plugin's MCP server in the plugin's own folder, not in your project. `mcp_config.json` therefore says `--dir ../../..`, which is the project's root from `.agents/plugins/engram`. If you put the plugin elsewhere, change it.

### For every project

```bash
mkdir -p ~/.gemini/config/plugins
cp -r /path/to/engramdb/plugins/antigravity ~/.gemini/config/plugins/engram
rm ~/.gemini/config/plugins/engram/mcp_config.json
```

The hooks, the rule and the skills work everywhere: hooks are told the project's directory. The MCP server is not, so remove its file here and add the server for each project as above. To serve every project from one place instead, run the [network server](../../docs/users/server.md), add it with `agy mcp add engramdb http://127.0.0.1:<port>/mcp`, and let the agent pass the project's name as `project`.

agy asks you to review a plugin's hooks before it runs them.

## What the hooks do

| Event | What happens |
|---|---|
| `SessionStart` | Adds the project's most critical memories and its open handoffs to the conversation. |
| `PreInvocation` | Before the first model call of a turn, adds the memories that match your prompt. |
| `Stop` | After each turn, keeps a compressed copy of the conversation, so `harvest` can read it after agy deleted its own. With sync on, the copy is sent once the conversation has been quiet for an hour. |

## What agy does not allow

- **Memories about a file when it is read or edited.** A tool hook can allow, deny or rewrite a call, but it cannot add context. The rule asks the agent to query before it edits.
- **Warnings after an edit, and the prompt to save the cause of a failed command.** Same reason.
- **Work at the end of a session.** agy has no event for it. The task a session declared stays recorded until EngramDB expires it, and no handoff is drafted automatically.

## Past conversations

`engramdb harvest list` and `/engram-harvest` include this project's agy conversations. agy records a conversation's directory only in its database (`~/.gemini/antigravity-cli/conversation_summaries.db`), which EngramDB reads and never changes. Set `ENGRAMDB_ANTIGRAVITY_DIR` if agy's data is elsewhere.
