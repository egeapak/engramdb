---
description: Save a handoff for the next session (what was done, what is next, what was learned) to EngramDB
---

You are stopping work that another session will continue. Save an EngramDB
handoff so that session can pick up where you left off.

User instructions for this handoff (optional): $ARGUMENTS

If instructions are given above, follow them: they say what to emphasize,
include or leave out ("focus on the auth refactor", "skip lessons").

1. **Reflect first.** Call `query` for the areas you touched, then `create`
   or `update` durable memories for decisions, conventions and hazards you
   found, as `/engram:reflect` does. A handoff is read once by the next
   session; a memory is found by every later query. Skip this step if you
   just ran `/engram:reflect`.
2. **Write the handoff** in markdown, one `## ` section per part, in this
   order. Leave out a section that would be empty. `What Was Worked On` is
   required.
   - `## What Was Worked On` — the goal and what you did, in a few lines.
   - `## Key Decisions` — what you chose and why.
   - `## Lessons Learned` — what surprised you or cost time.
   - `## Open Task List` — `- [x]` done, `- [~]` started, `- [ ]` not started.
   - `## In Progress` — the change you were in the middle of.
   - `## Important Files` — one path per item, in backticks.
   - `## Pending Items` — what the next session does first.
   - `## Restore Commands` — commands that bring back the working state.
   - `## Context & Snippets` — error text, ids, numbers the next session needs.
   - `## User Preferences` — how the user wants this work done.
   - `## Notes` — anything else.

   Do not write a `## Current State` section: branch, HEAD and git status
   are recorded for you. Be specific: paths, commands, ids, numbers. Keep it
   under 300 lines.
3. **Save it** with the `handoff_save` tool, passing the markdown as
   `content`. Put facts that should outlive the handoff in `learned` (each
   becomes a shared memory). Also pass:
   - `predecessors`: the name of the handoff you loaded in this
     conversation, if any. For new work, pass `no_predecessor: true`
     instead. Left out, the tool continues this session's last handoff or
     the ones it loaded, when it knows the session, and refuses the save
     when it does not.
   - `branch` (`git branch --show-current`) and `head`
     (`git rev-parse HEAD`): a network server cannot read them itself.

   Leave `session_id` out: EngramDB's hook fills it in when installed.
4. **Tell the user** the handoff's name, and any other open handoffs on the
   branch that the result lists.

If the `handoff_save` tool is not available, run
`engramdb handoff save --file -` with the markdown on stdin, plus
`--predecessor <name>` (the handoff you loaded) or `--no-predecessor`.

The `handoff` MCP prompt gives the same instructions with this project's
configured sections.
