---
name: engram-reflect
description: Reflect on the current coding session and persist durable project, environment, or preference learnings to EngramDB.
---

Run an EngramDB reflection pass before wrapping up.

Capture only **durable** knowledge that matters for future sessions. Skip one-off task minutiae or transient state.

1. **Check existing memories** — call `query` (`mode: "rank"` for touched areas, `mode: "filter"` for key terms) so you update instead of duplicating.
2. **Persist durable learnings** — call `create` (`decision`, `hazard`, `convention`, `debug`, etc.) or `update` stale memories. Include `premise` and `invalidated_by` for decisions.
3. **Flag contradictions** — call `challenge` on any memory that conflicts with what you observed.
4. **Stop if nothing durable emerged** — do not invent memories to fill a quota.
