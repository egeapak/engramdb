---
name: engram-resume
description: Resume work from the handoff an earlier session saved in EngramDB. Use at the start of work that an earlier session began, or when the user says to continue or resume.
---

You are continuing work an earlier session handed off. Load its handoff.

1. **Load it** with the `handoff_load` tool. With no `target`, it loads the
   open handoff of the current branch, else the project's newest open one.
   If the user named a handoff, pass its name as `target`. Pass `branch`
   (`git branch --show-current`).
   - If the result lists several `candidates`, show the user their names,
     titles and branches, ask which one to continue, and load that one by
     name.
   - If nothing is open, say so, and offer `handoff_list` to see closed and
     continued ones.
   - If the result says `fallback: true`, the handoff is from another
     branch. Tell the user, and continue it only if they confirm; then load
     it again by name as `target`, so the load is recorded.
   - Pass `ancestry: 2` when the handoff's own Pending Items are not enough.
2. **Read the drift report** (`drift`): what changed since the save — age,
   another branch, new commits, uncommitted changes, Important Files that
   are gone. Check anything it names before you rely on the handoff.
3. **Brief the user** in a few lines: what was worked on, the open tasks,
   what is pending first, and the drift.
4. **Ask before you continue.** Do not start the pending work until the user
   says to.

When you stop again, save a new handoff with the `engram-handoff` skill, naming the one
you loaded as its predecessor. When the work is finished, close the handoff
with `handoff_close` instead.

If the `handoff_load` tool is not available, run `engramdb handoff load`.
