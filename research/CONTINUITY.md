# Moving FlyNet - Mania into a fresh chat

[Project rules](../AGENTS.md) · [Latest shared checkpoint](../PROJECT_STATE.md)

[Codex hook documentation](https://developers.openai.com/codex/hooks/) describes a PreCompact event at compaction time. The event is a fallback if the session receives no earlier warning. It cannot schedule a model response before compaction. A project hook needs Codex trust review on each device. No transcript access, global settings, automatic Git writes or job launches are needed to snapshot a checkpoint. The project previously used only the shared state file. Keep that file authoritative.

## Transition checklist

The [project hook](../.codex/hooks.json) runs [context_checkpoint.py](../tools/context_checkpoint.py) from the repository root on automatic compaction. It needs Python 3.9+ and Git on PATH. Review and trust the project hook in Codex on each device before relying on it. It writes only to the ignored `.cache/handoffs/` directory. It snapshots the last saved project notes, the checkout status and five commit subjects. It cannot summarize work still in memory or open a new chat by itself. The session follows AGENTS.md for those steps.

* At the first context warning update the shared state, including what failed and what to avoid repeating. Save the exact commit, outstanding files, unpushed commits, live experiments and next action. Do not clear or rerun anything on account of context size. Keep local job handles in the local handoff when they are sensitive.
* Pick the same local project by matching the workspace path in Codex. Use a fresh chat titled “FlyNet - Mania · continue from <short checkpoint hash>”. Check existing chats for this title before creating one. Use the prompt below with the current checkpoint hash and any local-only job details. Avoid forking the old history. Verify the new chat exists and give its link to the user.
* Keep a single owner. A fresh chat must check the predecessor's state before continuing. If a goal or recovery check remains live in the predecessor, use the new chat for a ready handoff only until ownership moves. Never mark an unfinished goal complete for migration. Check that a reset heartbeat follows the active owner when switching. Reuse the existing task where supported. Prevent duplicates. If app tools cannot transfer an active goal, explain that to the user and keep a single worker.
* A usage reset can occur mid-job. Poll live jobs and check results before resuming. Read current Codex reset times. Use the next limiting window plus five minutes, with no reset credit purchase. An inactive or deliberately paused goal must stay stopped.

## Prompt for a new conversation

> Continue FlyNet - Mania at the latest verified checkpoint. Read AGENTS.md and PROJECT_STATE.md first, especially What to avoid. Check Git, remote devices, running jobs and whether the previous chat still owns the goal. If it does, report readiness and do not start a second worker. Otherwise resume the next unfinished step toward biological visual timing and plasticity in the OD9 task. Preserve the working player and the recorded failures. Research before planning, record before training, verify, commit and push each step, and refresh the shared handoff. Apply the same near-limit handoff rule in this chat.
