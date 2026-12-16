# Rhythm Swarm

## Hard rule for every Codex session

1. **Read [PROJECT_STATE.md](PROJECT_STATE.md) at the start of every session**, before planning or changing the project. Repeat after switching branches or resuming with lost context. Check `git status -sb`, fetch the latest remote branches and compare the current checkout with its upstream. When clean and behind, pull the tracked branch with `git pull --ff-only`, then reread the updated state. Preserve local edits and divergent history.
2. **Check other devices' work.** Review recent remote branch tips. If another branch has newer handoff information, read its copy with `git show origin/<branch>:PROJECT_STATE.md` and inspect the relevant commits. Keep findings tied to their branch and commit. Never assume a branch's changes are already on `main`.
3. **Update PROJECT_STATE.md before ending every session**, including investigation-only sessions and interrupted work when possible. Refresh the latest session section with the date, branch, what changed or was checked, decisions, verification actually performed, unresolved issues and the next concrete step. If nothing changed, record what was confirmed. Keep the summary current, preserve other devices' findings, and link to evidence instead of copying logs. Exclude secrets and private conversation content.
4. **Publish the handoff.** Commit the update on the working branch, push it to GitHub and verify the remote commit as described below. If another device pushed meanwhile, reconcile both handoffs without overwriting either contribution. If access, a conflict or a user instruction prevents reading, writing or publishing, preserve safe local work and clearly report exactly what remains unsynced. Never claim a handoff is published without verification.

## Hard rule for all future work

The minimum goal is a plausible simulation of a fly learning to play a rhythm game by watching a monitor. Preserve every requirement below unless the user explicitly changes it.

1. The fly sees rendered screen pixels. Any simulated visual processing must start from those pixels. Keep chart data, note timestamps, internal game state and ideal action times out of the fly's observations.
2. The fly must learn when to press a key to hit a visible note. A scripted trigger or a supplied answer cannot stand in for learned timing.
3. The game must judge key presses and misses using osu!mania Overall Difficulty 9 (OD9) timing windows. Verify the exact windows and boundary behavior against the reference ruleset before implementation. Document the version and test early, late and missed notes.
4. Give the fly accuracy-dependent feedback and use it to update the weights governing its decisions during training. A frozen policy cannot satisfy this requirement. Track timing errors, judgments and misses over time so learning can be assessed.
5. Record and save a training run at **every developmental stage**, starting with the untrained baseline. Preserve earlier recordings. Capture the screen, key presses and judgments in video or a reproducible replay suitable for documentary footage. Save the stage, training step, run configuration, checkpoint and performance data alongside each recording. Keep documentary overlays outside the fly's visual input.

Set up recording before training begins. Verify that each stage's recording is saved and playable before marking that stage complete. Retain failures and plateaus as part of the learning history.

## Research and GitHub workflow

- Before planning a new feature, experiment, model or change of approach, search the existing project, published research, datasets and available implementations for prior work. Check primary sources and relevant code. Record links, what can be reused, and what remains uncertain in the plan. If the search finds no suitable work, document what was searched.
- Commit each completed step separately with a descriptive message, including research, plans, implementation, tests and experimental findings. Check the changes, push each step to the project's GitHub remote and verify the remote commit. Preserve unrelated work and never force-push. If a push is blocked, keep the local commits and report what remains unpublished.
