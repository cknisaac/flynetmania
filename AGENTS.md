# Rhythm Swarm

## Hard rule for all future work

The minimum goal is a plausible simulation of a fly learning to play a rhythm game by watching a monitor. Preserve every requirement below unless the user explicitly changes it.

1. The fly sees rendered screen pixels. Any simulated visual processing must start from those pixels. Keep chart data, note timestamps, internal game state and ideal action times out of the fly's observations.
2. The fly must learn when to press a key to hit a visible note. A scripted trigger or a supplied answer cannot stand in for learned timing.
3. The game must judge key presses and misses using osu!mania Overall Difficulty 9 (OD9) timing windows. Verify the exact windows and boundary behavior against the reference ruleset before implementation. Document the version and test early, late and missed notes.
4. Give the fly accuracy-dependent feedback and use it to update the weights governing its decisions during training. A frozen policy cannot satisfy this requirement. Track timing errors, judgments and misses over time so learning can be assessed.
5. Record and save a training run at **every developmental stage**, starting with the untrained baseline. Preserve earlier recordings. Capture the screen, key presses and judgments in video or a reproducible replay suitable for documentary footage. Save the stage, training step, run configuration, checkpoint and performance data alongside each recording. Keep documentary overlays outside the fly's visual input.

Set up recording before training begins. Verify that each stage's recording is saved and playable before marking that stage complete. Retain failures and plateaus as part of the learning history.
