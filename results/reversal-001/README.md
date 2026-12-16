# First reversal attempt · Failed

[Replay the first projection](https://cknisaac.github.io/rhythm-swarm/#watch-first-reversal) · [All trials in 50-trial blocks](results.json)

Plastic last-50 accuracy before and after reversal was 92/48%, 90/24% and 94/50% in projections 818/819/820. The primary test passed in zero seeds. Some runs collapsed into waiting, one persisted in tapping the previously rewarded cue. All 45 runs have portable episode files. Replay with `python -m behavior.playback results/reversal-001/818_100_0_plastic.npz local.mp4`.

Over the first 25 newly tap-rewarding B trials, mean eligibility projected on the late B pattern was −0.0034, −0.0045 and −0.0094. The original score-function estimator gives very little credit to changing a nearly certain wait decision. On the previously tap-rewarding A, signs varied despite nearly universal tapping. The [synthetic control](../synthetic-001/README.md) reproduced the failure.
