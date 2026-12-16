# Stage 3 • Learning a reversal

[Watch the first seed](https://cknisaac.github.io/rhythm-swarm/#watch-prediction) · [All conditions](results.json) · [Additive reference](../additive-reference/results.json) · [Study design](../../research/PREDICTION.md)

Each row gives correct first choices in the last 50 trials of each phase. The bright half rewarding a tap switches from left to right after trial 200. Both cues remain equally frequent.

| Seed | Before | After | Yoked before / after | Frozen before / after | Extra or outside / all presses |
|---|---:|---:|---:|---:|---:|
|1818|94%|96%|50% / 50%|50% / 52%|760 / 972|
|1819|98%|98%|50% / 50%|60% / 48%|703 / 910|
|1820|100%|90%|50% / 50%|52% / 56%|655 / 871|

The prediction model passed on all three streams with immediate or 25 ms delayed reinforcement. With 150 ms added, none passed. At 30 and 300 ms decay, two of three passed each. The original additive rule failed the primary criterion on these fresh cues. Read each seed separately. The small number of seeds limits inference.

The learned preference reverses. Most presses fall outside a response window or follow its first press. This test gives no precision credit for timing and cannot establish rhythm skill. All 90 episodes across both models were recorded, rerun and checked against independent judgments and rendered pixel hashes. The excerpt decoded to 1,478 frames. All game weights start again at zero.

Reproduce in a clean checkout with the calibrated inputs and visual environment installed. Run `python -m behavior.screens --diagnostic` then call `behavior.reversal.run` with seeds 1818–1820 and mode 2 or 0, using a fresh output name.
