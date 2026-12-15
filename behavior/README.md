# Replaying and auditing behavior

The compact recordings in results are portable. Each contains the sensor configuration and pixel hashes, event times in ms, initial weights, checkpoints, final weights, feedback pulses and judgments. The screen is losslessly encoded by a deterministic render recipe. It stays unchanged after a hit. The playback tool draws annotations after reconstructing the input. No CUDA or model download is needed to watch a recording.

Use the [project environment](../results/vision-001/README.md#evidence-and-reproduction) from the repository root. For example, render two seconds at 8× slow motion.

```powershell
.venv\Scripts\python -c "from behavior.playback import render, Path; render(Path('example.mp4'), [(Path('results/timing-001/1201_train_plastic.npz'), 0, 400, 'First notes')])"
```

For an entire episode, run `python -m behavior.playback input.npz output.mp4`. Full training at 25 fps takes over four hours of playback per arm. To inspect scoring without rendering video use `behavior.records.load_movie`. It verifies pixels and command, key and judgment history. The reward for a yoked recording comes from its named donor. Its on-screen judgments still belong to the player shown.

## Reproducing the locked study

Use a fresh run name for every replica. The study requires the pretrained vision environment, saved projection matrix, CUDA and disk space for the dense local traces. With the environment active run the following commands.

```powershell
python -m pytest -q
python -m behavior.screens
python -m behavior.screens --diagnostic
python -c "from behavior.reversal import run; run('diagnostic-copy', mode=2, seeds=[1818,1819,1820])"
# Continue only after checking the diagnostic criterion.
python -c "from behavior.study import run; run('timing-copy')"
python -m behavior.analysis results/timing-copy
```

The run directory under runs/behavior-001 stores full logs including decision probabilities, per-outcome eligibility and weights. Every rollout is re-executed and checked against those logs. The study writes the smaller event files under results. For a scoring-only replica, copy study.json and all NPZ recordings to a new directory and run the analysis module on it. It independently verifies the events and pixel hashes before reporting.

Training rows use one block per 250 scheduled notes. Evaluation rows use a fresh optical history shared across paired policies. Judgment counts follow Perfect, Great, Good, Ok, Meh, Miss. The first-attempt metric penalizes an empty press even if the game subsequently credits a hit. The video reports the game's rolling judgments. The analysis reports both. See [the planned comparisons](../research/ASSUMPTIONS.md#which-comparison-supports-which-claim) for denominators and inference.
