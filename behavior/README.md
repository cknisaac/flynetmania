# Replaying and auditing behavior

## Watch recordings in a browser

Open the [online player](https://cknisaac.github.io/rhythm-swarm/) or open [watch.html](../watch.html) from a local checkout in a browser. Each chapter has an address ending in `#watch-<id>`. Keep the original files under `results/` unchanged. The public playback copy on the `gh-pages` branch maps `watch.html` to `index.html` and keeps the same video paths.

The repository's raw file response for the comparison clip used `application/octet-stream`. [GitHub attachments](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files) use a separate upload process. We use [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) to serve the existing H.264 recordings with [native browser controls](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/video). Browsers may require pressing Play. When adding recordings, check each live link, video content type, byte ranges and correspondence to the original file before linking from the study.

## Replay from event files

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

## Follow-up and comparative footage

To reproduce the [local memory study](../research/LOCAL.md), use the same environment with fresh output paths. Run `python -m behavior.screens --local`, then `python -m behavior.memory`, then call `behavior.study.run('local-copy',local=True,workers=3)` in a guarded main program. Use `python -m behavior.verify results/local-copy` and `python -m behavior.analysis results/local-copy`. Copy the per-seed codes archives too when auditing without a GPU. Each archive stores the prototypes in creation order, their first frame and the ID used each frame. The first 147 weights are the broad output difference, followed by 1,024 values and 1,024 familiarity weights.

For documentary comparison, [Gymnasium's RecordVideo](https://gymnasium.farama.org/v1.1.1/_modules/gymnasium/wrappers/rendering/) captures environment frames during selected episodes. Our [playback](playback.py) already reconstructs lossless raster histories from recorded events. Reuse that approach to show paired initial and trained actions beside one shared monitor. Use the first seed and first seconds of each test regardless of results. Show training curves for all 12 seeds separately from individual examples. Episode timing can illustrate a miss or hit, while the trial summary determines the claim. Decode the complete viewing copy to check duration and dimensions.
