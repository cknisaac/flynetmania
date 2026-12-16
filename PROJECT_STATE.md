# Rhythm Swarm · Project state

**Last handoff · 2026-12-17 · main**

Stage 6 is closed. [Repeat credit](results/repeat-001/README.md) improved first Great+ on fresh transfer runs from 37.27% to 75.58% but failed the early and extra press limits. Keep the original local controller as reference. All 384 episodes passed the audit.

## Latest session

2026-12-17 · `main` · [Stage 8](results/order-001/README.md) passed controlled pairing and familiar tests but failed transfer utility. Keep the working rule. Verified 66 episodes and 2,000 frames. The [four-key](research/KEYS.md) and [sequence](research/SEQUENCE.md) studies are specified. Pixel generation launched with `python -m behavior.lanes`. Check for a live process and the three 5201–5203 dictionaries under runs/behavior-001 before proceeding to action recording. The 14-video player through Stage 7 passed live byte and seek checks.

2026-12-17 · `main` · [Stage 7](results/registration-001/README.md) preserved motion and position information but missed the one-spacing anatomical target. Keep the working projection unchanged. No experiment jobs remained at resume. Reused the saved visual assay, verified 1,050 video frames and all decoder scores. All 74 tests passed with the visual source cache. Next test a biological plasticity mechanism, then independent keys and full sequences. Check actual jobs and Git before resuming. Never duplicate a running study.

Read [AGENTS.md](AGENTS.md) first. Check the current branch, upstream and other recent branch tips before relying on this snapshot. Git history records each handoff's commit. Keep this file concise and link to the evidence.

## Research direction

First establish a working learner, then gradually replace engineering assumptions with mechanisms supported by fly biology. Preserve [local-001](results/local-001/README.md) as the working reference. Compare one change at a time against the unchanged model on fresh, matched runs from zero decision weights. Report how closely each mechanism matches independent biological evidence separately from how well the player learns and transfers timing. Keep the results even when those outcomes move in opposite directions.

## Where to resume

| Branch and last research commit | What changed | Open question |
|---|---|---|
| `main` · [25cf387](https://github.com/cknisaac/rhythm-swarm/commit/25cf387e21b895283bc3da69967678215a3b4deb) | [The recorded player](results/local-001/README.md) learned timing. Shuffled wiring performed better. | Which features of the learned behavior survive stronger biological checks? |
| `research/wiring-audit-001` · [1a36ef3](https://github.com/cknisaac/rhythm-swarm/blob/1a36ef3e3c241de127a6b428e44517b7e3e6aebd/research/WIRING_RESULTS.md) | In the saved transfer runs, exchanges between silence and a first Great+ account for 82.1% of the shuffled advantage. Repeat presses with zero feedback often weakened useful memories. | Would changing credit for repeated presses improve fresh training without increasing early or excess taps? Removing updates from a fixed history was an exploratory calculation only. |
| `research/visual-kc-002` · [e791c47](https://github.com/cknisaac/rhythm-swarm/blob/e791c47f90cb768f082a7cc88c09f610287e3944/results/visual-kc-002/README.md) | Revised target labels and recovered eye maps support paths to all 144 cells with visual input in the archived matrix. Field coverage rose from 63.8% to 94.3% of final contacts. | Which individual left-eye cells correspond to the simulated FlyVis units? Connectivity alone cannot predict their responses. Use the revised identities for cell-level work. |

Keep all closed test sets out of tuning. The entries below record earlier sessions in chronological order.

## What the simulation establishes

The fly sees a 416 × 416 grayscale monitor at 200 Hz. FlyVis model 000 feeds an approximate projection to 147 Kenyon cell outputs. A stochastic controller drives a virtual switch. The environment judges native osu!mania OD9 taps and returns scalar feedback. During training, that feedback changes the weights. The chart, timestamps, ideal actions and documentary overlays stay outside the visual input. See the [timing reference](research/PIPELINE.md#timing-reference) and [validation rules](research/ASSUMPTIONS.md).

| Stage | Evidence and limits |
|---|---|
| 1 · Vision | [Motion tests](results/vision-002/README.md) and [projection checks](results/projection-001/README.md) retain useful visual information. Fast bright-edge T4d polarity remains unresolved. |
| 2 · Motor control | [Weight interventions](results/motor-002/README.md) altered physical key events. Disconnecting the visual signal restored baseline behavior. |
| 3 · Association | [Two additive pilots](results/reversal-002/README.md) failed. [Prediction error](results/prediction-001/README.md) enabled reversal in three fresh streams. All three failed with 150 ms extra feedback delay. This test covered the broad predictor alone. |
| 4 · Timing | [First OD9 study](results/timing-001/README.md) failed through early, repeated tapping. [Local memory](research/LOCAL.md) learned the value of the visual pattern at command time. Familiar first Great+ rose from 5.2% to 32.1%. |
| 5 · Transfer | [New speeds and rhythms](results/local-001/README.md) improved from 4.1% to 31.6% first Great+. Extra presses fell. The player still missed about half the notes. Shuffled wiring scored 63.9% on transfer. |

The final comparison used 12 paired seeds, 2,000 training notes per arm and 400 notes per evaluation per seed. First-attempt scores count every scheduled note, including misses. The first filmed seed happened to be the strongest. Watch the [paired comparison](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) and [weak familiar run](https://cknisaac.github.io/rhythm-swarm/#watch-failure) together. The projection, local memory and actuator are engineering assumptions. A live fly's ability remains unknown.

## Continuing on another device

- To run experiments on the existing GPU, select the Windows PC as the host through [Codex Remote](https://learn.chatgpt.com/docs/remote-connections). Keep the host awake, online and signed in with the desktop app open. [Codex Cloud](https://help.openai.com/en/articles/20001545-using-codex-cloud) runs on managed computers. Selecting a cloud environment alone does not give the task access to this PC's GPU or local caches.
- Git carries the code, research, compact replays, model states, study manifests and footage under `results/`. The two OD9 studies each retain 516 episodes. Preserve failed runs and use a fresh output name for every new run.
- Git ignores `.venv/`, `.flyvis/`, `.cache/` and `runs/`. Dense traces and cached sensory histories stay on the machine that generated them. Follow [environment setup](results/vision-001/README.md#evidence-and-reproduction) and [reproduction instructions](behavior/README.md) before retraining. The documented training environment uses Python 3.12 and CUDA.
- From the repository root, run `python -m behavior.verify results/local-001` to audit the saved follow-up without regenerating the visual streams. Run `python -m pytest -q` in the configured project environment. The last full suite on the main research baseline passed 58 tests. The research branches have separate checks.

## Earlier sessions · Stage 6 motivation

2026-12-17 · `main` · **Recommended next question** — Do unrewarded repeat presses weaken a useful visual memory enough to make the player go silent? No new training launched. Fetched both research branches and reviewed the audits above. Recounted the paired `local-001` logs with [the first-attempt audit](behavior/analysis.py). On transfer, 2,352 of 4,800 notes had no press with fly-derived wiring. Silence paired with a shuffled Great+ occurred 1,397 times and the reverse 127 times. The net 1,270 accounts for 82.1% of the 1,546-hit gap.

The [current update](behavior/core.py) can sharply lower a stored value after a zero pulse. [Fly extinction experiments](https://doi.org/10.1038/nature21716) and [a model implementation](https://github.com/NawrotLab/ExtinctionLearningModelDrosophila) motivate retaining learning from omitted rewards. They supply no validated rule for repeated key presses. Before running, specify one causal alternative that reduces the impact of an unrewarded press shortly after a rewarded one. Use only the player's recent actions and scalar pulses. The wiring audit's same-note labels belong solely in offline analysis. Compare both rules under fly-derived and independently shuffled wiring on fresh paired streams. Check first Great+, utility, silence, early and extra presses, and whether the wiring gap shrinks. Keep the visual front end fixed for this test.

## Playback

2026-12-17 · `main` · Published the [recording player](https://cknisaac.github.io/rhythm-swarm/) from `gh-pages` at `21c4bc3`. All 12 live MP4s matched the originals byte for byte and supported seeking via HTTP byte ranges. GitHub documentation now links to individual clips. When adding footage, update [watch.html](watch.html), the playback branch and the relevant study links together. No training or analysis changed. The repeat-credit question above remains open.

## Plasticity check

2026-12-17 · `main` · Checked [local-001](results/local-001/README.md) for model plasticity. In all 12 runs the broad decision weights and local value arrays each changed between every pair of 250-note checkpoints. On both evaluation sets the frozen controls reproduced the exact untrained press sequences with matched inputs and random seeds. The comparison video shows behavior under fixed initial and final states. The training records establish changes in the engineered controller. No new training ran. The next test remains repeat credit.

## Spacefly comparison

2026-12-17 · `main` · Compared [Spacefly iteration one](https://github.com/cknisaac/spacefly/blob/ea-mvp-engineering-assumption-fly-learner/docs/EA_MVP_ITERATION_1_SUMMARY.md) with the saved [timing](results/timing-001/README.md) and [local memory](results/local-001/README.md) studies. Spacefly restricted adaptive policy state to selected fly contacts. Rhythm Swarm's successful controller also stores engineered pattern values and familiarity. Rechecked transfer first Great+ in the archived summary (31.6% trained, 0.5% unrelated feedback, 63.9% shuffled wiring). Feedback dependence and anatomical specificity are separate claims. No model changes or new runs. The repeat-credit test remains next.

## Earlier decision

2026-12-17 · `main` · Confirmed the research direction above and checked the remote branches for new work. No model changes or training runs. Stage 6 starts by testing whether unrewarded repeat presses weaken useful memories. That diagnostic can clarify what a biological replacement needs to reproduce.
