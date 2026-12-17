# Rhythm Swarm · Project state

**Last handoff · 2026-12-17 · main**

The experiments through Stage 10 have run. Timing transfers at group level in the one-key task. The four-key player learned single notes but still struggles with simultaneous presses and continuous music. All recorded test sets are closed. Keep the original [local controller](results/local-001/README.md) and projection as the working reference.

## Latest session

2026-12-17 · `main` · [γ2 recordings](results/physiology-001/README.md) verified against three Huang and Luo archives. Reconstructed 75,279 spikes in 474 records plus 48 timing controls. PPL103 and MBON12 are spontaneously active. Sustained feeding reduced PPL103 activity in 10/10 flies. The punishment file's repeated bursts favor 4 s over the methods' 5 s onset, with no trigger channel. Kept both. The measured MBON12 paired-minus-unpaired odor response dropped by 9.47 spikes/s from pre-training at 5 min. This is an olfactory output constraint, not an observed change in individual visual weights.

[Recorded reinforcement replay](results/recorded-001/README.md) combined actual PPL103 event times with the archived moving-note streams. No hand-selected gain or motor commands. These are first-order changes per unit coupling. All 486 comparisons and 5,508 whole-fly omissions replayed. Four of 27 passing averages survived every single omission, none of the positive effects held across all baseline choices. All 113 tests passed with the visual cache. Inspected all three sections of [recording 21](https://cknisaac.github.io/rhythm-swarm/#watch-recorded), decoded 900 frames, verified live bytes and seeking on Pages at 9bf01e5. No gameplay upgrade. No experiment jobs left running.

Next, look for evidence distinguishing tonic from phasic dopamine at KC boutons, including measured release, receptor dynamics or a published model constrained by those measurements. Check if an independently supported local mechanism can distinguish changes from ongoing firing. Preserve both clocks and the previous negative results. Do not pick a baseline from the 486 comparisons. Visual KC spiking, calibrated synaptic change, action selection and closed-loop reinforcement still need independent support. The original player remains the working reference.

2026-12-17 · `main` · [Visual conditioning](results/visual-delay-001/README.md) replayed all 4,824 trials. Zero of 18 conditions showed a consistently later peak in MBON05 drive reduction with later dopamine onset. No pattern lookup or keys were used. The [overlap check](research/OVERLAP.md) located a loss of temporal contrast by the first derivative of the fast weights. Comparing 900 and 1,100 ms gave median cosine 0.162 for the visual inputs and 0.967 for their five-second traces. Verified every stored contribution, onset, and all 106 tests with the visual cache. Decoded 1,000 frames, inspected playback and verified [recording 20](https://cknisaac.github.io/rhythm-swarm/#watch-delay) on Pages at 32f9ab2 by hash and HTTP 206. [The song player](research/BIOLOGICAL_COMPARISON.md#one-pattern-two-different-actions) remains unchanged. Its dictionary stayed fixed in song practice while the decision weights changed.

The biological timing goal remains open. Next, seek independently measured time courses of visual KC and dopamine signaling in the relevant compartment and check whether they constrain the trace before testing another rule. Do not select a decay constant using these peaks. No closed-loop biological reinforcement or motor path is established. Keep the earlier chord question separate.

2026-12-17 · `main` · Current goal is biological timing and plasticity without engineered learning shortcuts. The archived player remains unchanged. [Identified circuitry](results/synapse-001/README.md) recovered 141 visual KC identities and 93 candidate plastic edges, sensitive to weak contacts. [Isolated pairing](results/pairing-001/README.md) exposed a step-size dependence in the reference code. The continuous equations changed transmitted input on the same visual history. The [independent timing and spike test](results/transmission-001/README.md) switched MBON05 firing off and back on under an identical synchronous volley, but the six-second timing gate failed. All 30 waveform arrays replayed. Published and verified the [19th recording](https://cknisaac.github.io/rhythm-swarm/#watch-pairing) on Pages at 4daeb82. No new player has learned the game through this mechanism. Investigate an independently measured time course, visual firing rates, downstream polarity and motor pathway before gameplay. Preserve the failed gates.

2026-12-17 · `main` · [Traced pattern 50](research/BIOLOGICAL_COMPARISON.md#one-pattern-two-different-actions) through seven rewarded K presses and the 1.290 s decision in run 5201. All 666 pattern centers stayed identical across the two stages. The per-key weights changed in practice. Recomputed the probabilities for available decisions in all three 5201 song evaluations and matched the archived dense traces. No retraining or code changes. The chord question remains open.

2026-12-17 · `main` · [Biological comparison](research/BIOLOGICAL_COMPARISON.md) adds two rendered Mermaid diagrams and primary sources. Replayed the nine song evaluations and verified the three trained accuracies of 28.60%, 16.07% and 6.98%. The featured run had 38 early and 34 late hits. Its 30 ms median absolute error excludes 140 misses and measures alignment with the target. There is no equivalent live-fly score in the literature reviewed. Both Mermaid sources matched the rendered inputs. No model changes or new training. The open question remains how to explain the chord failures.

2026-12-17 · `main` · Replayed all four [seed 5201 song logs](results/sequence-001/README.md) and checked the [lazer mania override](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Scoring/ManiaScoreProcessor.cs) and [accuracy calculation](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game/Rulesets/Scoring/ScoreProcessor.cs). The featured player scored 18 Perfect, 30 Great, 17 Good, 5 Ok, 2 Meh and 140 Miss. Weighted accuracy rose from 11.63% untrained to 19.53% after singles and 28.60% after sequence practice (18,490 / 64,660). It hit 72 of 212 notes, with 46 first Great+. No retraining. The chord question below remains open.

2026-12-17 · `main` · Resumed after checking live jobs, Git and other device branches. Finished Stages 6–10 and saved the negative results. All training, scoring and playback jobs exited. All 80 tests passed with the visual source cache. Rechecked the saved local action values across all 972 checkpoint intervals from these stages. At least one value changed in every interval. This establishes plasticity in the engineered memory. No real-fly timing claim follows.

[All 18 recordings](https://cknisaac.github.io/rhythm-swarm/) are published on `gh-pages` at e838b06. Verified the live HTML, every MP4 byte for byte and seeking via HTTP 206. The latest clips include [a complete piece](https://cknisaac.github.io/rhythm-swarm/#watch-sequence) and [the regression](https://cknisaac.github.io/rhythm-swarm/#watch-regression). Music begins after 16 seconds of practice. Unmute to hear it.

**Next question** — Why do simultaneous notes rarely produce two accurate presses? Start by reading [the single-key versus chord controls](results/keys-001/README.md) and [the full-piece regression](results/sequence-001/README.md). Check prior work and saved histories before defining any new experiment. Keep the tests closed and preserve the failures. Check actual running jobs and Git before launching work.

Read [AGENTS.md](AGENTS.md) first. Check the current branch, upstream and other recent branch tips before relying on this snapshot. Git history records each handoff's commit. Keep this file concise and link to the evidence.

## Research direction

First establish a working learner, then gradually replace engineering assumptions with mechanisms supported by fly biology. Preserve [local-001](results/local-001/README.md) as the working reference. Compare one change at a time against the unchanged model on fresh, matched runs from zero decision weights. Report how closely each mechanism matches independent biological evidence separately from how well the player learns and transfers timing. Keep the results even when those outcomes move in opposite directions.

## Cross-device research history

| Branch and last research commit | What changed | Open question |
|---|---|---|
| `main` · [25cf387](https://github.com/cknisaac/rhythm-swarm/commit/25cf387e21b895283bc3da69967678215a3b4deb) | [The recorded player](results/local-001/README.md) learned timing. Shuffled wiring performed better. | Which features of the learned behavior survive stronger biological checks? |
| `research/wiring-audit-001` · [1a36ef3](https://github.com/cknisaac/rhythm-swarm/blob/1a36ef3e3c241de127a6b428e44517b7e3e6aebd/research/WIRING_RESULTS.md) | In the saved transfer runs, exchanges between silence and a first Great+ account for 82.1% of the shuffled advantage. Repeat presses with zero feedback often weakened useful memories. | Would changing credit for repeated presses improve fresh training without increasing early or excess taps? Removing updates from a fixed history was an exploratory calculation only. |
| `research/visual-kc-002` · [e791c47](https://github.com/cknisaac/rhythm-swarm/blob/e791c47f90cb768f082a7cc88c09f610287e3944/results/visual-kc-002/README.md) | Revised target labels and recovered eye maps support paths to all 144 cells with visual input in the archived matrix. Field coverage rose from 63.8% to 94.3% of final contacts. | Which individual left-eye cells correspond to the simulated FlyVis units? Connectivity alone cannot predict their responses. Use the revised identities for cell-level work. |

The visual audit was merged into main at 38edb01. The wiring audit was read from its own branch. The follow-up comparisons appear below.

## What the simulation establishes

The fly sees a 416 × 416 grayscale monitor at 200 Hz. FlyVis model 000 feeds an approximate projection to 147 Kenyon cell outputs. Stochastic controllers drive one or four virtual switches with separate feedback per switch. The environment judges native osu!mania OD9 taps and returns scalar feedback. During training, that feedback changes the weights. The chart, timestamps, ideal actions and documentary overlays stay outside the visual input. See the [timing reference](research/PIPELINE.md#timing-reference) and [validation rules](research/ASSUMPTIONS.md).

| Stage | Evidence and limits |
|---|---|
| 1 · Vision | [Motion tests](results/vision-002/README.md) and [projection checks](results/projection-001/README.md) retain useful visual information. Fast bright-edge T4d polarity remains unresolved. |
| 2 · Motor control | [Weight interventions](results/motor-002/README.md) altered physical key events. Disconnecting the visual signal restored baseline behavior. |
| 3 · Association | [Two additive pilots](results/reversal-002/README.md) failed. [Prediction error](results/prediction-001/README.md) enabled reversal in three fresh streams. All three failed with 150 ms extra feedback delay. This test covered the broad predictor alone. |
| 4 · Timing | [First OD9 study](results/timing-001/README.md) failed through early, repeated tapping. [Local memory](research/LOCAL.md) learned the value of the visual pattern at command time. Familiar first Great+ rose from 5.2% to 32.1%. |
| 5 · Transfer | [New speeds and rhythms](results/local-001/README.md) improved from 4.1% to 31.6% first Great+. Extra presses fell. The player still missed about half the notes. Shuffled wiring scored 63.9% on transfer. |
| 6 · Interference | [Repeat credit](results/repeat-001/README.md) improved first Great+ from 37.27% to 75.58% on new rhythms, with too many early and extra presses to adopt. All 384 episodes verified. |
| 7 · Left eye | [Native field pooling](results/registration-001/README.md) retained motion and position. Median anatomical error was 2.58 spacings against a target of one. This pretraining assay used 1,200 archived probes. |
| 8 · Order sensitivity | [Temporal plasticity](results/order-001/README.md) passed controlled pairing and familiar tests. Transfer utility was inconclusive. Verified 66 episodes. |
| 9 · Four switches | [Independent choices](results/keys-001/README.md) lifted single-note first Great+ from 1.75% to 32.75%. Zero of 600 pairs earned two first Great+ results. Verified 60 key logs. |
| 10 · Continuous play | [The held-out piece](results/sequence-001/README.md) improved with practice for two players and regressed for one. They missed 495 of 636 notes. Only one of 84 chords scored two first Great+ results. Verified 48 key logs including inherited weights. |

The Stage 5 comparison used 12 paired seeds, 2,000 training notes per arm and 400 notes per evaluation per seed. First-attempt scores count every scheduled note, including misses. The first filmed seed happened to be the strongest. Watch the [paired comparison](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) and [weak familiar run](https://cknisaac.github.io/rhythm-swarm/#watch-failure) together. The projection, local memory and actuator are engineering assumptions. A live fly's ability remains unknown.

## Continuing on another device

- To run experiments on the existing GPU, select the Windows PC as the host through [Codex Remote](https://learn.chatgpt.com/docs/remote-connections). Keep the host awake, online and signed in with the desktop app open. [Codex Cloud](https://help.openai.com/en/articles/20001545-using-codex-cloud) runs on managed computers. Selecting a cloud environment alone does not give the task access to this PC's GPU or local caches.
- Git carries the code, research, compact replays, model states, study manifests and footage under `results/`. The two original OD9 studies each retain 516 episodes. Preserve failed runs and use a fresh output name for every new run.
- Git ignores `.venv/`, `.flyvis/`, `.cache/` and `runs/`. Dense traces and cached sensory histories stay on the machine that generated them. Follow [environment setup](results/vision-001/README.md#evidence-and-reproduction) and [reproduction instructions](behavior/README.md) before retraining. The documented training environment uses Python 3.12 and CUDA.
- From the repository root, run `python -m behavior.verify results/local-001` to audit the saved follow-up without regenerating the visual streams. Run `python -m pytest -q` in the configured project environment. Set VISUAL_KC_CACHE to .cache/visual-002 to include the source audits. The new study reports link to replay and verification commands.

## Earlier sessions · Stage 6 motivation (historical)

2026-12-17 · `main` · **Recommended next question** — Do unrewarded repeat presses weaken a useful visual memory enough to make the player go silent? No new training launched. Fetched both research branches and reviewed the audits above. Recounted the paired `local-001` logs with [the first-attempt audit](behavior/analysis.py). On transfer, 2,352 of 4,800 notes had no press with fly-derived wiring. Silence paired with a shuffled Great+ occurred 1,397 times and the reverse 127 times. The net 1,270 accounts for 82.1% of the 1,546-hit gap.

The [current update](behavior/core.py) can sharply lower a stored value after a zero pulse. [Fly extinction experiments](https://doi.org/10.1038/nature21716) and [a model implementation](https://github.com/NawrotLab/ExtinctionLearningModelDrosophila) motivate retaining learning from omitted rewards. They supply no validated rule for repeated key presses. Before running, specify one causal alternative that reduces the impact of an unrewarded press shortly after a rewarded one. Use only the player's recent actions and scalar pulses. The wiring audit's same-note labels belong solely in offline analysis. Compare both rules under fly-derived and independently shuffled wiring on fresh paired streams. Check first Great+, utility, silence, early and extra presses, and whether the wiring gap shrinks. Keep the visual front end fixed for this test.

## Playback

2026-12-17 · `main` · Published the [recording player](https://cknisaac.github.io/rhythm-swarm/) from `gh-pages` at `21c4bc3`. All 12 live MP4s matched the originals byte for byte and supported seeking via HTTP byte ranges. GitHub documentation now links to individual clips. When adding footage, update [watch.html](watch.html), the playback branch and the relevant study links together. No training or analysis changed. The later repeat-credit result is linked in Stage 6.

## Plasticity check

2026-12-17 · `main` · Checked [local-001](results/local-001/README.md) for model plasticity. In all 12 runs the broad decision weights and local value arrays each changed between every pair of 250-note checkpoints. On both evaluation sets the frozen controls reproduced the exact untrained press sequences with matched inputs and random seeds. The comparison video shows behavior under fixed initial and final states. The training records establish changes in the engineered controller. No new training ran.

## Spacefly comparison

2026-12-17 · `main` · Compared [Spacefly iteration one](https://github.com/cknisaac/spacefly/blob/ea-mvp-engineering-assumption-fly-learner/docs/EA_MVP_ITERATION_1_SUMMARY.md) with the saved [timing](results/timing-001/README.md) and [local memory](results/local-001/README.md) studies. Spacefly restricted adaptive policy state to selected fly contacts. Rhythm Swarm's successful controller also stores engineered pattern values and familiarity. Rechecked transfer first Great+ in the archived summary (31.6% trained, 0.5% unrelated feedback, 63.9% shuffled wiring). Feedback dependence and anatomical specificity are separate claims. No model changes or new runs.
