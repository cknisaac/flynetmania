# Rhythm Swarm · Project state

**Last handoff · 2026-12-18 · main**

The experiments through Stage 10 have run. Timing transfers at group level in the one-key task. The four-key player learned single notes but still struggles with simultaneous presses and continuous music. All recorded test sets are closed. Keep the original [local controller](results/local-001/README.md) and projection as the working reference.

## Latest session

2026-12-18 · main · [Gameplay scope and alternative benchmarks](research/GAMEPLAY.md). Fixed silent fractional tap time truncation at 6e960ca. [Gameplay fixtures](tests/test_gameplay.py) at a5f0db3 passed with the full suite (168 tests with VISUAL_KC_CACHE). Derived native OD9 thresholds independently from pinned lazer source across 40,001 offsets, checked 81 live grid offsets and replay, 400 single crossings and 200 two-key chords at fresh seed 90001. No training, closed evaluations or running experiments.

**What to avoid** This validates isolated taps on a 5 ms grid with same-key gaps above 290 ms. No native executable replay or full-game parity claim. Fixture inputs never enter the player. Keep the original single-lane OD9 task for simple timing. Next compare synthetic tap logs directly against pinned lazer including overlapping same-lane events before widening scope. Biological diagnostics remain separate below.

## Pipeline review

2026-12-18 · main · Pipeline review at 1311159. Confirmed [stage evidence](#what-the-simulation-establishes), [transfer comparison](results/local-001/README.md) and latest diagnostic findings. No newer remote handoff. No code, runs or new tests. The hybrid player's timing transfer, biological credit assignment, motor sign and chord performance are separate questions. Keep closed tests closed. Next diagnostic and cautions below.

## Burst and washout checkpoint

2026-12-18 · main · [Burst and washout diagnostics](results/burst-diagnostics-001/README.md) at 65e1199. Verified archived decompositions and 157 tests with anatomy cache. At least 12 spikes in 200 ms occurred in 11/12 shock and 0/160 rest trials on the assumed 4 s clock. All 41 filtered shock reversals require the imposed rate tail after five seconds of continuation. Forced endpoint switches produce both worst drifts, yet only 9/160 raw and 14/160 filtered matched rest trials pass. No new kinetics, jobs or player changes.

**What to avoid** No treating sample maxima as validated cutoffs or dropping stress tests. Next check causal trailing counts with held-out resting donors, pre-shock false alarms and feeding pauses before fitting calcium dynamics. Preserve the DNp42 restriction below.

## Transfer and ISI screen

2026-12-18 · main · Transfer complete. Verified the fifth experiment already on main at ad243cb by replaying timing, convergence and direct input. No newer branch handoff. [Input census and burst assays](results/burst-input-001/README.md) at cf97838 reproduced with the unfiltered baseline. Full suite with VISUAL_KC_CACHE passed 154 tests. No live experiment jobs, gameplay edits or new training.

Central neurons supply 5,536 of 5,952 missing contacts. Sensory origins remain unresolved. All five ISI windows failed drift, shock direction and calibration on the odor assay. At most 860/26,720 continuations passed drift tolerance. Only 32,468 of 75,279 spikes are PPL103.

**What to avoid** Reserve DNp42 for visual gating only. No inferred motor sign, thresholds from partial inputs, retrospective peak triggers or promotion of failed odor models. Next trace visual and mechanosensory inputs to the dominant central partners before comparing causal drive with and without MBON20. Keep indirect sensory assignments separate from measured physiology.

## Five-experiment checkpoint before transfer

2026-12-18 · main · Completed the five diagnostic experiments through ecefea6. See the four dopamine assays below and [timing results](results/fast-timing-001/README.md). No mechanism cleared the odor gate. The five-second filter is invertible in noiseless arithmetic but gave 0/27 raw template matches within 50 ms. A 50 ms filter gave 25/27. The decay of actual visual KC eligibility remains unknown.

[GPU replay](results/fast-timing-001/direct/README.md) found three modeled visual inputs directly contacting left DNp42 where the MBON20 path converges. Input peaks fell within 37.5 ms in 8/9 movies, median absolute offset 15 ms. Only 30/5982 contacts are represented. The timing and convergence replay passed, all 12 KC streams reproduced within 0.00000334 and the direct replay verified. Full suite passed 151 tests. No pending jobs, player training or changes to gameplay. The standby chat should check the latest main before taking ownership.

**What to avoid** Keep retrospective peaks, blank subtraction and target times out of the controller. Do not claim DN spikes, native receptor kinetics or learned presses from these probes. Next check published perturbation evidence for MBON20 and DNp42, then compare intact and relay-disabled responses to the same causal visual input. Test sign, initiation and release before connecting any key.

## Dopamine checkpoint

2026-12-18 · main · Five experiments to separate tonic drift from timing. Last experimental commit 7b3c4f8. Replayed and verified [pulse](results/pulse-001/README.md), [olfactory](results/olfactory-001/README.md), [receptor constraints](results/receptor-001/README.md) and [opponent circuits](results/opponent-001/README.md). A steady background cancels after washout. Wandering background leaves changes. Only 483/26,720 resting continuations passed tolerance. Receptor bounds did not establish a viable mechanism. Feedback reduced drift in six comparisons and cleared none. Targeted tests passed. No pending jobs or edits at checkpoint. The timing assay followed in the same session.

**What to avoid** Keep failed candidates out of visual training. Do not assume native γ2 NO, paired PAM recordings or a calibrated receptor model.

## Previous motor audit

2026-12-18 · `main` · [Descending neuron audit](results/descending-001/README.md) at 35a2b2b. Traced the exact three MBON roots to 1,303 descending cells in FlyWire v783. Neither of the two single-contact direct edges passed the five-contact filter. All three MBONs reach left DNp42 via the same GABAergic MBON20 (178, 22 and 31 contacts in, 166 out). This is the first candidate for a movement-onset switch. Left DNp10 via VES013 is the landing leg-extension alternative. Activation studies concern movements. No key timing or learned motor causality has been demonstrated.

Replayed the full 72,909-path screen, verified the independent regional recount and 16 shared filtered relay routes, and ran 142 tests successfully. No gameplay changes, new training or remaining jobs. The goal remains cleared and automatic recovery is off.

**What to avoid** — Do not assign signal polarity from counts, count a sustained descending burst as multiple taps, assume landing responses in a stationary fly, or use note timing to trigger a switch. Preserve the original player, closed tests and the failed reinforcement checks.

**Next if requested** — Check available intervention data and existing simulations before testing the direction of MBON12 → MBON20 → DNp42. Compare intact, relay-disabled and direct DN stimulation conditions. Measure spontaneous activity, initiation, release and repeatability independently of the game. Resolve whether a withdrawal response has the right learning direction. Keep DNp10 as a separate context-dependent alternative.

## Prior source review

2026-12-18 · `main` · Literature and source review only. Verified the checkout matched GitHub at 101f8e3. [FlyDoom](https://github.com/LJPearson176/flydoom/blob/main/src/fly_doom/control/controllers.py#L386-L431) optionally uses the difference between [two modeled MBON drives](https://github.com/LJPearson176/flydoom/blob/main/src/fly_doom/dynamics/mushroom_body.py#L145-L152) to bias steering. Handwritten thresholds select the action. Its [macOS bridge](https://github.com/LJPearson176/flydoom/blob/main/src/fly_doom/doom/macos_gzdoom_bridge.py#L245-L275) sends key events. [FlyBrain-HalfLife](https://github.com/Yusuftmle/FlyBrain-HalfLife/blob/main/motor/locomotion.py#L244-L271) also translates movement into key holds and releases. Inspected source only. Neither establishes a measured MBON05/12-to-tap pathway. [Aso et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4273436/) support a role in biasing choices. On resumption, identify an experimentally supported downstream movement and keep key translation independent of game timing. No changes to the player, tests or experiments. Goal remains cleared.

## Previous status

2026-12-18 · `main` · Status check only. The goal was cleared. No experiment is running and automatic recovery remains off. Verified a clean checkout at 1b3102c matching GitHub, with no newer branch handoff. No new training or tests. [The latest timing check](results/tonic-001/continuation/README.md) remains unresolved. On explicit resumption, investigate the motor pathway described below.

## Last experiment

2026-12-17 · `main` · **Paused.** Resume only on explicit request. No experiments are running and no experimental edits remain. Preserve the working OD9 player, all recordings and the closed test sets. No retraining or changes to the player this session.

[Steady dopamine and resting recordings](results/tonic-001/README.md) at 1035500 produced temporary strengthening even without a feedback event. Every one of 160 resting trials increased mean cue-specific input at two and five seconds across all nine visual streams and both MBON12 outputs. When simulated recovery returned to the starting rate, all 54 group comparisons had the expected direction after five minutes. [Varying future firing independently](results/tonic-001/continuation/README.md) at 2839049 reduced this to 3/54 across the rate endpoints and 0/54 across all resting continuations. No comparison passed the full timing test.

Verified 138 tests with the visual cache, independent differential equation solutions and both archived replays. Decoded all 900 frames and inspected all three sections of [clip 24](https://cknisaac.github.io/rhythm-swarm/#watch-tonic) at af5a7b8. Verified the live 24-clip index, MP4 bytes and HTTP seeking on Pages at 474e832.

**What to avoid** — Do not assume the animal returned to the same steady rate, present simulated continuations as observed firing, remove ongoing activity, or select parameters using the closed movies. Keep both punishment clocks. The prepared successor is a standby. Do not restart work on a usage reset while paused.

**Next step after resumption** — Check the latest Git state and live jobs. Investigate the remaining link from MBON05 or MBON12 to a measurable motor action. Start with the [mushroom body connectome](https://pmc.ncbi.nlm.nih.gov/articles/PMC7909955/) and [descending motor circuits](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384506/), then check primary intervention evidence, available code and the project's anatomy before planning any change. The motor pathway and reinforcement timing are unresolved.

## Earlier checks

2026-12-17 · `main` · Continue toward a fly that learns key timing from monitor pixels and OD9 feedback. [Olfactory cAMP](results/specificity-001/README.md) retained a mean 0.895 of the dopamine response with odor versus 0.033 without. Five records per group support a population effect. Timing at visual synapses remains unknown. No shared [activity cutoff](results/specificity-001/projection/README.md) passed all nine visual conditions for either waveform.

Two apparent successes peaked before the note appeared. [Testing both screens through both learned states](results/specificity-001/crossed/README.md) at 48a293e isolated the moving cue. Eight of nine immediate coincidence comparisons showed ordered peaks during the note with one 5 ms sample and zero with a 580 ms train. [Recorded reinforcement](results/specificity-001/recorded/README.md) at 9ebeb60 still failed all 108 comparisons. MBON12 received more average input after both feeding and punishment. The latter sign is wrong. No gameplay changes or retraining.

Verified 129 tests with the visual cache before the final recorded-data analysis. Replayed the workbook, threshold partitions, all 28,944 crossed histories and separately verified all 36 recorded archives with the original and crossed controls. Decoded all 900 frames of [clip 23](https://cknisaac.github.io/rhythm-swarm/#watch-specificity) at fd76b21, inspected its three sections, checked live index, bytes and HTTP seeking on Pages e5f45ef. No experiment jobs or pending edits. The prepared successor remains a standby while the active goal owns the work.

**What to avoid** — Do not treat 5 ms as measured reinforcement width, tune on closed movies, use the crossed subtraction as an observation, pick a threshold by score, or remove spontaneous firing to recover a pass. Keep both punishment clocks and the original player. Check Git and live jobs before restarting.

**Next step** — After checking primary sources and existing implementations, isolate what the current order-sensitive update predicts for constant tonic activity alone. Compare the analytic prediction against numerical integration and the measured resting range. Determine how much of the wrong punishment direction occurs without any reinforcement event. Keep this a falsification control. Any change to tonic signaling must have independent physiological support.

## Previous sessions

2026-12-17 · `main` · Continue toward a fly that learns press timing from monitor pixels and OD9 feedback. Test each biological change independently while preserving the original player. [Lateral inhibition](results/lateral-001/README.md) at f89d227 reproduced the published mAChR-B calcium fit and its sampling-rate correction. Inhibition improved the fit during odor exposure. After offset the wild type error rose to 0.1476 versus 0.1317 without inhibition. The published fit also missed the late response. No change to the player or learning rule.

Verified 124 tests with the visual cache, both refits, archived trajectories, five simulation rates and the [2026 workbook](https://zenodo.org/records/18045004) after a successful retry. Figure 2B duplicates the 2022 measured means for both groups. The [reproducible replay](results/lateral-001/README.md#replay) covers this calibration. There was no new gameplay or video. Checked remote tips. No experiment jobs or pending experimental edits remain. The automatic compaction snapshot was absent on this transition. Use the [fresh chat checklist](research/CONTINUITY.md) and keep one active worker.

**What to avoid** — Do not count Figure 2B as independent data, treat an acetylcholine receptor as a dopamine detector, infer visual firing from normalized calcium, or tune the mechanism to the closed gameplay tests. Keep both punishment clocks, ongoing firing, the original player and all failure recordings. Check ownership and live jobs before resuming.

**Next step** — Check the [paper](https://doi.org/10.1016/j.cub.2026.01.014), workbook and existing code for Figure 6 cAMP responses to dopamine and acetylcholine with and without odor. Verify stimulus alignment, conditions and independent units before choosing a comparison. Use Figures 4 and S4 to check sensory specificity where supported. Decide whether the evidence constrains which active synapses change and when. A receptor effect alone cannot establish a downstream weight change.

2026-12-17 · `main` · Continue toward a fly that learns OD9 press timing from monitor pixels through biologically supported plasticity and downstream activity. The original player remains available. The [continuous dopamine experiment](results/clearance-001/README.md) at e085751 tested transporter-limited clearance with all preceding recorded spikes and no baseline subtraction. All 36 archives replayed. No group in 54 comparisons at either checkpoint passed across the measured resting range. Four apparent passes at recording end required an empty starting state. None of 1,224 individual comparisons passed across the range. This is a first-order response per unit coupling, without a calibrated dose or new gameplay.

Verified 121 tests with the visual cache, including an independent ODE solution, and decoded 800 frames of the [32 s recording](https://cknisaac.github.io/rhythm-swarm/#watch-clearance) at 8aba50e. Inspected all three sections. Verified the live 22-video index, new MP4 bytes and seeking at Pages d7852a7. No experiment jobs remain live. The [fresh-chat checklist](research/CONTINUITY.md) and fallback snapshot are in the project. A simulated automatic event wrote a local note successfully. Live project hooks require Codex trust on each device.

**What to avoid** — Do not convert an entire optical stimulus to a single spike, assume zero background, pick a baseline or trace length by game score, or fit to the closed timing movies. Keep the two possible punishment clocks. Preserve the original player, failures, recordings and other devices' work. Do not launch a duplicate worker after a reset or handoff.

**Next step** — Establish which local receptor or synaptic process can respond to changes above ongoing activity. Check published KC-to-MBON physiology and code for mechanisms constrained by independent data. Distinguish changes in transmitter release from changes in receptor signaling. Require an independent check of the direction and timing of synaptic change before adopting a rule. The bridge to biological action and closed-loop reinforcement remains open.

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
