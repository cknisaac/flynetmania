# FlyNet - Mania | Recommended experiment

See [Assumptions and stop rules](ASSUMPTIONS.md) for the proposed finite validation study, including controls for repeated presses and noncontingent learning.

**Decision, 16 December 2026.** Use a pretrained FlyVis visual system, a small visual mushroom body constrained by published fly wiring, and an online learner that controls a virtual switch. Build one original monitor task around these components. Prioritize evidence for learning from pixels, then anatomical specificity, then throughput for repeated experiments. This is a design recommendation. Only the source interfaces, timing arithmetic and anatomical table overlap have been checked. Training efficacy remains open.

## What the viewer should be able to see

Show the same simulated individual before and after experience, including all failed attempts. Occasionally change the speed of a falling note without changing its arrival time, or delay its arrival without changing the beat. Can the animal adjust? Then move the visible target stripe. If performance survives speed changes but collapses when the stripe moves, it may have learned a location on the retina. Both results are worth showing.

## The executable path to build

| Stage | Reuse | Work specific to FlyNet - Mania |
|---|---|---|
| Display | Deterministic Python array renderer, with optional live display | Draw a stationary target stripe and high-contrast moving bars. Present only the raster. Separate scoring, chart generation and documentary layers. |
| Eye | [FlyVis 1.2.0 BoxEye](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/datasets/rendering/eye.py) | Fix the viewing pose, field of view, luminance scale and pixel footprint across trials. No crop following a note. |
| Optic lobe | [FlyVis network](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/network/network.py), one published optic-flow checkpoint | Preserve temporal state. Extract retinotopic activity rather than decoded flow or game features. |
| Visual projection | [Ganguly, Heckman et al.](https://www.nature.com/articles/s41467-024-49616-z) and [their data](https://github.com/ishanigan/visual-inputs-to-mushroom-body/tree/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Results) | Approximate visual projection neuron responses. Use the measured direct and indirect connectivity to left visual Kenyon cells (KCs). |
| Decision and learning | PyTorch tensor operations, local eligibility traces | Implement two opposing mushroom body output populations, a stochastic tap decision, and online feedback-dependent changes to KC output weights. |
| Action and outcome | Virtual key, logic derived from the pinned mania tap windows below | Issue a press with causal motor latency, release and recovery. Return scalar outcome only to the learning mechanism. |
| Evidence | Lossless frame chunks, JSONL events, numeric checkpoints, FFmpeg for viewing copies | Record before the first decision. Render explanatory overlays only from saved data. |

### Why this wiring is a good starting point

[Visual conditioning experiments](https://pubmed.ncbi.nlm.nih.gov/27083044/) support specific visual inputs to the mushroom body. [Other paradigms](https://pubmed.ncbi.nlm.nih.gov/10454381/) can support learning without it. Treat the visual mushroom body as a candidate mechanism for this task. The choice of KCγ-d cells is grounded in the visual input study. Assigning their output to a key is a hypothesis.

I joined three published CSVs by exact integer ID strings, removing identical metadata rows. Figure 4C/D supplies visual projection neuron (VPN) receptive-field estimates, Figure 3A supplies VPN → local visual interneuron (LVIN) connections, and Figure 5 supplies the final VPN or LVIN → KC matrix. The [Figure 5 analysis](https://github.com/ishanigan/visual-inputs-to-mushroom-body/blob/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Code/Fig5_DistributedConnectivity.ipynb) thresholds connections above four contacts. Reproduce the join with `python research/check_visual_inputs.py` using public HTTPS access and the Python standard library.

| Available input with numeric field coordinates and size | Final input neurons | KCs reached | Positive input–KC pairs | Contacts in those pairs |
|---|---:|---:|---:|---:|
| Direct VPNs | 28 | 121 | 217 | 4,571 |
| Via LVINs | 23 | 101 | 148 | 2,763 |
| Union | 51 | 142 | 365 | 7,334 |
| Complete published Figure 5 matrix | 79 | 144 | 528 | 11,489 |

**Use both routes.** The indirect path adds 21 KCs beyond direct input alone. Only about 64% of the published final contacts fall in the union, even though 142 of 147 columns have a path. Three columns have no retained input in Figure 5. Two additional columns lose coverage in this join. Retain the missingness mask. Avoid guessing IDs or fabricating connections. These counts describe a possible path through tables. They cannot establish signal transmission, exact physiological field shapes or coverage of the monitor.

### The part that requires modelling

1. **Screen to eye.** Start with 200 Hz simulated display updates and a 1 ms scheduler. Hold each frame until the next refresh. At default extent 15, BoxEye maps a grayscale batch shaped [B,T,H,W] to [B,T,1,721]. Keep aspect ratio with fixed padding. Verify the receptor ordering and geometry by sweeping an isolated spot horizontally and vertically. This is a single model visual field, with no claim of binocular vision.
2. **Eye to optic lobe.** Use 5 ms integration as a starting hypothesis. Compare to 2.5 ms with identical display refresh before interpreting precision. Warm up on neutral grey once, then pass the last state returned by `simulate(..., as_states=True)` as the next `initial_state`. Check chunked versus continuous output. Avoid resets on note boundaries. The [FlyVis study](https://www.nature.com/articles/s41586-024-07939-3) models motion vision. Its [cell inventory](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/connectome/fib25-fib19_v2.2.json) does not supply the downstream FlyWire VPNs.
3. **Optic lobe to VPNs.** This is the largest gap. Use the authors' [eye maps and field analysis](https://github.com/ishanigan/visual-inputs-to-mushroom-body/tree/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Code) to align axes, hemisphere and angular scale. Check for mirrored or out-of-view fields. Approximate each field by pooling nearby activity with a width derived from field area. Use a seeded, fixed mixture of local contrast channels (e.g. L1/L2) and motion channels (T4a–d/T5a–d). Vary these mixtures across replicates. Preserve regions with no overlap as missing. This is an engineered approximation of tuning. Never position a field according to the target stripe or a note's time to arrival.
4. **VPNs to KCs.** Propagate both routes using the positive connectivity mask. Start with normalized square-root contact counts as relative input gains, with a separate causal filter for the extra relay. Compare with binary edges and predicted transmitter signs where credible. Use a sparse rectified rate model and shared inhibition. Set gains on neutral patterns and moving gratings before seeing scores. Silence on blank frames is valid. Forced winners on every frame can create phantom cues. Check variation, saturation and latency at every layer.
5. **KCs to action.** Two bounded, initially balanced sets of plastic KC output weights favor tapping and waiting. Sample once per available decision step from a sigmoid of their activity difference plus a low spontaneous tap bias. Scale the bias for the step duration. Start with a 20 ms motor delay, 10 ms key closure and 40 ms recovery after release as engineering settings. Sweep delay and jitter. A pending command occupies the actuator. No chart-dependent suppression, note-based reset, lane routing or repeated triggers on a held key.

### How it can learn from misses

Let x be recent KC activity, p the probability of tapping, and a the sampled decision (1 tap, 0 wait). Maintain a trace for each plastic input. At each step decay it by exp(−Δt/τ), adding x(a−p) only when a decision was possible. Start with τ = 100 ms and compare 30 and 300 ms. A reward strengthens decisions that were more likely to produce it. Negative feedback can weaken prolonged waiting even before the first successful tap. Keep traces through motor delay and across notes. An outcome may be applied only after it occurs.

At a judgment, change the opposing weights by equal and opposite amounts proportional to the trace times the scalar utility, with small bounded updates. Start with Perfect +1, Great +0.8, Good +0.5, Ok +0.2, Meh +0.05 and Miss −1. Also apply a small constant effort cost per actual press, including empty presses, in a separate logged channel. Compare with zero cost. These utilities are experimental choices. Do not supply signed timing error, reward countdown, note ID or a separate signal that a press was empty. Log them for analysis only.

This is an engineered reward-modulated policy gradient, with [eligibility-based learning precedent](https://pubmed.ncbi.nlm.nih.gov/17444757/) and [biological evidence for timing-sensitive dopamine effects](https://pubmed.ncbi.nlm.nih.gov/31230716/). It does not identify specific dopamine neurons or reproduce receptor dynamics. FlyVis can stay pretrained while the weights directly controlling decisions change throughout training. No detached external classifier chooses the press.

## Timing reference

Use native osu!mania **lazer 2026.1117.0**, OD9, rate 1, no mods, ordinary taps. I checked the [range interpolation](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game/Beatmaps/IBeatmapDifficultyInfo.cs), [mania windows](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Scoring/ManiaHitWindows.cs), [inclusive comparisons](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game/Rulesets/Scoring/HitWindows.cs) and [tap expiration](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Objects/Drawables/DrawableNote.cs). For OD9 the formula is floor(mid + 0.8 × (max − mid)) + 0.5 ms.

| Best matching result | Perfect | Great | Good | Ok | Meh | Miss |
|---|---:|---:|---:|---:|---:|---:|
| Inclusive absolute offset (ms) | 15.5 | 37.5 | 70.5 | 100.5 | 124.5 | 161.5 |

The Miss window matters especially for early presses. An unpressed tap expires as soon as its late offset exceeds 124.5 ms. A press at −162 ms yields no judgment for an isolated note, −161 is Miss, −124 is Meh and +125 is already too late to succeed. The Classic native branch uses 16.5 ms for Perfect. Keep variants separate. Before training, test every boundary on both sides at equality and ±0.01 ms, plus no press, key held, empty press then hit, and adjacent notes. Test the event scheduler separately from the absolute-window function.

## What would convince us

**Instrument first.** Save a baseline before learning and an uninterrupted record through each stage, including failed seeds, stalls and all intervening changes. Store the original frames or a verified deterministic frame reconstruction, presentation timestamps, sampled decisions, every DOWN/UP, judgments, utility, trace and weight changes, RNG states, model and data hashes, chart, code version, configuration and checkpoints. Use separate clocks for simulation and video presentation. Reopen each stage, verify frame hashes and event order, and replay the full score. A 60 fps viewing copy needs timestamped overlays for sub-frame events. Preserve the high-rate record.

| Experiment | Test and decision |
|---|---|
| Before learning | Same presented pixels, random stream and feedback history must yield identical actions despite different hidden futures. Compare whole and chunked vision. Change KC output weights experimentally and verify a change in action probability. |
| First sensory test | Match the current frame while varying recent speed. Check whether KC histories distinguish the trajectories and whether nearby positions remain distinguishable over the motor delay. Use post hoc probes only. Compare full wiring, direct only, and shuffled wiring preserving degrees. If all collapse, inspect the first layer that loses variation before tuning rewards. |
| Acquisition | Train on continuous one-key streams with randomized onset, long variable blanks and omissions. Then mix speeds, irregular intervals, short repeats and multiple visible notes. Keep learning active. Record the first press and first improvement without scripting either. |
| Causality | Pair each training seed with identical starting conditions for disabled plasticity, time-shuffled feedback and blank visual input. Use separate evaluation copies to compare initial and learned weights, then restore initial weights while retaining the other settings. Include a press-rate-matched random baseline. |
| Transfer | Reserve unseen speeds, layouts and sequences before tuning. Compare first exposure separately from continued adaptation. Test tempo-preserving visual shifts, a moved stripe, and an omitted note on the beat. Report anticipation on blank beats separately from reactive timing. |
| Decision | Fix 12 paired seeds before evaluation. Report per-seed differences and paired bootstrap intervals. Apply the [prespecified timing and excess-tap criteria](ASSUMPTIONS.md). Report acquisition and transfer separately. Leave uncertainty unresolved if the study is inconclusive. |

For first attempts, preassign every DOWN to the nearest scheduled note by time in that lane, breaking ties toward the earlier note. Score only the first assigned press against that note, counting empty or missed attempts as zero success. This is an audit metric alongside the actual game score. Also report presses per note, all no-judgment presses, blank-period taps per second, misses, early/late distributions, median absolute hit error, and the fraction of scored hits preceded by an empty press. Preserve all denominators. Faster tapping can improve apparent accuracy among hits.

## Resource decisions and practical limits

| Resource | Role |
|---|---|
| [FlyVis](https://turagalab.github.io/flyvis/install/) | Primary eye and optic lobe. A single checkpoint first, then replicate across models to test dependence on its optics. |
| [Virtual Fly Brain](https://natverse.virtualflybrain.org/docs/website-features/queries/) and [NeuronBridge](https://ossi.janelia.org/projects/neuronbridge/) | Investigate cell types and candidate morphological matches offline. Confirm IDs and dataset versions before any merge. |
| [FlyBrainLab EOScircuits](https://github.com/FlyBrainLab/EOScircuits) and [IncentiveCircuit](https://github.com/InsectRobotics/IncentiveCircuit) | Compare mushroom body dynamics and reinforcement mechanisms. EOScircuits begins with olfaction. IncentiveCircuit models attraction and avoidance. Neither supplies the visual-to-tap interface. |
| [Shiu brain model](https://github.com/philshiu/Drosophila_brain_model) | Independent spiking simulation for selected pathways. Test whether input perturbations propagate before using a spiking replacement. |
| [Connectome Interpreter](https://github.com/YijieYin/connectome_interpreter) | Investigate missing routes and alternate projections. Keep inferred edges in a separate comparison. |
| [NeuroMechFly](https://flygym.readthedocs.io/latest/api_ref/vision.html) and [Pugliese walking circuit](https://www.nature.com/articles/s41586-026-11195-y) | Add only for a physical actuator or treadmill experiment. A walking circuit does not establish a key-tapping motor program. Avoid applying a second retinal filter on top of BoxEye. |
| [FlyBase](https://wiki.flybase.org/wiki/FlyBase%3AOverview) and [Fly Cell Atlas](https://flycellatlas.org/) | Check biological plausibility of proposed receptors and cell properties. Expression alone leaves conductances and delays unknown. |
| [train-your-fly](https://github.com/eudald-seeslab/train-your-fly) | Alternative anatomy-heavy visual benchmark. Supervised image classification would need a new temporal and reward interface here. |

**Local setup.** This machine reports an RTX 3080 with 10 GiB and Python 3.12.13 via uv. Default Python 3.14 lies outside [FlyVis 1.2.0's supported range](https://github.com/TuragaLab/flyvis/blob/v1.2.0/pyproject.toml). Use an isolated 3.12 environment, preferably Linux or WSL2 given upstream testing, a compatible CUDA PyTorch build and `flyvis download-pretrained`. Pin the actual checkpoint and benchmark simulated seconds per wall second and peak memory before scaling. No environment was installed or GPU benchmark run for this review.

Begin with one stream and short chunks. Cache only causal visual responses when screen pixels are independent of actions and the initial visual state is identical. Include the entire preceding stimulus history in the cache identity. If a hit changes the next frame, generate that frame live. Never cache decisions or reuse activity from a different visual history.

**First build decision.** Start with the recorder, tap judge and sensory test. Compare the anatomical projection against a matched sparse random projection and a BoxEye-only control using the same learner. If generic projections learn but the anatomical route fails, report the bottleneck and keep the generic result separately labelled. Even successful acquisition supports a statement about this hybrid model only.
