# Stage 3 qualification · 2026-12-22

The opt-in path combines the 139,248-cell Wave 2 brain, 281 optic model cells and 23,665 VFB records. The resulting 163,194 model slots include homologs at the neck and modeled cells. They cannot be interpreted as a count of unique EM neurons. The existing Wave 2 player and its checkpoints remain unchanged.

## Audit

[VFB export](../synapses/stage3_data.py) on 2026-12-22 matched all 23,665 short forms in the local Takemura2023a census. All body IDs were unique. Each of the eight original DN body IDs matched its VFB ID, label, laterality and named type. The server returned 3,105,275 directed pairs with summed weight 28,734,247, independently checked by an aggregate query. There were 25 self-connections and 48 isolated records. The [canonical digest](../synapses/stage3_data.py) covers sorted integer triples using census indices. This is coverage of the VFB release. It cannot establish completeness of the original reconstruction.

The [cord](../synapses/stage3_cord.py) includes every edge in sparse GPU storage. Of the cells, 816 lacked a sign and 18,306 outgoing edges are silent. The inherited classifier gives cholinergic annotations precedence in mixed cases and treats CNS glutamate as inhibitory. The output at each neuromuscular junction is excitatory. The Wave 2 modeled premotor projection runs alongside native EM connections and can be switched off. No anatomical identity is implied for the eight posture channels. The bridge uses the existing 121-to-131 cross-animal ascending map. Only 86 tibial motor neurons actuate the rig and 302 annotated sensory neurons receive the modeled stretch signal. For each leg and antagonist group the largest input count is a proxy for a fast unit. Developmental primary and secondary annotations alone separated antagonists here.

## Failure history

- At 3ec473d, legacy DN gain and prolonged excitation sustained firing after a single spike and caused multiple unintended presses, even without stretch feedback. Local logs are in runs/stage3-manc/initial.txt and wave2.txt. Restoring the Wave 2 class gains and kinetics removed sustained activity. Cooperative calcium recruitment removed a remaining cross-press.
- Probe 001 recorded only tibial outputs. Probe 002 exposed a duplicated DNa02_R input index shared between playing and odor. At 58c5cce, separate maximum operations merge both inputs without erasure or double counting. Probe 003 and the second recording pair used that fix.
- The inherited model compiles degrees for body yaw. At fc1715a the Stage 3 builder converts leg limits from radians to degrees and normalizes each of six knees by its own compiled range. Earlier runs remain local. No earlier results were replaced.

## Reproduction

Use the project virtual environment with VISUAL_KC_CACHE=.cache/visual-002. Use fresh run names. Execute serially from the repository root. Only the data export requires the VFB service. Existing local FlyVis and project assets are required for the pixel runs.

~~~powershell
$env:VISUAL_KC_CACHE='.cache/visual-002'
.venv\Scripts\python -m synapses.stage3_data
.venv\Scripts\python -m synapses.stage3_assays stage3-probes-repeat
.venv\Scripts\python -m synapses.stage3_treadmill stage3-treadmill-repeat
.venv\Scripts\python -m synapses.stage3_baseline stage3-baseline-repeat
.venv\Scripts\python -m synapses.stage3_baseline stage3-blank-repeat --blank
.venv\Scripts\python -m synapses.stage3_verify stage3-probes-repeat stage3-baseline-repeat stage3-blank-repeat stage3-treadmill-repeat
~~~

Each local recording stores initial and final checkpoint arrays, configuration, a 200 Hz lossless screen and switch archive, a judgment timeline, scores and a motion trace. The trace columns are four playing and eight posture spike counts, ascending count, four normalized key travels and six stretches. Switch arrays follow the existing brain and scorer indices. The screen-to-switch permutation is (2, 0, 3, 1). The visual-off replay shows the same environment while brain visual inputs are disabled.

## Independent results at fc1715a

The combined Stage 3 and Wave 2 feedback, replay and stream selection passed 47 tests with STAGE3_GPU=1. CPU and CUDA voltages agreed within the test tolerance, all spikes agreed for the 25 ms parity fixture, and PyTorch emitted its sparse CSR beta warning. The earlier combined run exposed default CUDA allocation in a fake CPU brain, corrected at 328c02e.

In runs/stage3-probes-004, rest produced zero MN spikes and zero presses. Each single playing pulse at t=50 ms closed only its own switch at 75 ms, with releases at 160/160/160/155 ms from trial start. All silenced sensory interventions reproduced rest motion, switches and MN spike trains.

| 300 ms intervention | Active MNs | Measured output |
|---|---:|---|
| Expanding disk | 26 | Left and right jump muscle MNs 10068 and 10110 fired 18 and 27 times |
| Left antennal displacement | 1 | Left dorsal prothoracic MN 12686 fired 7 times |
| Right antennal displacement | 12 | Right counterpart 16250 fired once |
| Drifting plume | 17 | 226 total MN spikes |
| Antennae swapped | 14 | 137 total MN spikes |

These are [neural assays](STAGE3_ETHOLOGY.md). They establish recruitment under the modeled drives. The LC4/LPLC2 expansion estimate, grooming competition and odor projection feed descending channels separately from the gameplay brain. The tether has no flight, dust or antenna-contact dynamics. Actual jumps and grooming sweeps remain unverified.

In runs/stage3-treadmill-002, mean final absolute crosswind error was 0.406 mm live, 2.000 mm silenced and 3.037 mm swapped. Live improved on both controls for both sides of seeds 19 and 31. The [treadmill](../synapses/stage3_treadmill.py) uses an imposed 4 mm/s speed and an assumed yaw response to posterior rotator spikes. It measures plume centering under this coupling. The [sensory model](STAGE3_WORLD.md) uses curated DoOR proxies. Free walking, source localization and natural reward transduction are outside these measurements.

## Recorded untrained baseline and controls

At fc1715a, runs/stage3-baseline-003 and runs/stage3-blank-003 used a new six-note fixture (4.05 s, 810 frames), seed 8100, the motor profile with 4 ms hold refractory time, no audio or extra world drive, and no training. The [recorder](../synapses/stage3_baseline.py) and [independent verifier](../synapses/stage3_verify.py) reopened both screen streams, key events, scores and checkpoint pairs successfully. All plastic arrays stayed identical within each episode. Both runs had zero of 1,303 brain DNs over 50 Hz. Ascending spikes reached the bridge (27 mapped events live, 14 visual-off).

The five taps all scored MAX with offsets 0, −5, 0, −10 and −10 ms. The long note missed both head and tail, for **71.43%** combined. Between 2.6 and 3.4 seconds the 12 descending channels emitted no spikes. Rotated scoring and visual-off were both zero. The latter produced no presses. These sparse untrained probes cannot estimate generalization or improvement from learning.

The live record had six downs. An extra switch-1 press from 1,455 to 1,545 ms followed a switch-0 release burst without a matching playing command. The [paired-pulse probe](../synapses/stage3_release.py) in runs/stage3-release-001 reproduced a 0→1 cross-press only with an extensor burst and stretch feedback disabled (1 of 16 conditions). This demonstrates a possible route. The probe did not reproduce it with feedback enabled and does not establish a cause for the recorded event. Preserve these failures.

Freeze the opt-in biological implementation at fc1715a for comparisons. Later verifier and release-probe changes are diagnostic only. Maintain the Wave 2 default. A training study must retain the missed hold and extra press as baseline failures and record every stage. No Stage 3 weights have been trained.

## Fixed-input intervention at cc0accc

The fourth baseline reproduced the third run's switch timings, judgments and zero runaway count. The checkpoint and screen archive reopened. [Replaying](../synapses/stage3_intervention.py) the first 1,600 ms of runs/stage3-baseline-004/descending.npy matched the recorded key travel at all 5 ms samples. With the four extensor channels present, switch 1 closed at 1,455 ms and its flexors fired eight slow and two fast spikes in the 1,350–1,550 ms analysis interval. Silencing extensor commands removed all ten spikes and the extra press. The same contrast held with stretch feedback disabled. This implicates the release pathway under this specific fixed input. It does not justify silencing release during play. Keep the controls and all four motor archives. Next compare learned release recruitment on independent tap and hold fixtures, tracking unintended presses separately from accuracy.
