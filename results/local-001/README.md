# Timing and transfer • Passed at group level

[Before and after with all 12 learning curves](https://cknisaac.github.io/rhythm-swarm/#watch-comparison) · [Training excerpts](https://cknisaac.github.io/rhythm-swarm/#watch-training) · [Weakest familiar run](https://cknisaac.github.io/rhythm-swarm/#watch-failure) · [Paired comparisons](summary.json) · [Locked design](../../research/LOCAL.md)

The player learned to time one switch from a moving bar on a simulated monitor. It remained inconsistent and missed roughly half the notes. The anatomy comparison favored shuffled wiring. The results support a capability of this hybrid simulation. They cannot establish that the anatomy explains it or that a live animal can do it.

## How much did timing change?

Each row covers 12 paired seeds × 400 notes. Each training arm started from zero weights, used 2,000 notes and kept updating until the end. Test copies used the initial or final weights and the same recorded pixels and random draws. First Great+ and first Meh+ use every scheduled note as the denominator. An unjudged first attempt fails even when a later press scores. Utility averages scalar judgments including misses, before effort cost.

| Test | First Great+ | First Meh+ | Utility | Extra presses per note | Misses |
|---|---:|---:|---:|---:|---:|
| Familiar, initial | 5.2% | 15.5% | −0.690 | 0.266 | 3,802 |
| Familiar, trained | 32.1% | 47.4% | −0.138 | 0.042 | 2,440 |
| Transfer, initial | 4.1% | 14.1% | −0.709 | 0.340 | 3,847 |
| Transfer, trained | 31.6% | 45.8% | −0.161 | 0.049 | 2,505 |

All three familiar speeds showed first Great+ of about 31–33%. On transfer the rates were 33.9% at 700 px/s, 23.5% at 900 and 37.0% at 1,050. The median absolute error among successful judgments was 30 ms on familiar notes and 20 ms on transfer. Those medians exclude misses. There were 658 Perfect judgments on familiar notes and 752 on transfer.

The table below shows paired changes relative to the named comparison, with 95% intervals from 10,000 resamples of whole seeds. The frozen player reproduced the initial presses exactly. The rate control matched the number of key presses both before and after. The yoked player received a different player's reinforcement at the original pulse times.

| Comparison | Familiar Great+ change in percentage points | Familiar utility change | Transfer Great+ change in percentage points | Transfer utility change |
|---|---:|---:|---:|---:|
| Initial or frozen | +26.9 [13.0, 41.2] | +0.55 [0.28, 0.83] | +27.5 [11.4, 44.8] | +0.55 [0.22, 0.89] |
| Yoked | +31.6 [17.8, 45.9] | +0.83 [0.55, 1.12] | +31.1 [15.2, 48.1] | +0.81 [0.48, 1.15] |
| Rate matched | +28.3 [15.2, 41.8] | +0.66 [0.45, 0.89] | +29.1 [13.7, 45.5] | +0.69 [0.42, 0.96] |

Extra DOWNs per note changed by −0.224 [−0.248, −0.201] and −0.292 [−0.322, −0.258]. Both upper bounds cleared the +0.02 limit. These are screening intervals for this small simulation study. The same three projection mixtures repeat across seeds and donor schedules link runs.

## Where it breaks

- **Variation.** The first seed selected for filming in advance happened to perform best on both tests at 74.5% and 82.3%. Seed 2208 reached 0.5% familiar first Great+. The failure clip was selected after scoring to show that lower extreme. Only 9 of 12 improved on both primary metrics on familiar notes. The training mean peaked at 37.2% first Great+ in block four and ended at 30.4%. No checkpoint selection.
- **Grading.** Binary feedback gave many more hits but just 1.1% and 3.8% first Great+. On first hits shared by both arms (2,219 familiar and 1,910 transfer), graded reduced the mean of the seed median paired absolute errors by 71.9 ms and 46.3 ms. Signed errors were more variable with grading, averaging 26.7 vs 16.5 ms SD on familiar notes and 29.8 vs 16.9 ms on transfer. Grading improved precision near the target at the cost of more misses. Utility differences versus binary were inconclusive.
- **Vision.** Blank input reduced first Great+ to 0.17%. Moving the stripe reduced it to 19.6%. Dense and omitted-beat tests gave 31.1% and 30.9%. No presses fell within 125 ms of the 288 omitted slots. The signal depends on the display and its geometry. This task cannot distinguish a learned retinal position from a general understanding of rhythm.
- **Wiring.** Shuffled first Great+ reached 58.8% and 63.9%, significantly higher under the paired screening intervals. Random wiring reached 38.3% and 37.8% with inconclusive differences. One pretrained optic lobe, a synthetic projection, engineered visual memory and a virtual key limit biological interpretation. The earlier reversal test applies to the broad predictor alone.

## Audit trail

[Training blocks](train.json) · [Familiar](familiar.json) · [Transfer](transfer.json) · [Configuration](study.json) · [Reproduction](../../behavior/README.md) · [Earlier failure](../timing-001/README.md)

Every one of 516 episodes passed the simulation rerun and the independent compact audit, including local weights reconstructed from commands and pulses. The two main videos and the failure clip decoded to 1,415, 2,125 and 1,460 frames respectively. All overlays are created during playback. Rebuild the paired clip with `python -m behavior.compare results/local-copy` after analysis. The visual history is isolated from the chart, which the environment uses to render and judge. No preferred moment is supplied to either predictor.
