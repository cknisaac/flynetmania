# How closely does the four-key player resemble a fruit fly?

[Watch the featured player](https://cknisaac.github.io/rhythm-swarm/#watch-sequence) · [Watch the regression](https://cknisaac.github.io/rhythm-swarm/#watch-regression) · [Recorded judgments](../results/sequence-001/measurements.json)

**Run 5201 reached 28.60% weighted game accuracy.** That measures its performance against the OD9 judge. I found no live *Drosophila* experiment that reports an equivalent four-key score. A search for visual conditioning, conditioned rhythms, interval timing and fly osu!mania performance found animal experiments with different endpoints and other [simulated players](https://github.com/yaebk/flyosu). A numerical percentage of biological fidelity would be misleading.

## 1 · From sight to action

The left column sketches one route involved in fly visual learning. It omits parallel pathways. The blue boxes show how the model approximates visual processing. The amber boxes show the engineered memory and switches.

```mermaid
flowchart TB
  subgraph S["RHYTHM SWARM · RUN 5201"]
    direction TB
    S1["Grayscale screen<br/>416 × 416 at 200 Hz"]
    S2["FlyVis model 000<br/>Fixed visual processing"]
    S3["Approximate projection<br/>147 modeled outputs"]
    S4["Learned value per key<br/>666 visual patterns"]
    S5["Four independent keys<br/>Switches J, D, K, F"]
    S1 --> S2 --> S3 --> S4 --> S5
  end
  subgraph B["LIVING FLY · VISUAL LEARNING"]
    direction TB
    B1["Compound eye<br/>Photoreceptors"]
    B2["Optic lobe<br/>Motion and contrast"]
    B3["Mushroom body<br/>Visual Kenyon cells"]
    B4["Learned value<br/>Dopamine modulation"]
    B5["Action selection<br/>Coordinated movement"]
    B1 --> B2 --> B3 --> B4 --> B5
  end
  classDef fly fill:#ddf4eb,stroke:#167560,color:#103f36
  classDef sim fill:#e5efff,stroke:#365ca6,color:#173b76
  classDef eng fill:#fff0d4,stroke:#b26a12,color:#693908
  class B1,B2,B3,B4,B5 fly
  class S1,S2,S3 sim
  class S4,S5 eng
  style B fill:#f7fcfa,stroke:#93c4b0,color:#103f36
  style S fill:#f7faff,stroke:#99b3dc,color:#173b76
```

[Rendered diagram](figures/learning.png)

| Biological evidence | What the featured player actually used | Assessment |
|---|---|---|
| The optic lobe contains direction-selective circuits. [FlyVis](https://www.nature.com/articles/s41586-024-07939-3) uses measured connectivity and fitted dynamics to predict activity. | The player processed rendered pixels with a fixed FlyVis checkpoint. In the [visual audit](../results/vision-002/README.md) its T4d response failed a fast-edge contrast test. | Strongest biological grounding, with a known discrepancy. |
| About 8% of mushroom body Kenyon cells receive predominantly visual input. [Ganguly, Heckman et al.](https://www.nature.com/articles/s41467-024-49616-z) traced multiple routes. | The model used published contacts with [assumed spatial pooling and channel mixtures](PROJECTION.md). [Held-out localization](../results/registration-001/README.md) missed the one-spacing goal at 2.58 spacings. | The anatomy supports a route. Individual responses remain unverified. |
| [Visual conditioning experiments](https://pubmed.ncbi.nlm.nih.gov/25139953/) implicate dopamine neurons in forming visual memories. [Stimulus order](https://pubmed.ncbi.nlm.nih.gov/26430885/) can reverse preference. | Training changed a broad predictor and [per-key pattern values and familiarity](LOCAL.md). All four controllers shared 666 visual patterns. The [Stage 8 order-sensitive rule](../results/order-001/README.md) was tested separately and excluded from this run. | Real changes in simulated weights. No demonstrated match to a fly synaptic learning rule. |
| [Mushroom body outputs](https://pubmed.ncbi.nlm.nih.gov/25535794/) influence action selection. Movement recruits [coordinated motor circuits](https://www.nature.com/articles/s41467-020-19936-x). | Each [virtual switch](KEYS.md) had separate feedback, random draws and recovery. The model had no legs, muscles or proprioceptive feedback. | The four-key interface is an engineering assumption. |

One important control comes from the earlier [one-key study](../results/local-001/README.md). Shuffling the final wiring raised first-attempt Great+ on transfer from 31.6% to 63.9%. These are different measurements from weighted game accuracy. That control weakens the case that the specific anatomical wiring explains the learned skill.

### One pattern, two different actions

In run 5201, the [visual dictionary](../behavior/memory.py) grew during single-note training. Each entry contains 147 current output values and 147 recent averages. The 666 entries were identical in the [four-key](../results/keys-001/5201_codes.npz) and [sequence](../results/sequence-001/5201_codes.npz) archives. A new screen can change the activity vector and the nearest entry without changing stored entries.

During [sequence practice on K](../results/sequence-001/5201_practice_plastic_3.npz), seven commands associated with pattern 50 each earned Great. At each DOWN the [controller](../behavior/core.py) moved the pattern's value for K 70% of the way toward the scalar pulse less effort (0.80 − 0.01). The first such update at 247.825 seconds changed the value from 0.15827 to 0.600481. The seventh brought it to 0.789862. A separate familiarity weight increased from 0.973 to 0.999994. Each switch also learned 147 broad input weights using recent activity and prediction error.

At 1.290 seconds in the unseen song the switch was available in both evaluations, with the same input, pattern and random draw. The press probability is the logistic function of the sum below. These contributions are in log-odds units.

| Contribution for key K | [Before practice](../results/sequence-001/5201_song_inherited_3.npz) | [After practice](../results/sequence-001/5201_song_trained_3.npz) |
|---|---:|---:|
| Fixed bias | −5.29582 | −5.29582 |
| Broad input × remaining unfamiliarity | +0.15639 | +0.00003 |
| Pattern value × 14 | +2.21578 | +11.05807 |
| Familiarity × −5 | −4.86500 | −4.99997 |
| Probability of commanding K in this 5 ms step | 0.0414% | 68.1855% |
| Decision at random draw 0.316804 | Wait | Press |

The trained command produced a DOWN at 1.310 seconds, 5 ms late, earning Perfect. Both evaluations held their respective weights fixed. The large change here came from the pattern value. This single decision illustrates a mechanism, not its average importance over a run. The probabilities were checked against the local dense recordings. The compact logs preserve commands, judgments, weights and seeds.

### What would the next neuron experience?

In the song player, a pattern indexes a learned number that directly affects the probability of commanding a key. It has no intervening mushroom body output spike to measure. In a fly, the same sensory activity can have a different effect because individual connections onto a mushroom body output neuron change strength. The output integrates many inputs. Even a large change at one synapse can leave firing unchanged. [Handler and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012144/) measured opposite changes in the γ4 output response after reversing the order of an odor and dopamine stimulation. Changes in odor tracking accompanied those changes. This is evidence about olfactory conditioning.

We tested two links in that chain separately, without the player's visual dictionary.

* In the [synchronous probe](../results/transmission-001/README.md), presenting identical spikes to MBON05 produced a spike, then silence after forward conditioning, then a spike after reverse conditioning. The effect farther downstream depended on an unresolved neurotransmitter sign.
* In the [moving-note replay](../results/visual-delay-001/README.md), the activity of 40 visual cells differed substantially 200 ms apart. Their accumulated histories already looked very similar to the learning rule. The transmitted signal changed, but shifting the dopamine pulse consistently shifted the peak in zero of 18 conditions. [Watch the change](https://cknisaac.github.io/rhythm-swarm/#watch-delay).

Neither test drives the four keys. Connecting these observations to a learned press requires evidence about the visual firing rates, reinforcement pathway and motor output.

In a living fly, a useful comparison is a Kenyon cell transmitting to a mushroom body output neuron. In olfactory experiments, [Hige et al.](https://pubmed.ncbi.nlm.nih.gov/26637800/) found stimulus-specific weakening after pairing odors with dopamine-neuron activation. [Stahl et al.](https://pubmed.ncbi.nlm.nih.gov/35285796/) measured increases and decreases in acetylcholine release in different compartments. This can change the downstream neuron's response to the same input. Our controller computes a command probability directly. It has no corresponding model of transmitter release or downstream spiking dynamics.

## 2 · What do the milliseconds measure?

```mermaid
flowchart TB
  subgraph S["RUN 5201 · TIMING ERROR"]
    direction TB
    S1["Moving note reaches<br/>the judgment line"]
    S2["Compare its target time<br/>with the recorded press"]
    S3["72 hits<br/>Median absolute<br/>error of 30 ms"]
    S4["140 misses<br/>excluded from<br/>the median"]
    S1 --> S2
    S2 --> S3
    S2 --> S4
  end
  subgraph B["LIVING FLY · RESPONSE DELAY"]
    direction TB
    B1["Visual motion begins<br/>in a flight experiment"]
    B2["Measure the delay<br/>until movement begins"]
    B3["Head response<br/>as fast as<br/>10 ms"]
    B4["Wing steering<br/>after more than<br/>40 ms"]
    B1 --> B2
    B2 --> B3
    B2 --> B4
  end
  classDef fly fill:#ddf4eb,stroke:#167560,color:#103f36
  classDef sim fill:#e5efff,stroke:#365ca6,color:#173b76
  classDef missed fill:#ffebe5,stroke:#b64e34,color:#702b1b
  class B1,B2,B3,B4 fly
  class S1,S2,S3 sim
  class S4 missed
  style B fill:#f7fcfa,stroke:#93c4b0,color:#103f36
  style S fill:#f7faff,stroke:#99b3dc,color:#173b76
```

[Rendered diagram](figures/timing.png)

In [tethered flight](https://pubmed.ncbi.nlm.nih.gov/32873637/), researchers timed responses to visual motion. In the game, a visible note travels toward a line. A player can act **before** the crossing. Of the 72 successful hits, 38 were early and 34 late. The median absolute offset was 30 ms. All 140 misses were excluded from that median. The [20 ms command-to-press delay](../behavior/core.py) was fixed by design. Neither number estimates the player's visual reaction time.

## 3 · Did it learn a rhythm?

In a [seconds-scale conditioning experiment](https://pubmed.ncbi.nlm.nih.gov/33795422/), fly behavior retained periodicity after a repeating stimulus stopped. [Other work](https://pubmed.ncbi.nlm.nih.gov/41605205/) found cue-specific interval representations in Kenyon cells following odors. These findings concern different tasks and timescales.

Our [four-key song](../results/sequence-001/README.md) kept the moving notes visible. The soundtrack was added afterward. The player could time individual taps from ongoing visual motion. We have no evidence from this song that it could continue a beat after visual cues disappeared.

| Player | Untrained | After single notes | After sequence practice | Final hits |
|---|---:|---:|---:|---:|
| 5201 · featured | 11.63% | 19.53% | **28.60%** | 72 / 212 |
| 5202 | 14.32% | 14.68% | 16.07% | 46 / 212 |
| 5203 | 14.36% | 13.65% | 6.98% | 23 / 212 |

Each row compares fixed checkpoints on the same held-out arrangement within that seed. These three simulations use different lane assignments and visual mixtures. The featured player earned first-attempt Great or better on 46 of 212 notes. It never achieved that on both keys of a chord in 28 attempts. All three players together managed it on just one of 84 chords.

For this retrospective check, I reopened the saved song logs with [open_episode](../behavior/keys.py) and [measure](../behavior/key_analysis.py). The [mania override](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Scoring/ManiaScoreProcessor.cs) and [base scoring rules](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game/Rulesets/Scoring/ScoreProcessor.cs) give Perfect, Great, Good, Ok, Meh and Miss weights of 305, 300, 200, 100, 50 and 0. Divide by 305 times the scheduled note count. This differs from the scalar utility used for training. No new training or parameter selection took place.
