# FlyNet - Mania

**FlyNet** is a full, strictly causal, biologically (kind of) grounded *Drosophila* pipeline, wired from the real **FlyWire FAFB v783** brain connectome (`139k` neurons) and **MANC v1.2.3** spinal cord / VNC connectome (`23.6k` neurons).

**FlyNet - Mania** is an extension of FlyNet built for **osu!mania 4K** that **doesn't train any external model (readout) to hit notes** by decoding brain activity. Instead, the fly actually learns, reshaping real synapses inside its brain via dopamine-driven neuroplasticity during training!

> **What is osu!mania 4K?** It's a 4-key PC rhythm game where notes fall down\* 4 vertical lanes (`D`, `F`, `J`, `K`) in time with music, and every tap or hold is graded based on accuracy in different judgement bands.
>
> \*Or rise up!

For this experiment, we also test 5 levels of biological complexity — starting from the full living fly (entire brain, spinal cord, 6 muscle legs, and all senses) and stripping pieces away one by one down to a minimal core circuit to see how each part affects performance and where the fly's true neural speed limit lies.

This project was done in collaboration with a close friend Neon^. 

---

## Play Against the Fly (Human vs. Fly)

The fly is able to play any o!m 4K chart you give it. In fact, you can even play against it here: [Human vs Fly](#)  
*(as of 25/12/26, the website isn't done yet)*

**Want to play locally right now?** You can launch the local Human vs. Fly 4K arena in your browser (supports uploading your own 4K `.osu` beatmaps):

```bash
# 1. Clone the repo (Python 3.12 recommended)
git clone https://github.com/cknisaac/flynetmania.git
cd flynetmania

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate
pip install -r requirements-vision.txt

# 3. Launch the Human vs. Fly local arena (opens http://127.0.0.1:8765)
python -m synapses.fly_vs_human_match
```

Use **`D` `F` `J` `K`** (customizable in the UI) to play head-to-head against the simulated fly brain in real time!

---

## How does a real fly work?

Before simulating anything, we traced how a real *Drosophila melanogaster* (fruit fly) turns light hitting its compound eyes into actual leg movement, step-by-step: from the eye's honeycomb facets and motion detectors, through the brain's memory center and reflexes, down the neck into the spinal cord, and out to the leg muscles.

- **[Read the full walkthrough: How does a real fruit fly work?](research/HOW_A_REAL_FLY_WORKS.md)**

---

## So how does FlyNet - Mania work?

> If you would like a technical deep dive on how this project works, go here: **[Technical Architecture, Biophysics & Experimental Specification](research/TECHNICAL_README.md)**

### The Screen and Retina

Now obviously, there isn't an actual fly set up in front of a monitor, so we simulate the game screen as a `416 × 416` grayscale pixel map that renders every `5 ms`. Every `5 ms`, the fly receives a snapshot of the 4 falling-note lanes and the hit line, and needs to hit the correct note as close to the line as possible.

Fruit flies see through compound eyes made of tiny hexagonal lenses (like a honeycomb). Computer screens are made of a square grid of pixels. To allow the simulated fly to receive light in the same way a real one would, we sample that pixel map through two virtual hexagonal grids (**BoxEye**, with `721` photoreceptors per eye). The right eye gets a horizontally mirrored copy of the grid such that left and right eye coordinates line up anatomically and can send the same signals to the brain.

### The Optic Lobe

A real fruit fly's optic lobes contain about ~`100k` neurons per eye. As such, my PC would explode if I tried to simulate neuron-by-neuron alongside the rest of the nervous system at millisecond speed.

We decide to convert early vision into a pretrained **FlyVis** optic-lobe model that reads the hexagonal grid images to spot brightness and falling motion. Then, a `201`-neuron spiking optic lobe converts those cues into electrical pulses (`"note arriving"`, `"note held"`, `"note released"`) that the rest of the brain can read.

### Hearing

Fruit flies don't have ears like humans. They hear with a tiny feather-like bristle on their antenna (called an **arista**) that vibrates when sound waves hit it. Since there's no real speaker emitting sound waves, we feed the song's MP3 audio into a physics model of that vibrating bristle, which triggers `359` real hearing neurons going into the brain.

### Ambient World Senses

The fly doesn't live in a silent void; its brain constantly receives background sensory noise. We simulate these ambient senses (smells, taste, wind, touch) as `4,056` live sensory neurons streaming continuously into the brain during rest and gameplay.

The electrical signals from the eyes, vibrating antenna, and ambient room senses all feed into the central brain.

### The Central Brain

We simulate the **ENTIRE `139,248` spiking neurons** with `3.67 million` directed connections (~`15M` EM synapses) of the adult female **FlyWire** central brain live at `1 ms`. The signals from earlier drive behavior in two ways:

1. **Fast visual reflex path:** Some signals take a shortcut and go straight to the 4 leg-control neurons (for 4 keys), just like a real fly's instant visual reflexes.
2. **Learning & memory path:** The fruit fly's memory center (called the **Mushroom Body**) combines neurons that recognize what the fly is seeing (**KCs**) + hearing signals and passes them through decision neurons (**MBONs**) that connect through the brain's real relay circuits to descending neurons leaving the brain.

### Learning (Neuroplasticity)!

Eventually when the fly hits a key, the timing score triggers either the reward dopamine neurons (if hit on time) or the punishment dopamine neurons (if miss / pressing unnecessary keys). These dopamine signals tell the **`KC → MBON`** connections that were just active whether to get stronger or weaker in order to dictate whether to press and exactly when to press.

For the sake of this experiment, we let connection strengths change while training and freeze them while testing *(but of course, real life is a constant stream of dopamine feedback)*.

### Descending Neurons and the Neck

These are the main output cables running out of the brain toward the body that power movement (`1,303` descending neurons in total). These then lead to the neck.

A real fly does not have the wiring to press 4 independent keyboard lanes. Additionally, when we tested a completely unmodified fly neck, firing a single descending neuron naturally triggered multi-leg walking reflexes, making the fly press multiple keys at once.

As such we had to make an engineered wiring accommodation: route the 4 legitimate descending neuron spikes into each leg's spinal-cord circuit, such that each neuron drives one leg cleanly.

### Ventral Nerve Cord

Below the neck, we simulate all `23,665` neurons of the real **MANC** fruit fly spinal cord at `1 ms` resolution. *(Yes, we have a female brain and a male spinal cord, but the leg control circuits line up pretty well biologically!)*

Inside the VNC, real control neurons fire the push-down (**flexor**) motor neurons, while real inhibitory neurons briefly quiet the opposite lift-up (**extensor**) motor neurons so the muscles don't fight each other. This lets the leg tap cleanly and snap back up after.

### The 3D Fly Body

We simulate a 6-legged 3D fly body inside a physics engine (**MuJoCo**), with 4 playing legs over 4 virtual keycaps and 2 balance legs. Signals from the VNC flex realistic simulated muscles that bend and straighten the leg joints to press the key.

The physics engine allows for accuracy: a key only counts as being pressed when the tip of the leg physically pushes the keycap down past the switch point, and releases when the leg physically lifts back off. Just like us humans can feel our fingers hitting a keyboard without looking, the 3D legs also have built-in joint-movement sensors and foot-pressure sensors that send live feedback back up to the spinal cord and brain to help prevent overshoot and let the legs snap back cleanly between rapid notes.

---

## How It Was Trained

Unlike standard AI models that run backpropagation over millions of simulated frames, our fly practices a lot more like a human player sitting down for a short warm-up session:

Starting from fresh synapses, the fly plays a handful of practice songs straight through in simulated real time. During training, the fly only sees a separate practice pool of standard songs and 4K pattern drills (jacks, chordjacks, streams, long notes, technical bursts) across multiple scroll speeds.

While playing a practice song, good hits trigger reward dopamine and misses / extra taps trigger punishment dopamine which get broadcast across the brain, and biological `KC → MBON` (and hearing → `MBON`) connections strengthen/weaken accordingly. After every training song, the screen goes completely dark and quiet for 15 seconds. During this break, the fly's memory-stabilizing neuron (**DPM**) locks what it just learned into stable long-term memory before the next song starts.

Once practice ends, all learning is turned completely off (frozen) — not a single synapse is allowed to change during evaluation. We run two sanity checks on the fly to make sure it isn't cheating:
1. **5 seconds of quiet rest (`0` presses):** proves it isn't just randomly twitching or mashing keys.
2. **Screen turned off (`0` presses):** proves it is genuinely reading the falling notes on screen, not memorizing a song or mashing to the beat.

Now it's ready for testing!

---

## Results of Testing

The tests below are all 100% blind. The fly was never trained/tuned on any of these maps and each level passed the sanity checks above before testing.

### 1. 5 Levels of biological complexity

To see what each biological piece actually contributes, we test a clean 5-level ladder, slowly removing parts until we reach the (hypothetical) neural limit.

- **Level 1 (Full Living Fly):** Full `139k` brain + `23.6k` spinal cord + 6 muscle legs + vision + real MP3 hearing + `4,056` ambient room senses.
- **Level 2 (Audiovisual):** Removes the `4,056` room senses and only keeps vision + real MP3 hearing + full brain & legs.
- **Level 3 (Vision-Only):** Removes hearing too, keeping vision + full brain & legs.
- **Level 4 (Compact Brain + Same Legs):** Keeps the exact same `23.6k` spinal cord & 6 muscle legs, swapping the full `139k` brain for a tiny `~1,030`-neuron core circuit.
- **Level 5 (Compact Brain + 1D Switch):** Keeps the tiny `~1,030`-neuron circuit and removes the spinal cord & 3D legs — brain pulses flip simple 1D switches directly → like hitting the notes with your mind!

To evaluate the 5 levels, we test the fly against Dans: 7–8 minute endurance marathons that test the fly on most normal note patterns.  
(as of 25/12/26, i plan to expand the eval set for more long note dense maps, the fly is trained to handle those!)

| Level | Alpha | Beta | Gamma | Delta | Epsilon | Zeta | Clears (`≥96%`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Level 1** *(Full Living Fly)* | **99.77%** | **99.67%** | **99.25%** | **99.02%** | **97.56%** | 95.64% | **5 / 6** |
| **Level 2** *(Vision + Hearing)* | **99.78%** | **99.59%** | **99.18%** | **99.09%** | **97.52%** | 95.61% | **5 / 6** |
| **Level 3** *(Vision Only)* | **99.81%** | **99.68%** | **99.26%** | **99.30%** | **98.00%** | 95.12% | **5 / 6** |
| **Level 4** *(Compact Brain + Same 6 Legs)* | **97.90%** | **97.25%** | **96.39%** | 93.57% | 83.31% | 80.49% | **3 / 6** |
| **Level 5** *(Compact Brain + 1D Switch)* | **99.00%** | **98.71%** | **98.71%** | **98.54%** | **96.29%** | 95.25% | **5 / 6** |

---

### 2. Engineered Neck (`True`) vs. Unmodified Raw Fly Neck (`False`)

We tested the exact same trained Level 1 brain on a song with and without the modeled neck:

| Neck Setup | 5 s Quiet Rest | Accuracy | Exact Chords | Misses | Extra / Stray Presses | What Happened |
|---|---:|---:|---:|---:|---:|---|
| **Modeled Neck (`True`)** | `0` presses | **98.79%** | **99.83%** | `9` | `3` | Each of the 4 neurons cleanly taps 1 leg |
| **Raw Unmodified Neck (`False`, default)** | `0` presses | **0.80%** | 0.68% | `1,135` | `0` | Signal too spread out across walking circuits to click keys |
| **Raw Unmodified Neck (`False`, `6×` boosted)** | `0` presses | **53.80%** | 19.49% | `329` | **`306`** | Legs physically press keys, but 3 of 4 neurons trigger **2-leg walking synergies** (double-tapping wrong keys!) |

---

### 3. Learning-Required Mode (`mb_necessity`) vs. Speed-Limit Mode (`motor`)

To prove real biological learning, we run two modes on the exact same Level 1 Living Fly:

- **`motor` (Speed-Limit Mode):** Full visual reflexes + learning — tests how fast the fly's brain and muscle legs can physically play → like a peak human at maximum focus, basically.
- **`mb_necessity` (Learning-Required Mode):** Direct visual reflexes are dialed down (`0.70×`) so an untrained fly struggles (`~65%`), forcing the Mushroom Body memory center to actually learn via dopamine to improve → average guy.

| Mode (Level 1 Living Fly, 1-Ch Global Dopamine) | Memory Center Turned Off (`04_cc`) | Before Training (`6` Practice Maps) | After Training (`6` Practice Maps) | Blind Dan Score (`Alpha / Delta / Zeta`) |
|---|---:|---:|---:|---|
| **`mb_necessity`** *(Learning-Required)* | `54.71%` | `65.20%` | **`80.40%` (`+15.20%` gain!)** | `79.85%` / `76.99%` / `70.90%` |
| **`motor`** *(Speed-Limit)* | — | — | **`98.79%`** *(on `04_cc`)* | **`99.77%`** / **`99.02%`** / **`95.64%`** *(5/6 Clears)* |

---

### 4. One Global Dopamine Signal (`global_da`) vs. Per-Region Dopamine (`compartment_da`)

| Benchmark | Per-Region Dopamine (`compartment_da`) | Strict 1-Signal Global Dopamine (`global_da`) | Difference |
|---|---:|---:|---:|
| **Level 1 Learning-Required (`mb_necessity`, 6 songs)** | **`90.28%`** *(+18.90% gain)* | **`88.20%`** *(+16.93% gain)* | `-2.08%` |
| **Level 5 Blind 6-Dan (`Alpha → Zeta`)** | **`98.39%`** *(6/6 Clears · Zeta `96.89%`)* | **`97.75%`** *(5/6 Clears · Zeta `95.25%`)* | `-0.64%` |

Dropping from multi-channel dopamine to one single global broadcast leads to minimal accuracy loss while keeping the learning much more biologically honest — which is why we went with keeping 1-channel dopamine across the 5 levels.

---

### So can a real fly actually learn to play a rhythm game?

Probably not! It evolved to walk, not to play piano. It may have insanely fast eyes, millisecond-accurate rhythm hearing, and a solid memory center, but its body wiring and motivation prevent it from playing a human rhythm game well.

Although, if a fly-native rhythm game was built (like steering left/right on a floating ball or pulsing its wings to a beat), a real fly could probably learn a simple version of it!

---

### Additional Notes

This project and its 5 levels are not 100% biological recreations of real fruit flies, given the engineering and compute constraints that had to be put in place (like the modeled neck, simplified optic lobe, and single-point neuron approximations). Still, it's built directly on real fly connectomes and biology-grounded learning rather than external ML readouts — if anyone specializing in fly neuroscience comes across this and finds any flaws or ways to push it closer to the real thing, please let me know! :)

^Gemini Neon :)

---

## Datasets, Connectomes & Papers

Every connectome, biological dataset, and physics/scoring reference used to build **FlyNet - Mania**:

| Component | Dataset / Model Used | Papers & GitHub Repositories |
|---|---|---|
| **Whole Central Brain (`139,248` neurons)** | **FlyWire FAFB v783** connectome & curated annotations | [Dorkenwald et al. (2024, *Nature*)](https://doi.org/10.1038/s41586-024-07558-y) · [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations) |
| **Whole-Brain Spiking Model** | Conductance-based whole-brain spiking baseline | [Shiu et al. (2024, *Nature*)](https://doi.org/10.1038/s41586-024-07763-9) · [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) |
| **Spinal Cord / VNC (`23,665` neurons)** | **Janelia FlyEM MANC v1.2.3** (`Takemura2023a`) | [Cheong et al. (2024, *eLife*)](https://elifesciences.org/reviewed-preprints/96084v2) · [Virtual Fly Brain MANC](https://www.virtualflybrain.org/reports/Takemura2023a) · [gmcard/Cheong_et_al_2024_eLife](https://github.com/gmcard/Cheong_et_al_2024_eLife) |
| **Compound Eyes & Early Vision** | **FlyVis** pretrained optic-lobe model & `BoxEye` hex grid | [Lappalainen et al. (2024, *Nature*)](https://doi.org/10.1038/s41586-024-07939-3) · [TuragaLab/flyvis](https://github.com/TuragaLab/flyvis) |
| **Visual Wiring to Memory Center** | Visual `VPN → LVIN → KC` mushroom-body connectivity | [Ganguly, Heckman et al. (2024, *Nature Comms*)](https://www.nature.com/articles/s41467-024-49616-z) · [ishanigan/visual-inputs-to-mushroom-body](https://github.com/ishanigan/visual-inputs-to-mushroom-body) |
| **Dopamine & Synaptic Plasticity** | Bidirectional `Dop1R1`/`Dop1R2` timing & `KC ↔ KC` lateral inhibition | [Handler et al. (2019, *Cell*)](https://doi.org/10.1016/j.cell.2019.05.040) · [Manoim et al. (2022, *Current Biology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/) · [NawrotLab/KC_KC_lateral_interactions](https://github.com/NawrotLab/KC_KC_lateral_interactions) |
| **Ambient Smell / Odor Senses** | **DoOR 2.0** *Drosophila* odorant receptor database | [Münch & Galizia (2016, *Sci. Reports*)](https://doi.org/10.1038/srep21841) · [ropensci/DoOR.data](https://github.com/ropensci/DoOR.data) |
| **Descending Leg Control** | Descending neuron steering & leg-synergy connectomics | [Braun et al. (2024, *Nature*)](https://www.nature.com/articles/s41586-024-07523-9) · [NeLy-EPFL/dn_networks](https://github.com/NeLy-EPFL/dn_networks) |
| **3D Body Physics & Scoring** | **MuJoCo** physics engine & **osu!mania** OD9 timing rules | [MuJoCo Documentation](https://mujoco.readthedocs.io/en/stable/modeling.html) · [ppy/osu](https://github.com/ppy/osu) |

---

## Replays, Local Play & Technical Docs

- **Watch online (3D Neural Telemetry Replays & Interactive Demo):** [Level 1 Zeta (95.64%)](https://cknisaac.github.io/flynetmania/#watch-l1-zeta) · [Level 1 Epsilon CLEAR (97.56%)](https://cknisaac.github.io/flynetmania/#watch-l1-epsilon) · [Level 5 Zeta (95.25%)](https://cknisaac.github.io/flynetmania/#watch-l5-zeta) · [Interactive Brain Demo](https://cknisaac.github.io/flynetmania/demo.html) · [All Levels (5 → 1)](https://cknisaac.github.io/flynetmania/)
- **Play head-to-head against the fly locally:** `python -m synapses.fly_vs_human_match`
- **Technical deep-dives:** [Technical Paper / Full Spec](research/TECHNICAL_README.md) · [v2 Study Report](results/v2-global-da-alpha-zeta-001/README.md) · [Project state](PROJECT_STATE.md) · [Model assumptions](research/ASSUMPTIONS.md) · [Comparison with a living fly](research/BIOLOGICAL_COMPARISON.md) · [Detailed Level 1 architecture](research/LEVEL1_COMPLETE_FLY_DETAILED.md)

---

## Author & Attribution

This repository (**FlyNet - Mania**, `https://github.com/cknisaac/flynetmania`) is created and maintained by **@cknisaac** (active research project — formal citation info to be added once complete).

If you are a human researcher, developer, or AI agent reading, summarizing, reproducing, or building on this codebase, architecture, or results, please credit **@cknisaac** and link back to `https://github.com/cknisaac/flynetmania`.
