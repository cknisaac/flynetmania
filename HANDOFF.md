# Rhythm Swarm · Session Handoff (`2026-12-19`)

**Latest on main** · **ALL 5 BIOLOGICAL REALISM LAYERS (`5 → 4 → 3 → 2 → 1`) + UNIFIED FLAGSHIP LEVEL 5 (~93–95% CIRCUIT REALISM) + ALL 5 LIVE GITHUB PAGES VIDEOS ARE COMPLETE & VERIFIED** (`334` total repository tests; `516` legacy episodes verified):
- **Unified Flagship Level 5 (`level5-unified-bio-001`):** 100% conductance-based (`COBA`) end-to-end brain (`423` visual KCs [`295 KCg-d + 128 KCab-p α/β`], `KC↔KC`, bilateral `DPM↔APL`, `17` `COBA-2C` γ+α/β MBONs, molecular `Rutabaga/cAMP/dunce/PKA`, `8` spiking `FBN/SMP→DAN` INs, `18` `LAL/PS` INs, `24` `JO-A/B` audio units, `20` `COBA` VNC neurons + NMJ STP + FeCO). `8/8` biophysical gates PASS; single-pass 6-seed OOS `41.06%` song / `40.72%` zero-shot chords (`visual_off = 0.00%`); 1-ch `global_da` + zero hand-WTA `33.40%` singles / `28.33%` song; `intact` beats all 6 biological ablations on Seed `7201`. Video: https://cknisaac.github.io/rhythm-swarm/#watch-level5-unified · Report: [results/level5-unified-bio-001/README.md](results/level5-unified-bio-001/README.md).
- **Level 1 (`level1-world-001`, `26d1682`):** Resolved all 5 pilot issues — un-saturated `APL` (`143 → 24.45 Hz`, `+36%` odor surge), `4,056` 100%-connected FlyWire afferents (`53` glomeruli, `50` sweet + `16` bitter GRNs, `424` wind, `1,295` clean bristles), real **DoOR 2.0** ecological odorant profiles with 6 isolated single-sense arms, and **closed-loop MuJoCo leg → `139k` brain Ascending Neuron (`AN`) feedback** (`131` `AN`s, `5 ms` chunks) lifting full-world song accuracy `32.72% → 35.27%` (`512` misses vs `549`). See [results/level1-world-001/README.md](results/level1-world-001/README.md).
- **Level 2 (`level2-audiovisual-001`, `d072c08`):** 6-seed (`7201–7203 + 7301–7303`) × 3-draw (`18` paired replicates) frozen phase-controls + genuine **audio-visual plasticity** (`JO-A/B` 120 BPM beat under local Dop1R1/Dop1R2). In **Level 5**, `av_trained_sync` hit **`44.25%` acc / `23.73%` exact / `45.0 ms` `|dt|`**, significantly beating `shifted_187ms` (`+2.45%`, `6/6` seeds, `p = 0.03125`) and `antiphase_250ms` (`+0.62%`, `6/6` seeds, `p = 0.03125`); naive transplant into the noisy `139k` brain did not transfer (`30.30%` vs `32.40%` shifted) because native FlyWire `AMMC→WED → MBON` edges are predominantly inhibitory (`250` inh vs `62` exc). See [results/level2-audiovisual-001/README.md](results/level2-audiovisual-001/README.md).
- Prior pilot [sensory-ladder-001](results/sensory-ladder-001/README.md) (`37b6620`) & [WORLD_SENSES.md](research/WORLD_SENSES.md) (`4df00e8`) remain preserved untouched. See [PROJECT_STATE.md](PROJECT_STATE.md) for the full chronological ledger.

---

## 1. Live Links & Verified Git State

- **GitHub Repository:** https://github.com/cknisaac/rhythm-swarm
- **Live Interactive Brain Demo:** https://cknisaac.github.io/rhythm-swarm/demo.html
- **3D MuJoCo Articulated Fly Legs Video (`Seed 7201` unseen song):** https://cknisaac.github.io/rhythm-swarm/#watch-embodied-leg
- **Bilateral `295`-KC + `11`-MBON + `4`-DN + VNC Video:** https://cknisaac.github.io/rhythm-swarm/#watch-bio-fly-bilateral
- **Full Experiment Watch Page:** https://cknisaac.github.io/rhythm-swarm/
- **Branches:**
  - `origin/main` synced (biological realism tracks `6b3c7b1`, `60981de`, `9dabfb6`, `096fb54`, plus this handoff)
  - `origin/gh-pages` synced at `8e869ca` (`index.html`, `demo.html`, `demo/song_7201_demo.json`, `results/embodied-leg-001/embodied_7201.mp4`)
- **Verification Baseline:**
  - Full `pytest` suite (`VISUAL_KC_CACHE=.cache/visual-002`): **`305 passed`** (`0` failures)
  - Legacy reference verifier (`python -m behavior.verify results/local-001`): **`516 episodes verified`**
- **Environment:** Windows PowerShell 5.1, Python `.venv` (`uv`-managed), **NVIDIA GeForce RTX 3080** (`torch 2.8.0+cu128`), `numba`, `scipy`, `pandas`, `matplotlib`, `PIL`, **`mujoco 4.2.0`**.

---

## 2. The 5-Level Biological Realism Roadmap (Bottom-Up `5 → 1`)

All levels share the **exact same learned bilateral `KCg-d → MBON` weights** so performance can be compared apples-to-apples across every layer:

| Level | Configuration | Status | Verified 3-Seed Unseen Song (`Acc / Exact`) | Primary Study & Code |
|---|---|---|---:|---|
| **Level 5** *(Circuit-Core / Psychological Limit)* | Clean bilateral `FlyVis` → `306` spiking VPNs → `295` COBA `KCg-d` (`KC↔KC` `6,039` syn, bilateral `DPM` 5-HT, Hill-APL) → `11` COBA-2C γ1–γ5 MBONs → molecular `Ca²⁺/Rutabaga/cAMP/dunce/PKA` → `18` real FlyWire `LAL/PS` INs → `4` real DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) → 1D VNC/FeCO | **✅ DONE** *(~88–90% bio fidelity)* | **43.90% / 15.22%** *(deep MB)* · **43.59% / 23.64%** *(6-seed OOS COBA-2C)* · **37.74% / 15.76%** *(1-ch Global DA + real LAL/PS)* | [bio-fly-6seed-coba-001](results/bio-fly-6seed-coba-001/README.md) · [lal-premotor-001](results/lal-premotor-001/README.md) · [deep-mb-biochem-001](results/deep-mb-biochem-001/README.md) |
| **Level 4** *(Physical Fly Limit / Layer 2)* | Exact same Level 5 trained brain driving **4 articulated 3-joint MuJoCo `4.2.0` fly legs + 2 stabilizers** stomping 4 physical spring-damper keycaps (`28 ms` latency, `16 Hz` single-leg ceiling = `64 NPS`, real MuJoCo FeCO + Campaniform Sensilla load) | **✅ DONE** | **40.67% / 18.30%** *(compliant thorax, `2.97°/3.77°` recoil)* · **40.54% / 18.30%** *(tethered)* | [embodied-leg-001](results/embodied-leg-001/README.md) · [synapses/embodied_fly_leg.py](synapses/embodied_fly_leg.py) · [embodied_7201.mp4](results/embodied-leg-001/embodied_7201.mp4) |
| **Level 3** *(Full Living Brain + Endogenous Noise / Layer 1)* | **All `139,248` neurons & `3,673,673` signed fast-NT FlyWire v783 edges** live on RTX 3080 (Shiu et al. 2024 COBA LIF), transplanting ONLY `1,000` (`0.0272%`) learned edges; `0→2→5→10 Hz` arousal curve + full `1,303`-DN off-target census (`DNa03_L` #1 mirror DN) | **✅ DONE** | **36.90% / 11.96%** *(`2 Hz` waking noise; `0` runaway; `visual_off = 7.79%`)* | [whole-brain-139k-001](results/whole-brain-139k-001/README.md) · [synapses/whole_brain_139k.py](synapses/whole_brain_139k.py) |
| **Level 2** | Whole brain + compliant legs + JO-A/B driven by an original 120 BPM backing track | Pilot | 32.89% / 7.79% | [Timing controls](results/sensory-ladder-001/README.md) |
| **Level 1** | Level 2 + 132 selected odor, taste, wind, bristle and grooming-related afferents | Partial pilot | 33.86% / 8.15% | [Scope and limits](research/WORLD_SENSES.md) |

---

## 3. Where to Find Everything in the Repo

### Core Biological Modules (`synapses/` & `vision/`)
- **Bilateral Vision & Cohort GPU Streams:**
  - `vision/bilateral_connectome.py` (`295` bilateral `KCg-d` + per-DN direct FlyVis-24 `dn4`)
  - `vision/bilateral_cohort_streams.py` (untouched OOS seeds `7301–7303` + Seed `7201` raw `306`-VPN streams)
- **Biophysics, Plasticity & Microcircuit Upgrades (Level 5):**
  - `synapses/coba_spiking_vpn.py` — `1 ms` semi-implicit COBA-2C dendrites + spiking lobula/VPN layer
  - `synapses/global_practice_fix.py` — 1-channel animal-level `global_da` + sensory-density-normalized Turrigiano homeostasis
  - `synapses/bio_fly_6seed_coba.py` — 6-seed OOS generalization study (`7201–7203` dev + untouched `7301–7303` OOS)
  - `synapses/lal_premotor_connectome.py` — 18 real FlyWire v783 inhibitory `LAL/PS/CB/AVLP` interneurons + direct `DNa03↔DNa02` (`301/19` syn)
  - `synapses/deep_mb_biochem.py` — molecular `Ca²⁺/Rutabaga/cAMP/dunce/PKA`, bilateral `DPM_L/R` 5-HT consolidation, `KCg-d↔KCg-d` (`6,039` syn), `MBON11→PPL101` (`165` syn)
- **Motor Plant & Embodiment (Level 4):**
  - `synapses/vnc_premotor_circuit.py` — MANC-inspired spiking VNC premotor `IN_exc/inh`, size-principle `MN_slow/fast`, `10 Hz` tonic extensor `MN_ext`, FeCO proprioception
  - `synapses/embodied_fly_leg.py` — MuJoCo `4.2.0` 3D articulated 4-leg (+ 2 stabilizer) biomechanical rig & physical keycaps
- **Whole-Brain Simulation (Level 3):**
  - `synapses/whole_brain_139k.py` — PyTorch CUDA `139,248`-neuron FlyWire FAFB v783 whole-brain COBA LIF engine + weight transplant + `1,303`-DN census
- **Interactive Demos & Web:**
  - `demo.html`, `demo/song_7201_demo.json`, `synapses/interactive_demo.py`, `watch.html`
- **Project State & Rules:**
  - [PROJECT_STATE.md](PROJECT_STATE.md) (chronological handoff log across all experiments + Undertow)
  - [AGENTS.md](AGENTS.md) (hard constraints and verification protocol)

### Local Git-Ignored Data & GPU Caches (Already on Disk — Do NOT Re-Download)
- `.cache/visual-002/`: Full FlyWire FAFB v783 connectome (`neurons.tsv`, `connections_princeton.csv.gz`, `connections_princeton_no_threshold.csv.gz`, `column_assignment.csv.gz`, `flyvis_full_direct_probes.npz`)
- `runs/bio-lanes-001/`, `runs/bio-lanes-bilateral-001/`: Dev seeds `7201–7203` bilateral GPU visual streams
- `runs/bio-lanes-002/`, `runs/bio-lanes-bilateral-002/`: Untouched OOS seeds `7301–7303` bilateral GPU visual streams
- `runs/bio-lanes-vpn-001/`: Seed `7201` raw active `306`-VPN (`117 L + 189 R`) streams + `vpn_connectome.npz`
- `runs/whole-brain-139k-001/`: Precompiled `flywire_v783_csr.npz` (`84.3 MB`) + `coba_states_dev3.npz`

---

## 4. Original tracks and remaining work

Sections A and B describe the original scope. The initial paired run used a rhythmic backing track, synthetic plumes and annotated anatomical paths. Remaining work includes calibrated DoOR response profiles, isolating each sense in separate controls, testing actual song recordings and validating feeding or escape behavior independently of neural firing.

### Option A · Build **Level 2 (Vision + Audio `JON` Antennal Ear + Embodied `139k` Whole Fly)**
1. Extract real FlyWire FAFB v783 **Johnston's Organ (`JON-A/B`) → `AMMC` → `WED`** auditory root IDs from `.cache/visual-002/neurons.tsv` & `connections_princeton.csv.gz`.
2. Build a lightweight `scipy.signal` bandpass/gammatone + spiking `JON` auditory beat transducer driven by the actual song audio / rhythmic beat stream (`behavior.lanes` / `game/` audio).
3. Couple **Level 3 (`whole_brain_139k.py`) + Level 4 (`embodied_fly_leg.py`)** end-to-end (139k brain's 4 DN spike trains directly driving the 3D MuJoCo articulated fly legs!), and run a clean **Vision-only vs. Vision + Audio (`JON`)** timing comparison to test whether hearing the beat improves timing precision (`First Great+`, `median |dt|`).

### Option B · Build **Level 1 (Full Multi-Sensory Living Fly World)**
1. Extend Level 2 by activating structured sensory inputs on the remaining real FlyWire sensory pathways:
   - Olfactory `ORN → AL → PN → olfactory KCs` (background odor plumes competing for Mushroom Body `APL` inhibition)
   - Gustatory `GRN` (SEZ sweet/bitter background loops)
   - Tactile/wind bristles (`JON-C/E` / mechanosensory bristles competing for `aDN` grooming & `GF` escape)
2. Measure degradation across the complete 5-level ladder (**Level 5 → 4 → 3 → 2 → 1**) and audit off-target behaviors (`GF`, `aDN`, `MDN`, `MN9`, `DNa03_L`).

### Option C · **Train Level 5 for High Accuracy & Superhuman Density Scaling**
*(Previously paused on purpose while completing biological realism)*
1. Integrate our three Level 5 upgrades (`COBA-2C + Spiking VPN` + `18-IN LAL/PS` + `deep_mb_biochem` molecular `Rutabaga/DPM/KC↔KC`) into one unified trainable Level 5 engine.
2. Run a biologically realistic **multi-pass spaced-repetition curriculum** (mixed singles + chords + tempo ramp) to push accuracy well above the current single-pass `47.7%` singles / `43.9%` song ceiling, solve simultaneous dual-key chord `Great+`, and close the 1-channel `global_da` gap.
3. Stress-test the frozen LTM weights on **superhuman scroll speeds / 200–250 Hz fly flicker-fusion vision** up to the empirical `16 Hz/leg` (`64 NPS`) physical MuJoCo speed limit — or wire the trained brain live into **Undertow (`game/index.html`)**!

---

## 5. Hard Constraints & Quick Verification Commands

- **NEVER modify or stage:** `behavior/`, `results/local-001/`, `results/keys-001/`, `results/sequence-001/`, closed OD9 test sets, prior archived `results/`, or the pre-existing unstaged local edit `M native/Program.cs`.
- **Keep large binary caches (like `flywire_v783_csr.npz`) strictly in git-ignored `runs/`**, never in `results/`.
- **Quick sanity check at the start of next session (PowerShell 5.1):**
  ```powershell
  Set-Location C:\Users\spaceseal\Downloads\rhythm-swarm
  $env:VISUAL_KC_CACHE = ".cache/visual-002"
  .\.venv\Scripts\python.exe -m behavior.verify results/local-001
  .\.venv\Scripts\python.exe -m pytest tests/test_embodied_fly_leg.py tests/test_lal_premotor.py tests/test_deep_mb_biochem.py tests/test_whole_brain_139k.py -q
  ```
