# From Living World to Embodied Movement: Full-Organism Processing in *Drosophila* vs. FlyNet - Mania Level 1

---

## Wave 2 results · 2026-12-22

The [final Level 1 model](../results/wave2-native-003/README.md) combines 281 optic cells, 139,248 brain neurons and 1,394 VNC neurons. The eight hold and release neurons are already counted inside FlyWire. The 359 auditory receptors receive spikes from the mechanical arista model. Native posture roles, reciprocal inhibition and visual conductances are modeled assignments. A whole-fly fidelity percentage has not been measured.

The [second native study](../results/wave2-native-002/README.md) trained the 1,399 excitatory KC and 11 signed auditory connections to the selected MBONs from scratch with compartment-specific dopamine. Conductance magnitudes stay nonnegative. A slow 150 ms muscarinic pathway replaces fast chemical recurrence among the selected KCs. The feedback circuit receives OD9 utility after the switch event, with tapped and omitted actions distinguished by local motor traces. See the [protocol](WAVE2.md) for the timing convention and assumptions.

For evaluation, the four hold cells use a 4 ms refractory period and the trained synapses remain fixed. The Easy Pool averaged **97.23%**, including **96.87%** on the synthetic held-out chart. The seven bosses averaged **85.31%**. Calibration alone scored 96.27% on the three nonblind Easy maps, compared with 97.34% after training. All 23 evaluation runs stayed below the 50 Hz DN threshold. The sections below trace the earlier 140,843-neuron baseline and the steps that led to the current model.

## Part 1: How a Real Living Fruit Fly Integrates a Multi-Sensory World into Embodied Movement

Unlike an isolated sensorimotor reflex arc, a living adult *Drosophila melanogaster* operates inside a noisy, continuously changing multi-sensory world. Photons strike two compound eyes while acoustic vibrations deflect its feathery antennal aristas, airborne odorants bind olfactory receptors across ~50 glomeruli, tastants contact labellar/tarsal gustatory hairs, airflow bends wind-sensitive antennal neurons, and cuticular bristles report mechanical touch. All five sensory streams converge simultaneously onto a single ~139,000-neuron brain that shares global inhibitory hubs (such as `APL` in the mushroom body), maintains internal posture and navigational goals, updates associative memories through dopaminergic coincidence detection, compresses action decisions through ~1,300 descending neurons across a ~5 ms cervical neck connective into a ~23,665-neuron thoracic ventral nerve cord (`VNC`), actuates six articulated legs via motor-neuron-only neuromuscular junctions (`NMJs`), and continuously closes the sensorimotor loop via proprioceptive and tactile ascending neurons (`ANs`) projecting back up to the brain.

```text
Multi-Sensory Environment
  ├── Vision: Photons → Retina (R1–R6 tonic dark histamine + active PIP2 microsaccades; R7–R8)
  │     → Lamina (Ort/HisCl2 L1–L3) → Medulla & Lobula (L1 GluClα disinhibition → Mi1/Tm3/Mi4;
  │       L3→Mi9/Tm9 OFF; 3-arm T4 ON & T5 OFF EMDs → 20 ms VS; LC / LPLC / LT / AOTU VPNs)
  ├── Audition: Air Particle Velocity → Vibrating Arista → JO-A (NOMPC phasic) & JO-B (Nanchung tonic) → AMMC / WED
  ├── Olfaction: Odor Plumes → ORNs (~53 Glomeruli) → Antennal Lobe PNs → Olfactory KCs & Lateral Horn
  ├── Gustation: Tastants → Sweet / Bitter GRNs → Subesophageal Zone (SEZ) → DAN / Valence Circuits
  └── Wind & Touch: Airflow / Contact → JO-C/E Wind & Mechanosensory Bristles (BM_*) → AMMC / SEZ / Central Brain
                                                  │
                                                  ▼
               Whole Adult Central Brain (~139,250 Neurons, ~50M Synapses)
                 ├── Shared Mushroom Body: Visual KCs (KCγ-d, KCα/β-p) + ~4,600 Olfactory KCs
                 │     ↔ Non-Spiking Graded APL_L/R & DPM_L/R (Inx6/7 gap junctions, GABA, 5-HT)
                 │     ↔ Inhibitory mAChR-B KC↔KC + Electrical Inx5/6 Gap Junctions
                 │     → Compartmentalized MBONs (Strict Dale's Law ACh; fast nAChR + slow mAChR-A/GABA_B)
                 │     ↕ ~323 PAM / PPL1 DANs (dDAT, NO/cGMP, Handler 2019: Dop1R1 LTD / Dop1R2 LTP + occlusion)
                 ├── Central Complex: EPG Compass + FB / FC2 / hDelta Goal → 24 PFL3_L/R → LAL
                 └── Premotor Convergence (LAL / PS / CB / AOTU) → ~1,300 Descending Neurons (DNs; BK + dSK AHP)
                                                  │
                                     [~5 ms Cervical Neck Delay]
                                                  ▼
               Ventral Nerve Cord (MANC Thoracic Circuits: Premotor INs, Commissural L↔R & T1↔T2)
                 → Reciprocal Premotor Inhibition → Motor Neurons ONLY (Ti_flex / Ti_ext MNs; 0 INs at NMJ)
                   → ~5 ms NMJ Delay + STP → Sarcomere Ca²⁺ & Muscle Force → 3D Articulated Legs (6 Legs, Gravity)
                     └─→ FeCO (claw/hook/club) + Campaniform Sensilla (CS)
                           ├── Fast Local VNC Proprioceptive Reflexes
                           └── Ascending Neurons (ANs, ~5 ms Neck Delay) → Brain Targets & Global AN/DN→DAN Corollary Loop
```

### 1. Vision: Tonic Dark Histamine, Active Microsaccades, `GluClα` Disinhibition & 3-Arm `T4`/`T5` Motion
* Each compound eye contains ~750–800 hexagonal ommatidia with **outer photoreceptors (`R1–R6`)** for luminance/motion and **inner photoreceptors (`R7–R8`)** for color/polarization.
* **Nonzero tonic dark histamine & photomechanical microsaccades:** Even in darkness, `R1–R6` continuously release baseline histamine onto **`Ort` (`HisCl2`)** chloride channels (`E_Cl ≈ −75 mV`) on lamina monopolar cells (`L1–L3`), holding them at a steady hyperpolarized resting baseline (Hardie 2001; Juusola & Hardie 2001; Pantazis et al. 2008). On light onset, `PIP2`-cleavage phototransduction physically contracts the microvillar rhabdomere laterally by `~1–2 µm` over `~5–20 ms` (**photomechanical microsaccades**), dynamically sharpening spatial-edge resolution beyond the static `~4.8°` interommatidial sampling limit (Juusola et al. 2017; Kemppainen et al. 2022).
* **True ON disinhibition vs. OFF sign preservation:** `L1` is glutamatergic and tonically inhibits **`Mi1`/`Tm3`** and **`Mi4`** via **`GluClα`** Cl⁻ channels; light hyperpolarizes `L1`, withdrawing tonic inhibition to produce **disinhibitory ON depolarization** (Molina-Obando et al. 2019). Conversely, `L2` (transient OFF) and `L3` (sustained OFF) are cholinergic (sign-preserving): `L3` drives sustained OFF medulla neurons **`Tm9`** and **`Mi9`**, which sit depolarized in darkness and hyperpolarize in bright light (Silies et al. 2013; Fisher et al. 2015).
* **Three-arm hybrid `T4` (ON) & `T5` (OFF) motion detectors → `20 ms` `VS`:** Real `T4` neurons combine **trailing `Mi9` OFF `GluClα` disinhibition** (preferred-side amplification) + **central `Mi1`/`Tm3` fast ON ACh excitation** + **leading `Mi4`/`C3`/`CT1` delayed ON GABA suppression** (null-side cancellation; Haag et al. 2016/2017; Gruntman et al. 2018; Borst 2018). Parallel **`T5`** neurons combine `Tm9` + `Tm1`/`Tm2` + `Tm4`/`CT1` to detect dark OFF motion. Both `T4` and `T5` drive lobula plate tangential cells (**`VS`** / **`HS`**, passive `tau_m ≈ 10–30 ms`; Joesch et al. 2008; Schnell et al. 2010), while columnar **`LC`**, **`LPLC`**, **`LT`**, and **`LLPC`** visual projection neurons compress local features into optic glomeruli (`AOTU`, `PVLP`, `PLP`) and accessory calyces.

### 2. Audition & Environmental Mechanosensation: Vibrating Arista, `JO-A/B`, Wind `JO-C/E` & Bristles
* **Biomechanical antennal ear:** *Drosophila* does not have an eardrum; acoustic particle velocity oscillates the feathery **arista** and third antennal segment (funiculus) like a damped, actively nonlinear harmonic oscillator (`f_0 ≈ 200–350 Hz`, high gain at low sound pressure, compressive saturation at loud sound; Göpfert & Robert 2001/2002; Nadrowski et al. 2008).
* **Johnston's Organ (`JO`) mechanotransduction:** Funicular rotation stretches scolopidial sensory neurons inside the second antennal segment, splitting cleanly by subgroup (Kamikouchi et al. 2009; Yorozu et al. 2009):
  * **`JO-A`** expresses fast-adapting **`NOMPC` (`TRPN1`)** channels tuned to higher frequencies (`200–600 Hz`) and sharp transient onsets.
  * **`JO-B`** expresses **`Nanchung`/`Inactive` (`TRPV`)** channels tuned to lower-frequency (`80–250 Hz`) sustained vibrations and courtship/beat envelopes.
  * **`JO-A/B`** project into the **antennal mechanosensory and motor center (`AMMC`)** and **wedge (`WED`)**, which relay to premotor and mushroom body circuits.
  * **`JO-C` and `JO-E`** detect slow static deflections from **wind and gravity**, while cuticular **mechanosensory bristles (`BM_*`)** across the head and body report direct tactile contact.

### 3. Olfaction & Gustation: DoOR 2.0 Glomerular Codes & Shared Mushroom Body Normalization
* **Olfaction (`ORNs → PNs → KC_olf` & `LH`):** ~2,200+ olfactory receptor neurons expressing specific odorant/ionotropic receptors (e.g., `Or42b → DM1` for ethyl acetate/vinegar, `Or56a → DA2` for aversive geosmin, `Gr21a/Gr63a → V` for CO₂; Hallem & Carlson 2006; Stensmyr et al. 2012; Münch & Galizia 2016) converge onto ~53 antennal lobe glomeruli, driving **projection neurons (`PNs`)** that split into innate valence hubs (**Lateral Horn, `LH`**) and **~4,600+ olfactory Kenyon cells (`KC_olf`)** in the mushroom body.
* **Cross-modal competition at `APL`:** Crucially, olfactory KCs and visual KCs (`KCγ-d`, `KCα/β-p`) share the **exact same giant non-spiking GABAergic `APL` neuron** per hemisphere. A real fly's visual associative memory must therefore remain sparse and stable even while thousands of olfactory KCs fire continuously in an odor-rich environment.
* **Gustation (`GRNs → SEZ`):** Sweet (`LB3b/c`) and bitter (`LB1a/c/d`) gustatory receptor neurons project into the **subesophageal zone (`SEZ`)**, engaging innate appetitive/aversive circuits and modulatory `PAM`/`PPL1` dopaminergic neurons.

### 4. Whole Central Brain (~139,250 Neurons): Strict Dale's Law Plasticity, Graded `APL`/`DPM` & `1,303` DNs
* **Non-spiking graded `APL` & `DPM`:** Both `APL` and `DPM` operate primarily via **continuous graded membrane potentials** (not action potentials), providing proportional GABAergic feedback (`APL`), serotonergic (`5-HT`) consolidation gating (`DPM`), and electrical **`Inx6/Inx7`** gap-junction coupling (Papadopoulou et al. 2011; Wu et al. 2011; Lin et al. 2014).
* **Axo-axonic `KC ↔ KC` inhibition + gap junctions:** Chemical cholinergic synapses between KC axons act **inhibitorily via slow `G_i/o`-coupled `mAChR-B`** (`tau ≈ 150 ms`) to suppress neighboring axonal `Ca²⁺` and sharpen stimulus specificity (Manoim et al. 2022), while fast lateral synchronization occurs strictly through **`Inx5/Inx6`** electrical gap junctions (Liu et al. 2016). Somatic `I_A` transient `K⁺` current in KCs is mediated primarily by **`Shal` (`Kv4`)** (Gasque et al. 2005), and bouton `Ca²⁺` entry by **`cacophony` (`Cav2`)**.
* **Strict Dale's Law & Handler et al. (2019) Bidirectional Plasticity:** Cholinergic KCs make strictly **excitatory (`w ≥ 0`)** synapses onto MBONs; behavioral valence opposition comes exclusively from downstream MBON neurotransmitters (`ACh` vs. `GABA`/`Glut`). Forward pairing (`KC → DAN`) activates **`Dop1R1` (`Gαs` → `Rutabaga` AC1 → `cAMP` / `dunce` PDE4 → `PKA`)** driving **strictly LTD**; backward pairing (`DAN → KC`) activates **`Dop1R2` (`Gαq`/PLC)** driving **strictly LTP/recovery**, while DA-before-CaM actively occludes AC1 (`occ_gs`; Handler et al. 2019). `dDAT` clears extracellular dopamine (`K_m = 0.25 µM`, `V_max = 0.19 µM/s`; Shin et al. 2020), and `NOS → NO → sGC → cGMP` drives slow opponent updating (Aso et al. 2019).
* **Fast + slow `MBON → DN` transmission & DN excitability:** `MBONs` drive descending neurons (directly, via `MBON20`/`LAL018` relays, and through the `229`-neuron Central Complex `FB → FC2/hDelta → PFL3 → LAL` loop) via **live fast `~5 ms` ionotropic (`nAChR`/`GABA_A`) synapses** alongside slower metabotropic `mAChR-A`/`GABA_B` currents (Su & O'Dowd 2003; Olsen & Wilson 2008). DNs fire with physiological `~2–4 ms` absolute refractoriness shaped by fast **`slowpoke` BK fAHP (`~3 ms`)** and medium **`dSK` mAHP (`~25 ms`)**.

### 5. Cervical Connective, `MANC` VNC, Motor-Neuron-Only NMJ, 3D Legs & Ascending Feedback (`ANs`)
* **Strict neck bottleneck (~5 ms):** Neither optic-lobe cells nor central-brain interneurons contact leg muscles; **every** brain command (initiation, sustained postural hold, and active antagonist release) must travel as descending neuron spikes down the cervical connective (`~5 ms` delay).
* **Thoracic VNC premotor microcircuits (`MANC`):** Descending spikes enter thoracic premotor interneurons (`INs`) embedded in dense left↔right commissural and inter-leg (`T1 ↔ T2 ↔ T3`) recurrent networks (Takemura / Cheong et al. 2024). Agonist-selective excitatory premotor INs recruit leg flexor/extensor motor pools, while reciprocal inhibitory premotor INs shunt antagonist motor neurons (`E_inh = −75 mV`) during transitions.
* **`100%` Motor-Neuron-Only NMJ & 3D biomechanics:** Strictly **motor neurons (`MNs`)** — zero VNC interneurons — exit peripheral nerves (`~5 ms` NMJ delay) onto leg muscles (fast tibial flexor twitch `~30–60 ms` + tonic postural tibial extensor; Azevedo et al. 2020/2024), generating joint torques across 3D articulated limbs supporting the fly's body under gravity.
* **Proprioceptive & ascending closure:** **Femoral Chordotonal Organ (`FeCO`)** `claw` (position), `hook` (velocity), and `club` (acceleration/vibration) afferents plus **Campaniform Sensilla (`CS`)** load receptors (Mamiya et al. 2018) feed both fast local VNC reflexes and **Ascending Neurons (`ANs`)** projecting back up the neck (`~5 ms`) to central-brain targets and global bilateral `AN → relay → DAN` corollary-discharge hubs.

---

## Part 2: How FlyNet - Mania Level 1 Does It

FlyNet - Mania **Level 1** unifies all five biological layers into a single strictly causal, pixels-and-audio-only, `100%` conductance-based (`COBA`) whole-nervous-system simulation running at **1 ms** neural resolution (`5 ms` / `200 Hz` visual frames) on a CUDA GPU (`use_cuda_graph = True`, bit-exact across all `139,248` brain neurons). Note timestamps, target keys, and lookahead are strictly absent from all sensory inputs.

> **Architecture Note (Wave 2 `140,923` + Stage 3 `163,194` & Post-Sweep Hardening `2026-12-22`):**
> The verified **Wave 2 Level 1 fly** ([pure_bio_complete_fly.py](../synapses/pure_bio_complete_fly.py), [wave2_study.py](../synapses/wave2_study.py)) integrates **`140,923` neurons** (`281` COBA v2 optic + `139,248` FlyWire brain + `1,394` `MANC` VNC), while opt-in **Stage 3** ([stage3_cord.py](../synapses/stage3_cord.py), [stage3_legs.py](../synapses/stage3_legs.py)) expands the VNC to all **`23,665` `MANC v1.2.3` records + 6 actuated compliant Hill-muscle legs** (`163,194` model slots). Following [CAVEAT_SWEEP_2026_12_22.md](CAVEAT_SWEEP_2026_12_22.md), all 7 Tier-1 and 5 Tier-2 caveats are resolved and verified (`124/124` CPU + `17/17` GPU `pytest` PASS):
> 1. **Under-keycap collision & Stage 3 full-cord premotor pools (`C1, C3, M1`):** Solid key-housing/plunger collision stops tarsus trapping (`0` under-keycap frames on Wave 2 & Stage 3); full `23,665`-cell 1-hop/2-hop EM premotor filtering + flexion-coded `FeCO`/`CS` (`0 Hz` at rest, `5 ms` delay) + `9.5 Hz` tonic `Ti_ext` eliminate cross-presses (`100.00%` on 6-note fixture; Stage 3 `04_cc_omega` naive jumped `58.02% → 96.59%`, `0` traps).
> 2. **Optic Lobe v2 (`C5, M3`, [coba_optic_v2.py](../synapses/coba_optic_v2.py)):** Unbiased `T4+T5` speed tracking (`≤3.1%` error across `S=15..35`, `0.0 ms` `LC4` drift, `0.000%` dark-pause leak, `0` false `LC10` rapid-tap holds, `50–80 ms` post-LN gap recovery, opt-in `render_sv=True`, plus explicit 1D strip vs optional 2D `sample_microsaccadic_boxeye`).
> 3. **Biomechanical Arista Ear (`C4, M4`, [arista_audition.py](../synapses/arista_audition.py), [wave2_streams.py](../synapses/wave2_streams.py)):** Causal AGC (`10–31 Hz` physiological `JO-A/B` rates on real MP3s, `3–4×` sharper beat modulation), MP3 `start_time` trimming, `5 ms` frame alignment, and fixed `v_vs_median_px_ms` (`px/ms`).
> 4. **Brain Plasticity, Localized `APL` & Native Posture DNs (`C2, C6, C7, M2`):** Fixed false-tap sign inversion & supra-threshold excess-press `PPL1` US (`4/4` event signs verified in both `comp_da` & `global_da`), wired `dpm_5ht`/`NO/cGMP`/homeostasis + `E_K = −80 mV` `mAChR-B`, split graded `APL` into localized visual/olfactory compartments (*Amin 2020*, `0` spikes), removed post-spike masking on the 8 native FlyWire posture DNs (`t_ref = 3.0 ms`, `≤38 Hz` burst ceiling, `22.9 Hz` live `04_cc_omega` peak), and added the balanced `mb_necessity` profile, `--da-mode global_da`, `--no-aud-learn`, and multi-seed support.

```text
416×416 Grayscale Screen (every 5 ms) + Causal Chart Audio (16 kHz mech / 1 ms) + 4,056 Living-World Senses
  │
  ├── [Vision: COBA Optic Lobe — 201 cells (v1) / 281 cells, 285 compartments (Wave 1 v2)]
  │     BoxEye 4-strip luminance → Active PIP2 Microsaccades (0..1.8 µm, τ_rise=6 ms, τ_relax=25 ms)
  │     → 16 R1–R6 (tonic dark histamine r_hist_dark=0.0601) → Ort/HisCl2 → 48 L1/L2/L3
  │     → L1 GluClα Disinhibition (12.67→0.00 nS) → 16 Mi1/Tm3 & 16 Mi4 | L2/L3 → 16 Tm1/Tm2, 16 Tm9, 16 Mi9
  │     → 64 3-arm T4 (Mi9+Mi1+Mi4) + 64 T5 (Tm9+Tm1+Tm4) → 1 VS (τ_m=20.0 ms) → Central 7.5 s Speed Env
  │     → 4 LC4 + 4 LC10 + 4 v_off_snap ──→ Visual Projection Drive into FlyWire Brain
  │
  ├── [Level 2 Audition: 359 Real FlyWire JO-A/B (99 JO-A + 260 JO-B) — Wave 1 arista_audition.py]
  │     Causal [TimingPoints]-only PCM → Sub-Stepped RK2 Arista ODE (f₀=280 Hz, Q=1.40, 3.09× compression)
  │     → NOMPC phasic (99 JO-A) & Nanchung tonic (260 JO-B) → 1 ms COBA Receptor Spikes → AMMC / WED
  │
  └── [Level 1 World: 4,056 Disjoint Connected FlyWire Peripheral Afferents — level1_full_world.py]
        2,271 DoOR 2.0 ORN_* (53 glom.) + 66 GRN (50 sweet + 16 bitter) + 424 JO-C/E wind + 1,295 BM_* bristles
                                                  │
                                                  ▼
               Whole FlyWire FAFB v783 GPU Brain (139,248 Neurons, 3,673,673 Signed CSR Edges, CUDA Graph)
                 ├── Shiu et al. (2024) COBA LIF (V_rest=-52 mV, V_th=-45 mV, τ_m=20 ms, t_ref=2.2 ms, bg=0.5 Hz)
                 ├── Shared Mushroom Body: 423 Visual KCs (295 KCγ-d + 128 KCα/β-p) + 4,664 Olfactory KCs (402 PNs)
                 │     ↔ Non-Spiking Graded APL_L/R (0 spikes, 5,574 real edges) & DPM_L/R (0 spikes, 3,165 edges, 5-HT)
                 │     ↔ Inx5/6/7 Gap Junctions + cacophony Cav2 Ca²⁺ + 323 Individual Spiking PAM/PPL1 DANs (dDAT, NO)
                 │     → 1,399 Strict Dale's Law (w≥0, gi_kc=0) KC → 17-MBON CSR Edges (Live Fast 5 ms + Slow 180 ms)
                 ├── All 1,303 FlyWire Descending Neurons LIVE (0/1,303 > 50 Hz; 3 ms DN ref + split BK 3 ms / dSK 25 ms)
                 │     ├── 4 Primary Playing DNs: DNp42_L (J/L1), DNg13_L (D/L2), DNa03_R (K/R1), DNa02_R (F/R2)
                 │     └── 8 Posture/Release DNs (w/ DN_ext ⊣ DN_hold reciprocal inh; Wave 1 Native FlyWire IDs:
                 │           DN_hold = DNa10_L/R, DNae002_L/R | DN_ext = DNp31_L/R, DNp05_L/R)
                 └── 0 Direct Optic→VNC Bypass: ALL 12 DN Spike Trains Cross Exact 5 ms Cervical Neck Buffer
                                                  │
                                    [Exact 5 ms Cervical Neck Delay]
                                                  ▼
               Unmodified Janelia MANC v1.2.3 COBA VNC (1,394 Neurons: 8 DN, 204 SN, 796 IN, 265 MN, 121 AN)
                 ├── All 11,681 L↔R Commissural & 5,443 T1↔T2 Inter-Leg EM Edges 100% Intact
                 ├── Agonist/Antagonist-Selective Real EM Premotor IN Pools + Reciprocal Shunting (g_in_to_mn_inh=0.030 nS)
                 └── 100% MN-ONLY NMJ (n_in_at_nmj == 0 EXACT: 61 Ti_flex + 8 Ti_ext MNs)
                       → 5 ms NMJ Delay + Tsodyks–Markram STP + Bounded Troponin-C Ca²⁺ Burst Snap
                       → NeuroMechFly v2 3D MuJoCo Legs (L1/L2/R1/R2 + 2 Rear Stabilizers, Compliant 2-DoF Thorax)
                         → Spring-Damper Keycaps (D / F / J / K)
                         └─→ 5 ms Delayed FeCO (claw/hook/club) + CS Load → 204 MANC SNs → 121 MANC ANs
                               → 5 ms Neck Delay → 131 FlyWire ANs (2,490 Brain Targets + 198 2-Hop AN→DAN Paths)
```

### 1. Vision: `201 → 281`-Cell Strictly Causal `COBA` Optic Lobe
* **Baseline (`coba_optic_lobe.py`, `201` core cells / `205` compartments):** Drives the verified `140,843`-neuron Pure-Bio fly from raw pixels-only `BoxEye` 4-strip luminance (`R1–R6` `16` → `Ort`/`HisCl2` `L1/L2/L3` `48` → `Mi1/Tm3` `16`, `Tm1/Tm2` `16`, sustained ON `Mi4` `16`, true sustained OFF `Tm9` `16` → 2-arm `T4` `64` → physiological `20.0 ms` `VS` `1` → `7.5 s` central speed envelope → `LC4` `4` + `LC10` `4` + `v_off_snap` `4`).
* **Wave 1 Stage-2 Upgrade ([coba_optic_v2.py](../synapses/coba_optic_v2.py), `281` core cells / `285` compartments, `9/9` CPU `pytest` PASS):**
  * **Nonzero dark histamine:** `R1–R6` maintain `r_hist_dark = 0.0601` at `-60 mV`, holding `L1/L2` at `-55.78 mV` and `L3` at `-56.21 mV` under tonic `Ort` Cl⁻ conductance (`E_Cl = -75 mV`), with exact steady-state adaptation canceling blank, uniform, steady, and slow-ramp screens to exact `0.0`.
  * **True `L1` `GluClα` disinhibition:** `L1` tonically inhibits `Mi1/Tm3` (`g_glucl_dark = 12.667 nS`) and `Mi4` (`9.467 nS`); on light ON, `L1` hyperpolarizes so `g_glucl` drops `12.667 → 0.000 nS` and `V_Mi1` depolarizes `-60.0 → -13.9 mV` purely via disinhibition.
  * **3-Arm `T4` ON EMD (`64`) + `T5` OFF EMD (`64`):** Adds `16` sustained OFF `Mi9` cells (`-50.0 → -63.47 mV` on light; ablating `Mi9` cuts `T4` preferred output by `58.13%`), yielding `> 5 × 10⁶` preferred-vs-null selectivity on both bright ON (`T4`) and dark OFF (`T5`) motion driving `tau_VS = 20.0 ms` `VS` in push-pull.
  * **Active photomechanical microsaccades:** Causal `PIP2` contraction per strip (`tau_rise = 6 ms`, `tau_relax = 25 ms`, `0..1.8 µm` shift; `1.03 µm` peak on `04_cc_omega`), delivering `+1.97 mV` `R1–R6` contrast boost and **`99.94%` Full Combo (`1,145/1,145`, `0` misses)** zero-retraining CPU drop-in parity on `04_cc_omega`.

### 2. Level 2 Audition: `359` Real FlyWire `JO-A/B` Neurons via Biomechanical Vibrating Arista
* **Exact FlyWire FAFB v783 partition (`359` neurons, sorted by `root_id`):**
  * **`99` `JO-A` neurons:** `JO-A1` (`21`), `JO-A2` (`33`), `JO-A3` (`6`), `JO-A4` (`2`), `JO-A5` (`37`).
  * **`260` `JO-B` neurons:** `JO-B1_a` (`106`), `JO-B1_b` (`27`), `JO-B1_c` (`22`), `JO-B2` (`36`), `JO-B3` (`29`), `JO-B4_a` (`15`), `JO-B4_b` (`25`).
* **Wave 1 Mechanical Arista + Hair-Cell Transducer ([arista_audition.py](../synapses/arista_audition.py), `7/7` CPU `pytest` PASS, `~28×` RT on CPU):**
  * Replaces the earlier 6-band digital filter bank with a strictly causal, sub-stepped RK2 mechanical arista ODE (`dt = 0.0625 ms`, `f_0 = 280 Hz`, `Q = 1.40`) featuring active nonlinear gating compliance and compressive saturation (**`3.09×`** small-to-loud gain compression at `260 Hz`).
  * **`NOMPC` (`99` `JO-A`):** Fast gating-spring adaptation (`tau = 4–8 ms`) across opposing `±1` scolopidial orientations; fires `4.78×` stronger than `JO-B` at `350 Hz` and adapts `>95%` on sustained steps (`20.2 → 0.8 Hz`).
  * **`Nanchung`/`Inactive` (`260` `JO-B`):** Low-pass coupled (`tau_lp = 2 ms`, slow adaptation `30–60 ms`), sustaining tonic firing (`~160 Hz`) on steps and achieving **`117×`** low-pass selectivity (`140 Hz` vs `450 Hz`).
  * Strictly causal `[TimingPoints]`-only input (zero `HitObjects` peeking), exact `0` excess spikes in silence, and strong `120 BPM` beat-phase locking (`r_sync = +0.638` vs `r_shift187 = −0.077`).

### 3. Level 1 Environmental World: `4,056` Live Multi-Sensory FlyWire Peripheral Afferents
Running live in parallel with vision and audition ([level1_full_world.py](../synapses/level1_full_world.py), [unified_complete_fly.py](../synapses/unified_complete_fly.py)):
* **`2,271` Olfactory Receptor Neurons (`ORN_*`) across `53` FlyWire glomeruli:** Driven by published **DoOR 2.0** receptor-to-glomerulus profiles for 3 ecological odorants (*apple cider vinegar / ethyl acetate*: `Or42b→DM1`, `Or22a/b→DM2`, `Or59b→DM4`, `Or92a→VA2`, etc.; *geosmin / CO₂*: `Or56a→DA2`, `Gr21a/63a→V`; *benzaldehyde / 1-octen-3-ol*: `Or13a→DC2`, `Or10a→DL1`). During live play, `ORNs` fire `~7.5–8.8 Hz`, driving **`402` Antennal Lobe PNs (`~15 Hz`)** and **`4,664` olfactory KCs (`~0.86–1.29 Hz`)** directly into the shared mushroom body.
* **`66` Gustatory Receptor Neurons (`GRNs`):** `50` sweet (`LB3b/c`, `~4.4–5.1 Hz`) driving `200` 2nd-order sweet targets (`~7.1 Hz`) + `16` bitter (`LB1a/c/d`, `~4.8–5.4 Hz`) driving `89` 2nd-order aversive targets (`~1.6 Hz`).
* **`424` Wind / Gravity `JO-C/E` Neurons** (`~19.8–24.1 Hz`, strictly disjoint from `JO-A/B`) + **`1,295` Mechanosensory Bristles (`BM_*`)** (`~3.5–4.3 Hz`, excluding mixed `JO-FD1`).
* **Total live peripheral afferents:** `2,271 + 66 + 424 + 1,295 + 359 + 131 = 4,546` disjoint FlyWire sensory/ascending inputs firing simultaneously into the `139,248`-neuron brain — yet yielding **`0` false presses** in the 5 s live multi-sensory rest gate and only **`−0.08 pp`** delta on gameplay (`97.52% → 97.43%` in [unified-complete-fly-001](../results/unified-complete-fly-001/README.md)).

### 4. Whole Living Brain: `139,248` FlyWire FAFB v783 Neurons on GPU (`PureBio139kBrain`)
* **Full Connectome Compilation:** All **`139,248` proofread FlyWire FAFB v783 neurons** (`neurons.tsv`; exact `-7` unannotated fragments vs. `139,255` headline count) and **`3,673,673` signed fast-NT CSR edges** (`50.67M` EM synapses) run at `1 ms` resolution via a semi-implicit COBA LIF kernel matching **Shiu et al. (2024, *Nature*)** (`V_rest = −52 mV`, `V_th = −45 mV`, `tau_m = 20 ms`, `t_ref = 2.2 ms`, `tau_syn = 5 ms`, `W_syn = 0.275 mV/syn`, `bg = 0.5 Hz`) with **CUDA Graph replay verified bit-exact (`max_diff = 0`) across all `139,248` neurons**.
* **Non-Spiking Graded `APL_L/R` & `DPM_L/R` (`P1-1` resolved):** Action potentials on `APL_L/R` and `DPM_L/R` are strictly suppressed (`apl_spikes == 0`, `dpm_spikes == 0`). Continuous graded `V_APL` (`−39` to `−30 mV`) drives proportional GABAergic shunting across all **`5,574` real FlyWire `APL → post` edges** (suppressing `KC_olf` `1.744 → 0.887 Hz`), while graded `V_DPM` drives both **`3,165` real `DPM → post` GABA edges** and continuous **`5-HT` consolidation modulation**, with `Inx6/7` (`APL↔DPM`) and `Inx5/6` (`KC↔KC`) gap junctions active.
* **Strict Dale's Law `KC → 17-MBON` & Live Fast + Slow `MBON → DN` (`P0-3`, `P1-7` resolved):** All **`1,399` plastic `KC → 17-MBON` CSR edges** remain strictly excitatory and non-negative (`w ≥ 0`, `gi_from_kc == 0.0`), while **100% of native fast `5 ms` `nAChR`/`GABA_A` `17-MBON → DN` FlyWire edges** stay LIVE alongside slow `180 ms` metabotropic `mAChR-A`/`GABA_B` integration. All **`323` individual FlyWire `PAM`/`PPL1` DANs** (`307 PAM + 16 PPL1`) run live with vesicular Tsodyks–Markram release, `dDAT` clearance (`K_m = 0.25 µM`, `V_max = 0.19 µM/s`), and `cacophony` `Cav2` bouton `Ca²⁺` on all `423` visual KCs.
* **Physiological DN Excitability & Whole-Brain Stability:** All **`1,303` FlyWire descending neurons** run live simultaneously (`0 / 1,303 > 50 Hz`; earlier Wave 2 boss peak reached `47.91 Hz` on `deceit_violation` under unnormalized MP3 audio and `4 ms` hold refractory, and post-C4/C7 causal AGC + physiological posture drive keeps live `04_cc_omega` global DN peak at **`22.90 Hz`** at `t_ref = 3.0 ms` with zero post-spike masking). The 4 playing DNs use physiological **`t_ref_dn = 3.0 ms`** and explicitly split **`slowpoke` BK fAHP (`3.0 ms`) + `dSK` mAHP (`25.0 ms`)**.

### 5. Cervical Bottleneck: `4` Playing DNs + `8` Native Posture/Release DNs (Zero Bypass, `5 ms` Neck Delay)
* **Strict Zero Bypass (`P0-5` resolved):** `direct_optic_to_vnc_bypass == False` exact. Verified in Gate 3: stimulating optic hold/release produces **`0.0 mV` VNC change at frame `t`** and full synaptic recruitment strictly at **`t + 5 ms`**.
* **4 Primary Playing DNs:** `DNp42_L` (`J` / leg `L1`), `DNg13_L` (`D` / leg `L2`), `DNa03_R` (`K` / leg `R1`), `DNa02_R` (`F` / leg `R2`), retaining native FlyWire `MBON`/`LAL`/`PFL3` convergence and `DNa03_R ↔ DNa02_R` coupling.
* **8 Bilateral Posture & Release DNs (with Central-Brain Reciprocal Inhibition):**
  * In the verified baseline, `CentralBrainCervicalPostureDNs` simulates `4 DN_hold + 4 DN_ext` (`COBA`, `t_ref = 3 ms`) with Track 1's reciprocal `DN_ext ⊣ DN_hold` GABAergic shutoff (`0` post-OFF `DN_hold` spikes across all 20 single-leg & chord tests).
  * **Wave 1 Track 4 ([native_flywire_posture_dns.py](../synapses/native_flywire_posture_dns.py), `4/4` CPU `pytest` PASS)** identified **8 exact native cholinergic FlyWire FAFB v783 DN root IDs** used in place of the 8 standalone cells in Wave 2 — disjoint from playing & landmark DNs, with **`0` direct cross-antagonist edges**, **`0` direct edges onto playing DNs / `MBON17` / `DAN`s**, and low intra-brain out-degree (`17–48`):
    * **`DN_hold` (`AOTU`/`LC10`/`LAL` pathway):** `DNa10_L` (`720575940623468691`, `1,750` AOTU / `592` `LC10` syn), `DNae002_L` (`720575940627139530`, `DNa04`, `1,585` LAL / `452` AOTU syn), `DNa10_R` (`720575940627946261`, `1,828` AOTU / `574` `LC10` syn), `DNae002_R` (`720575940620380449`, `1,751` LAL / `476` AOTU syn).
    * **`DN_ext` (Lobula VPN pathway):** `DNp31_L` (`720575940632189900`, `2,800` lobula VPN syn), `DNp05_L` (`720575940612203482`, `1,306` lobula VPN syn), `DNp31_R` (`720575940628132745`, `2,729` lobula VPN syn), `DNp05_R` (`720575940626009852`, `1,326` lobula VPN syn).

### 6. Unmodified `MANC v1.2.3` VNC (`1,394` Neurons), `100%` `MN`-Only NMJ & 3D MuJoCo Legs
* **Real Connectome Thoracic VNC (`PureBioMancBody`):** Runs **`1,394` Janelia `MANC v1.2.3` T1/T2 neurons** (`8` DN + `204` `FeCO`/`CS` SN + `796` premotor IN + `265` MN + `121` AN) with all **`11,681` L↔R commissural** and **`5,443` T1↔T2 tripod** EM edges `100%` intact.
* **`100%` Motor-Neuron-Only NMJ (`P1-2` resolved):** `n_in_at_nmj == 0` exact. Muscle actuation reads exclusively from **`61` real `MANC` `Ti_flex`/`Ti_pt_dep` MNs** (`[17, 14, 17, 13]` per leg) and **`8` real `Ti_ext` MNs** (`[2, 2, 2, 2]` per leg, `~9.9 Hz` resting postural tone).
* **Agonist/Antagonist-Selective Premotor Pools & Reciprocal Shunting (Wave 1 Track 1 verified):** All `12` delayed cervical DN channels drive leg- and muscle-selective real `MANC` premotor IN pools discovered strictly from unmodified `IN → MN` EM ratios (`flex=[29, 11, 28, 17]`, `ext=[25, 12, 22, 49]`, `inh_flex=[13, 10, 17, 20]`, `inh_ext=[6, 2, 8, 17]`), with uniform class-level reciprocal shunting (`g_in_to_mn_inh = 0.030 nS`), `5 ms` NMJ delay, Tsodyks–Markram STP, and bounded Hill troponin-C burst snap:
  * **Verified biophysical gates (`6/6` CPU `pytest` PASS):** `0` rest presses (`5 s`, tethered & compliant), **`[10, 10, 10, 10]` taps at `10 Hz`** (`0` cross-leg false taps), **`100.0%` hold coverage** on `400 ms` holds, and **`[30, 40, 30, 35] ms` release latency** across all 4 single legs and all 6 two-key chords (down from `+145–154 ms`!), with `0` cross-leg false presses.
* **3D Embodied Physics (`NeuroMechFly v2` geometry in MuJoCo):** 4 articulated 3-joint playing legs (`L1, L2, R1, R2`) + 2 passive rear stabilizers hovering over 4 spring-damper keycaps under gravity, in both `tethered` and **free-standing `compliant` 2-DoF thorax** (actively absorbing pitch `≤ 3.0°` and roll `≤ 4.9°` recoil during play).

### 7. Closed-Loop Ascending Feedback (`121 → 131` `ANs`) & Traced Corollary-Discharge Connectome
* **Proprioceptive & Tactile Closure:** Real MuJoCo `femur_tibia` joint angle (`FeCO` `claw`), velocity (`hook`), acceleration (`club`), and tarsus `<touch>` contact forces (`CS`) feed `204` `MANC` sensory neurons (`5 ms` sensory delay) → `MANC` premotor INs & **`121` `MANC` Ascending Neurons**, whose spikes cross a **`5 ms` ascending cervical delay** into **`131` connected FlyWire `AN`s** (`88` tactile + `43` proprioceptive) projecting onto **`2,490` central-brain target neurons**.
* **Traced `AN/DN → DAN` Corollary Discharge (Wave 1 Track 4 audit):** Direct sparse-matrix tracing in FlyWire FAFB v783 reveals:
  * `1,750` total FlyWire `AN`s make **`13` 1-hop synapses** (`165` syn) and **`4,633` 2-hop paths** (`431` relays → `240/323` DANs).
  * Our `131` closed-loop `AN`s form **`198` 2-hop paths** (`39` relays → `12/16` `PPL1` + `26/307` `PAM`, **`88.2%` `PPL1`-dominated**), while our 4 playing DNs form **`21` 2-hop paths** to `DAN`s and **`18` 2-hop paths** to `MBON17`, converging on **10 shared `AN + DN → DAN` hubs** (`VES041_L/R`, `LAL102_L/R`, `LAL119_R`, `LAL137_R`, `CB0584_R`, `CB0865_L`, `CB0477_L`).
  * Left-vs-Right hemisphere `AN → DAN` profiles exhibit **`0.958–0.992` cosine similarity** — anatomically demonstrating that ascending motor feedback converges **globally and bilaterally** onto overlapping `PPL1`/`PAM` pools rather than private leg-labelled reward lines, directly supporting **1-channel `global_da`**.

---

### Quick Side-by-Side Mapping (Level 1 Complete Digital Fly)

| Stage | Real *Drosophila melanogaster* | FlyNet - Mania Level 1 Implementation |
|---|---|---|
| **Retina & Microsaccades** | ~750–800 ommatidia/eye (`R1–R6` tonic dark histamine + `PIP2` `~1–2 µm` microsaccades; `R7–R8` color) | `416×416` 5 ms grayscale → `BoxEye` 4-strip luminance → `16` `R1–R6` (`r_hist_dark = 0.0601`) + causal `PIP2` microsaccades (`0..1.8 µm`, `tau = 6/25 ms`; `coba_optic_v2.py`) |
| **Optic Lobe** | `Ort` (`HisCl2`) `L1–L3` → `L1` `GluClα` disinhibition (`Mi1/Tm3/Mi4`) & `L3` OFF (`Mi9/Tm9`) → 3-arm `T4` + `T5` → `10–30 ms` `VS` + `LC/LPLC` | **`281` core COBA cells (`285` comp.)** (`coba_optic_v2.py`, up from `201` v1): `Ort` Cl⁻, `L1` `GluClα` (`12.67→0 nS`), 3-arm `T4` (`Mi9` `-58%` abl.) + `T5` OFF → `20.0 ms` `VS` → `7.5 s` central speed env → `LC4`/`LC10` |
| **Audition (Level 2)** | Vibrating arista (`~200–350 Hz`, nonlinear compliance) → `JO-A` (`NOMPC` phasic) & `JO-B` (`Nanchung` tonic) → `AMMC`/`WED` | Sub-stepped RK2 arista ODE (`f_0 = 280 Hz`, `3.09×` compression; `arista_audition.py`) → **`359` real FlyWire `JO-A/B`** (`99 JO-A` + `260 JO-B`) `1 ms` COBA spikes → native `AMMC`/`WED` |
| **World Senses (Level 1)** | Olfactory `ORNs` (`~53` glom.) → `PNs` → `KC_olf`/`LH`; sweet/bitter `GRNs` → `SEZ`; wind `JO-C/E`; bristles `BM_*` | **`4,056` disjoint connected FlyWire afferents** (`2,271` DoOR 2.0 `ORN_*` [`53` glom.] + `50` sweet / `16` bitter `GRNs` + `424` `JO-C/E` wind + `1,295` `BM_*` bristles) driving `402` PNs & `4,664` `KC_olf` live |
| **Whole Brain & Shared MB** | `~139,255` neurons; non-spiking graded `APL`/`DPM` shared by visual+olfactory KCs; `mAChR-B` `KC↔KC`; `Inx5/6/7`; Strict Dale + Handler 2019 (`Dop1R1` LTD / `Dop1R2` LTP); `323` DANs (`dDAT`, `NO`) | **`139,248` FlyWire FAFB v783 GPU neurons** (`3.67M` CSR edges, CUDA Graph bit-exact, `Shiu 2024` COBA LIF); graded `APL_L/R` (`0` sp, `5,574` edges) & `DPM_L/R` (`0` sp, `3,165` edges, `5-HT`); `Inx5/6/7`; `323` DANs (`dDAT`, `Cav2`); `1,399` strict Dale `KC→17-MBON` edges + live fast `5 ms` & slow `180 ms` `MBON→DN` |
| **Descending Bottleneck** | `~1,300` DNs (`2–4 ms` ref, `slowpoke` BK + `dSK` AHP); `~5 ms` cervical connective delay | All `1,303` DNs live (`0/1,303 > 50 Hz`); `4` playing DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`; `t_ref = 3 ms`, split `BK 3 ms + dSK 25 ms`) + `8` posture/release DNs (Wave 1 native FlyWire IDs: `DNa10_L/R`, `DNae002_L/R`, `DNp31_L/R`, `DNp05_L/R`, `0` cross-edges) across exact `5 ms` neck delay (`0` bypass) |
| **VNC & NMJ** | `23,665`-neuron `MANC` VNC; commissural & inter-leg premotor INs; `100%` `MN`-only NMJ (`slow` + `fast` + `ext` MNs); `~5 ms` NMJ + STP | Unmodified **`1,394`-neuron `MANC v1.2.3` T1/T2 VNC** (`11,681` L↔R + `5,443` T1↔T2 intact); EM-selective reciprocal premotor INs (`g_in_to_mn_inh = 0.030 nS`); **`100%` `MN`-only NMJ (`n_in_at_nmj = 0`: `61` `Ti_flex` + `8` `Ti_ext` MNs)**; `5 ms` NMJ + STP (`30–40 ms` LN release, `10/10` @ `10 Hz`) |
| **3D Body & Ascending Loop** | 6 articulated legs under gravity; `FeCO` (`claw/hook/club`) + `CS` → local reflexes + `ANs` (`~5 ms`) → brain & global `AN→DAN` feedback | **NeuroMechFly v2 3D MuJoCo** (`4` articulated playing legs + `2` rear stabilizers, free-standing `compliant` 2-DoF thorax) → `5 ms` `FeCO`/`CS` → `204` `MANC` SNs → **`121 MANC AN → 131 FlyWire AN`** (`2,490` brain targets; `198` traced 2-hop `AN→DAN` paths, `0.958` L/R cosine) |

---

### Honest Biological Boundaries & Current Status

1. **Verified Training & Qualification Status:**
   * **Wave 2 (`140,923` neurons, [wave2-native-003](../results/wave2-native-003/README.md)):** Achieved **`97.23%`** Easy Pool mean (`96.87%` synthetic blind) and **`85.31%`** 7-map `8★–10★` Boss Gauntlet mean (`0/1,303` DNs `>50 Hz`, `0` rest presses) — with the caveat sweep ([CAVEAT_SWEEP_2026_12_22.md](CAVEAT_SWEEP_2026_12_22.md)) subsequently identifying and fixing all 7 Tier-1 & 5 Tier-2 bottlenecks (false-tap sign inversion, MP3 audio saturation, under-keycap trapping behind `HALL` Key 3's dropout, `T5` speed drift, dropped MB regulators, and Stage 3 cross-leg leaks).
   * **Stage 3 (`163,194` model slots, full `23,665` `MANC` + 6 Hill-muscle legs):** Initial training run `stage3-train-001` was halted after `00-naive-04_cc_omega` exposed under-keycap trapping and cross-leg shunting (`58.02%`); after resolving `C1–C7` & `M1–M5`, Stage 3 live GPU verification jumped to **`100.00%`** (`0` misses, `0` excess) on the 6-note fixture and **`96.59%`** (`32` misses, `0` under-keycap frames, `peak = 22.90 Hz`) on `04_cc_omega` naive, ready for clean multi-seed `mb_necessity` & `1-ch global_da` training.
2. **Remaining Honest Biological Boundaries:**
   * **VNC scope:** Wave 2 defaults to the `1,394`-neuron (`5.9%`) T1/T2 `MANC` subnetwork (`4` active legs + `2` passive stabilizers), while opt-in Stage 3 loads all `23,665` `MANC v1.2.3` records + `6` actuated legs (`816` unsigned neurons / `18,306` silent edges empirically shown to cause `0` MN-spike delta in single-tap/extensor probes).
   * **Cross-individual connectome bridge:** FlyWire FAFB v783 is an adult female brain while Janelia `MANC v1.2.3` is an adult male VNC; cervical `DN`/`AN` pairings are therefore cell-type-matched rather than single-animal EM.
   * **Single-compartment whole-brain background & non-neural biology:** Outside the detailed optic/MB/DN biophysics, the `139k` background neurons are single-compartment point COBA LIF cells without dendritic cable trees, glia (`~15k` cells), hormones/neuropeptides, or circadian/metabolic states, and 4K osu!mania OD9 feedback remains a laboratory operant-conditioning reward proxy.
