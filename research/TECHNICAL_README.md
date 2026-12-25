# FlyNet - Mania (`v2`): Technical Architecture, Biophysics & Experimental Specification

**Author:** `@cknisaac` · **Repository:** [`github.com/cknisaac/flynetmania`](https://github.com/cknisaac/flynetmania) · **Frozen Core Biology Baseline:** `3b80878` · **Latest Study Archive:** [`results/v2-global-da-alpha-zeta-001/`](../results/v2-global-da-alpha-zeta-001/README.md) 

special thanks to my close friend Neon :) 

---

## Abstract

**FlyNet - Mania** investigates sensorimotor control and biologically grounded synaptic plasticity inside a strictly causal, closed-loop simulation of the adult *Drosophila melanogaster* nervous system and musculoskeletal body performing 4-key rhythm-game sight-reading (*osu!mania 4K*, native OD9 judgment windows). Unlike external-readout connectome benchmarks that freeze biological subgraphs and train auxiliary artificial neural networks (MLPs, GRUs, or RL policy heads) to decode neural activity into actions, FlyNet - Mania contains **zero external decoders, zero backpropagation, and zero surrogate gradients**. Actions emerge physically from a 6-legged 3D MuJoCo fly (`SixLegs`) driven strictly by motor-neuron (`MN`) spikes from the complete `23,665`-neuron Janelia `MANC v1.2.3` ventral nerve cord (`Cord`), controlled by mirror-symmetric bilateral descending neurons (`DNg13_L, DNa01_L, DNg13_R, DNa01_R`) exiting the complete `139,248`-neuron `FlyWire FAFB v783` central brain. During training, synaptic plasticity acts exclusively on native excitatory cholinergic `KC → MBON` and `AMMC/WED → MBON` connectome edges under strict Dale's Law ($w \ge 0$), Handler et al. (2019) `Dop1R1`/`Dop1R2` kinetics with AC1 backward-pairing occlusion, `NOS → NO → sGC → cGMP` opponent modulation, `DPM 5-HT` dark-rest consolidation, and a **single animal-wide `1`-channel global dopamine broadcast (`global_da`)**.

Evaluating frozen checkpoints 100% blind across all 6 modern **4K Dan ~ REFORM ~** marathons (`Alpha → Emik Zeta`, `58,383` notes / `58,988` judged targets at `S = 34`, `0` Dan exposure during training/selection), the full `163,194`-slot **Level 1 Living Fly** (`--profile motor`) clears **`5 / 6` Dans** (`98.49%` mean; `Alpha 99.77%`, `Delta 99.02%`, `Epsilon 97.56%`, `Emik Zeta 95.64%`; `0 / 1,303` runaway DNs, `[0, 0, 0, 0]` 5 s live rest, `0` presses under `visual_off`). Under sub-threshold direct vision (`--profile mb_necessity`), strict 1-channel `global_da` lifts 6-map accuracy from `65.20% → 80.40%` (`+15.20 pp`) and achieves `+28.18 pp` above mushroom-body ablation (`54.71% → 82.89%` on `04_cc_omega`). Controlled single-variable ablations across all 5 architectural levels (`L1–L5`), raw vs. modeled cervical neck routing (`modeled_neck`), and `global_da` vs. `compartment_da` isolate the exact functional contributions and physical ceilings of each subsystem.

---

## System Overview & Strict Causality Contract

At every simulation millisecond $t \in \mathbb{N}$ ($\Delta t = 1\text{ ms}$; display frames and keycap switch polling at $\Delta t_{\text{frame}} = 5\text{ ms}$ / `200 Hz`), the organism receives strictly causal sensory observations:

$$\mathcal{O}_t = \big(I_{\lfloor t/5 \rfloor},\; u_{\text{PCM}}(t),\; \mathcal{W}(t)\big)$$

where $I \in [0, 1]^{416 \times 416}$ is the rendered grayscale playfield, $u_{\text{PCM}}(t)$ is the causal acoustic waveform (decoded MP3 mono PCM at `8 kHz`), and $\mathcal{W}(t)$ is a chart-independent multimodal sensory environment. **Beatmap note timestamps, lane indices, hold durations, scroll velocities, and future frames are strictly absent from all sensory inputs.** During evaluation, all synaptic weights and consolidation states are frozen (`0` parameter drift verified across every marathon).

```mermaid
flowchart TD
    Screen["416x416 Grayscale Playfield (5 ms / 200 Hz)"] --> BoxEye["Bilateral BoxEye (2 x 721 Hex Receptors, Right Mirrored)"]
    BoxEye --> FlyVis["Pretrained FlyVis Optic Lobe + FlyWire Column Mapping"]
    FlyVis --> Optic["Biophysical COBA Optic Lobe v2 (281 Core Cells + 4 Relays, 1 ms)"]

    Audio["Song MP3 PCM (8 kHz)"] --> Arista["Nonlinear Mechanical Arista ODE (dt = 0.0625 ms RK2)"]
    Arista --> JO["359 Real FlyWire JO-A/B Hair Cells (99 NOMPC + 260 Nanchung)"]

    World["Chart-Independent 3D Room (Plumes, Gustation, Wind, Touch)"] --> Afferents["4,056 Live FlyWire Afferents (DoOR 2.0 ORNs, GRNs, JO-C/E, BM)"]

    Optic -->|"Direct VPN -> DN Shortcut"| DNs["4 Mirror-Symmetric DNs (DNg13_L, DNa01_L, DNg13_R, DNa01_R)"]
    Optic -->|"Bilateral Visual VPNs"| KCs["423 Visual KCs (295 KCg-d + 128 KCab-p) <-> Graded APL/DPM"]
    JO -->|"AMMC/WED Pathways"| Brain["139,248-Neuron FlyWire FAFB v783 Central Brain (3.67M Edges, 1 ms COBA)"]
    Afferents --> Brain

    KCs -->|"Plastic Cholinergic (Dale w >= 0)"| MBONs["17 Real Visual MBONs (Native 5 ms + 180 ms Metabotropic)"]
    JO -.->|"Plastic AMMC/WED -> MBON"| MBONs
    MBONs -->|"Real LAL/VES Relays (LAL169, LAL018, VES073, LAL073)"| DNs
    Brain <--> DNs

    Judge["OD9 Timing Judgments (Training ONLY)"] -.->|"1-Ch Global DA Broadcast"| DANs["323 Real PAM (307) & PPL1 (16) DANs + dDAT + NO/cGMP"]
    DANs -.->|"Handler 2019 Dop1R1 LTD / Dop1R2 LTP"| KCs

    DNs -->|"5 ms Cervical Neck Delay (+ 8 Posture DNs)"| Neck["Modeled Selective Neck (modeled_neck = True; Ablated vs False)"]
    Neck --> VNC["23,665-Neuron Janelia MANC v1.2.3 VNC (3.11M Edges, 1 ms COBA)"]
    VNC -->|"100% MN-Only NMJ (5 ms Delay, 0 INs at NMJ)"| Body["6-Legged Hill-Muscle 3D MuJoCo Fly (4 Playing + 2 Balance Legs)"]
    Body -->|"Physical Keycap Threshold + Hysteresis (5 ms Poll)"| Keys["Virtual Keys (D / F / J / K)"]
    Body -->|"5 ms Delayed FeCO (Claw/Hook/Club) + CS Load -> SNs"| VNC
    VNC -->|"Ascending Neurons (ANs)"| Brain
```

---

## 1. Sensory Front-Ends

### 1.1 Compound Eye Sampling & Pretrained Optic Front-End
- **Retinal sampling:** Each `416 × 416` grayscale playfield frame ($\Delta t = 5\text{ ms}$) is sampled through bilateral hexagonal `BoxEye` receptor lattices (`721` photoreceptors per eye; `FlyVis v1.2.0`, Lappalainen et al. 2024). Because both virtual eyes face a flat screen, the right eye receives a horizontally mirrored projection so medial/lateral retinotopic coordinates align anatomically across hemispheres.
- **Optic-column registration:** `FlyVis` lamina/medulla/lobula activations are mapped onto FlyWire FAFB v783 optic columns (`22,595` left / `22,933` right neurons) via the zero-parameter lattice isomorphism $(u, v) = (-q, q - p)$, with presynaptic neurotransmitter signs preserved ($\text{ACh} = +1$, $\text{GABA} = -1$, $\text{Glutamate} = -1$).

### 1.2 Biophysical Conductance-Based Optic Lobe (`coba_optic_v2.py` & `coba_optic_lobe.py`)
Levels 1–3 use the upgraded **`285`-compartment COBA Optic Lobe v2** (`synapses/coba_optic_v2.py`: `281` named core cells + `4` `v_off_snap` relay compartments, integrated causally at $\Delta t = 1\text{ ms}$ via exact exponential-Euler); Levels 4–5 use the `201`-core-cell predecessor (`synapses/coba_optic_lobe.py`).

| Cell Population | Count (`v2`) | Membrane & Synaptic Mechanism | Key Parameters | Biological Reference |
|---|---:|---|---|---|
| **`R1–R6` Photoreceptors** | `16` (`4×4`) | Graded depolarization + nonzero tonic dark histamine release ($r_{\text{hist,dark}} > 0$) | $E_L = -60\text{ mV}$, $E_{\text{TRP}} = 0\text{ mV}$, $C_m = 4\text{ pF}$, $g_L = 1\text{ nS}$ | Hardie (2001); Juusola & Hardie (2001) |
| **`L1, L2, L3` LMCs** | `48` | Tonic `Ort` (`HisCl2`) $\text{Cl}^-$ hyperpolarization + `C2/C3` centrifugal & $I_h$ rebound | $E_L = -50\text{ mV}$, $E_{\text{Cl}} = -75\text{ mV}$, $E_h = -25\text{ mV}$, $C_m = 3\text{ pF}$ | Zheng et al. (2006) |
| **`Mi1/Tm3` & `Mi4`** | `32` (`16+16`) | True `L1` glutamatergic `GluClα` disinhibition opposing tonic leak ($g_{\text{GluCl}}$ drops on bright ON) | $E_L = -50\text{ mV}$, $E_{\text{Cl}} = -75\text{ mV}$ | Molina-Obando et al. (2019) |
| **`Mi9` & `Tm9`** | `32` (`16+16`) | Sign-preserving cholinergic `L3 → Mi9/Tm9` sustained OFF channels | $E_L = -69\text{ mV}$, $V_{\text{dark}} = -50.0\text{ mV}$ | Strother et al. (2017) |
| **`Tm1/Tm2`** | `16` | Transient OFF excitation driven by `L2` | $E_L = -60\text{ mV}$, $C_m = 3\text{ pF}$ | Behnia et al. (2014) |
| **`T4` (ON) & `T5` (OFF) EMDs** | `128` (`64+64`) | 3-arm hybrid EMDs across `16` velocity delays (`29–93 ms`): preferred-side disinhibition/exc + center exc + null-side GABA | $E_{\text{exc}} = 0\text{ mV}$, $E_{\text{inh}} = -75\text{ mV}$ | Haag et al. (2016, 2017); Gruntman et al. (2018) |
| **`VS` Wide-Field LPTC** | `1` | Push-pull `T4+T5` optic-flow integration with physiological passive time constant | $C_m = 20.0\text{ pF}$, $g_L = 1.0\text{ nS}$ ($\tau_{\text{VS}} = 20.0\text{ ms}$) | Joesch et al. (2008); Schnell et al. (2010) |
| **`LC4` & `LC10` VPNs** | `8` (`4+4`) | Arrival/looming & sustained hold visual projection channels | `1 ms` spiking COBA output | von Reyn et al. (2017) |
| **Rhabdomere Microsaccades** | per strip | Causal `PIP2`-hydrolysis photomechanical contraction sharpening edge gradients | $\tau_{\text{rise}} = 6.0\text{ ms}$, $\tau_{\text{relax}} = 25.0\text{ ms}$, $0\text{–}1.8\text{ }\mu\text{m}$ | Juusola et al. (2017); Kemppainen et al. (2022) |

### 1.3 Biomechanical Antennal Arista & Hair-Cell Audition (`arista_audition.py`)
Instead of phenomenological spectrograms, real song MP3 waveforms (resampled to $f_s = 8000\text{ Hz}$) drive a strictly causal 2nd-order nonlinear mechanical model of the *Drosophila* antennal arista/funiculus integrated via sub-stepped RK2 ($dt = 0.0625\text{ ms} \le 0.1\text{ ms}$):

$$I \ddot{\theta} + c(\theta, \dot{\theta})\,\dot{\theta} + k(\theta)\,\theta = F_{\text{air}}(t)$$

incorporating small-signal active dynein amplification ($\alpha_{\text{act}} = 0.28$), nonlinear gating-spring softening ($\alpha_{\text{gate}} = 0.22$, $\theta_{\text{gate}} = 0.0075\text{ rad}$), and loud-sound compressive stiffening ($\beta_{\text{comp}} = 1.35$, $\beta_{\text{damp}} = 0.70$, passive $f_0 = 280\text{ Hz}$, $Q = 1.40$; Göpfert & Robert 2001/2002; Nadrowski et al. 2008). Angular deflection $\theta(t)$ drives opposing scolopidial orientations across all **`359` real FlyWire FAFB v783 Johnston's Organ (`JO-A/B`) roots**:
- **`JO-A` (`99` neurons, `JO-A1..A5`):** Fast-adapting `NOMPC` (TRPN1) phasic channels ($\tau_{\text{adapt}} \sim 4\text{–}8\text{ ms}$, `200–600 Hz` percussion transients).
- **`JO-B` (`260` neurons, `JO-B1_a..B4_b`):** Low-pass `Nanchung`/`Inactive` (TRPV) tonic channels ($\tau_{\text{lp}} \sim 1.8\text{ ms}$, $\tau_{\text{adapt}} \sim 30\text{–}60\text{ ms}$, `80–250 Hz` song envelopes).

Each hair cell integrates a $1\text{ ms}$ COBA spiking receptor membrane ($V_{\text{rest}} = -55\text{ mV}$, $V_{\text{th}} \approx -45\text{ mV}$, $E_{\text{dep}} = 0\text{ mV}$, $E_K = -75\text{ mV}$, $t_{\text{ref}} = 2.0\text{ ms}$).

### 1.4 Chart-Independent Multimodal World (`stage3_world.py` & `level1_full_world.py`)
To evaluate whether background sensory load destabilizes sensorimotor control, **Level 1** streams **`4,056` live non-visual/non-auditory FlyWire afferents** (`4,546` total live afferents including auditory/visual channels) continuously during rest and gameplay:
- **Olfaction (`ORN_*` across `53` glomeruli):** Driven by advected 3D Gaussian odor plumes (`48` meandering packets, `8 mm/s` wind, `1.4 mm` initial spread) mapped onto curated **DoOR 2.0** response profiles (Münch & Galizia 2016) for apple cider vinegar/ethyl acetate, geosmin/$\text{CO}_2$, and benzaldehyde/1-octen-3-ol.
- **Gustation, Wind & Mechanosensation:** Sweet (`LB3b/c`) and bitter (`LB1a/c/d`) GRNs, wind-sensing `JO-C/E` (strictly disjoint from auditory `JO-A/B`), and mechanosensory bristles (`BM_*`).

---

## 2. Whole Central Brain Simulation (`139,248` FlyWire FAFB v783 Neurons)

Levels 1–3 simulate the complete adult female **FlyWire FAFB v783** connectome (`139,248` neurons; `3,673,673` unique signed directed edges aggregating `~15M` EM synaptic contacts; Dorkenwald et al. 2024) on CUDA via a captured PyTorch sparse CSR graph (`use_cuda_graph = True`, bit-exact at $\Delta t = 1\text{ ms}$).

### 2.1 Single-Compartment COBA LIF & Shiu et al. (2024) Baseline
Every brain neuron $i \in \{1, \dots, 139248\}$ obeys conductance-based leaky integrate-and-fire dynamics in exact exponential-Euler form (matching Shiu et al. 2024 near rest while strictly bounding $V_i \in [E_K, E_{\text{exc}}]$):

$$\tau_m \frac{dV_i}{dt} = (V_{\text{rest}} - V_i) + g_{e,i}(t)(E_{\text{exc}} - V_i) + g_{i,i}(t)(E_{\text{inh}} - V_i) + \big(g_{\text{ahp},i}(t) + g_{K,\text{post},i}\big)(E_K - V_i) + I_{\text{gap},i}(t)$$

with parameters anchored directly to Shiu et al. (2024) and *Drosophila* electrophysiology:
- $V_{\text{rest}} = V_{\text{reset}} = -52.0\text{ mV}$, $V_{\text{th}} = -45.0\text{ mV}$, $\tau_m = 20.0\text{ ms}$, $t_{\text{ref}} = 2.2\text{ ms}$ (`3.0 ms` on the 4 playing DNs and 8 posture DNs).
- Synaptic conductances decay with $\tau_{\text{syn}} = 5.0\text{ ms}$ after a discrete axonal/synaptic delay $d_{\text{syn}} = 2\text{ ms}$ (matching `1.8 ms`), with $E_{\text{exc}} = 0.0\text{ mV}$, $E_{\text{inh}} = -70.0\text{ mV}$, $E_K = -80.0\text{ mV}$, $W_{\text{syn}} = 0.275\text{ mV/syn}$, $\Delta g_{\text{exc}} = W_{\text{syn}} / (E_{\text{exc}} - V_{\text{rest}})$, $\Delta g_{\text{inh}} = W_{\text{syn}} / (V_{\text{rest}} - E_{\text{inh}})$.
- **Neurotransmitter signs (FlyWire v783):** Acetylcholine $= +1$, GABA $= -1$, Glutamate $= -1$ (`GluClα` CNS inhibition), neuromodulators $= 0$ (handled by explicit modulatory channels).
- **Split `BK` + `dSK` Afterhyperpolarization:** Background brain neurons carry $\tau_{\text{ahp}} = 90\text{ ms}$ ($\Delta g_{\text{ahp}} = 0.35$; non-target DNs carry `adaptation = 0.65`), while the 4 playing DNs implement explicitly split fast **`slowpoke` BK fAHP ($\tau_{\text{BK}} = 3.0\text{ ms}$)** and medium **`dSK` mAHP ($\tau_{\text{dSK}} = 25.0\text{ ms}$)**.

### 2.2 Non-Spiking Graded `APL`/`DPM`, Gap Junctions & Dual-Timescale MB Outputs
- **Graded `APL_L/R` & `DPM_L/R` (`pure_bio_complete_fly.py`):** Action potentials on `APL_L/R` and `DPM_L/R` are suppressed (`apl_spikes == 0`, `dpm_spikes == 0` exact; Papadopoulou et al. 2011; Lin et al. 2014). Continuous graded $V_{\text{APL}}$ drives proportional GABAergic inhibition across all `5,574` real FlyWire `APL → KC/MB` edges (`kc_to_apl_scale = 0.10` preventing pathological saturation), while graded $V_{\text{DPM}}$ drives both `5-HT` consolidation and graded GABAergic release across `3,165` real `DPM → post` edges.
- **Electrical Gap Junctions:** Symmetrized ohmic coupling models **`Inx6/7` (`APL ↔ DPM`)** and **`Inx5/6` (`KC ↔ KC`)** gap junctions across the `427` MB core cells (`423` visual KCs: `295 KCγ-d + 128 KCα/β-p`, plus `APL_L/R` and `DPM_L/R`).
- **Dual-Timescale `17-MBON → Relay → DN` Transmission:** `100%` of native fast `5 ms` `nAChR`/`GABA_A` synapses remain live in `w_both_gpu`, paired with slow metabotropic `mAChR-A`/`GABA_B` plateau integration ($\tau = 180\text{ ms}$, `plateau = 0.115`) strictly along real FlyWire v783 `MBON → LAL/VES → DN` synapses (`0` invented edges).
- **Zero Optic-to-VNC Bypass:** Sustained long-note holds (`Mi4 → LC10`) and OFF-releases (`L2 → Tm1`) route through `8` central-brain spiking cervical posture DNs (`4 DN_hold + 4 DN_ext`, `V_rest = -52 mV`, `V_th = -45 mV`, `t_ref = 3.0 ms`), gated by corollary discharge and closed-loop `AN` feedback, and delayed through the same `5 ms` cervical neck buffer.

### 2.3 Compact Pure-Bio Core Circuit (Levels 4 & 5: `~1,030` Neurons)
Levels 4 & 5 swap out the `139,248`-neuron central brain for the isolated **`PureBioLevel5GPU`** core circuit (`synapses/level5_pure_bio_v2.py`), which models higher compartmental detail on the core circuit:
- **Two-Compartment `COBA-2C` Neurons:** Separate dendritic ($V_d$, receiving $g_e, g_i$, axial coupling $g_c(V_s - V_d)$) and somatic ($V_s$, spike initiation + `BK`/`dSK` AHP) compartments solved via unconditionally stable $2\times 2$ semi-implicit Backward-Euler, yielding natural Ohm's-law divisive shunting.
- **Inhibitory `mAChR-B` Lateral `KC ↔ KC` Coupling** (Manoim et al. 2022): Slow $G_{i/o}$-coupled outward $\text{K}^+$ conductance ($\tau_{\text{mAChR-B}} = 150\text{ ms}$, $E_K = -80\text{ mV}$) plus lateral axonal `Cav2` $\text{Ca}^{2+}$ suppression; fast lateral synchronization is strictly electrical (`Inx5/6`).
- **Somatic `Shal` (`Kv4`) $I_A$** ($V_{1/2,h} = -65\text{ mV}$, $\tau_h = 20\text{ ms}$; Gasque et al. 2005) and a `229`-neuron Central Complex (`49 FB → 156 FC2/hDelta + EPG → 24 PFL3_L/R`) steering module.

---

## 3. Biophysical Synaptic Plasticity (`Wave2EligiblePlasticity`)

Learning operates **exclusively** on native excitatory cholinergic `423 KC → 17 MBON` edges and native `AMMC/WED → 17 MBON` auditory edges (`11` edges), evaluated every $\Delta t_{\text{pl}} = 5\text{ ms}$ ($\Delta t_s = 0.005\text{ s}$) inside `synapses/wave2_eligibility.py` & `synapses/wave2_learning.py`.

### 3.1 Strict Dale's Law & Living `323`-DAN Dopamine System
- **Strict Dale's Law:** Every plastic weight $w_j, w_{\text{slow},j} \in [0, w_{\max}]$ ($w_{\max} = 1.5$ in Stage 3 / `1.25` default; $w_{\text{init}} = 0.45\,w_{\max}$) modulates strictly excitatory cholinergic conductance (`gi_from_kc == 0.0` exact). Net excitatory vs. inhibitory action valence emerges **100% from each MBON's real FlyWire downstream neurotransmitter** (`pol_j = +1` approach/press vs. `pol_j = -1` avoid/suppress).
- **Living `323` DANs + `dDAT` Clearance:** During training, OD9 timing judgments inject causal unconditioned-stimulus conductances ($\tau_{\text{US}} = 65\text{ ms}$) onto real FlyWire **`PAM` (`307` reward DANs)** and **`PPL1` (`16` punishment DANs)** inside the `139k` graph (preserving native `KC → DAN`, `MBON → DAN`, `FBN → DAN`, and `Dop2R` `DAN ↔ DAN` lateral inhibition), releasing vesicular dopamine via Tsodyks-Markram dynamics cleared by Michaelis-Menten **`dDAT`** reuptake ($K_m = 0.25\text{ }\mu\text{M}$, $V_{\max} = 0.19\text{ }\mu\text{M/s}$).
- **Strict 1-Channel `global_da` Broadcast:** In our unified `v2` standard (`mode == "global_da"`), all synapses receive only the scalar animal-wide pool averages:

$$d_{\text{PAM}}(t) = \frac{1}{4}\sum_{c=0}^{3} c_{\text{DA},c}(t), \qquad d_{\text{PPL1}}(t) = \frac{1}{4}\sum_{c=4}^{7} c_{\text{DA},c}(t)$$

with zero lane-indexed dopamine routing (contrast with `compartment_da`, which indexes $c_{\text{DA},\text{pool}(j)}$ per compartment).

### 3.2 Handler et al. (2019) Molecular Cascade + Biomechanical Reafference
Let $s_j(t)$ denote presynaptic spikes, $\text{Ca}_j(t)$ bouton `cacophony` (`Cav2`) calcium, and `avoid` $= (\text{pol}_j < 0)$ map $(d_{\text{LTD}}, d_{\text{LTP}}) = (d_{\text{PAM}}, d_{\text{PPL1}})$ for avoid MBONs and $(d_{\text{PPL1}}, d_{\text{PAM}})$ for approach MBONs.

1. **$\text{Ca}^{2+}/\text{CaM}$ Activation:**
   $$\text{CaM}^* = \frac{\text{Ca}_j^2}{\text{Ca}_j^2 + 0.8^2}, \qquad \tau_{\text{CaM}} = \begin{cases} 10\text{ ms} & \text{if } \text{CaM}^* > \text{CaM}_j \\ 140\text{ ms} & \text{otherwise} \end{cases}$$
2. **2-Stage Biomechanical Motor Reafference & Eligibility Trace:**
   Ipsilateral DN command activity $m_c(t) \in [0, 1]$ drives a 2-stage alpha cascade ($\tau_{\text{cmd}} = \tau_{\text{reaff}} = 85\text{ ms}$, onset $\sim 35\text{ ms}$, peak $\sim 85\text{ ms}$, offset $\sim 175\text{ ms}$ matching physical DN-to-switch latency):
   $$r_c \leftarrow q_{85}\, r_c + (1 - q_{85})\, c_c, \qquad c_c \leftarrow \max(q_{85}\,c_c,\; m_c)$$
   $$e_j \leftarrow \max\!\big(q_{130}\, e_j,\; \text{CaM}_j \cdot \max(m_c, \text{clip}((c_c - 0.65)/0.35, 0, 1))\big)$$
   separating tap-reafference trace $z_{t,j} = e_j \cdot \min(r_c / 0.368, 1)\,\mathbf{1}[r_c \ge 0.27]$ from non-reafference wait trace $z_{w,j} = \text{CaM}_j \cdot \mathbf{1}[r_c < 0.27]$.
3. **Phasic `Dop1R1` Desensitization & Backward-Pairing `Rutabaga` AC1 Occlusion:**
   Using adaptive tonic baseline $d_{\text{base}}$ ($\tau = 15\text{ s}$, capped at $0.06\text{ }\mu\text{M}$), fast spillover adaptation $d_{\text{adapt}}$ ($\tau = 35\text{ ms}$), and GRK/arrestin desensitization $\text{des}_j$ ($\tau = 35\text{ ms}$):
   $$d_{\text{ph,LTD}} = \big[d_{\text{LTD}} - \max(\text{des}_j, d_{\text{ref,LTD}})\big]_+, \qquad G_{s,j} = \frac{d_{\text{ph,LTD}}^2}{d_{\text{ph,LTD}}^2 + 0.1^2}$$
   $$\text{occ}_j^* = \min\!\big(1,\; 3.5\, G_{s,j}\,[1 - \text{CaM}_j\,\mathbf{1}[r_c \ge 0.27]]_+\big), \quad \tau_{\text{occ}} = (2\text{ ms up},\; 150\text{ ms down})$$
   $$\text{cAMP}_j \leftarrow q_{350}\,\text{cAMP}_j + (1 - q_{350})\cdot 1.5\,G_{s,j}\,(1 - \text{occ}_j)^2\,z_{t,j}$$
4. **`Dop1R2` ($G_{\alpha q}$) Recovery / LTP:**
   $$d_{2,j} = \frac{[d_{\text{LTP}} - d_{\text{ref,LTP}}]_+}{[d_{\text{LTP}} - d_{\text{ref,LTP}}]_+ + 0.0567}, \qquad \tau_{G_q} = (60\text{ ms up},\; 250\text{ ms down})$$
5. **Combined Weight Update, `NO/cGMP` Opponent Plasticity & `DPM 5-HT` Consolidation:**
   $$\Delta w_j = \Big[\underbrace{-\eta_{\text{LTD}}([\text{cAMP}_j - \theta]_+ + [\text{cAMP}_{w,j} - \theta]_+)\frac{[w_j - w_{\min}]_+}{w_{\max}}}_{\text{Dop1R1 LTD}} + \underbrace{\eta_{\text{LTP}}\big([G_{q,j}-0.03]_+ z_{t,j} + [G_{q,w,j}-0.03]_+ z_{w,j}\big)\frac{w_{\max} - w_j}{w_{\max}}}_{\text{Dop1R2 LTP}} + \Delta_{\text{NO}} + \Delta_{\text{homeo}} + k_{\text{anc}}(w_{\text{slow},j} - w_j)\Big]\Delta t_s$$
   where $\eta_{\text{LTD}} = 15.0$, $\eta_{\text{LTP}} = 6.2$ in `global_da` (`12.0, 5.4` in `compartment_da`), $\theta = 0.0025$, $\Delta_{\text{NO}}$ implements Aso et al. (2019) `NOS → NO → sGC → cGMP` ($\tau_{\text{cGMP}} = 12\text{ s}$) opponent plasticity and forgetting, and `DPM 5-HT` gates consolidation $w_j \to w_{\text{slow},j}$ during `15 s` dark rest ($g_5 = 0.05 + 0.95\,\frac{h}{h + 0.25}$).
6. **Cooperative Presynaptic CSR Multiplier:**
   $$w_{\text{eff},j} = w_j + \alpha_{\text{slow},j}(w_{\text{slow},j} - w_j), \qquad M_j = \left(\frac{w_{\text{eff},j}}{w_{\text{init}}}\right)^{2.5} \ge 0$$

---

## 4. `v2` Option B Symmetric Bilateral Descending Pathway & Neck Interface

In `v1`, assigning four heterogeneous DN cell types (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) produced severe right-side deficit (`80.4%` of Emik Zeta misses on `K2/K3`) because `DNa03_R` and `DNa02_R` sit in noisier LAL steering circuits with sparse right-leg MANC fanout (`97` 2-hop flexor synapses on `DNa03_R`). **`v2` Option B** (`runs/v2-bilateral-option-b/v2_option_b_fly.py`) replaces the output quartet with mirror-symmetric, MANC-verified front-leg (`T1`) and middle-leg (`T2`) driving bilateral DN pairs, locking **strict Left == Right cell-type symmetry** with zero per-lane tuning:

| Lane / Key | Target Leg | DN Cell Type | FlyWire FAFB v783 Root ID | MANC v1.2.3 Body ID | `gk_dn_posture` (`L==R`) | `visual_gain` (`motor` / `mb_nec`) |
|:---:|:---:|:---:|---:|---:|---:|---:|
| `K0` (`D`) | `T1_L` (Front-Left) | **`DNg13_L`** | `720575940616471052` | `11048` | `7.0` | `0.48` / `0.336` |
| `K1` (`F`) | `T2_L` (Mid-Left) | **`DNa01_L`** | `720575940627787609` | `10760` | `4.5` | `0.36` / `0.252` |
| `K2` (`J`) | `T1_R` (Front-Right) | **`DNg13_R`** | `720575940606112940` | `10909` | `7.0` | `0.48` / `0.336` |
| `K3` (`K`) | `T2_R` (Mid-Right) | **`DNa01_R`** | `720575940644438551` | `10751` | `4.5` | `0.36` / `0.252` |

- **Real FlyWire Mirror-Twin Relays:** `LAL169_L/R`, `LAL018_L/R`, `VES073_L/R`, and `DNbe003_L/R` carry slow metabotropic `MBON → Relay → DN` integration (`100%` real FlyWire EM edges), while inhibitory `LAL073_L/R` remain live at native fast `5 ms` `GABA_A`.
- **Natural Connectome Handedness Preserved:** Because `L == R` parameters are strictly locked, real `FAFB v783` anatomical asymmetry (presence of excitatory `MBON35_L` without a `MBON35_R` counterpart in the `17`-MBON visual set + stronger native `LAL073_R` inhibition) yields genuine biological handedness (`K2 = DNg13_R` accounts for `200 / 392` Emik Zeta misses in Level 1).
- **Compact Circuit Uniform Scaling (`L4` & `L5`):** Levels 4–5 use one single uniform scalar `dn4_scale = 0.0034` across all 4 lanes (eliminating `v1`'s asymmetric pre-COBA `dn4_scales`).

### Empirical Ablation of the Modeled Neck Assumption (`modeled_neck = True` vs. `False`)
Real *Drosophila* steering/walking DNs project onto multi-leg locomotor synergies rather than isolated single-key actuators (Braun et al. 2024). In our isolated raw-MANC single-DN burst sweep (`modeled_neck = False`, uniform `g_dn = 0.060 nS/syn`), 3 of 4 Option B DNs natively actuate **two legs simultaneously** (`DNg13_L → [1,0,1,0]`, `DNa01_L → [0,1,0,0]`, `DNg13_R → [1,0,2,0]`, `DNa01_R → [0,0,1,1]`). Testing the identical frozen `v2` Level 1 brain on `04_cc_omega @ S = 28` quantifies the exact cost of removing selective neck routing:

| Condition (`04_cc_omega @ S = 28`, Frozen L1 `v2`) | `5 s` Live Rest | OD9 Acc | Exact Chords | Misses | `[K0, K1, K2, K3]` | Presses | Excess (`ExP`) | Timing (`mean ± std ms`) | Rotated Acc | Runaway |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|:---:|
| **`modeled_neck = True`** *(standard `v2`)* | `[0,0,0,0]` | **98.79%** | **99.83%** | `9` | `[3, 0, 4, 2]` | `810` | `3` (`0.004`) | `+1.78 ± 4.72` | `25.96%` | `0 / 1,303` |
| `modeled_neck = False` *(raw MANC, `g_dn = 0.010`)* | `[0,0,0,0]` | **0.80%** | `0.68%` | `1,135` | `[289, 267, 286, 293]` | `7` | `0` (`0.000`) | `+24.00 ± 6.41` | `0.43%` | `0 / 1,303` |
| `modeled_neck = False` *(raw MANC, `g_dn = 0.060`)* | `[0,0,0,0]` | **53.80%** | `19.49%` | `329` | `[78, 27, 91, 133]` | `990` | **`306` (`0.379`)** | `-7.06 ± 45.47` | `35.19%` | `0 / 1,303` |

At uniform `g_dn = 0.060`, raw MANC genuinely drives key presses above rotated chance (`+18.61 pp`, `0` rest presses, `0` runaway DNs), but 2-leg walking synergies induce `306` excess presses (`0.379 / note`) and collapse exact chord accuracy from `99.83% → 19.49%`. Accordingly, `modeled_neck = True` (`5 ms` cervical delay routing each playing/posture DN into its leg's 1-hop & 2-hop selective premotor `IN` pool inside full `23,665` MANC, with `equalize_vnc_right = True` correcting `stage3_cord.py`'s `0.65×` `T1_R` normalization clamp) is retained and explicitly documented across all 3D-bodied levels (`L1–L4`).

---

## 5. Full `23,665`-Neuron `MANC v1.2.3` VNC & 6-Legged 3D MuJoCo Body

### 5.1 Complete Thoracic VNC (`stage3_cord.py`)
- **Connectome:** All **`23,665` neurons**, **`3,105,275` directed edges**, and **`28,734,247` total EM synapses** from Janelia FlyEM `MANC v1.2.3` (`Takemura2023a`; Cheong et al. 2024), simulated at $\Delta t = 1\text{ ms}$ on CUDA.
- **Synaptic & Membrane Dynamics:** Non-negative conductances ($g_{\text{inh}} = 0.042$, $g_{\text{DN}} = 0.010$, $g_{\text{SN}} = 0.003$, $g_{\text{other}} = 0.0014$, premotor `IN → MN` $g_{\text{exc}} = 0.060$, $g_{\text{inh}} = 0.030\text{ nS/syn}$) decay with $\tau_e = 2.5\text{ ms}$ ($e^{-1/2.5} = 0.67032$) and $\tau_i = 9.0\text{ ms}$ ($e^{-1/9.0} = 0.89484$), updating exact exponential-Euler COBA voltages ($E_L = -55\text{ mV}$, $E_{\text{inh}} = -70\text{ mV}$, $V_{\text{reset}} = -60\text{ mV}$):
  - **Size-principle motor pools (`100%` MN-only NMJ, `0` INs at NMJ):** Within each leg's real `Ti_flex`/`Ti_pt_dep` flexor MN cohort, the bottom ~75% by upstream synapse count act as **slow MNs** ($C_m = 14.0\text{ pF}$, $V_{\text{th}} = -48.5\text{ mV}$, $t_{\text{ref}} = 5\text{ ms}$) and the top ~25% (`min 2`) as **fast MNs** ($C_m = 8.0\text{ pF}$, $V_{\text{th}} = -43.5\text{ mV}$, $t_{\text{ref}} = 5\text{ ms}$). Antagonist **`Ti_ext` extensor MNs** ($C_m = 25.0\text{ pF}$, $V_{\text{th}} = -45.0\text{ mV}$, $g_{\text{tonic}} = 0.226\text{ nS}$, anti-phase initialized) maintain a physiological `~9.94 Hz` resting extensor tone.

### 5.2 Hill-Type Musculoskeletal Actuation & Proprioception (`stage3_legs.py`)
After an exact **`5 ms` NMJ delay**, pooled MN spike counts $n_{l,d,u}(t)$ across `6` legs (`L1, L2, R1, R2` playing + `L3, R3` rear balance), `2` directions (flexor/extensor), and `2` unit classes (slow/fast) drive bounded sarcomere $\text{Ca}^{2+}$ activation and simplified Hill force-length / force-velocity mechanics inside MuJoCo (`1 ms` physics steps):

$$\text{Ca}_{l,d,u} \leftarrow e^{-1/\tau_{\text{Ca},u}}\,\text{Ca}_{l,d,u} + (1 - \text{Ca}_{l,d,u})\big(1 - e^{-\gamma_d\, n_{l,d,u}}\big), \qquad e_{l,d,u} = \frac{\text{Ca}_{l,d,u}^3}{0.45^3 + \text{Ca}_{l,d,u}^3}$$

$$F_{l,d} = \Big(0.42\,a_{l,d,\text{slow}} + 0.58\,a_{l,d,\text{fast}}\Big) \cdot \exp\!\left(-\left(\frac{L_{l,d} - 1}{0.65}\right)^2\right) \cdot \text{clip}\!\left(1 - \frac{\dot{q}_{l,d}}{35.0},\; 0.25,\; 1.5\right)$$

with $\tau_{\text{Ca}} = (20, 11)\text{ ms}$, $\tau_{\text{rise}} = (15, 6)\text{ ms}$, $\tau_{\text{fall}} = (15, 6.5)\text{ ms}$, $\gamma_{\text{flex}} = 0.35$, $\gamma_{\text{ext}} = 0.28$, cooperative extensor burst facilitation above resting `~10 Hz` tone, and coupled coxa-pitch / femur-tibia joint actuation on a compliant thorax (`±10°` stops, hover rest `-2.0°` playing / `-0.6°` rear). Virtual keycaps (`D / F / J / K`) are polled every `5 ms` using physical slide travel with press/release hysteresis (`KEY_ACTUATION_NORM` / `KEY_RELEASE_NORM`).

- **Closed-Loop Mechanosensory Feedback (`5 ms` delay):** Flexion-coded **`FeCO`** (`claw` knee angle, `hook` flexion velocity, `club` angular acceleration) and tarsus-tip **`CS` contact load** drive phase-integrated spikes on real MANC leg sensory neurons (`SN`, exact `0 Hz` at motionless rest), feeding VNC interneurons and real **Ascending Neurons (`ANs`)** back into the `139k` brain.

---

## 6. Controlled 5-Level Ablation Ladder & Experimental Protocol

To isolate each biological subsystem via single-variable ablations under an identical strict `1`-channel `global_da` standard:

| Level | Brain | VNC / Body | Sensory Modalities | Single-Variable Difference |
|---:|---|---|---|---|
| **Level 1** | `139,248` FlyWire FAFB v783 | `23,665` MANC + `6` Hill-Muscle 3D Legs | `285` COBA Optic + `359` Arista + `4,056` World | Full organism baseline (`+4,056` ambient world vs. L2) |
| **Level 2** | `139,248` FlyWire FAFB v783 | `23,665` MANC + `6` Hill-Muscle 3D Legs | `285` COBA Optic + `359` Arista (`World OFF`) | Adds mechanical MP3 Arista hearing (`+359` JO-A/B vs. L3) |
| **Level 3** | `139,248` FlyWire FAFB v783 | `23,665` MANC + `6` Hill-Muscle 3D Legs | `285` COBA Optic (`Audio + World OFF`) | Swaps compact `~1,030` brain → full `139,248` brain vs. L4 |
| **Level 4** | `~1,030` Compact Core (`COBA-2C`) | **Exact same** `23,665` MANC + `6` Hill-Muscle 3D Legs | `201` COBA Optic (+ `12`-cell synth beat) | Swaps 1D switch → full `23.6k` MANC + `6` 3D legs vs. L5 |
| **Level 5** | `~1,030` Compact Core (`COBA-2C`) | `20`-cell VNC + `1D` Joint Switches | `201` COBA Optic (+ `12`-cell synth beat) | Minimal pure-circuit ceiling baseline |

- **Training & Quarantine Protocol:**
  - **Level 1 `motor` (`phase3`):** `12` open-pool + ZPD pattern drills (`S = 30 → S = 28`, `15 s` dark rest `DPM 5-HT` consolidation between songs).
  - **Level 1 `mb_necessity` (`phase4`):** Auto-calibrated `L == R` symmetric sub-threshold vision (`0.70×` → `66.81%` naive on `04_cc_omega`), trained for `11` open-pool songs (`S = 24 → S = 28` + `15 s` dark rest).
  - **Levels 2 & 3 (`phase5`, `phase6`):** Evaluated with the **exact same frozen Level 1 `motor` checkpoint** (`trained_l1_v2_motor_global_da.npz`), toggling only world afferents and arista audio.
  - **Level 4 (`phase7c`, `SixLegs`) & Level 5 (`phase7a`, `1D`):** Trained strictly on open-pool + ZPD drills under strict 1-channel `global_da` + `15 s` dark rest.
  - **100% Blind Evaluation (`S = 34.0`):** Zero exposure to any Dan (`dan_alpha`, `dan_beta`, `dan_gamma`, `dan_delta`, `dan_epsilon`, `dan_zeta_emik` — legacy 3rd-Pack Zeta permanently retired). Every run passes pre/post `5 s` quiet/live rest (`[0, 0, 0, 0]`), `visual_off` (`0` presses), `0 / 1,303` runaway DNs ($\le 50\text{ Hz}$), and `0` frozen weight drift.

---

## 7. Complete Quantitative Results (`v2`, Strict 1-Ch `global_da`, `S = 34`)

### 7.1 Master 6-Dan Blind Matrix

| Model (`v2` Option B, 1-Ch `global_da`) | Alpha | Beta | Gamma | Delta | Epsilon | Emik Zeta | 6-Dan Mean | Clears | `5 s` Rest / `vis_off` | Runaway DNs |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **Level 1** · Living Fly (`motor`) | **99.77%** | **99.67%** | **99.25%** | **99.02%** | **97.56%** | 95.64% | **98.49%** | **5/6** | `0` / `0` | `0 / 1,303` (`≤23.4 Hz`) |
| **Level 2** · Audiovisual (`motor`) | **99.78%** | **99.59%** | **99.18%** | **99.09%** | **97.52%** | 95.61% | **98.46%** | **5/6** | `0` / `0` | `0 / 1,303` (`≤24.7 Hz`) |
| **Level 3** · Vision-Only (`motor`) | **99.81%** | **99.68%** | **99.26%** | **99.30%** | **98.00%** | 95.12% | **98.53%** | **5/6** | `0` / `0` | `0 / 1,303` (`≤23.5 Hz`) |
| **Level 4** · Compact Brain + `SixLegs` (`motor`) | **97.90%** | **97.25%** | **96.39%** | 93.57% | 83.31% | 80.49% | **91.48%** | **3/6** | `0` / `0` | N/A *(4 DNs)* |
| **Level 5** · Compact Brain + `1D` (`motor`) | **99.00%** | **98.71%** | **98.71%** | **98.54%** | **96.29%** | 95.25% | **97.75%** | **5/6** | `0` / `0` | N/A *(4 DNs)* |
| **Level 1** · Living Fly (`mb_necessity`) | 79.85% | 79.26% | 77.75% | 76.99% | 74.47% | 70.90% | **76.54%** | `0/6` | `0` / `0` | `0 / 1,303` (`≤23.4 Hz`) |

### 7.2 Key Single-Variable Ablation Findings
1. **Whole Brain vs. Compact Brain on Identical `23.6k` MANC + `SixLegs` (`L4 → L3`):** The compact `~1,030`-neuron brain (`L4`) fires `~1.04` DN spikes/note (`11,221` spikes across `10,824` Emik Zeta notes) — sufficient for a weightless 1D switch (`L5`: `95.25%` Zeta) and for clearing `Alpha–Gamma` (`96.39–97.90%`, `0` excess) on `SixLegs`, but under-driving `T2` fast motor cohorts on high-NPS jacks (`80.49%` Zeta, `pk = [356, 764, 333, 576]`). Replacing *only* the compact brain with the full `139,248`-neuron FlyWire brain (`L4 → L3`, identical legs) lifts 6-Dan mean **`+7.05 pp`** (`91.48% → 98.53%`, `3/6 → 5/6` clears) and Emik Zeta **`+14.62 pp`** (`80.49% → 95.12%`).
2. **Biomechanical Arista Audition (`L3 → L2`):** Adding live MP3 mechanical-arista `JO-A/B` spikes raises Emik Zeta **`+0.49 pp`** (`95.12% → 95.61%`), driven by a **`+3.05 pp` gain on Emik Zeta Jack** (`89.23% → 92.28%`, cutting `K3` misses `107 → 82`).
3. **Multimodal World Resilience (`L2 → L1`):** Adding `4,056` live DoOR 2.0/gustatory/wind/touch afferents costs **`0.00 pp`** across all 6 marathons (`98.46% → 98.49%`, `Emik Zeta 95.61% → 95.64%`), with `0` rest presses and `0 / 1,303` runaway DNs.
4. **Causal Mushroom-Body Learning Under Strict 1-Ch `global_da` (`mb_necessity`):** On the 6-map `S = 28` open pool (`04_cc_omega`, `01_aiae_nm`, `05_fd_another`, `13_lagtrain_delayed`, `06_cc_insane`, `15_cyber_inductance_nb4_11x`), mean accuracy rises from `65.20%` Naive → **`80.40%` Frozen (`+15.20 pp`)**, and on `04_cc_omega` reaches **`82.89%`** vs. `54.71%` `mb_ablated` (**`+28.18 pp` causal MB gap**).
5. **1-Channel `global_da` vs. Multi-Channel `compartment_da`:** Restricting dopamine to one animal-wide broadcast reduces `mb_necessity` 6-map accuracy by only `-2.08 pp` (`90.28% → 88.20%` in `stage3-mb-necessity-001`) and Level 5 blind 6-Dan mean by `-0.64 pp` (`98.39%` `v1 comp_da` → `97.75%` `v2 global_da`).

### 7.3 Per-Dan Archetype, Miss Distribution & Timing (`Level 1 v2 motor`)

| Blind Dan (`S = 34`) | OD9 Acc | Misses | `[K0, K1, K2, K3]` | Excess | Timing (`mean ± std ms`) | $\Delta\text{Rot}$ | Jack | Tech | Speed | Stamina |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Alpha** | **99.77%** CLR | `6` | `[1, 0, 3, 2]` | `0` | `+6.52 ± 6.03` | `+52.46 pp` | `99.43%` | `99.73%` | `99.91%` | `99.93%` |
| **Beta** | **99.67%** CLR | `9` | `[1, 0, 8, 0]` | `1` | `+6.73 ± 6.44` | `+54.32 pp` | `99.64%` | `99.65%` | `99.82%` | `99.59%` |
| **Gamma** | **99.25%** CLR | `49` | `[12, 6, 20, 11]` | `0` | `+7.80 ± 6.42` | `+49.24 pp` | `99.04%` | `98.62%` | `98.89%` | `99.80%` |
| **Delta** | **99.02%** CLR | `66` | `[1, 14, 40, 11]` | `3` | `+8.30 ± 7.50` | `+47.60 pp` | `97.43%` | `99.30%` | `99.78%` | `99.06%` |
| **Epsilon** | **97.56%** CLR | `172` | `[8, 30, 89, 45]` | `2` | `+10.64 ± 9.56` | `+46.02 pp` | `95.56%` | `97.19%` | `99.66%` | `97.78%` |
| **Emik Zeta** | **95.64%** | `392` | `[31, 86, 200, 75]` | `13` | `+10.86 ± 10.94` | `+43.01 pp` | `91.99%` | `93.75%` | `97.31%` | `97.72%` |

*(Full per-Dan breakdowns for all 9 `v2` and reference models, plus `54` saved `1 ms` key-event logs, are archived in [`results/v2-global-da-alpha-zeta-001/README.md`](../results/v2-global-da-alpha-zeta-001/README.md) and [`master_summary.json`](../results/v2-global-da-alpha-zeta-001/master_summary.json).)*

---

## 8. Explicit Modeling Assumptions, Approximations & Open Boundaries

In the interest of strict scientific transparency, we enumerate every major biological approximation remaining in `FlyNet - Mania v2`:

1. **Modeled Selective Cervical Neck (`modeled_neck = True`):** While descending spikes originate from four real leg-driving FlyWire DNs and traverse the complete `23,665`-neuron MANC VNC, raw unmodified neck connectivity recruits 2-leg walking synergies (`306` stray presses on `04_cc_omega`). Independent 4-key tapping therefore requires selective DN-to-premotor routing across the `5 ms` neck.
2. **Cross-Sex CNS–VNC Bridge & Right-Leg Normalization:** Complete whole-CNS connectomes are not yet unified within one specimen in our current release, so the adult female `FlyWire FAFB v783` brain is bridged to the adult male `MANC v1.2.3` VNC, with `equalize_vnc_right = True` correcting `stage3_cord.py`'s `0.65×` `T1_R` normalization clamp. Future `FlyNet` releases target a single-specimen unified `MaleCNS` connectome.
3. **Single-Compartment Point Neurons in `139k` / `23.6k` Graphs:** Whereas the isolated compact core (`L4–L5`) uses two-compartment `COBA-2C` dendritic shunting, the full `139,248`-neuron brain and `23,665`-neuron VNC use single-compartment point `COBA` LIF units for millisecond-scale CUDA feasibility, omitting active dendritic cable integration and most peptidergic/octopaminergic/tyraminergic neuromodulators beyond `DA`, `5-HT`, and `NO`.
4. **Hybrid Early Vision:** Replacing ~`200,000` individual spiking optic-lobe neurons per fly with pretrained `FlyVis` + `285` biophysical `COBA` optic compartments (`4` lane strips) trades full retinotopic spatial resolution for tractable closed-loop speed.
5. **External Task Reinforcement Proxy & Local Efference Copy:** OD9 timing judgments serve as the external laboratory unconditioned stimulus driving `323` real `PAM/PPL1` DANs; although dopamine itself broadcasts as one global scalar (`global_da`), `Wave2EligiblePlasticity` pairs it with a local ipsilateral motor reafference cascade (`recent_tap → motor_trace`) matching physical DN-to-switch latency (`~85 ms` peak).
6. **Single-Seed `v2` Study & Neuromuscular Speed Ceiling:** Full `v2` 6-Dan Stage 3 sweeps were conducted on a single fixed seed (`0` divergence, deterministic controls); multi-seed variance across independent Stage 3 seeds remains to be mapped. On `Emik Zeta` (`50` peak NPS, `4,014` `<100 ms` same-lane gaps), `~16–20 Hz` Hill-muscle twitch recovery and natural `FAFB v783` `K2 (DNg13_R)` asymmetry remain genuine physical/anatomical ceilings.
7. **Ecological Scope:** Whether a living *Drosophila melanogaster* could acquire 4-key rhythm-game timing under biological behavioral conditioning remains empirically untested.

---

## 9. Primary Literature & Data Sources

1. **Dorkenwald, S. et al. (2024).** Neuronal wiring diagram of an adult brain (*FlyWire FAFB v783*). *Nature*, 634, 124–138. [DOI](https://doi.org/10.1038/s41586-024-07558-y) · [flywire_annotations](https://github.com/flyconnectome/flywire_annotations)
2. **Shiu, P. K. et al. (2024).** A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634, 210–219. [DOI](https://doi.org/10.1038/s41586-024-07763-9) · [Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model)
3. **Cheong, H. S. J. et al. (2024) & Takemura, S. et al. (2023).** Transforming descending input into behavior: The organization of premotor circuits in the *Drosophila* Male Adult Nerve Cord (`MANC v1.2.3`). *eLife* 13:RP96084. [eLife](https://elifesciences.org/reviewed-preprints/96084v2) · [VFB Takemura2023a](https://www.virtualflybrain.org/reports/Takemura2023a) · [GitHub](https://github.com/gmcard/Cheong_et_al_2024_eLife)
4. **Lappalainen, J. K. et al. (2024).** Connectome-constrained networks predict neural activity across the fly visual system (*FlyVis*). *Nature*, 634, 1132–1140. [DOI](https://doi.org/10.1038/s41586-024-07939-3) · [TuragaLab/flyvis](https://github.com/TuragaLab/flyvis)
5. **Ganguly, I., Heckman, E. L. et al. (2024).** Distributed connectivity of visual projection neurons to the *Drosophila* mushroom body. *Nature Communications*, 15. [DOI](https://www.nature.com/articles/s41467-024-49616-z) · [GitHub](https://github.com/ishanigan/visual-inputs-to-mushroom-body)
6. **Handler, A. et al. (2019).** Distinct dopamine receptor pathways underlie the temporal sensitivity of associative learning. *Cell*, 178(1), 60–75. [DOI](https://doi.org/10.1016/j.cell.2019.05.040)
7. **Manoim, J. E. et al. (2022).** Lateral axonal modulation is required for stimulus-specific olfactory conditioning in *Drosophila* (`mAChR-B`). *Current Biology*, 32, 4438–4450. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9613607/) · [GitHub](https://github.com/NawrotLab/KC_KC_lateral_interactions)
8. **Braun, J. et al. (2024).** Descending networks transform command signals into population motor control. *Nature*, 630, 686–694. [DOI](https://www.nature.com/articles/s41586-024-07523-9) · [NeLy-EPFL/dn_networks](https://github.com/NeLy-EPFL/dn_networks)
9. **Münch, D. & Galizia, C. G. (2016).** DoOR 2.0 — Comprehensive mapping of *Drosophila melanogaster* odorant responses. *Scientific Reports*, 6, 21841. [DOI](https://doi.org/10.1038/srep21841) · [DoOR.data](https://github.com/ropensci/DoOR.data)
10. **Molina-Obando, S. et al. (2019); Haag, J. et al. (2016/2017); Gruntman, E. et al. (2018); Joesch, M. et al. (2008); Juusola, M. et al. (2017); Göpfert, M. C. & Robert, D. (2001/2002); Nadrowski, B. et al. (2008); Aso, Y. et al. (2019); Papadopoulou, M. et al. (2011); Lin, A. C. et al. (2014).** Core sensory, EMD, audition, graded-interneuron, and `NO/cGMP` biophysical parameterizations cited verbatim in module docstrings under `synapses/`.
11. **MuJoCo & osu!lazer:** [MuJoCo Modeling](https://mujoco.readthedocs.io/en/stable/modeling.html) · [ppy/osu](https://github.com/ppy/osu)
