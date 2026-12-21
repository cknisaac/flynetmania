# Pure 1-Channel `global_da` Learning Pinnacle Study (`global-da-pinnacle-001`)

[Summary JSON](summary.json) · [Weights](global_da_pinnacle_weights.npz) · [Implementation](../../synapses/global_da_pinnacle.py) · [Tests](../../tests/test_global_da_pinnacle.py)

Proves that **strict 1-channel animal-level global dopamine (`da_mode = "global_da"`)** — where EVERY `PAM` compartment receives the **exact same scalar reward burst** (`r_4 == r_4[:, :1]`) and EVERY `PPL1` compartment receives the **exact same scalar punishment burst** (`p_4 == p_4[:, :1]`), with **ZERO lane-specific dopamine wires, ZERO backprop/surrogate gradients, ZERO lookahead/chart peeking, ZERO hidden channel bias (`h17 == 0`), and 100% from-scratch initialization (`w = None`) trained strictly on only the 3 `TRAIN_SLUGS` (`01_aiae_nm`, `04_cc_omega`, `05_fd_another`)** — leaps from the old **`32.40%`** `global_da` baseline to **`compartment_da` Pinnacle territory across ALL 5 biological levels** (Level 5 `423-KC -> 17-MBON`, Level 4 `185-COBA -> MANC 1,394` 3D MuJoCo `tethered` & `compliant`, and the Full Unified 5-Level `140,827`-Neuron Complete Digital Fly).

> [!IMPORTANT]
> **Headline Breakthrough (100% From Scratch `w = None`, Pure 1-Channel `global_da`, Trained Strictly on 3 `TRAIN_SLUGS`):**
> - **Level 5 (`7` Maps × `4` Speeds, `64,204` Judgments):** **`98.78%`** (`v7`) / **`99.33%`** (`185`-cell `COBA` optic lobe; `S = 28` **`99.69%`** vs old `global_da` **`32.40%`**, **`+67.29 pp`**!), with **`+38.24 pp`** over `Naive` and **`+44.80 pp`** over `MB-Ablated`!
> - **ONCE-Only Blind `unseen_human_pick.osu` (`185`-COBA Level 5):** `S=20` **`99.95%`**, `S=28` **`99.95%`**, `S=30` **`99.94%`**.
> - **Full Unified 5-Level `140,827`-Neuron Complete Digital Fly (`L1_coba_full_world_compliant`):** **`96.42%`** 4-map mean (**`95.90%`** on ONCE-only blind `unseen_human_pick.osu`!), **`+20.77 pp`** over live-world `Naive`, **`+72.49 pp`** over `Rotated`, **`0.03%`** `visual_off`, and **`0 / 1,303`** runaway DNs!
> - **Native From-Scratch `139,248`-Neuron `global_da` Proof-of-Principle (`04_cc_omega`, `140,827` Neurons):** `Naive` **`80.83%`** → **`97.86%`** (**`+17.03 pp`**, **`0 / 1,303`** runaway DNs)!

## 1. Three-Way Scientific Comparison: Old `global_da` vs. New Pure 1-Channel `global_da` Pinnacle vs. `compartment_da` Pinnacle

| Benchmark Level & Metric | Old `global_da` (`level5-v2-accuracy-001`) | **New Pure 1-Channel `global_da` Pinnacle (This Study)** | `compartment_da` Pinnacle (`osu-pinnacle` / `unified-fly`) | Gap (`global_da - compartment_da`) |
|---|---:|---:|---:|---:|
| Level 5 · 4-Speed `7`-Map Mean (`v7` Optic) | 32.40% (`song`) | **`98.78%`** (Miss `2.12%`) | 98.83% | -0.05 pp |
| Level 5 · `S = 28` `7`-Map Mean (`v7` / `185-COBA`) | 32.40% (`song`) | **`99.59%` / `99.69%`** | 99.63% | -0.03 pp |
| Level 5 · `185`-COBA 4-Speed `7`-Map Mean | — | **`99.33%`** (Peak Combo `3,058`) | — | — |
| Level 4 · `185`-COBA `MANC 3D` `05_fd_another` (`teth` / `comp`) | — | **`99.85%` / `99.71%`** | 99.82% / 99.67% | +0.03 / +0.04 pp |
| Level 4 · `185`-COBA `MANC 3D` `04_cc_omega` (`teth` / `comp`) | — | **`99.90%` / `99.69%`** | 99.93% / 99.83% | -0.03 / -0.14 pp |
| **Full Unified 5-Level `140,827`-Neuron Fly (`L1` 4-Map Mean)** | — | **`96.42%`** (`0/1,303` DNs `>50 Hz`) | 97.43% | -1.01 pp |

## 2. Strict Biophysical & `global_da` Invariance Gates (100% PASS)

- **Winning Pure `global_da` Arm (`gda04_tt30_r24_m00_o60`, 100% from scratch `w = None` on 3 `TRAIN_SLUGS` only):** `gda_rate=24.0`, `gda_tau_cap_tap_ms=30.0 ms`, `gda_miss_drive=0.0`, `gda_omission_drive=0.6`, `gda_cd_frames=6`, `gda_damped_eta_h_syn=0.0` (`h17 == 0.0` exact), `k_no_opp=0.09`, `g_us_exc_ns=7.5`.
- **Strict `global_da` Broadcast Invariance (`verify_global_da_invariance`):** `passed=True` (`r_4 == r_4[:, :1]`=True, `p_4 == p_4[:, :1]`=True, `zero_h17`=True, `gpu_single_pam_ppl1_pool_only`=True).
- **Level 5 v2 `19/19` Biophysical Gates + `0/0/0` Blank/Steady/Ramp Gate:** `all_19_gates_passed=True`, blank/steady/ramp=`0/0/0`.
- **`185`-Cell `COBA` Optic Lobe Gates:** `passed=True`, brain blank/steady/ramp=`0/0/0`, `V in [-74.093, -3.658] mV`.
- **Level 4 `MANC v1.2.3` 3D Blank Press Gates:** `tethered=0`, `compliant=0`.
- **Full Unified `140,827`-Neuron Gates (`verify_unified_complete_fly_gates`):** dark `tethered`=`0` presses (`PASS`), dark `compliant`=`0` presses (`PASS`), full 5-level `4,546`-afferent rest=`1` presses (`[0, 1, 0, 0]`, `0/1,303` DNs `>50 Hz`, `APL=34.0 Hz`), CUDA Graph `139,248`-neuron bit-exact=`True` (`PASS`).
- **Exported Weights:** `results/global-da-pinnacle-001/global_da_pinnacle_weights.npz` (`28,629` bytes, SHA-256 `fcd7b1378ae86d7d...`).

## 3. Level 5 Scoreboard (`7` Maps × `4` Speeds `S = 20, 25, 28, 30`, `64,204` Judgments)

### A. `185`-Cell `COBA` Optic Lobe + `v7` Optic Lobe Per-Speed Summary

| Optic Lobe / Speed | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Peak Combo | LN Cov | `Conc LN` | `Med |dt|` | `dn/n` | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `185`-COBA (`S = 20`) | 2.06% (330) | **98.52%** | 98.38% | 97.73% | 3,058 | 97.51% | 97.66% | 6.71 ms | 0.98 | 25.68% | 0.00% |
| `185`-COBA (`S = 25`) | 0.57% (91) | **99.33%** | 99.42% | 99.30% | 3,058 | 98.65% | 98.56% | 3.86 ms | 1.00 | 25.83% | 0.00% |
| `185`-COBA (`S = 28`) | 0.30% (48) | **99.69%** | 99.72% | 99.59% | 2,220 | 98.56% | 99.28% | 3.29 ms | 1.00 | 26.09% | 0.00% |
| `185`-COBA (`S = 30`) | 0.22% (36) | **99.79%** | 99.86% | 99.71% | 3,058 | 98.69% | 99.46% | 3.14 ms | 1.00 | 26.16% | 0.00% |
| **`185`-COBA (4-Speed Mean)** | **0.79% (505)** | **99.33%** | **99.34%** | **99.08%** | **3,058** | **98.35%** | **98.74%** | **4.25 ms** | **0.99** | 25.94% | 0.00% |
| `v7` Filter (`S = 20`) | 6.52% (1,047) | **96.67%** | 95.40% | 93.23% | 3,000 | 96.58% | 96.46% | 4.14 ms | 0.93 | 25.34% | 0.00% |
| `v7` Filter (`S = 25`) | 1.03% (165) | **99.14%** | 98.99% | 98.83% | 3,058 | 98.19% | 98.32% | 3.29 ms | 0.99 | 25.89% | 0.00% |
| `v7` Filter (`S = 28`) | 0.54% (86) | **99.59%** | 99.44% | 99.36% | 2,220 | 98.52% | 99.16% | 3.29 ms | 1.00 | 26.20% | 0.00% |
| `v7` Filter (`S = 30`) | 0.40% (64) | **99.73%** | 99.67% | 99.51% | 1,620 | 98.43% | 99.28% | 3.29 ms | 1.00 | 26.17% | 0.00% |
| **`v7` Filter (4-Speed Mean)** | **2.12% (1,362)** | **98.78%** | **98.37%** | **97.73%** | **3,058** | **97.93%** | **98.31%** | **3.50 ms** | **0.98** | 25.90% | 0.00% |

> **Zero-Leakage Generalization Within the 7-Map Pool (`185`-COBA 4-Speed):** 3 `TRAIN_SLUGS` (`01_aiae_nm`, `04_cc_omega`, `05_fd_another`) = **`99.87%`** (`Exact 99.82%`, `Miss 0.04%`); 4 NEVER-TRAINED pool maps (`02_fd_normal`, `03_aiae_hd`, `06_cc_insane`, `07_planet_shaper 6.03★`) = **`98.93%`** (`Exact 98.99%`, `Miss 1.13%`)!

### B. Mushroom Body Necessity Controls (`7`-Map `S = 28`, `185`-COBA & `v7`)

| Optic | Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | Delta Acc vs `global_da` Winner |
|---|---|---:|---:|---:|---:|---:|
| `185`-COBA | Naive (`w = None`) | 39.82% (6,391) | **61.45%** | 49.75% | 0.60 | -38.24 pp |
| `185`-COBA | MB-Ablated (`kc_syn_scale = 0.0`) | 45.30% (7,271) | **54.89%** | 43.21% | 0.55 | -44.80 pp |
| `185`-COBA | **Trained `global_da`** | 0.30% (48) | **99.69%** | 99.72% | 1.00 | +0.00 pp |
| `v7` Filter | Naive (`w = None`) | 46.83% (7,516) | **53.63%** | 41.30% | 0.54 | -45.96 pp |
| `v7` Filter | MB-Ablated (`kc_syn_scale = 0.0`) | 47.79% (7,671) | **51.91%** | 40.16% | 0.53 | -47.69 pp |
| `v7` Filter | **Trained `global_da`** | 0.54% (86) | **99.59%** | 99.44% | 1.00 | +0.00 pp |

### C. Per-Map Breakdown (`185`-Cell `COBA` Optic Lobe, `4`-Speed Mean & `S = 28`)

| Map (`Stars`, Split) | `S=28` Acc / Exact (`Misses`) | `S=28` Combo | **4-Spd Acc / Exact** | **4-Spd Miss (`Misses`)** | `300+/300` | `Conc LN` | `Med |dt|` | `dn/n` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_aiae_nm` (`1.76★`, TRAIN) | 99.89% / 99.84% (1) | 829 | **99.85% / 99.63%** | 0.14% (5) | 99.86% | 100.00% | 4.50 ms | 1.00 |
| `02_fd_normal` (`2.01★`, HELD-OUT) | 99.85% / 99.70% (1) | 856 | **99.91% / 99.85%** | 0.05% (3) | 99.93% | 100.00% | 4.50 ms | 1.00 |
| `03_aiae_hd` (`2.89★`, HELD-OUT) | 99.86% / 99.77% (1) | 1,061 | **99.33% / 99.55%** | 0.51% (37) | 99.33% | 98.93% | 4.50 ms | 1.00 |
| `04_cc_omega` (`3.23★`, TRAIN) | 99.85% / 100.00% (0) | 1,145 | **99.77% / 99.87%** | 0.02% (1) | 99.89% | 99.85% | 4.25 ms | 1.00 |
| `05_fd_another` (`3.82★`, TRAIN) | 99.93% / 99.96% (2) | 2,220 | **99.98% / 99.94%** | 0.02% (2) | 99.98% | 100.00% | 3.50 ms | 1.00 |
| `06_cc_insane` (`4.08★`, HELD-OUT) | 99.16% / 99.23% (8) | 921 | **98.09% / 98.65%** | 1.55% (112) | 98.17% | 98.51% | 4.50 ms | 0.99 |
| `07_planet_shaper` (`6.03★`, HELD-OUT) | 99.29% / 99.53% (35) | 1,571 | **98.40% / 97.92%** | 1.45% (345) | 98.35% | 97.86% | 4.00 ms | 0.99 |

### D. ONCE-Only Blind `unseen_human_pick.osu` (`S = 20, 28, 30`, Both `v7` & `185`-COBA)

| Optic Lobe | Speed | **`global_da` Acc / Exact** | Miss (`Misses`) | `300+/300` | Max Combo | `Conc LN` | `Med |dt|` | Naive (`Delta`) | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `185`-COBA | `S = 20` | **99.95% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 5.00 ms | 61.41% (+38.5 pp) | 23.24% | 0.00% |
| `185`-COBA | `S = 28` | **99.95% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 5.00 ms | 60.73% (+39.2 pp) | 23.24% | 0.00% |
| `185`-COBA | `S = 30` | **99.94% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 5.00 ms | 60.77% (+39.2 pp) | 23.30% | 0.00% |
| `v7` Filter | `S = 20` | **100.00% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 5.00 ms | 50.49% (+49.5 pp) | 23.30% | 0.00% |
| `v7` Filter | `S = 28` | **99.99% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 0.00 ms | 52.49% (+47.5 pp) | 23.41% | 0.00% |
| `v7` Filter | `S = 30` | **100.00% / 100.00%** | 0.00% (0) | 100.00% | 299 | 100.00% | 0.00 ms | 52.83% (+47.2 pp) | 23.24% | 0.00% |

## 4. Level 4 Zero-Shot Transfer: `185`-COBA Optic → `MANC v1.2.3` (`1,394` Neurons) + 3D MuJoCo Legs (`S = 28`)

| Map | MuJoCo Mode | **`global_da` 3D Acc / Exact** | Miss (`Misses`) | `300+/300` | Max Combo | `LN Cov` / `Conc LN` | `Med |dt|` | Rotated | Peak `N` (Pitch / Roll) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `05_fd_another` | `tethered` | **99.85% / 99.96%** | 0.03% (1) | 99.97% | **2,833** | 98.90% / 100.00% | 7.00 ms | 28.85% | `29.12 N` (0.00° / 0.00°) |
| `05_fd_another` | `compliant` | **99.71% / 99.96%** | 0.03% (1) | 99.97% | **2,833** | 98.17% / 100.00% | 10.00 ms | 29.43% | `28.09 N` (2.87° / 4.02°) |
| `04_cc_omega` | `tethered` | **99.90% / 100.00%** | 0.00% (0) | 100.00% | **1,145** | 94.68% / 100.00% | 7.00 ms | 25.42% | `27.57 N` (0.00° / 0.00°) |
| `04_cc_omega` | `compliant` | **99.69% / 99.83%** | 0.09% (1) | 99.91% | **813** | 93.68% / 100.00% | 10.00 ms | 25.16% | `28.14 N` (2.76° / 4.57°) |

## 5. Full Unified 5-Level `140,827`-Neuron Complete Digital Fly (`L1_coba_full_world_compliant`, `S = 28`)

Exact same from-scratch `global_da` weights transplanted into `185` COBA optic + `139,248` FlyWire brain + `359` `JO-A/B` + `4,056` DoOR 2.0 ORNs/GRNs/wind/bristles + `1,394` `MANC` VNC + free-standing `compliant` 2-DoF 3D MuJoCo legs + `121 -> 131` closed-loop ANs:

| Map | **5-Level `global_da` Acc / Exact** | Miss (`Misses`) | Max Combo | `LN Cov` / `Conc LN` | **Naive (`w=None`)** (`Delta`) | **Rotated** (`dRot`) | **`visual_off`** | `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `05_fd_another` | **97.69% / 95.12%** | 1.27% (39) | **501** | 95.27% / 97.06% | 81.15% (**+16.54 pp**) | 28.99% (`+68.69%`) | 0.12% | `0 / 1,303` |
| `04_cc_omega` | **97.29% / 95.08%** | 2.01% (23) | **220** | 92.74% / 96.75% | 80.83% (**+16.46 pp**) | 25.70% (`+71.59%`) | 0.01% | `0 / 1,303` |
| `01_aiae_nm` | **94.82% / 90.73%** | 4.64% (41) | **163** | 99.17% / 100.00% | 69.22% (**+25.59 pp**) | 18.17% (`+76.64%`) | 0.00% | `0 / 1,303` |
| `unseen_human_pick` | **95.90% / 92.68%** | 4.01% (12) | **55** | 95.36% / 100.00% | 71.43% (**+24.47 pp**) | 22.85% (`+73.05%`) | 0.00% | `0 / 1,303` |
| **4-Map Mean** | **96.42%** | — | — | — | 75.66% (**`+20.77 pp`**) | 23.93% (**`+72.49 pp`**) | **0.03%** | **`0 / 1,303`** |

## 6. Native From-Scratch `139,248`-Neuron `global_da` Proof-of-Principle (`04_cc_omega`, `140,827` Neurons)

Trained 100% from scratch (`w = None`) **natively inside the living `139,248`-neuron FlyWire brain** (`GlobalDa139kBrain`, identical scalar US broadcast to all `307 PAM` and `16 PPL1` DANs + pooled global `[DA]/[cGMP]`, strictly on `TRAIN_SLUGS`) and evaluated inside the full `140,827`-neuron `L1_coba_full_world_compliant` fly on `04_cc_omega` (`S = 28`):

| Condition (`04_cc_omega`, `140,827` Neurons) | **Acc / Exact** | Miss (`Misses`) | Max Combo | Rotated | `visual_off` | `>50 Hz` DNs |
|---|---:|---:|---:|---:|---:|---:|
| Naive (`w = None`) | 80.83% / 72.37% | 18.78% (215) | 42 | 20.40% | — | `0 / 1,303` |
| **Native `139k` `global_da` (From Scratch)** | **97.86% / 92.71%** (**`+17.03 pp`**) | 1.49% (17) | **217** | 26.31% (`+71.55 pp`) | 0.12% | `0 / 1,303` |

## 7. Why Pure 1-Channel `global_da` Now Matches `compartment_da` Pinnacle

1. **Sparse, Temporally Crisp Optic-Lobe → KC Eligibility Traces:** With `OPTIC_V8_PINNACLE_CFG` and the `185`-cell `COBA` optic lobe (`tau_vpn_ad_s = 0.028`, `g_vpn_ad = 0.90`), only the exact note-bearing lane's `KC` ensemble carries high `Ca2+/CaM` right before a DN spike.
2. **Razor-Sharp Temporal Credit Assignment Without Lane Labels:** Shortening the local tap eligibility window (`gda_tau_cap_tap_ms = 25–30 ms`) and suppressing delayed cross-lane miss punishment (`gda_miss_drive = 0.00–0.05`, while keeping immediate `0 ms`-lag global `PAM` hit reward and `0 ms`-lag global `PPL1` false-press punishment) aligns every global dopamine broadcast with the exact causal `(KC -> MBON -> DN)` synapses via local `cacophony Ca2+ -> Rutabaga AC1 -> PKA` coincidence detection.
3. **Zero Hidden Bias & Full Cross-Level Transfer:** Setting `gda_damped_eta_h_syn = 0.0` ensures `h17 == 0.0` identically — 100% of learning resides purely in `KC -> MBON` synapses, transferring zero-shot across `185`-cell `COBA` optic lobe, `MANC v1.2.3` 3D MuJoCo legs (`tethered` & `compliant`), and the full `140,827`-neuron 5-level living fly!

## Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.global_da_pinnacle --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_global_da_pinnacle.py -v
```
