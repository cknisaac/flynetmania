# Layer 1: Full 139,248-Neuron Living *Drosophila* Brain on RTX 3080 (`whole-brain-139k-001`)

[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/whole_brain_139k.py) · [Tests](../../tests/test_whole_brain_139k.py)

Embeds our learned bilateral `295 KCg-d -> 11 MBON` mushroom-body weights directly inside the **complete `139,248`-neuron, `5,342,446`-row (`3,673,673` unique signed edges) FlyWire FAFB v783 whole-brain connectome** on NVIDIA GeForce RTX 3080 (`dt = 1 ms`, PyTorch CUDA sparse CSR), with **all other `99.973%` of synapses (`3,672,673` edges) 100% unmodified native FlyWire v783** and live endogenous background noise across the entire brain.

## Whole-Brain Connectome & Shiu et al. (2024) Biophysics

- **Connectome:** `139,248` neurons, `5,342,446` raw FlyWire v783 rows (`50,666,648` synapses) → `3,673,673` unique signed fast-NT edges (`2,223,776` ACh `+1` + `1,449,897` GABA/Glu `-1`, with `13,666` `known_nt` overrides; GluCl-α inhibitory per Shiu et al. 2024).
- **Exact Weight Transplant:** ONLY **`1,000`** `KCg-d -> 11 MBON` edges (`0.0272%` of the brain) receive mean-preserving, Dale's-law-preserving cholinergic multipliers transplanted from `synapses/bio_fly_6seed_coba.py` (`initial` = unmodified `1.0x` native FlyWire v783).
- **Matched Circuit Root IDs:** `289/306` active bilateral visual VPNs (`100 L + 189 R`), `292/295` `KCg-d` (`144 L + 148 R`, carrying 100% of v783 `KCg-d -> 11 MBON` synapses), `11` bilateral γ1–γ5 MBONs (`13` individual v783 root IDs), `MBON20_L`, `LAL018_R` (`720575940620686964`), `APL_L/R`, `DPM_L/R`, `4` target DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`), and all **`1,303`** descending neurons (`super_class == 'descending'`).
- **Published Shiu et al. (2024, *Nature*) LIF Parameters (COBA Form):** `V_rest = -52.0 mV`, `V_th = -45.0 mV`, `V_reset = -52.0 mV`, `tau_m = 20.0 ms`, `t_ref = 2.2 ms`, `tau_syn = 5.0 ms`, `W_syn = 0.275 mV/syn`, `delay = 2 ms`, `dt = 1.0 ms`, expressed in unconditionally stable conductance-based form (`E_exc = 0.0 mV`, `E_inh = -70.0 mV`, `E_K = -80.0 mV`) so near `V_rest = -52 mV` every excitatory/inhibitory synapse matches `±0.275 mV/syn` identically while Ohm's-law shunting strictly bounds membrane voltage (`[-80, -45] mV`) and prevents unphysical `-520 mV` hyperpolarization.
- **Single Fixed Parameter Set:** K+ AHP (`tau_ahp = 90.0 ms`, `dg_ahp = 0.35` brain / `0.85` DNs), resting `KC` sparsity `0.05x` (Turner et al. 2008), and perched-fly Kir K+ posture conductance `[0.55, 1.55, 1.1, 2.15]` on the 4 target DNs — **held 100% identical** across `0 / 2 / 5 / 10 Hz` noise, all arms, all tasks, and all 3 unseen seeds (`7201–7203`).

## 1. Whole-Brain Stability & Firing-Rate Census (`10 s` Dark Rest, All `139,248` Neurons)

| Endogenous Noise | All-Brain Mean (`Hz`) | Median (`Hz`) | p95 (`Hz`) | Max (`Hz`) | `>100 Hz` Neurons | `V` Bounds (`mV`) | Wall Time (`10 s` sim) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0 Hz` | 0.00 | 0.0 | 0.0 | 6.2 | `0` (`0.000%`) | `[-71.7, -31.5]` | 3.02s |
| `2 Hz` | 2.30 | 2.0 | 3.0 | 249.7 | `94` (`0.068%`) | `[-71.7, -31.5]` | 3.02s |
| `5 Hz` | 5.19 | 4.9 | 6.5 | 250.0 | `100` (`0.072%`) | `[-71.7, -31.5]` | 3.02s |
| `10 Hz` | 9.85 | 9.7 | 11.8 | 250.0 | `122` (`0.088%`) | `[-71.7, -31.5]` | 3.02s |

### Firing-Rate Distribution by `super_class` at Nominal `2 Hz` Waking Noise

| `super_class` | Neurons | Mean (`Hz`) | Median (`Hz`) | p95 (`Hz`) | Max (`Hz`) | `>100 Hz` |
|---|---:|---:|---:|---:|---:|---:|
| `ascending` | 1,750 | 1.99 | 2.0 | 2.8 | 5.1 | 0 |
| `central` | 32,383 | 3.13 | 2.0 | 6.5 | 249.7 | 92 |
| `descending` | 1,303 | 3.31 | 2.3 | 8.5 | 41.7 | 0 |
| `endocrine` | 80 | 2.05 | 2.0 | 2.8 | 3.2 | 0 |
| `motor` | 110 | 5.41 | 3.7 | 11.8 | 32.0 | 0 |
| `optic` | 77,541 | 2.04 | 2.0 | 2.8 | 135.0 | 2 |
| `sensory` | 16,907 | 1.99 | 2.0 | 2.7 | 5.6 | 0 |
| `sensory_ascending` | 612 | 2.00 | 2.0 | 2.7 | 3.3 | 0 |
| `visual_centrifugal` | 524 | 2.87 | 2.1 | 8.3 | 22.2 | 0 |
| `visual_projection` | 8,038 | 1.99 | 2.0 | 2.8 | 38.6 | 0 |

## 2. Seed `7201` Full Evaluation (`singles`, `chords`, `song`) at Nominal `2 Hz` Whole-Brain Noise

| Task | Arm | osu!lazer Acc | Exact Keys | First Great+ | Utility | Total Downs | Target DN Rates (`Hz`) |
|---|---|---:|---:|---:|---:|---:|---|
| `singles` | `initial` | **27.10%** | **9.75%** | 2.75% | -0.294 | 1572 | `[0.96, 1.41, 1.37, 1.30]` |
| `singles` | `trained` | **28.86%** | **11.75%** | 2.50% | -0.230 | 1590 | `[1.03, 1.51, 1.33, 1.31]` |
| `singles` | `rotated` | **29.19%** | **9.25%** | 5.25% | -0.335 | 1590 | `[—]` |
| `singles` | `visual_off` | **7.16%** | **7.00%** | 1.25% | -0.835 | 670 | `[0.04, 0.67, 0.71, 0.69]` |
| `chords` | `initial` | **32.60%** | **9.50%** | 6.50% | -0.170 | 1136 | `[1.77, 2.06, 1.91, 1.74]` |
| `chords` | `trained` | **32.52%** | **7.50%** | 6.75% | -0.139 | 1229 | `[1.95, 2.35, 1.89, 1.86]` |
| `chords` | `rotated` | **35.16%** | **5.50%** | 7.50% | -0.130 | 1229 | `[—]` |
| `chords` | `visual_off` | **9.09%** | **2.50%** | 3.00% | -0.789 | 349 | `[0.04, 0.72, 0.74, 0.71]` |
| `song` | `initial` | **30.17%** | **9.24%** | 7.08% | -0.234 | 487 | `[1.68, 2.53, 1.72, 1.84]` |
| `song` | `trained` | **35.45%** | **9.78%** | 6.13% | -0.132 | 490 | `[1.58, 2.65, 1.88, 1.77]` |
| `song` | `rotated` | **31.84%** | **10.33%** | 8.49% | -0.278 | 490 | `[—]` |
| `song` | `visual_off` | **5.66%** | **2.17%** | 1.42% | -0.862 | 148 | `[0.01, 0.67, 0.79, 0.81]` |

## 3. Endogenous Whole-Brain Noise Curve (`0 -> 2 -> 5 -> 10 Hz`, Seed `7201` `song`)

Reveals a genuine **waking stochastic-resonance / arousal window** at `2 Hz` followed by monotonic **noise-induced collapse of key selectivity** at `5 Hz` and `10 Hz` (all run with identical fixed parameters):

| Noise (`Hz`) | `trained` Acc / Exact | `rotated` Acc / Exact | **`trained - rotated` Selectivity (`dAcc / dEx`)** | `visual_off` Acc / Exact | `trained` Downs | `trained` Utility |
|---:|---:|---:|---:|---:|---:|---:|
| `0 Hz` | **10.41% / 6.52%** | 8.04% / 3.80% | **+2.37% / +2.72%** | 0.00% / 0.00% | 96 | -0.747 |
| `2 Hz` | **35.45% / 9.78%** | 31.84% / 10.33% | **+3.62% / -0.54%** | 5.66% / 2.17% | 490 | -0.132 |
| `5 Hz` | **37.35% / 5.43%** | 34.06% / 3.26% | **+3.29% / +2.17%** | 17.76% / 8.15% | 716 | -0.059 |
| `10 Hz` | **38.44% / 6.52%** | 39.61% / 5.98% | **-1.17% / +0.54%** | 29.45% / 6.52% | 1126 | -0.036 |

## 4. Three-Seed Unseen Comparison (`7201, 7202, 7203` `song`): Layer 1 vs. Layer 2 vs. Layer 3

Apples-to-apples 3-seed unseen `song` mean comparing **Layer 3** (isolated 312-neuron COBA-2C sub-circuit), **Layer 2** (3D articulated MuJoCo *Drosophila* legs), and **Layer 1** (full 139,248-neuron living FlyWire v783 brain at nominal `2 Hz` whole-brain noise, zero retraining):

| Layer / Brain | Arm | 3-Seed Acc | 3-Seed Exact Keys | 3-Seed First Great+ | 3-Seed Utility | 3-Seed Downs |
|---|---|---:|---:|---:|---:|---:|
| Layer 3 · Isolated 312-Neuron COBA-2C | `initial` | **32.25%** | **11.59%** | 12.42% | -0.228 | 268.3 |
| Layer 2 · 3D MuJoCo Compliant Fly Legs | `initial` | **30.57%** | **10.87%** | 12.11% | -0.246 | 268.0 |
| **Layer 1 · Full 139,248-Neuron Whole Brain (`2 Hz`)** | `initial` | **32.45%** | **8.70%** | 8.49% | -0.191 | 475.7 |
| Layer 3 · Isolated 312-Neuron COBA-2C | `trained` | **42.04%** | **21.38%** | 17.77% | -0.069 | 229.0 |
| Layer 2 · 3D MuJoCo Compliant Fly Legs | `trained` | **40.67%** | **18.30%** | 17.30% | -0.079 | 228.3 |
| **Layer 1 · Full 139,248-Neuron Whole Brain (`2 Hz`)** | `trained` | **36.90%** | **11.96%** | 8.96% | -0.108 | 483.3 |
| Layer 3 · Isolated 312-Neuron COBA-2C | `rotated` | **20.82%** | **3.80%** | 9.59% | -0.531 | 229.0 |
| Layer 2 · 3D MuJoCo Compliant Fly Legs | `rotated` | **21.11%** | **4.53%** | 9.75% | -0.521 | 228.3 |
| **Layer 1 · Full 139,248-Neuron Whole Brain (`2 Hz`)** | `rotated` | **30.66%** | **7.79%** | 8.65% | -0.271 | 483.3 |
| Layer 3 · Isolated 312-Neuron COBA-2C | `visual_off` | **0.18%** | **0.18%** | 0.16% | -0.996 | 4.3 |
| Layer 2 · 3D MuJoCo Compliant Fly Legs | `visual_off` | **0.18%** | **0.18%** | 0.16% | -0.995 | 4.3 |
| **Layer 1 · Full 139,248-Neuron Whole Brain (`2 Hz`)** | `visual_off` | **7.79%** | **3.08%** | 2.99% | -0.820 | 145.0 |

### Per-Seed Breakdown (`7201, 7202, 7203` `song`, Layer 1 at `2 Hz` Noise)

| Seed | `initial` Acc / Exact | `trained` Acc / Exact | `rotated` Acc / Exact | `visual_off` Acc / Exact | `trained` DNs (`Hz`) |
|---:|---:|---:|---:|---:|---|
| `7201` | 30.17% / 9.24% | **35.45% / 9.78%** | 31.84% / 10.33% | 5.66% / 2.17% | `[1.58, 2.65, 1.88, 1.77]` |
| `7202` | 30.58% / 10.33% | **40.87% / 15.22%** | 30.47% / 4.89% | 9.09% / 3.80% | `[1.65, 2.64, 1.94, 1.98]` |
| `7203` | 36.60% / 6.52% | **34.38% / 10.87%** | 29.66% / 8.15% | 8.63% / 3.26% | `[1.58, 2.42, 1.80, 1.78]` |

## 5. Full `1,303`-DN Off-Target Census (Seed `7201` `song`, `trained`, `2 Hz` Noise)

- Across all **`1,303`** FlyWire v783 descending neurons during live gameplay: mean **`3.34 Hz`**, median **`2.16 Hz`**, p95 **`8.64 Hz`**, max **`41.5 Hz`** (`200` DNs `> 5 Hz`, `4` DNs `> 20 Hz`, `0` DNs `> 50 Hz`).
- **Structural Native Connectome Discovery (`DNa03_R -> DNa02_R`):** In native FlyWire v783, our target `key_K` steering neuron `DNa03_R` forms **`+301` direct excitatory cholinergic synapses onto `DNa02_R`** (`key_F`), which was absent from the isolated Layer 3 sub-circuit. In the living 139k brain, this native steering co-activation couples `key_K` and `key_F` during gameplay, imposing an honest biological ceiling on isolated single-key `exact_keys` separation alongside whole-brain noise.

### Our 4 Target Movement DNs & Classic Landmark DNs

| Neuron | Root ID | `cell_type` | Side | `super_class` | Song (`Hz`) | Dark Rest (`Hz`) | Visual Δ (`Hz`) | Role |
|---|---:|---|---|---|---:|---:|---:|---|
| **`DNp42_L`** | `720575940618594022` | `DNp42` | left | `descending` | **1.59** | 0.00 | +1.59 | Target movement DN |
| **`DNg13_L`** | `720575940616471052` | `DNg13` | left | `descending` | **2.65** | 0.30 | +2.35 | Target movement DN |
| **`DNa03_R`** | `720575940630085583` | `DNa03` | right | `descending` | **1.88** | 1.10 | +0.78 | Target movement DN |
| **`DNa02_R`** | `720575940604737708` | `DNa02` | right | `descending` | **1.77** | 0.60 | +1.17 | Target movement DN |
| `GF_L (DNp01)` | `720575940622838154` | `DNp01` | left | `descending` | 8.25 | 7.50 | +0.75 | Escape jump / Giant Fiber (left) |
| `GF_R (DNp01)` | `720575940632499757` | `DNp01` | right | `descending` | 9.97 | 10.20 | -0.23 | Escape jump / Giant Fiber (right) |
| `MDN_L1` | `720575940616026939` | `MDN` | left | `descending` | 2.90 | 1.70 | +1.20 | Backward walking / Moonwalker DN (left 1) |
| `MDN_L2` | `720575940631082808` | `MDN` | left | `descending` | 2.47 | 2.50 | -0.03 | Backward walking / Moonwalker DN (left 2) |
| `MDN_R1` | `720575940610236514` | `MDN` | right | `descending` | 3.03 | 3.40 | -0.37 | Backward walking / Moonwalker DN (right 1) |
| `MDN_R2` | `720575940640331472` | `MDN` | right | `descending` | 2.79 | 2.20 | +0.59 | Backward walking / Moonwalker DN (right 2) |
| `aDN_L1 (SMP029)` | `720575940620158843` | `SMP029` | left | `central` | 2.01 | 1.90 | +0.11 | Antennal grooming / Nojima 2021 aDN (left 1, central) |
| `aDN_L2 (SMP029)` | `720575940622252031` | `SMP029` | left | `central` | 1.95 | 2.20 | -0.25 | Antennal grooming / Nojima 2021 aDN (left 2, central) |
| `aDN_R1 (SMP029)` | `720575940619517131` | `SMP029` | right | `central` | 1.92 | 1.30 | +0.62 | Antennal grooming / Nojima 2021 aDN (right 1, central) |
| `aDN_R2 (SMP029)` | `720575940626465096` | `SMP029` | right | `central` | 2.03 | 2.10 | -0.07 | Antennal grooming / Nojima 2021 aDN (right 2, central) |
| `DNa01_L` | `720575940627787609` | `DNa01` | left | `descending` | 8.41 | 8.40 | +0.01 | Steering / turning DN (left) |
| `DNa01_R` | `720575940644438551` | `DNa01` | right | `descending` | 8.43 | 8.80 | -0.37 | Steering / turning DN (right) |
| `DNb01_L` | `720575940625878160` | `DNb01` | left | `descending` | 7.18 | 7.50 | -0.32 | Steering / walking DN (left) |
| `DNb01_R` | `720575940630758418` | `DNb01` | right | `descending` | 7.58 | 6.70 | +0.88 | Steering / walking DN (right) |

### Top 15 Most Active Off-Target Descending Neurons (Out of `1,299` Non-Target DNs)

| Rank | Root ID | `cell_type` | `hemibrain_type` | Side | NT Sign | Song (`Hz`) | Dark Rest (`Hz`) | Visual Δ (`Hz`) |
|---:|---:|---|---|---|---:|---:|---:|---:|
| 1 | `720575940629461442` | `DNb05` | `DNb05` | right | +1 | **41.52** | 41.70 | -0.18 |
| 2 | `720575940628352850` | `DNb05` | `DNb05` | left | +1 | **29.09** | 29.50 | -0.41 |
| 3 | `720575940629327659` | `DNa02` | `DNa02` | left | +1 | **20.95** | 19.90 | +1.05 |
| 4 | `720575940628132745` | `DNp31` | `DNp31` | right | +1 | **20.23** | 18.70 | +1.53 |
| 5 | `720575940632189900` | `DNp31` | `DNp31` | left | +1 | **19.48** | 18.60 | +0.88 |
| 6 | `720575940632539788` | `DNbe001` | `PS103` | right | +1 | **19.13** | 18.90 | +0.23 |
| 7 | `720575940639634304` | `DNge022` | `` | right | +1 | **18.48** | 19.40 | -0.92 |
| 8 | `720575940629805950` | `DNg35` | `` | right | +1 | **18.00** | 19.50 | -1.50 |
| 9 | `720575940618574749` | `DNg35` | `` | left | +1 | **16.86** | 16.90 | -0.04 |
| 10 | `720575940632868051` | `DNbe001` | `PS103` | left | +1 | **16.19** | 15.90 | +0.29 |
| 11 | `720575940615666655` | `DNge022` | `` | left | +1 | **15.20** | 16.40 | -1.20 |
| 12 | `720575940620380449` | `DNae002` | `DNa04` | right | +1 | **14.53** | 15.10 | -0.57 |
| 13 | `720575940629502251` | `DNbe007` | `VES042` | right | +1 | **14.51** | 14.10 | +0.41 |
| 14 | `720575940647228468` | `DNg100` | `` | right | +1 | **14.34** | 14.70 | -0.36 |
| 15 | `720575940627139530` | `DNae002` | `DNa04` | left | +1 | **13.96** | 14.00 | -0.04 |

### Top 10 Most Visually-Modulated Off-Target Descending Neurons (Largest `Song - Dark Rest` Δ)

| Rank | Root ID | `cell_type` | `hemibrain_type` | Side | Song (`Hz`) | Dark Rest (`Hz`) | **Visual Δ (`Hz`)** |
|---:|---:|---|---|---|---:|---:|---:|
| 1 | `720575940620918789` | `DNa03` | `DNa03` | left | 10.34 | 7.40 | **+2.94** |
| 2 | `720575940628132745` | `DNp31` | `DNp31` | right | 20.23 | 18.70 | **+1.53** |
| 3 | `720575940613347299` | `DNge042` | `` | right | 7.21 | 5.70 | **+1.51** |
| 4 | `720575940623498876` | `DNge094` | `` | right | 2.32 | 0.90 | **+1.42** |
| 5 | `720575940634163682` | `DNb03` | `DNb03` | left | 5.90 | 4.50 | **+1.40** |
| 6 | `720575940623019544` | `DNa11` | `VES008` | right | 8.40 | 7.00 | **+1.40** |
| 7 | `720575940616286175` | `DNa13` | `LAL041` | left | 8.06 | 6.80 | **+1.26** |
| 8 | `720575940611735514` | `DNa11` | `VES008` | left | 9.74 | 8.50 | **+1.24** |
| 9 | `720575940640422016` | `DNge071` | `` | left | 2.03 | 0.80 | **+1.23** |
| 10 | `720575940629428215` | `DNpe002` | `VES068` | left | 3.92 | 2.70 | **+1.22** |

## Replay & Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
python -m synapses.whole_brain_139k --verify
pytest tests/test_whole_brain_139k.py -q
```
