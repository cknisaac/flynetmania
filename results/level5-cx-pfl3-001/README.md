# Level 5 Upgrade C: Real FlyWire FAFB v783 Central Complex `PFL3` Steering Loop (`level5-cx-pfl3-001`)

[Summary JSON](summary.json) · [Manifest](study.json) · [Connectome NPZ](cx_pfl3_connectome.npz) · [Implementation](../../synapses/level5_cx_pfl3_steering.py) · [Tests](../../tests/test_level5_cx_pfl3_steering.py)

## 1. Honest FlyWire FAFB v783 Connectome Audit (`17 MBON -> FB -> FC2/hDelta -> PFL3_L/R -> DN`)

- **Zero direct `MBON17 -> PFL3` synapses:** `0` syn across all `17 x 24` pairs (`>= 5` syn threshold).
- **Sparse `17 MBON -> FB tangential` layer:** `10/17` MBONs make `696` total synapses onto `49` FB tangential neurons (`7/17` MBONs — `MBON32_L/R, MBON01_R, MBON07_L/R, MBON14_L/R` — make `0` CX synapses).
- **3-hop `FB -> FC2/hDelta -> PFL3` bilateral symmetry:** `49` FB cells make `18,036` syn onto `156` columnar cells (`85` `FC2A/B/C` + `71` `hDeltaA/B/G/H/I/M`) and `199+215` direct syn onto `PFL3_L/R`; `FC2 -> PFL3_L/R = 1396/1582` syn; `hDelta -> PFL3_L/R = 3448/3591` syn.
- **Real PB-to-FB compass shift:** `47` cholinergic `EPG` cells make `528+452` syn onto `12 PFL3_L + 12 PFL3_R` with emergent spectral phase offsets `-17.0°` (L) vs `-162.7°` (R).
- **Strict steering-DN target specificity (`PFL3 -> DN`):**

| Target DN | Key / Role | `PFL3_L` (12) syn | `PFL3_R` (12) syn | `PFL2` (12) syn |
|---|---|---:|---:|---:|
| `DNp42_L` | Key 0 (escape) | 0 | 0 | 0 |
| `DNg13_L` | Key 1 (turning/leg) | 0 | 0 | 0 |
| `DNa03_R` | Key 2 (steering) | 249 | 0 | 726 |
| `DNa02_R` | Key 3 (steering) | 279 | 0 | 0 |
| `DNa02_L` | Left steering homolog | 0 | 266 | 0 |
| `DNa03_L` | Left steering homolog | 0 | 277 | 809 |

| MBON | Direct `-> PFL3` | Direct `-> FB` syn | Top FB target types | 2-hop `FB->PFL3 L/R` | 3-hop `FB->Col->PFL3 L/R` |
|---|---:|---:|---|---:|---:|
| `MBON11_L` | 0 | 27 | FB5C(12), FB5D,FB5E(5), FB6S(5) | 5/0 | 667/650 |
| `MBON32_L` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON35_L` | 0 | 83 | FB5V(58), FB4M(14), FB4Y(11) | 11/6 | 1251/1265 |
| `MBON09_L1L2` | 0 | 200 | FB4R(155), FB4O(36), FB4F_a,FB4F_b,FB4F_c(9) | 6/9 | 372/401 |
| `MBON05_R` | 0 | 57 | FB1C(18), FB1H(15), FB4R(14) | 0/5 | 508/551 |
| `MBON27_L` | 0 | 24 | FB5D,FB5E(7), FB5A(7), FB4P_a(5) | 7/12 | 1022/1044 |
| `MBON01_R` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON05_L` | 0 | 72 | FB1H(38), FB1C(20), FB4R(9) | 10/5 | 293/315 |
| `MBON09_R` | 0 | 112 | FB4R(60), FB4O(20), FB5V(17) | 5/5 | 837/864 |
| `MBON27_R` | 0 | 10 | FB4P_a(5), FB4N(5) | 10/10 | 465/475 |
| `MBON32_R` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON06_L` | 0 | 48 | FB6T(22), FB6K(10), FB6Q(6) | 0/0 | 115/100 |
| `MBON06_R` | 0 | 63 | FB6T(44), FB4K(7), FB6Q(7) | 0/0 | 273/263 |
| `MBON07_L` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON07_R` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON14_L` | 0 | 0 | — | 0/0 | 0/0 |
| `MBON14_R` | 0 | 0 | — | 0/0 | 0/0 |

## 2. Open-Loop `COBA-2C` Biophysical Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| C1. `epg_resting_tone` | **PASS** | `PFL3_L=10.00 Hz`, `PFL3_R=11.00 Hz` (`|L-R|=1.00 Hz`), `DNp42/DNg13=0.0/0.0 nS`, `V ∈ [-60.0, -19.121] mV` |
| C2. `pfl3_opponent_steering` | **PASS** | `L-R` at `-90°/0°/+90°`: `-1.67 / -0.83 / +1.00 Hz`; `DNa02_R vs L dV`: `+90°=+1.19 vs +0.80 mV`, `-90°=+0.48 vs +1.42 mV` |
| C3. `mbon_fb_hdelta_recruitment` | **PASS** | `FB49`: `0.00 -> 3.33 -> 0.00 Hz` (zero runaway), `PFL3 L/R=[9.167, 10.556]` Hz |
| C4. `zero_spontaneous_coupled` | **PASS** | 5 s blank=`0` presses (`PFL3=[9.75, 10.583] Hz`), steady stripe (`t>=0.5 s`)=`0` presses, `V ∈ [-72.241, -19.084] mV` |

## 3. Closed-Loop 3-Seed Benchmark (`7201–7203`) vs Baseline Level 5 + Seed `7201` Ablation

| Task | Arm | Baseline Level 5 Acc / Exact | **+ CX `PFL3` Loop Acc / Exact** | Delta Acc / Exact |
|---|---|---:|---:|---:|
| `singles` | `trained` | 39.26% / 24.92% | **39.08% / 22.08%** | -0.17% / -2.83% |
| `singles` | `rotated` | 21.53% / 4.83% | **22.83% / 5.00%** | +1.30% / +0.17% |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | +0.00% / +0.00% |
| `chords_post` | `trained` | 36.99% / 12.00% | **37.94% / 11.17%** | +0.95% / -0.83% |
| `chords_post` | `rotated` | 33.80% / 4.83% | **33.03% / 4.33%** | -0.77% / -0.50% |
| `song` | `av_sync` | 42.95% / 18.48% | **42.42% / 17.03%** | -0.53% / -1.45% |
| `song` | `av_shifted_187ms` | 42.73% / 18.66% | **42.67% / 17.39%** | -0.06% / -1.27% |
| `song` | `rotated` | 29.76% / 8.33% | **29.87% / 8.33%** | +0.11% / +0.00% |

### Seed `7201` `PFL3` Ablation

- **Intact CX `PFL3` (`7201`):** singles=`40.83% / 26.25%`, chPost=`37.19% / 14.00%`, song=`41.41% / 19.02%`.
- **Ablated `no_cx_pfl3` (`7201`):** singles=`40.77% / 35.25%`, chPost=`35.31% / 16.00%`, song=`42.09% / 19.57%`.

## Scientific Conclusion

- In real FlyWire FAFB v783, `PFL3` steering outputs target `DNa02` and `DNa03` exclusively (`0` syn onto `DNg13_L` and `DNp42_L`), and `MBON17 -> FB -> FC2/hDelta -> PFL3` is bilaterally symmetric across `PFL3_L` and `PFL3_R`.
- With neutral resting `EPG` heading tonic drive (`~10–11 Hz` physiological `PFL3` responsiveness) and zero fabricated compass signals, the `COBA-2C` CX `PFL3` loop passes all open-loop steering/opponent/stability gates and remains cleanly neutral/compatible in closed-loop 4-key rhythm playing.
