# Pure-Bio Level 5 Closed-Loop Brain (`pure-bio-level5-001`)

[Summary JSON](summary.json) · [Weights](pure_bio_l5_weights.npz) · [Implementation](../../synapses/level5_pure_bio_v2.py) · [Tests](../../tests/test_level5_pure_bio_v2.py)

100% pixels-only, strictly causal, **100% from-scratch (`w = None`) trained strictly on `TRAIN_SLUGS` (`01_aiae_nm`, `04_cc_omega`, `05_fd_another`)** Level 5 *Drosophila* brain resolving ALL four biophysical audit items (`P0-2`, `P0-3`, `P1-4`, `P1-5`) simultaneously:

- **`P0-2` — Inhibitory `mAChR-B` `KC <-> KC` (`Manoim et al. 2022, Curr. Biol. 32:4438-4450`):** Chemical axo-axonic `KC <-> KC` ACh acts via slow `G_i/o`-coupled `mAChR-B` (`tau_machrb = 150 ms`, `E_K = -80 mV`, plus lateral axonal `Cav2` `Ca2+` suppression); fast depolarizing lateral synchronization is strictly electrical via `Inx5/Inx6` gap junctions (`Liu et al. 2016`).
- **`P0-3a` — Strict Dale's Law at `KC -> MBON` (`gi_from_kc == 0.0` exact):** Single non-negative cholinergic weight `w_kc_mbon >= 0` driving ONLY excitatory `ge_m17` (`E_exc = 0 mV`), ZERO inhibitory `gi` from KCs, ZERO `wn` negative weights, ZERO hidden channel bias (`h17 == 0.0`). Valence opposition emerges 100% from real FlyWire FAFB v783 downstream MBON neurotransmitters (`ACh` vs `GABA`/`Glu`) onto `DNs`, `MBON20`, and `LAL018`.
- **`P0-3b` & `P0-3c` — True `Handler et al. (2019, Cell 178:60-75)` Bidirectional Plasticity:** `Dop1R1` (`G_as` -> `Rutabaga` AC1 -> `cAMP` / *dunce* PDE4 -> `PKA`) drives **STRICTLY LTD (`dw_ltd <= 0.0`)**; `Dop1R2` (`G_aq` -> PLC/ER-Ca2+) drives **STRICTLY LTP/recovery (`dw_ltp >= 0.0`)**; `occ_gs` (`tau = 400 ms`) actively occludes `Rutabaga` AC1 on DA-before-CaM backward pairing in both open-loop and closed-loop.
- **`P1-4` & `P1-5` — Somatic `Shal` (`Kv4`) `I_A` (`Gasque et al. 2005`) + Split `slowpoke` BK fAHP (`tau_bk = 3.0 ms`) & `dSK` mAHP (`tau_dsk = 25.0 ms`) on DNs.**

## 1. Honest Head-to-Head Comparison: Pure-Bio Level 5 v2 vs. Phase 8 (`osu-pinnacle-001`)

| Model / Regime (100% From Scratch `w = None`) | Dale's Law (`gi_kc=0`) | Handler 2019 (`D1<=0, D2>=0`) | `mAChR-B` `KC<->KC` | Split `BK 3ms + dSK 25ms` | `S=28` 7-Map Acc | `S=28` Exact | `S=28` Miss | `dNv` (`S=28`) | `dAb` (`S=28`) | 4-Speed Mean Acc |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| Phase 8 `compartment_da` (`osu-pinnacle-001`) | No (`wn` inh) | No (`D1` bidir) | No (exc) | No (25 ms only) | 99.63% | 99.59% | 0.43% | +45.99 pp | +47.72 pp | 98.83% |
| **Pure-Bio v2 `compartment_da`** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **98.49%** | **97.68%** | **1.62%** | **+25.51 pp** | **+46.45 pp** | 97.85% |
| **Pure-Bio v2 `global_da` (1-Ch Scalar DA)** | **YES (`0.0`)** | **YES** | **YES (`150 ms`)** | **YES** | **98.38%** | **97.55%** | **2.00%** | **+24.69 pp** | **+46.34 pp** | — |

> **Zero-Leakage Generalization (`compartment_da`, `S = 28`):** 3 `TRAIN_SLUGS` = **`98.98%`** (`Exact 98.46%`); 4 NEVER-TRAINED pool maps (`02_fd_normal`, `03_aiae_hd`, `06_cc_insane`, `07_planet_shaper 6.03★`) = **`98.12%`** (`Exact 97.10%`)!

## 2. Strict Pure-Bio Biophysical Verification Gates (10/10 PASS)

| Gate | Status | Key Verified Measurements |
|---|:---:|---|
| `P1_dales_law_kc_mbon` | **PASS** | `gi_from_kc_max=0.0`, `w_min=0.0`, `h17_max=0.0`, 4/4 DN valence opposition=`True` |
| `P2_handler2019_pairing_order` | **PASS** | Open-loop fwd `+50ms dw=-0.1268` (strictly LTD), bwd `-150ms dw=+0.0692` (strictly LTP), `occ_gs_peak=0.9767`; Closed-loop `max_dw_ltd=0.0`, `min_dw_ltp=0.0`, `occ_gs_max=0.259` |
| `P3_machrb_inhibitory_kc_kc` | **PASS** | Chem `mAChR-B dV=-4.9763 mV` (inhibitory), Gap `Inx5/6 dV=+0.1558 mV` (depol), `Ca2+` `4.1152 -> 3.3132`, `150ms` decay=`0.3772`, 423-KC decode=`100.00%` |
| `P4_split_bk_3ms_dsk_25ms_ahp` | **PASS** | `tau_bk=3.0 ms` (`3ms ratio=0.36788`), `tau_dsk=25.0 ms` (`25ms ratio=0.36788`), `ISI1 WT=11 ms > BK-KO=10 ms` |
| `P5_zero_spontaneous_blank_steady_ramp` | **PASS** | Blank=`0`, Steady=`0`, Ramp=`0`, `V in [-60.315, -19.121] mV` |
| `P6_global_da_single_pool_invariance` | **PASS** | `PAM_sp=[77, 0, 0, 0]`, `PPL1_sp=[39, 0, 0, 0]`, `gi_kc=0.0`, `h17=0.0` |
| `B1..B3 + A` (`Inx5/6/7`, `Shal Kv4`, `Cav2`, `dDAT/NO`) | **PASS** | All upstream Level 5 channel, gap-junction, `dDAT`, and `NOS->NO->cGMP` gates PASS |

## 3. Mushroom Body Necessity & Controls (`7-Map S = 28`)

| Regime & Condition | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `dn/n` | Rotated | `visual_off` | Delta vs Trained |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compartment_da` · Naive (`w = None`) | 27.34% (4388) | 72.97% | 62.07% | 0.73 | — | — | -25.51 pp |
| `compartment_da` · MB-Ablated (`kc_syn_scale = 0.0`) | 47.63% (7645) | 52.04% | 40.57% | 0.53 | — | — | -46.45 pp |
| **`compartment_da` · Trained Pure-Bio** | **1.62% (260)** | **98.49%** | **97.68%** | **0.99** | 25.76% | 0.00% | +0.00 pp |
| `global_da` · Naive (`w = None`) | 26.70% (4286) | 73.69% | 62.96% | 0.73 | — | — | -24.69 pp |
| `global_da` · MB-Ablated (`kc_syn_scale = 0.0`) | 47.68% (7653) | 52.04% | 40.52% | 0.53 | — | — | -46.34 pp |
| **`global_da` · Trained Pure-Bio (1-Ch Scalar DA)** | **2.00% (321)** | **98.38%** | **97.55%** | **0.98** | 25.66% | 0.00% | +0.00 pp |

## 4. Winner (`compartment_da`) Full 4-Speed Scoreboard (`S = 20, 25, 28, 30`, `64,204` Judgments)

| Speed | Miss Rate (`Misses`) | **7-Map Acc** | Exact Keys | `300+/300` | Peak Combo | LN Cov | `Conc LN` | `dn/n` | `mean_dt` | Rotated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | 7.27% (1167) | **95.84%** | 94.10% | 92.22% | 605 | 95.60% | 94.79% | 0.93 | -2.29 ms | 25.00% |
| `S = 25` | 1.94% (311) | **98.27%** | 97.42% | 97.76% | 786 | 97.36% | 97.72% | 0.99 | -0.03 ms | 25.43% |
| `S = 28` | 1.62% (260) | **98.49%** | 97.68% | 98.06% | 548 | 97.45% | 97.90% | 0.99 | +0.15 ms | 25.76% |
| `S = 30` | 1.34% (215) | **98.78%** | 98.01% | 98.45% | 558 | 97.83% | 98.68% | 0.99 | +0.92 ms | 25.77% |
| **4-Speed Mean** | **3.04% (1953)** | **97.85%** | **96.80%** | **96.62%** | **786** | **97.06%** | **97.27%** | **0.98** | **-0.31 ms** | 25.49% |

## 5. ONCE-Only Blind `unseen_human_pick.osu` (`S = 20, 28, 30`)

| Speed | **Pure-Bio Acc / Exact** | Miss (`Misses`) | Max Combo | `LN Cov` | `dn/n` | Naive (`Delta`) | Rotated | `visual_off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S = 20` | **99.97% / 100.00%** | 0.00% (0) | 299 | 99.83% | 1.01 | 73.57% (**+26.40 pp**) | 23.18% | 0.00% |
| `S = 28` | **98.73% / 98.54%** | 1.00% (3) | 168 | 96.81% | 1.00 | 73.58% (**+25.15 pp**) | 22.74% | 0.00% |
| `S = 30` | **99.33% / 99.02%** | 0.67% (2) | 178 | 99.51% | 1.00 | 73.57% (**+25.76 pp**) | 22.96% | 0.00% |

## 6. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level5_pure_bio_v2 --run-study
.\.venv\Scripts\python.exe -m pytest tests/test_deep_mb_biochem.py tests/test_level5_ion_gap_channels.py tests/test_level5_pure_bio_v2.py -v
```
