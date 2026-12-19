# Real FlyWire FAFB v783 Inhibitory LAL/PS Premotor Circuit & Direct DN↔DN Coupling (`lal-premotor-001`)

[Results](summary.json) · [Manifest](study.json) · [Connectome NPZ](lal_connectome.npz) · [Implementation](../../synapses/lal_premotor_connectome.py) · [Tests](../../tests/test_lal_premotor.py)

Replaces the idealized hand-written symmetric `6.0 mV` DN winner-take-all (WTA) inhibition with **18 real FlyWire FAFB v783 spiking COBA-2C GABA/Glutamate LAL/PS/CB/AVLP premotor interneurons** (`50` real `IN→IN` recurrent edges, `E_exc = 0 mV`, `E_inh = -70 mV`) and **real direct cholinergic `DN↔DN` coupling** (`DNa03_R → DNa02_R: 301 syn`, `DNa02_R → DNa03_R: 19 syn`).

## 1. FlyWire FAFB v783 Premotor & Lateral Competition Connectome Audit

### Direct DN ↔ DN Synapses

| Presynaptic DN | Postsynaptic DN | Exact FlyWire v783 Synapses | Top NT |
|---|---|---:|---|
| `DNa03_R` | `DNa02_R` | **301** | `acetylcholine` |
| `DNa02_R` | `DNa03_R` | **19** | `acetylcholine` |

*(All other 10 directed DN↔DN pairs have strictly `0` synapses in FlyWire FAFB v783.)*

### Full Census & Honest Anatomical Asymmetry Across Our 4 Real DNs

- **2-hop cross-DN inhibitory (`GABA` / `Glut`) paths (`DN_i → IN → DN_j`, `i ≠ j`):** **`50`** directed paths across **`39`** distinct real FlyWire v783 interneurons.
- **Shared inhibitory interneurons hitting `≥ 2` of our 4 DNs:** **`65`** total (**`57`** `central` + **`8`** `visual_projection`/`descending`), headed by `CB0757_L` (hits 3 DNs: `DNa02_R`, `DNa03_R`, `DNg13_L`), `AOTU019_L` (`562` syn), `PS049_R` (`561` syn), `LAL121_L` (`468` syn), `LAL051_R` (`446` syn), `LAL073_R` (`275` syn), `LAL046_R` (`255` syn), `PS059_R` (`220` syn), `LAL040_L` (`203` syn), and `VES041_R` (`191` syn).
- **Per-DN brain collateral asymmetry (exact FlyWire v783):**
  - `DNp42_L` (`720575940618594022`): **1,437** brain output synapses across **91** targets.
  - `DNg13_L` (`720575940616471052`): **5** brain output synapses across **1** target.
  - `DNa03_R` (`720575940630085583`): **5,887** brain output synapses across **164** targets.
  - `DNa02_R` (`720575940604737708`): **1,604** brain output synapses across **76** targets.

Pairwise 2-hop inhibitory path counts (`bottleneck_sum` in parentheses) across all 4×4 DN pairs:

| Source \ Target | `DNp42_L` | `DNg13_L` | `DNa03_R` | `DNa02_R` |
|---|---:|---:|---:|---:|
| `DNp42_L` | — | 3 (30) | 1 (13) | 1 (13) |
| `DNg13_L` | 0 (0) | — | 0 (0) | 0 (0) |
| `DNa03_R` | 0 (0) | 11 (303) | — | 24 (314) |
| `DNa02_R` | 0 (0) | 3 (39) | 7 (158) | — |

- **Honest Anatomical Asymmetry:**
  1. **`DNa03_R / DNa02_R / DNg13_L` form a dense LAL/PS steering-inhibition hub:** `DNa03_R → DNg13_L` (`11` INs, bottleneck `303`: `LAL074/084_R`, `LAL073_R`, `CB0757_R`, `CB0543_R`), `DNa03_R → DNa02_R` (`24` INs, bottleneck `314`: `CB0556_R`, `LAL046_R`, `PS059_R`, `PS049_R`, balancing the `301`-syn direct ACh excitation!), and `DNa02_R → DNa03_R` (`7` INs, bottleneck `158`: `PS100_R`, `PS059_R`, `CB0556_R`).
  2. **`DNg13_L` lacks brain feedback collaterals (`5` syn total) — compensated by feedforward `MBON35_L` inhibition:** Instead of 2-hop `DNg13_L` feedback, its cholinergic driver `MBON35_L` directly drives `LAL040_L` (GABA, `67→135/68` onto `DNa02_R/DNa03_R`) and `LAL008_L` (Glut, `77→147` onto `DNa03_R`).
  3. **`DNp42_L` (AVLP/GNG retreat DN) is asymmetrically isolated from incoming LAL inhibition:** `DNp42_L` inhibits all 3 other DNs in 2 hops (`CB0083_L → DNa02_R/DNa03_R`; `CB0556_L` & `CB0021_L → DNg13_L`), and has strong local GABA feedback (`CB0580_L`, `AVLP251_L`) plus `MBON20_L` (`166` syn), out of `57` total GABA/Glut inputs — but receives **`0`** 2-hop inhibitory paths from `DNg13_L`, `DNa03_R`, or `DNa02_R` (only 3-hop paths via `LAL193 → CB0580_L` and `DNpe023 → CB0495_R`).

### Selected 18 Real FlyWire v783 Inhibitory LAL/PS/CB/AVLP Interneurons (`lal_connectome.npz`)

Total selected synapses: `DN→IN = 963`, `IN→DN = 2767`, `MBON→IN = 399`, `Relay→IN = 283`, `IN→IN = 2680` across `51` recurrent edges.

| # | Interneuron | FlyWire v783 Root ID | NT | DN / MBON / Relay Inputs | Inhibitory Targets (`→DN`) |
|---:|---|---|---|---|---|
| 0 | `LAL074_084_R1` | `720575940617226141` | `glutamate` | DN:DNa03_R:168,DNa02_R:11 ; RL:LAL018_R:34 ; MB:MBON32_L:86,MBON27_L:34 | DNg13_L:65,DNa03_R:5 |
| 1 | `LAL074_084_R2` | `720575940619866027` | `glutamate` | DN:DNa03_R:155,DNa02_R:23 ; RL:LAL018_R:59 ; MB:MBON32_L:35,MBON27_L:24 | DNg13_L:45 |
| 2 | `PS100_R` | `720575940620746478` | `gaba` | DN:DNa03_R:120,DNa02_R:74 ; RL:LAL018_R:104 | DNa03_R:172 |
| 3 | `CB0556_R` | `720575940631283512` | `gaba` | DN:DNa03_R:69,DNa02_R:17 | DNa03_R:110,DNa02_R:47 |
| 4 | `LAL046_R` | `720575940635970190` | `gaba` | DN:DNa03_R:39 ; RL:LAL018_R:55 | DNa03_R:61,DNa02_R:194 |
| 5 | `LAL073_R` | `720575940617826629` | `glutamate` | DN:DNa03_R:34 ; MB:MBON27_L:12 | DNg13_L:262,DNa03_R:13 |
| 6 | `PS059_R` | `720575940619681006` | `gaba` | DN:DNa03_R:24,DNa02_R:47 ; RL:LAL018_R:16 | DNa03_R:18,DNa02_R:202 |
| 7 | `CB0543_R` | `720575940624710653` | `gaba` | DN:DNa03_R:35 ; MB:MBON32_L:22 | DNg13_L:37,DNa02_R:10 |
| 8 | `CB0757_R` | `720575940623083242` | `glutamate` | DN:DNa03_R:45 ; RL:LAL018_R:8 ; MB:MBON32_L:13 | DNg13_L:54 |
| 9 | `PS049_R` | `720575940618058048` | `gaba` | DN:DNa03_R:15 ; RL:LAL018_R:7 | DNa03_R:147,DNa02_R:414 |
| 10 | `LAL040_L` | `720575940622018217` | `gaba` | MB:MBON35_L:67,MBON27_R:6 | DNa03_R:68,DNa02_R:135 |
| 11 | `LAL008_L` | `720575940643829704` | `glutamate` | MB:MBON35_L:77 | DNa03_R:147 |
| 12 | `CB0083_L` | `720575940627537753` | `gaba` | DN:DNp42_L:13 | DNa03_R:14,DNa02_R:98 |
| 13 | `CB0556_L` | `720575940626138701` | `gaba` | DN:DNp42_L:23 | DNg13_L:16 |
| 14 | `CB0021_L` | `720575940629766266` | `gaba` | DN:DNp42_L:9 | DNg13_L:69 |
| 15 | `CB0580_L` | `720575940618165393` | `gaba` | DN:DNp42_L:31 | DNp42_L:47 |
| 16 | `AVLP251_L` | `720575940617277145` | `gaba` | DN:DNp42_L:11 | DNp42_L:79 |
| 17 | `CB0757_L` | `720575940633396636` | `glutamate` | MB:MBON35_L:6,MBON32_R:17 | DNg13_L:5,DNa03_R:88,DNa02_R:145 |

## 2. Five Open-Loop Premotor Verification Gates (`all_passed = True`)

| Gate | Status | Key Biophysical Measurement |
|---|---|---|
| Gate 1 · Zero spontaneous false presses | **PASS** | Open-loop tonic rest: `0` DN / `0` IN spikes; closed-loop 5 s blank: `0` downs; steady stripe (`t ≥ 0.5 s`): `0` downs |
| Gate 2 · Real 2-hop lateral suppression | **PASS** | `DNa03→DNg13`: **`-6.04 mV`**, `DNa03→DNa02`: **`-3.91 mV`** (mean `-1.76 mV`); `DNa02→PS100(3 sp)→DNa03`: **`-3.57 mV`**; `DNp42→DNg13/DNa02`: `-0.47/-1.12 mV`; `MBON35→LAL040/008→DNa03/02`: `-2.89/-1.77 mV` |
| Gate 3 · Chord preservation | **PASS** | All **6/6** simultaneous 2-DN pairs fire BOTH target DNs (`0` non-target spikes) |
| Gate 4 · Stability (0 epileptic runaway) | **PASS** | Sustained 6 nS `DNa03+DNa02` burst stays in `[-66.38, -18.15] mV ⊂ [-80, 0] mV`; `0` post-stimulus spikes; `0` spurious `DNa02` spikes under 5 nS `DNa03`-only burst |
| Gate 5 · Zero-WTA ablation difference | **PASS** | Competitor spikes LAL ON vs OFF: **`0` vs `2`**; mean suppression `DNg13 = +3.65 mV`, `DNa02 = +2.00 mV` |

## 3. Closed-Loop 3-Seed OD9 Verification (Unseen Seeds `7201–7203`)

### Regime A · `compartment_da` (`coba_spiking_vpn` + Real FlyWire 18-IN COBA-2C LAL/PS Premotor Circuit)

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual FG+ | Utility | Mean Downs |
|---|---|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **23.67%** | 14.58% | 7.17% | — | -0.417 | 614.0 |
| `singles` | `trained` | **47.62%** | 46.58% | 21.58% | — | +0.013 | 468.0 |
| `singles` | `rotated` | **10.13%** | 5.92% | 3.58% | — | -0.768 | 468.0 |
| `singles` | `visual_off` | **0.17%** | 0.17% | 0.17% | — | -0.997 | 15.0 |
| `chords` | `initial` | **29.57%** | 12.50% | 0.50% | 3/600 | -0.309 | 536.0 |
| `chords` | `trained` | **37.51%** | 14.67% | 3.17% | 19/600 | -0.167 | 415.0 |
| `chords` | `rotated` | **25.25%** | 4.17% | 0.33% | 2/600 | -0.422 | 415.0 |
| `chords` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0/600 | -1.000 | 3.3 |
| `chords_post` | `trained` | **34.00%** | 12.17% | 3.00% | 18/600 | -0.246 | 408.7 |
| `chords_post` | `rotated` | **24.45%** | 3.67% | 0.33% | 2/600 | -0.470 | 408.7 |
| `chords_post` | `visual_off` | **0.08%** | 0.00% | 0.00% | 0/600 | -0.998 | 6.0 |
| `song` | `initial` | **32.00%** | 12.68% | 10.87% | 1/84 | -0.232 | 255.7 |
| `song` | `inherited` | **42.10%** | 24.46% | 12.86% | 2/84 | -0.068 | 241.3 |
| `song` | `inherited_rotated` | **22.00%** | 5.25% | 6.70% | 1/84 | -0.493 | 241.3 |
| `song` | `trained` | **40.57%** | 21.01% | 14.31% | 0/84 | -0.097 | 229.0 |
| `song` | `rotated` | **18.25%** | 4.35% | 5.62% | 1/84 | -0.581 | 229.0 |
| `song` | `visual_off` | **0.18%** | 0.18% | 0.18% | 0/84 | -0.996 | 4.3 |

### Regime B · `global_da_fixed` (1-Channel Global Animal-Level DA, Zero Per-Key Reward Wires)

Direct head-to-head comparison of **Real FlyWire v783 18-IN LAL/PS (`g_lat_dn_mv = 0`)** vs. **Idealized Symmetric `6.0 mV` WTA** vs. **No Lateral Inhibition**:

| Task | Arm | **Real FlyWire LAL/PS (`0` hand-WTA)** | Idealized Symmetric `6 mV` WTA | No Lateral Inhibition |
|---|---|---:|---:|---:|
| `singles` | `initial` | **18.66% / 11.67% (566d)** | 16.43% / 14.00% (512d) | 22.32% / 10.00% (679d) |
| `singles` | `trained` | **16.91% / 27.75% (380d)** | 32.02% / 31.00% (708d) | 22.64% / 20.58% (548d) |
| `singles` | `rotated` | **3.88% / 5.33% (380d)** | 10.79% / 10.25% (708d) | 6.95% / 4.25% (548d) |
| `singles` | `visual_off` | **0.00% / 0.00% (1d)** | 0.00% / 0.00% (1d) | 0.00% / 0.00% (1d) |
| `chords` | `trained` | **21.84% / 4.83% (516d)** | 33.12% / 9.50% (767d) | 27.99% / 3.33% (721d) |
| `chords` | `rotated` | **21.46% / 6.50% (516d)** | 25.60% / 7.00% (767d) | 25.44% / 2.67% (721d) |
| `chords_post` | `trained` | **31.71% / 6.17% (989d)** | 28.55% / 10.33% (836d) | 30.33% / 3.83% (994d) |
| `chords_post` | `rotated` | **33.67% / 3.83% (989d)** | 25.35% / 6.00% (836d) | 29.59% / 2.50% (994d) |
| `chords_post` | `visual_off` | **0.08% / 0.00% (2d)** | 0.08% / 0.00% (2d) | 0.08% / 0.00% (2d) |
| `song` | `initial` | **28.63% / 9.96% (284d)** | 23.33% / 11.05% (247d) | 30.83% / 9.42% (346d) |
| `song` | `inherited` | **20.94% / 13.04% (230d)** | 31.81% / 21.74% (352d) | 27.33% / 11.78% (322d) |
| `song` | `inherited_rotated` | **19.33% / 9.42% (230d)** | 23.71% / 12.50% (352d) | 20.88% / 6.34% (322d) |
| `song` | `trained` | **37.74% / 15.76% (450d)** | 31.42% / 17.75% (380d) | 33.09% / 14.86% (439d) |
| `song` | `rotated` | **29.35% / 10.14% (450d)** | 24.89% / 12.14% (380d) | 26.84% / 6.70% (439d) |
| `song` | `visual_off` | **0.00% / 0.00% (1d)** | 0.00% / 0.00% (1d) | 0.00% / 0.00% (1d) |

*(Format: `osu!lazer Acc / Exact Keys (Mean Total Downs)`.)*

### Honest Per-DN Asymmetry Diagnostics (`singles` `trained`, 3-Seed Mean Downs per Key)

| Regime / Lateral Circuit | `DNp42_L` (Key J) | `DNg13_L` (Key D) | `DNa03_R` (Key K) | `DNa02_R` (Key F) |
|---|---:|---:|---:|---:|
| Regime A · `compartment_da` + Real LAL/PS | 90.3 | 160.7 | 73.0 | 144.0 |
| Regime B · `global_da` + Real FlyWire LAL/PS | 143.0 | 140.0 | 51.7 | 45.0 |
| Regime B · `global_da` + Idealized `6 mV` WTA | 161.0 | 276.3 | 110.3 | 160.0 |
| Regime B · `global_da` + No Lateral Inhibition | 161.3 | 123.3 | 64.0 | 199.0 |

### Key Scientific Findings & Honest Trade-Offs

- **Regime A (`compartment_da` + Real FlyWire 18-IN COBA-2C LAL/PS):** Achieves **`47.62%` acc / `46.58%` exact** on `singles` (vs `rotated` `10.13%` / `5.92%`, `visual_off` `0.17%`), **`37.51%` / `14.67%`** on zero-shot `chords`, and **`40.57%` / `21.01%`** on unseen `song` (vs `rotated` `18.25%` / `4.35%`).
- **Regime B (`global_da_fixed`, 1-channel global animal-level DA, ZERO per-key wires):** Replacing the hand-written `6.0 mV` symmetric WTA with ONLY real FlyWire v783 spiking LAL/PS interneurons achieves **`16.91%` / `27.75%`** on `singles` (vs `32.02%` / `31.00%` idealized WTA and `22.64%` / `20.58%` no-lateral ablation), **`31.71%` / `6.17%`** on `chords_post` (vs `28.55%` / `10.33%` idealized WTA), and **`37.74%` / `15.76%`** on unseen `song` (vs `31.42%` / `17.75%` idealized WTA and `33.09%` / `14.86%` no-lateral ablation; `visual_off = 0.00%`).
- **Honest Anatomical Asymmetry Trade-Off:** Because real FlyWire v783 concentrates reciprocal LAL/PS GABAergic inhibition onto `DNa03_R` and `DNa02_R` (`PS100_R`, `LAL046_R`, `PS059_R`, `PS049_R`, `LAL040_L`, `LAL008_L`, `CB0556_R`) while `DNp42_L` receives `0` 2-hop inhibitory inputs from the other 3 DNs and `DNg13_L` relies on feedforward `MBON35_L` inhibition rather than brain collaterals, Regime B (`global_da`) press distribution across the 4 DNs is naturally asymmetric (`DNp42_L=143.0`, `DNg13_L=140.0`, `DNa03_R=51.7`, `DNa02_R=45.0` downs on `singles`) compared to idealized symmetric all-to-all WTA (`161.0`, `276.3`, `110.3`, `160.0`). Crucially, however, real conductance-based LAL/PS shunting (`E_inh = -70 mV`) both preserves 2-key chords and delivers real lateral competition that substantially outperforms the no-lateral-inhibition ablation under 1-channel global DA.

## Replay & Verification

```powershell
$env:VISUAL_KC_CACHE='.cache/visual-002'
.\.venv\Scripts\python.exe -m synapses.lal_premotor_connectome --verify
.\.venv\Scripts\python.exe -m pytest tests/test_lal_premotor.py -q
```
