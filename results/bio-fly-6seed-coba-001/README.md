# Six-Seed Out-of-Sample Generalization: Spiking-VPN + COBA-2C & Fixed Global-DA (`bio-fly-6seed-coba-001`)

[Results](summary.json) · [Manifest](study.json) · [Interactive Live Browser Demo](../../demo.html) · [Implementation](../../synapses/bio_fly_6seed_coba.py)

Tests both flagship unified bilateral *Drosophila melanogaster* brains across **6 unseen seeds** with **zero hyperparameter retuning** on the brand-new out-of-sample cohort (`7301–7303`, rendered independently in [bilateral-cohort-001](../bilateral-cohort-001/README.md)):
- **Cohort A (Development, `7201–7203`)** vs. **Cohort B (Untouched Out-of-Sample, `7301–7303`)** vs. **Full 6-Seed Mean (`7201–7203 + 7301–7303`)**.
- **Engine 1 (`coba_spiking_vpn`):** Spiking LIF lobula/VPNs → `295` COBA KCs ↔ Hill-APL → `11` COBA-2C two-compartment dendritic MBONs (`E_exc = 0 mV, E_inh = -70 mV, E_K = -80 mV`, natural Ohm's-law shunting, zero ad-hoc L2 division) → `2` COBA-2C relays → `4` COBA-2C real DNs (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`) → `4` spiking VNC premotor/slow-fast/extensor/FeCO switches.
- **Engine 2 (`global_da_fixed`):** True single-fly **ONE scalar animal-level dopamine channel** (zero per-key reward wires!) + Mechanism C + damped sensory-density-normalized Turrigiano homeostasis (`sensory_vis_homeo`, `k = 1.95`) on the same bilateral `295`-KC / `11`-MBON / `4`-DN / VNC-FeCO brain.

## Direct Raw 306-Neuron Active Lobula/VPN Spiking Check (Seed `7201` Singles)

- Literal `1 ms` spiking LIF neurons on the exact exported **`117` left + `189` right = `306` active FlyWire v783 VPNs** (`runs/bio-lanes-vpn-001/`) projecting through `W_vpn_kc_l / W_vpn_kc_r` into `295` COBA KCs:
  - VPN firing rates: Left `5.49 Hz`, Right `5.19 Hz` → COBA KC rates: Left `1.00 Hz`, Right `1.08 Hz`
  - 5-fold 4-lane linear decode: Left **`100.00%`**, Right **`100.00%`**, Bilateral `295`-KC **`100.00%`**

## Engine 1 · Spiking-VPN + COBA-2C + VNC/FeCO (`compartment_da`)

| Task | Arm | Dev 3-Seed (`7201–7203`) Acc / Exact | **Untouched OOS (`7301–7303`) Acc / Exact** | **All 6-Seed Mean Acc / Exact** | 6-Seed Utility | 6-Seed Dual Chord FG+ |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | 25.55% / 14.33% | **24.78% / 13.50%** | **25.17% / 13.92%** | -0.403 | — |
| `singles` | `trained` | 47.79% / 44.25% | **47.65% / 46.42%** | **47.72% / 45.33%** | +0.012 | — |
| `singles` | `rotated` | 11.48% / 5.00% | **10.61% / 4.25%** | **11.05% / 4.62%** | -0.756 | — |
| `singles` | `visual_off` | 0.17% / 0.17% | **0.05% / 0.08%** | **0.11% / 0.12%** | -0.998 | — |
| `chords` | `initial` | 31.09% / 11.00% | **30.64% / 10.83%** | **30.86% / 10.92%** | -0.286 | 20/1200 |
| `chords` | `trained` | 38.03% / 13.33% | **39.86% / 14.50%** | **38.95% / 13.92%** | -0.154 | 43/1200 |
| `chords` | `rotated` | 26.84% / 3.50% | **25.47% / 1.67%** | **26.15% / 2.58%** | -0.409 | 10/1200 |
| `chords` | `visual_off` | 0.00% / 0.00% | **0.16% / 0.00%** | **0.08% / 0.00%** | -0.998 | 0/1200 |
| `chords_post` | `trained` | 33.92% / 13.17% | **38.96% / 13.83%** | **36.44% / 13.50%** | -0.199 | 44/1200 |
| `chords_post` | `rotated` | 25.56% / 5.17% | **25.10% / 2.50%** | **25.33% / 3.83%** | -0.449 | 21/1200 |
| `chords_post` | `visual_off` | 0.08% / 0.00% | **0.01% / 0.00%** | **0.05% / 0.00%** | -0.999 | 0/1200 |
| `song` | `initial` | 32.25% / 11.59% | **28.71% / 9.42%** | **30.48% / 10.51%** | -0.266 | 0/168 |
| `song` | `inherited` | 41.86% / 22.83% | **41.14% / 24.09%** | **41.50% / 23.46%** | -0.088 | 4/168 |
| `song` | `inherited_rotated` | 22.36% / 3.80% | **21.20% / 5.07%** | **21.78% / 4.44%** | -0.500 | 3/168 |
| `song` | `trained` | 42.04% / 21.38% | **45.14% / 25.91%** | **43.59% / 23.64%** | -0.033 | 4/168 |
| `song` | `rotated` | 20.82% / 3.80% | **20.70% / 4.35%** | **20.76% / 4.08%** | -0.517 | 4/168 |
| `song` | `visual_off` | 0.18% / 0.18% | **0.31% / 0.18%** | **0.24% / 0.18%** | -0.994 | 0/168 |

## Engine 2 · True Single-Fly 1-Channel Global DA + Sensory Homeostasis (`global_da_fixed`, Zero Per-Key Wires)

| Task | Arm | Dev 3-Seed (`7201–7203`) Acc / Exact | **Untouched OOS (`7301–7303`) Acc / Exact** | **All 6-Seed Mean Acc / Exact** | 6-Seed Utility | 6-Seed Dual Chord FG+ |
|---|---|---:|---:|---:|---:|---:|
| `singles` | `initial` | 16.43% / 14.00% | **18.20% / 15.50%** | **17.32% / 14.75%** | -0.530 | — |
| `singles` | `trained` | 32.02% / 31.00% | **26.47% / 36.58%** | **29.25% / 33.79%** | -0.313 | — |
| `singles` | `rotated` | 10.79% / 10.25% | **7.89% / 9.83%** | **9.34% / 10.04%** | -0.771 | — |
| `singles` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | -1.000 | — |
| `chords` | `initial` | 26.62% / 12.67% | **25.84% / 11.00%** | **26.23% / 11.83%** | -0.349 | 0/1200 |
| `chords` | `trained` | 33.12% / 9.50% | **27.96% / 8.83%** | **30.54% / 9.17%** | -0.290 | 2/1200 |
| `chords` | `rotated` | 25.60% / 7.00% | **22.76% / 4.67%** | **24.18% / 5.83%** | -0.425 | 0/1200 |
| `chords` | `visual_off` | 0.05% / 0.00% | **0.00% / 0.00%** | **0.03% / 0.00%** | -0.999 | 0/1200 |
| `chords_post` | `trained` | 28.55% / 10.33% | **25.09% / 15.33%** | **26.82% / 12.83%** | -0.329 | 1/1200 |
| `chords_post` | `rotated` | 25.35% / 6.00% | **12.89% / 1.00%** | **19.12% / 3.50%** | -0.540 | 1/1200 |
| `chords_post` | `visual_off` | 0.08% / 0.00% | **0.05% / 0.00%** | **0.07% / 0.00%** | -0.999 | 0/1200 |
| `song` | `initial` | 23.33% / 11.05% | **20.92% / 8.33%** | **22.13% / 9.69%** | -0.423 | 0/168 |
| `song` | `inherited` | 31.81% / 21.74% | **25.11% / 15.04%** | **28.46% / 18.39%** | -0.323 | 1/168 |
| `song` | `inherited_rotated` | 23.71% / 12.50% | **21.83% / 13.77%** | **22.77% / 13.13%** | -0.468 | 1/168 |
| `song` | `trained` | 31.42% / 17.75% | **23.58% / 17.03%** | **27.50% / 17.39%** | -0.332 | 0/168 |
| `song` | `rotated` | 24.89% / 12.14% | **13.45% / 8.88%** | **19.17% / 10.51%** | -0.562 | 1/168 |
| `song` | `visual_off` | 0.00% / 0.00% | **0.00% / 0.00%** | **0.00% / 0.00%** | -1.000 | 0/168 |

## Replay & Verification

Run `python -m synapses.bio_fly_6seed_coba --verify`.
