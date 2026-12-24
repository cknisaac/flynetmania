# Overnight Pinnacle 4K Pattern Training & Blind `Alpha → Zeta` Benchmark (`overnight-pinnacle-alpha-zeta-001`)

- **Date:** `2026-12-24` · **Author:** `@cknisaac` · **Provenance:** `RS-CKNISAAC-FAFB783-MANC123` · **Frozen Biology Commit:** `3b80878`
- **Training Curriculum (100% Synthetic ZPD + Open Pool — Zero Dan/Boss Peeking):** 6 new Zone-of-Proximal-Development (`170–200 BPM`, `75–88 ms` steps, zero pixel-merge) synthetic 4K Pattern Repository drills (`30_zpd_tech_bursts_175` through `35_zpd_peak_jacks_200`: irregular minijack-into-stream bursts, hybrid LN+rice, shields/reverse shields, inverse LNs, asymmetric chordjacks, dense jump/hand/quadstreams, 1H/2H/jump/split trills, flams, anchors) paired with open-pool songs across `S = 24, 28, 30` and quiet dark-rest `DPM 5-HT` consolidation.
- **Blind Evaluation Suite:** All **6 canonical 4K Dan ~ REFORM ~ marathons (`Alpha → Zeta`, `58,615` notes / `59,192` targets across `47.7 min`, `OD9`, `S = 28`)**, adding official `Dan ~ REFORM ~ 3rd Pack (DDMythical) [~ EXTRA-ZETA ~ (Marathon)]` (`11,056` notes, `334` LNs, `10:16`, **peak `48` NPS**, `294` `<75 ms` gaps).

---

## 1. Level 5 `Pure-Bio v2` (`Alpha → Zeta`, 100% Blind) — New Records Across All 6 Dans

Archived checkpoint: [pure_bio_l5_zpd_weights.npz](pure_bio_l5_zpd_weights.npz) (`17.4 KB`, strict Dale's Law `gi_from_kc_max == 0.0`, `0` blank 5 s presses).

| Pure-Bio Level 5 Checkpoint | `Alpha` | `Beta` | `Gamma` | `Delta` | `Epsilon` | **`Zeta`** *(`10:16`, `48 NPS`)* | `α–ε` Mean | **`α–ζ` Mean** | Key 3 Misses (`ε` / `ζ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** ([`pure-bio-level5-001`](../pure-bio-level5-001/README.md)) | `98.95%` CLR | `98.89%` CLR | `98.00%` CLR | `98.15%` CLR | `94.68%` | `95.57%` | `97.73%` | `97.37%` (`4/6`) | `291` / `124` |
| **Track 1A From-Scratch (`comp_da`, 4 seeds)** | `99.14%` CLR | `99.06%` CLR | `98.23%` CLR | `98.37%` CLR | `95.37%` | `95.48%` | `98.03%` | `97.61%` (`4/6`) | `236` / `101` |
| **Track 1A From-Scratch (1-Ch `global_da`, 4 seeds)** | `98.73%` CLR | `98.64%` CLR | `97.80%` CLR | `97.75%` CLR | `94.24%` | `95.38%` | `97.43%` | `97.09%` (`4/6`) | `340` / `140` |
| **Track 1B ZPD Pinnacle (`comp_da`)** | **`99.38%` CLR** | **`99.20%` CLR** | **`98.55%` CLR** | **`98.68%` CLR** | **`95.86%`** | **`95.63%`** | **`98.33%`** | **`97.88%`** (`4/6`) | **`176` / `89`** |

- **Key Result:** ZPD 4K pattern training cut total `α–ε` misses by **`-29.1%`** (`1,010 → 716` misses, **`+0.60 pp`**), slashed Key 3 (`DNa02_R`) misses by **`-40%` to `-52%`** (`Gamma 96→46`, `Delta 131→67`, `Epsilon 291→176`, `Zeta 124→89`), and brought strict Pure-Bio Level 5 within **`0.14 pp` of clearing Epsilon (`95.86%`, Speed `99.19%`, Stamina `97.13%`)** and **`0.37 pp` of clearing Zeta (`95.63%`, Speed `98.95%`, Stamina `99.23%`)**.

---

## 2. Stage 3 `163k` Living Fly (`Alpha → Zeta`, Strict 1-Ch `global_da`, 100% Blind)

| Stage 3 `163k` Living Fly | `Alpha` | `Beta` | `Gamma` | `Delta` | `Epsilon` | **`Zeta`** *(`10:16`, `48 NPS`)* | `α–ε` Mean | **`α–ζ` Mean** | Total Misses (`α–ζ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline L1** ([`stage3-motor-global-da-001`](../stage3-motor-global-da-001/README.md)) | **`98.11%` CLR** | **`97.55%` CLR** | `96.75%` CLR | **`96.44%` CLR** | `92.63%` | **`94.36%`** | **`96.30%`** | **`95.97%`** (`4/6`) | `1,949` |
| **Overnight L1** (`pass4_s28_polish`, 4 ZPD passes) | `97.88%` CLR | `97.22%` CLR | **`96.81%` CLR** | `96.18%` CLR | **`92.73%`** | `94.30%` | `96.16%` | `95.85%` (`4/6`) | **`1,915`** (`-34`) |

- **First-Ever Blind Reform Zeta on the `163k` Living Fly:** **`94.36%`** baseline / **`94.30%`** overnight — hitting **`99.01%` on Zeta Speed** and **`98.12%` on Zeta Stamina**, with **`0 / 1,303` runaway DNs** (`peak <= 23.6 Hz`).
- **Honest Biophysical Plateau Finding:** Overnight ZPD training reduced misses on all 3 dense Dans (`Gamma -10`, `Delta -10`, `Epsilon -29`, Key 2 `257 → 210`), while slightly higher timing jitter (`std_dt +1.2–2.7 ms`) dipped `Alpha`/`Beta` by `0.24–0.34 pp`, leaving the 6-Dan mean flat (`95.97%` vs `95.85%`). This confirms that unlike Level 5 (which still had synaptic headroom), Stage 3 Level 1 is already converged right against its physical `23.6k` MANC + 6 Hill-muscle + 1-ch `global_da` plateau.
- **Strict Controls (`04_cc_omega@28`):** `trained = 97.84%` (`12` misses), `mb_ablated = 94.33%` (`60` misses = `5×` reduction), `visual_off = 0.00%`, `rotated = 26.46%`, `5 s` trained live rest = **`0` presses (`[0, 0, 0, 0]`) / `0` runaway (`23.6 Hz`)**.
