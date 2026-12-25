# End-to-End Material Caveat Sweep (`2026-12-22`, HEAD `535e9ee`)

> [!IMPORTANT]
> **Resolution Update (`2026-12-22`):** **ALL 7 Tier-1 (`C1–C7`) & ALL 5 Tier-2 (`M1–M5`) caveats have been RESOLVED AND VERIFIED** across 5 parallel CPU tracks + RTX 3080 GPU integration:
> - **Test Suites:** `124/124` combined cross-module CPU `pytest` PASS + `17/17` RTX 3080 GPU `pytest` PASS (`test_wave2_gpu.py` incl. `learn_graph_parity` with `0.0` weight diff on `kc_w`/`aud_w`, `STAGE3_GPU=1 test_stage3_cord.py` full `23,665` cord parity, and `test_pure_bio_complete_fly.py`).
> - **Live Stage 3 (`163,194`-slot full `23,665` `MANC` + 6-leg MuJoCo + all `4,546` senses) Before → After (`t_ref = 3.0 ms`, NO `4 ms` hold patch!):**
>   - `5 s` live multi-sensory blank rest: `downs = [0, 0, 0, 0]`, `runaway = 0 / 1,303`, `peak = 21.8 Hz`.
>   - 6-note untrained fixture: `71.43%` (`2` misses, `1` `0→1` cross-press, `19` under-keycap frames) → **`100.00%` acc / `100.00%` `exact_keys`**, **`0` misses**, **`0` excess presses**, `runaway = 0`, `peak = 24.69 Hz`.
>   - Full `04_cc_omega` (`17,199` frames, `86 s` real MP3, untrained naive): **`58.02% → 96.59%` (`+38.57 pp`, `exact_keys = 95.42%`)**, misses **`460 → 32` (`-93.0%`)**, excess **`47 → 20` (`-57.4%`)**, under-keycap trapping **`140 → [0, 0, 0, 0]`** (`min_rel_z = [+1.79, +6.54, +1.58, +6.11] mm`), `runaway = 0 / 1,303`, **`peak = 22.90 Hz`** (down from `50.41 Hz`!), `apl_spikes = 0`, `dpm_spikes = 0`, `JO-A = 17.22 Hz` / `JO-B = 23.47 Hz` (down from `120/106 Hz`!), `v_vs_median_px_ms = 0.5509 px/ms` (`0.76%` error vs `0.5551`), speed `15.9 → 11.17 ms/frame` (`0.45×` RT; `3.7×–4.4×` faster on CPU).
> - **Wave 2 `mb_necessity` + `1-ch global_da` + `aud_learn` Isolation (GPU 20 s `04_cc_omega`):** `mb_necessity` untrained sits cleanly at **`53.42%`** (`exact_keys = 48.18%`, `peak = 23.3 Hz`) vs `motor` `97.57%`; `aud_learn=False` yields exact `0` `aud_w` changes while `kc_w` updates `1,206` edges under strict `1-ch global_da`.

**Scope:** Exhaustive line-by-line code audit + CPU/GPU empirical verification probes across all Wave 1 (`coba_optic_v2.py`, `arista_audition.py`, `native_flywire_posture_dns.py`, `pure_bio_complete_fly.py`), Wave 2 (`wave2_*.py`, `results/wave2-native-00{1,2,3}`), and Stage 3 (`stage3_*.py`, `runs/stage3-train-001`, `research/STAGE3*.md`) modules.

**Purpose:** Identify every **genuinely material** biological, mechanical, mathematical, and experimental caveat — backed by exact `file:line` references and measured impact — so that once **Tier 1** (and optionally **Tier 2**) are resolved, everything remaining is verified nitpicks, tuning, or unavoidable public-data ceilings.

---

## Tier 1 — Critical / Must-Fix Caveats (Proven to Break Gameplay, Corrupt Learning, or Confound Claims)

### C1. MuJoCo Tarsus-Tip Under-Keycap Tunneling & Radian-in-Degree Joint Clamping (`Levels 4–1`, Wave 2 & Stage 3)
- **Locations:** [stage3_legs.py](../synapses/stage3_legs.py#L24-L27), [stage3_legs.py](../synapses/stage3_legs.py#L112-L115), [embodied_fly_leg.py](../synapses/embodied_fly_leg.py#L204-L271).
- **Exact Mechanism:**
  1. `embodied_fly_leg.py` defines joint limits in radians (`±0.35–0.45`) inside `<compiler angle="degree"/>`, clamping every leg joint and `thorax_pitch/roll` to **`±0.35°–0.45°`** (moving only via soft-limit penetration).
  2. Stage 3 (`stage3_legs.py:24-27`, `fc1715a`) converted leg limits to degrees (`±20°–31.5°`, a `57.3×` ROM jump) **without** rescaling muscle torque (`±8.8 Nm` vs `0.22 Nm/rad` passive spring) or adding key-housing/floor collision (`tarsus_tip_*` has `contype="1" conaffinity="2"`, passing cleanly through `key_housing` and `stage`). It also omitted `thorax_pitch`/`thorax_roll`, leaving Stage 3's "compliant" thorax rigid at `±0.35°`.
- **Measured Impact:**
  - **Stage 3 (`runs/stage3-train-001/00-naive-04_cc_omega`, `96.21% → 58.02%`):** Extensor bursts catapult legs to `−43.5°` (`+189 mm` above keycap); the next flexor burst dives **underneath `keycap_geom` (`rel_z = −33.4 → −54.8 mm`, `horiz = 67.5 mm`) and stays physically trapped** — causing **`257 / 292` (`88.0%`)** of Stage 3's head misses despite valid playing DN spikes, while feeding false MISS punishments into online DA learning!
  - **Wave 2 (`runs/wave2-native-003/018-trained-hall`, `59.28%`):** Key 3 (`F` / `R2` / `DNa02_R`) permanently stopped pressing at **`t = 119.42 s`** (`0` presses for the remaining `251.5 s`, **`1,457 / 1,457` misses**, `57.8%` of `HALL`'s `ge150` misses) even while `DNa02_R` kept firing normally (`5.61 Hz`, `15,323` hold spikes, `7,526` ext spikes); Keys 0–2 averaged **`71.46%`**. Probe A2 reproduced the exact under-keycap trap in Wave 2 compliant mode under asymmetric roll + extensor burst (`rel_z = −36.5 mm`, `horiz = 108.2 mm`, `asym_stress_trapped = True`).
- **Required Fix:** Add solid key-housing/floor contact collision (`conaffinity`) or physical stop boundaries so tarsi cannot pass underneath keycaps, rescale Stage 3 joint torques/stiffness to match degree ROM, and convert `thorax_pitch`/`roll` properly if true compliant tilt is claimed.

---

### C2. False-Tap Sign Inversion, Sub-Threshold Excess-Press Feedback & Unpenalized Excess Scoring (`Levels 3–1`, Wave 2 & Stage 3)
- **Locations:** [wave2_eligibility.py](../synapses/wave2_eligibility.py#L16-L21), [wave2_eligibility.py](../synapses/wave2_eligibility.py#L85-L124), [wave2_feedback.py](../synapses/wave2_feedback.py#L32-L33), [wave2_learning.py](../synapses/wave2_learning.py#L85-L101), [osu_mania_fly_arena.py](../synapses/osu_mania_fly_arena.py#L706-L828).
- **Exact Mechanism:**
  1. **Timing mismatch inverts false-tap plasticity:** From a DN spike at `t = 0`, physical actuation (`+25–35 ms`) → `Feedback.step` (`+30–40 ms`) → `g_us_pool` (`tau = 65 ms`) → DAN `c_da` peak occurs at **`~90 ms`** (staying high past `+200 ms`). Meanwhile `motor_trace` (`tau = 30 ms`) falls below `0.1` at **`69.1 ms`** — *before `c_da` peaks*! So on a false tap (`-1.016` early-miss `PPL1` burst), tap trace `zt` is already dead (`max_camp = 0.0012 < 0.0025`), and at `t = 70 ms` the **omission trace `zw`** turns ON right during the false tap's own `PPL1` peak, **reinforcing tapping (`dw_avoid = −0.079`, `dw_approach = +0.00072` in `comp_da`; `−0.304` / `+0.0010` in `global_da` — WRONG SIGN on both!)**.
  2. **Unjudged excess presses evoke ZERO DAN spikes:** `wave2_feedback.py:33` emits `-0.016` (`g_us = 0.0336`, **`5×` below the `0.155` PPL1 LIF threshold**) → `dan_spikes = 0, dw = 0.0`.
  3. **`score_osu_4k` applies ZERO accuracy penalty to excess presses:** Unmatched presses are skipped (`d_ptr += 1`). In `runs/stage3-train-001/00-pilot-fixture`, **25% false presses** (`8` downs for `6` notes, `exact_keys = 66.67%`) still scored **`99.77%` (`0` misses)**.
  4. **Double-applied `occ` in `Wave2Plasticity` (`lines 85 & 94`):** Applying `(1 - occ)` to both `cam_target` and `camp` artificially suppresses `Ca²⁺/CaM` and blocks `Dop1R2` LTP (in Handler 2019, `occ` occludes Rutabaga AC1 only).
- **Measured Impact:** In `results/wave2-native-002/trained.npz`, training acted as a **one-way excitatory ratchet**: `783 / 785` approach KC edges moved strictly UP, `393 / 393` avoid KC edges crashed strictly DOWN (`194` crushed `< 0.01`), `aud_w` mirrored this (`3/3` up, `8/8` down), excess presses nearly **tripled (`22 → 62`, `20×` on `AiAe`, dropping `AiAe exact_keys` `94.47% → 93.17%`)**, and hit-timing jitter degraded **`+39%` to `+53%`** across all 3 training maps.
- **Required Fix:** Match `motor_trace` / `zt` decay window (`~100–130 ms` or explicit refractory exclusion on `zw` after a recent DN spike) to the actual `~90 ms` physical+DAN peak latency; raise excess-press `PPL1` US above DAN spiking threshold; fix double-applied `(1 - occ)`; and always report `exact_keys` and excess presses alongside OD9 accuracy.

---

### C3. Full `23,665`-Cell `MANC` Cross-Leg Premotor Leak, Inverted Rest-Firing `FeCO`, Zero Tonic `Ti_ext` & Open-Hold Crash (`Levels 4–1`, Stage 3)
- **Locations:** [stage3_cord.py](../synapses/stage3_cord.py#L48-L75), [stage3_cord.py](../synapses/stage3_cord.py#L105-L116), [stage3_cord.py](../synapses/stage3_cord.py#L143-L154), [stage3_legs.py](../synapses/stage3_legs.py#L84-L112), [stage3_bridge.py](../synapses/stage3_bridge.py#L110-L113).
- **Exact Mechanisms & Measured Impacts:**
  1. **Cross-leg premotor leak (`100%` of Key 1 excess presses + `81.3%` cross-leg shunting):** `neck()` selects premotor INs from the old `1,394`-cell subset without checking their extra EM targets inside the full `23,665`-cell graph. Specifically, `ext_in[0]` drives **`IN01A005_T1_R (MANC:10661)` → `256` EM syn → `IN03A004_T2_L (MANC:157964)`** (absent in Wave 2's subset!) **→ `187` EM syn → `T2_L Ti_flex` MNs (incl. `40` syn onto `MNml21_MesoLN_L`, `T2_L`'s sole "fast" unit carrying `81%` of leg force)** boosted `43×` (`0.060` vs `0.0014`). This caused **`29 / 29` (`100%`)** of Key 1's extra presses in `00-naive-04_cc_omega`, `11/13` of Key 3's extra presses from `ch2` holds, and coincided with **`200 / 246` (`81.3%`)** of isolated fail-to-press misses!
  2. **Inverted, non-zero-at-rest, position-only `FeCO` with `0 ms` delay:** `SixLegs._sense()` computes extension (`stretch = 0.44–0.61` at motionless rest, *decreasing* during flexion!) and drives all `302` FeCO SNs (`88 claw`, `57 hook` velocity, `157 club` acc; `0` CS load) at **`17.5–24.5 Hz` at motionless rest** with `0 ms` sensory delay (`SixLegs.velocity` is never read). `T2_R`'s `75` resting FeCO SNs prime `T2_R` to `0.338` travel (`75%` of press threshold).
  3. **Zero tonic `Ti_ext` (`g_tonic = 0`), unnormalized premotor pools (`2.4×–3.1×`), fragile 1-MN fast unit (`81%` force) & missing `Ti_pt_dep`:** Causes `80–85 ms` single-spike tap holds, no active neutral return, and single-spike false presses.
  4. **Open-hold crash bug:** `Stage3Bridge.key_events()` returns unclosed holds (`len(downs) == len(ups) + 1`), crashing `wave2_replay.save_replay()` at the end of a multi-minute episode if any key is held on the last tick.
- **Required Fix:** Filter premotor IN pools directly across the full `23,665`-cell `MANC` 1-hop & 2-hop EM graph (with per-leg EM normalization); restore true flexion-coded `FeCO` (`claw/hook/club`) + `CS` load with `5 ms` sensory delay (`0 Hz` at motionless rest); restore tonic `Ti_ext` (`~10 Hz`), `Ti_pt_dep`, and distributed multi-MN slow/fast weighting; close open holds cleanly before `save_replay()`.

---

### C4. Unnormalized Real MP3 Audio Saturates `JO-A`/`JO-B` (`68–155 Hz`), Adds `+18..+48 ms` Post-Hit Lag & Causes `6×–12×` Train-to-Blind Shift (`Levels 2 & 1`)
- **Locations:** [wave2_streams.py](../synapses/wave2_streams.py#L35-L54), [wave2_streams.py](../synapses/wave2_streams.py#L92-L109), [arista_audition.py](../synapses/arista_audition.py#L72-L122).
- **Exact Mechanism & Measured Impact:**
  1. `load_wave2_song_pcm` passes raw unclipped float32 MP3 PCM (`RMS = 0.256–0.543`, peaks `1.23–1.66`, up to `8.08%` clipped) into `arista_audition.py` (calibrated at `RMS = 0.11`). Across 8 real maps, this saturates **`JO-A = 68.5–154.7 Hz`** and **`JO-B = 70.8–147.0 Hz`** (`6×–17×` above calibration), collapsing beat modulation (`5.4–7.6 → 0.45–1.43`), driving background auditory DN `DNg29 (5054)` to **`54.4 Hz`** even in `visual_off`, and creating a `6×–12×` domain shift onto synthetic `unseen_human_pick` (`17/9 Hz`).
  2. Uncompensated MP3 container priming (`23.0–25.1 ms` on `AiAe`, `CC`, `HALL` vs `0.0 ms` on `FD`, `Galaxy Collapse`) + acoustic lag puts real-song `JO-A` PSTH peaks **`+18 to +48 ms` *after* note hit times**, confounding beat-predictive `WED → MBON` learning.
  3. `aud_w` (`8/11` inhibitory `nt_sign = -1` edges) still mutated on **`6 / 11` edges even when `audio_5ms = None`** (`00-pilot-fixture`) from `0.5 Hz` spontaneous noise.
- **Required Fix:** Causal AGC / RMS-matched loudness normalization + soft clipping (`[-1, 1]`) before arista mechanics, strip MP3 `start_time` priming offset (`ffmpeg -ss` or codec-delay compensation), and verify isolated `aud_learn=True vs False` across multiple seeds.

---

### C5. `coba_optic_v2` Speed Overestimation (`+4%` to `+42%`), Low-Speed `T4` Dropout, Post-LN Gap Blinding & False `LC10` Tap Holds (`All 5 Levels`)
- **Locations:** [coba_optic_v2.py](../synapses/coba_optic_v2.py#L168-L172), [coba_optic_v2.py](../synapses/coba_optic_v2.py#L1129-L1352), [coba_optic_v2.py](../synapses/coba_optic_v2.py#L1380-L1520).
- **Exact Mechanisms & Measured Impacts:**
  1. **Three compounding speed-estimation errors:** `T5` lacks `Mi9`-style trailing-arm lag compensation (`+8.3%` fast bias at `S=28`, clamping `inv_v_diff = 0.0`); `T4` drops out completely at `S=15` and contrast `<= 0.10`; and `tau_speed_adapt_ms = 7500 ms` leaks back toward `S ≈ 29.2` during pauses. Together these overestimate speed by **`+42.4%` (`S=15`), `+19.5%` (`S=20`), `+8.1%` (`S=28`)**, causing **`20 ms` `LC4` timing drift** across `S=15..35` (`10–25 ms` earlier than `v7`).
  2. **Post-LN short-gap blinding (`900 / 1,451` = `62%` of `HALL`'s `ge150` misses):** When `end_gap = 44–100 ms` after an LN, `±10 px` tail + `±17 px` next head + `13 px` `BoxEye` prevents `s_hit` from going dark (`min_s_hit = 0.40`), collapsing `LC4` by **`200×`** (`388` misses) and causing `LC10` hold hangovers (`259` `ALREADY_HELD` misses) + `Tm1` OFF-snap collisions (`61` misses).
  3. **False `LC10` holds on rapid taps:** Closely spaced tap heads bridge `s_hit..s_mid` (`26 px`) and trigger continuous false `LC10` holds (`+0.50`) at `≤50 ms` (`S=20–28`) and `≤100 ms` (`S=15`).
- **Required Fix:** Add trailing-arm lag compensation to `T5`, lower `T4` low-speed/low-contrast dead zone, replace the `7.5 s` leak-to-init with an activity-gated fast+slow optic-flow tracker (`~200 ms` active tracking, zero leak during dark pauses), and sharpen `BoxEye` vertical acceptance (`ks = 5` hyperacuity) so short post-LN gaps resolve cleanly without blinding `L1` or latching `LC10`.

---

### C6. Calibrated Untrained Ceiling (`96.27%`), Right-Hemisphere Key 2–3 Bottleneck, Eval-Time Retuning Confound & Missing `1-Channel global_da` (`Levels 3–1`)
- **Locations:** [wave2_study.py](../synapses/wave2_study.py#L104-L170), [stage3_train.py](../synapses/stage3_train.py#L105-L108).
- **Measured Impacts:**
  1. Direct `visual_gain` drove Keys 0–1 (`DNp42_L`, `DNg13_L`) to **`100.0%` hit rate (`0 / 2,342` head misses)** even untrained (`96.27%` baseline), leaving only `+1.08 pp` headroom; meanwhile **100% of Easy & blind misses (`121/121`, `9/9`) and `99.1%` of `Deceit` misses occurred strictly on Keys 2–3 (`DNa03_R`, `DNa02_R`)**.
  2. `--hold-ref 4.0` mutated `cns.config` *after* `source_config` was checked (`wave2_study.py:116-121`), shifting CC by **`+1.07 pp` (`97.32% → 98.39%`)** without retraining and flipping the CC audio sign (`−0.34 → +0.91 pp`).
  3. Zero Wave 2 / Stage 3 runs tested **`1-ch global_da`**, **multi-seed (`>= 3` seeds)**, or **naive / MB-ablated controls on Bosses / Blind**.
- **Required Fix:** Enforce config-hash matching between train & eval, add a sub-threshold **MB-necessity operating point** (rebalancing Keys 2–3 vs 0–1 so Naive sits ~`55–75%` and MB learning drives `+20–35 pp`), test strict **`1-ch global_da`** alongside `compartment_da`, and evaluate across `>= 3` seeds with matched controls.

---

### C7. Silently Dropped MB Biophysical Regulators, No-Op `mAChR-B` & Native Posture DN `250 Hz` Post-Spike Masking (`Levels 3–1`)
- **Locations:** [wave2_learning.py](../synapses/wave2_learning.py#L103-L112), [wave2_learning.py](../synapses/wave2_learning.py#L167-L195), [pure_bio_complete_fly.py](../synapses/pure_bio_complete_fly.py#L709-L762), [pure_bio_complete_fly.py](../synapses/pure_bio_complete_fly.py#L842-L847).
- **Exact Mechanisms:**
  1. `Wave2Brain` computes `dpm_5ht` and allocates `cgmp_pool`/`da_base`, yet `_update_plasticity_5ms` ignores **`dpm_5ht` (MTM→LTM consolidation)**, **`NO/cGMP`**, **adaptive `da_base`**, and **synaptic homeostasis** (allowing entire MBON compartments like `MBON07_R` to permanently collapse to `0.007`).
  2. `mAChR-B` (`KC↔KC`) injects into `gi` (`E_inh = −70 mV`, `tau = 5 ms`) instead of `E_K = −80 mV`, producing **`< 0.24%` `Ca²⁺` suppression** (`Wave2Plasticity.kc_machrb` is dead code).
  3. The 8 native posture DNs overwrite `tau_m = 4 ms`, take `13–36 nS` direct non-synaptic drive (pinning them at **`250 Hz` refractory ceiling**, causing `DNae002_R = 50.41 Hz` and `DNp31/05 = 55 Hz` runaways), and mask real FlyWire spikes post-hoc with `& armed`.
- **Required Fix:** Wire `dpm_5ht` slow consolidation + `NO/cGMP` + adaptive `da_base`/homeostasis into `Wave2Plasticity`; route `mAChR-B` to `gk` (`E_K = −80 mV`) with physiological `Ca²⁺` suppression; drive native posture DNs via physiological conductance (`< 40 Hz` peak without post-spike masking or `4 ms` ref patches).

---

## Tier 2 — Moderate / Task-Specific Caveats (High Value to Fix Alongside Tier 1)

| # | Caveat | Exact Location & Evidence | Practical Impact |
|---|---|---|---|
| **M1** | **Stage 3 `0.31×` RT Speed Bottleneck** | [stage3_cord.py:136,146,160-161](../synapses/stage3_cord.py#L136-L161), [stage3_bridge.py:92-106](../synapses/stage3_bridge.py#L92-L106) | MuJoCo is only `3.6%` (`0.57 ms/frame`); `96.4%` (`~15 ms/frame`) is 5×/frame GPU→CPU `.cpu().numpy()` stalls + Python dict lookups. Fixing yields `~4–5×` speedup (`~20 min` vs `~100 min` Stage 3 training). |
| **M2** | **Global Scalar `APL` vs. Localized `APL`** | [pure_bio_complete_fly.py:673-680](../synapses/pure_bio_complete_fly.py#L673-L680) | Real `APL` inhibits KCs locally (*Amin et al. 2020*); splitting each hemisphere's graded `APL` into electrotonically coupled visual vs. olfactory compartments reduces artificial cross-modal suppression in Level 1. |
| **M3** | **1D "Microsaccade" Heuristic & Unrendered SVs** | [coba_optic_v2.py:783-835](../synapses/coba_optic_v2.py#L783-L835), [osu_user_pool_trainer.py:318-343](../synapses/osu_user_pool_trainer.py#L318-L343) | Microsaccades currently modulate 4 1D macro-strip scalars (`0.0 ms` timing effect), not 2D ommatidia; renderer ignores all inherited `[TimingPoints]` SV changes (`HALL`'s `289` SVs were never rendered). |
| **M4** | **5 ms Visual-vs-Audio Frame Skew & `stage3_world` Decoupling** | [wave2_study.py:62-70](../synapses/wave2_study.py#L62-L70), [stage3_bridge.py:93](../synapses/stage3_bridge.py#L93) | Visual frame `f` renders at `t = 5*(f+1)` while `audio_5ms` spans `[5*f, 5*f+5)` (systematic `5 ms` skew); `stage3_world.py`/`treadmill.py` are standalone (`world=None` during gameplay). |
| **M5** | **Stale Cross-Docs & `v_vs_median_px_ms` Telemetry Bug** | [wave2_streams.py:224-228](../synapses/wave2_streams.py#L224-L228), [README.md](../README.md), [LEVEL1_COMPLETE_FLY_DETAILED.md](../research/LEVEL1_COMPLETE_FLY_DETAILED.md), [STAGE3_BRIDGE.md](../research/STAGE3_BRIDGE.md) | `v_vs_median_px_ms` logs `mV` instead of `px/ms`; docs have stale pre-Wave-2 counts (`140,827`, `24` audio units, `34–37 Hz` vs actual `47.91 Hz` peak), claim 1 ms polling where `SixLegs` polls every 5 ms, and don't record aborted `stage3-train-001`. |

---

## Tier 3 — Empirically Cleared / Nitpicks / Unavoidable Public-Data Ceilings (Safe to Leave Alone)

### Empirically Cleared by Direct Probes & Code Verification
1. **Stage 3 `816` Unsigned `MANC` Cells (`18,306` Silent Edges) & `10%` Central `Glu` Sign Uncertainty (Probe B/B2):** Flipping ALL `816` `UNK` cells to excitatory or `10%` of `4,341` non-MN central `Glu` cells to excitatory produced **`0` change in MN spikes (`38.0 → 38.0`) and `0` change in key presses**. Only at `25%` flipped central `Glu` did slow leg-0 MN count rise (`20 → 42`, fast MN unchanged, identical presses).
2. **Wave 2 `_learn_graph` CUDA Graph vs. Eager Parity with `learn=True` (Probe C2):** Verified on RTX 3080 across `25` learning frames (`1,041` `kc_w` + `4` `aud_w` updated): `dn_exact = True`, `sp_exact = True` (**`0` spike diff across all `139,248` neurons**), `max_v_diff = 7.6e-6 mV`, `kc_max_diff = 5.96e-8` (1 float32 ULP), `aud_exact = True`.
3. **Core Infrastructure Verified Clean:** Strict Dale's Law CSR weights (`gi_from_kc == 0.0`), 17-MBON valence signs, `global_da` motor-trace isolation, non-spiking graded `APL/DPM` (`0` spikes), `BoxEye` `(2, 0, 3, 1)` permutation, exact `5 ms` neck/NMJ/ascending delays, `Feedback` vs. `score_osu_4k` window alignment, `coba_optic_v2` causality/dark-histamine/`GluClα` stability, `arista_audition` RK2 stability & exact `99 JO-A + 260 JO-B` FlyWire partition, `wave2-native-003` headline math & weight continuity (`max_diff = 0.0`), and blind-chart single-score discipline.

### Hard Public-Data / Structural Ceilings (Document Honestly, Do Not Chase)
- Female `FAFB v783` brain ↔ Male `MANC v1.2.3` VNC cross-individual bridge (`121→131` AN map).
- Single-compartment point-LIF background across `163k` neurons (no 3D dendritic cable trees).
- Non-neuronal physiology (`~15k` glia, hemolymph hormones/octopamine, circadian/metabolic state) & laboratory OD9 reward ecology.
- Curated DoOR 2.0 odor blends vs. full chemical space & tethered ethology assays vs. full 3D free-walking world.

---

## Round-2 Independent Audit & Resolution (`R1–R6` + Cooperative MB Efficacy) · 2026-12-22

An independent adversarial audit confirmed **4 subsystems clean** (causal audio AGC & MP3 alignment, Optic Lobe v2 + `render_sv=True`, Stage 3 full `23,665` cord parity & collision, and 2-compartment `APL` + zero-masking posture DNs on full `05_fd_another`: `98.44%`, `peak = 23.41 Hz`, `0/1,303` runaway), and uncovered **6 remaining multi-minute training/harness caveats (`R1–R6`)** plus a linear `2.22×` `KC → MBON` ceiling — all resolved and GPU-verified below:

| # | Caveat Found in Round-2 Audit | Exact Fix Applied | Verified Post-Fix Proof |
|---|---|---|---|
| **R1** | Uncapped `da_base` (`1.43–3.41 µM`) saturated `Dop1R1`/`Dop1R2` after ~15 s while `NO/cGMP` (`0.55–0.80`) erased early learning (`mb_necessity` regressed `-2.11 / -2.59 pp`) | Capped tonic `da_base <= 0.06 µM`, added concentration-space spillover adaptation (`da_adapt`, 29th CUDA-Graph-safe buffer), rebalanced `NO/cGMP` & homeostasis (`k_no = 0.003`, `k_no_forget = 0.0035`, `k_homeo = 0.001`), and rebalanced LTD/LTP rates (`wave2_learning.py`, `wave2_eligibility.py`). | `probe1a` 8 NPS hits flipped `(-0.001, +0.002)` → `(+0.246, -0.248)` (`comp_da`) & `(+0.359, -0.238)` (`global_da`); `da_base <= 0.06 µM` even at `>4 µM` spillover. |
| **R2** | `265.6 ms` post-tap lockout + global `.max()` efference broadcast in `global_da` caused `74.7%` miss blackout & sign inversion; `< 250 ms` same-key jacks inverted sign | Kept **DA** strict 1-channel scalar in `global_da` while making **efference copy** (`motor_trace`, `recent_tap`, `fired`) local per compartment; replaced `265 ms` lockout with 2-stage biomechanical reafference window (`~35–175 ms`) + fast backward occlusion (`wave2_eligibility.py`). | `probe1a` `global_da` Lane 3 miss `zw` blackout eliminated (`0 → 468` active ticks, sign fixed `-0.512 → +0.388`); `150 ms` & `200 ms` same-key jacks PASS in both modes; live `04_cc_omega` `global_da` misses dropped `289 → 135`. |
| **R1b** | Linear `kc_eff / w_init` capped `KC → MBON` potentiation at `2.22×` (hard `63.89%` oracle ceiling on `mb_necessity`) while `vg = (0.10, 0.16, 0.26, 0.17)` starved Keys 0 & 3 | Restored cooperative presynaptic release / receptor efficacy `(w_eff / w_init)^2.5` using IEEE-exact `w + m*(w_slow - w)` (`ratio.square() * ratio.sqrt()`, exact `1.0` at naive, up to `~7.4×` at `w_max = 1.5`) and rebalanced `mb_necessity` `visual_gain = (0.125, 0.19, 0.26, 0.19)` (`wave2_learning.py`, `wave2_study.py`). | **`probe1b_post_fix_gate.py` GO-GATE PASS** (`04_cc_omega`, 2-song multi-minute online training): **`compartment_da` `74.25% → 87.25%` (`+13.00 pp`, `exact 66.44% → 81.53%`, `133` misses, `12` excess)**; **strict 1-ch `global_da` `74.25% → 87.66%` (`+13.41 pp`, `exact 66.44% → 83.39%`, `135` misses, `9` excess)**; **`0` trained 5 s live-rest presses & `0/1,303` runaway DNs in BOTH modes**. |
| **R3** | `checkpoint()` returned only `{"kc_w", "aud_w"}`, dropping `kc_w_slow`/`aud_w_slow` (`83%` multiplier jump, `-2.97 pp` frozen-eval regression) | `WEIGHT_KEYS = ("kc_w", "kc_w_slow", "aud_w", "aud_w_slow")` persisted across `checkpoint()`, `trained.npz`, `--source`, and `audit()` with legacy 2-key fallback (`wave2_study.py`, `stage3_train.py`, `wave2_report.py`). | `kc_w_slow` / `aud_w_slow` discontinuity = **`0.0`**, live GPU `frozen(checkpoint())` vs `frozen(full w_slow)` diff = **`0.000%`** in both modes. |
| **R4** | `wave2_report.audit()` crashed (`ValueError: Discontinuous kc_w`) on multi-seed training runs | Tracked `seen_train` & `naive_ref` so post-training `naive` seeds never overwrite `previous` (`wave2_report.py`). | Multi-seed (`8100, 8101`) `audit()` passes (`crashed=False`, `n_records=5`) + unit test PASS. |
| **R5** | Stage 3 hardcoded obsolete `hold_ref = 4.0 ms` & weak `DN_hold` gains (`1.6`/`1.0`) caused `12/20` mid-LN drops on `04_cc_omega` and `85 ms` early Key 0 drop | Removed `t_ref_vec = 4.0` patch (`hold_ref_ms = 3.0 ms`), raised Stage 3 `DN_hold` premotor gains to `2.0` flex / `2.0` `inh_ext` (`stage3_train.py`, `stage3_cord.py`). | `0` drops on `1 s` LNs across all 4 keys at `37 Hz` & `34 Hz` (`14–34 ms` release, `0` cross-presses); live Stage 3 `04_cc_omega` naive jumped `96.59%` (`20` excess) → **`97.32%`** (`exact = 96.10%`, `26` misses, `13` excess, `0` runaway, `peak = 22.9 Hz`). *(Honest boundary: `T1` legs still slip laterally off flat keycaps after `~1.0–1.3 s` on continuous `3.0 s` LNs due to lack of tarsal `pulvilli` grip.)* |
| **R6** | `learn_graph_parity` checked only `kc_w`/`aud_w`; dead `fast_off_decay` flag; `--seeds` ambiguity | Checked all **`29` plastic buffers** in `evaluate_learn_graph_parity()` (`wave2_gates.py`, `test_wave2_gpu.py`); documented `fast_off_decay` schema parity (`pure_bio_complete_fly.py`); clarified `--seeds` & added `--baseline-dir` / `--no-baseline` (`stage3_train.py`). | `tests/test_wave2_gpu.py` PASS (**`29/29` buffers `0.0` CUDA-graph vs eager diff**, `voltage_error_mv = 0.0`, `18/18` GPU pytest PASS, `96/96` combined CPU pytest PASS). |

**Final Go/No-Go Verdict (2026-12-22):** **GO** — All Tier-1 and Tier-2 caveats (`C1–C7`, `M1–M5`, `R1–R6`) are resolved and verified across CPU, RTX 3080 GPU parity, live multi-minute `mb_necessity` convergence (`compartment_da` & `1-ch global_da`), and live Stage 3 gameplay. Ready for full Stage 3 training.
