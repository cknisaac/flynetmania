# Biophysical VNC Premotor + Size-Principle Motor Pool + Antagonist + FeCO Circuit (`vnc-premotor-001`)

[Summary](summary.json) · [Implementation](../../synapses/vnc_premotor_circuit.py) · [Tests](../../tests/test_vnc_premotor.py)

Upgrades the single-MN stub in `synapses/vnc_motor.py` to a causal `1 ms` CPU/Numba *Drosophila* VNC premotor and tibial biomechanics circuit grounded in published physiology (Azevedo et al. 2020 *eLife*, 2024 *Nature*; Cheong et al. 2024 MANC; Ache et al. 2019 *eLife*; Mamiya et al. 2018 *Neuron*).

## Circuit Architecture (Zero Hardcoded Hold Timer)

1. **Cervical connective delay (`5 ms`):** strictly causal ring buffer from descending neuron (`DN`) to VNC.
2. **MANC-inspired VNC premotor interneuron layer:** spiking cholinergic `IN_exc` (flexor drive) + reciprocal GABAergic `IN_inh` (suppresses antagonist extensor during active flexion).
3. **Size-principle tibial flexor motor pool + antagonist extensor:**
   - `MN_slow` (`v_th = -49 mV`, `tau_m = 14 ms`, `tau_f = 55 ms`, `k_f = 0.14`): recruits **first** on weak drive for low-amplitude graded posture force without closing the micro-switch on stray noise.
   - `MN_fast` (`v_th = -42 mV`, `tau_m = 8 ms`, `5 ms` NMJ, `tau_ca = 8 ms`, `tau_f = 20 ms`, `k_f = 1.00`): recruits on strong DN drive for ballistic key taps.
   - `MN_ext` (`~10.0 Hz` tonic resting tone, `tau_f = 35 ms`, `k_f = 0.26`): holds tibia lifted off switch at rest (`x_joint < 0`), silenced by `IN_inh` during flexion, and rebounds to actively lift the tibia upon DN offset.
4. **FeCO proprioceptive feedback (`feco_pos`, `feco_vel`):** driven by net joint displacement `x_joint = (force_slow + force_fast) - force_ext`, feeding back onto `MN_ext` (braking/rebound) and `IN_inh` (disinhibition) to damp overshoot and sharpen release.
5. **Micro-switch interface:** closes at `x_joint >= 0.12`, releases naturally at `x_joint <= 0.045` on the `5 ms` (`200 Hz`) OD9 polling clock.

## Open-Loop Biomechanical Gates (`7/7 PASS`)

- **`silent_zero_presses` (`True`):** `0` presses over `5000 ms`, `10.00 Hz` tonic `MN_ext` tone holding `x_joint <= 0.0000` (min `-0.0514`).
- **`size_principle_recruitment` (`True`):** weak `10 Hz` drive (`amp=0.50`) recruits `MN_slow` (`10` spikes) with `0` `MN_fast` spikes and `0` presses; recruitment thresholds `amp_slow = 0.4` < `amp_fast = 0.85`.
- **`single_twitch_latency_and_release` (`True`):** single strong DN spike recruits `MN_slow` (`+10 ms`) before `MN_fast` (`+11 ms`) -> **`20 ms` DN→switch latency** (Ache et al. `21 ± 4 ms`), **`30 ms` natural hold**, `replay_score` Marvelous hit (`True`); 20-phase tonic cycle sweep latency `[20, 20] ms`, hold `[30, 35] ms`; physiological doublet (`12 ms` ISI) -> `1` clean press (`20 ms` lat, `60 ms` hold).
- **`antagonist_and_feco_damping` (`True`):**

| Condition | Natural Hold (`ms`) | Peak→Release Fall (`ms`) | Peak Overshoot (`x_joint`) | `MN_ext` Spikes | `12.5 Hz` (`80 ms`) Min Release Gap (`ms`) |
|---|---:|---:|---:|---:|---:|
| **Intact VNC (`MN_ext` + FeCO)** | **`30`** | **`24`** | **`0.2112`** | `26` | **`45`** |
| FeCO ablated (`ablate_feco=True`) | `55` | `45` | `0.2150` | `24` | `15` |
| Extensor ablated (`ablate_ext=True`) | `60` | `51` | `0.2509` | `0` | `15` |
| Both ablated | `60` | `51` | `0.2509` | `0` | — |

- **`sustained_burst_no_chatter` (`True`):** `500 ms` `50 Hz` DN burst -> **`1` held press** (`0` chatter), **`550 ms` natural hold**.
- **`rapid_song_tempo_separation` (`True`):** `125 ms` (`8 Hz`) -> **`8/8` taps** (latencies `[20, 20, 20, 20, 20, 20, 20, 20] ms`); `100 ms` (`10 Hz`) -> **`10/10` taps** (latencies `[20, 20, 20, 20, 20, 20, 20, 20, 20, 20] ms`).
- **`strict_causality` (`True`):** future DN perturbations leave all prior `1 ms` / `5 ms` muscle, FeCO, and switch traces bit-identical.

## Drop-In Integration & Verification

Call `init_vnc_premotor_state(4)` and `pack_vnc_premotor_coeffs()`, then invoke `vnc_premotor_step_1ms(state[k], neck_buf[k], nmj_slow_buf[k], nmj_fast_buf[k], nmj_ext_buf[k], step_ms, dn_sp, coeffs)` inside any `@njit` 1 ms substep loop.

Replay & verify: `python -m synapses.vnc_premotor_circuit --verify`.
