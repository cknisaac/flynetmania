# Conductance-Based Two-Compartment (COBA-2C) Dendritic Biophysics & Spiking Lobula/VPN Layer (`spiking-vpn-coba-001`)

[Summary JSON](summary.json) · [Implementation](../../synapses/coba_spiking_vpn.py) · [Tests](../../tests/test_coba_spiking_vpn.py)

Closes the final two stylized point-LIF / rate-VPN approximations in the adult female *Drosophila melanogaster* FlyWire FAFB v783 + MANC rhythm-swarm brain using pure CPU + Numba `1 ms` causal semi-implicit / exact exponential-Euler integration:

1. **Spiking Lobula/VPN Projection Layer (`spiking_vpn_step_1ms`, `spiking_vpn_layer`):** Converts graded 200 Hz visual streams `(T, N_vpn)` into true `1 ms` binary presynaptic spike trains via causal onset adaptation (`tau_ad = 100 ms`, `g_ad = 1.15`) + conductance-based LIF with K+ spike-frequency adaptation (`E_K = -80 mV`, `tau_sfa = 120 ms`). Replaces rate-VPN inputs on both `VPN -> KC` (`295` bilateral afferents) and `VPN -> DN` (`16` staggered spiking VPNs across the 4 real DN pathways).
2. **Conductance-Based Two-Compartment (COBA-2C) Neurons (`coba_2c_step_1ms`):** Separate dendritic (`V_d`: ACh `E_exc = 0 mV`, GABA/GluCl-alpha `E_inh = -70 mV`, leak `E_L = -55 mV`, axial coupling `g_c = 2 nS`) and somatic/SIZ (`V_s`: `V_th = -45 mV`, `V_reset = -60 mV`, true conductance-based K+ AHP `E_K = -80 mV`, `tau_ahp = 90 ms`) compartments integrated with unconditionally stable 2x2 semi-implicit Backward Euler / exact exp-Euler. **Divisive dendritic shunting and sublinear 2-lane chord saturation emerge naturally from Ohm's law** with zero artificial L2 division formula on the MBON dendrites.

## Verification Gates (`all_gates_passed = True`)

| Gate | Status | Key Measurement |
|---|---|---|
| `voltage_reversal_bounds` | **PASS** | `10x`/`100x` bursts stay strictly inside `[-80, 0] mV` (`[-66.97, -35.84] mV`); closed-loop Seed 7201: `[-77.33, -27.11] mV` |
| `natural_coba_shunting_sublinearity` | **PASS** | 2x chord/single dendritic ratio = **`1.454`** (`< 1.75`); `g_inh = 2 nS` shunts `V_d` by **`74.0%`**; `200 nS` pure `g_inh` min `V_d = -69.876 mV >= -70.0 mV`; `tau_eff`: `12 ms -> 4 ms` |
| `spiking_vpn_sensory_fidelity` | **PASS** | 4-lane linear decode on `7201_singles`: **`99.50%`** (`L: 99.50%`, `R: 100.00%`); VPN onset rates `L=5.56 Hz`, `R=10.01 Hz` (`5-45 Hz`); **`0`** steady-state stripe spikes (`t >= 0.5 s`) across synthetic & archived `visual-delay-001` stripes |
| `closed_loop_coba_learning_seed7201` | **PASS** | Beats `rotated` and `visual_off (< 1%)` on all 3 tasks (`singles`, zero-shot `chords`, unseen `song`) with full Track 3 VNC/FeCO motor plant |
| `strict_causality` | **PASS** | Bit-identical pre-cutout traces across `coba_2c_step_1ms` (`True`), `spiking_vpn_to_coba_kc` (`True`), and full closed-loop brain (`True`) |

## Seed `7201` Closed-Loop Benchmark (Spiking-VPN + COBA-2C + Track 3 VNC/FeCO)

Zero artificial L2 dendritic division, zero rate-VPN drives, zero hardcoded hold timer (`295` COBA KCs, `11` COBA-2C bilateral MBONs with `17` real v783 cross-talk edges, `2` COBA-2C relays, `4` COBA-2C DNs with somatic K+ AHP, Track 3 `vnc_premotor_step_1ms`):

| Task | Arm | osu!lazer Acc | Exact Keys | All First Great+ | Chord Dual First Great+ | Mean Utility | Total Downs |
|---|---|---:|---:|---:|---:|---:|---:|
| `singles` | `initial` | **26.56%** | 15.25% | 8.50% | — | -0.372 | 665 |
| `singles` | `trained` | **48.03%** | 48.00% | 23.75% | — | +0.009 | 460 |
| `singles` | `rotated` | **9.45%** | 4.50% | 3.25% | — | -0.791 | 460 |
| `singles` | `visual_off` | **0.25%** | 0.25% | 0.25% | — | -0.995 | 16 |
| `chords` | `initial` | **31.38%** | 8.50% (17/200) | 1.50% | 1.50% (3/200) | -0.282 | 582 |
| `chords` | `trained` | **38.99%** | 8.00% (16/200) | 2.50% | 2.50% (5/200) | -0.160 | 416 |
| `chords` | `rotated` | **29.58%** | 3.50% (7/200) | 2.00% | 2.00% (4/200) | -0.348 | 416 |
| `chords` | `visual_off` | **0.00%** | 0.00% (0/200) | 0.00% | 0.00% (0/200) | -1.000 | 2 |
| `song` | `initial` | **31.07%** | 14.67% | 12.50% | 0.00% (0/28) | -0.254 | 258 |
| `song` | `inherited` | **42.04%** | 29.35% | 15.22% | 3.57% (1/28) | -0.087 | 225 |
| `song` | `inherited_rotated` | **19.01%** | 3.26% | 6.52% | 0.00% (0/28) | -0.560 | 225 |
| `song` | `trained` | **40.94%** | 24.46% | 17.39% | 3.57% (1/28) | -0.094 | 200 |
| `song` | `rotated` | **18.31%** | 3.26% | 5.98% | 3.57% (1/28) | -0.588 | 200 |
| `song` | `visual_off` | **0.00%** | 0.00% | 0.00% | 0.00% (0/28) | -1.000 | 5 |

## Drop-In `@njit` API for the Unified 6-Seed Brain

- `pack_coba_2c_coeffs(params=None, dg_ahp_ns=None, ref_steps=None)` & `coba_2c_step_1ms(v_d, v_s, g_ahp, ref, g_d_exc, g_d_inh, g_s_exc, g_s_inh, coeffs)`
- `pack_spiking_vpn_coeffs(params=None, ...)` & `spiking_vpn_step_1ms(v_vpn, ref_vpn, g_sfa, s_vpn, g_in_exc, coeffs)` & `spiking_vpn_layer(x_vpn, g_drive_ns, tau_ad_s, g_ad, polarity, coeffs, init_ad_to_first=False)`
- `pack_coba_kc_coeffs(params=None)` & `coba_kc_step_1ms(v_kc, ref_kc, g_sfa, s_kc, s_apl, g_exc_in, coeffs)` & `spiking_vpn_to_coba_kc_stream(x_in, params=None, proj_matrix=None)`

## Verification & Replay

```powershell
.\.venv\Scripts\python.exe -m synapses.coba_spiking_vpn --verify
.\.venv\Scripts\python.exe -m pytest tests/test_coba_spiking_vpn.py -q
```
