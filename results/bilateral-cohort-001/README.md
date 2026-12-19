# Unseen Bilateral 4-Lane Cohort (`7301–7303`) & Seed `7201` Pre-KC VPN Streams (`bilateral-cohort-001`)

[Summary JSON](summary.json)

Strictly pixels-only, zero-chart-leak FlyVis-24 FAFB v783 bilateral visual streams for three completely unseen out-of-sample generalization seeds (`7301, 7302, 7303` × 5 phases = 15 left-eye + 15 right-eye/DN4 streams) plus pre-KC active lobula/medulla VPN projection streams for Seed `7201` (`singles`, `chords`, `song`).

## 1. Rendered Cohort Artifacts

- **Left eye (`runs/bio-lanes-002/`)**: `15` streams (`7301, 7302, 7303` × `singles_train, singles, chords, practice, song`), exact schema match to `runs/bio-lanes-001/` (`_kc.npy` `(T, 147)`, `_dn.npy` `(T,)`, `_whole.npy` `(T,)`, SHA-256 `.json`).
- **Right eye + per-DN `dn4` (`runs/bio-lanes-bilateral-002/`)**: `15` streams (`7301, 7302, 7303` × 5 phases), exact schema match to `runs/bio-lanes-bilateral-001/` (`_kc_right.npy` `(T, 148)`, `_dn4.npy` `(T, 4)`, horizontally mirrored right eye, verified pixel digest match against `runs/bio-lanes-002/`).
- **Pre-KC VPN streams (`runs/bio-lanes-vpn-001/`)**: Seed `7201` × `singles, chords, song` (`_vpn_l.npy` `(T, 117)` float32, `_vpn_r.npy` `(T, 189)` float32) + `vpn_connectome.npz` (`W_vpn_kc_l` `(117, 147)`, `W_vpn_kc_r` `(189, 148)`, NT-signed).

## 2. 5-Fold Linear 4-Lane Decode on Unseen Cohort (`7301–7303` Singles)

| Seed | Population | Units (Active) | Hit Window (`t ± 10`) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |
|---|---|---:|---:|---:|---:|
| `7301` | `kc_left` (147) | 147 (134) | 100.00% | 100.00% | 98.50% |
| `7301` | `kc_right` (148) | 148 (144) | 100.00% | 100.00% | 99.75% |
| `7301` | **`bilateral` (295)** | 295 (278) | 100.00% | 100.00% | 99.75% |
| `7302` | `kc_left` (147) | 147 (134) | 100.00% | 100.00% | 98.50% |
| `7302` | `kc_right` (148) | 148 (144) | 100.00% | 100.00% | 100.00% |
| `7302` | **`bilateral` (295)** | 295 (278) | 100.00% | 100.00% | 100.00% |
| `7303` | `kc_left` (147) | 147 (134) | 100.00% | 100.00% | 97.50% |
| `7303` | `kc_right` (148) | 148 (144) | 100.00% | 100.00% | 100.00% |
| `7303` | **`bilateral` (295)** | 295 (278) | 100.00% | 100.00% | 100.00% |

### Cross-Seed Mean (`7301–7303` Singles)

| Population | Hit Window (`t ± 10`) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |
|---|---:|---:|---:|
| `kc_left` (147) | 100.00% | 100.00% | 98.17% |
| `kc_right` (148) | 100.00% | 100.00% | 99.92% |
| **`bilateral` (295)** | 100.00% | 100.00% | 99.92% |

## 3. Seed `7201` Pre-KC VPN Export & Exact `VPN -> KC` Algebraic Consistency

- **Connectome (`runs/bio-lanes-vpn-001/vpn_connectome.npz`)**: SHA-256 `654532cb6f3e0378...`, `117/250` active left VPNs -> `147` left `KCg-d` (`1000` pos / `266` neg NT-signed weights), `189/254` active right VPNs -> `148` right `KCg-d` (`1742` pos / `397` neg NT-signed weights).

| Phase | Frames | Left VPN Shape | Left `relu(vpn_l @ W_l)` Max Err (f64 / f32) | Right VPN Shape | Right `relu(vpn_r @ W_r)` Max Err (f64 / f32) |
|---|---:|---|---:|---|---:|
| `singles` | 64,361 | `(64361, 117)` | `4.84e-08` / `4.84e-08` | `(64361, 189)` | `3.73e-08` / `3.73e-08` |
| `chords` | 32,350 | `(32350, 117)` | `5.96e-08` / `5.96e-08` | `(32350, 189)` | `4.47e-08` / `4.47e-08` |
| `song` | 13,120 | `(13120, 117)` | `6.33e-08` / `6.33e-08` | `(13120, 189)` | `4.84e-08` / `4.84e-08` |

## 4. Verification & Replay

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"; .\.venv\Scripts\python.exe -m vision.bilateral_cohort_streams --verify
$env:VISUAL_KC_CACHE=".cache/visual-002"; .\.venv\Scripts\python.exe -m pytest tests/test_bilateral_cohort_streams.py -q
```
