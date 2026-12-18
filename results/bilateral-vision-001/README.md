# Bilateral Two-Eye Vision & Per-DN Direct FlyVis-24 Drives (`bilateral-vision-001`)

[Summary JSON](summary.json) · [Bilateral Weights](weights_bilateral.npz)

Strictly causal, pixels-only FlyWire FAFB v783 bilateral visual stack (`147` left + `148` right = **`295` bilateral `KCg-d`**) plus distinct per-DN direct `FlyVis-24 -> VPN -> DN` projection drives for all 4 real descending neurons (`DNp42_L, DNg13_L, DNa03_R, DNa02_R`). Zero chart timestamps, zero lane-to-key hardwiring, zero blank subtraction inside the visual stack.

## 1. FlyWire FAFB v783 Optic Column Mapping & Right-Eye `KCg-d` Circuit

- **Optic columns (`column_assignment.csv.gz`)**: `22,595` left neurons (`785` unique `(p, q)` columns; `699` exact 1-to-1 matches) and `22,933` right neurons (`796` unique `(p, q)` columns; `704` exact 1-to-1 matches) mapped onto the 721-column FlyVis hex grid via the zero-parameter hex isomorphism `(u, v) = (-q, q - p)` (outer rim snapped to nearest boundary receptor).
- **Right-eye mirroring**: For the right eye viewing the fronto-parallel monitor, input frames are horizontally mirrored (`frame[..., ::-1]`) before FlyVis so anatomical anterior-posterior (`q - p`) coordinates match the left eye.
- **Right-eye `KCg-d` connectome**: `254` right VPNs (`45` direct to right `KCg-d` + `28` right LVIN relays; `189` active with FlyVis-24 contacts & optic columns; `16,633` direct FlyVis-24 contacts) projecting to **`148` right `KCg-d`** (`146/148` reachable; NT-signed `top_nt`: `{'acetylcholine': 64, 'gaba': 3, 'glutamate': 6}`).
- **1,200 FlyVis-24 sensory probes (right eye, NT-signed)**: `active = 123/148`, `position = 88.0%`, `direction = 100.0%`, `speed = 96.5%` (`sensory_pass = True`).

## 2. 5-Fold Linear 4-Lane Decode on `7201_singles`

| Population | Units (Active) | Hit Window (`t ± 10` frames) | Single Frame (`t = 0`) | Early Approach (`t = -50`) |
|---|---:|---:|---:|---:|
| `kc_left` (147) | 147 (134) | 100.00% | 100.00% | 97.25% |
| `kc_right` (148) | 148 (144) | 100.00% | 100.00% | 100.00% |
| **`bilateral` (295)** | 295 (278) | 100.00% | 100.00% | 100.00% |

## 3. Per-DN Direct FlyVis-24 Visual Projection Drives (`dn4`, NT-Signed)

| DN (`root_id`) | Eye | Direct FlyVis-24 VPNs (`syn -> DN`, NT) | Quiet Base | Hit Delta vs Quiet (`L0..L3`) | Dominant Onset (`tau=250ms`) | Lane Contrast (`max/min`) |
|---|---|---|---|---|---|---:|
| `DNp42_L` (`594022`) | left | `LC36, LT67, LTe51, MTe28` (`35` syn, net=+1.00) | `+0.00760` | `[-0.00356, -0.00555, -0.00618, -0.00546]` | `negative_onset` (`0.00326`) | `2.65x` |
| `DNg13_L` (`471052`) | left | `LT51, LTe42b` (`58` syn, net=+0.48) | `+0.00800` | `[-0.00548, -0.00559, -0.00657, -0.00978]` | `negative_onset` (`0.00279`) | `5.36x` |
| `DNa03_R` (`085583`) | right | `LC33, LPT04_HST, LT51` (`376` syn, net=-0.88) | `-0.00242` | `[+0.00018, -0.00041, -0.01233, -0.00485]` | `negative_onset` (`0.00355`) | `64.74x` |
| `DNa02_R` (`737708`) | right | `LC19, LC33, LPT22, LT51, LT82a` (`231` syn, net=-0.84) | `-0.00335` | `[+0.00022, -0.00039, -0.00200, -0.00304]` | `negative_onset` (`0.00426`) | `11.47x` |

### Honest Polarity & Lane-Coverage Notes
- **`DNp42_L`** (`LTe51, MTe28, LT67, LC36`, 100% ACh `+1`): OFF-sensitive VPNs drop below the dark hit-line quiet baseline when a bright white note crosses, producing a consistent **negative-going onset** (`dn_ad - dn_raw > 0`) across all 4 lanes (hit delta vs quiet `L0..L3 = [-0.003559, -0.005549, -0.006179, -0.005463]`, causal negative-onset peaks `[0.001481, 0.00385, 0.003927, 0.003793]`, contrast `2.65x`).
- **`DNg13_L`** (`LTe42b` ACh `+43`, `LT51` Glut `-15`): Net **negative-going onset** across all 4 lanes (OFF-sensitive `LTe42b` drops and glutamatergic `LT51` inhibits), strongest in Lane 3 (hit delta vs quiet `L0..L3 = [-0.005477, -0.00559, -0.006566, -0.009778]`, causal negative-onset peaks `[0.001104, 0.001497, 0.002648, 0.005913]`, contrast `5.36x`).
- **`DNa03_R`** (`LC33` Glut `-190`, `LT51` Glut `-164`, `LPT04_HST` ACh `+22`): Strongly glutamatergic (`-354` vs `+22` ACh), producing a strong **negative-going onset** in right-hemifield Lanes 2–3 (`-0.01233`, `-0.00485` vs quiet) but minimal response / weak positive rebound in left-hemifield Lanes 0–1 (`+0.00018`, `-0.00041`; causal negative-onset peaks `[0.000171, 0.000174, 0.01107, 0.002796]`, `64.74x` uneven lane contrast reflecting right-eye `LC33/LT51` receptive fields).
- **`DNa02_R`** (`LT51` Glut `-186`, `LC33` Glut `-17`, `LPT22` GABA `-9`, `LC19` ACh `+13`, `LT82a` ACh `+6`): Dominantly inhibitory direct VPNs (`-212` vs `+19` ACh), yielding **negative-going causal onset** peaks across all 4 lanes (`[0.000866, 0.003388, 0.009932, 0.002865]`, contrast `11.47x`), strongest in Lanes 1–3 with weak positive mean hit-delta in far-left Lane 0 (`+0.00022`). Note that `HSS/HSN/HSE` (`T4a/T5a` horizontal motion cells) also synapse onto `DNa02_R` in v783 but have zero FlyVis-24 direct inputs and are excluded from the FlyVis-24 drive.

## 4. Exact FlyWire v783 `295 Bilateral KCg-d -> 8 Bilateral Visual MBONs`

| MBON | FlyWire v783 `root_id` | `top_nt` | Left `KCg-d` (`147`) | Right `KCg-d` (`148`) |
|---|---|---|---:|---:|
| `MBON05_R` | `720575940630496374` | `glutamate` | 111 KCs (965 syn) | 0 KCs (0 syn) |
| `MBON35_L` | `720575940637902938` | `acetylcholine` | 36 KCs (248 syn) | 0 KCs (0 syn) |
| `MBON27_L` | `720575940622979277` | `acetylcholine` | 109 KCs (1046 syn) | 0 KCs (0 syn) |
| `MBON32_L` | `720575940609959637` | `gaba` | 80 KCs (600 syn) | 0 KCs (0 syn) |
| `MBON05_L` | `720575940621164720` | `acetylcholine` | 0 KCs (0 syn) | 105 KCs (1062 syn) |
| `MBON27_R` | `720575940618249797` | `acetylcholine` | 0 KCs (0 syn) | 112 KCs (1079 syn) |
| `MBON32_R` | `720575940638526278` | `gaba` | 0 KCs (0 syn) | 38 KCs (230 syn) |
| `MBON09_R` | `720575940630864847` | `gaba` | 0 KCs (0 syn) | 77 KCs (519 syn) |

> Note: `MBON09_R` is a 2-cell type in FAFB v783; row 7 of `kc_to_mbon` (`(8, 295)`) uses primary cell `720575940630864847` (`77` R-KCs, `519` syn), while sister cell `720575940610964946` (`63` R-KCs, `428` syn) is archived alongside in `kc_to_mbon_all9` (`(9, 295)`) and `kc_to_mbon_pooled_mbon09` (`(8, 295)`).

## 5. Verification & Replay

```powershell
.\.venv\Scripts\python.exe -m vision.bilateral_connectome --verify
.\.venv\Scripts\python.exe -m pytest tests/test_bilateral_connectome.py -q
```
