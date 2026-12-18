# Visual -> MB Pass 3 · Direct 1-Hop Full-FlyVis Connectome Projection + NT-Signed VPN->KC

[Results](summary.json) · [Weights](weights.npz) · [Manifest](study.json)

Resolved `240/250` VPNs in FlyWire v783.  
Exported all **`24`** non-receptor `MODELED` FlyVis optic-lobe cell types making direct `>= 5`-contact synapses onto resolved VPNs (`17,332` total contacts reaching **`184`** VPNs; `154` matched native/disk fields; 1,200 FlyVis model 000 sweeps extracted in `24.1s`).

Exported FlyVis cell types (sorted):  
`L2, L3, L4, L5, Mi10, Mi15, Mi4, Mi9, T2, T2a, T3, Tm16, Tm20, Tm3, Tm4, Tm5a, Tm5b, Tm5c, TmY10, TmY15, TmY3, TmY4, TmY5a, TmY9`

VPN/LVIN -> KC neurotransmitter annotations (FlyWire v783 `top_nt`): `{'acetylcholine': 59, 'gaba': 5, 'glutamate': 3, 'unresolved': 12}` — `5` GABAergic sources (`275` contacts: `LT43, LT43, CL063, MB-C1, PLP131`), `3` glutamatergic sources (`42` contacts).

| Field pooling | Arm (`FlyVis->VPN` / `VPN->KC`) | Active VPNs | Active KCs | Position | Direction | Speed | Pass (`>=70%` all) |
|---|---|---:|---:|---:|---:|---:|---|
| `disk_matched` | `direct_unsigned__kc_unsigned` | 117 | 131 | 98.5% | 100.0% | 97.5% | `True` |
| `disk_matched` | `direct_unsigned__kc_gaba_signed` | 117 | 124 | 98.0% | 100.0% | 97.5% | `True` |
| `disk_matched` | `direct_unsigned__kc_nt_signed` | 117 | 124 | 98.0% | 100.0% | 97.5% | `True` |
| `disk_matched` | `direct_signed__kc_unsigned` | 117 | 122 | 99.5% | 100.0% | 95.5% | `True` |
| `disk_matched` | `direct_signed__kc_gaba_signed` | 117 | 115 | 98.0% | 100.0% | 94.5% | `True` |
| `disk_matched` | `direct_signed__kc_nt_signed` | 117 | 115 | 98.5% | 100.0% | 94.5% | `True` |
| `native_matched` | `direct_unsigned__kc_unsigned` | 117 | 126 | 90.5% | 99.5% | 98.0% | `True` |
| `native_matched` | `direct_unsigned__kc_gaba_signed` | 117 | 121 | 91.0% | 99.5% | 98.0% | `True` |
| `native_matched` | `direct_unsigned__kc_nt_signed` | 117 | 121 | 91.0% | 99.5% | 98.0% | `True` |
| `native_matched` | `direct_signed__kc_unsigned` | 117 | 122 | 93.0% | 99.0% | 95.5% | `True` |
| `native_matched` | `direct_signed__kc_gaba_signed` | 117 | 118 | 93.0% | 99.0% | 95.5% | `True` |
| `native_matched` | `direct_signed__kc_nt_signed` | 117 | 118 | 93.5% | 99.0% | 95.5% | `True` |

## Replay

Run `python -m vision.full_connectome_projection --verify` with `.cache/visual-002`.
