# Visual → MB Pass 1 · Nonlinear & Spherical Left-Eye Registration

[Results](summary.json) · [Manifest](study.json) · [Baseline Stage 7](../registration-001/README.md)

**Any configuration passed the 1.0 ray-spacing target?** `False`  
**Best held-out median error:** `2.307` ray spacings (`filtered_ge5` · `poly2_sphere_ridge1`, `n = 36`, `p = 0.0010`).

Mollweide nearest-neighbor median spacing = `0.07120`; 3D spherical nearest-neighbor median angle = `5.219°` (round-trip inversion max error `4.00e+00`).

| Anchor set | Method | Targets | Median error (spacings) | Mollweide error | Within <= 1.0 | Perm median | p | Localized |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `filtered_ge5` | `affine_mollweide` | 36 | 2.582 | 2.582 | 6/36 | 5.026 | 0.0010 | `False` |
| `filtered_ge5` | `poly2_mollweide_ridge1` | 36 | 2.561 | 2.561 | 5/36 | 5.667 | 0.0010 | `False` |
| `filtered_ge5` | `tps_mollweide_lam1` | 36 | 2.393 | 2.393 | 7/36 | 7.164 | 0.0010 | `False` |
| `filtered_ge5` | `affine_sphere` | 36 | 3.046 | 2.745 | 6/36 | 6.736 | 0.0010 | `False` |
| `filtered_ge5` | `poly2_sphere_ridge1` | 36 | 2.307 | 2.512 | 6/36 | 7.503 | 0.0010 | `False` |
| `filtered_ge5` | `tps_sphere_lam1` | 36 | 2.512 | 2.882 | 4/36 | 8.908 | 0.0010 | `False` |
| `unfiltered_ge1` | `affine_mollweide` | 123 | 2.932 | 2.932 | 7/123 | 6.510 | 0.0010 | `False` |
| `unfiltered_ge1` | `poly2_mollweide_ridge1` | 123 | 2.830 | 2.830 | 9/123 | 6.577 | 0.0010 | `False` |
| `unfiltered_ge1` | `tps_mollweide_lam1` | 123 | 3.591 | 3.591 | 7/123 | 7.737 | 0.0010 | `False` |
| `unfiltered_ge1` | `affine_sphere` | 123 | 3.496 | 3.351 | 7/123 | 8.836 | 0.0010 | `False` |
| `unfiltered_ge1` | `poly2_sphere_ridge1` | 123 | 2.891 | 3.190 | 8/123 | 8.873 | 0.0010 | `False` |
| `unfiltered_ge1` | `tps_sphere_lam1` | 123 | 3.775 | 3.650 | 12/123 | 10.050 | 0.0010 | `False` |

## Replay

Run `python -m vision.registration_pass --verify` with `.cache/visual-002`.
