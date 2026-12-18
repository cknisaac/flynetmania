# Closed-Loop Biological OD9 Timing Pilot (`bio-od9-001`)

[Results](summary.json) · [Manifest](study.json) · [Documentary comparison](comparison.mp4) · [Implementation](../../synapses/bio_od9_pilot.py)

End-to-end closed-loop OD9 pilot wiring all three validated biological stages on three fresh unseen seeds (`6101, 6102, 6103`), with **zero lookup tables, zero random Gaussian channel mixtures, zero chart timestamps in vision/plasticity/motor, and zero edits to `results/local-001/` or closed OD9 test sets**:
- **Stage 1 (Visual → MB):** 24-type direct 1-hop FlyWire v783 FlyVis projection (`visual-connectome-002`) + native visual fields + full NT-signed VPN→KC + causal APL/SFA KC adaptation.
- **Stage 2 (Unified Plasticity):** Fast-tag (`50 ms`) / slow-capture action-conditional eligibility + clearance-filtered PAM/PPL1 dopamine → Dop1R1/*dunce* PDE gating → bounded opponent weights `w+, w- ∈ [0, 1]`.
- **Stage 3 (MBON → Relay → DN → Key):** Disinhibitory `MBON → GABAergic MBON20 → left DNp42` (receiving 30 matched direct visual projection contacts with causal onset adaptation) → rising-edge hysteresis key-down switch (`20/10/40 ms`).

## Cohort Means Across 3 Fresh Seeds (`6101–6103`, 400 unseen notes each)

| Stage | Arm | First Great+ | First Hit | Mean Utility | Excess / Note | Misses / 400 | Total Downs | Blank Hz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `familiar` | `initial` | 0.33% | 2.00% | -0.971 | 0.003 | 391.3 | 68.0 | 0.000 |
| `familiar` | `plastic` | 18.25% | 39.58% | -0.280 | 0.206 | 220.0 | 294.0 | 0.150 |
| `familiar` | `yoked` | 11.83% | 27.17% | -0.433 | 0.308 | 254.0 | 374.0 | 0.228 |
| `familiar` | `rate_post` | 3.83% | 12.67% | -0.743 | 0.276 | 328.7 | 294.0 | 0.762 |
| `familiar` | `visual_off` | 0.00% | 0.00% | -1.000 | 0.000 | 400.0 | 0.0 | 0.000 |
| `transfer` | `initial` | 0.50% | 3.42% | -0.953 | 0.007 | 385.3 | 78.3 | 0.002 |
| `transfer` | `plastic` | 13.42% | 38.67% | -0.349 | 0.234 | 229.7 | 306.7 | 0.176 |
| `transfer` | `yoked` | 9.75% | 29.67% | -0.445 | 0.350 | 250.0 | 403.3 | 0.207 |
| `transfer` | `rate_post` | 2.08% | 8.58% | -0.817 | 0.289 | 349.0 | 306.7 | 0.780 |
| `transfer` | `visual_off` | 0.00% | 0.00% | -1.000 | 0.000 | 400.0 | 0.0 | 0.000 |

## Key Findings & Honest Limits

- **Genuine closed-loop emergence from pixels + scalar OD9 feedback:** On unseen `familiar` notes, trained `plastic` lifted first-attempt Great+ from `0.33%` → **`18.25%`** (`55×`), first-attempt hits from `2.00%` → **`39.58%`**, and mean utility from `-0.971` → **`-0.280`** (`+0.690`). On unseen `transfer` speeds and syncopations, first-attempt Great+ rose from `0.50%` → **`13.42%`** (`27×`) and utility from `-0.953` → **`-0.349`** (`+0.604`).
- **Outperforms all controls with fewer presses than yoked:** `plastic` beat `yoked`, `rate_post`, `initial`, and `visual_off` on both `familiar` and `transfer` utility and first-attempt Great+, while making ~80–97 *fewer* total presses and `-0.10` to `-0.12` *lower* excess presses per note than `yoked`. Disconnecting visual inputs (`visual_off`) collapsed taps to `0.0` (`400/400` misses).
- **Why `yoked` also rose above `initial`:** Donor misses (`-1.0`) globally disinhibit `MBON20 → DNp42` (`374–403` downs), letting `DNp42`'s direct visual inputs trigger rough crossing presses—whereas action-contingent `plastic` refines both timing precision and press restraint on top of that anatomical scaffold.
- **Honest gap vs. engineered `local-001`:** Excess presses (`0.206–0.234`) remain higher and first-attempt Great+ (`18.25%` familiar / `13.42%` transfer) remains below the engineered 666-pattern lookup controller (`32.1%` / `31.6%` in `local-001`).

## Replay & Verification

Run `python -m synapses.bio_od9_pilot --verify` (with `runs/bio-od9-001` rendered via `python -m synapses.bio_od9_streams`).
