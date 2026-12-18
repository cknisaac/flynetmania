# Single-Fly 4-DN Connectome & Spiking VNC Muscle-Twitch Switch (`vnc-motor-001`)

[Summary](summary.json) · [Connectome matrices](connectome_4dn.npz) · [Implementation](../../synapses/vnc_motor.py)

Audits the FlyWire FAFB v783 single-animal 4-DN sub-connectome and replaces the hardcoded 40 ms key-hold timer with a causal `1 ms` spiking VNC leg motor neuron (`MN`) + 2nd-order neuromuscular twitch force switch (Azevedo et al. 2020/2024; Ache et al. 2019).

## Four Distinct Real FlyWire v783 Pathways (One Female Fly)

| Channel | Visual MBON Compartment (`KCg-d` partners / syn) | Relay (`v783`) | Descending Neuron (`v783`) | Published Movement |
|---|---|---|---|---|
| 0 | `MBON05_R` (`γ4`, Glut, `111/147`, `965` syn) | `MBON20_L` (GABA, `178→166`) | `DNp42_L` (`720575940618594022`) | Backing up / withdrawal (Braun et al. 2024) |
| 1 | `MBON35_L` (`γ2`, ACh, `36/147`, `248` syn) | **Direct (`109` syn)** | `DNg13_L` (`720575940616471052`) | Leg trajectory / steering (Yang et al. 2023) |
| 2 | `MBON27_L` (`γ5d`, ACh, `109/147`, `1046` syn) | **Direct (`90` syn)** | `DNa03_R` (`720575940630085583`) | Turning / steering (Lee et al. 2024) |
| 3 | `MBON32_L` (`γ2`, GABA, `80/147`, `600` syn) | `LAL018_R` (ACh, `133→221`) + direct (`48`) | `DNa02_R` (`720575940604737708`) | Walking / steering kinematics (Rayshubskiy et al. 2024) |

Real lateral inhibition inside the visual MBONs: `MBON32_L (GABA) → MBON27_L (ACh)` = **`84` synapses**.

## Open-Loop VNC Muscle-Twitch Switch Gates (`5/5 PASS`)

- **Silence control:** `0` presses, `0` MN spikes (`PASS: True`)
- **Single DN spike:** `1` MN spikes, **`20 ms` DN→switch latency** (matches Ache et al. `21 ± 4 ms`), **`45 ms` natural mechanical hold** (`PASS: True`)
- **500 ms 50 Hz DN burst:** **`1` single clean press** (`0` chatter), **`550 ms` natural hold** scaling with burst duration (`PASS: True`)
- **Rapid 125 ms song tempo (`8 Hz`):** **`8/8` cleanly separated taps**, latencies `[20, 20, 20, 20, 20, 20, 20, 20]` ms (`PASS: True`)
- **FlyWire v783 4-DN connectome integrity:** `PASS: True`

## Replay & Verification

Run `python -m synapses.vnc_motor --verify`.
