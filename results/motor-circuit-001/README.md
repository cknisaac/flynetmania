# Open-loop MBON → relay → DN → key-down motor circuit

[Full study JSON](study.json) · [Summary JSON](summary.json) · [Descending anatomy](../descending-001/README.md) · [Direct visual projection](../fast-timing-001/direct/README.md)

**All open-loop falsification & controllability gates passed:** `True`.

Strictly causal 200 Hz (`dt = 5 ms`, `tau = 15 ms`) leaky-integrator firing-rate models of both FlyWire v783 pathways feeding a minimal rising-edge `DN -> key down` switch (`theta_on = 1.0`, `theta_off = 0.5`, 20 ms actuator latency, 10 ms key hold, 40 ms refractory release, hysteresis reset below `theta_off`). Zero game timestamps, zero blank subtraction inside the controller, and zero retrospective peaks. Every generated event trace is verified with `behavior.records.verify_events`.

## 1. Intact vs. relay-disabled vs. direct visual-only vs. visual-disconnect (neutral MBON drive = 1.0)

| Pathway | Condition | Stripe taps (0 px/s, 3 movies) | Moving triggered (9 movies) | Multi-tap movies | Mean moving DN peak | Clean release |
|---|---|---:|---:|---:|---:|---|
| DNp42 (via GABA MBON20) | `intact` | 0 (0.00 Hz) | 5/9 | 0/9 | 1.251 | `True` |
| DNp42 (via GABA MBON20) | `relay_disabled` | 0 (0.00 Hz) | 9/9 | 0/9 | 1.801 | `True` |
| DNp42 (via GABA MBON20) | `direct_visual_only` | 0 (0.00 Hz) | 8/9 | 0/9 | 1.401 | `True` |
| DNp42 (via GABA MBON20) | `visual_disconnect` | 0 (0.00 Hz) | 0/9 | 0/9 | 0.087 | `True` |
| DNp10 (via ACh VES013) | `intact` | 0 (0.00 Hz) | 6/9 | 0/9 | 1.584 | `True` |
| DNp10 (via ACh VES013) | `relay_disabled` | 0 (0.00 Hz) | 6/9 | 0/9 | 1.331 | `True` |
| DNp10 (via ACh VES013) | `direct_visual_only` | 0 (0.00 Hz) | 6/9 | 0/9 | 1.231 | `True` |
| DNp10 (via ACh VES013) | `visual_disconnect` | 0 (0.00 Hz) | 0/9 | 0/9 | 0.366 | `True` |

## 2. Bidirectional MBON drive intervention (LTD low = 0.3 vs. neutral = 1.0 vs. LTP high = 1.7)

| Pathway | MBON drive | Stripe taps | Moving triggered | Mean moving DN peak | CRN P(press) (100 trials) | Offline median |err| | Within 37.5 ms | Within 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DNp42 (intact) | `low` (0.3) | 0 | 9/9 | 1.461 | 1.000 | 40.0 ms | 4/9 | 5/9 |
| DNp42 (intact) | `neutral` (1.0) | 0 | 5/9 | 1.251 | 0.721 | 10.0 ms | 4/9 | 5/9 |
| DNp42 (intact) | `high` (1.7) | 0 | 3/9 | 1.041 | 0.347 | 20.0 ms | 3/9 | 3/9 |
| DNp10 (intact) | `low` (0.3) | 0 | 9/9 | 1.701 | 0.979 | 45.0 ms | 2/9 | 5/9 |
| DNp10 (intact) | `neutral` (1.0) | 0 | 6/9 | 1.584 | 0.697 | 80.0 ms | 2/9 | 3/9 |
| DNp10 (intact) | `high` (1.7) | 0 | 6/9 | 1.466 | 0.667 | 75.0 ms | 2/9 | 3/9 |

### Sign & relay causality

- **Primary (`DNp42` via GABAergic `MBON20`, 178/22/31 in, 166 GABA out):** Depressing excitatory MBON drive (`low = 0.3`) **disinhibits** `DNp42`, raising mean moving DN peak from `1.251` to `1.461` (`9/9` deterministic presses; CRN `P(press)` `0.721` → `1.000`), while elevating MBON drive (`high = 1.7`) suppresses `DNp42` to `1.041` (`3/9` presses; CRN `P(press)` `0.347`). Silencing `MBON20` (`relay_disabled`) disinhibits `DNp42` across all drives and eliminates MBON modulation completely.
- **Alternative (`DNp10` via cholinergic `VES013`, 143 GABA from `MBON20` + 89 ACh from `LHCENT11`, 219 ACh out):** Because `MBON20 -> VES013` (143 GABA contacts) outweighs `LHCENT11 -> VES013` (89 ACh contacts) under equal per-contact efficacy, uniform MBON depression also net-disinhibits `VES013 -> DNp10` (mean peak `1.584` → `1.701`, CRN `P(press)` `0.697` → `0.979`), whereas silencing `VES013` lowers `DNp10` peak from `1.584` to `1.331` and eliminates MBON modulation.
- **`MBON05` glutamatergic sign sensitivity (`DNp42`):** Cholinergic `MBON12` alone is disinhibitory regardless of `MBON05` sign (`mbon12_disinhibitory = True` at `+1` and `True` at `-1`). Under inhibitory GluCl-alpha `MBON05` (`-1`), uniform all-MBON modulation flips sign (`uniform_disinhibitory = False`) because `MBON05` supplies 178/231 contacts onto `MBON20`. Glutamate polarity therefore remains an open physiological constraint.

## 3. Single-press hysteresis & sustained-burst chatter check

- **500 ms continuous supra-threshold DN burst (`r_DN = 1.8`):** emits `1` press (cmd `[500]`, down `[520]`, up `[530]`, clean release `True`).
- **Two separated 300 ms bursts with return to rest:** emits `2` presses (down `[320, 1020]`, clean release `True`).
- **Across all 12 archived movies × 2 pathways × all conditions & drives:** `0` multi-tap movies and `100%` clean release.

## 4. Offline crossing-time audit (strictly outside the circuit, relative to 1,000 ms)

- **DNp42 (`intact`, low/LTD):** 650_818: -40 ms, 650_819: -70 ms, 650_820: -55 ms, 800_818: -30 ms, 800_819: -80 ms, 800_820: -20 ms, 950_818: -10 ms, 950_819: -75 ms, 950_820: +0 ms
- **DNp42 (`intact`, neutral):** 650_818: none, 650_819: none, 650_820: -40 ms, 800_818: none, 800_819: none, 800_820: -10 ms, 950_818: +5 ms, 950_819: +25 ms, 950_820: +10 ms
- **DNp10 (`intact`, low/LTD):** 650_818: -55 ms, 650_819: +40 ms, 650_820: -195 ms, 800_818: -25 ms, 800_819: +45 ms, 800_820: -145 ms, 950_818: +0 ms, 950_819: +40 ms, 950_820: -115 ms
- **DNp10 (`intact`, neutral):** 650_818: -50 ms, 650_819: none, 650_820: -185 ms, 800_818: -20 ms, 800_819: none, 800_820: -140 ms, 950_818: +0 ms, 950_819: none, 950_820: -110 ms

## Caveats & reproduction

- Matched direct visual inputs cover only 30/5,982 contacts on left `DNp42` and 18/10,560 contacts on left `DNp10`, using synthetic channel mixtures (`818, 819, 820`) from `fast-timing-001/direct/projected.npz`.
- `DNp10` landing leg extension is flight-state gated in vivo; this open-loop study assumes an active state.
- Recompute and verify byte-for-byte with `python -m synapses.motor_circuit --verify`.
