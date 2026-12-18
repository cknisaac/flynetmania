# How much timing survives?

[Protocol](../../research/FAST_TIMING.md) · [All nine movies](signals.json) · [Exact roots and counts](convergence.json) · [Configuration](config.json)

Median cosine for pairs around 1 s and counts of unique raw-template matches out of 27. Every raw query is its own template. The raw row checks the method. All filtered rows scored zero within 15.5 ms.

| Decay (ms) | 50 ms apart | 200 ms apart | Within 37.5 ms | Within 50 ms | Median absolute error (ms) |
|---:|---:|---:|---:|---:|---:|
| raw | .8702 | .1620 | 27 | 27 | 0 |
| 50 | .8657 | .1555 | 18 | 25 | 35 |
| 100 | .9071 | .3272 | 11 | 15 | 50 |
| 200 | .9573 | .6375 | 1 | 5 | 105 |
| 500 | .9878 | .8852 | 0 | 2 | 220 |
| 1000 | .9944 | .9444 | 0 | 0 | 360 |
| 5000 | .9973 | .9670 | 0 | 0 | 680 |

At a 50 ms separation the median unit-vector uncertainty radius falls from .255 raw to .036 at five seconds. A decoder with consecutive noiseless states can still recover every input by subtracting q times the previous state and dividing by 1−q, where q = exp(−5/decay_ms). Independent additive errors of equal variance on those states have their standard deviation multiplied by 1414 at five seconds, versus 14 at 50 ms. This concerns noise added **after** filtering. No neuronal noise level was assumed. The trace is mathematically invertible. The offline template test mixes lag and smoothing and gives no bound on an optimized decoder or trained performance.

## Where could a fast branch meet learned output?

Each cell below receives paths from all three MBONs within three edges. Counts sum direct visual projection contacts on pairs with at least five contacts. Matched counts use exact IDs from the 250 model inputs, of which 210 occur in this annotation. No inferred replacement IDs.

| Target | Visual left / right | Matched left / right | Left total incoming, all strengths |
|---|---:|---:|---:|
| DNp42 | 48 / 103 | 30 / 0 | 5982 |
| DNp10 | 598 / 91 | 18 / 0 | 10560 |
| DNp07 | 2084 / 1573 | 0 / 0 | 6019 |
| DNp01 | 1918 / 2367 | 0 / 0 | 10580 |
| DNa02 | 402 / 349 | 0 / 0 | 14836 |
| DNg13 | 58 / 31 | 43 / 0 | 6202 |

Left DNp01 recovers LC4 (1401) and LPLC2 (495). Left DNp07 has 1071 LPLC4 contacts. Neither has strong direct coverage in this projection. Left DNp42 has ten contacts each from LTe51, LT67 and MTe28, alongside [MBON20 input](../descending-001/README.md). This supports a convergence hypothesis. Contacts alone do not show that MBON activity gates a response, which stimulus excites these neurons, or whether visual KC calcium is fast.

Replay with `python -m synapses.fast_timing --verify` using the pinned visual and FlyWire caches.

## Prospective follow-up

[Optics.stream](../../behavior/stream.py) already computes individual projection activities before KC pooling. Capture these for the three left targets with strong matched edges. Check KC reproduction within .001 maximum absolute error against the archives. Use contact-weighted mean drive on matched pairs only, compare with stripe-only replay and report absolute peak deviations over the first two seconds relative to 1 s. Count ties or no response separately. No delay adjustment, fitting, gating or player access. The existing random channel mixtures are synthetic and the matched subset covers little of the full input.
