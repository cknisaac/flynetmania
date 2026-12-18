# Partial direct input at the crossing

[Protocol and anatomy](../README.md) · [Configuration and IDs](config.json) · [Projected activity](projected.npz) · [All peaks](peaks.json) · [KC replay check](reproduction.json)

On GPU, all 12 screen replays matched the archived KC streams to a maximum absolute difference of 0.00000334. For each left target, take the mean of the matched projection channels weighted by contact count, subtract the stripe-only control and find the largest absolute deviation over two seconds. All peaks were unique. The nine movies reuse three speeds and three channel mixtures.

| Left target | Median absolute offset | Within 15.5 ms | Within 37.5 ms | Within 50 ms |
|---|---:|---:|---:|---:|
| DNp42 | 15 ms | 5/9 | 8/9 | 8/9 |
| DNp10 | 20 ms | 4/9 | 6/9 | 6/9 |
| DNg13 | 140 ms | 0/9 | 0/9 | 0/9 |

For DNp42 the signed offsets in milliseconds were −55, −15, +10 at 650 px/s, −30, −5, +20 at 800 and −10, +5, +30 at 950. The projected deviation was positive throughout the nine peaks. This measures a retrospective peak in simulated input. The matched channels cover 30 of 5982 contacts. They use synthetic channel mixtures, omit other inputs and have no measured propagation delay. A peak finder using the future or a separate blank movie cannot be used as the player's trigger.

Recompute with `python -m synapses.direct_drive --verify`. A new capture needs the pinned GPU environment and an unused output directory. The game, decision weights and player recordings were untouched.
