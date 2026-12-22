# Native motor eligibility trial

[Qualification](gates.json) passed on the 140,923-neuron compliant model. [Reopened records](scores.json) cover the naive baseline, all three training songs and four controls. The local frozen weights in `results/wave2-native-002/trained.npz` contain 1,399 KC and 11 auditory edge magnitudes. The model used the [second configuration](../../research/WAVE2.md) with 3 ms hold refractoriness. Run `python -m synapses.wave2_study NEW_RUN --fast --profile motor` with the local sensory caches to repeat it.

| Stage | Accuracy | Misses | DNs above 50 Hz |
|---|---:|---:|---:|
| CC untrained | 95.75% | 47 | 0 |
| AiAe training | 96.93% | 27 | 0 |
| CC training | 97.19% | 28 | 0 |
| FD training | 96.87% | 86 | 0 |
| CC frozen | 97.32% | 26 | 1 |
| CC plastic inputs ablated | 92.13% | 89 | 0 |
| CC delayed sound | 97.66% | 20 | 1 |
| CC vision off | 0.00% | 1,145 | 0 |

CC improved 1.57 percentage points from the same-seed naive run. Median signed successful head offset moved from −3 to −4 ms. More notes were hit, but median timing did not improve. The absolute gain over trial 001 largely reflects the revised starting configuration. Synchrony trailed delayed sound by 0.34 points. Rotated keys scored 25.95%. These are single-seed comparisons on a training chart.

All three stages changed KC and auditory weights in both directions. Each song starts with fresh neural, body and molecular state. Only edge weights carry across songs. Full 200 Hz replays are local at `runs/wave2-native-002`. All eight stages used the code loaded at launch, with the motor changes in `ab1fc36`.

One native hold neuron reached 50.41 Hz in the frozen CC run. A separate CPU test of six OFF spikes after a sustained 200 Hz hold produced 30/40/30/30 ms release with full coverage and no cross-presses. The final evaluation therefore tests a uniform 4 ms hold refractory period with these same frozen weights. Playing and release cells retain their original refractory periods.
