# Stage 1 · Screen to optic lobe

Use the existing [assumptions protocol](ASSUMPTIONS.md) section 1. No learner, score, motor command or adaptive weights enter this stage. Save the exact input recipe, checkpoint identity, responses, timing checks and viewing replay for the untrained sensory baseline.

## Sources and choices before running

- Follow the FlyVis [custom stimuli example](https://turagalab.github.io/flyvis/examples/07_flyvision_providing_custom_stimuli/) for BoxEye and simulation and [moving-edge analysis](https://turagalab.github.io/flyvis/examples/04_flyvision_moving_edge_responses/) for response probes. Start with flow/0000/000, using the published checkpoint selected by upstream. No selection on our stimuli.
- Use [T4/T5 contrast and direction evidence](https://www.nature.com/articles/nature12320) and the [upstream preferred directions](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/analysis/moving_bar_responses.py) a/b/c/d = left/right/up/down in Cartesian stimulus coordinates. Check axes against BoxEye's explicit screen coordinates before interpreting directional responses. The projection between the hexagonal lattice and square pixels is a model choice.
- Present 416 × 416 grayscale pixels at 200 Hz, a grey warmup and 100 frames per trial. Bright and dark steps travel in four directions at 5 px/frame. Use the positive peak above pre-edge baseline at central receptors. Compare each subtype against its opposite direction and the other contrast. Also test blanks, flashes, a stationary square, and moving squares whose current image coincides despite differing histories. Inspect the same inputs at 5 and 2.5 ms integration. Validate state continuity across chunks independently of resetting between trials.
- Save signed differences even on failure. A nonzero difference between deterministic traces shows sensitivity only. Biology, behavioral discrimination, timing precision and learning remain separate questions.
