# Stage 3 brain and motor bridge

## Prior work

The [Wave 2 protocol](WAVE2.md), [brain](../synapses/wave2_learning.py),
[motor eligibility](../synapses/wave2_motor_learning.py) and
[CNS](../synapses/pure_bio_complete_fly.py) already implement the native
139,248-neuron brain, 1 ms internal steps in 5 ms frames, checkpointed plastic
weights, delayed reinforcement and a 5 ms ascending return. Preserve these
interfaces and the original player. The existing [neck map](../synapses/complete_fly_cns.py)
matches MANC ascending neurons to FAFB channels by side, leg and sensory drive.
It is a cross-animal model, not a demonstrated cell identity.

[Takemura et al., MANC](https://doi.org/10.7554/eLife.97769.1) and the
[VFB dataset description](https://virtualflybrain.org/docs/data/em/manc/) document
the v1.2.3 male VNC and its neck connective. The [comparative DN/AN study](https://www.nature.com/articles/s41586-025-08925-z)
supports homolog matching across connectomes, with uncertainty. The
[premotor circuit study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13384506/)
describes local integration and motor output. These sources do not establish
that a fly presses these keys or that the eight selected posture cells have
known MANC identities. The [old VNC loader](../synapses/manc_v12_vnc.py)
contains only a selected subgraph and eight mapped DNs, not the full cord.

## Integration and verification

The opt-in bridge accepts the existing Wave 2 brain and an independently
constructed 1 ms motor. It passes only playing and posture DN spikes to the
motor and returns the preceding frame's AN spikes through the existing neck
map. The motor owns its neck delay, muscle dynamics and key mechanics. The
brain retains its existing learning and checkpoint methods. A completed frame
is computed in five 1 ms motor ticks. No future motor output enters the brain
within that frame. The existing brain convention applies visual input and
reinforcement at the frame boundary.

The bridge records physical key transitions at the exact millisecond each motor step flips `keys` (note `SixLegs` currently polls keycap contact on the 5 ms frame clock, `t_ms % 5 == 0`, matching the 200 Hz game loop; `finalize_events()` closes any open hold cleanly at episode end).
Test causal AN return, channel order, posture forwarding, reset, checkpoint
delegation and transitions with CPU fixtures. A complete Stage 3 simulation
still needs the full MANC data audit, motor qualification, recorded baseline
and independent behavior checks. Preserve Wave 2 checkpoints and closed charts.
