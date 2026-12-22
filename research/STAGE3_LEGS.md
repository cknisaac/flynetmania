# Stage 3 leg mechanics

## Sources and scope

- [Azevedo et al. 2020](https://elifesciences.org/articles/56754) measured distinct slow, intermediate and fast tibial flexor motor units, with differing recruitment, force per spike and proprioceptive input. This supports heterogeneous units and feedback, without specifying a universal parameter set for all six legs.
- [Vaxenburg et al. 2025](https://www.nature.com/articles/s41586-025-09029-4) and [Flybody source](https://github.com/TuragaLab/flybody) provide a whole-body MuJoCo reference. The project already has a six-leg geometry and physical keycaps in [embodied_fly_leg.py](../synapses/embodied_fly_leg.py). Its rear legs were passive and its actuators were direct torques.
- [FlyMimic](https://github.com/gizemozd/FlyMimic) and its [model description](https://gizemozd.github.io/fly_mimic/) use Hill-type muscles reconstructed for the foreleg. Their demonstration actuates the left foreleg and position-controls the remaining legs. Full all-leg muscle parameters and exact key contact geometry are not established by this source.
- [MuJoCo modeling reference](https://mujoco.readthedocs.io/en/stable/modeling.html) describes actuator dynamics and muscle force models. This implementation uses explicit activation and a simplified Hill-type force-length/velocity relationship, applied through MuJoCo joint motors.

## Plan and limits

Reuse the existing rigid-body geometry and keycap contacts in an opt-in module. Give all six legs independent flexor and extensor slow/fast activation states, with opposing knee torques and causal joint position/velocity feedback. The four front/middle legs contact the existing J/D/K/F keycaps. Rear legs receive their own inputs and retain floor contacts. Existing coxa and tarsus passive mechanics remain in place. The two units per direction are abstractions, not a complete muscle inventory. Parameters and moment arms are engineering assumptions, not fitted fly measurements. Inputs are per-millisecond motor spike counts and outputs are physical key travel with hysteresis and normalized knee stretch. Test zero input, independent rear actuation, antagonism, activation decay, mechanical contact and deterministic reset on CPU. No training or chart access is needed for these tests.
