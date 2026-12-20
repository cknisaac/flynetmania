# From light to leg movement

## How a fruit fly responds to an approaching object

Flies use different neural pathways for different movements. A rapid escape jump shows how a visual signal can reach a leg muscle.

**Light → retinal cells → motion detectors → approach detectors → giant fiber → motor neuron → jump muscle**

1. **Detect light.** Each facet of the compound eye collects light from a small part of the scene. The outer photoreceptors, R1–R6, convert changes in light intensity into changes in voltage. They release histamine onto nerve cells in the lamina, the first processing layer of the optic lobe. [Retinal circuitry](https://febs.onlinelibrary.wiley.com/doi/full/10.1111/febs.17317)
2. **Detect moving edges.** Lamina neurons L1, L2 and L3 pass signals to parallel circuits in the medulla. Cells such as Mi1 and Tm3 supply the T4 pathway. Tm1, Tm2, Tm4 and Tm9 supply T5 in the lobula. T4 detects moving bright edges. T5 detects moving dark edges. Each cell responds most strongly to one direction of motion. [Motion pathways](https://elifesciences.org/articles/40025)
3. **Detect approach.** T4 and T5 send their signals to the lobula plate. There, LPLC2 neurons combine motion in several directions. They respond strongly when edges move outward from a common center. This pattern occurs when an object approaches the eye. [LPLC2 recordings](https://www.nature.com/articles/nature24626)
4. **Trigger the jump.** LPLC2 and another visual neuron type, LC4, both contact the giant fiber. Their signals convey the object's apparent size and how fast it expands. The giant fiber carries an impulse from the brain into the thoracic ventral nerve cord. [Giant fiber inputs](https://pubmed.ncbi.nlm.nih.gov/30827912/)
5. **Contract the muscle.** The giant fiber activates the tergotrochanteral motor neuron (TTMn). This neuron releases neurotransmitter onto the jump muscle. The muscle contracts and extends the middle leg to push the fly off the surface. [Motor pathway](https://pmc.ncbi.nlm.nih.gov/articles/PMC2663713/)

During leg movement, sensory neurons in the femoral chordotonal organ (FeCO) report joint position and movement to the ventral nerve cord. This feedback helps local circuits adjust muscle activity. [Leg sensory circuits](https://pmc.ncbi.nlm.nih.gov/articles/PMC8665017/)

## How Rhythm Swarm turns a falling note into a key press

**Screen pixels → simulated optic lobes → parallel visual pathways → descending neurons → leg circuits → key press**

1. **Sample the screen.** We render a 416 × 416 grayscale image every 5 ms. FlyVis samples the image on a hexagonal grid for each eye. Its optic-lobe circuits respond to contrast and motion. The game keeps note times and target keys outside the visual input. [Screen renderer](../behavior/lanes.py#L65) · [Visual model](../results/bilateral-vision-001/README.md)
2. **Split the visual signal.** We use FlyWire connection data to estimate how visual projection neurons carry activity out of the optic lobes. One path supplies four descending motor channels directly. A second path supplies the mushroom body, a brain region involved in associative learning. [Visual inputs](../synapses/level5_v2_unified.py#L285)
3. **Apply learned associations.** In the mushroom body, 423 Kenyon cells encode visual patterns. Anterior paired lateral neurons limit activity through inhibition. The strength of connections from Kenyon cells to 17 mushroom body output neurons determines how much each pattern affects movement. A separate group of 24 auditory units supplies information about the beat. [Circuit design](../results/level5-v2-unified-001/README.md)
4. **Select motor commands.** Mushroom body output reaches four descending neurons directly and through relays. Inhibitory neurons regulate competition between commands. A steering circuit in the central complex also influences two channels. For example, the left and right MBON27 cells excite DNa03_R. The left MBON32 cell inhibits it. DNa03_R combines these signals with direct visual input. We assign DNa03_R to K, DNp42_L to J, DNg13_L to D and DNa02_R to F. [Circuit](../synapses/level5_v2_unified.py#L920) · [Motor mapping](../synapses/embodied_fly_leg.py#L445)
5. **Press and release.** In the standard motor model, each descending neuron drives a five-neuron circuit in the ventral nerve cord. Two premotor neurons regulate three motor neurons. Slow and fast motor neurons flex the joint. An extensor helps return it. Simulated FeCO feedback tracks joint position and speed. The game registers a press and release at separate displacement thresholds. [Motor model](../synapses/level5_unified_bio.py)
6. **Learn from the result.** During training, the game scores presses and misses. We convert these judgments into reinforcement signals. Recent neural activity leaves a short-lived chemical trace at synapses. Dopamine acts on this trace to change connection strength. The next time a similar pattern appears, it can change which key the model presses and when. [Learning mechanism](../synapses/level5_v2_unified.py)
