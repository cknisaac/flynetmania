# So how does a *Drosophila melanogaster* (fruit fly) convert visual input to motor output?

## Visual Processing

### The Retina
Photons enter the 2 compound eyes, each made up of ~750–800 hexagonal facets (ommatidia) containing 8 photoreceptor neurons each. The first 6 neurons (`R1–R6`) are the outer photoreceptors, handling broadband luminance and feeding the motion pathway — kind of like a grayscale camera taking note of plain brightness (how light or dark a spot is → as an object moves across the eye, neighboring facets detect brightness changes one after another, giving downstream neurons the timing cues to figure out motion).

The remaining 2 inner photoreceptors (`R7` and `R8`) encode color (and polarization\* along the top rim of the eye), with each cell tuned to a specific wavelength band, bypassing the lamina\*\* to terminate directly in the medulla. *(just know this for now)*

> \* **Why is polarization important?** Sunlight scatters and creates a predictable polarization pattern across the sky, invisible to us humans (and AI chatbots hi), but a specialized strip of `R7`/`R8` photoreceptors along the top rim of the eye can read that pattern, giving the fly a celestial compass to keep track of which direction it's flying.
>
> \*\* **Why skip the lamina?** Color vision requires keeping wavelengths separate so downstream neurons in the medulla can compare them (e.g. how much UV light vs. green light is here?), so they aren't dumped into the lamina's grayscale pooling circuit.

Think of a hexagon surrounded by 6 neighbors: through **neural superposition**, an `R1` neuron in one facet ends up looking at the same spot in the world as an `R2` neuron in a neighboring facet, an `R3` in another neighboring facet, and so on across 6 neighboring facets. Each neuron produces a voltage signal, and all 6 converge inside the same lamina column to give a much cleaner, more light-sensitive signal while retaining sharpness.

---

### The Lamina
The lamina's job is to pool those 6 photoreceptors per spot and build fast brightness and contrast signals (especially for motion). Those voltage signals are sent into a **lamina column (cartridge)** — basically a mini processing unit for one pixel. There are ~750–800 lamina columns; you can make the link :)

Each column contains 5 monopolar cells (`L1–L5`), receives inhibitory feedback from centrifugal neurons (`C2`, `C3` projecting back from the medulla), and is linked sideways to its neighbors by lateral neurons (**amacrine cells**) to sharpen spatial contrast. Together, they process the incoming voltage signals and pass sharper contrast and brightness changes deeper into the brain.

From here, the lamina splits signals into 2 main downstream motion pathways:
- **ON pathway (`L1`):** feeds the medulla circuit that tracks moving bright edges.
- **OFF pathway (`L2`, `L3`):** feeds the circuit that tracks moving dark edges, split across 2 timing profiles:
  - **Transient (`L2`):** reacts briefly right when a spot darkens, then resets quickly, which is great for fast-moving dark edges.
  - **Sustained (`L3`):** stays active for as long as a spot stays dark, which is better for slow-moving dark shapes and contrast (and it also supplies steady luminance context to the ON pathway).

`C2` and `C3` send inhibitory feedback from the medulla onto `L1–L3` and amacrine cells, keeping them from maxing out in bright light and cutting off responses cleanly so signals stay crisp (like automatic gain control and timing sharpeners).

`L4` takes the `L2` signal and branches sideways into neighboring columns (and into the medulla) for spatial comparison, sharper contrast, and dark-edge motion.  
`L5` takes the `L2` signal (not direct photoreceptor input) and projects straight down inside its own column into multiple medulla layers (including ON-pathway neurons), helping drive and fine-tune medulla sensitivity so downstream neurons don't randomly die (saturate or go silent).

---

### The Medulla
The medulla is the biggest region of the optic lobe with ~40k neurons per eye, organized into the same ~750–800 columns and stacked into 10 layers (`M1–M10`).

**4 major families of medulla neurons:**
1. **`Mi`** *(medulla intrinsic)* — starts and stays inside the medulla
2. **`Tm`** *(transmedullary)* — starts in the medulla and runs into the lobula
3. **`TmY`** — splits to send signals to both the lobula and lobula plate
4. **`Dm` / `Pm`** *(distal/proximal medulla)* — local sideways interneurons

*(The lobula is the region after; we'll get to it later :))*

Medulla neurons combine signals from neighboring columns with different temporal delays. `L1` and `L2` signals are faster than `L3`, but the delay is mostly created inside the medulla. Some medulla neurons charge up and decay more slowly, and some paths have added synaptic hops (e.g. the extra `L5` hop from above).

**The neurons have 5 main jobs:**
1. **ON motion timing cells (`Mi1`, `Mi4`, `Mi9`, `Tm3`)** carry signals with different timing delays and meet at the bottom layer (`M10`) on the dendrites of `T4` (`T4a–d`).
2. **OFF motion timing cells (`Tm1`, `Tm2`, `Tm4`, `Tm9`)** carry signals with different timing delays and run out of the medulla into the first layer of the lobula (`Lo1`) to feed `T5` (`T5a–d`).
3. **Color & polarization cells (`Dm8`, `Tm5a/b/c`, `Tm20`)** process and compare `R7` and `R8` inputs to extract color (from earlier!), while specialized top-rim medulla cells process sky polarization.
4. **Small-object, edge, and feature relays (`T2`, `T2a`, `T3`, `Mi10`, `Mi15`, `Tm16`, `TmY3/4/5a/9/10/15` — wow)** extract non-motion features (local contrast, small dark/bright spots, edges) and pass them to the lobula, lobula plate, and visual projection neurons.
5. **Sideways neurons (`Dm`, `Pm`)** connect across neighboring columns inside medulla layers for surround contrast and pooling, while **feedback neurons (`C2`, `C3`)** project back out to the lamina. *(`C2` and `C3` look familiar, don't they?)*

`T4` and `T5` are the very first direction-selective (elementary motion) neurons. `T4` detects moving bright edges and `T5` detects moving dark edges. Each of the ~750–800 columns has 4 subtypes of `T4` and 4 subtypes of `T5`, one for each cardinal direction (front-to-back, back-to-front, upward, and downward) — and across the whole eye, they build a live pixel-by-pixel map of local motion arrows.

I'm gonna be honest: I have no idea how to explain this. Please consult Neon's explanation and play it in your brain: [T4_T5_DIRECTION_EXPLAINED.md](T4_T5_DIRECTION_EXPLAINED.md)

---

### The Lobula and the Lobula Plate
So far, everything we have seen stayed in a pixel-by-pixel map of ~750–800 columns. Now, **Visual Projection Neurons (`VPNs`)** compress that huge map into high-level visual features and send them out into the central brain (along with a few VPNs that exit straight from the medulla).

**The Lobula has 6 layers:**
- **`Lo1`:** Houses the dendrites of `T5` (like we mentioned earlier).
- **`Lo2–Lo6`:** Used for feature extraction, packed full of VPNs leaving for the central brain:
  - **`LC` (Lobula Columnar) neurons:** many (20+) distinct cell types acting as specialized detectors for stuff like tracking small moving objects, measuring the angular size and expansion speed of approaching objects, and feeding feature channels connected to descending steering/walking neurons *(which may be relevant later c:)*.
  - **`LT`/`LTe` (Lobula Tangential) neurons:** wide-field lobula neurons that pool across large patches of the visual field, basically scooping up broad visual info to ship to the central brain and visual learning pathway (the mushroom body).

**The Lobula Plate has 4 layers**, one for each `T4`/`T5` subtype (`a–d`), where bright-edge and dark-edge motion are merged. **`LPTCs` (Lobula Plate Tangential Cells)** span across hundreds of `T4`/`T5` columns and sum all the little motion arrows into global optic flow (how the world is moving around the fly) — notably the **Horizontal System (`HS`, yaw)** and **Vertical System (`VS`, pitch and roll)**. **`LPi` (Lobula Plate intrinsic)** inhibitory neurons are wired between opposite direction layers (e.g. upward and downward) so opposite directions suppress each other, making global motion signals even clearer.

Some VPNs (**`LPLC` neurons**) stick dendrites into both the lobula and lobula plate, combining object shape and directional motion to detect urgent motion such as imminent collisions.

---

## The Central Brain
After the pixel map has been compressed into compact features, the VPNs ship them into the central brain, mainly feeding three pathways:

### 1. Direct Reflexive Pathways (`VPN -> DN`)
For rapid reflexes, e.g. escape jumps (`LPLC2`, `LC4 -> DNp01`) or driving steering DNs for flight/walking stability.

### 2. Associative Learning & Memory (The Mushroom Body)
VPNs project into the mushroom body onto visual **Kenyon cells (`KCs`)**, either directly or via `LVIN` relays. There are 2 main types of visual KCs: **`KCγ-d`** for fast short/medium-term learning and **`KCα/β-p`** for slower long-term memory. The inhibitory **Anterior Paired Lateral (`APL`)** neuron receives excitatory input from KCs and sends global inhibition back so only a sparse pattern of KCs fires for each scene. The **Dorsal Paired Medial (`DPM`)** neuron forms a reciprocal loop with `APL` and KCs to stabilize and consolidate memories (along with local `KC–KC` connections).

KCs synapse onto **Mushroom Body Output Neurons (`MBONs`)**, and each MBON compartment is supplied with **dopaminergic neurons (`DANs`)** from the **`PAM`** (mostly reward) and **`PPL1`** (mostly punishment) clusters. Every time recent KC activity coincides with a DAN burst (especially right before the burst), the `KC -> MBON` synaptic weights change (neuroplasticity!). MBONs also feed back onto DANs directly or via feedback neurons (`FBN`/`SMP`) to regulate learning.

This dictates how the fly learns actively:
1. The fly sees a visual pattern (activating a specific sparse subset of KCs).
2. It takes an action (or misses) and gets positive or negative feedback, which makes `PAM` (reward) or `PPL1` (punishment) DANs burst respectively.
3. Those bursts automatically update the `KC -> MBON` weights for whichever KCs were just active, gradually reinforcing the right vision → action wiring and weakening the wrong ones (with `DPM` helping consolidate repeated changes into longer-term memory).

### 3. Navigation (The Central Complex)
VPNs carry landmarks and sky polarization to a relay hub (`AOTU`), where `TuBu` neurons relay signals to the Bulb, and ring neurons feed them into the **Ellipsoid Body**.

**`EPG` compass neurons** inside the Ellipsoid Body light up and act as a (you guessed it) compass needle showing which direction the fly is facing at any instant, even as it turns (updated by visual cues from ring neurons and self-motion turning signals so it keeps an internal sense of direction, even in the dark).

MBONs send context into the **Fan-Shaped Body** (via `FB` tangential → `FC2`/`hDelta` neurons) to set a goal direction. **`PFL3` output neurons** then compare the current heading (`EPG`) with that goal and send contralateral left/right steering commands to descending neurons (such as `DNa02` and `DNa03` via the `LAL`).

---

## The Premotor Hubs & Descending Neurons
These are the final mixing and action-selection junctions where all three central-brain pathways merge right before signals head down the neck and into the body. The 3 hubs sit in the lower/back central brain and consist of:

1. **`LAL` (Lateral Accessory Lobe):** For steering and locomotion. It receives Central Complex `PFL3` steering outputs and MB relays (e.g. `LAL018`), housing key walking and turning descending neurons.
2. **Posterior Slope (`PS`):** For visuomotor / optic-flow tasks. Wide-field motion cells (`LPTCs`) and direct visual inputs meet descending neurons here.
3. **Surrounding central-brain premotor areas (`CB` / `AVLP`):** Home to local interneurons linking MBONs and visual inputs onto descending pathways.

In the premotor circuits, direct VPNs, learned MBON outputs (directly and via relay neurons), Central Complex steering commands, and local inhibitory premotor interneurons (which prevent conflicting actions like turning left and right at the same time) converge before going down into descending neurons (`DNs`). At the same time, direct excitatory `DN–DN` connections link teammate descending neurons that work together.

### The heck are descending neurons anyways?
Only ~1.1–1.3k neurons out of ~139k in the adult fly brain are **descending neurons** — the ones that actually carry commands out of the brain, down the neck connective (~5 ms delay), and into the thorax (ventral nerve cord).

There are mainly 2 styles: **Graded / steering DNs**, which control walking speed, leg trajectories, and turning (`DNa02`, `DNa03`, `DNg13`), and **Discrete action / command DNs**, which trigger specific behavioral programs like backing up (`DNp42`) or escape jumping (`DNp01` / Giant Fiber).

These DN spikes travel downstream and arrive in...

---

## The Ventral Nerve Cord (`VNC`)
In the thoracic VNC, DN axons drive local premotor interneurons (both excitatory and inhibitory circuits) that recruit leg **motor neurons (`MNs`)**. Low-threshold slow MNs fire first for posture and fine force, then high-threshold fast MNs recruit for rapid ballistic movements. At the same time, inhibitory premotor interneurons suppress **antagonist MNs** (the motor neurons driving the opposing muscle, so two muscles don't pull the joint in opposite directions at the same time).

MN spikes travel (~5 ms delay) to the leg muscles to generate joint torque across the leg segments (coxa, trochanter, femur, tibia, and tarsus). As the leg moves, proprioceptive sensory neurons (the **`FeCO`** [Femoral Chordotonal Organ] for femur–tibia joint angle and velocity, and the **Campaniform Sensilla** sensing leg load) feed back rapidly into VNC premotor/motor neurons to damp overshoot and reset the leg, while **Ascending Neurons (`ANs`)** report movement back to the brain.

---

## In Summary

```text
1. THE RETINA
   IN:  Light photons
   DO:  R1-R6 detect broadband brightness; R7-R8 detect color & sky polarization
   OUT: Voltage signals (6 neighboring R1-R6 pooled per spot -> Lamina; R7-R8 -> straight to Medulla)
          |
          v
2. THE LAMINA
   IN:  Pooled R1-R6 voltage signals (into ~750-800 columns)
   DO:  L1-L5, amacrine cells, and C2/C3 sharpen contrast, control gain, and split ON vs. transient/sustained OFF
   OUT: Clean ON (L1) and OFF (L2, L3, L4, L5) brightness/contrast signals
          |
          v
3. THE MEDULLA (+ T4 / T5)
   IN:  ON/OFF signals from the Lamina + color/polarization from R7-R8
   DO:  Mi/Tm/TmY/Dm/Pm build timing delays, extract color & local features; T4 (M10) & T5 (Lo1) compute local motion direction
   OUT: Local directional motion arrows (T4a-d, T5a-d) + color, edge, and small-object signals (Tm, TmY, T2/T3)
          |
          v
4. THE LOBULA & LOBULA PLATE
   IN:  Local motion arrows (T4/T5) + color/edge/object relays (Tm, TmY, T2/T3)
   DO:  VPNs (LC, LT/LTe, LPLC, LPTCs) compress the ~750-800-column pixel map into high-level features & global optic flow
   OUT: Compressed visual feature streams leaving the optic lobe via VPNs
          |
          v
5. THE CENTRAL BRAIN (3 Parallel Pathways)
   IN:  Compressed VPN feature streams
   DO:  (1) Direct Reflexes: VPN -> DN
        (2) Mushroom Body: KCs <-> APL/DPM -> MBONs (learned via PAM/PPL1 DAN bursts)
        (3) Central Complex: AOTU/Bulb/EPG compass + FB/MBON goal -> PFL3 left/right steering
   OUT: Reflexive VPN drives + learned MBON outputs + PFL3 steering commands
          |
          v
6. THE PREMOTOR HUBS & DESCENDING NEURONS (DNs)
   IN:  Direct VPNs + MBONs (direct & relays) + PFL3 steering commands
   DO:  LAL/PS/CB inhibitory interneurons prevent conflicting actions; teammate DNs coordinate; ~1.1-1.3k DNs compress decisions into motor commands
   OUT: Descending neuron (DN) spikes traveling down the neck connective
          |
          v
7. THE VENTRAL NERVE CORD (VNC) & LEGS
   IN:  DN spikes (+ real-time FeCO & Campaniform Sensilla leg feedback)
   DO:  Thoracic premotor interneurons recruit slow -> fast MNs while inhibiting antagonist MNs
   OUT: Muscle torque -> Leg movement! (plus Ascending Neurons reporting movement back to the brain)
```
