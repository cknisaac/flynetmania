# Two ways to move a virtual switch

[Search design and evidence](../../research/DESCENDING.md) · [Shared relays](shared.csv) · [Regional counts](regions.csv) · [All descending cells](screen.csv) · [Original movement panel](candidates.csv) · [Root IDs](nodes.csv) · [Every path](paths.csv.gz) · [Checksums](audit.json)

**Test the onset of backing up first if the switch can represent any movement. Test front-leg extension separately if the physical gesture matters.** Both are anatomical hypotheses. Neither has demonstrated note timing, repeated tapping or control by our specific visual input. No motor decoder has been installed.

## Exact routes

Numbers are directed chemical contact counts in the female FlyWire v783 brain. Solid arrows are anatomical. Dashed arrows identify movements reported after experimentally activating downstream cells. A number measures neither efficacy nor milliseconds.

```mermaid
flowchart LR
    A["MBON05 · 374"] -->|178| M["MBON20 · 496"]
    B["MBON12 · 443"] -->|22| M
    C["MBON12 · 703"] -->|31| M
    M -->|166| D["DNp42 · 022"]
    D -.-> R["Backing up"]
    M -->|143| V["VES013 · 859"]
    B -->|47| H["LHCENT11 · 569"]
    C -->|61| H
    H -->|89| V
    V -->|219| L["DNp10 · 765"]
    L -.-> E["Landing leg extension"]
```

| Root ID | Cell | Annotation side | Transmitter evidence |
|---|---|---|---|
| 720575940630496374 | MBON05 | Right | Curated glutamate |
| 720575940621828443 | MBON12 | Left | Curated acetylcholine |
| 720575940630075703 | MBON12 | Left | Curated acetylcholine |
| 720575940643863496 | MBON20 | Left | Curated GABA |
| 720575940618594022 | DNp42 | Left | Predicted acetylcholine, curated GABA-negative |
| 720575940622182569 | LHCENT11 | Left | Predicted acetylcholine |
| 720575940623983859 | VES013 | Left | Predicted acetylcholine |
| 720575940620153765 | DNp10 | Left | Curated acetylcholine |

The MBON05 soma is on the right. Its 178 contacts onto this MBON20 are all in left brain regions. The three tracked outputs supply 231 of 3,784 inputs to that MBON20 (6.1%). Other inputs can dominate its state.

### Backing up

DNp42 emerged from the unrestricted screen. [Li et al., figure 8 supplement 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7909955/) also found the MBON20 → DNp42 link in the hemibrain. [Braun et al.](https://www.nature.com/articles/s41586-024-07523-9) report backing up after DNp42 activation in intact flies, with the response absent in headless preparations. The left DNp42 contacts 32 other descending cells at the five-contact filter. A DN spike cannot yet be equated with a completed step.

MBON20 supplies 166 of 5,982 inputs to left DNp42 (2.77%). On the opposite side MBON20 → DNp42 has 282 contacts, but the three starting cells have no direct contacts to that right MBON20. [Brain-and-cord work, figure 6h](https://www.nature.com/articles/s41586-026-10735-w) proposes inhibition of DNp42 by MBON20. If MBON12 excites MBON20, reducing MBON12 activity might release DNp42 from inhibition. This predicts a direction to test. It could also make an avoidance response increase after punishment, which would be a poor mapping to a rewarded press. Do not invert the sign to fit a score. Glutamate alone does not settle MBON05's effect.

### Leg extension

[Ache et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7444277/) found that activation of DNp10 or DNp07 can elicit landing-like leg extension. During flight the reported latencies to first leg movement were 21 ± 4 ms for DNp10 and 26 ± 5 ms for DNp07. Those are stimulation-to-movement times. They exclude earlier sensory processing, decisions and making contact with a switch. Normal visual responses in these cells depend strongly on flight state. Artificial stimulation can bypass that gate.

The left VES013 supplies 219 of 10,560 inputs to left DNp10 (2.07%). The right counterpart has just 18 contacts to right DNp10. All three outputs can also reach left DNp07 (720575940617034565) through one relay. MBON05 → AOTU063a → DNp07 has 12 and 15 contacts. The MBON12 pair → CB0359 → DNp07 has 46 or 15, then 7. These paths are weaker in raw counts. Test whether extension follows learned activity without a looming stimulus directly triggering it.

### Other candidates and the previously tracked relay

* The strongest three-hop paths to a first descending neuron by minimum edge count lead to DNa03. Our three sources provide 219, 222 and 202 contacts respectively to CRE011. That cell gives 526 to left LAL112 (720575940629393207), which gives 271 to left DNa03 (720575940620918789). The separate recount found 309 more from this DNa03 to left DNa02. [DNa03 → DNa02](https://www.nature.com/articles/s41586-024-07039-2) is associated with steering. [DNa02 and DNg13](https://pmc.ncbi.nlm.nih.gov/articles/PMC10614758/) affect leg trajectories while walking. A turn would need a directional or bilateral readout. CRE011's own direct contacts to the left DNa02 total only four.
* MBON20 also sends 51 contacts to DNb05 and 52 to DNpe021. The sources checked did not establish isolated taps for these cells. [Grooming DNs](https://doi.org/10.1016/j.cub.2021.12.055) produce sequences. None of the DNg11 or DNg12 subtypes had a five-contact route from MBON05 within this search. The [giant fiber](https://www.nature.com/articles/nn.3741) can help initiate escape, which poses a competing visual reflex. No action was assigned based on contact count alone.

## Scope and checks

The scan covered 1,303 roots annotated as descending. The only direct MBON → DN edges were single contacts from MBON12 ending 703 to left DNb07 and oviDNa_b. Neither survived the five-contact filter. With one central relay, 486 DNs were reachable without filtering, 188 at five contacts per pair and 86 at ten. Requiring all three sources to use the **same** relay and target left 16 combinations at five and eight at ten. With two central relays from any source, 804 DNs were reachable at five. Broad reachability is weak evidence of selectivity.

The table has one row per source, destination and hop count. Raw three-hop counts are blank because only filtered paths were enumerated at that length. Individual relays must have super-class central and cannot be another source. The screen stops at the first DN. Path ranking uses the weakest pair count and input fractions as described in the protocol. A second parser recounted all direct and one-relay paths and independently reconstructed all shared five-contact routes. In the regional CSV the pair total repeats for each region. Sum only the contacts column.

Use the [v783 data locations and hashes](../../vision/fafb_audit.py) in `.cache/visual-002` and run `python -m synapses.descending --verify` and `python -m synapses.descending_check --verify`. This is a static audit without learning, game decisions or new video.

## Before a key press

First compare the same simulated network with intact connections, MBON20 output removed, and DNp42 directly driven as a positive control. Check the predicted direction, background firing, movement onset, release and repeated activation without game feedback. Then test the DNp10 branch under matched visual stimuli with and without the flight state. Require a measurable movement and a return to rest. Only the transition into a distinct movement would close the virtual switch, once per bout. No note location, judgment, song clock or target time can trigger it.
