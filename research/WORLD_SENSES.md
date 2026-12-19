# World senses

## Sources and plan

- [Adult olfactory circuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC4522789/) describes ORN convergence and PN projections to the mushroom body and lateral horn. Reuse FlyWire v783 root IDs and native connections.
- [Adult feeding circuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC11398398/) maps GRN inputs to feeding initiation. Sugar and bitter annotations identify candidate inputs, with incomplete functional certainty.
- [Wind and sound](https://www.nature.com/articles/nature07843) distinguishes wind-sensitive JO-C/E from sound-sensitive JO-A/B. [JO subgroups](https://pmc.ncbi.nlm.nih.gov/articles/PMC4023023/) describes anatomical classes.
- [Grooming](https://pmc.ncbi.nlm.nih.gov/articles/PMC7184881/) demonstrates bristle-driven grooming. [Descending connectivity](https://www.nature.com/articles/s41586-025-08925-z) discusses grooming pathways and limitations of cross-connectome matching.
- Existing `synapses/whole_brain_139k.py` uses native signed CSR connectivity with postsynaptic rows. Local `.cache/visual-002/neurons.tsv` and `connections_princeton.csv.gz` provide v783 labels and thresholded contacts.

## Design

[DoOR 2.0](https://doi.org/10.1038/srep21841) provides odor-specific response data. The present pilot stimulates four identified ORN populations with synthetic pulses. It does not fit a named odor or concentration to DoOR, so it cannot resolve effects of odor identity.

Inject reproducible independent Bernoulli spikes modulated by shared, randomly timed odor plumes, taste contacts, wind changes and bristle deflections. These are synthetic stimuli with illustrative rates and time constants. No chart, action, game clock or reward enters the generator. Select a small fixed subset of annotated peripheral cells, preserving native downstream pathways. Audit actual native edges and report missing paths explicitly. Test determinism, shape, bounds, root identity and duration. These inputs do not model receptor chemistry, body motion, sensory feedback or prove grooming and escape behavior. Full brain simulation must establish downstream effects separately.

## Native path checks

The selected 132 cells span four ORN labels, sugar and bitter GRNs, JO-C/E,
head and eye bristles, and the annotated grooming subclass. The latter includes
JO-FD1 cells and should not be interpreted as a pure bristle population.

The cached signed CSR provides examples of ORN_V → V_ilPN → KCg-d → APL
with 37, 9 and 20 synapses respectively. Positive-edge paths from a head
bristle to GF, aDN and MDN were found in 3, 4 and 2 hops respectively.
Exact roots and counts are included in the module audit. These are graph
paths, not demonstrated functional responses. Taste examples include direct
native outputs to descending and central neurons. SEZ localization and
behavioral feeding loops have not been independently verified here.

The generator uses 1 ms Bernoulli sampling, shared envelopes and per-cell gain.
It does not model receptor adaptation, closed-loop cleaning or physical wind.

## Downstream check after evaluation

[Rates by population](sensory-path-rates.json) come from the [signed network audit](../synapses/sensory_paths.py). With background stimuli, all three seeds showed higher mean firing in the 35 directly connected PN-labeled targets of the odor populations (30.77 to 34.01 Hz pooled), the 2,684 downstream KC cells outside KCg-d with an edge to APL (0.432 to 0.452 Hz), and APL (142.50 to 143.98 Hz). These groups use observed signed edges of either sign. Only five of the 12 bitter roots have a signed outgoing connection. Mean rates of the direct sweet and bitter target populations also increased in all three seeds. Stimuli were enabled together. These observations cannot isolate odor-specific inhibition or establish feeding.
