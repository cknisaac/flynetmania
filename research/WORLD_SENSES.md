# World senses

## Sources and plan

- [Adult olfactory circuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC4522789/) describes ORN convergence and PN projections to the mushroom body and lateral horn. Reuse FlyWire v783 root IDs and native connections.
- [Adult feeding circuit](https://pmc.ncbi.nlm.nih.gov/articles/PMC11398398/) maps GRN inputs to feeding initiation. Sugar and bitter annotations identify candidate inputs, with incomplete functional certainty.
- [Wind and sound](https://www.nature.com/articles/nature07843) distinguishes wind-sensitive JO-C/E from sound-sensitive JO-A/B. [JO subgroups](https://pmc.ncbi.nlm.nih.gov/articles/PMC4023023/) describes anatomical classes.
- [Grooming](https://pmc.ncbi.nlm.nih.gov/articles/PMC7184881/) demonstrates bristle-driven grooming. [Descending connectivity](https://www.nature.com/articles/s41586-025-08925-z) discusses grooming pathways and limitations of cross-connectome matching.
- Existing `synapses/whole_brain_139k.py` uses native signed CSR connectivity with postsynaptic rows. Local `.cache/visual-002/neurons.tsv` and `connections_princeton.csv.gz` provide v783 labels and thresholded contacts.

## Design

Inject reproducible independent Bernoulli spikes modulated by shared, randomly timed odor plumes, taste contacts, wind changes and bristle deflections. These are synthetic stimuli with illustrative rates and time constants. No chart, action, game clock or reward enters the generator. Select a small fixed subset of annotated peripheral cells, preserving native downstream pathways. Audit actual native edges and report missing paths explicitly. Test determinism, shape, bounds, root identity and duration. These inputs do not model receptor chemistry, body motion, sensory feedback or prove grooming and escape behavior. Full brain simulation must establish downstream effects separately.
