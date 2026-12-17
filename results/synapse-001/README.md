# Visual Kenyon cells to identified output neurons

[Evidence and prior criteria](../../research/SYNAPSES.md) · [Roots and exclusions](anatomy.json) · [Unthresholded contacts](contacts.csv) · [Matrices](circuit.npz)

This is a connectivity audit with no training. Re-indexing the 147 optical slots by their incoming synapse signatures recovered 144 unambiguous IDs. Three were absent from the annotation table. All 141 matched cells were left KCg-d. All had predicted dopamine and curated acetylcholine plus sNPF. The latter is consistent with [independent measurements](https://pubmed.ncbi.nlm.nih.gov/26948892/). The unfiltered table and an independent ≥5 contact **pair** filter matched the published filtered table exactly on the selected edges.

| Output root | Type | KCs in left medial lobe | Contacts | Edges with matching DAN input | Contacts to CRE011 |
|---|---|---:|---:|---:|---:|
| 720575940621828443 | MBON12 | 18 | 24 | 18 | 222 |
| 720575940630075703 | MBON12 | 35 | 47 | 35 | 202 |
| 720575940630496374 | MBON05 | 56 | 182 | 40 | 219 |

The selection uses the [medial lobe](https://jfly.uni-koeln.de/temp/reprints/2008_Tanaka_JCN_MB.pdf) region MB_ML_L, regardless of soma side. The three outputs receive input from 80 unique KC slots there. A total of 72 distinct cells have at least one candidate plastic edge. The 31 DANs contribute 977 contacts in that region. The recipient CRE011 (720575940628695043) receives 643 of its 14,215 inputs from these three outputs. It sends 364 contacts to PAM or PPL1 types and 36 to descending neurons. It is an interneuron.

**Sensitivity is substantial.** Filtering out pairs with fewer than five contacts leaves zero KC inputs to either MBON12 and just one candidate modulated KC to MBON05 edge. Conversely, 842 more KC contacts to MBON05 fall in CRE_L and SMP_L. We preserve them in the CSV but do not silently reassign them to γ4. Region labels, direct DAN adjacency and contact counts are imperfect proxies for compartment identity, dopamine exposure and efficacy. There is no evidence here for a literal key command or a demonstrated learning effect.

Run `python -m synapses.anatomy results/anatomy-reproduction` with the [source cache](../visual-kc-002/README.md) including both connection tables and neurons.tsv. The code verifies source hashes, reconstructs the slot correspondence, validates both tables and reopens every array. Public data from [FlyWire](https://doi.org/10.1038/s41586-024-07558-y) and [annotations](https://github.com/flyconnectome/flywire_annotations) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
