# Visual pathway to left γd Kenyon cells

**The anatomical reconstruction now reaches all 144 KCs with visual inputs in the archived matrix. The next missing link is a validated map from model units to individual optic-lobe cells.** This study ends at possible input to each KC. It does not estimate firing rates. [Plan and sources](../../research/VISUAL_KC_002.md) · [Per-cell evidence](audit.json) · [Reconstruction](../../vision/visual_fields.py) · [FlyWire comparison](../../vision/fafb_audit.py)

## Correct target identities first

The authors distributed two matrices with identical sets of 147 weighted incoming patterns after aligning source IDs. No target retained the same pattern under its label. The authors' synapse-shape table corroborates 521 of 528 edges in the revision. It agrees with only 64 of those 521 edges under the earlier labels. Seven pairs lack annotations. Use the revision for cell-level work. A global permutation by itself preserves aggregate input patterns, so this finding alone cannot explain behavioral differences.

The [FlyWire v783](https://codex.flywire.ai/faq?dataset=fafb) comparison below uses the same animal. The pinned [annotations](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2) identify 144 of the study's 147 targets by exact ID as left KCg-d. These 144 shared IDs and the 144 structurally reached KCs describe different criteria. Three unmatched IDs were left unresolved.

| Archive | Pairs with comparable roots | Present in v783 | At least five in v783 | Identical contact count |
|---|---:|---:|---:|---:|
| Revised final matrix | 453 | 453 | 401 | 19 |
| Figure 5 under original labels | 450 | 81 | 55 | 1 |
| VPN to LVIN | 279 | 278 | 253 | 23 |

Connection identity is much better supported than numerical weight. Preserve counts by release. The paper describes five visually disconnected cells. The supplied matrix has three zero columns. Raising the per-edge cutoff to six gives four. Report the archive result with its provenance.

## Where the 28 missing rows went

| Source of field information | Direct | Relays | KCs reached | Final pairs | Final contacts |
|---|---:|---:|---:|---:|---:|
| Original exact metadata join | 28 | 23 | 142 | 365 | 7,334 |
| With unique published ID conversions | 38 | 23 | 143 | 425 | 9,168 |
| With additional root-specific eye maps | 47 | 23 | 144 | 487 | 10,836 |
| Complete final matrix | 55 | 24 | 144 | 528 | 11,489 |

The ten converted roots add 1,834 contacts and nine additional eye maps add 1,668. Coverage increases from 63.8% to 94.3%. Eight direct sources lack a usable field (577 contacts). Four are annotated right-side cells. The remaining relay, 720575940635718255, has 76 outgoing contacts and an empty column in the study's upstream table. Four other relays have partial upstream coverage. Field-supported VPNs account for 7,924 of 8,396 upstream contacts. A counted final contact establishes anatomical reachability only.

## Native visual directions

Of 250 candidate VPNs, 22 had no exact archive map and four had fewer than three rays. The remaining 224 retain the source direction sets. The 764 plotting vectors and the 759 full-eye vectors share 747 directions at nine-decimal precision. Their union contains 776 distinct coordinates, including 12 that recover 104 memberships outside the plot. These are coordinate samples from two reference maps. They should not be interpreted as a count of lenses.

For the 155 fields with comparable metadata, all sizes matched and the maximum centroid error was below 1e-14 in the authors' projection. This reproduces the source geometry. An equal-size circular neighborhood around the published centroid has median intersection over union 0.508 with the actual sampled directions. That comparator isolates the shape assumption and differs from the full legacy screen pipeline.

Single-direction checks at all 776 coordinates reproduced both paths from the source edges. Direct inputs reached 136 KCs, relays reached 101, and 93 had both. The median direction had a potential path to 136 KCs. Treating every path as a spike would conflate broad anatomical coverage with neuronal selectivity.

## Which FlyVis signals have direct anatomical support?

The [v783 unfiltered table](https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections_princeton_no_threshold.csv.gz) and [filtered table](https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections_princeton.csv.gz) agree on all 15,094 retained pairs into the selected roots after summing neuropils and requiring at least five contacts. These are the Princeton CSVs. The Zenodo Feather download was stopped before completion. The two releases must not be mixed.

Only 173 of 224 mapped VPNs had matching v783 IDs. Require a left-side upstream cell with an exact type label, a direct connection to a mapped VPN, and a recorded direct or relayed path from that VPN to a shared target. Test every hop against the indicated v783 threshold. The original downstream archive already imposes its own threshold.

| Candidate upstream types | Min contacts per hop | VPNs of 173 | Input contacts | Direct KCs | Via relay | Either of 144 |
|---|---:|---:|---:|---:|---:|---:|
| Current ten exports | 1 | 19 | 1,237 | 67 | 78 | 110 |
| Current ten exports | 5 | 5 | 145 | 0 | 4 | 4 |
| All 65 FlyVis names | 1 | 173 | 39,627 | 125 | 99 | 140 |
| All 65 FlyVis names | 5 | 133 | 14,409 | 110 | 88 | 130 |
| Excluding R1–R8 | 5 | 132 | 12,132 | 110 | 88 | 130 |

The ten channels are L1, L2, T4a–d and T5a–d. The large threshold effect rules out treating four as a physiological ceiling. The direct upstream contacts from those ten account for 145 of 121,527 retained inputs. Additional candidates include Tm20, Tm5b, TmY4 and TmY5a. The broader inventory is an upper bound from type names. A type match does not specify which model column drives a particular root. Intermediate neurons may transmit signals through other pathways.

## Physiological boundary

Five mapped final sources with 275 contacts have GABA predictions in the dated study metadata. Future response models should distinguish predicted cholinergic, GABAergic, glutamatergic and unresolved inputs. Postsynaptic receptor evidence is needed for signs and gains. Across all 147 left v783 KCg-d cells, APL reaches every cell and accounts for 3,344 of 4,133 contacts from predicted GABA sources in the unfiltered table. That supports investigating feedback inhibition. It leaves its spatial extent and time course open.

The [FlyWire column challenge](https://codex.flywire.ai/app/visual_columns_challenge) describes right-eye assignments. The study uses left-eye fields. A direct reflection would impose an untested correspondence. The missing evidence is an independently checked left-eye registration from FlyVis coordinates to presynaptic root IDs, including the directions sampled by the Tm and TmY populations. A second gap is response calibration. [Whole-cell recordings](https://elifesciences.org/articles/14009) show selective visual responses. They do not supply per-root time series for these motion stimuli. The earlier [T4d failure](../vision-002/README.md) also remains open. Keep this branch as an anatomical reference until a response model passes independent sensory tests.

## Reproduce

From the repository root with Python 3.11+ and the standard library, run the following in PowerShell. The first command downloads the pinned study tables and eye maps into the cache. The second reads the two compressed FlyWire tables and annotation file, about 376 MB in total. It checks SHA-256 and can reuse local files with the expected names. The two JSON outputs correspond to the top-level study fields and the nested flywire section in audit.json.

```powershell
python -m vision.visual_fields .cache/visual-002 --fetch
python -m vision.fafb_audit .cache/visual-002
$env:VISUAL_KC_CACHE = '.cache/visual-002'
python -m unittest discover -s tests -p test_visual_fields.py
python -m unittest discover -s tests -p test_fafb_audit.py
```

Study data from Ganguly, Heckman et al. (2024), [source repository](https://github.com/ishanigan/visual-inputs-to-mushroom-body/tree/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04). FlyWire data from Dorkenwald et al. (2024), [connectome](https://doi.org/10.1038/s41586-024-07558-y), and Schlegel et al. (2024), [annotations](https://github.com/flyconnectome/flywire_annotations). See the [FlyWire data terms](https://flywire.ai/) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
