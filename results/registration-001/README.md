# Stage 7 · How precisely can we locate a visual field?

[Watch the visual assay](https://cknisaac.github.io/rhythm-swarm/#watch-fields) · [Fixed criteria and sources](../../research/REGISTRATION.md) · [Per-neuron predictions](localization.json) · [Sensory scores](scores.json) · [State and responses](responses.npz)

**The left-eye data support rough localization. Individual column placement remains unresolved.** Across 36 projection neurons, the median held-out error was 2.58 ray spacings, compared with 4.44 for the training mean and 5.03 for the median permutation. None of 1,000 permutations did as well (adjusted p = 1/1,001). The one-spacing requirement failed. The mapping uses 20,659 eligible left-side roots overall after label and cell-type filtering. A total of 118 left rows disagreed with annotation identities or side. The comparisons come from one animal, with potentially shared presynaptic inputs.

Separately, replacing the tapered disk with sampled native field membership left 154 of 250 comparable projection fields, with 711 of 721 receptors within range. Both arms omit the other 96 fields. Contact signatures identified 144 targets uniquely. All single-receptor membership checks passed. An offline linear decoder tested on 200 held-out samples per task gave the following accuracies.

| Mixture | Disk position | Native position | Disk direction | Native direction | Disk speed | Native speed |
|---|---:|---:|---:|---:|---:|---:|
|818|96.5%|98.0%|100%|99.5%|96.5%|95.5%|
|819|97.5%|92.5%|100%|100%|97.5%|95.5%|
|820|97.0%|97.5%|98.5%|100%|96.0%|97.5%|

Native fields passed the information threshold. The screen pose, channel mixtures and cell responses still need validation. Preserve the original projection for gameplay. This pretraining assay replays 1,200 archived pixel sweeps from FlyVis checkpoint 000. No key decisions, OD9 judgments or learning occur here. Decoder labels stay outside the controller.

## Verify and reproduce

Run `python -m vision.registration_replay results/registration-001` on a copy without the MP4 to recompute all reported decoder scores from the saved responses and render 1,050 frames. The clip shows the first four held-out probes per task, followed by all 36 field predictions. The archived copy decoded fully at 25 fps. To rerun the anatomical analysis, prepare the [visual source cache](../visual-kc-002/README.md), regenerate the [visibility traces](../vision-002/README.md) in `runs/visibility-001`, then run `python -m vision.registration results/registration-reproduction`. The pinned column, annotation and connection files are fetched when absent. [Study metadata](study.json) includes the checkpoint, projection and input hashes. FlyWire data carry the [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/).
