# Visual inputs to left γd Kenyon cells

This anatomical audit starts at 25cf387. The [original projection](PROJECTION.md) kept 51 of 79 input rows. Initial inspection identified different root versions, missing eye maps and an empty relay column. Resolve those before estimating responses. No task observations or behavioral outcomes enter this study.

## Evidence and limits

- [Ganguly, Heckman et al.](https://doi.org/10.1038/s41467-024-49616-z) trace direct visual projection neurons (VPNs) and relays through local visual interneurons (LVINs). Their [data](https://github.com/ishanigan/visual-inputs-to-mushroom-body/tree/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Data) include updated_id_bank.csv, dated metadata and individual eye maps estimated from morphology. Retain exact integer strings. Require a unique author-supplied link for any ID conversion. Count measured contacts separately from the presence of an upstream field.
- The authors' [eye map code](https://github.com/ishanigan/visual-inputs-to-mushroom-body/blob/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Code/Generate%20Eyemaps.ipynb) stores viewing directions. Their [Figure 4 notebook](https://github.com/ishanigan/visual-inputs-to-mushroom-body/blob/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Code/Fig4_ReceptiveFields.ipynb) updates IDs and computes a nearly convex hull centroid with horizontal sign reversal. Verify centroids and sizes separately. Use three-coordinate direction matches, retain unresolved points and avoid assigning contralateral fields by reflection.
- Follow the supplied [Figure 3 and 5 matrices](https://github.com/ishanigan/visual-inputs-to-mushroom-body/tree/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Results) as archived. The [Figure 5 notebook](https://github.com/ishanigan/visual-inputs-to-mushroom-body/blob/f4e95eebfc08d03ebad913ee0eb19bcd9788fa04/Code/Fig5_DistributedConnectivity.ipynb) builds the CSV with >4 and uses a stricter binarizer later. Report threshold sensitivity separately.
- [FlyVis](https://doi.org/10.1038/s41586-024-07953-5) and [visual columns](https://doi.org/10.1038/s41586-025-08746-0) motivate retinotopy. Neither supplies a verified camera pose for this monitor. The existing random mixtures of ten channels are unsupported as cell-specific physiology.

## Checks

1. Reproduce 51 rows and 142 reached KCs from the archived mask. Compare direct IDs, published crosswalk and exact per-root fields. Verify matrix conservation, duplicates, paths and unsupported cells. Report transmitter predictions without inferring receptor signs.
2. Keep the eye map in native visual coordinates. Compare field membership with a same-size circular neighborhood around the published center. Quantify the effect of missing directions. Trace single-column probes through direct and indirect routes to possible KC inputs, preserving paths separately. A connected path establishes potential input only.
3. Check that changes improve agreement with the published source before downstream use. Retain unknowns where anatomy lacks direction, response polarity, gain, latency or measured KC responses. No fitting to gameplay.
