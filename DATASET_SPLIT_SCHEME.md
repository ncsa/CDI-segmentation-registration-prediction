# Specimen-level dataset split

## Assignment

| Split | Sample IDs | ROI pairs |
|---|---|---:|
| Training | AA21219-1, AA21226-1, AA21251-1, AA21254-1 | 14 |
| Validation | AA21249-1 | 2 |
| Testing | AA21248_1 | 3 |

Assignments cover all 19 paired ROIs from six sample identifiers. Treat these identifiers as specimen groups; if two identifiers are later known to belong to the same patient, they must be grouped before claiming patient-independent evaluation. No additional provenance request is required to proceed with the available grouping.

## Color considerations

The user reports an overall greenish appearance in AA21251-1 H&E and more pinkish tissue staining in AA21254-1 H&E, with a white background resembling the other samples. Both belong to training so the model can encounter these observed appearances. AA21219-1 and AA21226-1 supply other training appearances. This assignment is a coverage decision based on reported appearance, not evidence of a specific staining or scanner cause.

Validation and testing use separate samples without either of these reported distinctive color appearances. The split therefore tests transfer to held-out samples, but does not independently establish performance on unseen samples with AA21251-like or AA21254-like coloration. Each distinctive appearance is represented by only one sample, so this limitation cannot be removed by distributing its tiles among splits.

## Manifest-generation rules

1. Apply this fixed assignment before enumerating tiles. Every ROI, tile, overlapping tile, augmentation, or resized derivative from a sample inherits its split. No random tile-level reassignment.
2. Reference the visually accepted alignment result for each pair, resolving the successful result across the two alignment output roots. Record its source path and matrix explicitly.
3. Enumerate tile locations on the oriented QPI whole-image grid. Define H&E pixels using the saved whole-image transform before extracting windows. Exclude windows without complete source coverage.
4. Use native-pixel tiles without resizing. Initial tile size: 512 × 512, stride 512 for all splits. This is an operational baseline, not a physical field-of-view claim. Confirm compatibility with the eventual model; an alternative 1024-pixel manifest must retain these same specimen assignments.
5. Keep validation/test manifests fixed after creation. Fit any data-dependent normalization, stain reference, or filtering thresholds using training data only. Apply a fixed procedure to held-out data; do not tune using test results.
6. Record per-sample and per-ROI tile counts after coverage/filtering. ROI count is not a proxy for usable tissue area or independent biological examples. Use sample-balanced sampling in training if tile yields differ substantially; retain all eligible tiles in the manifests.
7. Report evaluation per held-out ROI and sample, as well as aggregate tile metrics. Validation and testing each contain one sample, so tile count does not support claims of broad specimen-level generalization.

No additional previews are requested. Smaller patches increase the number of training windows, not the number of independent specimens. Color normalization is not introduced automatically: the initial dataset retains the observed H&E appearance.
