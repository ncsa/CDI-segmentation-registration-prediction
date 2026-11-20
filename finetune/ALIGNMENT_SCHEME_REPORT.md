# QPI–H&E alignment scheme

## Objective and outcome

A structure-based workflow was used to approximately align 19 QPI–H&E image pairs for subsequent paired-patch preparation. All center-crop alignments and all reviewed random whole-image spot checks were reported to match well. This supports applying one similarity transform per image pair before extracting patches, without independently registering individual tiles.

## Pairing and orientation

Pair IDs follow the QPI sample/ROI. Exact input filenames and corrected H&E assignments are recorded in `manifest/pair_transformations.tsv`.

| Sample | QPI ROI → H&E ROI | QPI orientation correction |
|---|---|---|
| AA21219-1 | 1→1, 2→2, 3→3 | Transpose |
| AA21226-1 | 1→1, 6→6 | 90° clockwise |
| AA21226-1 | 2→2, 4→4, 5→5, 7→7 | Identity |
| AA21248_1 | 1→1, 2→2, 3→3 | Identity |
| AA21249-1 | 1→2, 2→1 | Left–right reflection |
| AA21251-1 | 1→1, 2→3, 3→2 | Transpose |
| AA21254-1 | 1→2, 2→1 | Transpose |

Orientation corrections apply only to QPI; transpose is a main-diagonal reflection. H&E keeps its source orientation. Explicit paths accommodate `_HE` suffix variations, the `AA21248_1` directory versus `AA21248-1` filenames, and AA21254-1's `_QPI`/`_Composite_normalized` naming. AA21254-1 L405/L477 files are excluded.

## Center-based transform estimation

After orientation correction, QPI and H&E are independently center-cropped at native resolution, targeting 8096 × 8096 pixels. If either source is smaller, an explicit safeguard uses the largest square fitting both. No source padding or resizing is introduced during crop extraction; actual sizes and origins are recorded.

For feature search, crops are reduced to at most 2048 × 2048 pixels. H&E is converted to grayscale. Each modality is normalized using its 1st–99th intensity percentiles, Gaussian-smoothed at multiple scales, and represented by Sobel gradient magnitude. SIFT detects distinctive structural configurations; mutual nearest-neighbor matching with a descriptor ratio test identifies candidate correspondences. This uses shared geometry without interpreting low texture as empty space or assuming calibrated QPI/OPD values.

RANSAC estimates a similarity transform mapping H&E onto oriented QPI: translation, rotation, and uniform scale. Configurations use search-image Gaussian σ values spanning 1–8 pixels, 6000–12000 SIFT features, and descriptor ratio thresholds of 0.80–0.85. Candidate screening requires rotation within ±40°, scale within the configured near-unity interval (0.98–1.02 or 0.97–1.03), at least six inliers, and inlier convex-hull coverage of at least 2% of the QPI crop. The RANSAC threshold is five search pixels. Candidate selection balances inlier count and spatial coverage.

The selected transform is converted to native crop coordinates with resize pixel-center offsets accounted for. H&E is bilinearly resampled onto the QPI crop grid. Original QPI numerical values are retained. No manual landmarks, learned model, or local deformation is used.

## Whole-image application and spot checks

The crop transform is lifted to whole-image coordinates using both crop origins:

`M_whole = T(QPI_crop_origin) × M_crop × T(−HE_crop_origin)`

This maps original H&E coordinates to the oriented QPI reference grid. A single pair-specific transform is reused throughout the image; sampled windows are not independently re-registered.

Random native-resolution windows, targeting 8096 × 8096 pixels, are selected within full shared coverage. For each window, inverse mapping identifies the required H&E source regions. H&E is read and warped in 1024-pixel output blocks with interpolation margins, while QPI is read directly through its recorded orientation. The entire transformed image is never materialized: transformation is defined globally before cropping, but pixels are generated only for requested windows.

Spot checks use QPI, transformed H&E, 50/50 overlay, and checkerboard panels. Window coordinates and a location map provide spatial traceability; a fixed random seed makes sampling reproducible. Spot-check outputs are JPG/PNG only. Default panels are reduced for display, while alignment and sampled fields use native coordinates.

## Assessment and use

The investigator reported satisfactory visual alignment for all 19 center pairs and matching structures in all reviewed random whole-image spot checks. These observations support the scheme as an approximate alignment basis for paired-data preparation across the evaluated images, including regions outside the fitting centers.

Saved source paths, orientations, crop origins, transforms, feature diagnostics, and overlap information make the workflow reproducible. Future patch extraction can reuse the same inverse-mapped, blockwise rendering scheme and exclude pixels outside valid source coverage.

The assessment is qualitative; no independent landmark-error measurement has been reported. Successful sampled checks do not establish exact pixel correspondence everywhere. Local tissue differences or deformation may remain, so patch suitability should be judged against the requirements of the eventual training method. The workflow makes no claim about absolute OPD, thickness, refractive index, or dry mass.
