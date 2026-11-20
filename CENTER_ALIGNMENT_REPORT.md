# QPI–H&E center-crop alignment report

The objective was to approximately align corresponding QPI and real H&E tissue structures for subsequent paired-data preparation. All 19 center pairs were reported to align well on visual inspection. Subsequent random whole-image spot checks were also reported to match well; the combined workflow and assessment are documented in `ALIGNMENT_SCHEME_REPORT.md`.

## Pairing and nomenclature

Pair identifiers follow the QPI sample and ROI. Input paths are recorded explicitly in `manifest/pair_transformations.tsv`; filenames are not inferred from a single naming rule. The final pairings and QPI orientation corrections are:

| Sample | QPI ROI → H&E ROI | QPI orientation |
|---|---|---|
| AA21219-1 | 1→1, 2→2, 3→3 | Transpose |
| AA21226-1 | 1→1, 6→6 | 90° clockwise |
| AA21226-1 | 2→2, 4→4, 5→5, 7→7 | Identity |
| AA21248_1 | 1→1, 2→2, 3→3 | Identity |
| AA21249-1 | 1→2, 2→1 | Left–right reflection |
| AA21251-1 | 1→1, 2→3, 3→2 | Transpose |
| AA21254-1 | 1→2, 2→1 | Transpose |

Naming exceptions include H&E files with or without `_HE`, the directory/pair prefix `AA21248_1` versus filename prefix `AA21248-1`, and AA21254-1's `_QPI.tif` and `_Composite_normalized.tif` suffixes. AA21249-1 H&E ROI1 is `AA21249-1_ROI1_HE.tif`. AA21254-1 uses the `_QPI.tif` inputs; its L405/L477 files are excluded.

## Orientation and center cropping

The recorded orientation is applied to QPI only; H&E retains its source orientation. Transpose is reflection across the main diagonal, not a 90° rotation. Both images are then independently center-cropped in their respective coordinate systems, targeting 8096 × 8096 native pixels. Each origin is `floor((dimension − crop_size)/2)` per axis.

Where the requested square exceeds either image's available dimensions, the crop safeguard uses the largest common square fitting both images. This changes the field of view without padding or resizing source pixels. Source dimensions, orientation, crop origins, and requested/actual crop size are recorded for reproducibility. The original input files remain unchanged.

## Major structural feature detection

The working method uses coarse structural gradients rather than assigning tissue or empty-space labels from QPI texture. No assumption of calibrated phase/OPD units is needed.

For estimation, each crop is reduced to at most 2048 × 2048 pixels. H&E is converted to grayscale; each modality is linearly scaled using its 1st–99th intensity percentiles. Gaussian smoothing is evaluated at multiple search-image scales (σ = 1–8 pixels across the configured runs). Sobel derivatives produce a gradient-magnitude map, which is clipped/scaled using its 99th percentile and converted to 8-bit for SIFT.

SIFT detects distinctive local configurations in these structural maps, using feature budgets of 6000–12000. Nearest-neighbor descriptor matches must pass a ratio test (0.80–0.85, depending on configuration) and agree in both matching directions. These features can capture prominent creases, turns, and interfaces, but are not semantic segmentation of the largest anatomical compartments. No manual landmarks or learned model are used.

## Transform estimation and application

RANSAC fits an orientation-preserving similarity transform from H&E to oriented QPI: translation, rotation, and uniform scale. The estimator uses a five-search-pixel inlier threshold, up to 20000 iterations, and 0.999 confidence. Candidates are screened for rotation within ±40° and a small scale range: 0.98–1.02 or, where configured, 0.97–1.03. At least six inliers and a QPI inlier convex-hull area covering 2% of the crop are required. Among eligible candidates, selection favors inlier count multiplied by the square root of spatial coverage.

The selected matrix is converted from search-image to native crop coordinates, accounting for resize pixel-center offsets. H&E is bilinearly warped once onto the oriented QPI crop grid. The saved QPI crop retains its numerical values and dtype; intensity normalization is used for feature extraction and display, not to overwrite that crop. No local deformation is fitted.

## Outputs and assessment

Each aligned pair includes before/after four-panel comparisons (QPI, H&E, 50/50 overlay, and checkerboard), feature-match plots, search gradient maps, native paired crop TIFFs, and a valid-overlap mask. The mask identifies source coverage and excludes transformed exterior pixels; it is not an alignment-quality or tissue mask. JSON diagnostics store paths, crop coordinates, selected transform, matching support, and processing parameters.

Visual review of all 19 center alignments was reported as satisfactory. Subsequent random-window checks extrapolated each saved transform into whole-image coordinates without independently realigning the sampled windows; all reviewed checks were reported to match well. Together these results support paired-patch planning, while not establishing exact pixel-level correspondence or suitability of every patch for pixel-supervised training. See `ALIGNMENT_SCHEME_REPORT.md` for the combined account.
