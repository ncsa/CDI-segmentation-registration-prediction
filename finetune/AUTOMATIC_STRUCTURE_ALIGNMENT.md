# Automatic alignment of prominent crop structures

`register_center_major_structures.py` runs on the cluster with the original TIFFs. No point picking or local image transfer is needed. Dependencies are the same as the centerline script (including OpenCV SIFT).

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
INPUT_DIR="${PROJECT_DIR}/inputs/AA21219-1"
OUTPUT_DIR="${PROJECT_DIR}/major_structures_AA21219-1_ROI1_v1"

"${PYTHON}" -u "${PROJECT_DIR}/scripts/register_center_major_structures.py" \
    --qpi-file "${INPUT_DIR}/QPI/AA21219-1_ROI1.tif" \
    --he-file "${INPUT_DIR}/HE/AA21219-1_ROI1_HE.tif" \
    --crop-size 8096 --transform transpose \
    --search-size 2048 --sigmas 2 4 8 \
    --output-dir "${OUTPUT_DIR}"
```

Use a new output directory. Insert the command in your existing Slurm template. Start with 16 GB memory; full-resolution comparisons and TIFFs consume substantial RAM.

The code reduces each crop for search, smooths at three scales, and computes gradient magnitude. This suppresses fine texture and reduces dependence on edge polarity. SIFT identifies distinctive arrangements in these coarse structural maps. Mutual descriptor matching removes one-way ambiguous matches. RANSAC estimates a similarity transform from consistent correspondences, with candidate rotation limited to ±40° and scale to 0.98–1.02. Candidate selection favors both inlier count and spatial coverage. It requires at least six inliers spanning 2% of the crop hull area. These are initial heuristics, not validated confidence criteria.

The chosen transform is converted using exact resize pixel-center coordinates and applied once to full-resolution H&E. QPI values remain unchanged. No tissue/empty-space interpretation, phase calibration, manual annotation, model training, or change to existing registration algorithms is made.

Inspect `matches_inliers.jpg`, `after.jpg`, and `result.json`. The gradient maps and all matches are saved to diagnose failures. Training outputs are `qpi_crop.tif`, `he_aligned.tif`, and `valid_overlap.tif`. The overlap mask excludes interpolation outside the source field; it does not certify tissue correspondence. A failed search saves diagnostics in JSON and produces no invented aligned image.

This detects prominent structural configurations rather than guaranteeing identification of the largest anatomical compartments. Repeated folds, modality-dependent gradients, and local deformation can defeat matching. Fine-scale residual misalignment remains possible even after a good global fit. Run independently for each pair by changing input paths, recorded QPI orientation, and output directory. Review these nine crop-specific results before deciding whether any need different search scales or a different method.

## Run all recorded pairs

The batch runner uses `manifest/pair_transformations.tsv` (19 pairs), including recorded rotations/reflections and corrected H&E ROI assignments. The working single-pair algorithm and defaults are unchanged. Transfer both registration scripts and the manifest to the cluster.

Insert this body into your existing Slurm template:

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2

"${PYTHON}" -u "${PROJECT_DIR}/scripts/register_all_major_structures.py" \
    --input-dir "${PROJECT_DIR}/inputs" \
    --manifest "${PROJECT_DIR}/manifest/pair_transformations.tsv" \
    --output-dir "${PROJECT_DIR}/major_structures_all_v1" \
    --crop-size 8096 --search-size 2048 --sigmas 2 4 8
```

Pairs run sequentially in fresh processes to release image memory after each pair. Allow more wall time than the single-pair job; peak memory remains approximately that of one pair. Each pair gets its own output folder and log. `summary.tsv` is updated after every pair, listing alignment status, inliers, coverage, scale, rotation, and valid overlap. Source images are never modified. Missing inputs, unsupported matches, and worker errors are reported separately; processing continues. Missing inputs or worker errors cause a nonzero batch exit after the remaining pairs finish.

Options:

- `--dry-run`: print all input paths, orientations, and commands without loading images or writing outputs.
- `--pair-ids AA21219-1_ROI2 AA21226-1_ROI1`: run only named manifest pairs.
- `--resume`: preserve and skip existing pair folders, processing those not yet created. Existing folders are marked `existing_skipped`; this does not certify completion. Check their `result.json` and logs. To retry a failed or incomplete pair, use `--pair-ids` with a fresh output root.

The batch retains the single-pair refusal to pad crops exceeding source dimensions. Such pairs are logged as errors; use a smaller explicit `--crop-size` in a separate subset run if necessary. No automatic crop-size change is made.
