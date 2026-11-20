# Manual alignment of AA21219-1 ROI1

This standalone workflow uses the same transposed native 8096 × 8096 QPI center crop and H&E center crop. It leaves existing registration scripts unchanged. Python dependencies: NumPy, Pillow, SciPy, tifffile, and compatible zarr; compressed source TIFFs may require imagecodecs.

## 1. Prepare on the cluster

Insert into your Slurm template; choose an output directory that does not yet exist:

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
INPUT_DIR="${PROJECT_DIR}/inputs/AA21219-1"
OUTPUT_DIR="${PROJECT_DIR}/landmarks_AA21219-1_ROI1_v1"
"${PYTHON}" -u "${PROJECT_DIR}/scripts/register_crop_landmarks.py" prepare \
    --qpi-file "${INPUT_DIR}/QPI/AA21219-1_ROI1.tif" \
    --he-file "${INPUT_DIR}/HE/AA21219-1_ROI1_HE.tif" \
    --crop-size 8096 --transform transpose --output-dir "${OUTPUT_DIR}"
```

The directory contains unchanged numerical QPI/H&E crop TIFFs, crop coordinates, and a self-contained `pick_landmarks.html`. Only its embedded display previews are reduced to at most 1600 pixels; saved coordinates refer to native pixel centers. QPI display uses 1st–99th percentile scaling. Source TIFFs are never overwritten.

## 2. Mark in your browser

Download `pick_landmarks.html` and open it locally. No server or upload is needed. Click a distinctive QPI location, then the corresponding H&E location. Mark about 6–10 pairs spread around the crop. Use major turns/junctions and other clearly recognizable shapes; do not force ambiguous correspondences. Browser zoom enlarges the preview, not its underlying resolution.

Reserve 2–3 pairs by checking “evaluation only” before starting each pair. At least three noncollinear fitting pairs are required. Undo removes the most recent click. Download `landmarks.json`, then transfer it to the cluster. Closing the page before downloading loses annotations.

## 3. Apply on the cluster

```bash
"${PYTHON}" -u "${PROJECT_DIR}/scripts/register_crop_landmarks.py" apply \
    --crop-dir "${OUTPUT_DIR}" --landmarks "${OUTPUT_DIR}/landmarks.json"
```

The fit uses all fitting pairs with equal weight: least-squares translation, rotation, and scale constrained to 0.98–1.02. There is no automatic outlier removal, reflection, or local deformation. Inspect wrong or ambiguous pairs explicitly. The report includes the unconstrained scale estimate so an active scale bound is visible. `--scale-min` and `--scale-max` allow an intentional different range.

Outputs in `alignment/`:

- `before.jpg`, `after.jpg`: QPI, H&E, and overlay previews.
- `he_aligned.tif`: H&E warped once onto the native QPI crop grid.
- `valid_overlap.tif`: 1 where interpolation maps into the source H&E crop, 0 outside. Exclude exterior pixels from training.
- `result.json`, `report.md`: transform matrices, every landmark residual, separate fitting/evaluation summaries, overlap fraction.
- `landmarks.json`: exact annotations for reproducibility.

`qpi_crop.tif` in the parent directory is the matching unchanged numerical QPI target grid. Transform matrices map H&E crop coordinates to oriented QPI crop coordinates, with x right and y down. The script refuses to overwrite an existing `alignment/` directory.

Review both the reserved-point errors and local structure in native TIFFs before extracting training patches. Good landmark agreement supports approximate alignment, but does not guarantee dense pixel correspondence. Avoid locally mismatched patches if the training method requires pixel-paired targets. The overlap mask indicates geometric coverage only; it is not a tissue or quality mask.
