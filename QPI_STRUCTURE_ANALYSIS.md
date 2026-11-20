# Exploratory QPI structural analysis

Standalone script: `scripts/analyze_qpi_structure.py`. Existing registration scripts are unchanged.
The source TIFF is not present in this local checkout. Local preview PNGs are rendered derivatives and cannot substitute for numerical QPI inspection.

## Cluster run

Use an environment containing NumPy, SciPy, scikit-image, Matplotlib, tifffile, and zarr (plus imagecodecs if required by TIFF compression). The existing crop loader uses tifffile's Zarr interface; use compatible tifffile/zarr versions already working for the other scripts.

Insert this body into the existing Slurm template. Request roughly 16 GB RAM initially for the native 8096-square float64 analysis; actual peak depends on library versions and TIFF storage. This is CPU analysis.

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
QPI_FILE="${PROJECT_DIR}/inputs/AA21219-1/QPI/AA21219-1_ROI1.tif"
OUTPUT_DIR="${PROJECT_DIR}/structure_AA21219-1_ROI1_v1"

"${PYTHON}" -u "${PROJECT_DIR}/scripts/analyze_qpi_structure.py" \
    --qpi-file "${QPI_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --crop-size 8096 \
    --transform transpose \
    --sigma 1.5 \
    --comparison-sigma 3.0 \
    --min-area 32
```

Do not precreate OUTPUT_DIR. The script requires a new directory to avoid overwriting existing results. It refuses undersized crops, nonfinite values, and ambiguous multichannel input; for multichannel data choose `--channel` explicitly. Additional nonspatial TIFF dimensions are read at index zero, as in the existing loader, and recorded in JSON.

## Outputs

- `five_representations.png`: original, Gaussian-smoothed image, Sobel magnitude, gradient mask, and skeleton.
- `centerline_overlay.png`: primary and stronger-smoothing skeletons over the original.
- `intensity_diagnostics.png`, `histogram.csv`: crop histogram and row/column median profiles.
- `original_crop.tif`: original numerical dtype/values after the recorded orientation/crop; all channels retained.
- `smoothed.tif`, `gradient_magnitude.tif`, `structural_mask.tif`, `centerline.tif`, `comparison_centerline.tif`: native-resolution arrays.
- `results.json`: source metadata, crop/channel, distribution statistics, extraction and sensitivity measurements, parameters, library versions.
- `report.md`: measured observations, processing details, interpretation limits, and visual review guidance.

Features are computed at native resolution. Figures use compact previews; centerlines are expanded for visibility only. Original and smoothed panels share the same percentile display limits. No physical intensity calibration, background subtraction, artifact removal, learned model, registration, hole filling, or branch pruning is applied.

## Reading the experiment

The initial mask uses the simplest gradient-based option: full-crop Otsu thresholding followed by removal of components smaller than 32 pixels. It detects edge bands, whose skeletons are not necessarily the central paths of tissue folds. Thick or diffuse structures can produce two parallel paths or disappear when their gradients are weak. A true tissue/open-space medial axis requires an independently defensible region segmentation.

The stronger smoothing comparison reports bidirectional nearest-skeleton distances and mask overlap. These diagnose sensitivity, not correspondence or registration accuracy. Visual review must determine whether the curves follow meaningful anatomy, whether noise dominates, and whether branching/fragmentation is acceptable. No automatic anatomy or registration-quality verdict is generated.

The generated report describes the selected native crop, not the full-slide intensity distribution. Repeated extrema, level spacing, and row/column profiles are diagnostic clues only. Neither successful nor failed feature extraction establishes calibrated QPI/OPD provenance.
