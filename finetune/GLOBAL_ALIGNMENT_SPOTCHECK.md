# Random whole-image alignment checks

`scripts/spotcheck_global_alignment.py` reads successful `result.json` files from the major-structure alignment. It converts each center-crop H&E→QPI transform to whole-image coordinates using both crop origins, then samples random windows across the oriented QPI grid. This extrapolates the center fit to evaluate its behavior elsewhere; it does not estimate a new global fit or register each window separately.

Run on the cluster in the same Python environment (NumPy, SciPy, Pillow, tifffile, compatible zarr and source TIFF codecs):

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2

"${PYTHON}" -u "${PROJECT_DIR}/scripts/spotcheck_global_alignment.py" \
    --results "${PROJECT_DIR}/major_structures_all_v1/AA21219-1_ROI1/result.json" \
    --input-dir "${PROJECT_DIR}/inputs" \
    --output-dir "${PROJECT_DIR}/global_spotchecks_AA21219-1_ROI1_v1" \
    --crop-size 8096 --count 5 --seed 42 --format jpg
```

To check all batch results, replace the `--results` argument with:

```bash
--results "${PROJECT_DIR}"/major_structures_all_v1/*/result.json
```

Use a new output root for the batch. Each pair receives a separate subdirectory. Unsuccessful registration results are reported and skipped without inventing a transform; remaining pairs continue. The process exits nonzero if any pair failed.

Each sample produces a four-panel image: oriented QPI, transformed H&E, 50/50 overlay, and checkerboard. Filenames and image labels include native whole-image window coordinates. `locations.png` maps the windows onto the oriented QPI rectangle. Every output is JPG or PNG; no TIFF, JSON, or CSV files are written. The input registration JSON and source TIFFs are read only.

The fields are 8096 × 8096 native pixels. Default preview panel width is 2048 pixels, giving approximately 4096-square comparison sheets. Add `--panel-size 8096` for full-resolution panels (approximately 16192-square sheets), or `--format png` for lossless displayed images. QPI is independently displayed using each field's 1st–99th percentiles. Display scaling is not used in registration.

Only fully covered windows are sampled; there is no artificial black exterior. Locations are uniform random top-left coordinates in QPI, conditioned on full H&E coverage; they may overlap and may contain background. A fixed seed reproduces locations. If too few fitting locations are found, the pair fails rather than silently emitting fewer checks. Reduce window size/count for a small overlap. No tissue mask or inferred empty-space label is used.

Memory is bounded by one QPI window, one aligned RGB window, and small source/render blocks. H&E is read in source rectangles for 1024-square output blocks, with interpolation margins. The full transformed slide is never loaded or written. Add time/RAM appropriate for the 8096-square windows to your existing Slurm template; full-size displayed panels require substantially more memory than default previews.

`--input-dir` replaces the root of the saved paths, retaining their last three components (`sample/QPI-or-HE/filename`). Omit it to use the exact saved source paths. For a single result, `--qpi-file` and `--he-file` can explicitly override paths instead; do not combine these with `--input-dir`.

Synthetic verification covered transform-origin conversion, blocked warping versus a full-array affine reference (within 1 integer intensity level), reproducible sampling, and an end-to-end run producing only PNGs. Real whole-image quality must be judged from the cluster output.
