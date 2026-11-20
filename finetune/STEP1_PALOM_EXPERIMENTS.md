# Palom transform diagnostics

`scripts/try_palom_size_hypotheses.py` is self-contained. Use the existing pinned
Palom environment; no manifest or other local scripts are required. Pass complete
TIFF filenames assembled by Bash. Source images remain unchanged. Every invocation
requires an existing empty output directory.

## Native whole-slide search with rotations

Current defaults:

- `--crop-size 8192`: native center tile side, doubled from 4096. Each sliding
  window in the other modality has the same dimensions.
- `--small-modality qpi`: keep the QPI center fixed and scan H&E. `he` reverses
  the center/search roles, although explicit rotations always apply to H&E.
- `--search-size 0`: scan the whole other image. A positive value instead selects
  a centered search crop up to that side length, clipped to source dimensions.
- `--stride 1024`: step between sliding window origins on each axis. Include a
  final far-edge window if the remaining interval is shorter than the stride.
- `--rotations 0 90 180 270`: four counterclockwise, interpolation-free H&E
  quarter turns per task, run sequentially inside that task. A subset is allowed.
- `--checker-divisions 4`: four checkerboard cells per QC side instead of eight,
  doubling the block side as a fraction of the view. QC views are reduced for
  display only; matching uses native pixels.

All parameters above are command-line arguments. The affine fit may estimate
scale even though search inputs are never resized. Explicit rotation is included
in the original-image matrices, rather than left for the user to compose.

Each array task processes one window and saves four `search_rotDDD_result.json`
files plus four before-only four-panel JPEGs (QPI, oriented H&E, overlay, checkerboard), one per rotation, and a single
`search_he_crop.jpg` containing the unrotated H&E window. No QPI crop copies,
TIFF/PNG files or after-warp images are calculated/saved by the search script.
Affine estimates and diagnostic JSON/TSV are still calculated and saved.
JSON records both original H&E→QPI and working rotated-H&E→QPI coordinates,
rotation, translation, principal scales, reflection, mapped corners and center.
Status reports a transform estimate or calculation error, never alignment validity.
Matcher inlier counts are diagnostics only; no minimum-inlier/scale-range acceptance
filter is applied. Palom still uses its own robust fitting internally.

## Array size from the existing inventory

For an H&E dimension L and tile side C, the window count on that axis is
`ceil((L-C)/stride)+1` when L >= C. Multiply the two axis counts. This includes
far-edge windows. Both images must accommodate a full tile; no padding is applied.

For AA21219-1 ROI1, H&E is 30780 × 33840 and QPI is 33363 × 31700.
At C=8192 and stride=1024, there are 24 horizontal × 27 vertical windows:
**648 array tasks (0–647), 2592 rotation comparisons**.

Across the 19 inventoried pairs, 15 support the requested tile in both images:
**2746 tasks, 10984 comparisons**, distributed across separate per-pair runs.
The four incompatible pairs are AA21219-1_ROI3, AA21248_1_ROI1,
AA21251-1_ROI2 and AA21251-1_ROI3. Use a smaller explicit crop size for those.
Per-pair estimates are in `manifest/full_slide_search_estimates.tsv`.
These are task counts, not runtime estimates.

`--list-windows` prints task index, x and y without matching; use the same input
files and search arguments to confirm enumeration against the actual TIFFs.

Submit the following job with `sbatch --array=0-647`. Slurm body after your existing
header and Conda initialization:

```bash
conda activate /scratch/wge2/conda/envs/palom
PYTHON=/scratch/wge2/conda/envs/palom/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
INPUT_DIR="${PROJECT_DIR}/inputs/AA21219-1"
OUTPUT_DIR="${PROJECT_DIR}/palom_whole_slide_01/task_${SLURM_ARRAY_TASK_ID}"
CROP_SIZE=8192
QPI_FILE="${INPUT_DIR}/QPI/AA21219-1_ROI1.tif"
HE_FILE="${INPUT_DIR}/HE/AA21219-1_ROI1_HE.tif"
mkdir -p "${OUTPUT_DIR}"
"${PYTHON}" "${PROJECT_DIR}/scripts/try_palom_size_hypotheses.py" \
  --qpi-file "${QPI_FILE}" --he-file "${HE_FILE}" \
  --output-dir "${OUTPUT_DIR}" --experiment search \
  --small-modality qpi --crop-size "${CROP_SIZE}" --search-size 0 --stride 1024 \
  --checker-divisions 4 --rotations 0 90 180 270 \
  --task-index "${SLURM_ARRAY_TASK_ID}"
```

## Analyze finished outputs and visually inspect the top 10

The standalone standard-library `scripts/analyze_palom_search.py` reads finished
results recursively; it does not monitor jobs, rerun Palom or read original TIFFs.
Point it at one pair/configuration. Rotation hypotheses are ranked by **minimum residual affine movement**, not by
inlier count. For each candidate, compute RMS pixel displacement over the whole
tile under the crop-local affine and its inverse, then combine both directions.
This measures translation plus deformation; division by tile side normalizes the
score. Inlier counts/fractions remain diagnostics only. Deterministic ties use task
index and rotation. Window origin and the discrete tested rotation are search
hypotheses, excluded from this residual score. Thus the score asks how little
additional transformation is needed once that window/orientation is chosen.
Near-identity residual fits rank first, reflecting the PI's near-registration
assumption. This is not a direct image-similarity score and still requires visual
inspection; an erroneous near-identity fit can rank highly.
Existing outputs lack raw correspondences/residuals for a pooled refit. The script
selects an existing estimate and does not declare biological alignment accuracy.

```bash
conda activate /scratch/wge2/conda/envs/palom
PYTHON=/scratch/wge2/conda/envs/palom/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
INPUT_DIR="${PROJECT_DIR}/palom_whole_slide_01"
OUTPUT_DIR="${PROJECT_DIR}/palom_whole_slide_analysis_01"
mkdir -p "${OUTPUT_DIR}"
"${PYTHON}" "${PROJECT_DIR}/scripts/analyze_palom_search.py" \
  --input-dir "${INPUT_DIR}" --output-dir "${OUTPUT_DIR}" --top-n 10
```

Download the analysis directory and open `top_cases.html`: it links the copied
before four-panel comparisons and per-rank transform JSON (plus after QC for older runs) for the top 10 cases (or all cases if
fewer than 10 produced estimates). `top_cases.json` contains all selected reports.
Different rotations from the same window may occupy multiple ranks; none are
silently deduplicated. Missing QC is explicitly shown in the gallery.

Also written: `ranked_cases.tsv` (all cases with rotation), `best_transform.json`
(both original-image directions, mapped center/corners, runner-up statistics),
and `skipped_cases.json` (unreadable/non-estimated cases). The analysis remains
compatible with older single-rotation search outputs, interpreted as 0 degrees.
Matrices act on original pixel column vectors `[x,y,1]`. Do not apply an
original-image matrix directly to crop-local coordinates. Center-coordinate
differences across independent image grids are not physical-motion measurements.

## Scaled comparisons and research scope

`--experiment scale` (the default experiment) retains equal-size whole-image and
scaled-center matching; `--experiment scale_center` runs the scaled-center fit
alone. Use `--experiment search` for the full-slide array described above. The new
crop-size and checkerboard defaults also apply to scaled comparisons.

The project remains QPI-to-virtual-H&E fine-tuning followed by validation and
held-out downstream agreement comparison. These diagnostics do not produce
accepted training data; split protocol and nucleus-matching tolerance remain open.

## Reanalyze existing arrays with the minimum-movement rule

Existing search JSON already records `working_HE_to_QPI`, so matching jobs do not
need to be rerun for this ranking change. Run the updated analysis script against
the finished run with a new empty output directory. `ranked_cases.tsv`,
`best_transform.json` and the top-10 gallery report residual RMS in pixels,
center-movement RMS and deformation RMS. Missing working matrices are explicitly
skipped rather than silently falling back to the original inlier ranking.


## Save QPI once, then submit the array

Use `scripts/submit_palom_search.sh` as the launch body after your usual Conda
initialization, in a CPU allocation. Add your existing SBATCH header/initialization
to `scripts/run_palom_search_array.sh`. The launcher defines `CROP_SIZE=8192`
once, saves `qpi_center/qpi_center.jpg`, enumerates the actual slide windows, and
then calls `sbatch` with the computed range. The worker receives `CROP_SIZE` and
complete image filenames through exported Bash variables. It uses a distinct
output directory per array task. Choose a fresh `RUN_DIR` for another run.

`scripts/crop_qpi_center.py` now writes only `qpi_center.jpg`: the native-size
center crop with a display-only 1st–99th percentile contrast stretch. No TIFF or
PNG is saved. Existing JPEGs are refused rather than overwritten. The launcher
stops on cropping or window-enumeration errors before submitting any array tasks.
