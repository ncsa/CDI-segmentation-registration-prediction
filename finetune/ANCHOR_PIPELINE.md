# GPU anchors, coordinate mapping and paired tiles

This is an integrated dataset-generation run, not another manual landmark workflow.
It attempts every pair in `samples.tsv`, with one independent GPU array task per pair.
It does not read the rejected palom transforms. All original TIFFs remain read-only.

## Files to copy to the cluster

- `scripts/anchor_and_crop.py`
- `scripts/anchor_geometry.py`
- `scripts/check_pair_coordinates.py` (lazy TIFF reader and display helper)
- `scripts/run_anchor_array.sh`
- `scripts/collect_anchor_outputs.py`
- `anchor-extra-requirements.txt`

## 1. Add GPU matching to the existing palom environment

No environment rebuild is required. Use your normal Conda initialization, then:

```bash
conda activate /scratch/wge2/conda/envs/palom
export PYTHON=/scratch/wge2/conda/envs/palom/bin/python

"${PYTHON}" -m pip install torch==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121
"${PYTHON}" -m pip install -r "${PROJECT_DIR}/anchor-extra-requirements.txt"
"${PYTHON}" -m pip check
```

This uses the published PyTorch 2.4.1 CUDA 12.1 wheel. The GPU-node driver must
support that CUDA runtime. A GPU availability check is meaningful inside a GPU
allocation, not on a CPU-only login node. On the allocated GPU node:

```bash
"${PYTHON}" -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Your `turbo` and `spaghetti` environments are not modified.

## 2. Download model weights once before starting the array

Use the login node for this download, as in your usual setup:

```bash
export MANIFEST_DIR="${PROJECT_DIR}/manifest"
export ANCHOR_DIR="${PROJECT_DIR}/anchor_dataset"
export TORCH_HOME=/scratch/wge2/model_cache/anchors/torch
mkdir -p "${ANCHOR_DIR}" "${TORCH_HOME}"

"${PYTHON}" "${PROJECT_DIR}/scripts/anchor_and_crop.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --cache-weights
```

This loads the publisher's pretrained outdoor LoFTR weights on CPU. It downloads
over HTTPS and stores them under `${TORCH_HOME}/hub/checkpoints/`. Keep the same
`TORCH_HOME` in every task. This prevents 19 simultaneous downloads.
`--checkpoint /absolute/path/loftr_outdoor.ckpt` can alternatively select an existing
publisher checkpoint. The indoor model is selectable with `--weights indoor` in a
fresh output run; it is not automatically substituted.

## 3. Add your SBATCH template and submit all pairs

Put your existing SBATCH header at the top of `scripts/run_anchor_array.sh`, below
the shebang. Use your usual activation and export lines. Request **one A100 per
array task**. Suggested initial CPU/RAM allocation: 8 cores and 32–64 GB per task;
these are starting requests, not measured requirements for your TIFFs. Use your
own account, partition and time-limit settings.

The supplied body calls the interpreter through `${PYTHON}` and makes task
directories in Bash with `mkdir -p`. It uses the zero-based manifest row as the task
index, avoiding any filename assumptions. Keep `samples.tsv` unchanged during the
array run. Check enumeration if desired:

```bash
"${PYTHON}" "${PROJECT_DIR}/scripts/anchor_and_crop.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" --list-pairs
```

For the current 19 pairs:

```bash
export PROJECT_DIR PYTHON MANIFEST_DIR ANCHOR_DIR TORCH_HOME
sbatch --array=0-18 --export=ALL "${PROJECT_DIR}/scripts/run_anchor_array.sh"
```

This allows all 19 tasks to run concurrently, subject to cluster scheduling. No
manual anchor clicking is required. Each task writes only to its own
`${ANCHOR_DIR}/pair_<index>/` directory, so outputs cannot race between pairs.

If you prefer a one-pair execution check before submitting the full array, inside
an allocated GPU job:

```bash
mkdir -p "${ANCHOR_DIR}/pair_0"
"${PYTHON}" "${PROJECT_DIR}/scripts/anchor_and_crop.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --task-index 0 --output-dir "${ANCHOR_DIR}/pair_0" \
  --device cuda --resume
```

The array resumes completed candidate-match and local-window caches. Atomic file
writes prevent interrupted crops from being mistaken for completed files.
Changing sources, mapping settings or implementation invalidates the fingerprint;
use a new `ANCHOR_DIR` for such a run. Do not run the same task directory twice at
the same time. A task with no accepted global mapping exits nonzero, but still
writes its candidate attempts, QPI tiles and full unresolved-tile inventory.

## What each task does

1. Build contrast-enhanced and edge representations without altering image values
   saved for training. Zero mosaic padding is masked during matching.
2. Run LoFTR on the GPU at two image sizes (640 and 960), four candidate rotations
   (0/90/180/270 degrees), with/without horizontal reflection, and both representations:
   32 candidate searches per pair. Complementary CPU SIFT matches are included by
   default (`--no-sift-assist` disables them). Learned confidences and SIFT ratio
   scores are used for ordering/deduplication, not as calibrated probabilities.
   Image sizes preserve aspect ratio and have exact original-coordinate mappings.
3. Save every candidate's match coordinates/confidences before screening. Fit global
   similarity and affine models, using separate spatial cells to fit and check the
   mapping. Prefer similarity when its matching evidence is comparable. Inlier counts
   alone do not determine the result; spatial spread and check-region support matter.
   If none passes, texture-derived tissue outlines propose alternate overlays using
   image moments and ECC, including reflected orientation hypotheses. Distributed
   windows then generate new LoFTR/SIFT anchors and
   repeat the fit/check screening. Outline overlap alone never approves a mapping.
   These heuristic masks only propose searches; they do not remove training regions.
   Reflection is accepted only through the same spatial match checks, never from
   an outline score alone. All coordinate transformations are saved explicitly.
   If thumbnail windows still fail, the first six shape proposals are checked using
   windows read from the original-resolution TIFFs, at both local search spans as
   needed. The proposals themselves remain untrusted until distributed matches
   pass the global fit/check screening. This recovery can be substantially slower
   than direct global matching, but uses the allocated GPU and is restartable.
4. Search windows distributed on a 3,072-pixel QPI grid. Use the global mapping to
   predict corresponding H&E regions; test 4,096- and, if needed, 8,192-pixel windows.
   Check locally estimated residuals on matches from separate spatial cells.
5. Interpolate supported local residuals smoothly over the global map. Corrections
   fade beyond supported neighborhoods; distant regions retain the global estimate
   and are labeled `global_only`, rather than silently disappearing. Check sampled
   local Jacobians to detect folds/excessive distortion before crop export.
6. Visit the full nonoverlapping 512-pixel QPI grid, read original QPI pixels, and
   resample only the corresponding original H&E region onto each QPI tile's grid.
   Save candidate tiles, a validity mask, coordinates, support tier and status.

The affine matrix maps original **H&E -> QPI**. Crop sampling uses its inverse,
**QPI -> H&E**, plus local H&E-coordinate residuals. Both directions are recorded.
No whole-image registered TIFF is required. QPI tiles preserve source dtype and
values. H&E is uint8 RGB with linear interpolation; masks use 0/255.

## Coverage and downstream files

Each task produces:

| File | Contents |
|---|---|
| `global_*.npz`, `global_candidates.json` | All available candidate correspondences and screening outcomes, including rejected candidates |
| `shape_*` | Outline-only proposals, diagnostic masks and window-match attempts used when direct global matching fails |
| `bootstrap_*` | Native-resolution anchor attempts for shape proposals when thumbnail matching fails |
| `selected_global_anchors.npz`, `global_mapping.json` | Selected fit, spatial fit/check assignments and support statistics, when available |
| `local_*.npz`, `local_*.json`, `local_anchor_inventory.json` | Local anchor attempts, accepted residuals, and reasons for unresolved windows |
| `coordinate_map.json` | Global matrix, local centers/residuals, and interpolation settings |
| `mapping_qc.jpg`, `tile_examples.jpg` | Compact whole-map and spatially distributed crop comparisons |
| `QPI_x*_y*.tif` | Original-valued QPI crops for every nonzero-support grid tile, even if mapping remains unresolved |
| `HE_x*_y*.png`, `MASK_x*_y*.png` | Candidate corresponding H&E and valid-pixel mask when mapping yields source support |
| `tiles.tsv` | Every grid position: mapped, unresolved, guard gap or zero-padding; nothing silently omitted |
| `train.tsv`, `validation.tsv`, `heldout.tsv` | All mapped candidates in the corresponding spatial split; both support tiers retained |
| `coverage.json`, `run_config.json`, `failure.json` | Coverage, settings/cache fingerprint, or fatal failure information |

Tile mapping status is `local_supported`, `global_only`, `unresolved`, or
`zero_padding`. All results start with `review_status=unreviewed`.
Unresolved locations retain QPI and their inventory row; no false H&E target is
invented. Zero-padding receives an inventory row without a crop file. Files are
flat within each task directory, so Python never creates directories.

Coverage reports **nonzero QPI support**, which includes glass/background; it is
not a tissue-area measurement or an accuracy percentage. The script does not use a
tissue threshold to throw away uncertain regions. Crops with partial support retain
a mask and validity fraction. Training must honor invalid pixels; these are not yet
model-specific img2img-turbo/SPAGHETTI folders.

The spatial split is fixed by QPI x-coordinate: first 70% training, next 15%
validation, final 15% held-out, with a 512-pixel guard gap at both boundaries.
Tiles crossing a guard gap remain in `tiles.tsv` with their saved crops but are
excluded from the three split manifests. Boundary crops may be smaller than 512;
QPI/H&E dimensions still match. Split counts are reported; a narrow image or
nonuniform tissue distribution can leave a split empty. This is within-sample
evaluation, not evidence of patient-level generalization.

## 4. Collect array outputs

After the tasks finish, run on CPU:

```bash
DATASET_MANIFEST_DIR="${PROJECT_DIR}/anchor_manifests"
mkdir -p "${DATASET_MANIFEST_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/collect_anchor_outputs.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --anchor-dir "${ANCHOR_DIR}" \
  --output-dir "${DATASET_MANIFEST_DIR}"
```

This writes `coverage_by_pair.tsv` with all 19 pairs, including failed or missing
tasks, plus combined tile and candidate split manifests. Partial task outputs
without a final coverage report are not mixed into the combined manifests.
The command exits nonzero if a task is missing, failed or globally unresolved;
the report is still written. Download that report and the compact QC images first.

## Limits and local validation

LoFTR is pretrained on natural scenes, not these QPI/H&E images. The matcher is a
candidate-anchor generator, and its learned confidence is not histological accuracy.
Spatial check matches reduce overfitting to a patch of repetitive tissue, but are
not independent human landmarks. Local interpolation cannot guarantee matching
between sparsely supported regions. Neither 100% output coverage nor a successful
process exit establishes correct nuclei correspondence.

Local tests cover known-transform recovery with outliers, coordinate transformations
under rotation, local residual interpolation, spatial split gaps, end-to-end crop
generation, saved rejected attempts, unresolved-region retention, cache reuse and
collection of missing array tasks. Actual pretrained LoFTR inference was exercised
on CPU. An A100 is unavailable in the local workspace, so CUDA execution and real
histology performance must be established on the cluster. No accuracy or runtime
claim is made in advance of that run.

A CPU test using the downloaded AA21219-1 ROI1 PNG previews recovered a reflected,
axis-exchanging mapping with 162 fit-region inliers and 51 check-region inliers
distributed across all 16 spatial cells. The median check-inlier residual was
1.85 **preview** pixels, not original TIFF pixels. This corrected the visibly wrong
earlier overlay at overview scale; it does not establish nucleus-level alignment.
The example is saved under `examples/anchor_preview_check/`. Its JSON explicitly
uses PNG coordinates and must not be applied to the original TIFFs. The production
script derives its own coordinates from the actual TIFFs in every array task.

References:
- [Kornia 0.7.3 feature matching API](https://kornia.readthedocs.io/en/v0.7.3/feature.html)
- [Official PyTorch 2.4.1 CUDA installation commands](https://pytorch.org/get-started/previous-versions/)
