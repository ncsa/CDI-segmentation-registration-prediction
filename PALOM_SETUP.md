# Palom setup and pair-wise registration

This adds registration because the supplied pairs have different image grids.
It does not change any source images. Cluster commands below are run manually.
Use your existing Conda initialization and SBATCH templates.

## 1. Copy the files to the cluster

Keep these files together in the project:

- `palom-requirements.txt`
- `scripts/register_pairs_palom.py`
- `scripts/preview_pairs.py` (the registration script imports its display helper)

The input is the existing `manifest/samples.tsv` with absolute cluster image paths.

## 2. Create a fresh, separate environment

After initializing Conda as you normally do on the cluster:

```bash
PALOM_ENV=/scratch/wge2/conda/envs/palom
conda create --prefix "${PALOM_ENV}" python=3.10 pip -y
conda activate "${PALOM_ENV}"
export PYTHON="${PALOM_ENV}/bin/python"
```

This deliberately uses Python 3.10. Palom 2026.4.1 requires NumPy below 2,
scikit-image below 0.20, Zarr below 3, and tifffile no newer than 2024.7.2.
Do not install these constraints into the other working environments.

## 3. Install and check dependencies

With your existing `PROJECT_DIR` set:

```bash
"${PYTHON}" -m pip install --requirement "${PROJECT_DIR}/palom-requirements.txt"
"${PYTHON}" -m pip check
"${PYTHON}" -c "import palom, numpy, tifffile, zarr, cv2; from importlib.metadata import version; print('palom', version('palom')); print('numpy', numpy.__version__); print('tifffile', tifffile.__version__); print('zarr', zarr.__version__)"
"${PYTHON}" "${PROJECT_DIR}/scripts/register_pairs_palom.py" --help
```

These TIFF inputs do not need the optional SVS/VSI reader extras. No GPU is needed.

## 4. First trial: one pair, previews only

In a CPU job using your normal environment/export template:

```bash
export PYTHON=/scratch/wge2/conda/envs/palom/bin/python
MANIFEST_DIR="${PROJECT_DIR}/manifest"
REGISTRATION_DIR="${PROJECT_DIR}/registration_trial"
mkdir -p "${REGISTRATION_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/register_pairs_palom.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --output-dir "${REGISTRATION_DIR}" \
  --pair-id AA21219-1_ROI1
```

Allow an initial 32 GB of RAM and 4 CPU cores as a starting allocation, not a measured
requirement. The script streams tiled outputs and computes thumbnails from lazy,
mean-pooled arrays; compressed TIFF strip layout can still affect memory and speed.
Preview-only reads the source data to make anti-aliased thumbnails and local crops;
it is not a metadata-only operation.

Download the `*_registration.jpg` and `*_details.jpg` files. Inspect whether matching
structures coincide in the overlay/checkerboard and in the five full-resolution crop
pairs. These locations are fixed spatial probes and can include background; they are
not automatic tissue selection or quantitative validation.

## 5. Write a full-resolution trial

After inspecting the trial, use a separate output directory:

```bash
REGISTRATION_DIR="${PROJECT_DIR}/registration_trial_full"
mkdir -p "${REGISTRATION_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/register_pairs_palom.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --output-dir "${REGISTRATION_DIR}" \
  --pair-id AA21219-1_ROI1 \
  --write-images
```

## 6. Process all pairs once the approach is acceptable

```bash
REGISTRATION_DIR="${PROJECT_DIR}/registration"
mkdir -p "${REGISTRATION_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/register_pairs_palom.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --output-dir "${REGISTRATION_DIR}" \
  --write-images
```

Omit `--write-images` to generate only previews for all pairs first. Repeat `--pair-id`
to select several pairs. Existing pair outputs are refused unless `--overwrite` is
explicitly supplied. The run-level manifest describes the current invocation only;
use separate directories for separate trials so their inventories remain intact.

## Outputs and downstream contract

| Output | Meaning |
|---|---|
| `*_transform.json` | Global affine matrix mapping original H&E `(x,y)` to original QPI `(x,y)`, in pixels; matching counts and dependency versions |
| `*_registration.jpg` | Fixed QPI, transformed H&E, overlay, checkerboard |
| `*_details.jpg` | Five 512-pixel crop pairs on the QPI coordinate grid, or smaller crops for tiny images |
| `*_HE_registered.tif` | With `--write-images`: tiled, losslessly compressed RGB uint8 BigTIFF, exactly the QPI width/height |
| `*_overlap_mask.tif` | With `--write-images`: uint8 mask, 1 where QPI is nonzero and H&E interpolation has nonzero source support; 0 elsewhere |
| `registration_manifest.tsv` | Source QPI, registered H&E and mask paths, identifiers, QPI dimensions, QC paths, execution and review status |

Registered H&E uses linear interpolation. QPI stays in its original file and grid.
Physical calibration is unknown: outputs intentionally do not claim micrometers/pixel.
The mask excludes zero-valued padding, but **does not identify tissue**; glass/background
must still be filtered by the later cropping stage. Zero-valued legitimate pixels may
also be excluded conservatively.

Only rows with `status=written` have full-resolution outputs. Every result starts with
`review_status=unreviewed`; a successful affine fit is not proof of nucleus-level
alignment. The later split/crop scripts will consume this registration manifest once
the QC is accepted, rather than using identical coordinates in the original H&E.

This first implementation performs **global affine registration only**, using palom's
ensemble feature matcher on QPI and the H&E green channel. It does not run local shifts,
nonrigid deformation, or automatic flip searches. Low-match/degenerate fits fail rather
than silently returning an identity transform. Inlier counts are screening information,
not a registration-accuracy measurement. If local offsets remain, inspect the QC before
adding local refinement; do not train on a visibly failed fit.

## Local validation completed

The pinned dependencies installed successfully in a temporary Python 3.10 environment
on macOS, and `pip check` passed. An end-to-end synthetic test recovered a known
25-pixel horizontal / 18-pixel vertical shift within the test tolerances, wrote the
registered RGB TIFF and support mask with the QPI dimensions, generated QC sheets,
preserved the original QPI pixels, and rejected an accidental overwrite. Actual
cluster execution and real QPI/H&E alignment remain to be checked by the one-pair trial.

## References

- [Official palom repository and TIFF examples](https://github.com/labsyspharm/palom)
- [Palom dependency constraints](https://github.com/labsyspharm/palom/blob/main/pyproject.toml)
