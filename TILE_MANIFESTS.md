# Virtually aligned tile manifests

This prepares references to paired native-pixel tiles without exporting images or generating previews. The fixed specimen split is built into the generator and written to output `dataset_splits.tsv`: train AA21219-1/AA21226-1/AA21251-1/AA21254-1, validation AA21249-1, test AA21248_1. Thus the reported greenish and pinkish samples both remain in training. All ROIs from a sample inherit its split.

## Run

Transfer these files to their matching locations under the cluster PROJECT_DIR:

- scripts/build_tile_manifests.py
- scripts/run_build_tile_manifests.sh
- manifest/pair_transformations.tsv

Then insert this command in your existing Slurm template:

```bash
bash /projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2/scripts/run_build_tile_manifests.sh
```

Default output: `tile_manifests_512_v1`. Choose another new directory with `OUTPUT_DIR=/path/to/new_directory bash .../run_build_tile_manifests.sh`. Existing datasets are never overwritten. The generator reads TIFF headers (series zero, matching the existing loader), alignment JSON, and TSVs, not whole-image pixels. It requires Python and tifffile; no OpenCV is needed for enumeration.

Later `--results-roots` entries take precedence when they contain a successful alignment. Failed/no-candidate entries do not override successful ones. The input manifest fixes the exact source filenames, ROI assignments, and QPI orientation. Alignment filenames and orientations must agree. Source dimensions are also checked against recorded dimensions where available.

The generator writes all files into staging and publishes the output directory only when every pair has been processed successfully. It fails on missing inputs, missing accepted transforms, conflicting split assignments, or a pair yielding no fully covered tiles.

## Files and coordinates

- `train.tsv`, `validation.tsv`, `test.tsv`: one row per eligible 512-square native tile, stride 512, on a grid anchored at oriented QPI coordinate (0,0).
- `dataset.json`: parameters, split assignments, source header information, per-pair and per-split counts, and coverage exclusions.
- `alignments/`: snapshots of the exact accepted registration reports.
- `pairings.tsv`: pairing-table snapshot.
- `dataset_splits.tsv`: generated specimen split assignments. No input split file is required; `--splits` optionally supplies an explicit override.

Rows contain tile/sample/pair IDs, split, absolute source paths, QPI orientation, native x/y origin, size, the full H&E→oriented-QPI matrix, and the original alignment JSON path. The matrix makes each row renderable without reopening the external alignment report. Paths are cluster paths; the source images must remain accessible. The original result path is provenance, not a loader dependency.

The whole-image matrix is `T(QPI crop origin) × M_crop × T(−H&E crop origin)`. Every tile corner is inverse-mapped to confirm full H&E coverage. Because the transform is affine, corner containment also covers its interior. Partial edge tiles and uncovered windows are excluded. There is no per-tile fitting, physical calibration, intensity normalization, tissue mask, or stain/color filtering. Background-containing tiles are retained. Counts are candidate geometrically covered windows, not measured tissue-containing examples. Training sampling can later balance specimens without changing split membership.

## Render a row when needed

The provided `scripts/aligned_tile_loader.py` uses the exact spot-check rendering functions, reading only the current pair and requested regions. Also transfer `prepare_common_crops.py` and `spotcheck_global_alignment.py`. Rendering needs NumPy, SciPy, Pillow, tifffile, compatible zarr, and source TIFF codecs.

```python
# Run with the project's scripts directory on Python's import path.
import csv
from aligned_tile_loader import AlignedTileReader

with open('/path/to/tile_manifests_512_v1/train.tsv', newline='') as handle:
    with AlignedTileReader() as reader:
        for row in csv.DictReader(handle, delimiter='\t'):
            qpi, he = reader.read(row)
            # qpi: original numerical dtype, shape (512, 512)
            # he: uint8 RGB, shape (512, 512, 3), bilinearly aligned
            # Pass arrays to the eventual model-specific preprocessing here.
```

Create a reader independently inside each data-loader process/worker; do not share open TIFF handles across processes. Reader state holds only the current source pair. No model-specific conversion, augmentation, stain normalization, or image export is imposed.

## Verification

Three automated tests cover crop-to-whole coordinate conversion and inverse mapping; affine coverage exclusions; and end-to-end manifest enumeration with synthetic header metadata, result precedence, split isolation, expected counts, no image exports, and overwrite refusal. Python/Bash syntax was checked. Real dataset enumeration runs on the cluster; the rendering functions are reused from the successful whole-image spot-check workflow.
