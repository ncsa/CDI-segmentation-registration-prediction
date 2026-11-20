# H7 contrast TIFF tiles

Use `scripts/run_convert_qpi_tiles_h7.sh` as the body of your existing Slurm
script. Copy it and `scripts/convert_qpi_tiles_h7.py` to the cluster first.
Dependencies: NumPy and tifffile. No PNG library, model, or GPU is required.

```bash
"${PYTHON}" -u "${PROJECT_DIR}/scripts/convert_qpi_tiles_h7.py" \
    --paired-dir "${PROJECT_DIR}/paired_tiles_tiff_512_v1" \
    --asinh-scale 0.1 --bit-depth 8
```

Each source `qpi/<split>/<pair_id>/<tile_id>.tif` becomes
`contrast/<split>/<pair_id>/<tile_id>.tif`. `.tiff` source suffixes are also
preserved. Train, validation, and test splits and pixel dimensions are unchanged.
TIFFs contain three identical RGB channels; the default dtype is uint8 for model
input. Use `--bit-depth 16` for uint16 RGB TIFFs if your reader supports them.
TIFF output does not imply preservation of the original numerical phase values:
these files are deliberately tone-mapped, clipped, and quantized contrasts.

The converter reads the original train/validation/test TSVs and uses `qpi_path`
when available; otherwise it finds the named TIFF in the specified directory
tree. It checks agreement between manifests and the QPI TIFF tree. It requires
the source COMPLETE.json and rejects an INCOMPLETE export. Source QPI/H&E images
and all original manifests/configuration files remain untouched.

## Normalization

This uses H7's signed asinh mapping with scale 0.1, not an optical simulation.
A deterministic sample of up to one million pixels from **training tiles only**
fits the 1st percentile, median, and 99th percentile. The sample budget must be
at least the training tile count; increase `--sample-budget` if necessary.
Every tile receives the same mapping:

```text
t = asinh((I - training_median) / ((training_p99 - training_p1) * 0.1))
output = clip((t - t(training_p1)) / (t(training_p99) - t(training_p1)), 0, 1)
```

The result is rounded to the chosen RGB integer dtype. Unlike the earlier
single-crop H7 experiment, parameters are not re-estimated separately per tile.
This avoids independent tile stretching and held-out normalization fitting.
The script can produce inverted H7 with `--invert`; choose that before the first
run. One contrast tree contains one specified polarity and encoding.

## Records and restart

`contrast/` also contains train.tsv, validation.tsv, test.tsv, export_config.json,
and COMPLETE.json. Output TSVs preserve source columns and add `contrast_path`,
which, like the existing image paths, is relative to the **original dataset
root**, not to contrast/. Saved configuration records the fitted parameters,
input manifest hashes, and source file size/mtime signature. Completion records
include clipping fractions per split. Do not use an output marked INCOMPLETE.

An existing contrast/ directory is rejected by default. To resume the identical
configuration, add `--resume`. Existing output pixels and TIFF encoding are
checked against the expected conversion; missing/corrupt tiles are regenerated.
Changed source manifests, source inventory, parameters, or normalization reject
resume. Use a separate copy of the dataset to compare a different encoding or
polarity without replacing the current contrast tree.

Only TIFF image files are written. JSON, TSV, and completion markers provide
provenance; no PNG/JPEG previews or new H&E copies are produced.
