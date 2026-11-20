# Compare the existing unsmoothed QPI crop

Run `scripts/compare_qpi_phase_contrast.py` on the structural analysis output
`original_crop.tif`. This crop is already transposed and centered. The script
does not transform or crop it again, and never writes to its source directory.

Dependencies: NumPy, tifffile, Pillow, Matplotlib (already used for the structure analysis).

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2

"${PYTHON}" -u "${PROJECT_DIR}/scripts/compare_qpi_phase_contrast.py" \
  --crop-file "${PROJECT_DIR}/structure_AA21219-1_ROI1_v1/original_crop.tif" \
  --output-dir "${PROJECT_DIR}/phase_contrast_comparison_AA21219-1_ROI1_v1" \
  --phase-span-radians 1.0 --reference-amplitude 0.3
```

Adjust the source path if your structural output folder is elsewhere. Use a new
output directory each time. For Slurm, insert the command in your existing
template; 8 GB RAM is a starting request for this 8096-square crop, not a measured
cluster requirement. Complex calculations run in row chunks.

Open `overview_stretched.png`, `overview_common_scale.png`, and
`region_locations.png` first. `R1` through `R5` PNGs show the same native-pixel
windows in all representations. Regions sample the center and four quadrants;
they are not automatic tissue classifications. Profile lines run horizontally
through each region center, and are saved in `profiles.png` and CSVs.

The two PC polarities share display limits in `common_scale` figures. Stretched
figures use each full crop's own 1st–99th percentiles, held fixed for all its
close-ups. QPI has its own stored-unit window. Full-resolution `*_display.png`
files are ordinary 8-bit grayscale PNGs. `*_intensity_float32.tif` files preserve
unscaled synthetic intensities and may require a scientific TIFF viewer.

`parameters.json` records the input, coordinates, display windows, phase-scale
assumption, and model limitations. The renderer uses the existing pure-phase,
DC-reference model, with no smoothing or grid correction. It does not establish
physical calibration or recover missing details. No SPAGHETTI inference is run.
