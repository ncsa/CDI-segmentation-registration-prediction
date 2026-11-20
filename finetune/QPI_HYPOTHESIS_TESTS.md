# QPI hypothesis-conditioned input tests

The collaborator's acquisition/software details are unavailable. These tests
proceed using the existing crop and explicit assumptions. They do not determine
which hypothesis is true. Choosing an image for SPAGHETTI is an empirical input
choice; improved generated H&E would not identify the original file format.

## Run in one submitted job

Copy `scripts/qpi_hypothesis_test.py` and
`scripts/run_qpi_hypotheses_body.sh` to the cluster project's `scripts` folder.
Paste the shell body's contents below your own Slurm header. No resource/header
directives are provided. Alternatively, call the body with `bash` from your
existing submission script.

It contains nine explicit Python conversion commands, run sequentially. It uses
the existing `qobmtohe` environment and these packages:

```bash
"${PYTHON}" -m pip install numpy scipy Pillow tifffile matplotlib
```

Install only if missing; no model, checkpoint, GPU, or W&B is used. The script
does not run SPAGHETTI; it creates its input candidates.

Defaults point to the cluster's `structure_AA21219-1_ROI1_v1/original_crop.tif`.
Override `PYTHON`, `PROJECT_DIR`, `CROP_FILE`, or `RUN_DIR` in your submission if
needed. The crop is already transposed and centered: no further orientation or
cropping is applied. A new timestamp/job directory is created; existing output
directories are rejected. Failure stops subsequent commands and is visible in
the job log.

Full native 8096-square images are used. Commands run sequentially to limit peak
memory. FFT hypotheses require several full-size arrays; 16 GB RAM is an initial
request suggestion, not a measured cluster requirement. The float calculations
remain in memory; **no TIFF, TIF, or numerical-array image files are saved**.

## Branches and their meaning

| Folder | Conditional operation | Assumptions/limits |
|---|---|---|
| H1 phase, two settings | Map p1-p99 to 0.25 or 1 radian; render +/-90 degree reference shifts | Unknown calibration. Same ideal DC-reference renderer as the earlier experiment. |
| H2 OPD | Assume p1-p99 spans 100 nm, wavelength 550 nm; convert by 2*pi*OPD/lambda | Equivalent to H1 with phase span 1.1424 radians. This is not independent evidence for OPD. |
| H3 wrapped | Assume a 65,536-code period represents 2*pi; render the complex field | Encoding is assumed, not inferred from uint16. No unwrapping is needed for exp(i*phase). Other encodings can be tested with CLI options. |
| H4 gradient x/y | Subtract mean; regularized periodic integration along each possible axis; normalize recovered map to 0.25 radian; render | One derivative leaves entire spatial-frequency directions unobserved. Those modes are set to zero. Periodic boundaries can cause edge artifacts. This is a gradient proxy, not a calibrated DPC transfer inversion. |
| H5 off-axis candidate | Select strongest Fourier bin away from DC in one half-plane; isolate tapered sideband, demodulate, render candidate phase | A tissue/artifact peak can masquerade as a carrier. Selection does not validate a hologram. Cannot recover generic inline or phase-shifting data from this one unknown image. |
| H6 existing contrast | Percentile linear grayscale and its inversion | Already-contrast interpretation; deliberately no unsupported phase interpretation. |
| H7 processed contrast | Signed asinh compression and its inversion | Empirical alternative. Cannot restore clipped values or removed frequencies. No grid removal or background filtering. |

The phase-based branches use unit object amplitude and an image-wide DC
reference with amplitude 0.3 shifted by +/-pi/2. This is an ideal interference
rendering, without a finite aperture, annular illumination, or absorption model.
The smaller phase span is a sensitivity check, not a known correct scale.

For H5, `--carrier FX FY` allows an explicit candidate in cycles/pixel; otherwise
selection is automatic. `fourier_log_magnitude.png` and the selected frequency
in JSON permit review. Do not interpret recognizable anatomy in its output as
proof of a correct reconstruction. A bad passband may remove important structure.

## Inspect the outputs

Each run contains:

- `overview_stretched.png`: original plus two candidate images, each displayed
  with its full-crop p1-p99 window.
- `overview_common_scale.png`: candidates share an intensity scale within that
  run. Scales are not shared between different hypotheses with different units.
- `region_locations.png`: the same center/four-quadrant windows as the previous
  comparison (768 square native pixels for this source).
- `R1`-`R5` PNGs with independent and common display windows.
- `profiles.png` and five CSVs: native center-row intensity profiles; these are
  spatial samples, not automatically identified boundary measurements.
- `spaghetti_inputs/*.png`: **full-resolution, unlabeled RGB inputs**, with three
  identical channels, losslessly saved. Each uses its own full-crop percentile
  stretch, held fixed across the image. Do not use the labeled montages as input.
- `parameters.json` and `README.txt`: assumptions, numerical windows, coordinates,
  and interpretation limits. Some branches add an intermediate display PNG.

PNG files are the only saved image format. The source TIFF is read but never
overwritten. PNG display clipping at p1/p99 affects 2% of values by design;
the float working arrays are not clipped before optical calculations. No image
normalization is performed separately per close-up.

Compare stable internal profiles, boundary rims, smooth-channel behavior, and
contrast loss, retaining H6 as the baseline. Reject obviously corrupted or
carrier-artifact-dominated candidates before subsequent SPAGHETTI inference.
The test deliberately does not claim that every branch is a physically valid
phase-contrast conversion from the available data.
