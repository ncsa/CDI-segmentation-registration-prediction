# Check original pair coordinates before further registration

This reads `samples.tsv`, not palom's accepted-output manifest. All 19 inventoried
pairs are attempted, including rejected palom pairs. No failed fit needs to be
recovered or rerun. Source images stay unchanged; no transform is applied.

Copy `scripts/check_pair_coordinates.py` to the cluster. It is self-contained and
uses the existing palom environment's TIFF, Dask, OpenCV and Pillow dependencies,
but does not import palom or perform feature matching. Run in a CPU job.

## 1. Generate original-pair checks

Use your normal environment activation, exports and SBATCH template:

```bash
export PYTHON=/scratch/wge2/conda/envs/palom/bin/python
MANIFEST_DIR="${PROJECT_DIR}/manifest"
CHECK_DIR="${PROJECT_DIR}/coordinate_check"
mkdir -p "${CHECK_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/check_pair_coordinates.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --output-dir "${CHECK_DIR}"
```

The directory must be empty on the first run. Choose a new directory for later runs,
or explicitly pass `--overwrite`. The script creates files, never directories.
It processes one pair at a time, reads TIFFs lazily, and mean-pools thumbnails.
As before, compressed TIFF strip layout can affect speed and peak memory.

Outputs:

| File | Purpose |
|---|---|
| `original_pairs.html` | Self-contained offline landmark picker, containing all available pair thumbnails and error entries |
| `*_qpi_original.png`, `*_he_original.png` | Unwarped previews; QPI contrast excludes zero padding and uses display-only local enhancement |
| `*_identity_hypothesis.jpg` | Five crop comparisons at identical original `(x,y)` coordinates; identity is a hypothesis, not an alignment claim |
| `coordinate_check_index.tsv` | Every attempted pair, source paths, output paths and any error |
| `landmarks_template.tsv` | Empty schema for manually supplied coordinates, if preferred over the picker |

Different-sized images have their own origins. Neither normalized image position nor
identical pixel coordinates are assumed to identify the same tissue. The identity
probe crops only test the latter hypothesis. No automatic tissue/background label
is assigned. QPI texture in blank regions must not be mistaken for tissue evidence.

## 2. Download and inspect

Download `original_pairs.html` and the crop sheets. The HTML embeds its thumbnails;
it does not need the original TIFFs, internet access, or a running server.
Open it in Chrome, Edge or another modern desktop browser.

Start with one of the conspicuous palom failures, e.g. `AA21219-1_ROI1`, to check
whether the original correspondence is better than that rejected transformation.
You do not need to annotate every ROI before the first useful diagnostic.

## 3. Select corresponding landmarks

1. Choose a pair from the selector.
2. Click a distinctive structure in QPI, then that same structure in H&E.
3. Repeat for 4–6 landmarks spread across the tissue (not only its center).
4. Use **Undo last point** if needed. Switching pairs retains completed points.
5. Click **Download landmarks.tsv** before closing the page. Selections are not
   automatically persisted. The reload control restores a previously exported TSV.

Use recognizable junctions, corners or distinctive gaps. These are technical visual
landmarks, not clinical labels. The picker records original-pixel coordinates using
the known thumbnail reduction and pixel-center mapping. Click precision is limited
by thumbnail resolution: several original pixels per click is expected.

## 4. Inspect native crops and coordinate differences

Upload the exported `landmarks.tsv` to the cluster, for example to
`${MANIFEST_DIR}/landmarks.tsv`. Use another output directory:

```bash
LANDMARK_DIR="${PROJECT_DIR}/coordinate_landmarks"
mkdir -p "${LANDMARK_DIR}"

"${PYTHON}" "${PROJECT_DIR}/scripts/check_pair_coordinates.py" \
  --manifest "${MANIFEST_DIR}/samples.tsv" \
  --output-dir "${LANDMARK_DIR}" \
  --landmarks "${MANIFEST_DIR}/landmarks.tsv"
```

Optionally add `--pair-id AA21219-1_ROI1` to process one selected pair. All input
landmark IDs must belong to the source manifest; rows for other pairs are retained
in the picker but not processed when a pair filter is used.

In addition to the original-pair outputs, annotated pairs receive:

- `*_landmark_crops.jpg`: 512-pixel native crops centered on each independently
  chosen QPI/H&E coordinate, with the selected point marked in red. No warp or
  crop resizing is performed. Boundary crops are shifted to stay inside the image.
- `*_coordinate_diagnostic.json`: individual QPI-minus-H&E offsets, their median,
  residual distances after subtracting that median, and landmark spatial coverage.

The median offset describes a **translation hypothesis** only. Variable offsets
may reflect clicking uncertainty, wrong landmarks, rotation, scale or deformation;
the script does not diagnose which or approve alignment automatically. Full-resolution
crop inspection is necessary before choosing a mapping for training. Blank-to-blank
comparisons provide no evidence of tissue alignment.

Download the landmark crop sheets, diagnostic JSON files and TSV for review. No
registered training images are generated in this step.
