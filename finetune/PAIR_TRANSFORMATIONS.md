# QPI orientation and paired-image corrections

These corrections follow the supplied visual review. All orientation operations apply to **QPI only**. H&E orientation remains unchanged. Original files and the original inventory are not renamed or modified.

`AA212261-1` in the instruction is interpreted as `AA21226-1`, the sample identifier in the inventory. Corrected pair IDs retain the **QPI** sample/ROI identifier.

| Sample | QPI source ROI | Correct H&E source ROI | QPI operation | Pairing correction |
|---|---|---|---|---|
| AA21219-1 | ROI1 | ROI1 | Main-diagonal reflection (transpose) | Unchanged |
| AA21219-1 | ROI2 | ROI2 | Main-diagonal reflection (transpose) | Unchanged |
| AA21219-1 | ROI3 | ROI3 | Main-diagonal reflection (transpose) | Unchanged |
| AA21226-1 | ROI1 | ROI1 | 90° clockwise rotation | Unchanged |
| AA21226-1 | ROI2 | ROI2 | None (identity) | Unchanged |
| AA21226-1 | ROI4 | ROI4 | None (identity) | Unchanged |
| AA21226-1 | ROI5 | ROI5 | None (identity) | Unchanged |
| AA21226-1 | ROI6 | ROI6 | 90° clockwise rotation | Unchanged |
| AA21226-1 | ROI7 | ROI7 | None (identity) | Unchanged |
| AA21248_1 | ROI1 | ROI1 | None (identity) | Unchanged |
| AA21248_1 | ROI2 | ROI2 | None (identity) | Unchanged |
| AA21248_1 | ROI3 | ROI3 | None (identity) | Unchanged |
| AA21249-1 | ROI1 | ROI2 | Horizontal reflection (left–right flip) | Use the opposite H&E ROI label |
| AA21249-1 | ROI2 | ROI1 | Horizontal reflection (left–right flip) | Use the opposite H&E ROI label |
| AA21251-1 | ROI1 | ROI1 | Main-diagonal reflection (transpose) | Unchanged |
| AA21251-1 | ROI2 | ROI3 | Main-diagonal reflection (transpose) | Use the opposite H&E ROI label |
| AA21251-1 | ROI3 | ROI2 | Main-diagonal reflection (transpose) | Use the opposite H&E ROI label |
| AA21254-1 | ROI1 | ROI2 | Main-diagonal reflection (transpose) | Use the opposite H&E ROI label |
| AA21254-1 | ROI2 | ROI1 | Main-diagonal reflection (transpose) | Use the opposite H&E ROI label |

## Coordinate conventions

Coordinates are zero-based pixel centers, x rightward and y downward. For original QPI width W and height H:

| Operation | Pixel mapping (x, y) → (x′, y′) | NumPy equivalent |
|---|---|---|
| Identity | (x, y) | `qpi` |
| Main-diagonal reflection | (y, x) | `qpi.T` |
| 90° clockwise rotation | (H − 1 − y, x) | `np.rot90(qpi, -1)` |
| Horizontal reflection | (W − 1 − x, y) | `qpi[:, ::-1]` |

The transpose fixes the upper-left and lower-right corners of a square and exchanges upper-right with lower-left. The horizontal reflection exchanges left and right while preserving top and bottom.

## Implemented workflows

- `preview`: independently center-crop both sources, transform the QPI crop, save a two-panel JPEG (QPI left, corrected H&E right).
- `center`: crop and transform as above, estimate SIFT registration on those native center crops, save before/after four-panel JPEGs and JSON.
- `whole`: transform the entire QPI image, estimate SIFT registration on the full native images with their independent dimensions, save before/after four-panel JPEGs of the transformed-QPI center field and JSON.

`CROP_SIZE=8096` is set once in `scripts/run_corrected_pairs.sh`. No matching-size or panel-size parameter exists. There is no resizing, smoothing, CLAHE, tissue masking or custom descriptor-score filtering. QPI undergoes only linear min–max conversion to 8-bit, required for OpenCV SIFT and JPEG display. SIFT’s internal scale-space and RANSAC fitting remain part of those algorithms.

No candidate is accepted/rejected using match counts, scale limits, or an alignment score. A failure to compute a transform is recorded, and the after JPEG is explicitly labeled as unregistered rather than showing an invented registration.

A center crop extending outside source bounds is represented with black exterior pixels, retaining every available source pixel at its original spacing and the requested square field. It is never resized or used as a reason to skip a pair. This is relevant to the smaller source dimensions recorded in the inventory.

Exact relative source filenames and corrected pairings are in `manifest/pair_transformations.tsv`. Bash assembles complete input paths and output prefixes and passes them to Python. Existing outputs are overwritten on an intentional rerun.
