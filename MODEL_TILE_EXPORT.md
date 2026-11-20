# Export aligned QPI/H&E tiles for SPAGHETTI and pix2pix-Turbo

This pipeline reads the existing coordinate TSVs and materializes their exact tile locations. QPI receives only the recorded orientation correction. H&E is inverse-mapped and bilinearly rendered onto each QPI tile's grid using the accepted whole-image transform. No new registration, resizing, contrast conversion, tissue filtering, split changes, or previews are performed.

## Cluster run

Transfer these scripts to PROJECT_DIR/scripts:

- run_export_training_tiles.sh
- export_aligned_tiles.py
- prepare_model_tile_layouts.py
- model_tile_paths.py
- aligned_tile_loader.py
- prepare_common_crops.py
- spotcheck_global_alignment.py

Use the same environment as the successful spot checks: NumPy, SciPy, Pillow, tifffile, compatible zarr, and source TIFF codecs. Model packages, PyTorch, and a GPU are not needed for this export.

Insert one command into your existing Slurm template:

```bash
bash /projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2/scripts/run_export_training_tiles.sh
```

**By default, the command exports primary TIFF pairs only.** Add `--with-model-layouts` to also create separate model-ready PNG derivatives. No normalization is applied to the primary TIFF pairs.

Default paths under PROJECT_DIR:

- Input: `tile_manifests_512_v1`
- Exact numerical export: `paired_tiles_tiff_512_v1`
- Model-compatible layouts: `model_tiles_from_tiff_512_v1`

Resume an interrupted run with the same manifests, source files, and code:

```bash
bash /projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2/scripts/run_export_training_tiles.sh --resume
```

`MANIFEST_DIR`, `PAIRED_DIR`, and `MODEL_DIR` environment variables override these paths. Fresh runs require new output directories. If the numerical export already exists and is complete, run only the layout stage:

```bash
PYTHON=/scratch/wge2/conda/envs/qobmtohe/bin/python
PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
"${PYTHON}" -u "${PROJECT_DIR}/scripts/prepare_model_tile_layouts.py" \
    --paired-dir "${PROJECT_DIR}/paired_tiles_tiff_512_v1" \
    --output-dir "${PROJECT_DIR}/model_tiles_from_tiff_512_v1"
```

## Exact numerical tiles

```text
paired_tiles_tiff_512_v1/
  qpi/<split>/<pair_id>/<tile_id>.tif
  he/<split>/<pair_id>/<tile_id>.tif
  train.tsv
  validation.tsv
  test.tsv
  export_config.json
  COMPLETE.json
```

The QPI TIFFs retain exact numerical dtype/values for downstream processing or future contrast experiments, with no normalization or quantization. H&E TIFFs preserve uint8 RGB pixels after one bilinear alignment warp. These are the primary paired dataset for scoring and inspection. No unavailable physical metadata is invented. Optional stock-model inputs are separate derivatives. TSVs retain coordinate provenance and add relative tile paths. No source TIFF is overwritten. The original numerical QPI representation remains physically uncalibrated.

## Model image encoding

Both model layouts use the same grayscale QPI encoded as three identical RGB channels in lossless 8-bit PNG. One linear mapping is fitted using only training QPI pixels, with sampled 1st–99th percentile limits. Values outside the limits are clipped. No per-tile normalization, colorization, contrast simulation, or hold-out-based fitting is performed.

The deterministic sampling budget defaults to one million pixels, distributed approximately equally over training tiles. This controls RAM while requiring a scan of training tile files. `qpi_encoding.json` records the limits, percentile levels, and actual sample count. `COMPLETE.json` reports clipping fractions separately for every split. This is an empirical model-input encoding, not a physical phase reconstruction. Original numerical TIFF tiles remain available so this encoding can be replaced without re-warping H&E.

To change the mapping use a fresh model output directory and optional `--low-percentile`, `--high-percentile`, and `--sample-budget`. Model PNG pixel positions and tile dimensions remain unchanged. H&E colors are retained, including AA21251-1 and AA21254-1 appearances in training.

## SPAGHETTI layout

```text
model_tiles_from_tiff_512_v1/spaghetti/
  train/QPI/*.png
  train/HE/*.png
  validation/QPI/*.png
  validation/HE/*.png
  test/QPI/*.png
  test/HE/*.png
  train_paths.json
  validation_paths.json
  test_paths.json
  train.tsv
  validation.tsv
  test.tsv
```

SPAGHETTI's documented `TrainingDataset` accepts domain image-path lists and domain transforms. Resolve the generated lists using the supplied helper:

```python
from model_tile_paths import spaghetti_paths
from spaghetti.dataset import TrainingDataset
from torchvision.transforms import v2
import torch

paths = spaghetti_paths('/path/to/model_tiles_from_tiff_512_v1/spaghetti', 'train')
transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5]*3, std=[0.5]*3),
])
dataset = TrainingDataset(**paths, transform_1=transform, transform_2=transform)
```

This illustrates dataset I/O, not a training/fine-tuning implementation. Do not use preprocessing that automatically resizes 512 tiles to 256. Corresponding path-list positions and filenames preserve paired identity for evaluation; the packaged model's loss and pairing behavior are separate from data storage and must be considered when implementing training.

## Paired pix2pix-Turbo layout

```text
model_tiles_from_tiff_512_v1/
  turbo/
    train_A/*.png            # training QPI
    train_B/*.png            # training H&E
    train_prompts.json
    test_A/*.png             # VALIDATION QPI
    test_B/*.png             # VALIDATION H&E
    test_prompts.json
  turbo_heldout/
    test_A/*.png             # final TEST QPI
    test_B/*.png             # final TEST H&E
    test_prompts.json
```

The upstream paired loader uses matching image names and prompt dictionaries for its `train` and `test` splits. During training its `test` folders are used for periodic evaluation; accordingly these folders receive our validation split. The actual held-out test is isolated in `turbo_heldout`. This prevents routine evaluation from consuming the final test set.

For paired training, set `--dataset_folder /path/to/model_tiles_from_tiff_512_v1/turbo`, `--train_image_prep no_resize`, and `--test_image_prep no_resize`. These exports target **paired pix2pix-Turbo**, not the unpaired CycleGAN-Turbo interface. Prompt text defaults to `H&E stained histology tissue` and can be changed with `--prompt` when creating a fresh layout. Prompt keys match PNG filenames exactly.

## Storage, completion, and checks

The optional layout stage reads primary QPI/H&E TIFFs and writes PNG derivatives without repeating alignment. It hard-links identical derivative PNGs between model layouts where the filesystem permits, falling back to copies. Treat all exported images as immutable: hard-linked files share underlying bytes. Primary TIFF pairs and optional model representations occupy separate storage. Processing is sequential with bounded tile memory; time/disk usage scale with tile count.

Use each dataset only when its `COMPLETE.json` exists and its `INCOMPLETE` marker is absent. Resume validates configuration and manifest hashes, and checks existing PNGs. Source content/code must remain unchanged across resumes; source image hashes are not calculated for the huge TIFFs. No training takes place in this pipeline.

Synthetic tests verified numerical QPI preservation, aligned H&E TIFF round-trip, training-only scaling despite extreme held-out values, identical model inputs, path-list and prompt correspondence, final-test isolation, resume validation, and hard-link copy fallback. The actual package training loops were inspected/documented but not executed locally.

## Interface references

Interfaces checked on 2026-11-17:

- [SPAGHETTI dataset documentation](https://github.com/schwartzlab-methods/spaghetti/blob/main/documentations.md).
- [Official img2img-Turbo paired dataset implementation](https://github.com/GaParmar/img2img-turbo/blob/main/src/my_utils/training_utils.py).

The installed cluster versions should expose these same interfaces; exported raw pairs and TSVs remain usable for custom loaders if version-specific training changes are needed.

## Downstream analysis uses primary TIFF pairs

The project plan confirms Cellpose segmentation; StarDist is an additional segmentation check. CellViT/CellViT++ and HoVer-Net via TIAToolbox cover nuclear/cell-type outputs; scikit-image and HistomicsTK cover stain separation, morphology, and texture. SciPy provides nucleus matching and scikit-learn agreement statistics; QuPath is listed for inspection. These are planned downstream consumers, not all installed/executed by this export. Keep real and generated H&E evaluation tiles on the same grid with matching tile IDs. Real-H&E model predictions are the automated reference, not independent biological annotations. Model-specific preprocessing should occur in each tool adapter without replacing the primary TIFF artifacts.
