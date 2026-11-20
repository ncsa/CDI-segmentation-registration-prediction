# Cell-level fine-tuning on the cluster

Copy the Python and shell scripts from the workspace’s `scripts/` directory to the cluster’s `SCRIPTS` directory below. Run one job for each model and input combination. Put the two shell blocks below after your existing Slurm directives. Each package runs through its own Python interpreter. The same TIFF tile pairing and specimen split are used throughout.

## 0. Locate existing files before downloading

See the [environment rebuild walkthrough](CLUSTER_ENV_REBUILD.md) for missing interpreters and the CellViT++ source and weights.

After exporting your existing cache variables and `PROJECT_DIR`, run:

```bash
bash "$PROJECT_DIR/scripts/check_finetune_paths.sh"
```

- **SPAGHETTI.** Reuse `/scratch/wge2/model_cache/spaghetti/spaghetti_checkpoint.ckpt` if present. If missing, get the original `spaghetti_checkpoint.ckpt` from the [official SPAGHETTI repository](https://github.com/schwartzlab-methods/spaghetti/blob/main/spaghetti_checkpoint.ckpt) and place it at that path.
- **Turbo.** Set `TURBO_SRC` to the directory containing the discovered `pix2pix_turbo.py`. If the checkout is absent, clone the [official img2img-Turbo repository](https://github.com/GaParmar/img2img-turbo) into `"$PROJECT_DIR/img2img-turbo"` and set `TURBO_SRC="$PROJECT_DIR/img2img-turbo/src"`. The model loads [`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo/tree/main) by model ID and fetches missing components into the Hugging Face cache. This training path initializes its own adapters.
- **CellViT.** Inspect the existing cache and check the import before downloading anything. If the import works, use a compatible existing full CellViT-256 PanNuke checkpoint or obtain CellViT-256 from the [project's official checkpoint list](https://github.com/TIO-IKIM/CellViT#inference). Set `CELLVIT_WEIGHTS` to the full file path. If the import fails, the download alone cannot make the current adapter runnable.
- **Cellpose, StarDist, and HoVer-Net.** These adapters load named pretrained models. Their loaders can fetch weights when missing and network access permits. Keep the cache exports and the configured TIAToolbox cache. [Cellpose weights](https://github.com/MouseLand/cellpose/blob/main/docs/installation.rst) · [StarDist pretrained models](https://github.com/stardist/stardist#pretrained-models) · [TIAToolbox pretrained tile workflow](https://tia-toolbox.readthedocs.io/en/v1.6.0/_notebooks/jnb/08-nucleus-instance-segmentation.html)

## 1. Set the paths for your job

The project root, environment names, and original SPAGHETTI checkpoint below come from [the cluster setup record](1013.md). The primary TIFF directory comes from [the export instructions](MODEL_TILE_EXPORT.md). The cluster filesystem is verified on the compute node.

The exact img2img-Turbo source directory and a compatible CellViT256 PanNuke checkpoint path are absent from the setup record. Set `TURBO_SRC` for Turbo jobs and export `CELLVIT_WEIGHTS` for all jobs using actual paths. The recorded CellViT environment uses **CellViT-Inference 1.0.9**. The current native-tile adapter requires the **CellViT++ model import and a compatible checkpoint**. The recorded environment alone does not establish that compatibility. The preflight stops before training if the required import is unavailable.

```bash
set -euo pipefail

PROJECT_DIR=/projects/illinois/eng/bioe/liuy46/Liu_NCSA_CCIL_project/wge2
SCRIPTS="$PROJECT_DIR/scripts"
DATA="$PROJECT_DIR/paired_tiles_tiff_512_v1"
RUNS="$PROJECT_DIR/biological_finetune"
ENVS=/scratch/wge2/conda/envs

export EVAL_PYTHON="$ENVS/eval/bin/python"
export CELLPOSE_PYTHON="$ENVS/cellpose/bin/python"
export STARDIST_PYTHON="$ENVS/stardist/bin/python"
export TIATOOLBOX_PYTHON="$ENVS/tiatoolbox/bin/python"
export CELLVIT_PYTHON="$ENVS/cellvit/bin/python"
export CELLVIT_WEIGHTS="${CELLVIT_WEIGHTS:?Set CELLVIT_WEIGHTS to the actual compatible checkpoint file}"
export CELLVIT_POSTPROC_SCALE=40

ORIGINAL_SPAGHETTI=/scratch/wge2/model_cache/spaghetti/spaghetti_checkpoint.ckpt

# Example pilot settings. Use a new output directory for each run.
PROPOSALS=1
TRAIN_TILES_PER_SPECIMEN=8
PERTURB_SCALE=0.01
TOLERANCE_PX=5
SEED=42
```

The values above are pilot settings. In particular, 5 px is an example centroid-distance tolerance on the 512 px tile grid. Fix the tolerance and CellViT postprocessor setting before comparing the four experiments. CellViT's 40 setting is a software parameter. Confirm your model paths and interpreter paths before submission. If a package also requires environment variables or a module load on the cluster, add those to the job template.

## 2. Train one branch per Slurm job

For SPAGHETTI on numerical QPI:

```bash
export MODEL_PYTHON="$ENVS/spaghetti/bin/python"
"$EVAL_PYTHON" -u "$SCRIPTS/train_spaghetti.py" \
    --paired-dir "$DATA" --input qpi --output "$RUNS/spaghetti_qpi_pilot" \
    --initial-checkpoint "$ORIGINAL_SPAGHETTI" \
    --proposals "$PROPOSALS" --train-tiles-per-specimen "$TRAIN_TILES_PER_SPECIMEN" \
    --perturb-scale "$PERTURB_SCALE" --tolerance-px "$TOLERANCE_PX" --seed "$SEED"
```

For pix2pix-Turbo on numerical QPI:

```bash
export MODEL_PYTHON="$ENVS/turbo/bin/python"
: "${TURBO_SRC:?Set TURBO_SRC to the directory containing pix2pix_turbo.py}"
"$EVAL_PYTHON" -u "$SCRIPTS/train_turbo.py" \
    --paired-dir "$DATA" --input qpi --output "$RUNS/turbo_qpi_pilot" \
    --turbo-src "$TURBO_SRC" \
    --proposals "$PROPOSALS" --train-tiles-per-specimen "$TRAIN_TILES_PER_SPECIMEN" \
    --perturb-scale "$PERTURB_SCALE" --tolerance-px "$TOLERANCE_PX" --seed "$SEED"
```

For the two H7 jobs, use `--input contrast` and outputs `"$RUNS/spaghetti_h7_pilot"` and `"$RUNS/turbo_h7_pilot"`. For a longer run, increase `PROPOSALS` and choose a fresh output directory. There are no learning rates, epochs, optimizer steps, or checkpoint intervals to set for this search. The score history records the initial model and every proposal. Each proposal has its own checkpoint directory.

## Where the reference chain runs

The trainer runs the following sequence, invoking each command with the interpreter from section 1.

1. Select a fixed, seeded set of up to `TRAIN_TILES_PER_SPECIMEN` tiles per training specimen. The same seed and tile count give all four jobs the same training tiles. If an analyzer finds zero real nuclei, the run exits with an error so the subset or analyzer setup can be checked.
2. Render the starting checkpoint. For each analyzer, call `reference_chain.sh` on that render to score the starting model. The chain caches real-H&E predictions per split and tool within the run.
3. Perturb the current weights, then render the proposal on the same training tiles and call `reference_chain.sh` again. **Keep the proposed weights only if training cell-level loss decreases.** The next proposal starts from the last accepted weights.
4. Score the initial model and every accepted proposal on the full validation split with the same chain. The lowest validation loss determines `selected_checkpoint.txt`. If the initial checkpoint wins, that file points to the initial weights.

The cell analysis runs outside the generator and provides discrete predictions, so the trainer uses a derivative-free search. SPAGHETTI proposals perturb the last forward-generator convolution starting from the original checkpoint. Turbo proposals perturb the U-Net LoRA B and input-convolution weights, starting from the upstream SD-Turbo-based initialization. This is a limited-parameter search pilot. Runtime scales with the number of renders and all four analyzers, and an improving proposal is not guaranteed.

## Cell-level objective

One-to-one centroid matching is performed within the configured tolerance on each tile. The loss is one minus the equally weighted mean of these three agreement scores:

- **Detection.** Mean nucleus F1 from Cellpose and StarDist.
- **Cell type.** Mean of correctly typed matches × 2 divided by total real plus virtual nuclei, from HoVer-Net and CellViT. Missing, extra, and incorrectly typed nuclei reduce this score.
- **Shape.** Mean of shape-weighted nucleus F1 from Cellpose and StarDist. Each matched pair contributes the mean of its area ratio, eccentricity agreement, and solidity agreement. Unmatched nuclei contribute zero.

Only these cell-level terms enter the training loss and checkpoint ranking. The detailed reports also include class agreement, kappa, confusion matrices, and per-nucleus morphology and hematoxylin summaries. The H&E tool outputs are automated references. The weights for the three objective components are an initial choice.

## 3. Evaluate the selected weights and original baseline

The training jobs never render or score test tiles. Once validation selection is complete, use the following in a separate job with the same environment paths and tolerance from section 1. This example evaluates selected SPAGHETTI QPI weights and the original SPAGHETTI baseline on the same representation.

```bash
RUN="$RUNS/spaghetti_qpi_pilot"
export MODEL_PYTHON="$ENVS/spaghetti/bin/python"
SELECTED=$(cat "$RUN/selected_checkpoint.txt")
for NAME in selected baseline; do
    CHECKPOINT="$SELECTED"
    if [[ "$NAME" == baseline ]]; then CHECKPOINT="$ORIGINAL_SPAGHETTI"; fi
    RENDER="$RUN/renders/test/spaghetti_qpi_$NAME"
    "$MODEL_PYTHON" -u "$SCRIPTS/run_spaghetti.py" \
        --paired-dir "$DATA" --config "$RUN/input_config.json" \
        --checkpoint "$CHECKPOINT" --split test --output "$RENDER"
    for TOOL in cellpose stardist hovernet cellvit; do
        bash "$SCRIPTS/reference_chain.sh" \
            "$TOOL" "$DATA" test "$RENDER" "$RUN/scores" "$TOLERANCE_PX"
    done
done
```

For the selected Turbo weights, set `RUN` to the Turbo run, export the Turbo interpreter as `MODEL_PYTHON`, and render with `infer_turbo.py` and `--turbo-src "$TURBO_SRC"`. Run the same tool loop on its render. Repeat selected-checkpoint testing for H7 using the corresponding H7 run config and unique render directory names.

## Runtime dependencies

- The generator environments also need NumPy, Pillow, and tifffile for TIFF loading. Turbo needs the img2img-Turbo checkout and access to the SD-Turbo weights.
- Cellpose 4 with CPSAM and StarDist with TensorFlow both need tifffile and scikit-image for their adapters.
- The HoVer-Net adapter targets TIAToolbox 1.6 and `hovernet_original-consep`.
- The CellViT adapter needs the CellViT++ checkout on its interpreter's import path, tifffile, and a compatible CellViT256 PanNuke checkpoint.
- The scoring environment needs NumPy and SciPy.
